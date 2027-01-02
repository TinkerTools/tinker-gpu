#include "ff/energy.h"
#include "ff/atom.h"
#include "ff/eabf.h"
#include "ff/efep.h"
#include "ff/ethrmint.h"
#include "ff/ost.h"
#include "tool/error.h"

namespace tinker {
const TimeScaleConfig& defaultTSConfig()
{
   static TimeScaleConfig tsconfig{
      {"ebond", 0},
      {"eangle", 0},
      {"estrbnd", 0},
      {"eurey", 0},
      {"eopbend", 0},
      {"eimprop", 0},
      {"eimptor", 0},
      {"etors", 0},
      {"epitors", 0},
      {"estrtor", 0},
      {"eangtor", 0},
      {"etortor", 0},
      {"etbias", 0},
      {"ecolvar", 0},

      {"evalence", 0},

      {"ennintermol", 0},

      {"evdw", 0},

      {"echarge", 0},
      {"echglj", 0},

      {"emplar", 0},
      {"empole", 0},
      {"epolar", 0},

      {"emplarChgpen", 0},
      {"empoleChgpen", 0},
      {"epolarChgpen", 0},

      {"echgtrn", 0},
      {"edisp", 0},
      {"erepel", 0},
      {"ehippo", 0},

      {"eost", 0},
      {"eabf", 0},
   };
   return tsconfig;
}

static bool fts(std::string eng, bool& use_flag, unsigned tsflag, const TimeScaleConfig& tsconfig)
{
   auto local_flag = tsflag;
   const auto& local_cfg = tsconfig;
   try {
      bool f = static_cast<bool>(local_flag & (1 << local_cfg.at(eng)));
      use_flag = use_flag or f;
      return f;
   } catch (const std::out_of_range&) {
      TINKER_THROW(format("Time scale of the %s term is unknown.\n", eng));
   }
};
}

#include "ff/amoeba/emdt.h"
#include "ff/amoeba/emplar.h"
#include "ff/amoeba/empole.h"
#include "ff/amoeba/epolar.h"
#include "ff/colvar.h"
#include "ff/dlmda.h"
#include "ff/echarge.h"
#include "ff/echglj.h"
#include "ff/elec.h"
#include "ff/ennintermol.h"
#include "ff/evalence.h"
#include "ff/evdw.h"
#include "ff/hippo/echgtrn.h"
#include "ff/hippo/edisp.h"
#include "ff/hippo/emplar.h"
#include "ff/hippo/empole.h"
#include "ff/hippo/epolar.h"
#include "ff/ost.h"
#include "ff/hippo/erepel.h"
#include "ff/molecule.h"
#include "ff/nblist.h"
#include "ff/pmestream.h"
#include "ff/potent.h"
#include "ff/tbias.h"
#include "md/rattle.h"
#include "nn/nn.h"
#include <tinker/detail/mplpot.hh>
#include <tinker/detail/polpot.hh>

namespace tinker {
static bool ecore_val;
static bool ecore_vdw;
static bool ecore_ele;
static bool ecore_nnintermol;

static bool amoeba_emplar(int vers)
{
   if (vers & calc::analyz)
      return false;
   return useEmplar();
}

static bool hippo_emplar(int vers)
{
   if (vers & calc::analyz)
      return false;
   return useEmplarChgpen();
}

static bool amoeba_empole(int vers)
{
   if (mplpot::use_chgpen)
      return false;
   if (amoeba_emplar(vers))
      return false;
   return use(Potent::MPOLE);
}

static bool amoeba_epolar(int vers)
{
   if (mplpot::use_chgpen and not polpot::use_tholed) // HIPPO Polarization
      return false;
   if (amoeba_emplar(vers) or hippo_emplar(vers)) // the latter also AMOEBA Plus
      return false;
   return use(Potent::POLAR);
}

static bool amoeba_echglj(int vers)
{
   if (rc_flag & calc::analyz)
      return false;
   if (vers & calc::analyz)
      return false;
   return echgljAvailable();
}

static bool amoeba_echarge(int vers)
{
   if (amoeba_echglj(vers))
      return false;
   return use(Potent::CHARGE);
}

static bool amoeba_evdw(int vers)
{
   if (amoeba_echglj(vers))
      return false;
   return use(Potent::VDW);
}

static bool hippo_empole(int vers)
{
   if (not mplpot::use_chgpen)
      return false;
   if (hippo_emplar(vers))
      return false;
   return use(Potent::MPOLE);
}

static bool hippo_epolar(int vers)
{
   if (not mplpot::use_chgpen)
      return false;
   if (polpot::use_tholed) // AMOEBA Plus Polarization
      return false;
   if (hippo_emplar(vers))
      return false;
   return use(Potent::POLAR);
}

static bool hippo_echgtrn(int vers)
{
   if (hippo_emplar(vers))
      return false;
   return use(Potent::CHGTRN);
}

static bool ennintermol(int vers)
{
   if (use(Potent::NNMET))
      return true;
   return false;
}

// Evaluates the energy terms selected by tsflag and tsconfig, without zeroing or
// reducing the buffers.
static void energy_core(int vers, bool dlonly, unsigned tsflag, const TimeScaleConfig& tsconfig)
{
#define tscfg(x, f) fts(x, f, tsflag, tsconfig)

   pmeStreamStartRecord(use_pme_stream);

   vers = vers & calc::vmask;

   // On a step that keeps the energy only for its lambda derivatives
   // (calc::dlmda_only), a term whose lambda derivative is not taken now, such
   // as one with a flat map, runs without its energy, as on a plain dynamics
   // step.
   auto tvers = [&](bool driven) { return (dlonly and not driven) ? (vers & ~calc::energy) : vers; };
   const bool vdl = vdlmdaActive();
   const bool epdl = edlmdaActive() or pdlmdaActive();
   const int vval = tvers(false);

   ecore_val = false;
   ecore_vdw = false;
   ecore_ele = false;
   ecore_nnintermol = false;

   if (pltfm_config & Platform::CUDA) {
      bool calc_val = use(Potent::BOND) or use(Potent::ANGLE) or use(Potent::STRBND) or use(Potent::UREY)
         or use(Potent::OPBEND) or use(Potent::IMPROP) or use(Potent::IMPTORS) or use(Potent::TORSION)
         or use(Potent::PITORS) or use(Potent::STRTOR) or use(Potent::ANGTOR) or use(Potent::TORTOR)
         or use(Potent::NNVAL);
      if (calc_val and tscfg("evalence", ecore_val))
         evalence(vval);
   } else {
      // bonded terms

      if (use(Potent::BOND))
         if (tscfg("ebond", ecore_val))
            ebond(vval);
      if (use(Potent::ANGLE))
         if (tscfg("eangle", ecore_val))
            eangle(vval);
      if (use(Potent::STRBND))
         if (tscfg("estrbnd", ecore_val))
            estrbnd(vval);
      if (use(Potent::UREY))
         if (tscfg("eurey", ecore_val))
            eurey(vval);
      if (use(Potent::OPBEND))
         if (tscfg("eopbend", ecore_val))
            eopbend(vval);
      if (use(Potent::IMPROP))
         if (tscfg("eimprop", ecore_val))
            eimprop(vval);
      if (use(Potent::IMPTORS))
         if (tscfg("eimptor", ecore_val))
            eimptor(vval);
      if (use(Potent::TORSION))
         if (tscfg("etors", ecore_val))
            etors(vval);
      if (use(Potent::PITORS))
         if (tscfg("epitors", ecore_val))
            epitors(vval);
      if (use(Potent::STRTOR))
         if (tscfg("estrtor", ecore_val))
            estrtor(vval);
      if (use(Potent::ANGTOR))
         if (tscfg("eangtor", ecore_val))
            eangtor(vval);
      if (use(Potent::TORTOR))
         if (tscfg("etortor", ecore_val))
            etortor(vval);
   }

   // the torsional bias, a term of its own on every platform
   if (use(Potent::TBIAS))
      if (tscfg("etbias", ecore_val))
         etbias(vval);

   // the geometric restraints, restrain-* and RESTRAIN-CV, all on collective
   // variables
   if (colvarActive())
      if (tscfg("ecolvar", ecore_val))
         ecolvar(tvers(cvdlmdaActive()));

   // non-bonded terms

   if (ennintermol(vers))
      if (tscfg("ennintermol", ecore_nnintermol))
         ennintermol_cu(tvers(nndlmdaActive()));

   if (amoeba_evdw(vers))
      if (tscfg("evdw", ecore_vdw))
         evdw(tvers(vdl));

   if (amoeba_echarge(vers))
      if (tscfg("echarge", ecore_ele))
         echarge(tvers(edlmdaActive()));
   if (amoeba_echglj(vers))
      if (tscfg("echglj", ecore_ele)) {
         ecore_vdw = true;
         echglj(tvers(edlmdaActive() or vdl));
      }

   if (amoeba_empole(vers))
      if (tscfg("empole", ecore_ele))
         empole(tvers(epdl));
   if (amoeba_epolar(vers))
      if (tscfg("epolar", ecore_ele)) {
         if (use_epdt)
            epolar_dt(tvers(epdl));
         else
            epolar(tvers(epdl));
      }
   if (amoeba_emplar(vers))
      if (tscfg("emplar", ecore_ele))
         emplar(tvers(epdl));

   if (hippo_emplar(vers))
      if (tscfg("emplarChgpen", ecore_ele))
         emplarChgpen(tvers(epdl));
   if (hippo_empole(vers))
      if (tscfg("empoleChgpen", ecore_ele))
         empoleChgpen(tvers(epdl));
   if (hippo_epolar(vers))
      if (tscfg("epolarChgpen", ecore_ele))
         epolarChgpen(tvers(epdl));
   if (hippo_echgtrn(vers))
      if (tscfg("echgtrn", ecore_ele))
         echgtrn(tvers(epdl));
   if (use(Potent::DISP))
      if (tscfg("edisp", ecore_vdw))
         edisp(tvers(vdl));
   if (use(Potent::REPULS))
      if (tscfg("erepel", ecore_vdw))
         erepel(tvers(vdl));

   if (amoeba_evdw(vers))
      if (tscfg("evdw", ecore_vdw))
         evdwFinish();

   pmeStreamFinishWait(use_pme_stream and not static_cast<bool>(vers & calc::analyz));

#undef tscfg
}
}

#include "ff/amoeba/induce.h"
#include "ff/elec.h"
#include "ff/hippo/cflux.h"
#include "ff/hippo/expol.h"
#include "ff/pme.h"
#include "ff/pyramid.h"
#include "math/zero.h"

namespace tinker {
inline namespace v1 {
// device and host resources
struct DHRc
{
   EnergyBufferTraits::type e_val;
   EnergyBufferTraits::type e_vdw;
   EnergyBufferTraits::type e_ele;
   EnergyBufferTraits::type e_nnintermol;
   EnergyBufferTraits::type dedl;
   EnergyBufferTraits::type d2edl2;
   VirialBufferTraits::type v_val[VirialBufferTraits::N];
   VirialBufferTraits::type v_vdw[VirialBufferTraits::N];
   VirialBufferTraits::type v_ele[VirialBufferTraits::N];
   VirialBufferTraits::type v_nnintermol[VirialBufferTraits::N];
   VirialBufferTraits::type dvirdl[VirialBufferTraits::N];
};

static DHRc ev_hobj;
static DHRc* ev_dptr;
}

void energy(int vers, unsigned tsflag, const TimeScaleConfig& tsconfig)
{
   // A dynamics step that keeps the energy only for its lambda derivatives
   // needs neither the energy of the terms lambda does not drive now nor the
   // energy totals. The flag is not an energy version, so it comes off first.
   const bool dlonly = (vers & calc::dlmda_only) and (vers & calc::energy) and use_dlmda;
   vers &= ~calc::dlmda_only;

   // The terms were never set up, so their arrays are whatever an earlier
   // session left behind; an integrator asks for an energy here as it starts.
   if (not useEnergyData())
      return;

   // Nothing derived from the coordinates carries over from an earlier call.
   ++xyz_epoch;

   // Whichever method owns the main lambda drives the sub-lambda maps.
   if (use_mainlmda)
      mapSubLambda();
   // The charges follow lambda on the main stream, before the PME stream of
   // energy_core() sets off with them, once for the retries too.
   pchgEnsureElec();

   zeroEGV(vers);
   energy_core(vers, dlonly, tsflag, tsconfig);
   // If the induced dipoles failed to converge, the atoms have been wiggled;
   // recompute every term at the new positions.
   while (induceWiggleRetry()) {
      zeroEGV(vers);
      energy_core(vers, dlonly, tsflag, tsconfig);
   }

   auto rc_a = rc_flag & calc::analyz;
   auto do_e = vers & calc::energy;
   auto do_v = vers & calc::virial;
   auto do_g = vers & calc::grad;
   const int dvers = lmdaDerivVers(vers, use_dlmda);

   bool must_wait = false;
   ev_hobj.e_val = 0;
   ev_hobj.e_vdw = 0;
   ev_hobj.e_ele = 0;
   ev_hobj.e_nnintermol = 0;
   ev_hobj.dedl = 0;
   ev_hobj.d2edl2 = 0;
   if (do_e) {
      if (!rc_a and not dlonly) {
         size_t bufsize = bufferSize();
         if (ecore_val) {
            must_wait = true;
            reduceSumOnDevice(&ev_dptr->e_val, eng_buf, bufsize, g::q0);
         }
         if (ecore_vdw and eng_buf_vdw) {
            must_wait = true;
            reduceSumOnDevice(&ev_dptr->e_vdw, eng_buf_vdw, bufsize, g::q0);
         }
         if (ecore_ele and eng_buf_elec) {
            must_wait = true;
            reduceSumOnDevice(&ev_dptr->e_ele, eng_buf_elec, bufsize, g::q0);
         }
         if (ecore_nnintermol and eng_buf_nnintermol) {
            must_wait = true;
            reduceSumOnDevice(&ev_dptr->e_nnintermol, eng_buf_nnintermol, bufsize, g::q0);
         }
      }
      if ((dvers & calc::energy_dlmda1) and dedl_buf) {
         must_wait = true;
         reduceSumOnDevice(&ev_dptr->dedl, dedl_buf, bufferSize(), g::q0);
      }
      if ((dvers & calc::energy_dlmda2) and d2edl2_buf) {
         must_wait = true;
         reduceSumOnDevice(&ev_dptr->d2edl2, d2edl2_buf, bufferSize(), g::q0);
      }
   }

   zeroOnHost(ev_hobj.v_val);
   zeroOnHost(ev_hobj.v_vdw);
   zeroOnHost(ev_hobj.v_ele);
   zeroOnHost(ev_hobj.v_nnintermol);
   zeroOnHost(ev_hobj.dvirdl);
   if (do_v) {
      if (!rc_a) {
         size_t bufsize = bufferSize();
         if (ecore_val) {
            must_wait = true;
            reduceSum2OnDevice(ev_dptr->v_val, vir_buf, bufsize, g::q0);
         }
         if (ecore_vdw and vir_buf_vdw) {
            must_wait = true;
            reduceSum2OnDevice(ev_dptr->v_vdw, vir_buf_vdw, bufsize, g::q0);
         }
         if (ecore_ele and vir_buf_elec) {
            must_wait = true;
            reduceSum2OnDevice(ev_dptr->v_ele, vir_buf_elec, bufsize, g::q0);
         }
         if (ecore_nnintermol and vir_buf_nnintermol) {
            must_wait = true;
            reduceSum2OnDevice(ev_dptr->v_nnintermol, vir_buf_nnintermol, bufsize, g::q0);
         }
      }
      if ((dvers & calc::virial_dlmda) and dvirdl_buf) {
         must_wait = true;
         reduceSum2OnDevice(ev_dptr->dvirdl, dvirdl_buf, bufferSize(), g::q0);
      }
   }
   // a degenerate pyramid triple: the flag is read along with the energies
   // where they are read back, and an analysis, which may compute a
   // gradient alone, reads it with a wait of its own; a gradient alone in
   // dynamics or minimization never waits for it
   const int* pyr_bad = pyramidBadFlag();
   int pyr_bad_host = 0;
   if (must_wait) {
      deviceMemoryCopyoutBytesAsync(&ev_hobj, ev_dptr, sizeof(DHRc), g::q0);
      if (pyr_bad)
         deviceMemoryCopyoutBytesAsync(&pyr_bad_host, pyr_bad, sizeof(int), g::q0);
      waitFor(g::q0);
   } else if (pyr_bad and rc_a) {
      deviceMemoryCopyoutBytesAsync(&pyr_bad_host, pyr_bad, sizeof(int), g::q0);
      waitFor(g::q0);
   }
   pyramidCheckBad(pyr_bad_host);
   if (do_e) {
      if (!rc_a and not dlonly) {
         if (ecore_val) {
            energy_valence += toFloatingPoint<energy_prec>(ev_hobj.e_val);
         }
         if (ecore_vdw and eng_buf_vdw) {
            energy_vdw += toFloatingPoint<energy_prec>(ev_hobj.e_vdw);
         }
         if (ecore_ele and eng_buf_elec) {
            energy_elec += toFloatingPoint<energy_prec>(ev_hobj.e_ele);
         }
         if (ecore_nnintermol and eng_buf_nnintermol) {
            energy_nnintermol += toFloatingPoint<energy_prec>(ev_hobj.e_nnintermol);
         }
      }
      if ((dvers & calc::energy_dlmda1) and dedl_buf) {
         dedl += toFloatingPoint<energy_prec>(ev_hobj.dedl);
      }
      if ((dvers & calc::energy_dlmda2) and d2edl2_buf) {
         d2edl2 += toFloatingPoint<energy_prec>(ev_hobj.d2edl2);
      }
      // a step that keeps only the lambda derivatives leaves esum at zero for
      // the bias, and esum_epoch behind
      if (not dlonly) {
         esum = energy_valence + energy_vdw + energy_elec + energy_nnintermol;
         esum_epoch = xyz_epoch;
      }
   }
   if (do_v) {
      if (!rc_a) {
         if (ecore_val) {
            virial_prec vval[VirialBufferTraits::N], v2val[9];
            for (int iv = 0; iv < (int)VirialBufferTraits::N; ++iv)
               vval[iv] = toFloatingPoint<virial_prec>(ev_hobj.v_val[iv]);
            virialReshape(v2val, vval);
            for (int iv = 0; iv < 9; ++iv)
               virial_valence[iv] += v2val[iv];
         }
         if (ecore_vdw and vir_buf_vdw) {
            virial_prec vvdw[VirialBufferTraits::N], v2vdw[9];
            for (int iv = 0; iv < (int)VirialBufferTraits::N; ++iv)
               vvdw[iv] = toFloatingPoint<virial_prec>(ev_hobj.v_vdw[iv]);
            virialReshape(v2vdw, vvdw);
            for (int iv = 0; iv < 9; ++iv)
               virial_vdw[iv] += v2vdw[iv];
         }
         if (ecore_ele and vir_buf_elec) {
            virial_prec vele[VirialBufferTraits::N], v2ele[9];
            for (int iv = 0; iv < (int)VirialBufferTraits::N; ++iv)
               vele[iv] = toFloatingPoint<virial_prec>(ev_hobj.v_ele[iv]);
            virialReshape(v2ele, vele);
            for (int iv = 0; iv < 9; ++iv)
               virial_elec[iv] += v2ele[iv];
         }
         if (ecore_nnintermol and vir_buf_nnintermol) {
            virial_prec vnn[VirialBufferTraits::N], v2nn[9];
            for (int iv = 0; iv < (int)VirialBufferTraits::N; ++iv)
               vnn[iv] = toFloatingPoint<virial_prec>(ev_hobj.v_nnintermol[iv]);
            virialReshape(v2nn, vnn);
            for (int iv = 0; iv < 9; ++iv)
               virial_nnintermol[iv] += v2nn[iv];
         }
      }
      if ((dvers & calc::virial_dlmda) and dvirdl_buf) {
         virial_prec vdl[VirialBufferTraits::N], v2dl[9];
         for (int iv = 0; iv < (int)VirialBufferTraits::N; ++iv)
            vdl[iv] = toFloatingPoint<virial_prec>(ev_hobj.dvirdl[iv]);
         virialReshape(v2dl, vdl);
         for (int iv = 0; iv < 9; ++iv)
            dvirdl[iv] += v2dl[iv];
      }
      for (int iv = 0; iv < 9; ++iv)
         vir[iv] = virial_valence[iv] + virial_vdw[iv] + virial_elec[iv] + virial_nnintermol[iv];
   }
   if (do_g) {
      if (ecore_vdw and gx_vdw)
         sumGradient(gx, gy, gz, gx_vdw, gy_vdw, gz_vdw);
      if (ecore_ele and gx_elec)
         sumGradient(gx, gy, gz, gx_elec, gy_elec, gz_elec);
      if (ecore_nnintermol and gx_nnintermol)
         sumGradient(gx, gy, gz, gx_nnintermol, gy_nnintermol, gz_nnintermol);
   }

   if (use_ost or use_meta) {
      bool ecore_ost = false;
      if (fts("eost", ecore_ost, tsflag, tsconfig))
         eostBias(vers);
   } else if (use_abf) {
      bool ecore_abf = false;
      if (fts("eabf", ecore_abf, tsflag, tsconfig))
         eabfBias(vers);
   }

   // as gradient.f does after the bias, move the gradient on the extra sites
   // of rigid four-site waters to their O-H-H atoms, since the extra sites
   // are not degrees of freedom, along with its lambda derivative
   if (do_g) {
      rattleWater4Grad(gx, gy, gz);
      if (dvers & calc::grad_dlmda)
         rattleWater4Grad(dfdlx, dfdly, dfdlz);
   }
}

void energy(int vers)
{
   energy(vers, 1, defaultTSConfig());
}
}

namespace tinker {
bool useEnergyData()
{
   return rc_flag & calc::vmask;
}

void energyData(RcOp op)
{
   if (not useEnergyData())
      return;

   RcMan egv42{egvData, op};

   // bonded terms

   RcMan ennvalence42{ennvalenceData, op};
   RcMan ebond42{ebondData, op};
   RcMan eangle42{eangleData, op};
   RcMan estrbnd42{estrbndData, op};
   RcMan eurey42{eureyData, op};
   RcMan eopbend42{eopbendData, op};
   RcMan eimprop42{eimpropData, op};
   RcMan eimptor42{eimptorData, op};
   RcMan etors42{etorsData, op};
   RcMan epitors42{epitorsData, op};
   RcMan estrtor42{estrtorData, op};
   RcMan eangtor42{eangtorData, op};
   RcMan etortor42{etortorData, op};
   RcMan etbias42{etbiasData, op};

   // misc. terms

   RcMan colvar42{colvarData, op};

   // non-bonded terms

   RcMan ennmetal42{ennmetalData, op};

   RcMan dlmda42{dlmdaData, op};
   RcMan eost42{eostData, op};
   RcMan eabf42{eabfData, op};
   RcMan lmdawin42{lmdaWinData, op};
   RcMan ti42{thermintData, op};
   RcMan fep42{efepData, op};
   RcMan vdwsSoftcore42{vdwSoftcoreData, op};
   // The lambda-derivative channels each sub-lambda's terms share.
   RcMan lmdaChannels42{lmdaChannelsData, op};
   RcMan evdw42{evdwData, op};

   // Must call elecData() before any electrostatics routine.

   RcMan elec42{elecData, op};
   RcMan pme42{pmeData, op};

   RcMan echarge42{echargeData, op};
   // Must follow evdw_data() and echarge_data().
   RcMan echglj42{echgljData, op};

   // Must precede empoleData() and epolarData(), which decide whether their
   // terms run at all from useEmplar().
   RcMan emplar42{emplarData, op};
   RcMan emdt42{emdtData, op};
   RcMan empole42{empoleData, op};
   RcMan epolar42{epolarData, op};

   // HIPPO
   RcMan cflux43{cfluxData, op};
   RcMan emplar43{emplarChgpenData, op};
   RcMan empole43{empoleChgpenData, op};
   RcMan epolar43{epolarChgpenData, op};
   RcMan expol42{expolData, op};
   RcMan echgtrn42{echgtrnData, op};
   RcMan erepel42{erepelData, op};
   RcMan edisp42{edispData, op};

   // Must call fftData() after all of the electrostatics routines.
   RcMan fft42{fftData, op};
}

bool useEnergyVdw()
{
   bool ans = false;

   // AMOEBA
   ans = ans or use(Potent::VDW);

   // HIPPO
   ans = ans or use(Potent::DISP);
   ans = ans or use(Potent::REPULS);

   return ans;
}

bool useEnergyElec()
{
   bool ans = false;

   // AMOEBA
   ans = ans or use(Potent::CHARGE);
   ans = ans or use(Potent::MPOLE);
   ans = ans or use(Potent::POLAR);

   // HIPPO
   ans = ans or use(Potent::CHGTRN);

   return ans;
}

bool useEnergyINN()
{
   bool ans = false;

   ans = ans or use(Potent::NNMET);

   return ans;
}
}

namespace tinker {
void egvData(RcOp op)
{
   auto rc_a = rc_flag & calc::analyz;
   const int dlmask = lmdaDerivMask(rc_flag, use_dlmda);

   if (op & RcOp::DEALLOC) {
      deviceMemoryDeallocate(ev_dptr);
      ev_dptr = nullptr;
   }

   if (op & RcOp::ALLOC) {
      deviceMemoryAllocateBytes((void**)(&ev_dptr), sizeof(DHRc));
      // energy() copies the whole struct back but reads only the fields it
      // reduced; zeroed, the rest is defined for memory checkers too
      deviceMemoryZeroBytesAsync(ev_dptr, sizeof(DHRc), g::q0);
      waitFor(g::q0);
   }

   if (rc_flag & calc::energy) {
      if (op & RcOp::DEALLOC) {
         if (!rc_a) {
            darray::deallocate(eng_buf);
            if (useEnergyVdw())
               darray::deallocate(eng_buf_vdw);
            if (useEnergyElec())
               darray::deallocate(eng_buf_elec);
            if (useEnergyINN())
               darray::deallocate(eng_buf_nnintermol);
            if (dlmask & calc::energy_dlmda1)
               darray::deallocate(dedl_buf);
            if (dlmask & calc::energy_dlmda2)
               darray::deallocate(d2edl2_buf);
         }
      }

      if (op & RcOp::ALLOC) {
         zeroOnHost(eng_buf, eng_buf_vdw, eng_buf_elec, eng_buf_nnintermol, dedl_buf, d2edl2_buf);
         if (!rc_a) {
            auto sz = bufferSize();
            darray::allocate(sz, &eng_buf);
            if (useEnergyVdw())
               darray::allocate(sz, &eng_buf_vdw);
            if (useEnergyElec())
               darray::allocate(sz, &eng_buf_elec);
            if (useEnergyINN())
               darray::allocate(sz, &eng_buf_nnintermol);
            if (dlmask & calc::energy_dlmda1)
               darray::allocate(sz, &dedl_buf);
            if (dlmask & calc::energy_dlmda2)
               darray::allocate(sz, &d2edl2_buf);
         }
      }
   }

   if (rc_flag & calc::virial) {
      if (op & RcOp::DEALLOC) {
         if (!rc_a) {
            darray::deallocate(vir_buf);
            if (useEnergyVdw())
               darray::deallocate(vir_buf_vdw);
            if (useEnergyElec())
               darray::deallocate(vir_buf_elec);
            if (useEnergyINN())
               darray::deallocate(vir_buf_nnintermol);
         }
         if (dlmask & calc::virial_dlmda)
            darray::deallocate(dvirdl_buf);
      }

      if (op & RcOp::ALLOC) {
         zeroOnHost(vir_buf, vir_buf_vdw, vir_buf_elec, vir_buf_nnintermol, dvirdl_buf);
         if (!rc_a) {
            auto sz = bufferSize();
            darray::allocate(sz, &vir_buf);
            if (useEnergyVdw())
               darray::allocate(sz, &vir_buf_vdw);
            if (useEnergyElec())
               darray::allocate(sz, &vir_buf_elec);
            if (useEnergyINN())
               darray::allocate(sz, &vir_buf_nnintermol);
         }
         if (dlmask & calc::virial_dlmda)
            darray::allocate(bufferSize(), &dvirdl_buf);
      }
   }

   if (rc_flag & calc::grad) {
      if (op & RcOp::DEALLOC) {
         darray::deallocate(gx, gy, gz);
         if (useEnergyVdw())
            darray::deallocate(gx_vdw, gy_vdw, gz_vdw);
         if (useEnergyElec())
            darray::deallocate(gx_elec, gy_elec, gz_elec);
         if (useEnergyINN())
            darray::deallocate(gx_nnintermol, gy_nnintermol, gz_nnintermol);
         if (dlmask & (calc::grad_dlmda | calc::virial_dlmda))
            darray::deallocate(dfdlx, dfdly, dfdlz);
      }

      if (op & RcOp::ALLOC) {
         zeroOnHost(gx, gy, gz, gx_vdw, gy_vdw, gz_vdw, gx_elec, gy_elec, gz_elec, gx_nnintermol, gy_nnintermol,
            gz_nnintermol, dfdlx, dfdly, dfdlz);
         darray::allocate(n, &gx, &gy, &gz);
         if (useEnergyVdw())
            darray::allocate(n, &gx_vdw, &gy_vdw, &gz_vdw);
         if (useEnergyElec())
            darray::allocate(n, &gx_elec, &gy_elec, &gz_elec);
         if (useEnergyINN())
            darray::allocate(n, &gx_nnintermol, &gy_nnintermol, &gz_nnintermol);
         if (dlmask & (calc::grad_dlmda | calc::virial_dlmda))
            darray::allocate(n, &dfdlx, &dfdly, &dfdlz);
      }
   }
}
}
