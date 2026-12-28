#include "ff/dlmda.h"
#include "ff/ost.h"
#include "ff/eost.h"
#include "ff/watermc.h"
#include "ff/eabf.h"
#include "ff/ethrmint.h"
#include "ff/efep.h"
#include "ff/tbias.h"
#include "ff/amoeba/induce.h"
#include "ff/atom.h"
#include "ff/colvar.h"
#include "ff/egvop.h"
#include "ff/elec.h"
#include "ff/energy.h"
#include "ff/evdw.h"
#include "ff/nblist.h"
#include "ff/potent.h"
#include "math/const.h"
#include "math/random.h"
#include "tool/darray.h"
#include "tool/error.h"
#include "tool/externfunc.h"
#include "tool/ioprint.h"
#include <tinker/detail/bath.hh>
#include <tinker/detail/dlmda.hh>
#include <tinker/detail/mplpot.hh>
#include <tinker/detail/mutant.hh>
#include <tinker/detail/units.hh>
#include <tinker/routines.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <vector>

namespace tinker {
// The forces of the step, which the gradient of an orthogonal space tempering
// trial of lmdaMonte overwrites; allocated at the first such trial.
static grad_prec *gx_lmdamc, *gy_lmdamc, *gz_lmdamc;

void dlmdaData(RcOp op)
{
   // for whichever system is going away
   if ((op & RcOp::DEALLOC) and gx_lmdamc) {
      darray::deallocate(gx_lmdamc, gy_lmdamc, gz_lmdamc);
      gx_lmdamc = nullptr;
      gy_lmdamc = nullptr;
      gz_lmdamc = nullptr;
   }

   if ((op & RcOp::DEALLOC) and rdt_group) {
      darray::deallocate(rdt_group);
      rdt_group = nullptr;
   }

   // the mutation groups, read by the relative schedule and the neural network
   // coupling of the ligand
   if (mutant::nmut == 0)
      return;

   if (op & RcOp::ALLOC)
      darray::allocate(n, &rdt_group);

   if (op & RcOp::INIT) {
      std::vector<int> group(n);
      for (int i = 0; i < n; ++i)
         group[i] = mutant::mutg[i];
      darray::copyin(g::q0, n, rdt_group, group.data());
      waitFor(g::q0);
   }
}

void dlmdaData2(RcOp op)
{
   if (op & RcOp::INIT) {
      bool lambda_dynamics = use_dlmda or use_ost or use_meta or use_ti or use_abf or use_fep or use_epdt //
         or use_rel;
      if (lambda_dynamics and not(pltfm_config & Platform::CUDA))
         TINKER_THROW("LAMBDA  --  Lambda dynamics requires the CUDA platform");
   }
}

// Parses a Fortran character*3 map selector into an Lmdamap value.
static Lmdamap lmdamapFrom(const char* s)
{
   // s is a Fortran character*3 buffer (no null terminator).
   if (std::strncmp(s, "EXP", 3) == 0)
      return Lmdamap::EXP;
   if (std::strncmp(s, "INV", 3) == 0)
      return Lmdamap::INV;
   if (std::strncmp(s, "APM", 3) == 0)
      return Lmdamap::APM;
   return Lmdamap::QNT;
}

// Parses a Fortran character*3 theta map selector into a LmdaThMap value.
static LmdaThMap lmdaThMapFrom(const char* s)
{
   // s is a Fortran character*3 buffer (no null terminator).
   if (std::strncmp(s, "SIN", 3) == 0)
      return LmdaThMap::SIN;
   return LmdaThMap::TRI;
}

// Parses a Fortran character*4 leg selector into a RelStage value.
static RelStage relStageFrom(const char* s)
{
   // s is a Fortran character*4 buffer (no null terminator).
   if (std::strncmp(s, "LIG1", 4) == 0)
      return RelStage::LIG1;
   if (std::strncmp(s, "LIG2", 4) == 0)
      return RelStage::LIG2;
   return RelStage::VDWM;
}

// dlambda.f:grpscale. The environment is unscaled and the coupled ligand
// carries the coupling value, for the electrostatic coupling at elam and the
// neural network coupling at nnlam; on the staged relative schedule the other
// ligand is uncoupled, and below the morph ligand 2 is the coupled one.
GrpScale grpScale(double lmda)
{
   GrpScale c;
   c.s[0] = 1;
   c.ds[0] = 0;
   c.s[1] = lmda;
   c.ds[1] = 1;
   c.s[2] = 0;
   c.ds[2] = 0;
   if (use_rel and relstage == RelStage::LIG2) {
      c.s[1] = 0;
      c.ds[1] = 0;
      c.s[2] = lmda;
      c.ds[2] = 1;
   }
   return c;
}

// A sub-lambda with its derivatives while its lambda derivatives are active,
// zero derivatives otherwise.
static LmdaFn activeChain(bool active, double lmda, double dl, double d2l)
{
   return {lmda, active ? dl : 0, active ? d2l : 0};
}

LmdaFn elecChain()
{
   return activeChain(edlmdaActive(), elam, deldlmda, d2eldlmda2);
}

LmdaFn polarChain()
{
   return activeChain(pdlmdaActive(), plam, dpldlmda, d2pldlmda2);
}

LmdaFn vdwChain()
{
   return activeChain(vdlmdaActive(), vlam, dvldlmda, d2vldlmda2);
}

LmdaFn nnChain()
{
   return activeChain(nndlmdaActive(), nnlam, dnnldlmda, d2nnldlmda2);
}

// one group pair of a scale table, live when it has a scale or a derivative
static void setPairScale(GrpPairScale& c, int i, int k, const LmdaFn& sc)
{
   c.sc[i][k] = sc.f;
   c.dl[i][k] = sc.d1;
   c.d2l[i][k] = sc.d2;
   if (sc.f != 0 or sc.d1 != 0 or sc.d2 != 0)
      c.live |= 1u << (3 * i + k);
}

// The single topology pair scale at sub-lambda v: the product of the two
// group scales, carried to the main lambda, so a pair inside a charging ligand
// goes as lambda squared.
static GrpPairScale grpPairScale(const LmdaFn& v)
{
   const GrpScale g = grpScale(v.f);
   const double dl = v.d1, d2l = v.d2;
   GrpPairScale c;
   c.live = 0;
   for (int i = 0; i < 3; ++i) {
      for (int k = 0; k < 3; ++k) {
         double dsc = g.ds[i] * g.s[k] + g.s[i] * g.ds[k];
         double d2sc = 2 * g.ds[i] * g.ds[k];
         setPairScale(c, i, k, lmdaChain(g.s[i] * g.s[k], dsc, d2sc, dl, d2l));
      }
   }
   return c;
}

GrpSelfScale grpSelfScale(const GrpPairScale& ps)
{
   GrpSelfScale c;
   for (int g = 0; g < 3; ++g) {
      c.sc[g] = ps.sc[g][g];
      c.dl[g] = ps.dl[g][g];
      c.d2l[g] = ps.d2l[g][g];
   }
   return c;
}

GrpPairScale elecPairScale()
{
   return grpPairScale(elecChain());
}

GrpPairScale ctScale()
{
   return grpPairScale(polarChain());
}

const int* emGroup()
{
   return use_rel ? rdt_group : mut;
}

int hostGroup(int i)
{
   if (mutant::nmut == 0)
      return 0;
   const int g = mutant::mutg[i];
   return use_rel ? g : (g != 0 ? 1 : 0);
}

RdtMask chargeMask()
{
   return (use_rel and relstage == RelStage::LIG2) ? RdtMask::LIGB : RdtMask::LIGA;
}

RdtMask coupledMask()
{
   return static_cast<RdtMask>(static_cast<unsigned>(RdtMask::ENV) | static_cast<unsigned>(chargeMask()));
}

RdtMask elecLiveMask()
{
   // The charging ligand is dead as well when it is held uncharged with no
   // lambda derivative left to take: the VDWM leg, or an absolute vdw leg.
   // Its polarizability counts only with polarization (dlambda.f:eleclive).
   bool dead = elam == 0 and not edlmdaActive()
      and (not use(Potent::POLAR) or (plam == 0 and not pdlmdaActive()));
   return dead ? RdtMask::ENV : coupledMask();
}

RdtMask elecLiveMask(const GrpScale& esc)
{
   auto bits = static_cast<unsigned>(elecLiveMask());
   for (int g = 0; g < 3; ++g)
      if (esc.s[g] == 0 and esc.ds[g] == 0)
         bits &= ~(1u << g);
   return static_cast<RdtMask>(bits);
}

const int* elecDeadGroups()
{
   // A relative leg always annihilates one ligand; otherwise only a dead
   // charging ligand leaves a group out of the mask.
   bool anydead = use_rel or elecLiveMask() == RdtMask::ENV;
   return anydead ? emGroup() : nullptr;
}

LmdaFn lmdaChain(double f, double df, double d2f, double dl, double d2l)
{
   LmdaFn c = {f, df * dl, 0};
   if (use_d2lmda)
      c.d2 = d2f * dl * dl + df * d2l;
   return c;
}

void lmdaPwr(double x, double a, bool do2, double& f, double& df, double& d2f)
{
   f = std::pow(x, a);
   df = 0.0;
   d2f = 0.0;
   if (a != 0.0)
      df = a * std::pow(x, a - 1.0);
   if (do2 and a != 0.0 and a != 1.0)
      d2f = a * (a - 1.0) * std::pow(x, a - 2.0);
}

LmdaFn lmdaPwrChain(double x, double a, double dl, double d2l, bool dodl)
{
   double f, df, d2f;
   lmdaPwr(x, a, dodl and use_d2lmda, f, df, d2f);
   if (not dodl)
      return {f, 0, 0};
   return lmdaChain(f, df, d2f, dl, d2l);
}

LmdaFn lmdaPwrChain(const LmdaFn& v, double a, bool dodl)
{
   return lmdaPwrChain(v.f, a, v.d1, v.d2, dodl);
}

SoftCoreLmda softCoreLmda(double v, double n, double alpha, double m, double p, double dl, double d2l, bool dodl)
{
   // c v^i (1-v)^j with c free of v, skipped when c vanishes, so that a power
   // below zero only meets a zero c at v = 0 or 1
   const double u = 1 - v;
   auto t = [v, u](double c, double i, double j) { return c == 0 ? 0 : c * std::pow(v, i) * std::pow(u, j); };

   SoftCoreLmda s = {};
   s.p0 = std::pow(v, n);
   s.sc = t(alpha, m, p);
   if (not dodl)
      return s;

   // The products of the scale L = v^n and the shift h = alpha v^m (1-v)^p
   // expanded term by term, so that their limits stay right at v = 0 when n or
   // m is below 2 (dlambda.f:grpsoft4).
   const double dl2 = dl * dl;
   const double a = alpha, a2 = alpha * alpha;
   // L h'
   const double lh1 = t(a * m, n + m - 1, p) - t(a * p, n + m, p - 1);
   s.a1 = t(n * dl, n - 1, 0);
   s.b1 = lh1 * dl;
   if (use_d2lmda) {
      // 2 L' h' + L h''
      const double b2 = t(a * m * (2 * n + m - 1), n + m - 2, p) - t(2 * a * p * (n + m), n + m - 1, p - 1)
         + t(a * p * (p - 1), n + m, p - 2);
      // L h'^2
      const double c2 = t(a2 * m * m, n + 2 * m - 2, 2 * p) - t(2 * a2 * m * p, n + 2 * m - 1, 2 * p - 1)
         + t(a2 * p * p, n + 2 * m, 2 * p - 2);
      s.a2 = t(n * (n - 1) * dl2, n - 2, 0) + t(n * d2l, n - 1, 0);
      s.b2 = b2 * dl2 + lh1 * d2l;
      s.c2 = c2 * dl2;
   }
   return s;
}

int vdwMutclsTable()
{
   int table = 0;
   for (int i = 0; i < 3; ++i)
      for (int k = 0; k < 3; ++k)
         table |= (mutant::mutcls[k][i] + 1) << (2 * (3 * i + k));
   return table;
}

LmdaFn lmdaComplement(const LmdaFn& v)
{
   return {1 - v.f, -v.d1, -v.d2};
}

LmdaFn vdwGroupLmda(int ig)
{
   const LmdaFn v = vdwChain();
   return ig == 2 ? lmdaComplement(v) : v;
}

LmdaFn vdwGroupPower(double n, int ig, bool dodl)
{
   return lmdaPwrChain(vdwGroupLmda(ig), n, dodl);
}

void vdwClassWeights(double n, bool dodl, LmdaFn (&w)[3][3])
{
   const LmdaFn v[3] = {{1, 0, 0}, vdwGroupPower(n, 1, dodl), vdwGroupPower(n, 2, dodl)};
   for (int g = 0; g < 3; ++g) {
      for (int k = 0; k < 3; ++k) {
         int c = mutant::mutcls[k][g];
         w[g][k] = (c < 0 ? LmdaFn{0, 0, 0} : v[c]);
      }
   }
}

SoftCoreLmda grpSoftCore(int ig, const SoftCoreParams& sc, bool dodl)
{
   const LmdaFn v = vdwGroupLmda(ig);
   return softCoreLmda(v.f, sc.n, sc.alpha, sc.m, sc.p, v.d1, v.d2, dodl);
}

void grpSoftCores(SoftCoreLmda (*soft)(int, bool), bool dodl, SoftCoreLmda& s1, SoftCoreLmda& s2)
{
   s1 = soft(1, dodl);
   s2 = use_rel ? soft(2, dodl) : s1;
}

void dtNeed(const LmdaFn& w, bool& need0, bool& need1)
{
   bool slope = (w.d1 != 0.0) or (w.d2 != 0.0);
   need1 = (w.f != 0.0) or slope;
   need0 = (w.f != 1.0) or slope;
}

void LmdaBuffer::manage(RcOp op, int flag, bool driven, bool (*active)(), EnergyBuffer* dl1, EnergyBuffer* dl2,
   energy_prec* term1, energy_prec* term2)
{
   const bool rc_a = flag & calc::analyz;

   if (op & RcOp::DEALLOC) {
      if (rc_a and mDl1)
         darray::deallocate(*mDl1, *mDl2);
      if (mDl1) {
         *mDl1 = nullptr;
         *mDl2 = nullptr;
      }
      mDl1 = nullptr;
      mDl2 = nullptr;
      mTerm1 = nullptr;
      mTerm2 = nullptr;
      mActive = nullptr;
      mFlag = 0;
      mMask = 0;
   }

   if (op & RcOp::ALLOC) {
      mDl1 = dl1;
      mDl2 = dl2;
      mTerm1 = term1;
      mTerm2 = term2;
      mActive = active;
      mFlag = flag;

      const int mask = lmdaDerivMask(flag, driven);
      mMask = mask;
      *dl1 = nullptr;
      *dl2 = nullptr;
      if (mask & calc::energy_dlmda1) {
         if (rc_a)
            darray::allocate(bufferSize(), dl1);
         else
            *dl1 = dedl_buf;
      }
      if (mask & calc::energy_dlmda2) {
         if (rc_a)
            darray::allocate(bufferSize(), dl2);
         else
            *dl2 = d2edl2_buf;
      }
   }
}

// The channels a version fills under analysis: none while the term's map is
// flat, since its kernels then run without lambda derivatives.
int LmdaBuffer::channels(int vers) const
{
   if (not(mFlag & calc::analyz) or not mDl1)
      return 0;
   return lmdaDerivVers(vers, mActive()) & mMask;
}

void LmdaBuffer::zero(int vers) const
{
   const int mask = channels(vers);
   if (mask & calc::energy_dlmda1)
      darray::zero(g::q0, bufferSize(), *mDl1);
   if (mask & calc::energy_dlmda2)
      darray::zero(g::q0, bufferSize(), *mDl2);
}

void LmdaBuffer::flush(int vers) const
{
   const int mask = channels(vers);
   if (mask & calc::energy_dlmda1) {
      energy_prec e = energyReduce(*mDl1);
      *mTerm1 += e;
      dedl += e;
   }
   if (mask & calc::energy_dlmda2) {
      energy_prec e = energyReduce(*mDl2);
      *mTerm2 += e;
      d2edl2 += e;
   }
}

static LmdaBuffer lmda_channels[nlmdaterm];

LmdaBuffer& lmdaChannel(LmdaTerm t)
{
   return lmda_channels[static_cast<int>(t)];
}

const LmdaTermInfo* lmdaTerms()
{
   // built on first use, after the Fortran module references are bound
   static const LmdaTermInfo terms[nlmdaterm] = {
      {LmdaTerm::ELEC, +[] { return use(Potent::MPOLE) or use(Potent::CHARGE); }, &use_edlmda, &dlmda::use_edlmda,
         edlmdaActive, &demdl_buf, &d2emdl2_buf, &demdl, &d2emdl2},
      {LmdaTerm::POLAR, +[] { return use(Potent::POLAR) or use(Potent::CHGTRN); }, &use_pdlmda, &dlmda::use_pdlmda,
         pdlmdaActive, &depdl_buf, &d2epdl2_buf, &depdl, &d2epdl2},
      {LmdaTerm::VDW, +[] { return use(Potent::VDW) or use(Potent::REPULS) or use(Potent::DISP); }, &use_vdlmda,
         &dlmda::use_vdlmda, vdlmdaActive, &devdl_buf, &d2evdl2_buf, &devdl, &d2evdl2},
      {LmdaTerm::COLVAR, +[] { return use(Potent::COLVAR); }, &use_cvdlmda, &dlmda::use_cvdlmda, cvdlmdaActive,
         &decvdl_buf, &d2ecvdl2_buf, &decvdl, &d2ecvdl2},
      {LmdaTerm::NN, +[] { return use(Potent::NNMET); }, &use_nndlmda, &dlmda::use_nndlmda, nndlmdaActive,
         &denndl_buf, &d2enndl2_buf, &denndl, &d2enndl2},
   };
   return terms;
}

void lmdaChannelsData(RcOp op)
{
   for (int k = 0; k < nlmdaterm; ++k) {
      const auto& t = lmdaTerms()[k];
      if (t.present()) {
         lmdaChannel(t.term).manage(op, rc_flag, *t.use, t.active, t.dl1, t.dl2, t.term1, t.term2);
      } else if (op & RcOp::ALLOC) {
         // a term this run lacks has no buffers, whatever an earlier setup
         // that stopped before its DEALLOC left in the pointers
         *t.dl1 = nullptr;
         *t.dl2 = nullptr;
      }
   }
}

// E = w*E1 + (1-w)*E0 with the endpoint weight w = plam^epdtexp, so
// dE/dL = w'*(E1-E0) and d2E/dL2 = w''*(E1-E0), with w' and w'' carried to the
// main lambda. Both terms of the second derivative chain rule are proportional
// to E1-E0, so the whole of it collapses onto one scalar per endpoint
// (epolar4.f:epolar4dt).
// The two states of a coupling mixed linearly at the weight w, with the
// slopes of the mix: the environment alone (state 0) and the ligand on the
// active side of the staged schedule coupled to it (state 1), the other ligand
// of a relative run left out of both (dlambda.f:grpscale).
static int couplingPasses(const LmdaFn& w, DtPass out[2])
{
   bool need0, need1;
   dtNeed(w, need0, need1);
   out[0] = {RdtMask::ENV, real(1 - w.f), real(-w.d1), real(-w.d2), need0};
   out[1] = {coupledMask(), real(w.f), real(w.d1), real(w.d2), need1};
   return 2;
}

int dtPasses(DtPass out[2])
{
   return couplingPasses(lmdaPwrChain(polarChain(), epdtexp, true), out);
}

int nnPasses(DtPass out[2])
{
   return couplingPasses(nnChain(), out);
}

void dlmda_mech()
{
   lambda = mutant::lambda;

   use_dlmda = dlmda::use_dlmda;
   use_d2lmda = dlmda::use_d2lmda;
   use_epdt = dlmda::use_epdt;
   use_prst = dlmda::use_prst;
   use_mainlmda = dlmda::use_mainlmda;
   use_rel = mutant::use_rel;

   for (int k = 0; k < nlmdaterm; ++k)
      *lmdaTerms()[k].use = (*lmdaTerms()[k].fortranUse != 0);

   use_epast = use_prst and use_pdlmda;

   // Every multipole run takes the single topology path; a relative one scales
   // each ligand group on its own (grpScale). Unlike use_edlmda, which the
   // numerical lambda derivative switches off around its energies
   // (xtestlmda.cpp:ScopedDlmdaOff), this stays set for the whole run.
   use_emast = use_edlmda;

   epdtexp = dlmda::epdtexp;

   // which lambda-dynamics method owns the main lambda.
   use_ost = dlmda::use_ost;
   use_meta = dlmda::use_meta;
   use_ti = dlmda::use_ti;
   use_fep = dlmda::use_fep;
   use_abf = dlmda::use_abf;
   dlmda::use_ostdyn = use_ost;
   dlmda::use_metadyn = use_meta;
   dlmda::use_abfdyn = use_abf;

   // adaptive lambda bias state shared by OST and ABF; a continued history
   // puts back its step count and lambda particle in the Fortran modules, and
   // lmdaBiasOpen copies them again
   lmdastep = dlmda::lmdastep;
   lmdaintv = dlmda::lmdaintv;
   lmdanpa = dlmda::lmdanpa;
   lmdanpb = dlmda::lmdanpb;
   lmdanpc = dlmda::lmdanpc;
   nlmda = dlmda::nlmda;
   nlmdahist = 0;
   sizelmdahist = 0;
   wlmda = dlmda::wlmda;
   wlmda2 = dlmda::wlmda2;
   lmdaparatio = dlmda::lmdaparatio;
   lmdapbratio = dlmda::lmdapbratio;
   lmdatheta = dlmda::lmdatheta;
   lmdavtheta = dlmda::lmdavtheta;
   lmdathmap = lmdaThMapFrom(dlmda::lmdathmap);
   lmdathalpha = dlmda::lmdathalpha;
   lmdamass = dlmda::lmdamass;
   lmdafric = dlmda::lmdafric;
   lmdakelvin = dlmda::lmdakelvin;
   lmdadt = dlmda::lmdadt;
   use_lmdacv = (dlmda::use_lmdacv != 0);
   lmdacvstd = dlmda::lmdacvstd;
   lmdacvrat = dlmda::lmdacvrat;
   use_lmdahold = (dlmda::use_lmdahold != 0);
   use_lmdalast = (dlmda::use_lmdalast != 0);
   use_lmdamc = (dlmda::use_lmdamc != 0);
   lmdamctrial = dlmda::lmdamctrial;
   lmdamcmove = dlmda::lmdamcmove;
   use_lmdafill = (dlmda::use_lmdafill != 0);
   lmdafillr = dlmda::lmdafillr;
   use_lmdadrop = (dlmda::use_lmdadrop != 0);
   lmdadropf = dlmda::lmdadropf;
   use_lmdakeep = (dlmda::use_lmdakeep != 0);
   lmdakeepn = dlmda::lmdakeepn;
   nlmdamctry = 0;
   nlmdamcacc = 0;

   // dedl is owned by the energy routines and zeroed by zeroEGV each step.
   deffdl = 0;
   lmdaddgdl = 0;
   lmdaavg = 0;
   lmdastd = 0;
   dedlavg = 0;
   dedlstd = 0;
   lmdadeltag = 0;
   deltagkernel = 0;
   deltagsample = 0;

   elmdamap = {lmdamapFrom(dlmda::elmdamap), dlmda::use_elmdamap != 0, dlmda::elmdaexp, dlmda::elmdainvn,
      dlmda::elmdainveps, dlmda::elmdaapmn, dlmda::elmdaapmrho, dlmda::qntelmda0, dlmda::qntelmda1};
   plmdamap = {lmdamapFrom(dlmda::plmdamap), dlmda::use_plmdamap != 0, dlmda::plmdaexp, dlmda::plmdainvn,
      dlmda::plmdainveps, dlmda::plmdaapmn, dlmda::plmdaapmrho, dlmda::qntplmda0, dlmda::qntplmda1};
   vlmdamap = {lmdamapFrom(dlmda::vlmdamap), dlmda::use_vlmdamap != 0, dlmda::vlmdaexp, dlmda::vlmdainvn,
      dlmda::vlmdainveps, dlmda::vlmdaapmn, dlmda::vlmdaapmrho, dlmda::qntvlmda0, dlmda::qntvlmda1};
   cvlmdamap = {lmdamapFrom(dlmda::cvlmdamap), dlmda::use_cvlmdamap != 0, dlmda::cvlmdaexp, dlmda::cvlmdainvn,
      dlmda::cvlmdainveps, dlmda::cvlmdaapmn, dlmda::cvlmdaapmrho, dlmda::qntcvlmda0, dlmda::qntcvlmda1};
   nnlmdamap = {lmdamapFrom(dlmda::nnlmdamap), dlmda::use_nnlmdamap != 0, dlmda::nnlmdaexp, dlmda::nnlmdainvn,
      dlmda::nnlmdainveps, dlmda::nnlmdaapmn, dlmda::nnlmdaapmrho, dlmda::qntnnlmda0, dlmda::qntnnlmda1};

   deldlmda = dlmda::deldlmda;
   dpldlmda = dlmda::dpldlmda;
   dvldlmda = dlmda::dvldlmda;
   d2eldlmda2 = dlmda::d2eldlmda2;
   d2pldlmda2 = dlmda::d2pldlmda2;
   d2vldlmda2 = dlmda::d2vldlmda2;
   // every sub-lambda is read here, from the values the Fortran setup mapped
   elam = mutant::elambda;
   plam = mutant::plambda;
   vlam = mutant::vlambda;
   cvlam = mutant::cvlambda;
   dcvldlmda = dlmda::dcvldlmda;
   d2cvldlmda2 = dlmda::d2cvldlmda2;
   nnlam = mutant::nnlambda;
   dnnldlmda = dlmda::dnnldlmda;
   d2nnldlmda2 = dlmda::d2nnldlmda2;

   relstage = relStageFrom(dlmda::relstage);
   for (int i = 0; i < nrelleg; ++i) {
      use_relstg[i] = (dlmda::use_relstg[i] != 0);
      relstglo[i] = dlmda::relstglo[i];
      relstghi[i] = dlmda::relstghi[i];
   }
}

void avgstd(const std::vector<double>& v, int begin, int count, double& avg, double& sd)
{
   if (count < 1) {
      avg = 0.0;
      sd = 0.0;
      return;
   }

   // Shifted mean, to keep the sum of squares well conditioned.
   const double k = v[begin];
   double total = 0.0, totalsq = 0.0;
   for (int i = begin; i < begin + count; ++i) {
      double d = v[i] - k;
      total += d;
      totalsq += d * d;
   }
   avg = k + total / (double)count;
   double var = (totalsq - total * total / (double)count) / (double)count;
   sd = std::sqrt(var > 0.0 ? var : 0.0);
}

// depcriteria -- whether the samples of the last interval are converged enough
// to be added to the lambda bias, by comparing their deviation against a
// tolerance with both absolute and relative parts; every interval is accepted
// unless the convergence gate is turned on (dlambda.f:depcriteria).
bool depcriteria(double avg, double sd)
{
   // accept every interval when the gate is off
   if (not use_lmdacv)
      return true;

   // accept only a deviation strictly inside the tolerance
   double tolerance = lmdacvstd + lmdacvrat * std::abs(avg);
   return tolerance > 0.0 && sd / tolerance < 1.0;
}

// Lambda bin index of a lambda value, clamped to the grid (dlambda.f:lmdabin).
int lmdaBin(double lambda)
{
   int b = (int)std::lround(lambda / wlmda) + 1;
   if (b < 1)
      b = 1;
   if (b > nlmda)
      b = nlmda;
   return b;
}

// Divides the lambda sample interval into the phase that propagates the lambda
// particle, the phase that equilibrates at the frozen lambda and the phase that
// averages dU/dlambda at that same fixed lambda, the averaging phase taking
// whatever the other two leave. When OST or ABF samples a moving lambda, the
// lambda particle propagates and every step is averaged over the whole
// interval, so the propagation and averaging phases both span it and there is
// no equilibration (dlambda.f:setlmdaphase).
void setLmdaPhase()
{
   // a moving OST or ABF interval propagates and averages every step
   if (lmdaintv < 1)
      lmdaintv = 1;
   if ((use_ost or use_abf) and not use_lmdahold) {
      lmdanpa = lmdaintv;
      lmdanpb = 0;
      lmdanpc = lmdaintv;
      return;
   }

   // divide a held interval, keeping at least one propagation step and at
   // least two samples to average
   lmdanpa = (int)(lmdaparatio * (double)lmdaintv);
   lmdanpb = (int)(lmdapbratio * (double)lmdaintv);
   lmdanpa = std::max(1, std::min(lmdanpa, lmdaintv - 1));
   lmdanpb = std::max(0, std::min(lmdanpb, lmdaintv - lmdanpa));
   lmdanpc = lmdaintv - lmdanpa - lmdanpb;
   while (lmdanpc < 2 and lmdanpb > 0) {
      lmdanpb -= 1;
      lmdanpc += 1;
   }
   while (lmdanpc < 2 and lmdanpa > 1) {
      lmdanpa -= 1;
      lmdanpc += 1;
   }

   // a one-step interval, which only metadynamics allows, averages its single
   // step, which is also its propagation step
   if (lmdanpc < 1)
      lmdanpc = 1;
}

// Maps theta onto the main lambda, as sine squared or a smoothed triangle, and
// returns dlambda/dtheta. The triangle map is
//    lambda = 1/2 - asin(a*cos(2*theta)) / (2*asin(a))
// which becomes sin(theta)^2 as the sharpness a goes to zero and a triangle
// wave, flat in lambda, as a goes to one. Both maps have period pi in theta
// (dlambda.f:lmdathetamap).
void lmdaThetaMap(double theta, double& lmda, double& dldth)
{
   if (lmdathmap == LmdaThMap::TRI) {
      double alpha = lmdathalpha;
      double asina = std::asin(alpha);
      double costh = std::cos(2.0 * theta);
      lmda = 0.5 - std::asin(alpha * costh) / (2.0 * asina);
      dldth = alpha * std::sin(2.0 * theta) / (asina * std::sqrt(1.0 - alpha * alpha * costh * costh));
   } else {
      double sinth = std::sin(theta);
      lmda = sinth * sinth;
      dldth = std::sin(2.0 * theta);
   }
}

// Inverts the theta map onto the principal branch [0, pi/2]
// (dlambda.f:lmdathetainv).
void lmdaThetaInv(double lmda, double& theta)
{
   double lclip = std::min(1.0, std::max(0.0, lmda));
   if (lmdathmap == LmdaThMap::TRI) {
      double alpha = lmdathalpha;
      double asina = std::asin(alpha);
      double arg = std::sin((1.0 - 2.0 * lclip) * asina) / alpha;
      arg = std::min(1.0, std::max(-1.0, arg));
      theta = 0.5 * std::acos(arg);
   } else {
      theta = std::asin(std::sqrt(lclip));
   }
}

// Langevin propagation of the auxiliary lambda particle in theta space, where
// lambda follows the theta map lmdathmap; it draws the random kick and has
// lmdaLangStep take the step (dlambda.f:lmdalangevin).
void lmdaLangevin()
{
   if (lmdadt <= 0.0)
      return;
   if (lmdamass <= 0.0)
      return;

   // draw the random kick only when the friction puts it to use
   double gauss = 0.0;
   if (lmdafric > 0.0)
      gauss = normal<double>();
   lmdaLangStep(gauss);
}

// The temperature of the lambda particle and of the Monte Carlo lambda trials,
// set by LAMBDA-TEMPERATURE or else the bath temperature; the atoms and every
// free energy estimate stay at the bath temperature, which OST and ABF use
// alone since they average at a held lambda; OST or ABF sampling a moving
// lambda requires the bath temperature (dlambda.f:lmdatemp).
double lmdaTemp()
{
   return lmdakelvin > 0.0 ? lmdakelvin : bath::kelvin;
}

// One Langevin step of the lambda particle in theta space, with the standard
// normal deviate gauss as its random kick. The force on theta is in kcal/mol,
// so the mass is in kcal/mol*ps**2 and the size of the kick follows from the
// thermal energy in kcal/mol (dlambda.f:lmdalangstep).
//
// With friction the step is the leapfrog middle scheme, a full force kick, a
// half drift, the exact friction and noise update and a second half drift,
// which samples a harmonic well in theta at the lambda particle temperature for
// any friction times the time step; above about two over the time step, larger
// friction no longer slows the motion of theta. Without friction the step
// reduces to plain leapfrog.
void lmdaLangStep(double gauss)
{
   // force on theta from dU/dlambda and the theta map derivative
   double lmda, dldth;
   lmdaThetaMap(lmdatheta, lmda, dldth);
   double force = -deffdl * dldth;

   // kick the theta velocity with the force over the full step
   lmdavtheta = lmdavtheta + lmdadt * force / lmdamass;

   // drift theta around the exact friction and noise update of its velocity,
   // or over the full step without friction
   double gamma = std::max(0.0, lmdafric);
   if (gamma > 0.0) {
      double c = std::exp(-gamma * lmdadt);
      double ktm = units::gasconst * lmdaTemp() / lmdamass;
      double sigma = std::sqrt(ktm * (1.0 - c * c));
      lmdatheta = lmdatheta + 0.5 * lmdadt * lmdavtheta;
      lmdavtheta = c * lmdavtheta + sigma * gauss;
      lmdatheta = lmdatheta + 0.5 * lmdadt * lmdavtheta;
   } else {
      lmdatheta = lmdatheta + lmdadt * lmdavtheta;
   }

   // wrap theta into the periodic interval [0,pi). The period is M_PI and not
   // tinker::pi, which is only a float in a mixed precision build.
   constexpr double dpi = M_PI;
   lmdatheta = lmdatheta - dpi * std::floor(lmdatheta / dpi);
   if (lmdatheta >= dpi)
      lmdatheta = 0.0;
   if (lmdatheta < 0.0)
      lmdatheta = 0.0;

   // map theta back to the main lambda
   lmdaThetaMap(lmdatheta, lambda, dldth);
}

// whether an adaptive bias, OST, metadynamics or ABF, moves the main lambda
static bool lmdaBiased()
{
   return use_ost or use_meta or use_abf;
}

// whether the bias averages dU/dlambda, OST or ABF, at a held lambda or, when
// lambda is sampled moving, over every step of the interval
static bool lmdaAvgDedl()
{
   return use_ost or use_abf;
}

// the lambda derivatives of the bias saved this step by eostBias or eabfBias
static void lmdaBiasDerivs()
{
   if (use_ost)
      ostdgdl = bdgdl + bdgdfl * d2edl2;
   if (lmdaAvgDedl())
      lmdaddgdl = lmdadfdl;
}

// elmdaDyn -- advances the adaptive lambda bias by one dynamics step for
// orthogonal space tempering, metadynamics or adaptive biasing force; it builds
// the effective lambda derivative, saves the interval samples, deposits the last
// step or the average of each interval at its end and propagates the lambda
// particle; when the lambda is moved by Monte Carlo trials the particle is left
// alone and lmdaMonte changes the lambda once the step is complete
// (dlambda.f:elmdadyn).
void elmdaDyn()
{
   // the step count of the bias, which a continued history carries on
   lmdastep = lmdastep + 1;
   int im = lmdastep % lmdaintv;
   int isamp = (lmdastep - 1) % lmdaintv;

   // build the effective lambda derivative from the unbiased dedl left behind
   // by the energy call and the bias saved this step by eostBias or eabfBias
   lmdaBiasDerivs();
   if (use_ost)
      deffdl = dedl + ostdgdl - lmdaddgdl;
   else if (use_meta)
      deffdl = dedl + bdgdl;
   else if (use_abf)
      deffdl = dedl - lmdaddgdl;

   // save all values in the interval, but average only after the propagation
   // and equilibration phases; only OST and ABF keep dU/dlambda, which they
   // average at a fixed lambda when held, or over every step of the interval
   // as lambda moves
   lmdallist[isamp] = lambda;
   if (lmdaAvgDedl())
      lmdaflist[isamp] = dedl;

   // deposit one record every lmdaintv steps; an OST or ABF interval is kept only
   // when its samples are converged, and then records the lambda and dU/dlambda
   // of this last step, which the bias acted on since lambda has yet to move, or
   // else the interval averages; metadynamics always records the average lambda
   if (im == 0) {
      int nskip = lmdaintv - lmdanpc;
      avgstd(lmdallist, nskip, lmdanpc, lmdaavg, lmdastd);
      if (lmdaAvgDedl()) {
         avgstd(lmdaflist, nskip, lmdanpc, dedlavg, dedlstd);
         if (depcriteria(dedlavg, dedlstd)) {
            if (use_lmdalast) {
               lmdaavg = lambda;
               dedlavg = dedl;
            }
            if (use_ost)
               ostDeposit(lmdastep);
            if (use_abf)
               abfDeposit(lmdastep);
         }
      } else if (use_meta) {
         metaDeposit(lmdastep);
      }
   }

   // Monte Carlo trials move the lambda in place of the lambda particle
   if (use_lmdamc)
      return;

   // propagate the lambda particle; OST and ABF hold lambda fixed after the
   // propagation phase, which spans the whole interval when lambda is sampled
   // moving
   if (not lmdaAvgDedl() or isamp < lmdanpa)
      lmdaLangevin();
}

// Free energy estimate at lambda lmda from the sampled mean force of the lambda
// bins, and its lambda derivative. An unsampled bin counts as zero mean force
// here, since the estimate uses sampled data only; the bias that drives lambda
// fills those bins instead, via efreeBias (dlambda.f:efreelmda).
void efreeLmda(double lmda, double& eflmda, double& dfdl)
{
   efreeProf(lmda, lmdafmean, eflmda, dfdl);
}

// Free energy at lambda lmda by piecewise-linear integration of the mean force
// profile fprof given at the lambda bin centers, and its lambda derivative
// (dlambda.f:efreeprof).
void efreeProf(double lmda, const std::vector<double>& fprof, double& eflmda, double& dfdl)
{
   eflmda = 0;
   dfdl = 0;
   if (lmda <= 0.0) {
      dfdl = fprof[1];
      return;
   }
   for (int il0 = 1; il0 <= nlmda - 1; ++il0) {
      int il1 = il0 + 1;
      double lmda0 = (double)(il0 - 1) * wlmda;
      double lmda1 = (double)(il1 - 1) * wlmda;
      double fl0 = fprof[il0];
      double fl1 = fprof[il1];
      double slope = (fl1 - fl0) / wlmda;
      if (lmda < lmda1) {
         double xx = lmda - lmda0;
         eflmda += fl0 * xx + 0.5 * slope * xx * xx;
         dfdl = fl0 + slope * xx;
         return;
      }
      eflmda += 0.5 * (fl0 + fl1) * wlmda;
   }
   dfdl = fprof[nlmda];
}

// scratch sampled flags and filled mean force of efreeFill, indexed 1..nlmda
static std::vector<bool> s_fillsamp;
static std::vector<double> s_fillbias;

// Free energy at lambda lmda that the adaptive bias removes, and its lambda
// derivative, from the mean force that drives lambda, in which the unsampled
// bins are filled from the sampled ones within the lambda reach lmdafillr if
// use_lmdafill is set. It is the only route by which filled values reach an
// energy or force, and no free energy estimate may call it. If lmdabKeep() the
// profile is the mean force of the samples that LAMBDA-BIASDROP and
// LAMBDA-BIASKEEPN keep, and a bin holds data when it has a kept sample
// (dlambda.f:efreebias).
void efreeBias(double lmda, double& eflmda, double& dfdl)
{
   // integrate the kept or the full mean force with its weights
   if (lmdabKeep())
      efreeFill(lmda, lmdabmean, lmdabwt, eflmda, dfdl);
   else
      efreeFill(lmda, lmdafmean, lmdafwt, eflmda, dfdl);
}

void efreeFill(double lmda, const std::vector<double>& fprof, const std::vector<double>& fwt, double& eflmda,
   double& dfdl)
{
   // convert the fill reach to a whole number of bins, where the cap at the bin
   // count already reaches across every bin
   int nreach = (int)std::min(lmdafillr / wlmda + 1.0e-6, (double)nlmda);

   // without the fill, or with a reach under one bin, the bias follows the
   // sampled mean force
   if (not use_lmdafill or nreach == 0) {
      efreeProf(lmda, fprof, eflmda, dfdl);
      return;
   }

   // fill the bins without weight, then integrate up to lambda; the scratch
   // profiles keep their storage across calls, as this runs every step
   s_fillsamp.assign(nlmda + 1, false);
   for (int i = 1; i <= nlmda; ++i)
      s_fillsamp[i] = (fwt[i] > 0.0);
   s_fillbias.assign(nlmda + 1, 0.0);
   lmdaFill(nlmda, fprof, s_fillsamp, nreach, s_fillbias);
   efreeProf(lmda, s_fillbias, eflmda, dfdl);
}

// Whether the mean force of a lambda bin comes from data, which is any total
// weight in the bin: an interval sample for the adaptive biasing force, and for
// orthogonal space tempering a saved gaussian centered in the bin for the
// sample mean force, or g kernel support along flambda for the kernel mean
// force, as every gaussian height is positive and both OST kernel builds keep
// the weight; efreeFill applies the same test to the weights of the profile it
// fills, so only the tests call this function (dlambda.f:lmdasampled).
bool lmdaSampled(int ilmda)
{
   return lmdafwt[ilmda] > 0.0;
}

// Copies the sampled mean force fsamp of nbin lambda bins into fbias and fills
// the unsampled bins from sampled bins no more than nreach bins away: a gap
// between two sampled bins at most 2*nreach bins apart, where every bin is
// within reach of data, is interpolated linearly, in a wider gap or past either
// end of the data a bin within reach copies the nearest sampled bin, and any
// other bin is zero. Sampled bins are copied unchanged, so a fully sampled
// profile is reproduced exactly; a reach of at least nbin fills every bin, and a
// reach of zero fills none (dlambda.f:lmdafill).
void lmdaFill(int nbin, const std::vector<double>& fsamp, const std::vector<bool>& sampled, int nreach,
   std::vector<double>& fbias)
{
   // at each sampled bin, fill the unsampled bins below it back to the
   // previous sampled bin, or to the first bin if there is none
   int ilo = 0;
   for (int i = 1; i <= nbin; ++i) {
      if (not sampled[i])
         continue;
      if (ilo != 0 and i - ilo <= 2 * nreach) {
         for (int k = ilo + 1; k < i; ++k) {
            double t = (double)(k - ilo) / (double)(i - ilo);
            fbias[k] = fsamp[ilo] + t * (fsamp[i] - fsamp[ilo]);
         }
      } else {
         for (int k = ilo + 1; k < i; ++k) {
            if (ilo != 0 and k - ilo <= nreach)
               fbias[k] = fsamp[ilo];
            else if (i - k <= nreach)
               fbias[k] = fsamp[i];
            else
               fbias[k] = 0.0;
         }
      }
      fbias[i] = fsamp[i];
      ilo = i;
   }

   // bins past the last sampled bin take its mean force within reach, and with
   // no sampled bin the profile is zero
   for (int k = ilo + 1; k <= nbin; ++k)
      fbias[k] = (ilo != 0 and k - ilo <= nreach) ? fsamp[ilo] : 0.0;
}

// Total free energy change, which efreeLmda integrates over the whole lambda
// range by the trapezoid rule (dlambda.f:efreetot).
double efreeTot()
{
   double tot, dfdl;
   efreeLmda(1.0, tot, dfdl);
   return tot;
}

// Combines the totals (s1,w1,g1) and (s2,w2,g2) of sum, weight and reference
// bias into (s,w,g). Weighted totals are rescaled to the larger reference, whose
// own factor is exactly one, so only nonnegative weights are added. The inputs
// are passed by value, so the result may replace one of them
// (dlambda.f:combaggr).
static void combAggr(double s1, double w1, double g1, double s2, double w2, double g2, bool weighted, double& s,
   double& w, double& g)
{
   if (w1 == 0.0) {
      // an empty total leaves the other one
      s = s2;
      w = w2;
      g = g2;
   } else if (w2 == 0.0) {
      s = s1;
      w = w1;
      g = g1;
   } else if (not weighted) {
      // counted samples add
      s = s1 + s2;
      w = w1 + w2;
      g = 0.0;
   } else {
      const double rt = units::gasconst * bath::kelvin;
      double a1 = 1.0, a2 = 1.0;
      if (g1 >= g2) {
         g = g1;
         a2 = std::exp((g2 - g1) / rt);
      } else {
         g = g2;
         a1 = std::exp((g1 - g2) / rt);
      }
      s = s1 * a1 + s2 * a2;
      w = w1 * a1 + w2 * a2;
   }
}

// Adds the dU/dlambda sample f to the total with sum s and weight w, once or, if
// weighted, with the weight exp(gi/RT) that undoes the bias gi it was deposited
// under. That bias acted on the atoms, so the weight uses the bath temperature.
// The sample is a total of weight one and reference bias gi, so it is combined
// as combAggr combines two totals, which keeps a weighted total relative to the
// largest bias it holds and no weight above one (dlambda.f:addaggr).
static void addAggr(double& s, double& w, double& g, double f, double gi, bool weighted)
{
   combAggr(s, w, g, f, 1.0, gi, weighted, s, w, g);
}

void addBinSample(int ilmda, double f, double g, bool weighted, std::vector<double>& fsum, std::vector<double>& fwt,
   std::vector<double>& gmax, std::vector<double>& fmean)
{
   // add the sample and update the mean force of the bin
   addAggr(fsum[ilmda], fwt[ilmda], gmax[ilmda], f, g, weighted);
   fmean[ilmda] = fsum[ilmda] / fwt[ilmda];
}

bool lmdabKeep()
{
   return use_lmdadrop or use_lmdakeep;
}

// Sets the weight, reference g and mean force of the kept samples in lambda bin
// ilmda from the total stored at the oldest entry of the older half and the
// running total of the newer half; with the older half empty, the bin total is
// the newer half total itself (dlambda.f:lmdabintot).
static void lmdaBinTot(int ilmda)
{
   // an empty bin has no data
   const int first = lmdabfirst[ilmda];
   const int split = lmdabsplit[ilmda];
   if (first == 0) {
      lmdabwt[ilmda] = 0.0;
      lmdabgmax[ilmda] = 0.0;
      lmdabmean[ilmda] = 0.0;
      return;
   }

   // combine the older half total with the newer half total
   double s, w, g;
   if (first == split) {
      s = lmdabbs[ilmda];
      w = lmdabbw[ilmda];
      g = lmdabbg[ilmda];
   } else if (split != 0) {
      combAggr(lmdabsufs[first], lmdabsufw[first], lmdabsufg[first], lmdabbs[ilmda], lmdabbw[ilmda], lmdabbg[ilmda],
         use_ost, s, w, g);
   } else {
      s = lmdabsufs[first];
      w = lmdabsufw[first];
      g = lmdabsufg[first];
   }
   lmdabwt[ilmda] = w;
   lmdabgmax[ilmda] = g;
   lmdabmean[ilmda] = s / w;
}

// Sizes the links and stored totals of the kept history entries to nsize
// entries, keeping the present values and zeroing the rest
// (dlambda.f:growlmdabias).
static void growLmdaBias(int nsize)
{
   lmdabnext.resize(nsize + 1, 0);
   lmdabprev.resize(nsize + 1, 0);
   lmdabsufs.resize(nsize + 1, 0.0);
   lmdabsufw.resize(nsize + 1, 0.0);
   lmdabsufg.resize(nsize + 1, 0.0);
}

// Adds saved history entry ihist, newer than every kept entry, to the mean force
// of the samples the bias keeps, an ABF sample once and an OST sample with the
// weight exp(g/RT) of the bias saved for it in ostghist. The entry is linked as
// the newest of its lambda bin and added to the running total of the newer half
// of the bin. Only lmdaDropUpd calls it, and only if lmdabKeep(), since the
// per-bin queue arrays exist only then (dlambda.f:addlmdabias).
static void addLmdaBias(int ihist)
{
   // grow the links and stored totals along with the history
   const int nsize = (int)lmdabnext.size() - 1;
   if (ihist > nsize)
      growLmdaBias(std::max(2 * nsize, ihist));

   // link the entry after the newest kept entry of its bin, where it starts the
   // newer half if that half is empty
   const int ilmda = lmdaBin(lmdalhist[ihist]);
   const int last = lmdablast[ilmda];
   lmdabnext[ihist] = 0;
   lmdabprev[ihist] = last;
   if (last == 0)
      lmdabfirst[ilmda] = ihist;
   else
      lmdabnext[last] = ihist;
   lmdablast[ilmda] = ihist;
   if (lmdabsplit[ilmda] == 0)
      lmdabsplit[ilmda] = ihist;

   // add the sample to the newer half, weighted by its saved bias for OST, and
   // update the total of the bin
   const double g = use_ost ? ostghist[ihist] : 0.0;
   addAggr(lmdabbs[ilmda], lmdabbw[ilmda], lmdabbg[ilmda], lmdafhist[ihist], g, use_ost);
   lmdaBinTot(ilmda);
}

// Removes saved history entry ihist, the oldest kept entry of its lambda bin,
// from the mean force of the samples the bias keeps. When the older half of the
// bin is empty, the newer half becomes the older half first, so removing an
// entry only moves the start of the older half. Each entry moves into the older
// half at most once, so the cost per removal does not grow with the history on
// average (dlambda.f:sublmdabias).
static void subLmdaBias(int ihist)
{
   // when the older half is empty, move the newer half into it, going from the
   // newest entry back to the oldest and storing at each entry the total from it
   // to the newest entry
   const int ilmda = lmdaBin(lmdalhist[ihist]);
   if (lmdabfirst[ilmda] == lmdabsplit[ilmda]) {
      int j = lmdablast[ilmda];
      lmdabsufs[j] = lmdafhist[j];
      lmdabsufw[j] = 1.0;
      lmdabsufg[j] = use_ost ? ostghist[j] : 0.0;
      for (int i = lmdabprev[j]; i != 0; i = lmdabprev[j]) {
         const double g = use_ost ? ostghist[i] : 0.0;
         combAggr(lmdafhist[i], 1.0, g, lmdabsufs[j], lmdabsufw[j], lmdabsufg[j], use_ost, lmdabsufs[i], lmdabsufw[i],
            lmdabsufg[i]);
         j = i;
      }
      lmdabsplit[ilmda] = 0;
      lmdabbs[ilmda] = 0.0;
      lmdabbw[ilmda] = 0.0;
      lmdabbg[ilmda] = 0.0;
   }

   // unlink the entry from the start of the older half, then update the total of
   // the bin
   const int first = lmdabnext[ihist];
   lmdabfirst[ilmda] = first;
   if (first == 0) {
      lmdablast[ilmda] = 0;
      lmdabsplit[ilmda] = 0;
   } else {
      lmdabprev[first] = 0;
   }
   lmdaBinTot(ilmda);
}

void lmdaDropUpd(bool full)
{
   // nothing changes unless the bias leaves out samples
   if (not lmdabKeep())
      return;

   // count the leading entries saved no later than the cutoff step, where the
   // steps never decrease along the history, so the count moves forward from
   // its last value
   int ndrop = full ? 0 : nlmdadrop;
   if (use_lmdadrop and nlmdahist > 0) {
      const double cut = lmdadropf * (double)lmdaihist[nlmdahist];
      while (ndrop < nlmdahist - 1 and (double)lmdaihist[ndrop + 1] <= cut)
         ++ndrop;
   }

   // leave out every entry but the most recent ones that are kept, a count that
   // also only moves forward as the history grows
   if (use_lmdakeep)
      ndrop = std::max(ndrop, nlmdahist - lmdakeepn);

   // rebuild the kept mean force when asked or before the links exist, and
   // otherwise add every entry saved since the last update and remove the
   // entries the cutoff has passed
   if (full or lmdabfirst.empty()) {
      clearLmdaBias();
      for (int i = ndrop + 1; i <= nlmdahist; ++i)
         addLmdaBias(i);
   } else {
      for (int i = nlmdabadd + 1; i <= nlmdahist; ++i)
         addLmdaBias(i);
      for (int i = nlmdadrop + 1; i <= ndrop; ++i)
         subLmdaBias(i);
   }
   nlmdabadd = nlmdahist;
   nlmdadrop = ndrop;
}

void clearLmdaBias()
{
   // the links between kept entries are needed only once samples can be left
   // out, so without LAMBDA-BIASDROP or LAMBDA-BIASKEEPN they are freed
   freeLmdaBias();
   nlmdadrop = 0;
   nlmdabadd = 0;
   lmdabmean.assign(nlmda + 1, 0.0);
   lmdabwt.assign(nlmda + 1, 0.0);
   lmdabgmax.assign(nlmda + 1, 0.0);
   if (lmdabKeep()) {
      lmdabfirst.assign(nlmda + 1, 0);
      lmdablast.assign(nlmda + 1, 0);
      lmdabsplit.assign(nlmda + 1, 0);
      lmdabbs.assign(nlmda + 1, 0.0);
      lmdabbw.assign(nlmda + 1, 0.0);
      lmdabbg.assign(nlmda + 1, 0.0);
      growLmdaBias(std::max(sizelmdahist, 1));
   }
}

void freeLmdaBias()
{
   lmdabmean.clear();
   lmdabwt.clear();
   lmdabgmax.clear();
   lmdabfirst.clear();
   lmdablast.clear();
   lmdabsplit.clear();
   lmdabbs.clear();
   lmdabbw.clear();
   lmdabbg.clear();
   lmdabnext.clear();
   lmdabprev.clear();
   lmdabsufs.clear();
   lmdabsufw.clear();
   lmdabsufg.clear();
}

// the window position and count as Fortran has laid them out
static void winScalarsFromFortran()
{
   lmdawin = dlmda::lmdawin;
   lmdawineq = dlmda::lmdawineq;
   lmdawinlen = dlmda::lmdawinlen;
   nlmdawin = dlmda::nlmdawin;
}

// whether the current window lies on the window schedule
static bool inWinSchedule()
{
   return not lmdawinend.empty() and lmdawin >= 1 and lmdawin <= nlmdawin;
}

// the last step of the window before window iwin, zero for the first
static int winStart(int iwin)
{
   return iwin > 1 ? lmdawinend[iwin - 2] : 0;
}

void lmdaWinData(RcOp op)
{
   if (op & RcOp::DEALLOC) {
      lmdawinend.clear();
      lmdawinfrac.clear();
      lmdawinlist.clear();
   }

   if (op & RcOp::INIT) {
      winScalarsFromFortran();
      lmdawinratio = dlmda::lmdawinratio;

      // The boundaries wait for the length of the run; lmdaWinFromFortran
      // reads them once the windows are laid out.
      lmdawinend.clear();

      // Only a sequential lambda method has a schedule to adopt.
      if (use_ti or use_fep) {
         lmdawinfrac.assign(dlmda::lmdawinfrac, dlmda::lmdawinfrac + nlmdawin);
         lmdawinlist.assign(dlmda::lmdawinlist, dlmda::lmdawinlist + nlmdawin);
      } else {
         lmdawinfrac.clear();
         lmdawinlist.clear();
      }
   }
}

void lmdaWinFromFortran()
{
   winScalarsFromFortran();
   lmdawinend.assign(dlmda::lmdawinend, dlmda::lmdawinend + nlmdawin);
   lambda = mutant::lambda;
}

void lmdaWinSize(int iwin, int& nlen, int& neq)
{
   // Measure the window against the preceding boundary.
   nlen = lmdawinend[iwin - 1] - winStart(iwin);
   neq = (int)((double)nlen * lmdawinratio);
}

void lmdaWinPhase(int istep, int& iprod)
{
   // No step is in production outside of the window schedule.
   iprod = 0;
   if (not inWinSchedule())
      return;

   // Count the steps taken since the window finished equilibrating.
   iprod = std::max(0, istep - winStart(lmdawin) - lmdawineq);
}

// The bias energy at the current lambda of the methods whose bias follows
// lambda alone, adaptive biasing force and metadynamics, from the history as it
// now stands, where the adaptive biasing force takes the bias mean force, the
// same one eabfBias uses. No saved value is changed (dlambda.f:elmdabias).
static double elmdaBias()
{
   double vbias, slope;
   if (use_abf) {
      efreeBias(lambda, vbias, slope);
      return -vbias;
   }
   eMetaBias(lambda, vbias, slope);
   return vbias;
}

void lmdaMonte()
{
   // OST and ABF move lambda only in the propagation phase of the sample
   // interval, which spans the interval when lambda is sampled moving, while
   // metadynamics moves it at any step; the step is the one elmdaDyn has just
   // counted, so a deposit it made is seen here
   const int isamp = (lmdastep - 1) % lmdaintv;
   if (lmdaAvgDedl() and isamp >= lmdanpa)
      return;

   // decide whether to attempt a lambda change at this step
   if (random<double>() >= 1.0 / lmdamctrial)
      return;

   // draw the trial lambda and reflect it into the lambda range; the trial is
   // accepted at the lambda particle temperature
   const double kt = units::gasconst * lmdaTemp();
   double ltrial = lambda + lmdamcmove * (2 * random<double>() - 1);
   if (ltrial < 0)
      ltrial = -ltrial;
   if (ltrial > 1)
      ltrial = 2 - ltrial;
   ++nlmdamctry;

   // The energy of the step no longer holds once the coordinates or the box
   // have been set since it was found, as they are by a scaling barostat. The
   // OST bias part of it no longer holds once this step has added to the
   // history, which happens at the end of an interval whose lambda is sampled
   // moving.
   const bool stale = esum_epoch != xyz_epoch;
   const bool deposit = use_ost and lmdastep % lmdaintv == 0;

   // Save the native state before any energy is found, so that a rejected move
   // restores just what the step has left. The trial solves start from the
   // direct guess and leave the predictor history to the dynamics.
   const double lold = lambda;
   const energy_prec estep = esum;
   const auto epoch = esum_epoch;
   const LmdaStepState step;
   InducedTrial trial(InducedTrial::History::BYPASS);
   if (use_ost) {
      if (not gx_lmdamc)
         darray::allocate(n, &gx_lmdamc, &gy_lmdamc, &gz_lmdamc);
      copyGradient(gx_lmdamc, gy_lmdamc, gz_lmdamc, gx, gy, gz);
   }

   // Get the old energy at the native lambda, using the energy of the step
   // unless it is stale. A bias that follows lambda alone is taken from the
   // history as it now stands, which may hold a deposit made after the forces
   // of the step were found; an energy call does the same. So is the OST bias
   // at the unchanged lambda and dU/dlambda of the step after such a deposit,
   // in place of the step's own bias, bgbias - bostlmda.
   const int vers = use_ost ? calc::v4 : calc::energy;
   double eold;
   if (stale) {
      // a rescaled structure has left the neighbor lists behind
      nblistRefresh();
      energy(vers);
      eold = esum;
   } else if (use_ost) {
      eold = estep;
      if (deposit)
         eold = estep - (bgbias - bostlmda) + ostVBias();
   } else {
      eold = estep - (use_abf ? -bostlmda : bgbias) + elmdaBias();
   }

   // Get the new energy at the trial lambda; the OST bias follows dU/dlambda,
   // so it is found along with the lambda derivative.
   lambda = ltrial;
   energy(vers);
   const double enew = esum;

   // acceptance from the change in potential energy plus bias
   const double de = enew - eold;
   bool accept = de <= 0;
   if (not accept and kt > 0)
      accept = random<double>() < std::exp(-de / kt);

   if (accept) {
      // accept the step, and keep the lambda particle at the new lambda
      ++nlmdamcacc;
      lmdaBiasDerivs();
      lmdaThetaInv(lambda, lmdatheta);
      lmdavtheta = 0;
      trial.accept();
   } else {
      // Reject the step, and restore values prior to the trial change. The
      // lambda dependent parameters are scaled again by whatever reads them
      // next, the following energy call or the saved output.
      lambda = lold;
      if (use_mainlmda)
         mapSubLambda();
      step.restore();
      esum = estep;
      // The energy calls of the trial marked the energy as current, which the
      // energy of a step that the system had already left behind is not.
      if (stale)
         esum_epoch = epoch;
   }

   // The integrator keeps the forces of the step for its next half kick.
   if (use_ost)
      copyGradient(gx, gy, gz, gx_lmdamc, gy_lmdamc, gz_lmdamc);
}

void lmdaDynCheck()
{
   // the adaptive lambda bias, its lambda particle and Monte Carlo lambda moves
   // all work at a set temperature, which the ost and metadynamics histories
   // store; unlike dynamic.f, the temperature prompt here accepts 0 K
   const bool bias = dlmda::use_ostdyn or dlmda::use_metadyn or dlmda::use_abfdyn;
   if (bias and (not bath::isothermal or bath::kelvin <= 0))
      TINKER_THROW("DYNAMIC  --  Lambda Bias Dynamics Requires a Constant Temperature Ensemble");
}

void lmdaBiasOpen()
{
   // open the file holding the adaptive bias history, continuing an earlier one
   if (dlmda::use_ostdyn)
      tinker_f_initostfile();
   if (dlmda::use_metadyn)
      tinker_f_initmetafile();
   if (dlmda::use_abfdyn)
      tinker_f_initabffile();

   // A continued history has put back the lambda particle, the step count and
   // the flambda grid in the Fortran modules after mechanic2 copied them, so
   // copy them again before the initial forces are computed.
   if (dlmda::use_ostdyn or dlmda::use_metadyn or dlmda::use_abfdyn) {
      dlmda_mech();
      ost_mech();
   }
}

void lmdaWinDyn(int istep)
{
   // sample the torsional bias energy for its later removal, before a deposit
   // or a move of lambda, so an ost sample keeps the bias that drove this step
   tbiasDyn(istep);

   // advance the adaptive lambda bias and the lambda particle, now that the
   // step and any Monte Carlo box change are complete
   if (lmdaBiased())
      elmdaDyn();

   // collect dU/dlambda for thermodynamic integration
   if (use_ti)
      etidyn(istep);

   // find trial lambda energies for free energy perturbation
   if (use_fep)
      efepDyn(istep);

   // try a Monte Carlo move of an adaptively biased lambda
   if (use_lmdamc and lmdaBiased())
      lmdaMonte();

   // try a Monte Carlo hop of a water near the ligand, once the samples of
   // the step are taken
   waterMonte(istep);
}

// The gradients held by the integrator are not updated for the new lambda, so
// the first half step of the velocities in a new window still uses forces from
// the previous window (dlambda.f:nextlmdawin).
void nextLmdaWin()
{
   if (lmdawin > nlmdawin)
      return;
   ++lmdawin;
   if (lmdawin <= nlmdawin) {
      lambda = lmdawinlist[lmdawin - 1];
      lmdaWinSize(lmdawin, lmdawinlen, lmdawineq);
   }
}

void lmdaWinStep(int istep)
{
   // Nothing is left to advance outside of the window schedule.
   if (not inWinSchedule())
      return;

   // Move on to the next lambda window at the window boundary.
   if (istep == lmdawinend[lmdawin - 1])
      nextLmdaWin();
}

// Shifted inverse-power sub-lambda map onto [0,1] (dlambda.f:sublmdainvpower).
static LmdaFn sublmdaInvPower(double x, int nn, double eps)
{
   if (nn <= 1)
      return {x, 1.0, 0.0};
   double shift = eps;
   if (shift <= 0.0)
      shift = 0.1;
   double power = 1.0 / (double)nn;
   double root0 = std::pow(shift, power);
   double denom = std::pow(1.0 + shift, power) - root0;
   double base = x + shift;
   return {(std::pow(base, power) - root0) / denom, power * std::pow(base, power - 1.0) / denom,
      power * (power - 1.0) * std::pow(base, power - 2.0) / denom};
}

// Normalized asymmetric power sub-lambda map onto [0,1] (dlambda.f:sublmdaapm).
// The map runs from zero to one with slope "rho" at the decoupled end and slope
// one at the coupled end, so "rho" sets how much faster the sub-lambda leaves
// the decoupled end than it arrives at the coupled end, and "n" sets how quickly
// that head start decays.
static LmdaFn sublmdaApm(double x, int nn, double rho)
{
   // A flat slope ratio or a degenerate power gives the identity map, the upper
   // bound holding the normalization off of its pole.
   if (nn < 2 or rho <= 1.0 or rho >= (double)nn)
      return {x, 1.0, 0.0};

   double rn = (double)nn;
   double left = rn * (rho - 1.0) / (rn - rho);
   double right = left / rn;
   double denom = 1.0 + right;
   double omx = 1.0 - x;
   double head = left * (1.0 - std::pow(omx, nn + 1)) / (rn + 1.0);
   double tail = right * std::pow(x, nn + 1) / (rn + 1.0);
   LmdaFn v;
   v.f = (x + head + tail) / denom;
   v.d1 = (1.0 + left * std::pow(omx, nn) + right * std::pow(x, nn)) / denom;
   v.d2 = rn * (right * std::pow(x, nn - 1) - left * std::pow(omx, nn - 1)) / denom;
   // The end states map exactly onto themselves, since rounding can put the
   // sub-lambda an ulp past one, where a soft core power of one minus the
   // sub-lambda is undefined.
   if (x == 0.0)
      v.f = 0.0;
   if (x == 1.0)
      v.f = 1.0;
   return v;
}

// Quintic switching polynomial
void quinticTaper(double x, double cut, double off, double& taper, double& dtaper, double& d2taper)
{
   dtaper = 0.0;
   d2taper = 0.0;
   if (x <= cut) {
      taper = 1.0;
      return;
   } else if (x >= off) {
      taper = 0.0;
      return;
   }

   double rinv = 1.0 / (off - cut);
   double u = (x - cut) * rinv;
   double u2 = u * u;
   double v = 1.0 - u;

   taper = 1.0 - u2 * u * (10.0 - 15.0 * u + 6.0 * u2);
   dtaper = -30.0 * u2 * v * v * rinv;
   d2taper = -60.0 * u * v * (1.0 - 2.0 * u) * rinv * rinv;
}

// Maps the main lambda onto one sub-lambda with its first two derivatives
// (dlambda.f:sublmdamap).
static LmdaFn mapOne(double lmda, const LmdaMap& m)
{
   if (m.type == Lmdamap::EXP) {
      // power-law map: sublambda = lambda^exponent.
      LmdaFn v;
      lmdaPwr(lmda, m.exp, true, v.f, v.d1, v.d2);
      return v;
   } else if (m.type == Lmdamap::INV) {
      return sublmdaInvPower(lmda, m.invn, m.inveps);
   } else if (m.type == Lmdamap::APM) {
      return sublmdaApm(lmda, m.apmn, m.apmrho);
   } else { // Lmdamap::QNT
      // quantized map: sublambda = 1 - taper.
      double taper, dtaper, d2taper;
      quinticTaper(lmda, m.qnt0, m.qnt1, taper, dtaper, d2taper);
      return {1.0 - taper, -dtaper, -d2taper};
   }
}

// a sub-lambda and its first two derivatives with respect to the main lambda
static void setSub(const LmdaFn& v, double& lam, double& dl, double& d2l)
{
   lam = v.f;
   dl = v.d1;
   d2l = v.d2;
}

// a map on the local coordinate of a leg, carried to the main lambda by ds;
// unlike lmdaChain it keeps the curvature, which the sub-lambda stores whether
// or not second derivatives are taken (dlambda.f:maprelstage)
static LmdaFn legChain(const LmdaFn& v, double ds)
{
   return {v.f, v.d1 * ds, v.d2 * (ds * ds)};
}

// A staged leg walks its map across the whole of its own coordinate, whatever
// window a QNT map names (dlambda.f:maprelstage).
static LmdaFn mapLeg(double s, LmdaMap m)
{
   m.qnt0 = 0.0;
   m.qnt1 = 1.0;
   return mapOne(s, m);
}

// The local coordinate s running from zero to one across leg k at the main
// lambda and its derivative ds with respect to the main lambda, holding an end
// of the leg with zero derivative outside its range (dlambda.f:relstgpos).
static void relStgPos(int k, double lmda, double& s, double& ds)
{
   const double lo = relstglo[k];
   const double hi = relstghi[k];
   ds = 1.0 / (hi - lo);
   s = std::min(1.0, std::max(0.0, (lmda - lo) * ds));
   if (lmda >= hi)
      s = 1.0;
   if (lmda < lo or lmda > hi)
      ds = 0.0;
}

// Finds the declared ligand leg (LIG2, VDWM or LIG1) that holds the main lambda
// and makes it the active leg, returning the local coordinate s along it and
// its derivative ds; a main lambda outside every declared range holds the end
// state of the adjacent leg, where the derivative is zero (dlambda.f:relstgloc).
static void relStgLoc(double lmda, double& s, double& ds)
{
   // Take the last declared leg starting at or below the main lambda, or the
   // first declared leg when the main lambda lies below all.
   int k = -1;
   for (int i = 0; i < nligleg; ++i)
      if (use_relstg[i] and (k < 0 or lmda >= relstglo[i]))
         k = i;

   // With no leg declared the active leg is left as it was set, and spans the
   // whole main lambda.
   s = lmda;
   ds = 1.0;
   if (k < 0)
      return;

   relstage = static_cast<RelStage>(k);
   relStgPos(k, lmda, s, ds);
}

// Sets relstage to the side of the van der Waals morph holding the main lambda,
// LIG2 below it, VDWM within it and LIG1 above it, and returns the local
// coordinate along the active ligand leg; a run without the morph lies on the
// side of its legs (dlambda.f:relstgside).
static void relStgSide(double lmda, double& s, double& ds)
{
   const int vdwm = relLeg(RelLeg::VDWM);
   const int lignn2 = relLeg(RelLeg::LIGNN2);
   const int lignn1 = relLeg(RelLeg::LIGNN1);

   relStgLoc(lmda, s, ds);

   // A main lambda outside the range of the morph lies on one side.
   if (relstage == RelStage::VDWM and use_relstg[vdwm]) {
      if (lmda < relstglo[vdwm])
         relstage = RelStage::LIG2;
      if (lmda > relstghi[vdwm])
         relstage = RelStage::LIG1;
   }

   // A run holding only neural network legs lies on their side; both would
   // need the morph between them (mutate.f:mutate_check).
   const bool liglegs = std::any_of(use_relstg, use_relstg + nligleg, [](bool b) { return b; });
   if (not liglegs and (use_relstg[lignn2] or use_relstg[lignn1])) {
      assert(not(use_relstg[lignn2] and use_relstg[lignn1]));
      relstage = use_relstg[lignn2] ? RelStage::LIG2 : RelStage::LIG1;
   }
}

// Sets the coupling w of the ligand on the active side of the morph for one
// coupling term of the staged relative schedule, whose legs are k2 removing
// the coupling of ligand 2 and k1 restoring that of ligand 1, with its first
// and second derivatives with respect to the main lambda: no ligand is coupled
// within the morph, the leg of the active side walks the map of the term with
// ligand 2 taking its complement, a side without its leg is uncoupled when the
// term has its other leg or the run has the morph, and otherwise the coupling
// is held at its own value (dlambda.f:relstgcpl). The electrostatic and neural
// network couplings both go through here.
static void relStgCpl(double lmda, RelLeg leg2, RelLeg leg1, const LmdaMap& m, double& w, double& dw, double& d2w)
{
   dw = 0.0;
   d2w = 0.0;
   if (relstage == RelStage::VDWM) {
      w = 0.0;
      return;
   }

   const int k2 = relLeg(leg2);
   const int k1 = relLeg(leg1);
   const int k = (relstage == RelStage::LIG2) ? k2 : k1;
   const int ko = (relstage == RelStage::LIG2) ? k1 : k2;

   if (use_relstg[k]) {
      // Walk the leg of the active side, which removes the coupling of ligand
      // 2 and restores that of ligand 1 as the main lambda rises.
      double s, ds;
      relStgPos(k, lmda, s, ds);
      LmdaFn v = mapLeg(s, m);
      if (k == k2)
         v = lmdaComplement(v);
      setSub(legChain(v, ds), w, dw, d2w);
   } else if (use_relstg[ko] or use_relstg[relLeg(RelLeg::VDWM)]) {
      // A side without its leg is uncoupled when the coupling is changed
      // elsewhere in the run, and is otherwise held at its own value.
      w = 0.0;
   }
}

// Maps the main lambda onto the sub-lambdas of the staged relative schedule,
// where each declared leg spans its own range of the main lambda
// (dlambda.f:maprelstage):
//
//    LIG2    remove the electrostatic coupling of ligand 2
//    LIGNN2  remove the neural network coupling of ligand 2
//    VDWM    morph van der Waals from ligand 2 onto ligand 1
//    LIG1    restore the electrostatic coupling of ligand 1
//    LIGNN1  restore the neural network coupling of ligand 1
//
// Van der Waals is a morph between the ligands, while the electrostatic and
// neural network terms are couplings of one ligand at a time that follow the
// same rule in relStgCpl(); relstage records the side of the morph, which
// selects the coupled ligand in grpScale(). Each leg walks the map of its term
// on its own local coordinate, and polarization always carries the
// electrostatic weight.
static void mapRelStage(double lmda)
{
   double s, ds;
   relStgSide(lmda, s, ds);

   // Van der Waals follows its map across the morph and sits at the end of the
   // morph on either side of it.
   LmdaFn v = {relstage == RelStage::LIG1 ? 1.0 : 0.0, 0.0, 0.0};
   if (relstage == RelStage::VDWM)
      v = legChain(mapLeg(s, vlmdamap), ds);
   setSub(v, vlam, dvldlmda, d2vldlmda2);

   // The electrostatic and neural network couplings follow one rule.
   relStgCpl(lmda, RelLeg::LIG2, RelLeg::LIG1, elmdamap, elam, deldlmda, d2eldlmda2);
   relStgCpl(lmda, RelLeg::LIGNN2, RelLeg::LIGNN1, nnlmdamap, nnlam, dnnldlmda, d2nnldlmda2);

   // Numerical guard on the map complement of either coupling. Polarization
   // stages with the multipoles, same state same weight.
   elam = std::min(1.0, std::max(0.0, elam));
   nnlam = std::min(1.0, std::max(0.0, nnlam));
   plam = elam;
   dpldlmda = deldlmda;
   d2pldlmda2 = d2eldlmda2;
}

bool lmdaSameValue(double a, double b)
{
   constexpr double eps = 1.0e-6;
   return std::fabs(a - b) <= eps;
}

bool sameLmdaMap(const LmdaMap& a, const LmdaMap& b)
{
   if (a.type != b.type)
      return false;
   if (a.type == Lmdamap::EXP)
      return a.exp == b.exp;
   else if (a.type == Lmdamap::INV)
      return a.invn == b.invn and lmdaSameValue(a.inveps, b.inveps);
   else if (a.type == Lmdamap::APM)
      return a.apmn == b.apmn and lmdaSameValue(a.apmrho, b.apmrho);
   else
      return lmdaSameValue(a.qnt0, b.qnt0) and lmdaSameValue(a.qnt1, b.qnt1);
}

bool polTracksEle()
{
   // On a staged leg polarization carries the electrostatic weight, whatever
   // map and window it names (dlambda.f:maprelstage).
   if (use_rel)
      return true;
   // One sub-lambda driven and the other frozen: they part company as soon as
   // the main lambda moves off the value they happen to share now.
   if (elmdamap.on != plmdamap.on)
      return false;
   // Neither is driven, so today's values are the only values.
   if (not(use_mainlmda and elmdamap.on))
      return lmdaSameValue(elam, plam);
   return sameLmdaMap(elmdamap, plmdamap);
}

bool usePoleorig()
{
   bool elec = use(Potent::MPOLE) or use(Potent::POLAR) or use(Potent::REPULS);
   // Free energy perturbation moves the main lambda with no lambda derivative
   // in use, so the multipoles are rescaled from the originals there too.
   return elec and (use_dlmda or use_epdt or use_prst or use_fep);
}

void mapSubLambda()
{
   // the collective variable sub-lambda follows its own map, which no leg of
   // the staged relative schedule takes over (dlambda.f:mapsublmda)
   if (cvlmdamap.on)
      setSub(mapOne(lambda, cvlmdamap), cvlam, dcvldlmda, d2cvldlmda2);

   if (use_rel) {
      mapRelStage(lambda);
      return;
   }

   // Map the main lambda onto each sub-lambda that follows it.
   if (plmdamap.on)
      setSub(mapOne(lambda, plmdamap), plam, dpldlmda, d2pldlmda2);
   if (elmdamap.on)
      setSub(mapOne(lambda, elmdamap), elam, deldlmda, d2eldlmda2);
   if (vlmdamap.on)
      setSub(mapOne(lambda, vlmdamap), vlam, dvldlmda, d2vldlmda2);
   if (nnlmdamap.on)
      setSub(mapOne(lambda, nnlmdamap), nnlam, dnnldlmda, d2nnldlmda2);
}

}
