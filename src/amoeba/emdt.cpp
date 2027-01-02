#include "ff/amoeba/emdt.h"
#include "ff/amoeba/emplar.h"
#include "ff/amoeba/empole.h"
#include "ff/amoeba/epolar.h"
#include "ff/amoeba/induce.h"
#include "ff/amoeba/mpolestate.h"
#include "ff/atom.h"
#include "ff/egvop.h"
#include "ff/elec.h"
#include "ff/modamoeba.h"
#include "ff/potent.h"
#include "ff/pyramid.h"
#include "math/zero.h"
#include "tool/argkey.h"
#include "tool/darray.h"
#include "tool/error.h"
#include "tool/externfunc.h"
#include "tool/ioprint.h"
#include <tinker/detail/dlmda.hh>
#include <tinker/detail/extfld.hh>
#include <tinker/detail/mplpot.hh>
#include <tinker/detail/mutant.hh>
#include <tinker/detail/ost.hh>
#include <tinker/detail/potent.hh>
#include <tinker/detail/pyramid.hh>

#include <utility>

namespace tinker {
static bool emdt_key;   // whether the key file has ELE-DUALTOPO
static bool emdt_nokey; // whether the key file has ELE-SINGLETOPO

// Why dual topology electrostatics cannot do the run, or null.
static const char* emdtObstacle()
{
   if (mplpot::use_chgpen or use(Potent::CHGFLX))
      return "ELE-DUALTOPO is not available with charge penetration or charge flux.";
   if (use(Potent::CHARGE) or potent::use_chgdpl or potent::use_dipole)
      return "ELE-DUALTOPO is for the multipoles only, and not available with partial charges or bond dipoles.";
   if (not polTracksEle())
      return "ELE-DUALTOPO needs one lambda for the electrostatics and the polarization; "
             "give ELE-LMDA-MAP and POL-LMDA-MAP, or ELE-LAMBDA and POL-LAMBDA, the same values.";
   return nullptr;
}

// Whether dual topology electrostatics is the default for the run. It has to come out the same in every program that
// evaluates the run, since the path between the end states depends on it, so it must not look at rc_flag or at what the
// kernels can fuse. Nor at the values of ELE-LAMBDA and POL-LAMBDA, which windows set by hand may have the same in one
// and not in the next. Without a main lambda these values are all there is, whatever maps the key names.
static bool emdtByDefault()
{
   return use(Potent::POLAR) and ((use_mainlmda and elmdamap.on) or use_rel) and not emdtObstacle();
}

void emdtMech()
{
   getKV("ELE-DUALTOPO", emdt_key, false);
   getKV("ELE-SINGLETOPO", emdt_nokey, false);
   use_emdt = use_epdt and use(Potent::MPOLE) and mutant::nmut != 0 and not emdt_nokey
      and (emdt_key or emdtByDefault());
}

void emdtHistoryNotice()
{
   const int nhist = use_meta ? ost::nmetahist : dlmda::nlmdahist;
   if (use_emdt and not emdt_key and elmdamap.on and nhist > 0)
      print(stdout,
         "\n Bias History Continued with Dual Topology Electrostatics, the Default;"
         "\n if it was Started without (no \"Multipole Topology\" Line in its Output),"
         "\n Stop and Add the Keyword ELE-SINGLETOPO\n");
}

void emdtCheck()
{
   if (emdt_key and emdt_nokey)
      TINKER_THROW("ELE-DUALTOPO and ELE-SINGLETOPO exclude each other.");
   if (not emdt_key or not use(Potent::MPOLE) or mutant::nmut == 0)
      return;
   if (not use_epdt) {
      // the two topologies agree where the electrostatic lambda stays at an end, as in a van der Waals leg
      if (use(Potent::POLAR) and (elmdamap.on or (elam != 0 and elam != 1)))
         TINKER_THROW("ELE-DUALTOPO needs dual topology polarization; use POL-DUALTOPO or LAMBDA-DERIV2 with it.");
      if (not use(Potent::POLAR))
         TINKER_THROW("ELE-DUALTOPO needs the polarization term.");
   } else if (const char* why = emdtObstacle()) {
      TINKER_THROW(why);
   }
}

static bool st_on = false; // whether the arrays are there, whatever became of the flags since
static EnergyBuffer st_e;
static VirialBuffer st_v;
static grad_prec *st_gx, *st_gy, *st_gz;

// The arrays of state 0 (EmdtSelect).
namespace {
struct EmdtArrays
{
   real *polarity, *polarity_inv;
   real (*uind)[3], (*uinp)[3], (*udir)[3], (*udirp)[3];
};
}
static EmdtArrays state0;
static bool state0_on = false;
static bool one_by_one = false, took_both = false; // emdtOneByOne(), emdtTookBoth()

void emdtData(RcOp op)
{
   // calc::analyz is for the allocators to give a term memory of its own
   if (op & RcOp::DEALLOC) {
      if (st_on)
         bufferDeallocate(rc_flag | calc::analyz, st_e, st_v, st_gx, st_gy, st_gz);
      st_on = false;
      if (state0_on)
         darray::deallocate(state0.polarity, state0.polarity_inv, state0.uind, state0.uinp, state0.udir, state0.udirp);
      state0_on = false;
   }

   // for emplarDtBoth()
   const bool both = use_emdt and useEwald() and (op & RcOp::ALLOC) and useEmplar();
   if ((op & RcOp::ALLOC) and use_emdt) {
      bufferAllocate(rc_flag | calc::analyz, &st_e, &st_v, &st_gx, &st_gy, &st_gz);
      st_on = true;
      if (both) {
         darray::allocate(n, &state0.polarity, &state0.polarity_inv, &state0.uind, &state0.uinp, &state0.udir,
            &state0.udirp);
         state0_on = true;
      }
   }
   mpoleCopyData(op, both);

   if ((op & RcOp::INIT) and use_emdt)
      print(stdout, "\n Multipole Topology%21sDual\n", "");
}

EmdtEnergy emdtEnergy(int vers, double a, double b, double c)
{
   return {(vers & calc::energy) ? em : nullptr, (vers & calc::energy_dlmda1) ? demdl_buf : nullptr,
      (vers & calc::energy_dlmda2) ? d2emdl2_buf : nullptr, a, b, c};
}

static void emdtSwapArrays()
{
   std::swap(polarity, state0.polarity);
   std::swap(polarity_inv, state0.polarity_inv);
   std::swap(uind, state0.uind);
   std::swap(uinp, state0.uinp);
   std::swap(udir, state0.udir);
   std::swap(udirp, state0.udirp);
   mpoleSwapCopy();
}

EmdtSelect::EmdtSelect(const DtPass& pass, int state)
   : m_swapped(state == 0)
{
   if (m_swapped)
      emdtSwapArrays();
   inducePolarState(pass.mask, emGroup(), 1);
   induceSelectHistory();
}

EmdtSelect::~EmdtSelect()
{
   if (m_swapped)
      emdtSwapArrays();
}

void EmdtState::swap()
{
   std::swap(em, st_e);
   std::swap(vir_em, st_v);
   std::swap(demx, st_gx);
   std::swap(demy, st_gy);
   std::swap(demz, st_gz);
   m_swapped = not m_swapped;
}

EmdtState::EmdtState(int vers, const DtPass& pass)
   : m_vers(vers)
   , m_pass(pass)
   , m_swapped(false)
{
   if (vers & calc::energy)
      darray::zero(g::q0, bufferSize(), st_e);
   if (vers & calc::virial)
      darray::zero(g::q0, bufferSize(), st_v);
   if (vers & calc::grad)
      darray::zero(g::q0, n, st_gx, st_gy, st_gz);
   if (pyramidOn() and pyramid::pyrsave)
      m_dedu.assign(pyramid::pyrdedu, pyramid::pyrdedu + n);
   swap();
}

EmdtState::~EmdtState()
{
   if (m_swapped)
      swap();
}

TINKER_FVOID2(acc0, cu1, emdtAddEnergy, const EnergyBuffer, EnergyBuffer, EnergyBuffer, EnergyBuffer, double, double,
   double);
TINKER_FVOID2(acc0, cu1, emdtAddVirial, const VirialBuffer, VirialBuffer, VirialBuffer, double, double);
void EmdtState::finish()
{
   swap();
   const double wa = m_pass.wa, wb = m_pass.wb, wc = m_pass.wc;
   const int dvers = lmdaDerivVers(m_vers, edlmdaActive());
   for (size_t i = 0; i < m_dedu.size(); ++i)
      pyramid::pyrdedu[i] = m_dedu[i] + wa * (pyramid::pyrdedu[i] - m_dedu[i]);
   if (m_vers & calc::energy)
      TINKER_FCALL2(acc0, cu1, emdtAddEnergy, st_e, em, (dvers & calc::energy_dlmda1) ? demdl_buf : nullptr,
         (dvers & calc::energy_dlmda2) ? d2emdl2_buf : nullptr, wa, wb, wc);
   if (m_vers & calc::virial)
      TINKER_FCALL2(acc0, cu1, emdtAddVirial, st_v, vir_em, (dvers & calc::virial_dlmda) ? dvirdl_buf : nullptr, wa,
         wb);
   if (m_vers & calc::grad) {
      sumGradient(wa, demx, demy, demz, st_gx, st_gy, st_gz);
      if (dvers & calc::grad_dlmda)
         sumGradient(wb, dfdlx, dfdly, dfdlz, st_gx, st_gy, st_gz);
   }
}

// The torques of a state become forces, and a virial, before the state is weighted.
static void emdtTorque(int vers)
{
   if (vers & calc::grad)
      torque(vers, demx, demy, demz, trqx, trqy, trqz, vir_em, false);
}

void empoleDt(int vers)
{
   emplarCheckLambda();

   const int dvers = lmdaDerivVers(vers, edlmdaActive());
   DtPass pass[2];
   const int npass = dtPasses(pass);
   // analysis reports the interactions of one state, as it does for the polarization
   const int kcount = epolarCountsPass(pass);

   empoleBegin(vers);
   for (int k = 0; k < npass; ++k) {
      const bool counts = (vers & calc::analyz) and k == kcount;
      if (dtPassIsIdle(dvers, pass[k], counts))
         continue;
      const int v = counts ? vers : vers & ~calc::analyz;
      EmdtState state(v, pass[k]);
      mpoleBegin(v, false);
      mpoleUseState(pass[k].mask, emGroup());
      empoleState(v, pass[k].mask);
      emdtTorque(v);
      state.finish();
   }
   empoleFinish(vers);
}

// Whether emplarDt() takes both states at once. The kernels are for gradients, and have no external field or pyramid
// sites. Nor do they have the energy of epolar0Solved(), which free energy perturbation compares with that of its trial
// lambdas.
static bool emdtBothAtOnce(int dvers, const DtPass (&pass)[2])
{
   if (not state0_on or one_by_one or extfld::use_exfld or pyramidOn() or not(dvers & calc::grad))
      return false;
   if (use_fep and (dvers & calc::energy))
      return false;
   for (const DtPass& p : pass)
      if (dtPassIsIdle(dvers, p, false) or not epolarStateHasActiveSite(p.mask))
         return false;
   return true;
}

void emdtOneByOne(bool b)
{
   one_by_one = b;
}

bool emdtTookBoth()
{
   return took_both;
}

TINKER_FVOID2(acc0, cu1, dfieldEwaldRealDt, real (*)[3], real (*)[3], real (*)[3], real (*)[3]);
TINKER_FVOID2(acc0, cu1, induceStart1, const real (*)[3], const real (*)[3], real (*)[3], real (*)[3]);
TINKER_FVOID2(acc0, cu1, pcgSolveDt, const PcgState (&)[2]);
TINKER_FVOID2(acc0, cu1, emplarEwaldDt, int, const DtPass (&)[2], const PcgState (&)[2]);
TINKER_FVOID2(acc0, cu1, emplarRecipDt, int, double, double, double);
static void emplarDtBoth(int vers, int dvers, const DtPass (&pass)[2])
{
   const int* group = emGroup();
   mpoleBegin(vers, false);

   const RdtMask mask[2] = {pass[0].mask, pass[1].mask};
   mpoleUseStates(mask, group);
   real(*field[2])[3] = {work01_, work03_}, (*fieldp[2])[3] = {work02_, work04_};
   PcgState state[2];
   for (int k = 0; k < 2; ++k) {
      EmdtSelect select(pass[k], k);
      polarState(mask[k], group);
      dfieldEwaldRecipSelfP1(field[k]);
      darray::copy(g::q0, n, fieldp[k], field[k]);
      state[k] = {polarity, polarity_inv, udir, udirp, uind, uinp};
   }
   TINKER_FCALL2(acc0, cu1, dfieldEwaldRealDt, field[0], fieldp[0], field[1], fieldp[1]);
   for (int k = 0; k < 2; ++k) {
      EmdtSelect select(pass[k], k);
      TINKER_FCALL2(acc0, cu1, induceStart1, field[k], fieldp[k], uind, uinp);
   }
   TINKER_FCALL2(acc0, cu1, pcgSolveDt, state);
   for (int k = 0; k < 2; ++k) {
      EmdtSelect select(pass[k], k);
      induceFinish(uind, uinp);
   }

   TINKER_FCALL2(acc0, cu1, emplarEwaldDt, dvers, pass, state);
   empoleEwaldBackgroundDt(dvers, pass);
   for (int k = 0; k < 2; ++k) {
      EmdtSelect select(pass[k], k);
      TINKER_FCALL2(acc0, cu1, emplarRecipDt, dvers, pass[k].wa, pass[k].wb, pass[k].wc);
      epolarEwaldRecipSelfDt(dvers, em, vir_em, demx, demy, demz, dtRecipSinks(dvers, pass[k].wa, pass[k].wb));
   }
   torque(vers, demx, demy, demz, trqx, trqy, trqz, vir_em, false);
   if (dvers & calc::grad_dlmda)
      torque(vers, dfdlx, dfdly, dfdlz, dltrqx, dltrqy, dltrqz, dvirdl_buf, true);
}

TINKER_FVOID2(acc0, cu1, emplar, int, const real (*)[3], const real (*)[3]);
void emplarDt(int vers)
{
   emplarCheckLambda();

   zeroOnHost(energy_em, virial_em);
   zeroOnHost(energy_ep, virial_ep);

   const int dvers = lmdaDerivVers(vers, edlmdaActive());
   const int* group = emGroup();
   DtPass pass[2];
   const int npass = dtPasses(pass);
   took_both = emdtBothAtOnce(dvers, pass);
   if (took_both) {
      emplarDtBoth(vers, dvers, pass);
      polarState(RdtMask::ALL, group);
      return;
   }
   for (int k = 0; k < npass; ++k) {
      if (dtPassIsIdle(dvers, pass[k], false))
         continue;
      const RdtMask mask = pass[k].mask;
      EmdtState state(vers, pass[k]);
      mpoleBegin(vers, false);
      mpoleUseState(mask, group);
      if (not epolarStateHasActiveSite(mask)) {
         // nothing to solve for, as for the environment of a ligand in vacuum
         darray::zero(g::q0, n, uind, uinp);
         empoleState(vers, mask);
      } else {
         polarState(mask, group);
         induce(uind, uinp);
         // as emplar() without a lambda
         TINKER_FCALL2(acc0, cu1, emplar, vers, uind, uinp);
         if (useEwald()) {
            empoleEwaldBackgroundState(vers, mask);
            empoleEwaldRecip(vers, true);
         }
         exfield(vers, 1);
         const int pvers = epolarVersNoDotProd(vers);
         if (useEwald() and pvers)
            epolarEwaldRecipSelf(pvers, em, vir_em, demx, demy, demz);
         if (vers & calc::energy)
            epolar0Solved(em);
      }
      emdtTorque(vers);
      state.finish();
   }

   // as epolarDtPasses() leaves it
   polarState(RdtMask::ALL, group);
}
}
