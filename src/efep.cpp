#include "ff/efep.h"
#include "ff/amoeba/emplar.h"
#include "ff/amoeba/induce.h"
#include "ff/atom.h"
#include "ff/box.h"
#include "ff/dlmda.h"
#include "ff/echglj.h"
#include "ff/energy.h"
#include "ff/nblist.h"
#include "ff/potent.h"
#include "tool/error.h"
#include "tool/ioprint.h"
#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <tinker/detail/fep.hh>
#include <tinker/routines.h>

namespace tinker {
void efepData(RcOp op)
{
   if (not use_fep)
      return;

   if (op & RcOp::DEALLOC) {
      fepstep.clear();
      fepene.clear();
      feplmda.clear();
      feptrial.clear();
      fepvol.clear();
   }

   if (op & RcOp::INIT) {
      fepintv = fep::fepintv;

      // The records cannot be sized until nstep is known; init_fepdyn does
      // that once the window boundaries exist.
      fepstep.clear();
      fepene.clear();
      feplmda.clear();
      feptrial.clear();
      fepvol.clear();
      nfep = 0;
      nfeptot = 0;
   }
}

void init_fepdyn(int nstep)
{
   // The CPU divides the run among the windows, counts the energies they will
   // record, sizes its own arrays and opens the .fep file; a window left with
   // no dynamics steps is fatal there.
   int ns = nstep;
   tinker_f_initfepdyn(&ns);
   tinker_f_prtfephead();
   lmdaWinFromFortran();

   nfeptot = fep::nfeptot;
   int cap = std::max(1, nfeptot);
   fepstep.assign(cap, 0);
   fepene.assign(cap, 0.0);
   feplmda.assign(cap, 0.0);
   feptrial.assign(cap, 0.0);
   fepvol.assign(cap, 0.0);
   nfep = 0;
}

namespace {
// The parts of the energy that lambda moves, by the energy of energy_core() they
// are in. Of the valence energy that is the restraints alone.
enum
{
   VAL = 1,
   VDW = 2,
   ELEC = 4,
   NNMET = 8
};

double sumParts(const EnergyState& p, int parts)
{
   double e = 0;
   if (parts & VAL)
      e += p.val;
   if (parts & VDW)
      e += p.vdw;
   if (parts & ELEC)
      e += p.elec;
   if (parts & NNMET)
      e += p.nnmet;
   return e;
}

// What the main lambda sets for the energy terms.
struct SubLmda
{
   double v, e, p, cv, nn;
   RelStage stage;
};

SubLmda subLmda(double lmda)
{
   lambda = lmda;
   mapSubLambda();
   return {vlam, elam, plam, cvlam, nnlam, relstage};
}

// The parts of the energy that two values of the main lambda do not share.
int movedParts(const SubLmda& a, const SubLmda& b)
{
   // another stage of a relative schedule couples other atoms
   int parts = a.stage != b.stage ? VDW | ELEC | NNMET : 0;
   if (a.cv != b.cv and use(Potent::COLVAR))
      parts |= VAL;
   if (a.v != b.v)
      parts |= VDW;
   if (a.e != b.e or a.p != b.p)
      parts |= ELEC;
   if (a.nn != b.nn)
      parts |= NNMET;
   // one kernel has both the charges and the Lennard-Jones terms
   if (echgljAvailable() and (parts & (VDW | ELEC)))
      parts |= VDW | ELEC;
   return parts;
}

// The part that a term of defaultTSConfig() is in, or 0 if lambda does not move
// it. A term this does not know would be missing from the trial energies.
int partOf(const std::string& term)
{
   static const std::map<int, std::set<std::string>> terms = {
      {0,
         {"ebond", "eangle", "estrbnd", "eurey", "eopbend", "eimprop", "eimptor", "etors", "epitors", "estrtor",
            "eangtor", "etortor", "etbias", "evalence", "eost", "eabf"}},
      {VAL, {"ecolvar"}},
      {VDW, {"evdw", "edisp", "erepel"}},
      {ELEC,
         {"echarge", "echglj", "emplar", "empole", "epolar", "emplarChgpen", "empoleChgpen", "epolarChgpen", "echgtrn",
            "ehippo"}},
      {NNMET, {"ennintermol"}},
   };
   for (const auto& t : terms)
      if (t.second.count(term))
         return t.first;
   TINKER_THROW(format("FEP  --  Whether Lambda Moves the Term %s is not Known", term));
}

// Finds the energy of these parts alone.
void partsEnergy(int parts)
{
   // group 0 has the terms to find, and group 1 the others
   static const TimeScaleConfig part = [] {
      TimeScaleConfig config = defaultTSConfig();
      for (auto& term : config)
         term.second = partOf(term.first);
      return config;
   }();
   TimeScaleConfig config = part;
   for (auto& term : config)
      term.second = (term.second & parts) ? 0 : 1;
   energy(calc::energy, 1, config);
}

// Whether the energy does not depend on where the solve for the induced dipoles
// starts. It does by its error, which is linear in that of the dipoles but for
// the energy of epolar0Solved().
bool efepAnyGuess()
{
   return not use(Potent::POLAR) or useEmplar();
}
}

void efepTrial(int ntrial, const double* ltrial, double* etrial, double& enative, bool stepped)
{
   // A barostat that rescales the coordinates after the force call of the step
   // leaves the neighbor lists behind the structure; this is a no-op when the
   // atoms have not moved.
   nblistRefresh();

   // Save the native main lambda. The native induced dipoles come back when
   // the trial ends. Its solves start from them, or all from the direct guess
   // for errors alike, and are not saved, so the predictor history stays that
   // of the dynamics.
   const double lnative = lambda;
   InducedTrial trial(efepAnyGuess() ? InducedTrial::History::GIVEN : InducedTrial::History::BYPASS);

   const SubLmda sub0 = subLmda(lnative);
   std::vector<int> parts(ntrial);
   int moved = 0;
   for (int i = 0; i < ntrial; ++i)
      moved |= parts[i] = movedParts(subLmda(ltrial[i]), sub0);
   subLmda(lnative);

   // The energy of the step started from the predictor. It no longer holds once
   // a barostat has set the coordinates or the box.
   EnergyState native;
   if (not stepped or not efepAnyGuess() or not native.current) {
      energy(calc::energy);
      native = EnergyState();
   }
   enative = native.total;
   EnergyState ref = native;
   if (moved & VAL) {
      // the restraints alone, as partsEnergy() has them for the trials
      partsEnergy(VAL);
      ref.val = energy_valence;
   }

   // Get the potential energy at each of the trial lambda values from the
   // change of the parts that lambda moves.
   for (int i = 0; i < ntrial; ++i) {
      etrial[i] = enative;
      if (parts[i]) {
         subLmda(ltrial[i]);
         if (parts[i] & ELEC)
            trial.rewind();
         partsEnergy(parts[i]);
         etrial[i] += sumParts(EnergyState(), parts[i]) - sumParts(ref, parts[i]);
      }
   }

   // Map the native sub-lambdas again; whatever reads the lambda dependent
   // parameters next scales them to these.
   subLmda(lnative);
   native.restore();
}

bool efepStepEnergy(int istep)
{
   return use_fep and istep > 0 and efepSampleStep(istep) and efepAnyGuess();
}

bool efepSampleStep(int istep)
{
   int iprod;
   lmdaWinPhase(istep, iprod);
   return iprod != 0 and iprod % fepintv == 0;
}

void efepDyn(int istep)
{
   // Nothing is found while the window is equilibrating, once the schedule has
   // run out, or between the sampling intervals.
   if (not efepSampleStep(istep))
      return;

   // the trial values are those of the windows before and after
   int ntrial = 0;
   double ltrial[2], etrial[2];
   if (lmdawin > 1)
      ltrial[ntrial++] = lmdawinlist[lmdawin - 2];
   if (lmdawin < nlmdawin)
      ltrial[ntrial++] = lmdawinlist[lmdawin];
   if (nfep + ntrial + 1 > nfeptot)
      return;

   // get the energy at the native and at the trial lambda values
   double enative;
   efepTrial(ntrial, ltrial, etrial, enative, true);

   // all energies of the sample share the current box volume
   double vol = 0;
   if (box_shape != BoxShape::UNBOUND)
      vol = boxVolume();

   // record the native energy, then that of each trial lambda
   fepstep[nfep] = istep;
   fepene[nfep] = enative;
   feplmda[nfep] = lambda;
   feptrial[nfep] = lambda;
   fepvol[nfep] = vol;
   ++nfep;
   for (int i = 0; i < ntrial; ++i) {
      fepstep[nfep] = istep;
      fepene[nfep] = etrial[i];
      feplmda[nfep] = lambda;
      feptrial[nfep] = ltrial[i];
      fepvol[nfep] = vol;
      ++nfep;
   }
}
}
