#pragma once
#include "ff/amoeba/mpole.h"
#include "ff/energybuffer.h"
#include "ff/termbuf.h"
#include "seq/seq.h"
#include "tool/rcman.h"
#include <type_traits>
#include <vector>

// dlmda
namespace tinker {
enum class RdtMask : unsigned
{
   ENV = 1,
   LIGA = 2,
   LIGB = 4,
   AE = 3,
   BE = 5,
   A = LIGA,
   B = LIGB,
   ALL = 7,
};

/// Whether an atom group (0 environment, 1 ligand 1, 2 ligand 2) is in \c mask.
SEQ_ROUTINE
inline bool grpLive(RdtMask mask, int group)
{
   auto bits = static_cast<unsigned>(mask);
   return bits & (1u << group);
}

/// Whether both atom groups of a pair are in \c mask.
SEQ_ROUTINE
inline bool grpPairLive(RdtMask mask, int groupi, int groupk)
{
   return grpLive(mask, groupi) && grpLive(mask, groupk);
}

/// Mapping type from the main lambda to a sub-lambda.
enum class Lmdamap
{
   EXP, ///< power law
   INV, ///< shifted inverse power
   APM, ///< normalized asymmetric power
   QNT  ///< quintic taper plus endpoint derivative flags
};

/// Mapping type from the lambda particle theta onto the main lambda.
enum class LmdaThMap
{
   SIN, ///< lambda = sin(theta)^2
   TRI  ///< smoothed triangle, sharpened by lmdathalpha
};

/// Side of the van der Waals morph of the staged relative schedule that holds
/// the main lambda, which picks the coupled ligand for the electrostatic and
/// neural network couplings (dlambda.f:relstgside, grpscale).
enum class RelStage
{
   LIG2, ///< below the morph: ligand 2 is the coupled ligand
   VDWM, ///< within the morph: no ligand is coupled
   LIG1  ///< above the morph: ligand 1 is the coupled ligand
};

/// Storage index of each leg of the staged relative schedule; LIGNN2 and
/// LIGNN1 follow LIG2, VDWM and LIG1 so those keep the indices of RelStage
/// (dlambda.f:relstgtab).
enum class RelLeg
{
   LIG2,   ///< remove the electrostatic coupling of ligand 2
   VDWM,   ///< morph van der Waals from ligand 2 onto ligand 1
   LIG1,   ///< restore the electrostatic coupling of ligand 1
   LIGNN2, ///< remove the neural network coupling of ligand 2
   LIGNN1  ///< restore the neural network coupling of ligand 1
};

/// Number of staged legs, and of the ligand legs LIG2, VDWM and LIG1 that come
/// first and set the charge and van der Waals state.
constexpr int nrelleg = 5;
constexpr int nligleg = 3;

/// Storage index of a staged leg in use_relstg, relstglo and relstghi.
constexpr int relLeg(RelLeg leg)
{
   return static_cast<int>(leg);
}

/// \f$ x^a \f$ with its first derivative, and its second only if \c do2
/// (dlambda.f:lmdapwr). A derivative whose coefficient vanishes is zero, so a
/// zero \c x never reaches a negative power in the constant or linear case.
void lmdaPwr(double x, double a, bool do2, double& f, double& df, double& d2f);

/// \ingroup ff
/// A function of a sub-lambda and its first two derivatives with respect to
/// the main lambda.
struct LmdaFn
{
   double f, d1, d2;
};

/// Carries \c f, with derivatives \c df and \c d2f with respect to its
/// sub-lambda, to the main lambda through the sub-lambda's own derivatives
/// \c dl and \c d2l (dlambda.f:lmdachain). The curvature only counts when
/// second derivatives are requested, as in lmdaDrv, so \c d2 is zero without
/// use_d2lmda.
LmdaFn lmdaChain(double f, double df, double d2f, double dl, double d2l);

/// \f$ x^a \f$ (lmdaPwr) carried to the main lambda by lmdaChain, with no
/// derivatives unless \c dodl.
LmdaFn lmdaPwrChain(double x, double a, double dl, double d2l, bool dodl);

/// The same of a sub-lambda \c v given with its main lambda derivatives.
LmdaFn lmdaPwrChain(const LmdaFn& v, double a, bool dodl);

/// \ingroup ff
/// The soft core of a pair coupling at lambda \f$ v \f$: its scale
/// \f$ p_0 = v^n \f$ and its shift \f$ s = \alpha v^m (1-v)^p \f$, with the
/// coefficients of the main lambda derivatives of a pair \f$ p_0 T(s) \f$,
///
///     dE/dL   = a1 T + b1 T'
///     d2E/dL2 = a2 T + b2 T' + c2 T''
///
/// where T' and T'' are derivatives with respect to the shift (ehalsc.f:ehalsc4,
/// erepsc.f:erepsc4). A pair that does not follow lambda takes {1, 0, ...}.
struct SoftCoreLmda
{
   real p0, sc;
   real a1, b1;
   real a2, b2, c2;
};

/// The soft core terms at lambda \c v, with the derivative coefficients only if
/// \c dodl, carried to the main lambda by \c dl and \c d2l. Each product of
/// the scale and shift derivatives is expanded into powers of \c v and
/// \c 1-v, so it takes its true limit at \c v = 0 or 1, also when \c n or
/// \c m is below 2.
SoftCoreLmda softCoreLmda(double v, double n, double alpha, double m, double p, double dl, double d2l, bool dodl);

/// The soft core parameters of one van der Waals-like term: the exponent \c n
/// of its scale and the prefactor \c alpha and exponents \c m and \c p of its
/// shift.
struct SoftCoreParams
{
   double n, alpha, m, p;
};

/// The soft core of ligand group \c ig, 1 or 2, at its van der Waals lambda
/// (vdwGroupLmda), with the derivative coefficients only if \c dodl
/// (dlambda.f:grpsoft, grpsoft4).
SoftCoreLmda grpSoftCore(int ig, const SoftCoreParams& sc, bool dodl);

/// The soft cores of ligand groups 1 and 2 of a term by \c soft (as ljSoft),
/// that of group 2 only for a relative calculation, which alone has a group 2;
/// otherwise both are those of group 1.
void grpSoftCores(SoftCoreLmda (*soft)(int, bool), bool dodl, SoftCoreLmda& s1, SoftCoreLmda& s2);

/// The class of every pair of atom groups, 0 for the environment and 1 or 2 for
/// a ligand, as Fortran mutant::mutcls holds it (dlambda.f:grppcls), plus one
/// in two bits each at bits 2 (3 i + k), for pair_mutcls().
int vdwMutclsTable();

/// The van der Waals lambda of ligand group \c ig, 1 or 2, with its chain rule
/// factors to the main lambda: ligand 2 of a relative calculation couples as
/// the complement of vlambda (dlambda.f:grpvlmda).
LmdaFn vdwGroupLmda(int ig);

/// The electrostatic, polarization and van der Waals lambdas with their
/// derivatives to the main lambda while each term takes lambda derivatives
/// (edlmdaActive and its siblings), zero derivatives otherwise, for the launchers
/// of lambda kernels.
LmdaFn elecChain();
/// The neural network coupling of the ligand with its derivatives while they
/// are active, zero derivatives otherwise, like elecChain().
LmdaFn nnChain();
LmdaFn polarChain();
LmdaFn vdwChain();

/// \f$ v_g^n \f$ of ligand group \c ig at its van der Waals lambda, carried to
/// the main lambda, with no derivatives unless \c dodl (dlambda.f:grpvlmda,
/// lmdapwr).
LmdaFn vdwGroupPower(double n, int ig, bool dodl);

/// The weight of each pair of atom groups at power \c n of the van der Waals
/// lambda, \f$ v_c^n \f$ for the class \c c of the pair (mutant::mutcls), none
/// between the two ligands of a relative calculation, with its derivatives only
/// if \c dodl (dlambda.f:grpvwt).
void vdwClassWeights(double n, bool dodl, LmdaFn (&w)[3][3]);

/// The complement \f$ 1-v \f$ of a sub-lambda function, as ligand 2 of a
/// relative calculation couples.
LmdaFn lmdaComplement(const LmdaFn& v);

/// Live dual topology endpoint test (dlambda.f:relneed). An endpoint has to be
/// built only when it carries weight or a lambda derivative of weight \c w.
void dtNeed(const LmdaFn& w, bool& need0, bool& need1);

/// \ingroup ff
/// The electrostatic or polarization scale of each atom group at the coupling
/// value \c lmda, and its derivative with respect to \c lmda
/// (dlambda.f:grpscale), indexed by the mutg group: 0 environment, 1 ligand 1,
/// 2 ligand 2. The environment is unscaled, the charging ligand carries
/// \c lmda, and in a staged relative leg the other ligand is annihilated.
struct GrpScale
{
   real s[3];
   real ds[3];
};

GrpScale grpScale(double lmda);

/// The per-atom group array the group scale is indexed by: the ternary
/// relative labels when relative, the 0/1 mutation flags otherwise.
const int* emGroup();

/// The group of atom \c i on the host as emGroup labels it: 0 for the
/// environment, 1 for a mutated atom, and 1 or 2 by ligand when relative.
int hostGroup(int i);

/// The atoms that charge with the coupling value: ligand 2 in the LIG2 leg of
/// the staged relative schedule, ligand 1 (or the mutated atoms) otherwise.
RdtMask chargeMask();

/// The fully coupled state, the environment plus the charging ligand; the
/// other ligand of a staged relative leg is annihilated.
RdtMask coupledMask();

/// The groups that carry multipoles, polarizability or a lambda slope now. A
/// pair with a site outside the mask contributes nothing, so the pair kernels
/// skip it rather than form 0 * (1/r^n) for two sites that may overlap.
RdtMask elecLiveMask();

/// The groups of elecLiveMask() that also have a scale or a slope at the group
/// scales \c esc; an annihilated site has no multipole and no induced dipole.
RdtMask elecLiveMask(const GrpScale& esc);

/// The group array the pair kernels test against \c elecLiveMask(), or null
/// when every group is live and there is nothing to skip. The multipole and
/// polarization kernels test the null pointer per pair (`ifset:grp`); the
/// plain charge kernel echarge_cu1 takes it as the DEAD template instead,
/// since the run-time test cost it 3%; the fused charge-LJ lambda kernel
/// loads the groups for the vdW classes anyway and tests a flag.
const int* elecDeadGroups();

/// \ingroup ff
/// The scale of each pair of atom groups, indexed by the two group labels of
/// emGroup(), with its first and second derivatives \c dl and \c d2l, already in
/// main lambda units and zero unless the lambda derivatives of the term are
/// active. Bit 3*gi+gk of \c live is set for a group pair with a scale or a
/// derivative; a pair without it contributes nothing and may be skipped.
struct GrpPairScale
{
   real sc[3][3];
   real dl[3][3];
   real d2l[3][3];
   unsigned live;
};

/// Whether the group pair \c gi, \c gk carries a scale or a derivative.
SEQ_ROUTINE
inline bool grpPairScaleLive(const GrpPairScale& ps, int gi, int gk)
{
   return (ps.live >> (3 * gi + gk)) & 1u;
}

/// The multipole pair scale at the electrostatic lambda (empole4.f).
GrpPairScale elecPairScale();

/// \ingroup ff
/// The scale of a site against itself by group, the diagonal of a pair scale
/// table, for the self terms; indexed by group alone, as GrpScale is.
struct GrpSelfScale
{
   real sc[3];
   real dl[3];
   real d2l[3];
};

/// The diagonal of \c ps.
GrpSelfScale grpSelfScale(const GrpPairScale& ps);

/// The charge transfer pair scale at the polarization lambda
/// (dlambda.f:ctlmdasc): the single topology grpPairScale, whatever the
/// polarization topology, since charge transfer is pairwise additive.
GrpPairScale ctScale();

/// \ingroup ff
/// One endpoint subsystem of dual topology polarization and the weights it
/// carries:
///
///     E     <- wa times the subsystem energy
///     dE/dL <- wb times the same
///     d2E   <- wc times the same
///
/// The sub-lambda chain rule is folded into wb and wc, so what the kernel
/// writes is already in main lambda units. \c need is false for an endpoint
/// with neither weight nor a lambda derivative (dtNeed). The weights are in
/// double precision, since the energy of a state is of the whole system.
struct DtPass
{
   RdtMask mask;
   double wa, wb, wc;
   bool need;
};

/// The two endpoints of dual topology polarization at the polarization lambda,
/// in order: the environment alone (endpoint 0) and the fully coupled state
/// (endpoint 1); there is nothing the two share. Returns how many entries were
/// written.
int dtPasses(DtPass out[2]);

/// The two states of the neural network coupling of the ligand at the neural
/// network lambda, like dtPasses(): the ligand uncoupled from the environment
/// (state 0) and the coupled ligand seeing the environment (state 1), mixed as
/// (1-w)*U(0) + w*U(1). Returns how many entries were written.
int nnPasses(DtPass out[2]);

/// Whether a pass can be skipped outright because it contributes to nothing
/// this version computes. The derivative weights only matter when a derivative
/// channel is switched on, so an endpoint that carries no interpolation weight
/// is dead work at, say, calc::v0 even while its wb is nonzero.
///
/// \c counts must be true for a pass whose interactions are the ones analysis
/// reports. Polarization picks that endpoint by its weight (epolar3.f), so the
/// pass also has wa != 0 today, but a pass that owes a count must never be
/// skipped whatever its weights.
inline bool dtPassIsIdle(int vers, const DtPass& p, bool counts)
{
   if (counts)
      return false;
   if (not p.need)
      return true;
   if (p.wa != 0)
      return false;
   return not(vers & calc::dlmda) or (p.wb == 0 and p.wc == 0);
}


/// Quintic switching polynomial
void quinticTaper(double x, double cut, double off, double& taper, double& dtaper, double& d2taper);

/// Maps the main lambda onto the electrostatic, polarization, and van der
/// Waals sub-lambdas and their derivatives (dlambda.f:refreshsublmda).
void mapSubLambda();

bool lmdaSameValue(double a, double b);

bool polTracksEle();

/// Whether poleorig, the unscaled copy of the multipoles, is allocated. Its
/// users gate on this rather than on the pointer, which deallocation leaves
/// dangling for the next system (elec.cpp:mpoleData).
bool usePoleorig();

/// Reads the shared lambda-dynamics state from the Fortran modules.
void dlmda_mech();
void dlmdaData(RcOp op);
void dlmdaData2(RcOp op);
/// Mean and population standard deviation of v[begin, begin+count).
void avgstd(const std::vector<double>& v, int begin, int count, double& avg, double& sd);
/// Whether the samples of the last interval are converged enough to be added
/// to the lambda bias; every interval is accepted unless use_lmdacv is on
/// (dlambda.f:depcriteria).
bool depcriteria(double avg, double sd);
/// Lambda bin index of a lambda value, clamped to [1, nlmda] (dlambda.f:lmdabin).
int lmdaBin(double lambda);
/// Splits the sample interval into its propagation, equilibration and averaging
/// phases (dlambda.f:setlmdaphase).
void setLmdaPhase();
/// Maps the lambda particle coordinate theta onto the main lambda under the
/// selected map, and returns dlambda/dtheta (dlambda.f:lmdathetamap).
void lmdaThetaMap(double theta, double& lmda, double& dldth);
/// Inverts the selected theta map onto the principal branch [0, pi/2]; lambda
/// is clipped to [0,1] first (dlambda.f:lmdathetainv).
void lmdaThetaInv(double lmda, double& theta);
/// Propagates the theta lambda particle under the selected theta map
/// (dlambda.f:lmdalangevin).
void lmdaLangevin();
/// Returns the temperature at which the lambda particle and the Monte Carlo
/// lambda trials move, set by LAMBDA-TEMPERATURE or else the bath temperature;
/// the atoms and every free energy estimate stay at the bath temperature
/// (dlambda.f:lmdatemp).
double lmdaTemp();
/// Takes one Langevin step of the theta lambda particle with the standard
/// normal deviate \p gauss as its random kick (dlambda.f:lmdalangstep).
void lmdaLangStep(double gauss);
/// Advances the OST, metadynamics or ABF lambda bias by one dynamics step:
/// builds the effective lambda derivative, saves the interval samples, deposits
/// the last step or the average of each interval at its end and propagates the
/// lambda particle; the step is \ref lmdastep, which it advances
/// (dlambda.f:elmdadyn).
void elmdaDyn();
/// Free energy estimate at lambda \p lmda and its lambda derivative from the
/// sampled mean force, where an unsampled bin counts as zero mean force; the
/// bias that drives lambda fills those bins instead, via efreeBias
/// (dlambda.f:efreelmda).
void efreeLmda(double lmda, double& eflmda, double& dfdl);
/// Free energy at lambda \p lmda and its lambda derivative by piecewise-linear
/// integration of the mean force profile \p fprof given at the lambda bin
/// centers, indexed 1..nlmda (dlambda.f:efreeprof).
void efreeProf(double lmda, const std::vector<double>& fprof, double& eflmda, double& dfdl);
/// Free energy at lambda \p lmda that the adaptive bias removes, and its lambda
/// derivative, from the mean force that drives lambda, in which the unsampled
/// bins are filled from the sampled ones within the lambda reach given by
/// lmdafillr if use_lmdafill is set; it is the only route by which filled
/// values reach an energy or force, and no free energy estimate may call it
/// (dlambda.f:efreebias).
void efreeBias(double lmda, double& eflmda, double& dfdl);
/// Free energy at lambda \p lmda and its lambda derivative from the mean force
/// profile \p fprof whose bin weights are \p fwt, after the bins without weight
/// are filled from those with weight within the reach lmdafillr if
/// use_lmdafill is set; only efreeBias calls it (dlambda.f:efreefill).
void efreeFill(double lmda, const std::vector<double>& fprof, const std::vector<double>& fwt,
   double& eflmda, double& dfdl);
/// Whether the mean force of lambda bin \p ilmda comes from data, which is any
/// total weight in the bin; efreeFill applies the same test to the weights it
/// is given, so only the tests call it (dlambda.f:lmdasampled).
bool lmdaSampled(int ilmda);
/// Adds the dU/dlambda sample \p f to the sum \p fsum, total weight \p fwt and
/// mean force \p fmean of lambda bin \p ilmda, once or, if \p weighted is set,
/// with the weight exp(g/RT) at the bath temperature that undoes the bias \p g
/// it was deposited under; weighted sums of a bin are kept relative to the
/// largest g they hold, \p gmax, so no weight exceeds one. All arrays are
/// indexed 1..nlmda (dlambda.f:addbinsample).
void addBinSample(int ilmda, double f, double g, bool weighted, std::vector<double>& fsum,
   std::vector<double>& fwt, std::vector<double>& gmax, std::vector<double>& fmean);
/// Whether LAMBDA-BIASDROP or LAMBDA-BIASKEEPN limits the samples the bias
/// keeps, so that the bias reads the mean force of the kept samples in place of
/// that of every sample (dlambda.f:lmdabkeep).
bool lmdabKeep();
/// Updates the mean force of the samples that LAMBDA-BIASDROP and
/// LAMBDA-BIASKEEPN keep after a new history entry is saved, or builds it from
/// the whole history if \p full is set. LAMBDA-BIASDROP leaves out the entries
/// saved at a step no later than lmdadropf times the step of the newest entry,
/// and LAMBDA-BIASKEEPN all but the lmdakeepn most recent entries; an entry
/// counts only if both keep it, and the newest is never left out. The entries
/// saved since the last update are added and those the cutoff has passed are
/// removed, so the kept entries always match the cutoff exactly, at an average
/// cost per entry that does not grow with the history, and no entry is ever
/// subtracted (dlambda.f:lmdadropupd).
void lmdaDropUpd(bool full);
/// Sizes the mean force of the samples the bias keeps to the lambda bins and
/// empties it, with no entry left out; the links and stored totals of the kept
/// entries exist only if lmdabKeep() (dlambda.f:clearlmdabias).
void clearLmdaBias();
/// Frees the mean force of the samples the bias keeps.
void freeLmdaBias();
/// Copies the sampled mean force \p fsamp of \p nbin lambda bins into \p fbias
/// and fills the bins flagged false in \p sampled from sampled bins no more
/// than \p nreach bins away: a gap between two sampled bins at most 2*nreach
/// bins apart is interpolated linearly, in a wider gap or past either end of the
/// data a bin within reach copies the nearest sampled bin, and any other bin is
/// zero. A reach of at least \p nbin fills every bin, and a reach of zero fills
/// none. All arrays are indexed 1..nbin (dlambda.f:lmdafill).
void lmdaFill(int nbin, const std::vector<double>& fsamp, const std::vector<bool>& sampled,
   int nreach, std::vector<double>& fbias);
/// Total free energy change from the mean force, efreeLmda over the whole
/// lambda range (dlambda.f:efreetot).
double efreeTot();

/// Adopts the schedule of sequential lambda windows built by the Fortran
/// keyword parser (mutate.f:mutate_window, dlambda.f:setlmdasched).
void lmdaWinData(RcOp op);
/// Reads the window boundaries, the current window and the main lambda after
/// the Fortran layout of the windows over a run (dlambda.f:initlmdawin).
void lmdaWinFromFortran();
/// Number of dynamics steps in lambda window \c iwin, counted from 1, and the
/// number of those steps at its start that are discarded as equilibration
/// (dlambda.f:lmdawinsize).
void lmdaWinSize(int iwin, int& nlen, int& neq);
/// Position of a dynamics step within the production portion of the current
/// lambda window; zero while the window is equilibrating, once the schedule
/// has run out, or when the windows were never laid out (dlambda.f:lmdawinphase).
void lmdaWinPhase(int istep, int& iprod);
/// Advances the adaptive lambda bias and the lambda particle by one dynamics
/// step, takes the sample that a sequential lambda method collects at each
/// step, and attempts the Monte Carlo move of an adaptively biased lambda;
/// called once the step is complete and before the trajectory is saved, so
/// anything finished on a step is written out on that step
/// (dlambda.f:lmdawindyn).
void lmdaWinDyn(int istep);
/// Attempts a Monte Carlo change of the main lambda at fixed coordinates, in
/// place of propagating the lambda particle, once the step and its deposit are
/// complete (dlambda.f:lmdamonte). The energy of the step is \ref esum, which
/// an accepted move replaces with the energy at the new lambda; a rejected
/// move leaves the step as it was. The step within the sample interval is
/// \ref lmdastep, as elmdaDyn has just advanced it.
void lmdaMonte();
/// Stops OST, metadynamics or ABF dynamics that has no thermostat or runs at
/// 0 K, as the bias, the lambda particle and Monte Carlo lambda moves work at a
/// set temperature, which the OST and metadynamics histories store. For the
/// dynamic program, once the ensemble is known and before the system is set up,
/// so it reads the Fortran flags (dynamic.f).
void lmdaDynCheck();
/// Opens the adaptive bias history file of the dynamic program, continuing an
/// existing one (eost.f:initostfile, initmetafile, eabf.f:initabffile), and
/// copies the restored lambda particle, step count and flambda grid from the
/// Fortran modules. Called before the system is set up, so that the initial
/// forces are those at the restored lambda; eostData and eabfData then copy a
/// continued history and rebuild the bias before those forces.
void lmdaBiasOpen();
/// Moves the main lambda to the next window in the schedule; past the final
/// window further calls have no effect (dlambda.f:nextlmdawin).
void nextLmdaWin();
/// Moves on to the next lambda window once the final dynamics step of the
/// current window has been taken (dlambda.f:lmdawinstep).
void lmdaWinStep(int istep);

TINKER_EXTERN bool use_dlmda;
/// Whether the second, force and virial lambda derivatives are needed beyond
/// the first; set by the LAMBDA-DERIV2 keyword and by OST (mutate.f).
TINKER_EXTERN bool use_d2lmda;
TINKER_EXTERN bool use_epdt;
/// Whether the multipoles take the dual topology path of the polarization, at the same weight (emdtMech(); Tinker does
/// not have it). Only with use_epdt, and instead of use_emast.
TINKER_EXTERN bool use_emdt;
/// Whether polarization takes the single topology path, evaluated from one
/// parameter state at plambda (mutate.f:use_prst).
TINKER_EXTERN bool use_prst;
TINKER_EXTERN bool use_mainlmda;

TINKER_EXTERN bool use_edlmda;
TINKER_EXTERN bool use_pdlmda;
TINKER_EXTERN bool use_vdlmda;
/// Whether the RESTRAIN-CV restraint takes its lambda derivatives: use_dlmda,
/// CV-LMDA-MAP and the restraint on (mutate.f:setdlmdaterms).
TINKER_EXTERN bool use_cvdlmda;
/// Whether the neural network coupling of the ligand takes its lambda
/// derivatives: use_dlmda, a driven neural network map, mutated atoms and
/// NNTERM METAL (mutate.f:setdlmdaterms).
TINKER_EXTERN bool use_nndlmda;

TINKER_EXTERN bool use_epast;

// Which lambda-dynamics method owns the main lambda.
TINKER_EXTERN bool use_ost;
TINKER_EXTERN bool use_meta;
TINKER_EXTERN bool use_ti;
/// Free energy perturbation over the lambda windows: the main lambda moves
/// from window to window, without any use of the lambda derivative.
TINKER_EXTERN bool use_fep;
TINKER_EXTERN bool use_abf;

/// Only the first lambda derivative is built unless use_d2lmda asks for the
/// second, force and virial ones (dlambda.f zeroes them otherwise). Single
/// topology polarization, which has no chain rule past the first, is only
/// chosen when use_d2lmda is off.
inline int lmdaDerivMask(int flag, bool term_driven)
{
   if (not term_driven)
      return 0;
   bool reduced = not use_d2lmda;
   int b = 0;
   if (flag & calc::energy) {
      b += calc::energy_dlmda1;
      if (not reduced)
         b += calc::energy_dlmda2;
   }
   if ((flag & calc::grad) and not reduced)
      b += calc::grad_dlmda;
   if ((flag & calc::virial) and not reduced)
      b += calc::virial_dlmda;
   return b;
}

/// The version a term driven by lambda takes: v1 and v4 gain the lambda
/// derivative bits of lmdaDerivMask (v7 to v10), the others stay plain.
inline int lmdaDerivVers(int vers, bool term_driven)
{
   if (vers != calc::v1 and vers != calc::v4)
      return vers;
   return vers | lmdaDerivMask(vers, term_driven);
}

/// Whether version \c vers takes lambda derivatives; every version
/// lmdaDerivVers builds takes at least the first.
constexpr bool lmdaDodl(int vers)
{
   return vers & calc::energy_dlmda1;
}

/// The SOFTCORE flag of a van der Waals-like pair kernel in a run without
/// mutated atoms: off for a plain version, but on for a lambda derivative
/// version, whose kernel always carries it, so that no lambda kernel without
/// it is instantiated.
constexpr bool softCoreUnmutated(int vers)
{
   return lmdaDodl(vers);
}

/// Calls \c launch with the SOFTCORE flag of the kernel version \c Ver,
/// \c std::true_type or \c std::false_type.
template <class Ver, class F>
void softCoreVariant(bool mutated, F&& launch)
{
   if (mutated)
      launch(std::true_type{});
   else
      launch(std::integral_constant<bool, softCoreUnmutated(Ver::value)>{});
}

/// The one main lambda, mirroring mutant::lambda. Whichever method owns it --
/// OST, metadynamics, TI, or a fixed value from the LAMBDA keyword -- drives it,
/// and every sub-lambda is mapped from it by mapSubLambda().
TINKER_EXTERN double lambda;

//====================================================================//
//         adaptive lambda bias state shared by OST and ABF           //
//====================================================================//

// sample interval and history bookkeeping.
TINKER_EXTERN int lmdastep;       ///< dynamics step count of the adaptive lambda bias.
TINKER_EXTERN int lmdaintv;       ///< steps in each adaptive bias sample interval.
TINKER_EXTERN int lmdanpa;        ///< steps propagating the lambda particle.
TINKER_EXTERN int lmdanpb;        ///< steps equilibrating at the frozen lambda.
TINKER_EXTERN int lmdanpc;        ///< steps averaged at the frozen lambda.
TINKER_EXTERN int nlmda;          ///< number of lambda bins.
TINKER_EXTERN int nlmdahist;      ///< number of saved lambda bias history entries.
TINKER_EXTERN int sizelmdahist;   ///< allocation size of the lambda bias history.
TINKER_EXTERN double wlmda;       ///< width of lambda bins.
TINKER_EXTERN double wlmda2;      ///< half width of lambda bins.
TINKER_EXTERN double lmdaparatio; ///< interval fraction propagating the lambda particle.
TINKER_EXTERN double lmdapbratio; ///< interval fraction equilibrating at fixed lambda.

// convergence gate for accepting the interval samples of OST and ABF.
TINKER_EXTERN bool use_lmdacv;    ///< gate the interval samples by convergence.
TINKER_EXTERN double lmdacvstd;   ///< max interval deviation of dU/dlambda.
TINKER_EXTERN double lmdacvrat;   ///< max ratio of interval deviation to its average.

// theta lambda particle, lambda = lmdaThetaMap(theta).
TINKER_EXTERN double lmdatheta;   ///< theta coordinate used to propagate lambda.
TINKER_EXTERN double lmdavtheta;  ///< velocity of the theta lambda coordinate.
TINKER_EXTERN double lmdamass;    ///< fictitious mass of the theta lambda coordinate.
TINKER_EXTERN double lmdafric;    ///< friction coefficient of the theta lambda coordinate.
TINKER_EXTERN double lmdakelvin;  ///< temperature of the lambda particle in Kelvin; zero follows the bath.
TINKER_EXTERN double lmdadt;      ///< time step of the theta lambda coordinate.
TINKER_EXTERN double lmdathalpha;  ///< sharpness of the smoothed triangle theta map.
TINKER_EXTERN LmdaThMap lmdathmap; ///< theta -> main lambda mapping type.

// whether OST and ABF hold lambda to equilibrate and average, or sample it moving.
TINKER_EXTERN bool use_lmdahold;  ///< OST/ABF hold lambda, else lambda moves every step.

// whether OST and ABF record the last step of each interval or its averages.
TINKER_EXTERN bool use_lmdalast;  ///< OST/ABF record the last step, else the interval average.

// Monte Carlo trial moves of the main lambda, in place of the lambda particle.
TINKER_EXTERN bool use_lmdamc;    ///< move the main lambda by Monte Carlo trials.
TINKER_EXTERN int lmdamctrial;    ///< mean number of steps between lambda trial moves.
TINKER_EXTERN double lmdamcmove;  ///< largest change of lambda in a trial move.
TINKER_EXTERN int nlmdamctry;     ///< number of lambda trial moves attempted.
TINKER_EXTERN int nlmdamcacc;     ///< number of lambda trial moves accepted.

// fill of the bias mean force in lambda bins without data.
TINKER_EXTERN bool use_lmdafill;  ///< fill unsampled bins of the bias mean force.
TINKER_EXTERN double lmdafillr;   ///< lambda reach of the fill of unsampled bins.

// samples that LAMBDA-BIASDROP and LAMBDA-BIASKEEPN leave out of the bias.
TINKER_EXTERN bool use_lmdadrop;  ///< the bias drops the oldest samples.
TINKER_EXTERN double lmdadropf;   ///< fraction of the run whose samples the bias drops.
TINKER_EXTERN bool use_lmdakeep;  ///< the bias keeps only the lmdakeepn most recent samples.
TINKER_EXTERN int lmdakeepn;      ///< most recent history entries the bias may keep.
TINKER_EXTERN int nlmdadrop;      ///< oldest history entries left out of the bias.
TINKER_EXTERN int nlmdabadd;      ///< history entries added to the kept mean force.

// current-step derived quantities and interval averages. The unbiased
// dU/dlambda is \ref dedl itself.
TINKER_EXTERN double deffdl;      ///< effective lambda derivative for propagation.
TINKER_EXTERN double lmdadfdl;    ///< bias free energy derivative saved for dynamics.
TINKER_EXTERN double lmdaddgdl;   ///< current dDeltaG/dlambda of the lambda bias.
TINKER_EXTERN double lmdadeltag;  ///< current free energy estimate of the lambda bias.
TINKER_EXTERN double lmdaavg;     ///< interval average of the main lambda, or its recorded last step after a deposit.
TINKER_EXTERN double lmdastd;     ///< interval deviation of the main lambda.
TINKER_EXTERN double dedlavg;     ///< interval average of dU/dlambda, or its recorded last step after a deposit.
TINKER_EXTERN double dedlstd;     ///< interval deviation of dU/dlambda.

// saved history (1-based, element 0 unused).
TINKER_EXTERN std::vector<int> lmdaihist;    ///< step at which each history entry was saved.
TINKER_EXTERN std::vector<double> lmdalhist; ///< lambda value of each history entry.
TINKER_EXTERN std::vector<double> lmdafhist; ///< dU/dlambda value of each history entry.

// per-step sample buffers, size lmdaintv, indexed 0..lmdaintv-1.
TINKER_EXTERN std::vector<double> lmdallist; ///< lambda values saved within an interval.
TINKER_EXTERN std::vector<double> lmdaflist; ///< dU/dlambda values saved within an interval.

// free energy mean force per lambda bin, size nlmda+1, indexed 1..nlmda.
TINKER_EXTERN std::vector<double> lmdafmean; ///< mean force of each lambda bin that drives lambda,
                                             ///< zero in a bin without data; the bias reads a filled
                                             ///< copy built in efreeBias; for OST a copy of the kernel
                                             ///< or the sample mean force, whichever OST-MEANFORCE
                                             ///< selects.
TINKER_EXTERN std::vector<double> lmdafsum;  ///< weighted dU/dlambda sum of each lambda bin.
TINKER_EXTERN std::vector<double> lmdafwt;   ///< total weight of each lambda bin, a sample count for
                                             ///< ABF; for OST both are scaled by a factor of the bin,
                                             ///< gkernelmax or gsamplemax, so only their ratio and a
                                             ///< positive weight have a meaning.

// mean force of the samples that LAMBDA-BIASDROP and LAMBDA-BIASKEEPN keep, size
// nlmda+1, indexed 1..nlmda; the bias reads it in place of lmdafmean if
// lmdabKeep().
TINKER_EXTERN std::vector<double> lmdabmean; ///< kept mean force of each lambda bin, zero without
                                             ///< kept data.
TINKER_EXTERN std::vector<double> lmdabwt;   ///< total weight of the kept samples of each bin, for
                                             ///< OST relative to lmdabgmax.
TINKER_EXTERN std::vector<double> lmdabgmax; ///< reference g of the kept OST samples of each bin.

// the kept entries of each lambda bin, linked in the order they were saved and
// split into an older half, whose entries each store the total from that entry
// to the newest one of the half, and a newer half with a running total, so that
// removing the oldest entry never subtracts. Allocated only if lmdabKeep(); an
// index of zero stands for no entry.
TINKER_EXTERN std::vector<int> lmdabfirst; ///< oldest kept history entry of each bin.
TINKER_EXTERN std::vector<int> lmdablast;  ///< newest kept history entry of each bin.
TINKER_EXTERN std::vector<int> lmdabsplit; ///< first entry of the newer half of each bin, zero if
                                           ///< that half is empty.
TINKER_EXTERN std::vector<double> lmdabbs; ///< weighted dU/dlambda sum of the newer half of each
                                           ///< bin, for OST relative to lmdabbg.
TINKER_EXTERN std::vector<double> lmdabbw; ///< total weight of the newer half of each bin.
TINKER_EXTERN std::vector<double> lmdabbg; ///< reference g of the newer half of each bin.

// per history entry, indexed as the history is and grown along with it.
TINKER_EXTERN std::vector<int> lmdabnext;     ///< next newer kept entry in the same bin.
TINKER_EXTERN std::vector<int> lmdabprev;     ///< next older kept entry in the same bin.
TINKER_EXTERN std::vector<double> lmdabsufs;  ///< weighted dU/dlambda sum from each entry of an
                                              ///< older half to the newest entry of that half.
TINKER_EXTERN std::vector<double> lmdabsufw;  ///< total weight of that sum.
TINKER_EXTERN std::vector<double> lmdabsufg;  ///< reference g of that sum.

//====================================================================//
//      sequential lambda windows, shared by the window methods       //
//====================================================================//

TINKER_EXTERN int lmdawin;         ///< index of the current sequential lambda window, from 1.
TINKER_EXTERN int lmdawineq;       ///< equilibration steps in the current lambda window.
TINKER_EXTERN int lmdawinlen;      ///< total dynamics steps in the current lambda window.
TINKER_EXTERN int nlmdawin;        ///< number of sequential lambda windows.
TINKER_EXTERN double lmdawinratio; ///< fraction of each lambda window spent equilibrating.

/// Last dynamics step belonging to each lambda window; empty until the windows
/// are laid out over a run.
TINKER_EXTERN std::vector<int> lmdawinend;
TINKER_EXTERN std::vector<double> lmdawinfrac; ///< fraction of the run spent in each lambda window.
TINKER_EXTERN std::vector<double> lmdawinlist; ///< main lambda of each window in schedule order.

//====================================================================//
//        main lambda -> sub-lambda mapping, shared by all methods    //
//====================================================================//

/// \ingroup ff
/// The map from the main lambda onto one sub-lambda (dlambda.f:sublmdamap):
/// its type, whether the main lambda drives the sub-lambda at all, and the
/// parameters of each map type.
struct LmdaMap
{
   Lmdamap type;
   bool on;        ///< whether the sub-lambda follows the main lambda
   int exp;        ///< EXP exponent
   int invn;       ///< INV exponent
   double inveps;  ///< INV shift
   int apmn;       ///< APM exponent
   double apmrho;  ///< APM endpoint slope ratio
   double qnt0;    ///< QNT window start
   double qnt1;    ///< QNT window end
};

/// Whether two maps give the same sub-lambda at every main lambda.
bool sameLmdaMap(const LmdaMap& a, const LmdaMap& b);

TINKER_EXTERN LmdaMap elmdamap; ///< electrostatic sub-lambda map
TINKER_EXTERN LmdaMap plmdamap; ///< polarization sub-lambda map
TINKER_EXTERN LmdaMap vlmdamap; ///< van der Waals sub-lambda map
TINKER_EXTERN LmdaMap cvlmdamap; ///< collective variable sub-lambda map (RESTRAIN-CV)
TINKER_EXTERN LmdaMap nnlmdamap; ///< neural network sub-lambda map (NN-LMDA-MAP)

//====================================================================//
//        staged relative free energy schedule                        //
//====================================================================//

/// Whether the staged two-ligand relative free energy schedule is active; the
/// only relative free energy there is, so a second ligand group requires it.
/// When off, the sub-lambdas move together under the ordinary maps above.
TINKER_EXTERN bool use_rel;

/// The side of the van der Waals morph that holds the main lambda; set by
/// mapSubLambda() (dlambda.f:relstgside).
TINKER_EXTERN RelStage relstage;

// Whether each leg is declared by the REL-STAGE keyword, and the main lambda
// range it spans, indexed by RelLeg.
TINKER_EXTERN bool use_relstg[nrelleg];
TINKER_EXTERN double relstglo[nrelleg];
TINKER_EXTERN double relstghi[nrelleg];


// first and second derivatives of each sub-lambda w.r.t. the main lambda.
TINKER_EXTERN double deldlmda;
TINKER_EXTERN double dpldlmda;
TINKER_EXTERN double dvldlmda;
TINKER_EXTERN double d2eldlmda2;
TINKER_EXTERN double d2pldlmda2;
TINKER_EXTERN double d2vldlmda2;

/// The electrostatic, polarization and van der Waals sub-lambdas (mutant.f), in
/// double on the host; kernels take them as real. Their derivatives are above.
TINKER_EXTERN double elam;
TINKER_EXTERN double plam;
TINKER_EXTERN double vlam;

/// The collective variable sub-lambda of the RESTRAIN-CV restraint, held at
/// CV-LAMBDA unless CV-LMDA-MAP drives it, with its derivatives.
TINKER_EXTERN double cvlam;
TINKER_EXTERN double dcvldlmda;
TINKER_EXTERN double d2cvldlmda2;

/// The neural network coupling of the ligand (NN-LAMBDA), held unless the main
/// lambda drives it through NN-LMDA-MAP or the LIGNN2 and LIGNN1 legs, with its
/// derivatives; the neural network energy mixes its uncoupled and coupled
/// states with this weight.
TINKER_EXTERN double nnlam;
TINKER_EXTERN double dnnldlmda;
TINKER_EXTERN double d2nnldlmda2;

/// Whether a term whose lambda derivatives are enabled by \c use must compute
/// them, given the first and second derivatives of its sublambda map: they are
/// needed while the map has slope, or curvature when second derivatives are
/// requested, since the chain rule zeroes them otherwise (dlambda.f:lmdadrv).
inline bool lmdaDrv(bool use, double dl, double d2l)
{
   return use and (dl != 0 or (use_d2lmda and d2l != 0));
}

/// Whether a term takes its lambda derivative now (lmdaDrv). A flat map, such
/// as a quintic taper away from its window, zeroes the chain rule, and the
/// plain version gives the same energy and gradient for less work (gradient.f:
/// edrv, pdrv; dlambda.f:vdlflags). Allocation and the kernel family still
/// follow use_*dlmda.
inline bool edlmdaActive()
{
   return lmdaDrv(use_edlmda, deldlmda, d2eldlmda2);
}

inline bool pdlmdaActive()
{
   return lmdaDrv(use_pdlmda, dpldlmda, d2pldlmda2);
}

inline bool vdlmdaActive()
{
   return lmdaDrv(use_vdlmda, dvldlmda, d2vldlmda2);
}

/// The RESTRAIN-CV restraint follows the collective variable sub-lambda, held
/// or flat away from a QNT window like the others.
inline bool cvdlmdaActive()
{
   return lmdaDrv(use_cvdlmda, dcvldlmda, d2cvldlmda2);
}

/// The neural network coupling follows its own sub-lambda like the others.
inline bool nndlmdaActive()
{
   return lmdaDrv(use_nndlmda, dnnldlmda, d2nnldlmda2);
}

/// Whether the multipoles stay unscaled and each site's group scale is applied
/// on the fly (single topology electrostatics). Set with use_edlmda unless the
/// electrostatics is in dual topology (use_emdt), but kept
/// for the whole run while the numerical lambda derivative switches use_edlmda
/// off around its energies.
TINKER_EXTERN bool use_emast;


TINKER_EXTERN int epdtexp;
/// The mutation group of each atom (mutant.f:mutg: 0 environment, 1 or 2
/// ligand), on the device whenever there are mutated atoms.
TINKER_EXTERN int* rdt_group;

TINKER_EXTERN real (*poleorig)[MPL_TOTAL];
TINKER_EXTERN real* polarityorig;


TINKER_EXTERN EnergyBuffer dedl_buf;
TINKER_EXTERN EnergyBuffer demdl_buf;
TINKER_EXTERN EnergyBuffer depdl_buf;
TINKER_EXTERN EnergyBuffer devdl_buf;
TINKER_EXTERN EnergyBuffer decvdl_buf;
TINKER_EXTERN EnergyBuffer denndl_buf;

TINKER_EXTERN energy_prec dedl;
TINKER_EXTERN energy_prec demdl;
TINKER_EXTERN energy_prec depdl;
TINKER_EXTERN energy_prec devdl;
TINKER_EXTERN energy_prec decvdl;
TINKER_EXTERN energy_prec denndl;

TINKER_EXTERN EnergyBuffer d2edl2_buf;
TINKER_EXTERN EnergyBuffer d2emdl2_buf;
TINKER_EXTERN EnergyBuffer d2epdl2_buf;
TINKER_EXTERN EnergyBuffer d2evdl2_buf;
TINKER_EXTERN EnergyBuffer d2ecvdl2_buf;
TINKER_EXTERN EnergyBuffer d2enndl2_buf;

TINKER_EXTERN energy_prec d2edl2;
TINKER_EXTERN energy_prec d2emdl2;
TINKER_EXTERN energy_prec d2epdl2;
TINKER_EXTERN energy_prec d2evdl2;
TINKER_EXTERN energy_prec d2ecvdl2;
TINKER_EXTERN energy_prec d2enndl2;

/// \ingroup ff
/// The two lambda-derivative energy channels of one term, dE/dL and d2E/dL2.
/// They follow the same storage policy as TermBuffer: private under analysis,
/// where the term reports a breakdown of its own, and aliased onto the shared
/// dedl_buf/d2edl2_buf otherwise, where the kernels add into the total directly
/// and there is nothing to zero or reduce.
class LmdaBuffer
{
public:
   /// Binds the term's buffers and host scalars, and allocates or frees as the
   /// policy requires. \c driven is false when the main lambda does not drive
   /// this term, which leaves both channels unused; \c active tells whether
   /// the term takes its lambda derivatives now (lmdaDrv).
   void manage(RcOp op, int flag, bool driven, bool (*active)(), EnergyBuffer* dl1, EnergyBuffer* dl2,
      energy_prec* term1, energy_prec* term2);

   /// Clears whichever channels this version asks for while the term is active.
   void zero(int vers) const;

   /// Reduces them into the term's scalars and the totals.
   void flush(int vers) const;

private:
   int channels(int vers) const;

   EnergyBuffer* mDl1 = nullptr;
   EnergyBuffer* mDl2 = nullptr;
   energy_prec* mTerm1 = nullptr;
   energy_prec* mTerm2 = nullptr;
   bool (*mActive)() = nullptr;
   int mFlag = 0;
   int mMask = 0;
};

/// \ingroup ff
/// The sub-lambdas whose terms share one pair of lambda-derivative channels.
enum class LmdaTerm
{
   ELEC,  ///< demdl_buf and d2emdl2_buf: atomic multipoles and partial charges (echarge1.f adds to demdl)
   POLAR, ///< depdl_buf and d2epdl2_buf: polarization and charge transfer (echgtrn1.f adds to depdl)
   VDW,   ///< devdl_buf and d2evdl2_buf: van der Waals, Pauli repulsion and damped dispersion (erepel1.f and
          ///< edisp1.f add to devdl)
   COLVAR, ///< decvdl_buf and d2ecvdl2_buf: the RESTRAIN-CV restraint on a collective variable
   NN,     ///< denndl_buf and d2enndl2_buf: the neural network coupling of the ligand
};

/// Number of LmdaTerm values.
constexpr int nlmdaterm = 5;

/// \ingroup ff
/// One sub-lambda term with its own pair of lambda derivative channels: whether
/// the run has it, the flag that it takes lambda derivatives and the Fortran
/// flag (fortranUse) that flag mirrors, whether it takes them now, and its channel buffers
/// and scalars. Everything that walks the terms reads this table, so a term is
/// registered once.
struct LmdaTermInfo
{
   LmdaTerm term;
   bool (*present)();
   bool* use;
   int* fortranUse;
   bool (*active)();
   EnergyBuffer* dl1;
   EnergyBuffer* dl2;
   energy_prec* term1;
   energy_prec* term2;
};

/// The table of the sub-lambda terms, in LmdaTerm order, nlmdaterm long.
const LmdaTermInfo* lmdaTerms();

/// \ingroup ff
/// The channels of the terms of sub-lambda \c t. One owner allocates them
/// whenever any of those terms is on (lmdaChannelsData), and each term zeroes
/// them before its own kernels and flushes them after, so the shares add up in
/// the term's scalar.
LmdaBuffer& lmdaChannel(LmdaTerm t);

/// \ingroup ff
/// Manages the four pairs of lambda-derivative channels.
void lmdaChannelsData(RcOp op);

TINKER_EXTERN VirialBuffer dvirdl_buf;

TINKER_EXTERN virial_prec dvirdl[9];

TINKER_EXTERN grad_prec* dfdlx;
TINKER_EXTERN grad_prec* dfdly;
TINKER_EXTERN grad_prec* dfdlz;

TINKER_EXTERN real* dltrqx;
TINKER_EXTERN real* dltrqy;
TINKER_EXTERN real* dltrqz;

// PME reciprocal-space lambda derivative.
TINKER_EXTERN real (*dlcmp)[10];
TINKER_EXTERN real (*dlfmp)[10];
TINKER_EXTERN real (*dlcphi)[10];
TINKER_EXTERN real (*dlfphi)[20];
}

extern "C"
{
   class DLMDA
   {
      int foo;
   };

   class NON_DLMDA
   {
      int foo;
   };

}
