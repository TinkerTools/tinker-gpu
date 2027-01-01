#pragma once
#include "ff/modamoeba.h"
#include "ff/precision.h"
#include "tool/error.h"
#include "tool/rcman.h"

#include <array>
#include <vector>

namespace tinker {
enum class RdtMask : unsigned;

/// \ingroup polar
/// \{
// electrostatic field due to permanent multipoles
void dfield(real (*field)[3], real (*fieldp)[3]);
void dfieldNonEwald(real (*field)[3], real (*fieldp)[3]);
void dfieldEwald(real (*field)[3], real (*fieldp)[3]);
void dfieldEwaldRecipSelfP1(real (*field)[3]);

// mutual electrostatic field due to induced dipole moments
// -Tu operator
void ufield(const real (*uind)[3], const real (*uinp)[3], real (*field)[3], real (*fieldp)[3]);
void ufieldNonEwald(const real (*uind)[3],
                    const real (*uinp)[3], //
                    real (*field)[3],
                    real (*fieldp)[3]);
void ufieldEwald(const real (*uind)[3], const real (*uinp)[3], real (*field)[3], real (*fieldp)[3]);
void ufieldEwaldReal(const real (*uind)[3], const real (*uinp)[3], real (*field)[3], real (*fieldp)[3]);

/// \page pcg The PCG method in Tinker9 is implemented as follows
///
/// 1. Goal: To solve Au = E, where A = 1/a + T.
///    - (a) E:   external field;
///    - (b) a:   polarizability;
///    - (c) -Tu: mutual induced field; i.e., \c ufield(u).
///
/// 2. Guess initial induced dipole: u.
///    - (a) Predict:      u = \c fromPrediction
///    - (b) Direct guess: u = aE
///    - (c) Zero:         u = 0
///
/// The OpenACC solvers go on as follows.
///
/// 3. Compute initial residual: r = E - Au
///    - (a) Predict:      r = (aE-u)/a + \c ufield(u)
///    - (b) Direct guess: r = \c ufield(aE)
///    - (c) Zero:         r = E
///
/// 4. p = Mr; s0 = rMr
///    - M is the preconditioner which approximates the inverse of A.
///
/// 5. While not converged (r is still big):
///    - (a) g = s0 / pAp, where Ap = p/a - \c ufield(p)
///    - (b) u = u + gp
///    - (c) r = r - gAp
///    - (d) s = rMr
///    - (e) b = s / s0
///    - (f) p = Mr + bp; s0 = s
/// 6. Peek: u = u + peek*a*r -- optional, empirical.
///
/// The CUDA solver uses the method of Chronopoulos and Gear. It gives the same dipoles, but A acts on the
/// preconditioned residual z instead of p, which leaves fewer passes over the vectors.
///
/// 3. r = (aE-u)/a + \c ufield(u) for every guess; z = Mr; s0 = 0
///
/// 4. While not converged:
///    - (a) w = Az = z/a - \c ufield(z); s = rz; d = zw
///    - (b) b = s / s0, or 0 at first; g = s / (d - bs/g0), where g0 is the last g; s0 = s
///    - (c) p = z + bp; q = w + bq, which is Ap
///    - (d) u = u + gp; r = r - gq
///    - (e) z = Mr
/// 5. Peek: z and p make up one more search direction, since (e) comes before the test for convergence. Along it, the
///    step is peek times the last g.
///
/// Its preconditioner is a polynomial of T (precondPolynomial()). Both solvers test the r of
/// their last step against POLAR-EPS before the peek.

/// The models of the mutual field.
enum class UfieldModel
{
   AMOEBA, ///< \c ufield, of two sets of dipoles
   APLUS,  ///< \c ufieldAplus
   HIPPO   ///< \c ufieldChgpen
};

/// The solver of the CUDA platform. Starts from the guess in \c uind, and for AMOEBA in \c uinp, which is null for the
/// others. \c polscl is #polscale with exchange polarization, or null.
void pcgSolve_cu(UfieldModel, real (*uind)[3], real (*uinp)[3], const real (*polscl)[3][3]);
/// Adds the mutual field of the pairs of atoms, in real space with Ewald.
void pcgField_cu(UfieldModel, const real (*uind)[3], const real (*uinp)[3], real (*field)[3], real (*fieldp)[3]);
/// Its preconditioner, for tests.
void pcgPrecond_cu(UfieldModel, const real (*rsd)[3], const real (*rsdp)[3], real (*zrsd)[3], real (*zrsdp)[3]);
/// The coefficients c of its preconditioner, alpha (c0 - T alpha (c1 - T alpha c2)). T is the coupling of the dipoles
/// within the cutoff of the preconditioner without Ewald, for which the inverse of 1/alpha + T is what a preconditioner
/// should be.
std::array<real, 3> precondPolynomial();

// preconditioners of the OpenACC solvers
void diagPrecond(const real (*rsd)[3], const real (*rsdp)[3], real (*zrsd)[3], real (*zrsdp)[3]);

void sparsePrecondApply(const real (*rsd)[3],
                        const real (*rsdp)[3], //
                        real (*zrsd)[3],
                        real (*zrsdp)[3]);

void ulspredSave(const real (*uind)[3], const real (*uinp)[3]);

/// The induced dipole predictor a run uses: the choice the Fortran reader made
/// (predict.f), except for the dynamics of free energy perturbation, of the
/// adaptive lambda bias methods and of dual topology polarization, where the
/// reader turns prediction off and the POLAR-PREDICT keyword is read again here.
/// Throws for an unknown predictor; unsupportedData() calls it early for that.
UPred polarPredictor();
/// Extrapolates the starting dipoles from the full history. An atom of zero
/// polarizability gets none: the solve never moves its dipole, and a history
/// saved while it was polarizable would otherwise leave one there. A trial takes
/// the newest dipoles of the history as they are: it is at the time of the last
/// save, and extrapolating would give the dipoles of the next step.
void ulspredSum(real (*uind)[3], real (*uinp)[3]);

/// A predictor history is extrapolated only by solves at the polarization state
/// it was built for, and only if it was saved in the previous energy call that
/// saved any: lambda windows, a moving lambda particle and accepted Monte Carlo
/// lambda moves change the single topology state, and a skipped dual topology
/// pass leaves its endpoint's history behind. Dual topology solves two states
/// that do not move with lambda and keeps a history for each, picked by state.
/// Allocates the second history after the epolar data routines allocate the
/// globals, and frees it before they free them; \c two_sets is whether the
/// system keeps the uinp history too.
void induceHistoryData(RcOp op, bool two_sets);
/// Records the polarization state of the solves to come (polarState()).
void inducePolarState(RdtMask mask, const int* group, real factor);
/// Puts the history of the solve at hand in the globals, emptied unless it may
/// be extrapolated; a trial never empties one.
void induceSelectHistory();
/// Whether the selected history gives a starting guess: it has to be full, or
/// for a trial to hold the last dipoles of the state at hand.
bool induceHistoryReady();
/// Empties every history, as for coordinates that jumped since the last save.
void induceForgetHistory();
/// Whether solves may predict from and save to the history: a predictor is
/// chosen and, under dual topology, each endpoint has a history of its own.
bool induceHistoryUsable();
/// For tests: puts the history of the dual topology endpoint \c mask in the
/// globals if there is one, and returns the length a solve there in the next
/// energy call would extrapolate from, zero if it would start over.
int induceLoadHistory(RdtMask mask, real factor = 1);

/// A copy of the induced dipoles and, with exchange polarization, its matrices,
/// so that an energy evaluated at a trial geometry which is then rejected leaves
/// no trace.
class InducedSnapshot
{
public:
   InducedSnapshot();
   ~InducedSnapshot();
   InducedSnapshot(const InducedSnapshot&) = delete;
   InducedSnapshot& operator=(const InducedSnapshot&) = delete;
   void save();
   void restore();

private:
   template <class T>
   struct Copy
   {
      T** src;
      T* copy;
   };
   std::vector<Copy<real[3]>> m_vec;
   std::vector<Copy<real[3][3]>> m_mat;
};

/// An energy evaluated at a state the dynamics is not in. When it ends the
/// induced dipoles are put back, unless accept() was called. Its solves never
/// save to the predictor history, which would take them for steps of the
/// dynamics. Trials do not nest.
class InducedTrial
{
public:
   /// What the solves of the trial may do with the predictor history.
   enum class History
   {
      USE,   ///< Start from its newest dipoles: a trial geometry close to the
             ///< current one, such as a Monte Carlo volume move.
      START, ///< The same, but do not retry a solve that fails to converge: for
             ///< a trial that can do without the dipoles, such as a water hop.
      BYPASS ///< Start from the direct guess, and do not retry a solve that
             ///< fails to converge by wiggling the atoms. For the trial lambdas
             ///< of free energy perturbation and of a Monte Carlo lambda move.
   };

   explicit InducedTrial(History);
   ~InducedTrial();
   InducedTrial(const InducedTrial&) = delete;
   InducedTrial& operator=(const InducedTrial&) = delete;
   /// Keeps what the trial left behind, as for an accepted move.
   void accept();
   /// Whether the solves from here on start from the direct guess, as under
   /// History::BYPASS.
   void bypass(bool on = true);
   /// Whether the last solve that failed to converge started from the history.
   bool failedFromHistory() const;

private:
   bool m_saved, m_accepted;
};

/// How an induced dipole solve starts.
enum class UGuess
{
   PREDICT, ///< from the predictor history (ulspredSum)
   DIRECT,  ///< from the direct dipoles
   ZERO     ///< from zero
};

/// The starting guess of the solve at hand: the predictor when it is on, its
/// history is ready, and neither a wiggle retry nor a trial bypasses it; the
/// direct guess when the predictor had to be passed over or PCG-GUESS asks for
/// it; zero otherwise.
UGuess induceGuess();

void inducePrint(const real (*ud)[3]);
void induce(real (*uind)[3], real (*uinp)[3]);

// recovery from unconverged induced dipoles in MD (keyword INDUCE-WIGGLE)
void induceWiggleData(RcOp);
/// For a solver that ran out of iterations. Under INDUCE-WIGGLE in MD the
/// failure is reported and recorded for induceWiggleRetry(), and the solver
/// returns; otherwise, or within a trial of another History than USE, this
/// throws. \c rsdp may be null.
void induceNotConverged(const real (*rsd)[3], const real (*rsdp)[3]);
/// What induceNotConverged() throws, for a caller that can go on without the dipoles.
class InduceNotConverged : public FatalError
{
public:
   using FatalError::FatalError;
};
bool induceFailed();          // a solver failed in the current energy evaluation
bool induceInTrial();         // within an InducedTrial
bool induceHistoryBypassed(); // within an InducedTrial, as its History or bypass() says
bool induceWiggleRetry();     // wiggles atoms and returns true if energy must be recomputed
/// \}
}

//          | h        | cpp        | acc            | cu
// field    | induce.h | field.cpp  | acc/field*.cpp | field.cu
// pcg      | induce.h | induce.cpp | acc/induce.cpp | pcg.cu, upairlist.cu
// precond  | induce.h | induce.cpp | acc/induce.cpp | pcg.cu
// upredict | induce.h | induce.cpp | acc/induce.cpp | --
