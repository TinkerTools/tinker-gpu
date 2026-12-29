#pragma once
#include "ff/modamoeba.h"
#include "ff/precision.h"
#include "tool/error.h"
#include "tool/rcman.h"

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

/// The mutual field a list of pairs (UfieldPairs) is for.
enum class UfieldModel
{
   AMOEBA, ///< \c ufield, of two sets of dipoles
   APLUS,  ///< \c ufieldAplus
   HIPPO   ///< \c ufieldChgpen
};

/// The pairs of atoms the mutual field visits in real space, with their damping
/// and Ewald factors, listed for the iterations of one solve. While an object
/// lives, the Ewald real space field of the model on the CUDA platform goes
/// through the list. Nothing the factors come from may change meanwhile: the
/// coordinates, the box, and the polarization state. Without PME or in double
/// precision there is no list, and the field is that of the neighbor list.
///
/// The sparse preconditioner of the model goes through the pairs within its own
/// cutoff, if preconditions() says so.
class UfieldPairs
{
public:
   explicit UfieldPairs(UfieldModel);
   ~UfieldPairs();
   UfieldPairs(const UfieldPairs&) = delete;
   UfieldPairs& operator=(const UfieldPairs&) = delete;

   static bool supported(); ///< Whether a solve of this run has a list.
   static bool ready();     ///< Whether there is a list now.
   /// Whether the lists of this run serve the sparse preconditioner as well, which
   /// then has no neighbor list (ulistVersion). They do not if its cutoff is beyond
   /// the Ewald cutoff, the longest distance of a pair.
   static bool preconditions();
   /// Adds the real space field, or returns false if there is no list. \c uinp and
   /// \c fieldp are for AMOEBA only.
   static bool ufieldEwaldReal(const real (*uind)[3], const real (*uinp)[3], real (*field)[3], real (*fieldp)[3]);
   /// Applies the preconditioner, or returns false if that is up to its neighbor list.
   /// Throws if there is neither: with preconditions(), it works during a solve only.
   /// \c rsdp and \c zrsdp are for AMOEBA only.
   static bool sparsePrecondApply(const real (*rsd)[3], const real (*rsdp)[3], real (*zrsd)[3], real (*zrsdp)[3]);
};

void diagPrecond(const real (*rsd)[3], const real (*rsdp)[3], real (*zrsd)[3], real (*zrsdp)[3]);

void sparsePrecondBuild();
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
/// returns; otherwise, or within a trial that bypasses the history, this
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
bool induceHistoryBypassed(); // within an InducedTrial with History::BYPASS
bool induceWiggleRetry();     // wiggles atoms and returns true if energy must be recomputed
/// \}
}

//          | h        | cpp        | acc            | cu
// field    | induce.h | field.cpp  | acc/field*.cpp | field.cu
// ^ pairs  | induce.h | --         | --             | ufieldpair.cu
// pcg      | --       | --         | acc/induce.cpp | pcg.cu
// precond  | induce.h | induce.cpp | acc/induce.cpp | precond.cu
// upredict | induce.h | induce.cpp | acc/induce.cpp | --
