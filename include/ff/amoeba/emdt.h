#pragma once
#include "ff/dlmda.h"
#include "ff/energybuffer.h"
#include "ff/precision.h"
#include "tool/rcman.h"
#include <vector>

namespace tinker {
/// \addtogroup mpole
/// \{

/// Dual topology electrostatics, the default with dual topology polarization where it is available (ELE-SINGLETOPO
/// turns it off, and ELE-DUALTOPO insists on it). The permanent multipoles are mixed the way the polarization of dual
/// topology is, between the same two end states at the same weight w (dtPasses()):
///
///     E = (1-w) E0 + w E1
///
/// where state 0 is the environment alone and state 1 the fully coupled system. Each state is an ordinary AMOEBA system
/// with every multipole either whole or absent, so that its permanent and polarization terms take one run of the plain
/// fused kernel (emplarDt()), and every lambda derivative follows from the same two sets of results:
///
///     dE/dL = w' (E1-E0),  d2E/dL2 = w'' (E1-E0),  dF/dL = w' (F1-F0),  dV/dL = w' (V1-V0)
///
/// The end states are those of single topology electrostatics, and so are the free energies between them. The path
/// is not: single topology scales the multipoles, by which an interaction within the ligand goes as the square of
/// lambda.

/// The results of one end state. While it exists, the accumulators of the multipole term (em, vir_em, demx, ...) are
/// scratch arrays of zeros. finish() puts them back and adds what the scratch arrays have then, weighted, to them and
/// to the lambda derivatives. Without finish(), as when an exception leaves it, they are put back as they were.
class EmdtState
{
public:
   /// \param vers  Energy version, without the lambda derivatives.
   /// \param pass  The end state, from dtPasses().
   EmdtState(int vers, const DtPass& pass);
   ~EmdtState();
   EmdtState(const EmdtState&) = delete;
   EmdtState& operator=(const EmdtState&) = delete;
   void finish();

private:
   void swap();

   int m_vers;
   DtPass m_pass;
   bool m_swapped;
   std::vector<double> m_dedu; // the testing sum of the pyramidality derivatives, which needs the weight as well
};

/// empoleEwaldBackground() of one end state, whose net charge is that of the atom groups in \c mask.
void empoleEwaldBackgroundState(int vers, RdtMask mask);
/// The same of both end states, weighted, with the lambda derivatives.
void empoleEwaldBackgroundDt(int vers, const DtPass (&pass)[2]);

/// Where a kernel adds an energy and its lambda derivatives, and the weights. What the version does not have is null.
struct EmdtEnergy
{
   EnergyBuffer e, dl, d2l;
   double a, b, c;
};
/// The buffers of the multipole term that the version \c vers has.
EmdtEnergy emdtEnergy(int vers, double a, double b, double c);

/// The second set of the arrays that hold a state between its solve and its forces, for state 0 while state 1 is in the
/// usual ones. An object of this class puts the arrays of one state in the globals: the polarizabilities, the direct
/// and induced dipoles, the predictor history, and those of mpoleSwapCopy(). The global arrays have state 1 otherwise.
class EmdtSelect
{
public:
   explicit EmdtSelect(const DtPass& pass, int state);
   ~EmdtSelect();
   EmdtSelect(const EmdtSelect&) = delete;
   EmdtSelect& operator=(const EmdtSelect&) = delete;

private:
   bool m_swapped;
};

/// Sets #use_emdt from the keywords. Needs #use_epdt, the sub-lambda maps and the sub-lambda values.
void emdtMech();
/// Says that a bias history is continued with the default, since its file does not tell which path it was made on.
void emdtHistoryNotice();
/// Throws if the keywords ask for what dual topology electrostatics cannot do.
void emdtCheck();
void emdtData(RcOp);

/// empole() and emplar() with #use_emdt. emplarDt() has two ways. For the gradient of both states with Ewald, one pass
/// over the pairs does both: the direct field, every iteration for the induced dipoles, and the energy and forces
/// (src/cu/amoeba/emplardt.cu). So does one pass from the atoms to the PME grid and back in the iterations, where
/// uindConvolve2_cu() can do it, and for the multipoles without a virial. Otherwise it does one state after the other
/// (EmdtState). The results are the same.
void empoleDt(int vers);
void emplarDt(int vers);
/// For tests: keeps emplarDt() from taking both states at once, and tells whether its last call has.
void emdtOneByOne(bool);
bool emdtTookBoth();

/// \}
}
