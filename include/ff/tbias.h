#pragma once
#include "ff/energybuffer.h"
#include "tool/rcman.h"
#include <tinker/detail/ktrtor.hh>
#include <vector>

namespace tinker {
/// \ingroup bonded
/// \{

/// Sets up the torsional bias term (Potent::TBIAS) from the TORSION-BIAS and
/// TORTORS-BIAS terms that ktbias.f matched; the bias adds a Fourier series to
/// each biased torsion, in the torsion unit, and a bicubic spline grid to each
/// biased bitorsion, in the torsion-torsion unit, and is never scaled by lambda.
void etbiasData(RcOp);

/// Computes the torsional bias energy (etbias.f, etbias1.f, etbias3.f).
void etbias(int vers);

TINKER_EXTERN int ntbias;
TINKER_EXTERN int (*itbias)[4];
TINKER_EXTERN real (*tbias1)[4];
TINKER_EXTERN real (*tbias2)[4];
TINKER_EXTERN real (*tbias3)[4];
TINKER_EXTERN real (*tbias4)[4];
TINKER_EXTERN real (*tbias5)[4];
TINKER_EXTERN real (*tbias6)[4];

// the biased bitorsions: the five atoms in the order of their grid, the grid
// and the atom of the chirality check (chkttor), or -1 for none
TINKER_EXTERN int ntgbias;
TINKER_EXTERN int (*itgbias)[7];
// the grids of the TORTORS-BIAS lines up to the last one in use, laid out as
// the TORTORS grids (ktrtor.f)
TINKER_EXTERN int ntgrid;
TINKER_EXTERN int* tgnx;
TINKER_EXTERN int* tgny;
TINKER_EXTERN real (*tgx)[ktrtor::maxtgrd];
TINKER_EXTERN real (*tgy)[ktrtor::maxtgrd];
TINKER_EXTERN real (*tgf)[ktrtor::maxtgrd2];
TINKER_EXTERN real (*tgfx)[ktrtor::maxtgrd2];
TINKER_EXTERN real (*tgfy)[ktrtor::maxtgrd2];
TINKER_EXTERN real (*tgfxy)[ktrtor::maxtgrd2];

TINKER_EXTERN EnergyBuffer etb;
TINKER_EXTERN VirialBuffer vir_etb;
TINKER_EXTERN grad_prec* detbx;
TINKER_EXTERN grad_prec* detby;
TINKER_EXTERN grad_prec* detbz;
TINKER_EXTERN energy_prec energy_etb;
TINKER_EXTERN virial_prec virial_etb[9];

/// One sample of the torsional bias energy taken at step \c istep of a
/// dynamics run, at lambda \c lmda, with bias energy \c b and the OST g
/// kernel bias \c vost that drove the step (tbiasdyn.f:tbiasadd).
struct TbiasSample
{
   int istep;
   double lmda, b, vost;
};

/// Takes a sample of the torsional bias energy at a dynamics step every
/// TORSION-BIAS-INTERVAL steps, counted from the start of a continued history,
/// and only on production steps of a lambda window; the sample is kept until
/// the next save hands it to Fortran (tbiasdyn.f:tbiasdyn). It is called once
/// the step is complete, before the adaptive lambda bias or lambda moves on.
void tbiasDyn(int istep);

/// Returns the samples taken since the last call, and forgets them; called
/// where tbiasDyn cannot run at the same time.
std::vector<TbiasSample> tbiasTakeSamples();

/// Stores the samples in Fortran for the bias file and adds them to the
/// running average (tbiasdyn.f:tbiasadd); called only where Fortran mdsave
/// cannot run at the same time.
void tbiasAdd(const std::vector<TbiasSample>& samples);

/// Writes the samples left at the end of a dynamics run and prints the bias
/// correction (dynamic.f), once the saves have finished.
void tbiasDynFinal();

/// \}
}
