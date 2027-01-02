#pragma once
#include "tool/rcman.h"

namespace tinker {
/// \ingroup mplar
bool useEmplar();

/// \ingroup mplar
void emplarData(RcOp);

/// \ingroup mplar
/// \brief Whether the conditions hold that every fused multipole and polarization kernel has: no analysis, both terms,
/// a spatial decomposition, one Ewald coefficient and B-spline order, and one lambda, with both terms in single
/// topology or both in dual topology.
bool emplarMayFuse();

/// \ingroup mplar
/// \brief Throws an exception if lambda drives the multipoles (use_emast, use_emdt) and the electrostatic and
/// polarization lambda values are no longer the one number that the fused kernels and both dual topologies go by.
void emplarCheckLambda();

/// \ingroup mplar
/// \brief Multipole and AMOEBA polarization energy, with the first lambda derivative of single topology. With
/// use_emdt this is emplarDt().
/// \note Will not be called in any of the following situations:
///    - not using GPU;
///    - not using CUDA as the primary GPU package;
///    - not using periodic boundary condition;
///    - not using both multipole and AMOEBA polarization terms.
/// \note Does not count number of interactions and aborts the program
/// if called erroneously (bug in the code).
void emplar(int vers);

/// Whether emplar() gathers the explicit polarization lambda derivative of
/// epolarAstDeriv() from the potential of the induced dipoles it has anyway, in
/// place of the field of the charging ligand, which takes two more passes over
/// the pairs and the grid. Not at a polarization lambda of zero, where the
/// dipoles of the ligand are zero and do not tell the field there.
bool emplarTakesPolarAst();
}
