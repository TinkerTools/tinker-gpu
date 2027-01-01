#pragma once
#include "tool/rcman.h"

namespace tinker {
/// \ingroup hippompole
/// \brief Whether emplarChgpen() takes the place of empoleChgpen(), of epolarChgpen() or the AMOEBA+ epolar(), and of
/// echgtrn().
bool useEmplarChgpen();

/// \ingroup hippompole
void emplarChgpenData(RcOp);

/// \ingroup hippompole
/// \brief The multipoles, polarization and charge transfer of HIPPO, with its exchange polarization, or of AMOEBA+,
/// whose pairs one CUDA kernel evaluates together. Serves a run at any lambda, with the first lambda derivative of
/// single topology. Does not count the interactions.
void emplarChgpen(int vers);
}
