#pragma once
#include "ff/amoeba/mpolestate.h"
#include "ff/dlmda.h"
#include "ff/energybuffer.h"
#include "ff/precision.h"
#include "ff/termbuf.h"
#include "tool/rcman.h"
#include <initializer_list>

namespace tinker {
/// \ingroup mpole
/// \{
void empoleData(RcOp);
void empole(int vers);
/// With \c reuse_pot, induce() has just built the direct field from this same
/// cmp, so fmp, fphi, cphi and the convolution virial in vir_m are taken as
/// they are instead of running the multipole PME again. With \c use_cfgrad it
/// also adds the potential of each site for the charge flux chain rule.
void empoleEwaldRecip(int vers, bool reuse_pot = false, int use_cfgrad = 0);
void torque(int vers, grad_prec* dx, grad_prec* dy, grad_prec* dz);
/// Torques \c tq to forces with the virial in \c vbuf; \c dl for the lambda
/// derivative torques dltrq, whose pyramid derivatives are #pyrdldedu.
void torque(int vers, grad_prec* dx, grad_prec* dy, grad_prec* dz, const real* tqx, const real* tqy,
   const real* tqz, VirialBuffer vbuf, bool dl);
/// Adds #vir_trq, the virial of the torques, to each of the virials \c out.
void torqueVirial(std::initializer_list<virial_prec*> out);
/// \}

void empoleBegin(int vers);
void empoleZeroWork(int vers);
void empoleFinish(int vers);
/// The multipole term of the subsystem \c mask alone, unscaled, which
/// mpoleUseState() has put in rpole; for dual topology electrostatics (emdt.h).
/// The torques are left to the caller.
void empoleState(int vers, RdtMask mask);
}
