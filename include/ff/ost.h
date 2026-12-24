#pragma once
#include "ff/dlmda.h"
#include "ff/precision.h"
#include "tool/rcman.h"
#include <vector>

namespace tinker {
/// Reads the OST/metadynamics engine state from the Fortran modules.
void ost_mech();

/// Allocates/initializes the host-side OST histogram and kernel storage.
void eostData(RcOp op);

/// Evaluates the OST bias at the current lambda and dU/dlambda, with the f term
/// from the mean force with unsampled bins filled, and saves its derivatives
/// for elmdaDyn (eost.f:eostbias).
void eostBias(int vers);
}

//====================================================================//
//                                                                    //
//                          Global Variables                          //
//                                                                    //
//====================================================================//

namespace tinker {
//====================================================================//
//              OST / metadynamics lambda-dynamics state              //
//====================================================================//

// evaluate the g kernel by bicubic interpolation and fuse the f-kernel update.
TINKER_EXTERN bool ostinterpol;
TINKER_EXTERN bool fastkernel;

// Both OST mean forces are always built, each with its own free energy
// estimate: the kernel mean force of the g kernel cells, and the sample mean
// force, where each deposit counts in its own lambda bin, weighted by exp(g/RT)
// with g the bias the dynamics felt at its center before it was added. OST-OFFSET
// ROWSUM, the default, first takes off g the level of the bias in that lambda bin
// at that time, as ostLevel describes, so that later deposits do not outweigh
// earlier ones just because the bias has grown; NONE keeps the plain weight. The
// sums hold the weights, so a change of ostoffset needs buildKernels, and
// lmdaDropUpd(true) if the bias leaves out samples.
// OST-MEANFORCE selects the one ostMeanForce copies into the mean force of the
// lambda bins (lmdafmean, lmdafsum, lmdafwt), which the flattening bias reads,
// the sample mean force by default; a change of the selection needs only
// ostMeanForce. The sums of a bin are kept relative to the largest g in them,
// gkernelmax or gsamplemax, so no weight exceeds one.
TINKER_EXTERN bool ostsampmean; ///< flatten the bias with the sample mean force, not the kernel one.
TINKER_EXTERN bool ostoffset;   ///< take the lambda bin level off the bias that weights each sample.

// both mean forces per lambda bin, size nlmda+1, indexed 1..nlmda.
TINKER_EXTERN std::vector<double> fkernelmean; ///< kernel mean force of each lambda bin.
TINKER_EXTERN std::vector<double> fkernelsum;  ///< weighted dU/dlambda sum of the kernel mean force.
TINKER_EXTERN std::vector<double> fkernelwt;   ///< total weight of the kernel mean force.
TINKER_EXTERN std::vector<double> fsamplemean; ///< sample mean force of each lambda bin.
TINKER_EXTERN std::vector<double> fsamplesum;  ///< weighted dU/dlambda sum of the sample mean force.
TINKER_EXTERN std::vector<double> fsamplewt;   ///< total weight of the sample mean force.
TINKER_EXTERN std::vector<double> gsamplemax;  ///< largest g of the samples of each lambda bin.
TINKER_EXTERN double deltagkernel;             ///< free energy estimate from the kernel mean force.
TINKER_EXTERN double deltagsample;             ///< free energy estimate from the sample mean force.

// flambda grid and metadynamics history bookkeeping.
TINKER_EXTERN int nflmda;       ///< number of dU/dlambda bins.
TINKER_EXTERN int fli0;         ///< bin index where dU/dlambda = 0.
TINKER_EXTERN int nmetahist;    ///< number of deposited metadynamics gaussians.
TINKER_EXTERN int sizemetahist; ///< current metadynamics history allocation.

// grid widths and gaussian parameters.
TINKER_EXTERN double wflmda;    ///< width of dU/dlambda bins.
TINKER_EXTERN double wflmda2;   ///< half width of dU/dlambda bins.
TINKER_EXTERN double wlhist;    ///< lambda width of new gaussians.
TINKER_EXTERN double wfhist;    ///< dU/dlambda width of new gaussians.
TINKER_EXTERN double maxwlhist; ///< max lambda gaussian width seen.
TINKER_EXTERN double maxwfhist; ///< max dU/dlambda gaussian width seen.
TINKER_EXTERN double hbias;     ///< height of biasing gaussian.
TINKER_EXTERN double oststdev;  ///< gaussian cutoff in standard deviations.

// current-step derived quantities and running averages. The unbiased
// dU/dlambda is \ref dedl itself; OST keeps no separate copy of it.
TINKER_EXTERN double ostdgdl;   ///< dg/dlambda (with chain rule via d2edl2).

// hybrid global + local tempering of the deposited gaussian heights.
TINKER_EXTERN bool use_ostgtemp;      ///< temper heights by the global path bias level.
TINKER_EXTERN bool use_ostltemp;      ///< temper heights by the deposit bin excess over the path level.
TINKER_EXTERN double ostgthresh;      ///< global bias threshold for untempered heights (kcal/mol).
TINKER_EXTERN double ostgtempgamma;   ///< global tempering factor; decay scale is kT*ostgtempgamma.
TINKER_EXTERN double ostlthresh;      ///< local excess threshold for untempered heights (kcal/mol).
TINKER_EXTERN double ostltempgamma;   ///< local tempering factor; decay scale is kT*ostltempgamma.
}
