#pragma once
#include "ff/precision.h"
#include "tool/genunit.h"
#include "tool/rcman.h"
#include <array>

namespace tinker {
/// \addtogroup nblist
/// \{

enum class Nbl
{
   UNDEFINED = 0x00,   ///< Undefined.
   DOUBLE_LOOP = 0x01, ///< Double loop.
   VERLET = 0x02,      ///< Verlet neighbor list.
   SPATIAL = 0x04      ///< Spatial decomposition.
};
TINKER_ENABLE_ENUM_BITMASK(Nbl);

/// Verlet list: pairwise neighbor list indices and storage.
struct NBList
{
   int* nlst;     ///< number of sites in list for each atom
   int* lst;      ///< all of the sites in list
   int* update;   ///< whether each atom has moved by half the buffer since the list was built
   real* xold;    ///< old x coordinates
   real* yold;    ///< old y coordinates
   real* zold;    ///< old z coordinates
   const real* x; ///< current x coordinates
   const real* y; ///< current y coordinates
   const real* z; ///< current z coordinates
   int maxnlst;   ///< max number of neighbors for each atom
   real cutoff;   ///< list cutoff distance
   real buffer;   ///< width of the neighbor list buffer region

   ~NBList();
};
typedef GenericUnit<NBList, GenericUnitVersion::ENABLE_ON_DEVICE> NBListUnit;

Nbl vlistVersion();    ///< For Halgren Buffered 14-7 potential only,
                       ///< otherwise returns Nbl::UNDEFINED.
Nbl clistVersion();    ///< For partial charge models and for VDW models that do not have
                       ///< a separate set of coordinates.
Nbl mlistVersion();    ///< For multipole, polarization, repulsion, etc.
real mlistCutoff();    ///< The cutoff of the multipole list, Ewald or multipole.
Nbl ulistVersion();    ///< For the sparse preconditioner of the OpenACC solvers.
Nbl dsplistVersion();  ///< For dispersion, unless dispOnMlist().
/// Whether the multipole list of HIPPO also serves Ewald dispersion, which has a cutoff no longer than that of the list.
bool dispOnMlist();
Nbl nnlistVersion();   ///< For neural network.
/// Whether the kernels will be those of CUDA. In an OpenACC build the functions above switch the platform to OpenACC if
/// there is no CUDA list for a term; this one only tells, and may tell it before nblistData().
bool nblistKeepsCuda();
void nblistData(RcOp); ///< Sets up data on device.
void nblistRefresh();  ///< Updates the neighbor lists.

/// Rebuilds the spatial lists and, while it lives, keeps them good for every
/// place its three atoms are moved to, as long as no other atom is moved:
/// nblistRefresh() then takes up the coordinates and rebuilds nothing. The lists
/// hold each pair of these atoms, near or far, which the kernels leave out by
/// distance. Other lists, and that of the neural network, are checked and rebuilt
/// as always.
class NblistFreeAtoms
{
public:
   explicit NblistFreeAtoms(const std::array<int, 3>& atoms);
   ~NblistFreeAtoms();
   NblistFreeAtoms(const NblistFreeAtoms&) = delete;
   NblistFreeAtoms& operator=(const NblistFreeAtoms&) = delete;
};

//====================================================================//
//                                                                    //
//                          Global Variables                          //
//                                                                    //
//====================================================================//

TINKER_EXTERN NBListUnit vlist_unit;
TINKER_EXTERN NBListUnit clist_unit;
TINKER_EXTERN NBListUnit mlist_unit;
TINKER_EXTERN NBListUnit ulist_unit;
TINKER_EXTERN NBListUnit dsplist_unit;

/// \}
}
