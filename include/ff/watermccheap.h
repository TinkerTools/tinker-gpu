#pragma once
#include "ff/amoeba/mpole.h"
#include "ff/dlmda.h"
#include "ff/hippo/edisp.h"

namespace tinker {
/// \ingroup mdintg
/// \{
/// The cheap energy that the water hops draw orientations and positions by
/// (WATER-MC-ORIENT, WATER-MC-TRIES k g): the energy of the hopping water with
/// the atoms near its oxygen, the other atoms held, from the pair functions
/// of the full energy without cutoffs or tapers, and for AMOEBA the energy of
/// the dipoles that damped direct fields induce (WATER-MC-DPOLAR,
/// src/watermccheap.cpp). One batch holds every orientation of every position
/// of a hop, which the device sums at once.

/// The layout of a water atom turned to an orientation, relative to the point
/// of its oxygen: the atom, its van der Waals site, its rotated multipoles in
/// the order of MPL_PME_0 to MPL_PME_ZZ, and its rotated repulsion multipoles.
enum
{
   WMC_X = 0,
   WMC_V = 3,
   WMC_M = 6,
   WMC_R = 16,
   WMC_NSITE = 26
};

/// The values of each neighbor of the hop: its position in the frame of the
/// batch, the displacement from it to its van der Waals site, the distance a
/// water atom must keep from it, the group weight of its charge transfer with
/// the water, and its polarizability.
enum
{
   WMC_ND = 0,
   WMC_NV = 3,
   WMC_NOV = 6,
   WMC_NCT = 7,
   WMC_NAL = 8,
   WMC_NNB = 9
};
/// The integers of each neighbor: the atom, its pair class with the water
/// (pair_mutcls), the unit it belongs to, and its polarization group. The atoms
/// of a unit, a molecule or one atom of a large one, count all or none.
enum
{
   WMC_IATOM = 0,
   WMC_ICLASS = 1,
   WMC_IUNIT = 2,
   WMC_IGROUP = 3,
   WMC_NNBI = 4
};

/// The water as it is: its atoms relative to its oxygen, and the atom, a
/// number from 0 to 2, toward which the van der Waals site of each moves by
/// which reduction factor.
struct WaterMcCheapBody
{
   real b[3][3];
   int vpar[3];
   real vred[3];
};

/// The terms of the cheap energy and their constants.
struct WaterMcCheapTerms
{
   int a[3];  ///< the atoms of the water
   real s;    ///< the factor of the energy of the pairs
   real spol; ///< and that of the energy of the induced dipoles, 0 without it
   int elec;  ///< 0 none, 1 partial charges, 2 multipoles, 3 HIPPO, 4 AMOEBA+
   int vdw;   ///< 0 none, 1 buffered 14-7, 2 Lennard-Jones
   int repel; ///< whether Pauli repulsion is on
   int disp;  ///< whether damped dispersion is on
   int ct;    ///< 0 none, 1 HIPPO, 2 AMOEBA+ charge transfer
   real f;    ///< the electric constant over the dielectric
   real ghal, dhal;
   real cap;   ///< the largest van der Waals or repulsion energy of a pair
   real big;   ///< a cutoff beyond every pair, which leaves the tapers off
   real edge;  ///< the band about an overlap distance that the host settles
   real aew;   ///< the damping erfc(aew r) of the fields that induce the dipoles
   real rpol;  ///< and the cutoff of those fields
   real al[3]; ///< the polarizabilities of the water atoms
   SoftCoreLmda vs1, vs2, rs1, rs2;
   DispSoft ds1, ds2;
};

/// The device arrays the cheap energy reads.
struct WaterMcCheapDev
{
   const real (*rpole)[MPL_TOTAL];
   const real (*rrepole)[MPL_TOTAL];
   const real* pchg;
   const int* jvdw;
   const real* radmin;
   const real* epsilon;
   int njvdw;
   const real* pcore;
   const real* pval;
   const real* palpha;
   const real* sizpr;
   const real* dmppr;
   const real* elepr;
   const real* csix;
   const real* adisp;
   const real* chgct;
   const real* dmpct;
   const real* pdamp;
   const real* thlval;
   const int* jpolar;
   int njpolar;
};

/// Whether an atom of the water came closer to another than that one allows, which
/// single precision cannot tell at the edge.
enum
{
   WMC_CLEAR = 0,
   WMC_EDGE = 1,
   WMC_HIT = 2
};

/// A batch on the device: \c npos positions \c pos of the oxygen, each with the
/// next \c nrot of the rotations \c rot of the water, and the \c nnb neighbors
/// of the hop, WMC_NNBI of \c nbi and WMC_NNB of \c nbr each, in \c nunit units.
/// The neighbors of a position are the units with an atom within \c rc of it,
/// which \c near marks; on CUDA, \c list takes their atoms in order, room for
/// \c nnb of each position, and \c nlist their number. \c site takes the three
/// water atoms of each rotation, WMC_NSITE values each. \c u takes the energy of
/// each rotation, and \c hit whether an atom of the water came closer to another
/// than that one allows: WMC_CLEAR, WMC_HIT, or WMC_EDGE when single precision
/// cannot tell, which the host settles in the double precision of the test a hop
/// starts from. With the induced dipoles, \c env takes the field on each neighbor
/// from the \c nsrc atoms other than the water near them, of which \c srci holds
/// the atom and its polarization group and \c srcx the position in the frame of
/// the batch.
struct WaterMcCheapBatch
{
   int npos, nrot, nnb, nunit, nsrc;
   real rc;
   WaterMcCheapBody body;
   const real* pos;
   const real* rot;
   const int* nbi;
   const real* nbr;
   const int* srci;
   const real* srcx;
   real* env;
   real* site;
   int* near;
   int* list;
   int* nlist;
   double* u;
   int* hit;
};

/// The voxel grid of WaterShell, here for the device code that fills it: voxels
/// on each axis, 64-bit words of a row along z, half the edge and the spacing.
struct WaterMcGrid
{
   int n, nw;
   double half, h;
};
/// \}
}
