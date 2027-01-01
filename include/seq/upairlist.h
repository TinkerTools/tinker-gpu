#pragma once
#include "ff/amoeba/induce.h"
#include "ff/cumodamoeba.h"
#include "seq/add.h"
#include "seq/damp.h"
#include "seq/damp_hippo.h"
#include "seq/pair_field.h"
#include "seq/tilepairs.h"
#include <cuda_fp16.h>

// The pairs of atoms within the cutoff of the multipoles, which every iteration for the induced dipoles visits with the
// same damping and Ewald factors; only the dipoles change. The kernel of the permanent field stores the pairs and two
// factors of each, since it goes over them anyway (UPairWriter), and leaves the few pairs with a scale factor to
// upairScaled_cu1. The pair kernels of the energy afterwards take the pairs from the list as well (UPairReader).
//
// The preconditioner takes the pairs within its own, shorter cutoff. The same kernels give every atom a row of its
// neighbors there.
//
// The list is by tile, in the order of tilePairs_cu1: the entries of Spatial::iakpl, then those of Spatial::iak.
// ff/amoeba/upairlist.h has the functions that make and take a list.

namespace tinker {
/// \addtogroup pcg
/// \{
/// \brief The pairs of a tile.
struct alignas(16) UPairTile
{
   unsigned first; ///< Its first pair in the list.
   int count;
   real cmax; ///< No pair, UPAIR_HOT aside, makes a field component above sqrt(3)*cmax per unit dipole.
};

/// \brief The bits of a pair, which is `i << 5 | k`, with i and k from 0 to 31, and these.
///
/// The solver sums the fields of a tile in fixed point, of 32 bits in single precision, scaled for the largest possible
/// one. The factors of a damped pair seldom reach the limit at any distance, but without damping (Thole with an atom of
/// zero polarizability) they diverge, and one such pair would leave too few digits for the other pairs of the tile. The
/// pairs above the limit are marked and summed in floating point. So are the pairs that are not finite, which fixed
/// point would hide.
constexpr int UPAIR_HOT = 1 << 15;
constexpr real UPAIR_CLIMIT = 4;

/// \brief The neighbors of the atoms within the cutoff of the preconditioner.
///
/// Row s is that of the atom that is s-th in Spatial::sorted, and its e-th neighbor is element e*natom+s. A pair is in
/// the rows of both atoms, in no particular order. A preconditioner needs few digits, so the vectors are in half
/// precision.
struct UPairRows
{
   struct alignas(8) Bond
   {
      __half2 xy, zc; ///< sqrt(c2) (dx, dy, dz), and c1.
   };
   static constexpr int NU = 8; ///< The width is a multiple of this.
   int width;                   ///< Capacity of a row.
   int natom;
   real off2;  ///< The square of the cutoff; negative if there is no preconditioner.
   int* count; ///< Length of every row; above the width if the row did not fit.
   Bond* bond;
   int* atom;
};

/// \brief A pair with a scale factor: its separation, the factors of pair_ufield_coef(), and its atoms in the order of
/// Spatial::sorted.
struct alignas(16) UPairScaled
{
   real x, y, z, c1, c2;
   int i, k;
};

/// \brief The list, as the kernels take it.
struct UPairList
{
   unsigned* need; ///< Number of pairs, and length of the longest row if that is above the width.
   UPairTile* tiles;
   unsigned npair; ///< Capacity of pairs and coefs.
   unsigned short* pairs;
   real2* coefs; ///< c1 and c2 of pair_ufield_coef().
   int nscaled;  ///< Number of pairs with a scale factor.
   UPairScaled* scaled;
   UPairRows rows;
};

/// \brief The damping of the mutual field of a pair, times its scale factor.
/// \param dmpi,dmpk  pdamp of the atoms, or palpha for HIPPO.
/// \param pga        The Thole factor of the pair, not used for HIPPO.
template <UfieldModel M>
__device__
inline void upair_damp(real r,
                       real uscale,
                       real dmpi,
                       real dmpk,
                       real pga,
                       real& restrict scale3,
                       real& restrict scale5)
{
   if CONSTEXPR (M == UfieldModel::HIPPO) {
      real dmpik[3];
      damp_mut(dmpik, r, dmpi, dmpk);
      scale3 = dmpik[1];
      scale5 = dmpik[2];
   } else {
      dmpthole2_a(r, pga, dmpi, dmpk, scale3, scale5);
   }
   scale3 *= uscale;
   scale5 *= uscale;
}

/// \brief Adds a pair to the rows of both atoms if it is within the cutoff of the preconditioner.
/// \param longest        How long the rows would have to be, for the host.
/// \param si,sk          The atoms in the order of Spatial::sorted.
/// \param scale3,scale5  Those of upair_damp().
__device__
inline void upair_bond(const UPairRows& rows,
                       unsigned* restrict longest,
                       int si,
                       int sk,
                       real r2,
                       real xr,
                       real yr,
                       real zr,
                       real scale3,
                       real scale5)
{
   if (r2 > rows.off2)
      return;
   real c1, c2;
   pair_ufield_coef<NON_EWALD>(REAL_SQRT(r2), scale3, scale5, 0, c1, c2);
   // Undamped atoms on top of each other are beyond half precision. The preconditioner can do without them.
   if (not(c1 < 60000))
      return;
   const real q = REAL_SQRT(REAL_MAX(c2, (real)0)); // rounding may leave scale5 below zero
   const UPairRows::Bond bond = {__floats2half2_rn(q * xr, q * yr), __floats2half2_rn(q * zr, c1)};
   for (int side = 0; side < 2; ++side) {
      const int s = side ? sk : si;
      const int e = atomicAdd(&rows.count[s], 1);
      if (e < rows.width) {
         rows.bond[e * rows.natom + s] = bond; // the sign of the vector does not matter
         rows.atom[e * rows.natom + s] = side ? si : sk;
      } else {
         atomicMax(longest, (unsigned)(e + 1));
      }
   }
}

/// \brief Stores the pairs of tilePairs_cu1, for the solver and for the energy.
template <UfieldModel M, class ETYP>
struct UPairWriter : public TileListNone
{
   static constexpr bool WRITE = true;
   struct Atom
   {
      real dmp;
      int jp;
   };

   const real* dmp;
   real aewald;
   UPairList u;

   __device__
   void load(int i, Atom& a) const
   {
      using d::jpolar;
      a.dmp = dmp[i];
      a.jp = M != UfieldModel::HIPPO ? jpolar[i] : 0;
   }

   __device__
   unsigned reserve(int count) const
   {
      const unsigned at = count ? atomicAdd(&u.need[0], (unsigned)count) : 0;
      return at + count <= u.npair ? at : NOWHERE;
   }

   __device__
   void store(unsigned at, int si, int sk, int flags, real r2, real xr, real yr, real zr, const Atom& ai,
      const Atom& ak, int i, int k, real& restrict cmax) const
   {
      using d::njpolar;
      using d::thlval;
      real c1 = 0, c2 = 0;
      bool hot = false;
      if (not(flags & TILE_SCALED_LIST)) {
         const real r = REAL_SQRT(r2);
         const real pga = M != UfieldModel::HIPPO ? thlval[njpolar * ai.jp + ak.jp] : 0;
         real scale3, scale5;
         upair_damp<M>(r, 1, ai.dmp, ak.dmp, pga, scale3, scale5);
         pair_ufield_coef<ETYP>(r, scale3, scale5, aewald, c1, c2);
         const real c = REAL_ABS(c1) + REAL_ABS(c2) * r2;
         hot = not(c <= UPAIR_CLIMIT); // true for NaN
         if (not hot)
            cmax = REAL_MAX(cmax, c);
         upair_bond(u.rows, &u.need[1], i, k, r2, xr, yr, zr, scale3, scale5);
      }
      u.pairs[at] = si << 5 | (sk - WARP_SIZE) | (hot ? UPAIR_HOT : 0);
      u.coefs[at] = make_real2(c1, c2);
   }

   __device__
   void close(int t, unsigned at, int count, real cmax) const
   {
      u.tiles[t] = {at, at == NOWHERE ? 0 : count, cmax};
   }
};

/// \brief Takes the pairs from the list.
struct UPairReader : public TileListNone
{
   static constexpr bool READ = true;
   using Tile = UPairTile;

   const UPairTile* tiles;
   const unsigned short* pairs;

   __device__
   UPairTile open(int t) const
   {
      return tiles[t];
   }

   __device__
   void get(const UPairTile& tile, int m, int& restrict si, int& restrict sk) const
   {
      const int p = pairs[tile.first + m];
      si = p >> 5 & (WARP_SIZE - 1);
      sk = WARP_SIZE + (p & (WARP_SIZE - 1));
   }
};
/// \}
}
