#pragma once
#include "ff/dlmda.h"
#include "ff/elec.h"
#include "ff/energybuffer.h"
#include "ff/image.h"
#include "ff/spatial.h"
#include "seq/add.h"
#include "seq/launch.h"
#include "seq/triangle.h"
#include <algorithm>
#include <type_traits>

// Most pairs of a 32x32 tile of the neighbor list are beyond the cutoff, so a kernel that visits the whole tile leaves
// most of its threads idle in the costly part. tilePairs_cu1 gives a tile to a block of 64 threads: they load its
// atoms, list the pairs within the cutoff, share the list evenly, and sum the results in 32-bit fixed point.
//
// The scaled pairs are left out. The caller evaluates them with its older kernel, on the tiles tilePairs_cu returns.
//
// A term is a structure passed to the kernel by value, which ck3.py writes (TILE_PAIRS). It has
//    Vers, the version, one of calc::Vers;
//    struct Atom, with the coordinates x, y, z and whatever else the term reads of an atom;
//    load(i, atomi, a), which reads atom i, number atomi in the spatial order, except for its coordinates;
//    pairLive(ti, tk), whether to compute a pair within the cutoff, which only a kernel that finds the pairs asks;
//    pair(r2, xr, yr, zr, ti, tk, e, fi, fk), for the separation from i to k, which sets the energies and what the pair
//    adds to i and k, and returns how many interactions it is, which only analysis reads;
//    NQ, how many quantities a pair adds to each of its atoms, and NB, how many of them every pair has. The others,
//    which come last, are zero for most pairs;
//    scale(q), the fixed point scale of quantity q. Too small, and the sums are coarser than the floating point they
//    replace; too large, and many pairs exceed 2^26 / scale(q), above which they are added on their own, slowly;
//    add(i, frc), which adds the quantities to the arrays of atom i;
//    grad(frc) and gradDl(frc), if it has a virial and its lambda derivative: the gradients in them.
//
// The kernel can store the pairs it finds in a list, for kernels to come at the same coordinates, or take them from
// there (TileListNone, seq/upairlist.h).

namespace tinker {
/// What the kernel reads of a Spatial object, and the bits of the scaled pairs.
struct TilePairList
{
   const Spatial::SortedAtom* sorted;
   const Spatial::Center* akc;
   const int* iakpl;
   const int* iak;
   const int* lst;
   const unsigned* info;
   int n, nakpl, niak;

   TilePairList(const Spatial& st, const unsigned* bits)
      : sorted(st.sorted)
      , akc(st.akc)
      , iakpl(st.iakpl)
      , iak(st.iak)
      , lst(st.lst)
      , info(bits)
      , n(st.n)
      , nakpl(st.nakpl)
      , niak(st.niak)
   {}
};

/// The energy of a pair and its derivatives with lambda, which only some terms and versions have.
struct TileEnergy
{
   real e, dl, d2l;
};

/// Where the kernel adds the number of interactions, the energy and the virial, and their derivatives with lambda. What
/// the version of the kernel does not compute may be null.
struct TileBuffers
{
   CountBuffer n;
   EnergyBuffer e;
   VirialBuffer v;
   EnergyBuffer dl, d2l;
   VirialBuffer dv;
};

/// Adds the virial of a pair, whose forces may be off the line of centers.
template <class T>
__device__
inline void tileVirial(T (&restrict v)[6], real xr, real yr, real zr, real3 g)
{
   v[0] += floatTo<T>(-xr * g.x);
   v[1] += floatTo<T>(-0.5f * (yr * g.x + xr * g.y));
   v[2] += floatTo<T>(-0.5f * (zr * g.x + xr * g.z));
   v[3] += floatTo<T>(-yr * g.y);
   v[4] += floatTo<T>(-0.5f * (zr * g.y + yr * g.z));
   v[5] += floatTo<T>(-zr * g.z);
}

/// The part of the neighbor list for the older kernel of a term. The kernel takes \c TILES, so that it is compiled
/// without its loops over the tiles where tilePairs_cu1 has evaluated them.
template <bool ON>
struct TileRest
{
   static constexpr bool TILES = not ON;
   int nakpl, niak, ngrid;

   TileRest(const Spatial& st)
      : nakpl(st.nakpl)
      , niak(st.niak)
      , ngrid(gpuGridSize(BLOCK_DIM))
   {}
};

/// Whether a term uses the tile pairs: most do in single precision only, and keep their older kernel in double
/// precision.
constexpr bool TILE_PAIRS = sizeof(real) == sizeof(float);

/// Without Ewald summation a system is small or its cutoff is long, and the older kernel stays.
template <class ETYP>
constexpr bool TILE_PAIRS_EWALD = TILE_PAIRS and (eq<ETYP, EWALD>() or eq<ETYP, DEWALD>());

/// For charges, van der Waals and charge transfer. Their pairs are so cheap that the list saves no time, and runs with
/// partial charges were slower with it. The lambda derivatives add enough work to a pair for the list to pay off.
template <class Ver>
constexpr bool TILE_PAIRS_DLMDA = TILE_PAIRS and Ver::e_dlmda1;

/// The fixed point scales, each as fine as its quantity allows: a pair is summed in fixed point up to 2^26 over the
/// scale. An error of a torque grows on its way to the atoms of a local frame that are nearly in line, so the torques,
/// and the fields they come from, have a finer one than the gradients.
constexpr int TILE_SCALE_GRADIENT = 1 << 21;
constexpr int TILE_SCALE_CHGLJ = 1 << 20; // gradient of charges: 36 kcal/mol/A in a hydrogen bond of TIP3P, over 32
constexpr int TILE_SCALE_WEAK = 1 << 23;  // gradients of dispersion and charge transfer, which are smaller
constexpr int TILE_SCALE_TORQUE = 1 << 22;
constexpr int TILE_SCALE_POTENTIAL = 1 << 20;
constexpr int TILE_SCALE_FIELD = 1 << 25;    // the direct field
constexpr int TILE_SCALE_POLSCALE = 1 << 22; // the matrices of exchange polarization, of the order of one

/// Rounds \c x and adds it to a shared sum.
__device__
inline void tileAdd(int* sum, real x)
{
   atomicAdd(sum, __float2int_rn(x));
}

__device__
inline void tileAdd(long long* sum, real x)
{
   atomicAdd((unsigned long long*)sum, (unsigned long long)__double2ll_rn(x));
}

/// What tilePairs_cu1 does with a list of the pairs: here it finds them, and forgets them. A list that is written has
///    struct Atom and load(i, a), what it reads of atom number i;
///    scaled, the bits of the pairs that it has a flag for, and also, those of the terms that read it, or null. A pair
///    that is scaled for all of these and for the term is left out;
///    reserve(count), the place of the first of count pairs, or NOWHERE if there is no room;
///    store(at, si, sk, flags, r2, xr, yr, zr, ai, ak, i, k, cmax), for slots si and sk, whose atoms are number i and k
///    in the spatial order;
///    close(t, at, count, cmax), when the tile is done; cmax is the maximum of what store() made of it.
/// One that is read has
///    struct Tile, whose \c count is the number of pairs, and open(t), that of tile t;
///    get(tile, m, si, sk), the slots of pair m. The kernel skips those that the term scales or that are beyond its
///    cutoff.
/// Both have this one as their base, since the kernel names all of these when it is compiled without if constexpr.
struct TileListNone
{
   static constexpr bool WRITE = false, READ = false;
   static constexpr unsigned NOWHERE = ~0u;
   static constexpr int NALSO = 3;
   struct Atom
   {};
   struct Tile
   {
      int count;
   };
   const unsigned* scaled;
   const unsigned* also[NALSO];

   __device__
   void load(int, Atom&) const
   {}

   __device__
   unsigned reserve(int) const
   {
      return NOWHERE;
   }

   __device__
   void store(unsigned, int, int, int, real, real, real, real, const Atom&, const Atom&, int, int, real&) const
   {}

   __device__
   void close(int, unsigned, int, real) const
   {}

   __device__
   Tile open(int) const
   {
      return {0};
   }

   __device__
   void get(const Tile&, int, int&, int&) const
   {}
};

/// How a pair is scaled: its atoms are 5 bits each, and the kernel keeps these with one of them.
constexpr int TILE_SCALED_TERM = 1 << 5; ///< by the term at hand
constexpr int TILE_SCALED_LIST = 1 << 6; ///< TileListNone, \c scaled

/// A block of two warps works on one tile at a time: thread \c t loads slot \c t, the 32 atoms of the i block, then
/// the 32 k atoms.
constexpr int TILE_BLOCK = 2 * WARP_SIZE;

template <class IMG, class Term, class List>
__global__
void tilePairs_cu1(TINKER_IMAGE_PARAMS, real off, TilePairList st, const int* restrict grp, RdtMask live,
   TileBuffers buf, unsigned bufmask, const TINKER_GRID_CONSTANT Term term, const TINKER_GRID_CONSTANT List list)
{
   constexpr bool WRITE = List::WRITE, READ = List::READ;
   using Ver = typename Term::Vers;
   constexpr bool do_a = Ver::a;
   constexpr bool do_e = Ver::e;
   constexpr bool do_v = Ver::v;
   constexpr bool do_g = Ver::g;
   constexpr bool do_dl = Ver::e_dlmda1;
   constexpr bool do_d2l = Ver::e_dlmda2;
   constexpr bool do_dv = Ver::v_dlmda;
   using Atom = typename Term::Atom;
   constexpr int NQ = Term::NQ, NB = Term::NB;
   constexpr int NI = WARP_SIZE / 2; // each warp lists the pairs of half of the i atoms
   // A slot is in 32 pairs at most, so its sum stays below 2^31. Pairs above the limit skip the sums.
   constexpr real LIMIT = 1 << 26;
   // Double precision has 64-bit sums, with 30 more bits after the binary point.
   constexpr bool WIDE = sizeof(real) == sizeof(double);
   using Sum = typename std::conditional<WIDE, long long, int>::type;
   constexpr real FINER = WIDE ? 1 << 30 : 1;

   __shared__ Atom slot[TILE_BLOCK];
   __shared__ Sum sum[NQ][TILE_BLOCK];
   __shared__ int atom[TILE_BLOCK];                      // number of the atom
   __shared__ unsigned present[2];                       // the slots of either half that have an atom to compute
   __shared__ unsigned char pairs[2][NI * WARP_SIZE][2]; // slots of i and k
   __shared__ int npair[2];                              // number of pairs listed by either warp
   __shared__ typename List::Atom listslot[WRITE ? TILE_BLOCK : 1];
   __shared__ int place[WRITE ? TILE_BLOCK : 1]; // of the atom in the spatial order
   __shared__ unsigned first;                    // the first pair of the tile in the list
   __shared__ int cmaxbits;
   __shared__ unsigned scaledbits[READ ? WARP_SIZE : 1]; // of the k atoms, for the term
   const int me = threadIdx.x;
   const int ilane = me % WARP_SIZE, iw = me / WARP_SIZE;

   int ntl = 0;
   using ebuf_prec = EnergyBufferTraits::type;
   ebuf_prec etl = 0, dltl = 0, d2ltl = 0;
   using vbuf_prec = VirialBufferTraits::type;
   vbuf_prec vtl[6] = {0, 0, 0, 0, 0, 0}, dvtl[6] = {0, 0, 0, 0, 0, 0};

   for (int t = blockIdx.x; t < st.nakpl + st.niak; t += gridDim.x) {
      int count = 0; // pairs of the tile
      typename List::Tile tile;
      if CONSTEXPR (READ) {
         tile = list.open(t);
         count = tile.count;
         if (count == 0)
            continue;
      }

      const bool excl = t < st.nakpl;
      int tx = 0, ty;
      if (excl)
         tri_to_xy(st.iakpl[t], tx, ty);
      else
         ty = st.iak[t - st.nakpl];
      const auto c = st.akc[ty];
      const bool ilocal = c.w != 0;

      int s;
      bool pres;
      if (iw == 0 or excl) {
         s = (iw == 0 ? ty : tx) * WARP_SIZE + ilane;
         pres = s < st.n;
         s = min(s, st.n - 1);
      } else {
         s = st.lst[(t - st.nakpl) * WARP_SIZE + ilane];
         pres = s > 0;
      }
      const auto as = st.sorted[s];
      const int self = as.unsorted;
      if (grp) // null when every group is live
         pres = pres and grpLive(live, grp[self]);
      const unsigned allpres = __ballot_sync(ALL_LANES, pres);
      if (ilane == 0)
         present[iw] = allpres;
      Atom a;
      a.x = as.x, a.y = as.y, a.z = as.z;
      if (ilocal) {
         a.x -= c.x, a.y -= c.y, a.z -= c.z;
         IMG::img2(a.x, a.y, a.z, TINKER_IMAGE_ARGS);
      }
      term.load(self, s, a);
      slot[me] = a;
      atom[me] = self;
      if CONSTEXPR (WRITE) {
         list.load(self, listslot[me]);
         place[me] = s;
         if (me == 0)
            cmaxbits = 0;
      }
      if CONSTEXPR (READ) {
         if (iw == 1)
            scaledbits[ilane] = excl ? st.info[t * WARP_SIZE + ilane] : 0;
      }
      if CONSTEXPR (do_g) {
         #pragma unroll
         for (int q = 0; q < NQ; ++q)
            sum[q][me] = 0;
      }
      __syncthreads();

      auto dist2 = [&](const Atom& ai, const Atom& ak, real& xr, real& yr, real& zr) {
         xr = ak.x - ai.x, yr = ak.y - ai.y, zr = ak.z - ai.z;
         return ilocal ? xr * xr + yr * yr + zr * zr : IMG::img2(xr, yr, zr, TINKER_IMAGE_ARGS);
      };

      if CONSTEXPR (not READ) {
         // The i atoms paired with the k atom of this lane. A tile of iakpl may be on the diagonal.
         const int i0 = iw * NI;
         unsigned mask = 0;
         unsigned scaled[2] = {0, 0}; // by TILE_SCALED_TERM and _LIST
         if (present[1] >> ilane & 1) {
            #pragma unroll 4
            for (int j = 0; j < NI; ++j) {
               real xr, yr, zr;
               const real r2 = dist2(slot[i0 + j], slot[WARP_SIZE + ilane], xr, yr, zr);
               const bool incl = (not excl or ty * WARP_SIZE + i0 + j < tx * WARP_SIZE + ilane)
                  and term.pairLive(slot[i0 + j], slot[WARP_SIZE + ilane]);
               mask |= (r2 <= off * off and incl) ? 1u << j : 0u;
            }
            mask &= present[0] >> i0;
            if (excl) {
               const int at = t * WARP_SIZE + ilane;
               scaled[0] = st.info[at] >> i0;
               if CONSTEXPR (WRITE) {
                  scaled[1] = list.scaled[at] >> i0;
                  unsigned all = scaled[0] & scaled[1];
                  #pragma unroll
                  for (int l = 0; l < List::NALSO; ++l)
                     if (list.also[l])
                        all &= list.also[l][at] >> i0;
                  mask &= ~all;
               } else {
                  mask &= ~scaled[0];
               }
            }
         }

         // Each pass takes one pair from every lane that has any left. The lanes start from different i atoms, so that
         // the pairs of a pass, which are summed at the same time, seldom share an atom.
         const int rot = ilane % NI;
         mask = ((mask >> rot) | (mask << (NI - rot))) & ((1u << NI) - 1);
         int listed = 0;
         for (;;) {
            const unsigned act = __ballot_sync(ALL_LANES, mask != 0);
            if (act == 0)
               break;
            if (mask) {
               const int j = (__ffs(mask) - 1 + rot) % NI;
               mask &= mask - 1;
               auto& p = pairs[iw][listed + __popc(act & ((1u << ilane) - 1))];
               int flags = 0;
               if CONSTEXPR (WRITE)
                  flags = (scaled[0] >> j & 1) * TILE_SCALED_TERM | (scaled[1] >> j & 1) * TILE_SCALED_LIST;
               p[0] = (i0 + j) | flags;
               p[1] = WARP_SIZE + ilane;
            }
            listed += __popc(act);
         }
         if (ilane == 0)
            npair[iw] = listed;
         __syncthreads();
         count = npair[0] + npair[1];
         if CONSTEXPR (WRITE) {
            if (me == 0)
               first = list.reserve(count);
            __syncthreads();
         }
      }

      real cmax = 0;
      for (int m = me; m < count; m += TILE_BLOCK) {
         int si, sk, flags = 0;
         if CONSTEXPR (READ) {
            list.get(tile, m, si, sk);
            if (scaledbits[sk - WARP_SIZE] >> si & 1)
               continue;
         } else {
            const auto& p = m < npair[0] ? pairs[0][m] : pairs[1][m - npair[0]];
            si = p[0], sk = p[1];
            if CONSTEXPR (WRITE)
               flags = si & ~(WARP_SIZE - 1), si &= WARP_SIZE - 1;
         }
         const Atom& ai = slot[si];
         const Atom& ak = slot[sk];
         real xr, yr, zr;
         const real r2 = dist2(ai, ak, xr, yr, zr);
         if CONSTEXPR (WRITE) {
            if (first != List::NOWHERE)
               list.store(first + m, si, sk, flags, r2, xr, yr, zr, listslot[si], listslot[sk], place[si], place[sk],
                  cmax);
            if (flags & TILE_SCALED_TERM)
               continue;
         }

         if CONSTEXPR (READ)
            if (r2 > off * off)
               continue;

         TileEnergy e = {};
         real fi[NQ], fk[NQ];
         const int nint = term.pair(r2, xr, yr, zr, ai, ak, e, fi, fk);
         if CONSTEXPR (do_a)
            ntl += nint;
         if CONSTEXPR (do_e)
            etl += floatTo<ebuf_prec>(e.e);
         if CONSTEXPR (do_dl)
            dltl += floatTo<ebuf_prec>(e.dl);
         if CONSTEXPR (do_d2l)
            d2ltl += floatTo<ebuf_prec>(e.d2l);
         if CONSTEXPR (do_v)
            tileVirial(vtl, xr, yr, zr, term.grad(fi));
         if CONSTEXPR (do_dv)
            tileVirial(dvtl, xr, yr, zr, term.gradDl(fi));
         if CONSTEXPR (do_g) {
            bool fits = true; // false for NaN, which REAL_MAX of the two would drop
            #pragma unroll
            for (int q = 0; q < NQ; ++q)
               fits = fits and REAL_ABS(fi[q]) * Term::scale(q) < LIMIT and REAL_ABS(fk[q]) * Term::scale(q) < LIMIT;
            if (fits) {
               #pragma unroll
               for (int q = 0; q < NB; ++q) {
                  tileAdd(&sum[q][si], fi[q] * (Term::scale(q) * FINER));
                  tileAdd(&sum[q][sk], fk[q] * (Term::scale(q) * FINER));
               }
               bool more = false;
               #pragma unroll
               for (int q = NB; q < NQ; ++q)
                  more = more or fi[q] != 0 or fk[q] != 0;
               if (more) {
                  #pragma unroll
                  for (int q = NB; q < NQ; ++q) {
                     tileAdd(&sum[q][si], fi[q] * (Term::scale(q) * FINER));
                     tileAdd(&sum[q][sk], fk[q] * (Term::scale(q) * FINER));
                  }
               }
            } else {
               term.add(atom[si], fi);
               term.add(atom[sk], fk);
            }
         }
      }
      if CONSTEXPR (WRITE)
         atomicMax(&cmaxbits, __float_as_int((float)cmax)); // the bits of positive numbers are in the same order
      __syncthreads();
      if CONSTEXPR (WRITE)
         if (me == 0)
            list.close(t, first, count, __int_as_float(cmaxbits));

      if CONSTEXPR (do_g) {
         real v[NQ];
         Sum any = 0;
         #pragma unroll
         for (int q = 0; q < NQ; ++q) {
            any |= sum[q][me];
            v[q] = sum[q][me] * (1 / (Term::scale(q) * FINER));
         }
         if (any)
            term.add(self, v);
         __syncthreads();
      }
   }

   #pragma unroll
   for (int s = WARP_SIZE / 2; s > 0; s /= 2) {
      if CONSTEXPR (do_a)
         ntl += __shfl_xor_sync(ALL_LANES, ntl, s);
      if CONSTEXPR (do_e)
         etl += __shfl_xor_sync(ALL_LANES, etl, s);
      if CONSTEXPR (do_dl)
         dltl += __shfl_xor_sync(ALL_LANES, dltl, s);
      if CONSTEXPR (do_d2l)
         d2ltl += __shfl_xor_sync(ALL_LANES, d2ltl, s);
      if CONSTEXPR (do_v) {
         #pragma unroll
         for (int c = 0; c < 6; ++c)
            vtl[c] += __shfl_xor_sync(ALL_LANES, vtl[c], s);
      }
      if CONSTEXPR (do_dv) {
         #pragma unroll
         for (int c = 0; c < 6; ++c)
            dvtl[c] += __shfl_xor_sync(ALL_LANES, dvtl[c], s);
      }
   }
   if (ilane == 0) {
      const unsigned ib = (blockIdx.x * 2 + iw) & bufmask;
      if CONSTEXPR (do_a)
         atomic_add(ntl, buf.n, ib);
      if CONSTEXPR (do_e)
         atomic_add(etl, buf.e, ib);
      if CONSTEXPR (do_dl)
         atomic_add(dltl, buf.dl, ib);
      if CONSTEXPR (do_d2l)
         atomic_add(d2ltl, buf.d2l, ib);
      if CONSTEXPR (do_v)
         atomic_add(vtl[0], vtl[1], vtl[2], vtl[3], vtl[4], vtl[5], buf.v, ib);
      if CONSTEXPR (do_dv)
         atomic_add(dvtl[0], dvtl[1], dvtl[2], dvtl[3], dvtl[4], dvtl[5], buf.dv, ib);
   }
}

/// The older kernel evaluates every pair.
template <class IMG, class... Ts>
TileRest<false> tilePairsIf(std::false_type, const Spatial& st, Ts&&...)
{
   return TileRest<false>(st);
}

template <class IMG, class Term, class List>
TileRest<true> tilePairsIf(std::true_type,
                           const Spatial& st,
                           const unsigned* info,
                           int nexclude,
                           real off,
                           const int* grp,
                           RdtMask live,
                           const TileBuffers& buf,
                           const Term& term,
                           const List& list)
{
   TileRest<true> rest(st);
   const int ntile = rest.nakpl + rest.niak;
   if (ntile > 0)
      launch_k2s(g::s0, TILE_BLOCK, ntile * TILE_BLOCK, tilePairs_cu1<IMG, Term, List>, //
         TINKER_IMAGE_ARGS, off, TilePairList(st, info), grp, live, buf, (unsigned)bufferSize() - 1, term, list);
   rest.nakpl = 0;
   rest.niak = 0;
   rest.ngrid = std::max(1, std::min(rest.ngrid, (nexclude + (int)BLOCK_DIM - 1) / (int)BLOCK_DIM));
   return rest;
}

/// Evaluates the pairs of \c st within \c off, except for the \c nexclude scaled ones, whose bits are \c info. \c grp is
/// the group of every atom, or null if no group is dead. Returns what is left for the older kernel of the term, which
/// is every pair unless \c ON; then tilePairs_cu1 is not compiled for the term.
template <class IMG, bool ON, class Term, class List = TileListNone>
TileRest<ON> tilePairs_cu(const Spatial& st, const unsigned* info, int nexclude, real off, const int* grp,
   RdtMask live, const TileBuffers& buf, const Term& term, const List& list = List())
{
   return tilePairsIf<IMG>(std::integral_constant<bool, ON>{}, st, info, nexclude, off, grp, live, buf, term, list);
}

/// The same for a caller whose older kernel serves every box shape: only tilePairs_cu1 is compiled for each of them.
template <bool ON, class Term>
TileRest<ON> tilePairs_cu(const Spatial& st, const unsigned* info, int nexclude, real off, const int* grp,
   RdtMask live, const TileBuffers& buf, const Term& term)
{
   TileRest<ON> rest(st);
   boxShapeDispatch(box_shape, [&](auto img) {
      rest = tilePairs_cu<decltype(img), ON>(st, info, nexclude, off, grp, live, buf, term);
   });
   return rest;
}
}
