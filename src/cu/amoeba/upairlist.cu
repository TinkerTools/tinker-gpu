#include "ff/amoeba/upairlist.h"
#include "ff/atom.h"
#include "ff/elec.h"
#include "ff/image.h"
#include "ff/modamoeba.h"
#include "ff/modhippo.h"
#include "ff/nblist.h"
#include "ff/pme.h"
#include "ff/potent.h"
#include "ff/switch.h"
#include "seq/launch.h"
#include "tool/error.h"
#include <algorithm>
#include <climits>
#include <tinker/detail/polpcg.hh>

namespace tinker {
// The factors of the pairs with a scale factor. They are zero for the pairs that do not count: those of a dead group,
// and those beyond the cutoff unless the prolate split takes them.
template <class IMG, UfieldModel M, class ETYP>
__global__
void upairScaled_cu1(TINKER_IMAGE_PARAMS, real off, int nexclude, const int (*restrict exclude)[2],
   const real* restrict exclude_scale, int nscale, const real* restrict x, const real* restrict y,
   const real* restrict z, const int* restrict bnum, const real* restrict dmp, real aewald, const int* restrict grp,
   RdtMask live, UPairList u)
{
   using d::jpolar;
   using d::njpolar;
   using d::thlval;
   for (int ii = ITHREAD; ii < nexclude; ii += STRIDE) {
      const int i = exclude[ii][0], k = exclude[ii][1];
      const int si = bnum[i], sk = bnum[k];
      real xr = x[k] - x[i], yr = y[k] - y[i], zr = z[k] - z[i];
      const real r2 = IMG::img2(xr, yr, zr, TINKER_IMAGE_ARGS);
      real c1 = 0, c2 = 0;
      if (scaledPairWithin<ETYP>(r2, off) and (not grp or grpPairLive(live, grp[i], grp[k]))) {
         const real r = REAL_SQRT(r2);
         const real pga = M != UfieldModel::HIPPO ? thlval[njpolar * jpolar[i] + jpolar[k]] : 0;
         real scale3, scale5;
         upair_damp<M>(r, exclude_scale[ii * nscale], dmp[i], dmp[k], pga, scale3, scale5);
         pair_ufield_coef<ETYP>(r, scale3, scale5, aewald, c1, c2);
         upair_bond(u.rows, &u.need[1], si, sk, r2, xr, yr, zr, scale3, scale5);
      }
      u.scaled[ii] = {xr, yr, zr, c1, c2, si, sk};
   }
}

namespace {
UPairList upl;

// What the list is for, and whether it is there.
struct UPairState
{
   enum
   {
      NONE,
      WRITTEN, // the kernels have been launched, but nobody has checked whether there was room for all pairs
      COMPLETE
   } state;
   UfieldModel model;
   unsigned long long epoch; // xyz_epoch of the coordinates
   const int* grp;           // elecDeadGroups() and elecLiveMask() then
   RdtMask live;
   int ntile; // capacity of UPairList::tiles
};
UPairState ups;

// What the factors come from, besides the coordinates and the neighbor list. Every nscale-th element of scale is that
// of a pair.
struct UPairInput
{
   const unsigned* bits;                       // of the pairs scaled here
   const unsigned* also[TileListNone::NALSO]; // of those scaled by the kernels of the energy that read the list
   int nexclude;
   const int (*exclude)[2];
   const real* scale;
   int nscale;
   const real* dmp;

   UPairInput(UfieldModel m, const Spatial& st)
      : also{m == UfieldModel::APLUS ? st.si2.bit0 : st.si1.bit0}
   {
      if (m == UfieldModel::HIPPO) {
         bits = st.si1.bit0;
         also[1] = use(Potent::REPULS) ? st.si2.bit0 : nullptr;
         also[2] = dispOnMlist() ? st.si3.bit0 : nullptr;
         nexclude = nmdwexclude, exclude = mdwexclude;
         scale = reinterpret_cast<const real*>(mdwexclude_scale) + 2, nscale = 3;
         dmp = palpha;
      } else {
         bits = m == UfieldModel::AMOEBA ? st.si4.bit0 : st.si3.bit0;
         nexclude = nuexclude, exclude = uexclude;
         scale = uexclude_scale, nscale = 1;
         dmp = pdamp;
      }
   }
};

// Calls func with the model and EWALD or NON_EWALD as types.
template <class F>
void upairDispatch(UfieldModel m, F&& func)
{
   auto dispatch = [&](auto etyp) {
      if (m == UfieldModel::AMOEBA)
         func(std::integral_constant<UfieldModel, UfieldModel::AMOEBA>(), etyp);
      else if (m == UfieldModel::APLUS)
         func(std::integral_constant<UfieldModel, UfieldModel::APLUS>(), etyp);
      else
         func(std::integral_constant<UfieldModel, UfieldModel::HIPPO>(), etyp);
   };
   if (useEwald())
      dispatch(EWALD());
   else
      dispatch(NON_EWALD());
}

// Whether there is a list for the state at hand.
bool upairCurrent(UfieldModel m)
{
   return ups.state != UPairState::NONE and ups.model == m and ups.epoch == xyz_epoch
      and ups.grp == elecDeadGroups() and (ups.grp == nullptr or ups.live == elecLiveMask());
}

// Clears what the kernels count, for a list with the room there is.
void upairClear(UfieldModel m)
{
   ups.state = UPairState::WRITTEN;
   ups.model = m;
   ups.epoch = xyz_epoch;
   ups.grp = elecDeadGroups();
   ups.live = elecLiveMask();
   darray::zero(g::q0, 2, upl.need);
   darray::zero(g::q0, upl.rows.natom, upl.rows.count);
}

template <UfieldModel M, class ETYP>
UPairWriter<M, ETYP> upairWriter(const Spatial& st)
{
   const UPairInput in(M, st);
   UPairWriter<M, ETYP> w;
   w.scaled = in.bits;
   std::copy(in.also, in.also + TileListNone::NALSO, w.also);
   w.dmp = in.dmp;
   w.aewald = RealSpace<ETYP>(ppme_unit).aewald;
   w.u = upl;
   return w;
}

// The arrays whose size is known without counting any pairs.
void upairReserve(UfieldModel m, const Spatial& st)
{
   if (not upl.need)
      darray::allocate(2, &upl.need);
   if (upl.rows.natom != st.n) {
      darray::renew(upl.rows.natom, st.n, upl.rows.count);
      upl.rows.natom = st.n;
      upl.rows.width = 0; // its arrays go by the number of atoms
   }
   const int nt = st.nakpl + st.niak;
   if (ups.ntile < nt) {
      darray::renew(ups.ntile, nt + nt / 4, upl.tiles);
      ups.ntile = nt + nt / 4;
   }
   const int ns = UPairInput(m, st).nexclude;
   if (upl.nscaled != ns) {
      darray::renew(upl.nscaled, ns, upl.scaled);
      upl.nscaled = ns;
   }
   const real off = polpcg::pcgprec ? switchOff(Switch::USOLVE) : -1;
   upl.rows.off2 = off > 0 ? off * off : -1;
}

// Finds the pairs, and does nothing with them.
struct TileTermNone
{
   using Vers = calc::Vers<0>;
   struct Atom
   {
      real x, y, z;
   };
   static constexpr int NQ = 1, NB = 1;

   __device__
   void load(int, int, Atom&) const
   {}

   __device__
   bool pairLive(const Atom&, const Atom&) const
   {
      return true;
   }

   __device__
   int pair(real, real, real, real, const Atom&, const Atom&, TileEnergy&, real*, real*) const
   {
      return 0;
   }

   // named by the kernel when it is compiled without if constexpr
   __device__
   static real scale(int)
   {
      return 1;
   }

   __device__
   void add(int, const real*) const
   {}

   __device__
   real3 grad(const real*) const
   {
      return make_real3(0, 0, 0);
   }

   __device__
   real3 gradDl(const real*) const
   {
      return make_real3(0, 0, 0);
   }
};
}

template <UfieldModel M>
bool upairStart(UPairWriter<M, EWALD>& w)
{
   if (upairCurrent(M)) // the lambda derivatives take the field again after the solve
      return false;
   const auto& st = *mspatial_v2_unit;
   upairReserve(M, st);
   upairClear(M);
   w = upairWriter<M, EWALD>(st);
   return true;
}
template bool upairStart(UPairWriter<UfieldModel::AMOEBA, EWALD>&);
template bool upairStart(UPairWriter<UfieldModel::APLUS, EWALD>&);
template bool upairStart(UPairWriter<UfieldModel::HIPPO, EWALD>&);

void upairScaled()
{
   const auto& st = *mspatial_v2_unit;
   const UPairInput in(ups.model, st);
   if (in.nexclude == 0)
      return;
   upairDispatch(ups.model, [&](auto model, auto etyp) {
      using ETYP = decltype(etyp);
      const RealSpace<ETYP> rs(ppme_unit);
      boxShapeDispatch(box_shape, [&](auto img) {
         auto ker = upairScaled_cu1<decltype(img), decltype(model)::value, ETYP>;
         launch_k1s(g::s0, in.nexclude, ker, //
            TINKER_IMAGE_ARGS, rs.off, in.nexclude, in.exclude, in.scale, in.nscale, st.x, st.y, st.z,
            st.bnum, in.dmp, rs.aewald, elecDeadGroups(), elecLiveMask(), upl);
      });
   });
}

bool upairCheck(const unsigned* need)
{
   if (ups.state == UPairState::COMPLETE)
      return true;
   const unsigned npair = need[0];
   const int longest = need[1];
   if (npair <= upl.npair and longest <= upl.rows.width) {
      ups.state = UPairState::COMPLETE;
      return true;
   }
   ups.state = UPairState::NONE;
   waitFor(g::q0); // a kernel that reads the arrays may be under way
   if (npair > upl.npair) {
      darray::renew(upl.npair, npair + npair / 8, upl.pairs, upl.coefs);
      upl.npair = npair + npair / 8;
   }
   if (longest > upl.rows.width) {
      constexpr int NU = UPairRows::NU;
      const int width = (longest + longest / 4 + NU - 1) / NU * NU;
      darray::renew(upl.rows.width, (size_t)width * upl.rows.natom, upl.rows.bond, upl.rows.atom);
      upl.rows.width = width;
   }
   return false;
}

const UPairList& upairList(UfieldModel m)
{
   if (upairCurrent(m))
      return upl;

   const auto& st = *mspatial_v2_unit;
   upairReserve(m, st);
   upairClear(m);
   upairDispatch(m, [&](auto model, auto etyp) {
      const auto list = upairWriter<decltype(model)::value, decltype(etyp)>(st);
      boxShapeDispatch(box_shape, [&](auto img) {
         tilePairs_cu<decltype(img), true>(st, list.scaled, 0, mlistCutoff(), elecDeadGroups(), elecLiveMask(), {},
            TileTermNone(), list);
      });
   });
   upairScaled();
   return upl;
}

bool upairReader(UPairReader& r, real off, const int* grp, RdtMask live)
{
   if (ups.state != UPairState::COMPLETE or ups.epoch != xyz_epoch or off > mlistCutoff())
      return false;
   if (ups.grp != grp or (grp and ups.live != live))
      return false;
   r.tiles = upl.tiles;
   r.pairs = upl.pairs;
   return true;
}

void upairData_cu(RcOp op)
{
   if (op & RcOp::DEALLOC) {
      darray::deallocate(upl.need, upl.tiles, upl.pairs, upl.coefs, upl.scaled, upl.rows.count, upl.rows.bond,
         upl.rows.atom);
      upl = UPairList();
      ups = UPairState();
   }

   if (op & RcOp::ALLOC) {
      // UPairList::need counts the pairs in 32 bits; there are 0.1 atoms per cubic Angstrom, or a few more
      const double off = mlistCutoff();
      const double most = std::min((double)n, 0.2 * 4 / 3 * M_PI * off * off * off) / 2 * n;
      if (most > UINT_MAX)
         TINKER_THROW(format("The induced dipoles of %d atoms need a shorter cutoff of the multipoles.", n));
   }
}
}
