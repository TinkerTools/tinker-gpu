#include "ff/amoeba/emdt.h"
#include "ff/amoeba/epolar.h"
#include "ff/amoeba/upairlist.h"
#include "ff/cumodamoeba.h"
#include "ff/dlmda.h"
#include "ff/elec.h"
#include "ff/image.h"
#include "ff/modamoeba.h"
#include "ff/pme.h"
#include "ff/spatial.h"
#include "seq/emrecip.h"
#include "seq/emselfamoeba.h"
#include "seq/launch.h"
#include "seq/pair_field.h"
#include "seq/pair_mplardt.h"
#include "seq/tilepairs.h"

// The kernels of dual topology electrostatics that take both end states at once (EmplarDtTerm). State 0 is without the
// ligand and state 1 with it. The multipoles of state 1 are in rpole, and those of state 0 are the same but for the
// ligand, which has none.

namespace tinker {
void emdtAddVirial_cu(const VirialBuffer src, VirialBuffer v, VirialBuffer dv, double wa, double wb);

namespace {
// What the kernels of the pairs read of an atom besides its place, and of a pair.
struct MplarAtom
{
   real pd;
   int jp;
   int lig; // whether it is of the ligand
   real c, dx, dy, dz, qxx, qxy, qxz, qyy, qyz, qzz;

   __device__
   void load(int i, const int* restrict grp)
   {
      const auto& m = d::rpole[i];
      pd = d::pdamp[i];
      jp = d::jpolar[i];
      lig = grp[i] != 0;
      c = m[MPL_PME_0];
      dx = m[MPL_PME_X], dy = m[MPL_PME_Y], dz = m[MPL_PME_Z];
      qxx = m[MPL_PME_XX], qxy = m[MPL_PME_XY], qxz = m[MPL_PME_XZ];
      qyy = m[MPL_PME_YY], qyz = m[MPL_PME_YZ], qzz = m[MPL_PME_ZZ];
   }
};

__device__
inline void emdtAdd(const EmdtEnergy& w, double e, int i)
{
   if (w.e)
      atomic_add(w.a * e, w.e, i);
   if (w.dl)
      atomic_add(w.b * e, w.dl, i);
   if (w.d2l)
      atomic_add(w.c * e, w.d2l, i);
}

__device__
inline real pairThole(const MplarAtom& a, const MplarAtom& b)
{
   return d::thlval[d::njpolar * a.jp + b.jp];
}

// The scaled pairs of a term, which has
//    Term::Atom, load() and add() as in seq/tilepairs.h;
//    NSCALE, the number of scale factors of a pair, and scaled(scale, r2, xr, yr, zr, ti, tk, e, fi, fk), which is pair()
//    with them;
//    addScaled(i, frc).
template <class Term>
__global__
void scaledPairsDt_cu1(TINKER_IMAGE_PARAMS, real off, int nexclude, const int (*restrict exclude)[2],
   const real (*restrict scale)[Term::NSCALE], const real* restrict x, const real* restrict y, const real* restrict z,
   const int* restrict grp, RdtMask live, TileBuffers buf, const TINKER_GRID_CONSTANT Term term)
{
   using Ver = typename Term::Vers;
   constexpr int NQ = Term::NQSCALED;
   const int ithread = ITHREAD;
   using ebuf_prec = EnergyBufferTraits::type;
   ebuf_prec etl = 0, dltl = 0, d2ltl = 0;
   using vbuf_prec = VirialBufferTraits::type;
   vbuf_prec vtl[6] = {0, 0, 0, 0, 0, 0}, dvtl[6] = {0, 0, 0, 0, 0, 0};

   for (int ii = ithread; ii < nexclude; ii += STRIDE) {
      const int i = exclude[ii][0], k = exclude[ii][1];
      if (grp and not grpPairLive(live, grp[i], grp[k])) // null when every group is live
         continue;
      real xr = x[k] - x[i], yr = y[k] - y[i], zr = z[k] - z[i];
      const real r2 = PbcGeneral::img2(xr, yr, zr, TINKER_IMAGE_ARGS);
      if (not scaledPairWithin<EWALD>(r2, off))
         continue;
      typename Term::Atom ti, tk;
      term.load(i, 0, ti);
      term.load(k, 0, tk);
      TileEnergy e = {};
      real fi[NQ] = {0}, fk[NQ] = {0};
      term.scaled(scale[ii], r2, xr, yr, zr, ti, tk, e, fi, fk);
      if CONSTEXPR (Ver::e)
         etl += floatTo<ebuf_prec>(e.e);
      if CONSTEXPR (Ver::e_dlmda1)
         dltl += floatTo<ebuf_prec>(e.dl);
      if CONSTEXPR (Ver::e_dlmda2)
         d2ltl += floatTo<ebuf_prec>(e.d2l);
      if CONSTEXPR (Ver::v)
         tileVirial(vtl, xr, yr, zr, term.grad(fi));
      if CONSTEXPR (Ver::v_dlmda)
         tileVirial(dvtl, xr, yr, zr, term.gradDl(fi));
      term.addScaled(i, fi);
      term.addScaled(k, fk);
   }

   if CONSTEXPR (Ver::e)
      atomic_add(etl, buf.e, ithread);
   if CONSTEXPR (Ver::e_dlmda1)
      atomic_add(dltl, buf.dl, ithread);
   if CONSTEXPR (Ver::e_dlmda2)
      atomic_add(d2ltl, buf.d2l, ithread);
   if CONSTEXPR (Ver::v)
      atomic_add(vtl[0], vtl[1], vtl[2], vtl[3], vtl[4], vtl[5], buf.v, ithread);
   if CONSTEXPR (Ver::v_dlmda)
      atomic_add(dvtl[0], dvtl[1], dvtl[2], dvtl[3], dvtl[4], dvtl[5], buf.dv, ithread);
}

// The field of the permanent multipoles in both states: that of state 1, and for the environment what the ligand has in
// it, which is not in state 0. What state 0 has for the ligand is of no use, since it is not polarizable there.
struct DfieldDtTerm
{
   using Vers = calc::V5;
   static constexpr int NQ = 6, NB = 3;
   static constexpr int NSCALE = 2, NQSCALED = 12;

   real (*field[2])[3];
   real (*fieldp[2])[3];
   real aewald;
   const int* grp;

   struct alignas(16) Atom
   {
      real x, y, z;
      MplarAtom m;
   };

   __device__
   void load(int i, int, Atom& restrict a) const
   {
      a.m.load(i, grp);
   }

   __device__
   bool pairLive(const Atom&, const Atom&) const
   {
      return true;
   }

   // The fields d and p of both atoms.
   __device__
   void fields(real r2, real xr, real yr, real zr, real dscale, real pscale, const MplarAtom& a, const MplarAtom& b,
      real (&restrict fi)[6], real (&restrict fk)[6]) const
   {
      pair_dfield_v2<EWALD>(r2, xr, yr, zr, dscale, pscale, aewald,                              //
         a.c, a.dx, a.dy, a.dz, a.qxx, a.qxy, a.qxz, a.qyy, a.qyz, a.qzz, a.pd, pairThole(a, b), //
         b.c, b.dx, b.dy, b.dz, b.qxx, b.qxy, b.qxz, b.qyy, b.qyz, b.qzz, b.pd,                  //
         fi[0], fi[1], fi[2], fi[3], fi[4], fi[5], fk[0], fk[1], fk[2], fk[3], fk[4], fk[5]);
   }

   __device__
   int pair(real r2, real xr, real yr, real zr, const Atom& ti, const Atom& tk, TileEnergy&, real (&restrict fi)[NQ],
      real (&restrict fk)[NQ]) const
   {
      real a[6] = {0}, b[6] = {0};
      fields(r2, xr, yr, zr, 1, 1, ti.m, tk.m, a, b);
      const bool oni = tk.m.lig and not ti.m.lig, onk = ti.m.lig and not tk.m.lig;
      #pragma unroll
      for (int c = 0; c < 3; ++c) {
         fi[c] = a[c], fi[c + 3] = oni ? a[c] : 0;
         fk[c] = b[c], fk[c + 3] = onk ? b[c] : 0;
      }
      return 0;
   }

   __device__
   void scaled(const real (&scale)[NSCALE], real r2, real xr, real yr, real zr, const Atom& ti, const Atom& tk,
      TileEnergy&, real (&restrict fi)[NQSCALED], real (&restrict fk)[NQSCALED]) const
   {
      real a[6] = {0}, b[6] = {0};
      fields(r2, xr, yr, zr, scale[0], scale[1], ti.m, tk.m, a, b);
      const bool env = not ti.m.lig and not tk.m.lig;
      #pragma unroll
      for (int c = 0; c < 6; ++c) {
         fi[c] = env ? a[c] : 0, fi[c + 6] = a[c];
         fk[c] = env ? b[c] : 0, fk[c + 6] = b[c];
      }
   }

   __device__
   static constexpr real scale(int)
   {
      return TILE_SCALE_FIELD;
   }

   __device__
   void add(int i, const real* restrict frc) const
   {
      #pragma unroll
      for (int c = 0; c < 3; ++c) {
         const real env = frc[c] - frc[c + 3];
         atomic_add(env, &field[0][i][c]);
         atomic_add(env, &fieldp[0][i][c]);
         atomic_add(frc[c], &field[1][i][c]);
         atomic_add(frc[c], &fieldp[1][i][c]);
      }
   }

   __device__
   void addScaled(int i, const real* restrict frc) const
   {
      #pragma unroll
      for (int c = 0; c < 3; ++c) {
         atomic_add(frc[c], &field[0][i][c]);
         atomic_add(frc[c + 3], &fieldp[0][i][c]);
         atomic_add(frc[c + 6], &field[1][i][c]);
         atomic_add(frc[c + 9], &fieldp[1][i][c]);
      }
   }

   // named by the kernels when they are compiled without if constexpr
   __device__
   real3 grad(const real* restrict) const
   {
      return make_real3(0, 0, 0);
   }

   __device__
   real3 gradDl(const real* restrict) const
   {
      return make_real3(0, 0, 0);
   }
};

// The energy, forces and torques of emplar_cu() in both states, weighted, and their lambda derivatives.
template <class Ver>
struct EmplarDtTerm
{
   using Vers = Ver;
   static constexpr int NQ = Ver::g_dlmda ? 12 : 6, NB = NQ;
   static constexpr int NSCALE = 4, NQSCALED = NQ;

   struct Accum
   {
      grad_prec *gx, *gy, *gz;
      real *trqx, *trqy, *trqz;
   } acc[2]; // of the forces and of their lambda derivatives
   const real (*uind[2])[3];
   const real (*uinp[2])[3];
   real f, aewald;
   const int* grp;
   MplarDtWeights env, lig; // of the pairs without and with an atom of the ligand

   struct alignas(16) Atom
   {
      real x, y, z;
      MplarAtom m;
      real3 ud[2], up[2];
   };

   __device__
   void load(int i, int, Atom& restrict a) const
   {
      a.m.load(i, grp);
      #pragma unroll
      for (int s = 0; s < 2; ++s) {
         a.ud[s] = make_real3(uind[s][i][0], uind[s][i][1], uind[s][i][2]);
         a.up[s] = make_real3(uinp[s][i][0], uinp[s][i][1], uinp[s][i][2]);
      }
   }

   __device__
   bool pairLive(const Atom&, const Atom&) const
   {
      return true;
   }

   template <class ETYP>
   __device__
   void part(const real (&scale)[NSCALE], real r2, real xr, real yr, real zr, const Atom& ti, const Atom& tk,
      real& restrict e, MplarForce (&restrict out)[2]) const
   {
      const MplarAtom &a = ti.m, &b = tk.m;
      const MplarDipoles u0 = {ti.ud[0], ti.up[0], tk.ud[0], tk.up[0]};
      const MplarDipoles u1 = {ti.ud[1], ti.up[1], tk.ud[1], tk.up[1]};
      e += pairMplarDt<Ver, ETYP>(r2, make_real3(xr, yr, zr), scale[0], scale[1], scale[2], scale[3], //
         a.c, make_real3(a.dx, a.dy, a.dz), a.qxx, a.qxy, a.qxz, a.qyy, a.qyz, a.qzz, a.pd,           //
         b.c, make_real3(b.dx, b.dy, b.dz), b.qxx, b.qxy, b.qxz, b.qyy, b.qyz, b.qzz, b.pd,           //
         pairThole(a, b), u0, u1, f, aewald, weights(ti, tk), out);
   }

   __device__
   MplarDtWeights weights(const Atom& ti, const Atom& tk) const
   {
      return ti.m.lig or tk.m.lig ? lig : env;
   }

   __device__
   void results(const Atom& ti, const Atom& tk, real e, const MplarForce (&out)[2], TileEnergy& restrict energy,
      real (&restrict fi)[NQ], real (&restrict fk)[NQ]) const
   {
      const MplarDtWeights w = weights(ti, tk);
      energy.e = w.pa * e;
      energy.dl = w.pb * e;
      energy.d2l = w.pc * e;
      #pragma unroll
      for (int q = 0; q < NQ; q += 6) {
         const MplarForce& o = out[q / 6];
         fi[q] = o.frc.x, fi[q + 1] = o.frc.y, fi[q + 2] = o.frc.z;
         fk[q] = -o.frc.x, fk[q + 1] = -o.frc.y, fk[q + 2] = -o.frc.z;
         fi[q + 3] = o.trqi.x, fi[q + 4] = o.trqi.y, fi[q + 5] = o.trqi.z;
         fk[q + 3] = o.trqk.x, fk[q + 4] = o.trqk.y, fk[q + 5] = o.trqk.z;
      }
   }

   __device__
   int pair(real r2, real xr, real yr, real zr, const Atom& ti, const Atom& tk, TileEnergy& restrict energy,
      real (&restrict fi)[NQ], real (&restrict fk)[NQ]) const
   {
      const real one[NSCALE] = {1, 1, 1, 1};
      real e = 0;
      MplarForce out[2] = {};
      part<EWALD>(one, r2, xr, yr, zr, ti, tk, e, out);
      results(ti, tk, e, out, energy, fi, fk);
      return 0;
   }

   // as emplar_cu1c, in two parts
   __device__
   void scaled(const real (&scale)[NSCALE], real r2, real xr, real yr, real zr, const Atom& ti, const Atom& tk,
      TileEnergy& restrict energy, real (&restrict fi)[NQ], real (&restrict fk)[NQ]) const
   {
      real e = 0;
      MplarForce out[2] = {};
      part<NON_EWALD>(scale, r2, xr, yr, zr, ti, tk, e, out);
      part<EWALD_LESS_COULOMB>(scale, r2, xr, yr, zr, ti, tk, e, out);
      results(ti, tk, e, out, energy, fi, fk);
   }

   __device__
   static constexpr real scale(int q)
   {
      return q % 6 < 3 ? TILE_SCALE_GRADIENT : TILE_SCALE_TORQUE;
   }

   __device__
   void add(int i, const real* restrict frc) const
   {
      #pragma unroll
      for (int q = 0; q < NQ; q += 6) {
         const Accum& o = acc[q / 6];
         atomic_add(frc[q], o.gx, i);
         atomic_add(frc[q + 1], o.gy, i);
         atomic_add(frc[q + 2], o.gz, i);
         atomic_add(frc[q + 3], o.trqx, i);
         atomic_add(frc[q + 4], o.trqy, i);
         atomic_add(frc[q + 5], o.trqz, i);
      }
   }

   __device__
   void addScaled(int i, const real* restrict frc) const
   {
      add(i, frc);
   }

   __device__
   real3 grad(const real* restrict frc) const
   {
      return make_real3(frc[0], frc[1], frc[2]);
   }

   __device__
   real3 gradDl(const real* restrict frc) const
   {
      return make_real3(frc[6 % NQ], frc[7 % NQ], frc[8 % NQ]);
   }
};
}

// The multipoles of the sites in \c mask, and zero for the others.
__global__
static void mpoleMasked_cu1(int n, RdtMask mask, const int* restrict grp, const real (*restrict cmp)[10],
   const real (*restrict fmp)[10], real (*restrict cmpout)[10], real (*restrict fmpout)[10])
{
   for (int i = ITHREAD; i < n; i += STRIDE) {
      const bool live = grpLive(mask, grp[i]);
      #pragma unroll
      for (int m = 0; m < 10; ++m) {
         cmpout[i][m] = live ? cmp[i][m] : 0;
         fmpout[i][m] = live ? fmp[i][m] : 0;
      }
   }
}

void mpoleMasked_cu(RdtMask mask, const int* grp, const real (*cmp)[10], const real (*fmp)[10], real (*cmpout)[10],
   real (*fmpout)[10])
{
   launch_k1s(g::s0, n, mpoleMasked_cu1, n, mask, grp, cmp, fmp, cmpout, fmpout);
}

void dfieldEwaldRealDt_cu(real (*field0)[3], real (*fieldp0)[3], real (*field1)[3], real (*fieldp1)[3])
{
   const auto& st = *mspatial_v2_unit;
   const RealSpace<EWALD> rs(ppme_unit);
   const DfieldDtTerm term = {{field0, field1}, {fieldp0, fieldp1}, rs.aewald, emGroup()};
   boxShapeDispatch(box_shape, [&](auto img) {
      tilePairsDfield_cu<decltype(img), true, UfieldModel::AMOEBA>(st, st.si3.bit0, ndpexclude, rs.off, term);
   });
   if (ndpexclude)
      launch_k1b(g::s0, ndpexclude, scaledPairsDt_cu1<DfieldDtTerm>, //
         TINKER_IMAGE_ARGS, rs.off, ndpexclude, dpexclude, dpexclude_scale, st.x, st.y, st.z, elecDeadGroups(),
         elecLiveMask(), TileBuffers(), term);
}

// The self energy of the multipoles. Those of the environment are the same in both states.
__global__
static void emplarSelfDt_cu1(int n, real3 fs, const real (*restrict rpole)[10], const int* restrict grp, EmdtEnergy env,
   EmdtEnergy lig)
{
   const int ithread = ITHREAD;
   for (int i = ithread; i < n; i += STRIDE)
      emdtAdd(grp[i] ? lig : env, empoleSelfEnergyAtomI(i, rpole, fs), ithread);
}

template <class Ver>
static void emplarEwaldDt_cu(const DtPass (&pass)[2], const PcgState (&state)[2])
{
   const auto& st = *mspatial_v2_unit;
   const RealSpace<EWALD> rs(epme_unit);
   const real f = electric / dielec;
   const int* grp = emGroup();
   if CONSTEXPR (Ver::e) {
      const EmdtEnergy env = {em, nullptr, nullptr, 1, 0, 0}; // the same in both states
      const EmdtEnergy lig = emdtEnergy(Ver::value, pass[1].wa, pass[1].wb, pass[1].wc);
      launch_k1b(g::s0, n, emplarSelfDt_cu1, n, empoleSelfFactors(f, rs.aewald), rpole, grp, env, lig);
   }

   EmplarDtTerm<Ver> term;
   term.acc[0] = {demx, demy, demz, trqx, trqy, trqz};
   term.acc[1] = {dfdlx, dfdly, dfdlz, dltrqx, dltrqy, dltrqz};
   for (int s = 0; s < 2; ++s)
      term.uind[s] = state[s].uind, term.uinp[s] = state[s].uinp;
   term.f = f;
   term.aewald = rs.aewald;
   term.grp = grp;
   const real wa[2] = {(real)pass[0].wa, (real)pass[1].wa}, wb[2] = {(real)pass[0].wb, (real)pass[1].wb};
   term.env = {{wa[0], wa[1]}, {wb[0], wb[1]}, 1, 0, 0};
   term.lig = {{0, wa[1]}, {0, wb[1]}, wa[1], wb[1], (real)pass[1].wc};
   const TileBuffers buf = {nullptr, em, vir_em, demdl_buf, d2emdl2_buf, dvirdl_buf};
   const int* dead = elecDeadGroups();
   const RdtMask live = elecLiveMask();
   // as with single topology, a copy for each box shape is no faster
   tilePairsSolved_cu<PbcGeneral, true, true>(st, st.si1.bit0, nmdpuexclude, rs.off, dead, live, buf, term);
   if (nmdpuexclude)
      launch_k1b(g::s0, nmdpuexclude, scaledPairsDt_cu1<EmplarDtTerm<Ver>>, //
         TINKER_IMAGE_ARGS, rs.off, nmdpuexclude, mdpuexclude, mdpuexclude_scale, st.x, st.y, st.z, dead, live, buf,
         term);
}

void emplarEwaldDt_cu(int vers, const DtPass (&pass)[2], const PcgState (&state)[2])
{
   versDispatch<calc::V1, calc::V4, calc::V5, calc::V6, calc::V7, calc::V8, calc::V9, calc::V10>(vers, __func__,
      [&](auto v) { emplarEwaldDt_cu<decltype(v)>(pass, state); });
}

// empoleEwaldRecipReuse_cu() for one of the states, weighted, and with it the polarization energy of the state.
__global__
static void emplarRecipDt_cu1(int n, real f, EmdtEnergy e, grad_prec* restrict gx, grad_prec* restrict gy,
   grad_prec* restrict gz, real* restrict tx, real* restrict ty, real* restrict tz, VirialBuffer restrict vir,
   RecipDt dt, const real (*restrict cmp)[10], const real (*restrict fmp)[10], const real (*restrict cphi)[10],
   const real (*restrict fphi)[20], const real (*restrict uind)[3], const real (*restrict udirp)[3],
   const real* restrict polarity_inv, int nfft1, int nfft2, int nfft3, TINKER_IMAGE_PARAMS)
{
   const int ithread = ITHREAD;
   for (int i = ithread; i < n; i += STRIDE) {
      real em, f1, f2, f3;
      emrecipEnergyForceAtomI<true, true>(i, fmp, fphi, em, f1, f2, f3);
      const real ep = polarity_inv[i]
         * (uind[i][0] * udirp[i][0] + uind[i][1] * udirp[i][1] + uind[i][2] * udirp[i][2]);
      emdtAdd(e, 0.5f * f * (em - ep), ithread);

      f1 *= f * nfft1;
      f2 *= f * nfft2;
      f3 *= f * nfft3;
      const real h1 = recipa.x * f1 + recipb.x * f2 + recipc.x * f3;
      const real h2 = recipa.y * f1 + recipb.y * f2 + recipc.y * f3;
      const real h3 = recipa.z * f1 + recipb.z * f2 + recipc.z * f3;
      atomic_add(dt.wa * h1, gx, i);
      atomic_add(dt.wa * h2, gy, i);
      atomic_add(dt.wa * h3, gz, i);
      real t[3];
      emrecipTorqueAtomI(i, cmp, cphi, t);
      atomic_add(dt.wa * f * t[0], tx, i);
      atomic_add(dt.wa * f * t[1], ty, i);
      atomic_add(dt.wa * f * t[2], tz, i);
      if (dt.dgx) {
         atomic_add(dt.wb * h1, dt.dgx, i);
         atomic_add(dt.wb * h2, dt.dgy, i);
         atomic_add(dt.wb * h3, dt.dgz, i);
         atomic_add(dt.wb * f * t[0], dt.dltrqx, i);
         atomic_add(dt.wb * f * t[1], dt.dltrqy, i);
         atomic_add(dt.wb * f * t[2], dt.dltrqz, i);
      }

      if (vir) {
         real v[6];
         emrecipVirialAtomI(i, cmp, cphi, v);
         #pragma unroll
         for (int c = 0; c < 6; ++c)
            v[c] *= f;
         const real a = dt.wa, b = dt.wb;
         atomic_add(a * v[0], a * v[1], a * v[2], a * v[3], a * v[4], a * v[5], vir, ithread);
         if (dt.vdl)
            atomic_add(b * v[0], b * v[1], b * v[2], b * v[3], b * v[4], b * v[5], dt.vdl, ithread);
      }
   }
}

void emplarRecipDt_cu(int vers, double wa, double wb, double wc)
{
   const auto& pu = *epme_unit;
   const RecipDt dt = dtRecipSinks(vers, wa, wb);
   launch_k1b(g::s0, n, emplarRecipDt_cu1, //
      n, (real)(electric / dielec), emdtEnergy(vers, wa, wb, wc), demx, demy, demz, trqx, trqy, trqz,
      (vers & calc::virial) ? vir_em : nullptr, dt, cmp, fmp, cphi, fphi, uind, udirp, polarity_inv, //
      pu.nfft1, pu.nfft2, pu.nfft3, TINKER_IMAGE_ARGS);
   if (vers & calc::virial)
      emdtAddVirial_cu(vir_m, vir_em, dt.vdl, wa, wb);
}
}
