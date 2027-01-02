// ck.py Version 3.2.0
template <class Ver, class IMG, class ETYP, bool PYR, bool LMDA>
__global__
void emplar_cu1c(TINKER_IMAGE_PARAMS, EnergyBuffer restrict ebuf, EnergyBuffer restrict demdl,
   VirialBuffer restrict vbuf, grad_prec* restrict gx, grad_prec* restrict gy, grad_prec* restrict gz, real off,
   real* restrict trqx, real* restrict trqy, real* restrict trqz, const real (*restrict rpole)[10],
   const real (*restrict uind)[3], const real (*restrict uinp)[3], real f, real aewald, const int* restrict grp,
   RdtMask live, const TINKER_GRID_CONSTANT GrpScale esc, real deldl, real dpdl, const int* restrict pyrslot,
   const real (*restrict pyrdm)[MPL_TOTAL], real* restrict pyrdedu, int nexclude, const int (*restrict exclude)[2],
   const real (*restrict exclude_scale)[4], const real* restrict x, const real* restrict y, const real* restrict z)
{
   using d::jpolar;
   using d::njpolar;
   using d::pdamp;
   using d::thlval;
   constexpr bool do_e = Ver::e;
   constexpr bool do_g = Ver::g;
   constexpr bool do_v = Ver::v;
   constexpr bool do_dl1 = Ver::e_dlmda1;
   static_assert(!Ver::a, "");
   static_assert(LMDA or not do_dl1, "");
   const int ithread = threadIdx.x + blockIdx.x * blockDim.x;

   using ebuf_prec = EnergyBufferTraits::type;
   ebuf_prec ebuftl;
   if CONSTEXPR (do_e) {
      ebuftl = 0;
   }
   ebuf_prec demdltl;
   if CONSTEXPR (do_dl1) {
      demdltl = 0;
   }
   using vbuf_prec = VirialBufferTraits::type;
   vbuf_prec vbuftlxx, vbuftlyx, vbuftlzx, vbuftlyy, vbuftlzy, vbuftlzz;
   if CONSTEXPR (do_v) {
      vbuftlxx = 0;
      vbuftlyx = 0;
      vbuftlzx = 0;
      vbuftlyy = 0;
      vbuftlzy = 0;
      vbuftlzz = 0;
   }
   real frcxi, frcyi, frczi, trqxi, trqyi, trqzi, pdui;
   real frcxk, frcyk, frczk, trqxk, trqyk, trqzk, pduk;
   __shared__ real xi[BLOCK_DIM], yi[BLOCK_DIM], zi[BLOCK_DIM], ci[BLOCK_DIM], dix[BLOCK_DIM], diy[BLOCK_DIM],
      diz[BLOCK_DIM], qixx[BLOCK_DIM], qixy[BLOCK_DIM], qixz[BLOCK_DIM], qiyy[BLOCK_DIM], qiyz[BLOCK_DIM],
      qizz[BLOCK_DIM], uidx[BLOCK_DIM], uidy[BLOCK_DIM], uidz[BLOCK_DIM], uipx[BLOCK_DIM], uipy[BLOCK_DIM],
      uipz[BLOCK_DIM], pdi[BLOCK_DIM];
   __shared__ int jpi[BLOCK_DIM], gi[BLOCK_DIM];
   int psi;
   __shared__ real xk[BLOCK_DIM], yk[BLOCK_DIM], zk[BLOCK_DIM], dkx[BLOCK_DIM], dky[BLOCK_DIM], dkz[BLOCK_DIM];
   real ck, qkxx, qkxy, qkxz, qkyy, qkyz, qkzz, ukdx, ukdy, ukdz, ukpx, ukpy, ukpz, pdk;
   int jpk, gk, psk;

   for (int ii = ithread; ii < nexclude; ii += blockDim.x * gridDim.x) {
      const int klane = threadIdx.x;
      if CONSTEXPR (do_g) {
         frcxi = 0;
         frcyi = 0;
         frczi = 0;
         trqxi = 0;
         trqyi = 0;
         trqzi = 0;
         if CONSTEXPR (PYR)
            pdui = 0;
         frcxk = 0;
         frcyk = 0;
         frczk = 0;
         trqxk = 0;
         trqyk = 0;
         trqzk = 0;
         if CONSTEXPR (PYR)
            pduk = 0;
      }

      int i = exclude[ii][0];
      int k = exclude[ii][1];
      real scalea = exclude_scale[ii][0];
      real scaleb = exclude_scale[ii][1];
      real scalec = exclude_scale[ii][2];
      real scaled = exclude_scale[ii][3];

      xi[klane] = x[i];
      yi[klane] = y[i];
      zi[klane] = z[i];
      ci[klane] = rpole[i][MPL_PME_0];
      dix[klane] = rpole[i][MPL_PME_X];
      diy[klane] = rpole[i][MPL_PME_Y];
      diz[klane] = rpole[i][MPL_PME_Z];
      qixx[klane] = rpole[i][MPL_PME_XX];
      qixy[klane] = rpole[i][MPL_PME_XY];
      qixz[klane] = rpole[i][MPL_PME_XZ];
      qiyy[klane] = rpole[i][MPL_PME_YY];
      qiyz[klane] = rpole[i][MPL_PME_YZ];
      qizz[klane] = rpole[i][MPL_PME_ZZ];
      uidx[klane] = uind[i][0];
      uidy[klane] = uind[i][1];
      uidz[klane] = uind[i][2];
      uipx[klane] = uinp[i][0];
      uipy[klane] = uinp[i][1];
      uipz[klane] = uinp[i][2];
      pdi[klane] = pdamp[i];
      jpi[klane] = jpolar[i];
      gi[klane] = (grp ? grp[i] : 0);
      if CONSTEXPR (PYR)
         psi = pyrslot[i];
      xk[threadIdx.x] = x[k];
      yk[threadIdx.x] = y[k];
      zk[threadIdx.x] = z[k];
      dkx[threadIdx.x] = rpole[k][MPL_PME_X];
      dky[threadIdx.x] = rpole[k][MPL_PME_Y];
      dkz[threadIdx.x] = rpole[k][MPL_PME_Z];
      ck = rpole[k][MPL_PME_0];
      qkxx = rpole[k][MPL_PME_XX];
      qkxy = rpole[k][MPL_PME_XY];
      qkxz = rpole[k][MPL_PME_XZ];
      qkyy = rpole[k][MPL_PME_YY];
      qkyz = rpole[k][MPL_PME_YZ];
      qkzz = rpole[k][MPL_PME_ZZ];
      ukdx = uind[k][0];
      ukdy = uind[k][1];
      ukdz = uind[k][2];
      ukpx = uinp[k][0];
      ukpy = uinp[k][1];
      ukpz = uinp[k][2];
      pdk = pdamp[k];
      jpk = jpolar[k];
      gk = (grp ? grp[k] : 0);
      if CONSTEXPR (PYR)
         psk = pyrslot[k];

      constexpr bool incl = true;
      real xr = xk[threadIdx.x] - xi[klane];
      real yr = yk[threadIdx.x] - yi[klane];
      real zr = zk[threadIdx.x] - zi[klane];
      real r2 = IMG::img2(xr, yr, zr, TINKER_IMAGE_ARGS);
      // a pair with a dead group has no multipole or induced dipole;
      // grp is null when every group is live
      if (scaledPairWithin<ETYP>(r2, off) and incl and (not grp or grpPairLive(live, gi[klane], gk))) {
         real si = 1, sk = 1, dsi = 0, dsk = 0;
         if CONSTEXPR (LMDA) {
            si = esc.s[gi[klane]], dsi = esc.ds[gi[klane]];
            sk = esc.s[gk], dsk = esc.ds[gk];
         }
         if CONSTEXPR (do_g) {
            // the energy comes from pairMplarEnergy below
            constexpr int gv = Ver::value & (calc::grad | calc::virial);
            using VerGV = calc::Vers<gv>;
            real pga = thlval[njpolar * jpi[klane] + jpk];
            const real* dmi = PYR ? pyrDmOf(pyrdm, psi) : nullptr;
            const real* dmk = PYR ? pyrDmOf(pyrdm, psk) : nullptr;
            auto part = [&](auto etyp) {
               real e1, vxx1, vyx1, vzx1, vyy1, vzy1, vzz1;
               pairMplar<VerGV, decltype(etyp), LMDA, PYR>(r2, make_real3(xr, yr, zr), scalea, scaleb, scalec, scaled,
                  ci[klane], make_real3(dix[klane], diy[klane], diz[klane]), qixx[klane], qixy[klane], qixz[klane],
                  qiyy[klane], qiyz[klane], qizz[klane], make_real3(uidx[klane], uidy[klane], uidz[klane]),
                  make_real3(uipx[klane], uipy[klane], uipz[klane]), pdi[klane], pga, ck,
                  make_real3(dkx[threadIdx.x], dky[threadIdx.x], dkz[threadIdx.x]), qkxx, qkxy, qkxz, qkyy, qkyz, qkzz,
                  make_real3(ukdx, ukdy, ukdz), make_real3(ukpx, ukpy, ukpz), pdk, f, aewald, frcxi, frcyi, frczi,
                  frcxk, frcyk, frczk, trqxi, trqyi, trqzi, trqxk, trqyk, trqzk, e1, vxx1, vyx1, vzx1, vyy1, vzy1, vzz1,
                  si, sk, dsi, dsk, 0, nullptr, dmi, dmk, &pdui, &pduk);
               if CONSTEXPR (do_v) {
                  vbuftlxx += floatTo<vbuf_prec>(vxx1);
                  vbuftlyx += floatTo<vbuf_prec>(vyx1);
                  vbuftlzx += floatTo<vbuf_prec>(vzx1);
                  vbuftlyy += floatTo<vbuf_prec>(vyy1);
                  vbuftlzy += floatTo<vbuf_prec>(vzy1);
                  vbuftlzz += floatTo<vbuf_prec>(vzz1);
               }
            };
            part(NON_EWALD());
            if CONSTEXPR (eq<ETYP, EWALD>())
               part(EWALD_LESS_COULOMB());
         }
         if CONSTEXPR (do_e) {
            // one out-of-line body for every version, so they agree to the bit
            if CONSTEXPR (LMDA) {
               real2 e2 = pairMplarEnergyAst<ETYP>(make_real3(xr, yr, zr), scalea, ci[klane],
                  make_real3(dix[klane], diy[klane], diz[klane]), qixx[klane], qixy[klane], qixz[klane], qiyy[klane],
                  qiyz[klane], qizz[klane], ck, make_real3(dkx[threadIdx.x], dky[threadIdx.x], dkz[threadIdx.x]), qkxx,
                  qkxy, qkxz, qkyy, qkyz, qkzz, f, aewald, si, sk, dsi, dsk, deldl);
               ebuftl += floatTo<ebuf_prec>(e2.x);
               if CONSTEXPR (do_dl1) {
                  demdltl += floatTo<ebuf_prec>(e2.y);
                  if (dpdl != 0 and (dsi != 0 or dsk != 0))
                     demdltl += floatTo<ebuf_prec>(pairMplarPolarAst<ETYP>(make_real3(xr, yr, zr), scaleb, scalec,
                        ci[klane], make_real3(dix[klane], diy[klane], diz[klane]), qixx[klane], qixy[klane],
                        qixz[klane], qiyy[klane], qiyz[klane], qizz[klane],
                        make_real3(uidx[klane], uidy[klane], uidz[klane]),
                        make_real3(uipx[klane], uipy[klane], uipz[klane]), pdi[klane],
                        thlval[njpolar * jpi[klane] + jpk], ck,
                        make_real3(dkx[threadIdx.x], dky[threadIdx.x], dkz[threadIdx.x]), qkxx, qkxy, qkxz, qkyy, qkyz,
                        qkzz, make_real3(ukdx, ukdy, ukdz), make_real3(ukpx, ukpy, ukpz), pdk, f, aewald, dsi, dsk,
                        dpdl));
               }
            } else {
               real e1 = pairMplarEnergy<ETYP>(make_real3(xr, yr, zr), scalea, ci[klane],
                  make_real3(dix[klane], diy[klane], diz[klane]), qixx[klane], qixy[klane], qixz[klane], qiyy[klane],
                  qiyz[klane], qizz[klane], ck, make_real3(dkx[threadIdx.x], dky[threadIdx.x], dkz[threadIdx.x]), qkxx,
                  qkxy, qkxz, qkyy, qkyz, qkzz, f, aewald);
               ebuftl += floatTo<ebuf_prec>(e1);
            }
         }
      } // end if (include)

      if CONSTEXPR (do_g) {
         atomic_add(frcxi, gx, i);
         atomic_add(frcyi, gy, i);
         atomic_add(frczi, gz, i);
         atomic_add(trqxi, trqx, i);
         atomic_add(trqyi, trqy, i);
         atomic_add(trqzi, trqz, i);
         if CONSTEXPR (PYR)
            if (pdui != 0)
               atomic_add(pdui, pyrdedu, i);
         atomic_add(frcxk, gx, k);
         atomic_add(frcyk, gy, k);
         atomic_add(frczk, gz, k);
         atomic_add(trqxk, trqx, k);
         atomic_add(trqyk, trqy, k);
         atomic_add(trqzk, trqz, k);
         if CONSTEXPR (PYR)
            if (pduk != 0)
               atomic_add(pduk, pyrdedu, k);
      }
   }

   if CONSTEXPR (do_e) {
      atomic_add(ebuftl, ebuf, ithread);
   }
   if CONSTEXPR (do_dl1) {
      atomic_add(demdltl, demdl, ithread);
   }
   if CONSTEXPR (do_v) {
      atomic_add(vbuftlxx, vbuftlyx, vbuftlzx, vbuftlyy, vbuftlzy, vbuftlzz, vbuf, ithread);
   }
}

// The pairs of emplar_cu1 within the cutoff but for the scaled ones, for tilePairs_cu1.
template <class Ver, class ETYP, bool PYR, bool LMDA>
struct EmplarTerm
{
   using Vers = Ver;
   static constexpr bool do_e = Ver::e;
   static constexpr bool do_g = Ver::g;
   static constexpr bool do_v = Ver::v;
   static constexpr bool do_dl1 = Ver::e_dlmda1;
   static_assert(!Ver::a, "");
   static_assert(LMDA or not do_dl1, "");
   static constexpr int NQ = 6 + PYR;
   static constexpr int NB = 6;

   grad_prec* gx;
   grad_prec* gy;
   grad_prec* gz;
   real* trqx;
   real* trqy;
   real* trqz;
   const real (*rpole)[10];
   const real (*uind)[3];
   const real (*uinp)[3];
   real f;
   real aewald;
   const int* grp;
   GrpScale esc;
   real deldl;
   real dpdl;
   const int* pyrslot;
   const real (*pyrdm)[MPL_TOTAL];
   real* pyrdedu;

   struct alignas(16) Atom
   {
      real x, y, z;
      real pd;
      int jp;
      real c, dx, dy, dz, qxx, qxy, qxz, qyy, qyz, qzz, udx, udy, udz, upx, upy, upz;
      union
      {
         real r;
         int i;
      } opt[(LMDA + PYR) > 0 ? (LMDA + PYR) : 1];
   };

   __device__
   void load(int i, int atomi, Atom& restrict a) const
   {
      using d::jpolar;
      using d::pdamp;
      a.pd = pdamp[i];
      a.jp = jpolar[i];
      a.c = rpole[i][MPL_PME_0];
      a.dx = rpole[i][MPL_PME_X];
      a.dy = rpole[i][MPL_PME_Y];
      a.dz = rpole[i][MPL_PME_Z];
      a.qxx = rpole[i][MPL_PME_XX];
      a.qxy = rpole[i][MPL_PME_XY];
      a.qxz = rpole[i][MPL_PME_XZ];
      a.qyy = rpole[i][MPL_PME_YY];
      a.qyz = rpole[i][MPL_PME_YZ];
      a.qzz = rpole[i][MPL_PME_ZZ];
      a.udx = uind[i][0];
      a.udy = uind[i][1];
      a.udz = uind[i][2];
      a.upx = uinp[i][0];
      a.upy = uinp[i][1];
      a.upz = uinp[i][2];
      int iopt = 0;
      if CONSTEXPR (LMDA) {
         a.opt[iopt].i = (grp ? grp[i] : 0);
         iopt += 1;
      }
      if CONSTEXPR (PYR) {
         a.opt[iopt].i = pyrslot[i];
      }
   }

   __device__
   bool pairLive(const Atom&, const Atom&) const
   {
      return true;
   }

   __device__
   int pair(real r2, real xr, real yr, real zr, const Atom& ti, const Atom& tk, TileEnergy& restrict energy,
      real (&restrict fi)[NQ], real (&restrict fk)[NQ]) const
   {
      using d::njpolar;
      using d::thlval;
      using ebuf_prec = real;
      real pdi = ti.pd;
      int jpi = ti.jp;
      real ci = ti.c, dix = ti.dx, diy = ti.dy, diz = ti.dz, qixx = ti.qxx, qixy = ti.qxy, qixz = ti.qxz, qiyy = ti.qyy,
           qiyz = ti.qyz, qizz = ti.qzz, uidx = ti.udx, uidy = ti.udy, uidz = ti.udz, uipx = ti.upx, uipy = ti.upy,
           uipz = ti.upz;
      real pdk = tk.pd;
      int jpk = tk.jp;
      real ck = tk.c, dkx = tk.dx, dky = tk.dy, dkz = tk.dz, qkxx = tk.qxx, qkxy = tk.qxy, qkxz = tk.qxz, qkyy = tk.qyy,
           qkyz = tk.qyz, qkzz = tk.qzz, ukdx = tk.udx, ukdy = tk.udy, ukdz = tk.udz, ukpx = tk.upx, ukpy = tk.upy,
           ukpz = tk.upz;
      int gi = 0, psi = 0, gk = 0, psk = 0;
      int iopt = 0;
      if CONSTEXPR (LMDA) {
         gi = ti.opt[iopt].i;
         gk = tk.opt[iopt].i;
         iopt += 1;
      }
      if CONSTEXPR (PYR) {
         psi = ti.opt[iopt].i;
         psk = tk.opt[iopt].i;
      }
      real frcxi = 0, frcyi = 0, frczi = 0, trqxi = 0, trqyi = 0, trqzi = 0, pdui = 0;
      real frcxk = 0, frcyk = 0, frczk = 0, trqxk = 0, trqyk = 0, trqzk = 0, pduk = 0;
      real ebuftl = 0;
      real demdltl = 0;

      real si = 1, sk = 1, dsi = 0, dsk = 0;
      if CONSTEXPR (LMDA) {
         si = esc.s[gi], dsi = esc.ds[gi];
         sk = esc.s[gk], dsk = esc.ds[gk];
      }
      real pga = thlval[njpolar * jpi + jpk];
      const real* dmi = PYR ? pyrDmOf(pyrdm, psi) : nullptr;
      const real* dmk = PYR ? pyrDmOf(pyrdm, psk) : nullptr;
      real e1, dl1, dlp1 = 0, vxx1, vyx1, vzx1, vyy1, vzy1, vzz1;
      pairMplar<Ver, ETYP, LMDA, PYR>(r2, make_real3(xr, yr, zr), 1, 1, 1, 1, ci, make_real3(dix, diy, diz), qixx, qixy,
         qixz, qiyy, qiyz, qizz, make_real3(uidx, uidy, uidz), make_real3(uipx, uipy, uipz), pdi, pga, ck,
         make_real3(dkx, dky, dkz), qkxx, qkxy, qkxz, qkyy, qkyz, qkzz, make_real3(ukdx, ukdy, ukdz),
         make_real3(ukpx, ukpy, ukpz), pdk, f, aewald, frcxi, frcyi, frczi, frcxk, frcyk, frczk, trqxi, trqyi, trqzi,
         trqxk, trqyk, trqzk, e1, vxx1, vyx1, vzx1, vyy1, vzy1, vzz1, si, sk, dsi, dsk, deldl, &dl1, dmi, dmk, &pdui,
         &pduk, dpdl, do_dl1 ? &dlp1 : nullptr);
      if CONSTEXPR (do_e)
         ebuftl += floatTo<ebuf_prec>(e1);
      if CONSTEXPR (do_dl1)
         demdltl += floatTo<ebuf_prec>(dl1 + dlp1);

      energy.e = ebuftl;
      energy.dl = demdltl;
      if CONSTEXPR (do_g) {
         fi[0] = frcxi, fk[0] = frcxk;
         fi[1] = frcyi, fk[1] = frcyk;
         fi[2] = frczi, fk[2] = frczk;
         fi[3] = trqxi, fk[3] = trqxk;
         fi[4] = trqyi, fk[4] = trqyk;
         fi[5] = trqzi, fk[5] = trqzk;
         int q = 6;
         if CONSTEXPR (PYR) {
            fi[q] = pdui, fk[q] = pduk;
         }
      }
      return 0;
   }

   __device__
   static constexpr real scale(int q)
   {
      return q < 3 ? TILE_SCALE_GRADIENT : q < 6 ? TILE_SCALE_TORQUE : TILE_SCALE_POTENTIAL;
   }

   __device__
   void add(int i, const real* restrict frc) const
   {
      atomic_add(frc[0], gx, i);
      atomic_add(frc[1], gy, i);
      atomic_add(frc[2], gz, i);
      atomic_add(frc[3], trqx, i);
      atomic_add(frc[4], trqy, i);
      atomic_add(frc[5], trqz, i);
      int q = 6;
      bool any = false;
      for (int j = NB; j < NQ; ++j)
         any = any or frc[j] != 0;
      if (not any)
         return;
      if CONSTEXPR (PYR) {
         atomic_add(frc[q], pyrdedu, i);
      }
   }

   __device__
   real3 grad(const real* restrict frc) const
   {
      return make_real3(frc[0], frc[1], frc[2]);
   }

   __device__
   real3 gradDl(const real* restrict) const
   {
      return make_real3(0, 0, 0);
   }
};
