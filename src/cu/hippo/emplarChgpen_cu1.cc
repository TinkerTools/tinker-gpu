// ck.py Version 3.2.0
template <class Ver, class IMG, class ETYP, Chgpen CP, bool CFLX, bool EXPOL, bool LMDA>
__global__
void emplarChgpen_cu1c(TINKER_IMAGE_PARAMS, EnergyBuffer restrict ebuf, EnergyBuffer restrict demdl,
   VirialBuffer restrict vbuf, grad_prec* restrict gx, grad_prec* restrict gy, grad_prec* restrict gz, real off,
   real* restrict trqx, real* restrict trqy, real* restrict trqz, real* restrict pot, const real (*restrict rpole)[10],
   const real* restrict pcore, const real* restrict pval, const real* restrict palpha, const real (*restrict uind)[3],
   real aewald, real f, const real* restrict chgct, const real* restrict dmpct, real ctcut, real ctoff,
   const real* restrict polarity, const real* restrict kpep, const real* restrict prepep, const real* restrict dmppep,
   const int* restrict lpep, ExpolScr scrtyp, real excut, real exoff, const real* restrict pdelta,
   const int* restrict grp, RdtMask live, const TINKER_GRID_CONSTANT GrpScale esc,
   const TINKER_GRID_CONSTANT GrpPairScale ps, const TINKER_GRID_CONSTANT GrpPairScale ctsc, int nexclude,
   const int (*restrict exclude)[2], const real (*restrict exclude_scale)[CP == Chgpen::GORDON2 ? 4 : 3],
   const real* restrict x, const real* restrict y, const real* restrict z)
{
   using d::jpolar;
   using d::njpolar;
   using d::pdamp;
   using d::thdval;
   using d::thlval;
   constexpr bool do_e = Ver::e;
   constexpr bool do_v = Ver::v;
   constexpr bool do_g = Ver::g;
   constexpr bool do_dl1 = Ver::e_dlmda1;
   constexpr bool THOLE = CP == Chgpen::GORDON2;
   static_assert(not Ver::a, "");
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
   real gxi, gyi, gzi, txi, tyi, tzi, poti;
   real gxk, gyk, gzk, txk, tyk, tzk, potk;
   __shared__ real xi[BLOCK_DIM], yi[BLOCK_DIM], zi[BLOCK_DIM], ci[BLOCK_DIM], dix[BLOCK_DIM], diy[BLOCK_DIM],
      diz[BLOCK_DIM], qixx[BLOCK_DIM], qixy[BLOCK_DIM], qixz[BLOCK_DIM], qiyy[BLOCK_DIM], qiyz[BLOCK_DIM],
      qizz[BLOCK_DIM], corei[BLOCK_DIM], vali[BLOCK_DIM], alphai[BLOCK_DIM], uix[BLOCK_DIM], uiy[BLOCK_DIM],
      uiz[BLOCK_DIM], pdi[BLOCK_DIM], dvali[BLOCK_DIM], chgi[BLOCK_DIM], alphacti[BLOCK_DIM], springi[BLOCK_DIM],
      sizi[BLOCK_DIM], alphapi[BLOCK_DIM];
   __shared__ int jpi[BLOCK_DIM], gi[BLOCK_DIM], epli[BLOCK_DIM];
   __shared__ real xk[BLOCK_DIM], yk[BLOCK_DIM], zk[BLOCK_DIM], ck[BLOCK_DIM], dkx[BLOCK_DIM], dky[BLOCK_DIM],
      dkz[BLOCK_DIM];
   real qkxx, qkxy, qkxz, qkyy, qkyz, qkzz, corek, valk, alphak, ukx, uky, ukz, pdk, dvalk, chgk, alphactk, springk,
      sizk, alphapk;
   int jpk, gk, eplk;

   for (int ii = ithread; ii < nexclude; ii += blockDim.x * gridDim.x) {
      const int klane = threadIdx.x;
      if CONSTEXPR (do_g) {
         gxi = 0;
         gyi = 0;
         gzi = 0;
         txi = 0;
         tyi = 0;
         tzi = 0;
         if CONSTEXPR (CFLX)
            poti = 0;
         gxk = 0;
         gyk = 0;
         gzk = 0;
         txk = 0;
         tyk = 0;
         tzk = 0;
         if CONSTEXPR (CFLX)
            potk = 0;
      }

      int i = exclude[ii][0];
      int k = exclude[ii][1];
      real scalea = exclude_scale[ii][0];
      real scaleb = exclude_scale[ii][THOLE ? 2 : 1];
      real scalec = exclude_scale[ii][THOLE ? 3 : 2];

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
      corei[klane] = pcore[i];
      vali[klane] = pval[i];
      alphai[klane] = palpha[i];
      uix[klane] = uind[i][0];
      uiy[klane] = uind[i][1];
      uiz[klane] = uind[i][2];
      if CONSTEXPR (THOLE)
         pdi[klane] = pdamp[i];
      if CONSTEXPR (LMDA)
         dvali[klane] = (pdelta ? pdelta[i] : 0);
      chgi[klane] = (chgct ? chgct[i] : 0);
      alphacti[klane] = (dmpct ? dmpct[i] : 0);
      if CONSTEXPR (EXPOL) {
         springi[klane] = (polarity[i] != 0 ? kpep[i] / polarity[i] : 0);
         sizi[klane] = prepep[i];
         alphapi[klane] = dmppep[i];
      }
      if CONSTEXPR (THOLE)
         jpi[klane] = jpolar[i];
      if CONSTEXPR (LMDA)
         gi[klane] = grp[i];
      if CONSTEXPR (EXPOL)
         epli[klane] = lpep[i];
      xk[threadIdx.x] = x[k];
      yk[threadIdx.x] = y[k];
      zk[threadIdx.x] = z[k];
      ck[threadIdx.x] = rpole[k][MPL_PME_0];
      dkx[threadIdx.x] = rpole[k][MPL_PME_X];
      dky[threadIdx.x] = rpole[k][MPL_PME_Y];
      dkz[threadIdx.x] = rpole[k][MPL_PME_Z];
      qkxx = rpole[k][MPL_PME_XX];
      qkxy = rpole[k][MPL_PME_XY];
      qkxz = rpole[k][MPL_PME_XZ];
      qkyy = rpole[k][MPL_PME_YY];
      qkyz = rpole[k][MPL_PME_YZ];
      qkzz = rpole[k][MPL_PME_ZZ];
      corek = pcore[k];
      valk = pval[k];
      alphak = palpha[k];
      ukx = uind[k][0];
      uky = uind[k][1];
      ukz = uind[k][2];
      if CONSTEXPR (THOLE)
         pdk = pdamp[k];
      if CONSTEXPR (LMDA)
         dvalk = (pdelta ? pdelta[k] : 0);
      chgk = (chgct ? chgct[k] : 0);
      alphactk = (dmpct ? dmpct[k] : 0);
      if CONSTEXPR (EXPOL) {
         springk = (polarity[k] != 0 ? kpep[k] / polarity[k] : 0);
         sizk = prepep[k];
         alphapk = dmppep[k];
      }
      if CONSTEXPR (THOLE)
         jpk = jpolar[k];
      if CONSTEXPR (LMDA)
         gk = grp[k];
      if CONSTEXPR (EXPOL)
         eplk = lpep[k];

      constexpr bool incl = true;
      constexpr bool tile_local = false;
      real xr = xk[threadIdx.x] - xi[klane];
      real yr = yk[threadIdx.x] - yi[klane];
      real zr = zk[threadIdx.x] - zi[klane];
      real r2 = IMG::img2(xr, yr, zr, TINKER_IMAGE_ARGS);
      if (scaledPairWithin<ETYP>(r2, off) and incl and (not LMDA or grpPairLive(live, gi[klane], gk))) {
         real e, pota, potb;
         PairMPoleGrad pgrad;
         real si = 1, sk = 1;
         real vi = vali[klane], vk = valk;
         if CONSTEXPR (LMDA) {
            si = esc.s[gi[klane]];
            sk = esc.s[gk];
            vi += dvali[klane];
            vk += dvalk;
         }
         PairThole th;
         if CONSTEXPR (THOLE) {
            int j = njpolar * jpi[klane] + jpk;
            th = {pdi[klane], pdk, thdval[j], thlval[j]};
         }
         pair_mplar_chgpen<do_e, do_g, ETYP, CP, CFLX, true>(r2, xr, yr, zr, scalea, scaleb, scalec, si * ci[klane],
            si * dix[klane], si * diy[klane], si * diz[klane], si * corei[klane], si * vi, alphai[klane],
            si * qixx[klane], si * qixy[klane], si * qixz[klane], si * qiyy[klane], si * qiyz[klane], si * qizz[klane],
            uix[klane], uiy[klane], uiz[klane], sk * ck[threadIdx.x], sk * dkx[threadIdx.x], sk * dky[threadIdx.x],
            sk * dkz[threadIdx.x], sk * corek, sk * vk, alphak, sk * qkxx, sk * qkxy, sk * qkxz, sk * qkyy, sk * qkyz,
            sk * qkzz, ukx, uky, ukz, f, aewald, e, pota, potb, pgrad, nullptr, nullptr, nullptr, nullptr, th);
         if CONSTEXPR (do_dl1) {
            real dl = ps.dl[gi[klane]][gk];
            if (dl != 0) {
               real e1, pota1, potb1;
               PairMPoleGrad pgrad1;
               pair_mpole_chgpen<true, false, ETYP, CP, false>(r2, xr, yr, zr, scalea, ci[klane], dix[klane],
                  diy[klane], diz[klane], corei[klane], vi, alphai[klane], qixx[klane], qixy[klane], qixz[klane],
                  qiyy[klane], qiyz[klane], qizz[klane], ck[threadIdx.x], dkx[threadIdx.x], dky[threadIdx.x],
                  dkz[threadIdx.x], corek, vk, alphak, qkxx, qkxy, qkxz, qkyy, qkyz, qkzz, f, aewald, e1, pota1, potb1,
                  pgrad1);
               demdltl += floatTo<ebuf_prec>(dl * e1);
            }
         }
         real r = REAL_SQRT(r2);
         if (r2 <= ctoff * ctoff) {
            e_prec ec, dec;
            if CONSTEXPR (THOLE)
               pair_chgtrn_aplus<do_g>(r, ctcut, ctoff, scalea, f, alphacti[klane], chgi[klane], alphactk, chgk, 1, ec,
                  dec);
            else
               pair_chgtrn<do_g>(r, ctcut, ctoff, scalea, f, alphacti[klane], chgi[klane], alphactk, chgk, 1, ec, dec);
            if CONSTEXPR (LMDA) {
               if CONSTEXPR (do_dl1)
                  demdltl += floatTo<ebuf_prec>(ctsc.dl[gi[klane]][gk] * ec);
               ec *= ctsc.sc[gi[klane]][gk];
               dec *= ctsc.sc[gi[klane]][gk];
            }
            if CONSTEXPR (do_e)
               e += ec;
            if CONSTEXPR (do_g) {
               dec *= REAL_RECIP(r);
               pgrad.frcx -= dec * xr;
               pgrad.frcy -= dec * yr;
               pgrad.frcz -= dec * zr;
            }
         }
         if CONSTEXPR (do_g and EXPOL) {
            // at least one of the two has a spring
            if (r2 <= exoff * exoff and (epli[klane] or eplk)) {
               real frc[3];
               pair_dexpol(scrtyp, r, scaleb, excut, exoff, xr, yr, zr, uix[klane], uiy[klane], uiz[klane], ukx, uky,
                  ukz, springi[klane], sizi[klane], alphapi[klane], springk, sizk, alphapk, 0.5f * f, frc);
               pgrad.frcx += frc[0];
               pgrad.frcy += frc[1];
               pgrad.frcz += frc[2];
            }
         }

         if CONSTEXPR (do_e)
            ebuftl += floatTo<ebuf_prec>(e);
         if CONSTEXPR (do_g) {
            gxi += pgrad.frcx;
            gyi += pgrad.frcy;
            gzi += pgrad.frcz;
            gxk -= pgrad.frcx;
            gyk -= pgrad.frcy;
            gzk -= pgrad.frcz;

            txi += pgrad.ttmi[0];
            tyi += pgrad.ttmi[1];
            tzi += pgrad.ttmi[2];
            txk += pgrad.ttmk[0];
            tyk += pgrad.ttmk[1];
            tzk += pgrad.ttmk[2];
         }
         if CONSTEXPR (do_v and not tile_local) {
            vbuftlxx += floatTo<vbuf_prec>(-xr * pgrad.frcx);
            vbuftlyx += floatTo<vbuf_prec>(-0.5f * (yr * pgrad.frcx + xr * pgrad.frcy));
            vbuftlzx += floatTo<vbuf_prec>(-0.5f * (zr * pgrad.frcx + xr * pgrad.frcz));
            vbuftlyy += floatTo<vbuf_prec>(-yr * pgrad.frcy);
            vbuftlzy += floatTo<vbuf_prec>(-0.5f * (zr * pgrad.frcy + yr * pgrad.frcz));
            vbuftlzz += floatTo<vbuf_prec>(-zr * pgrad.frcz);
         }
         if CONSTEXPR (CFLX) {
            poti += pota;
            potk += potb;
         }
      } // end if (include)

      if CONSTEXPR (do_g) {
         atomic_add(gxi, gx, i);
         atomic_add(gyi, gy, i);
         atomic_add(gzi, gz, i);
         atomic_add(txi, trqx, i);
         atomic_add(tyi, trqy, i);
         atomic_add(tzi, trqz, i);
         if CONSTEXPR (CFLX)
            atomic_add(poti, pot, i);
         atomic_add(gxk, gx, k);
         atomic_add(gyk, gy, k);
         atomic_add(gzk, gz, k);
         atomic_add(txk, trqx, k);
         atomic_add(tyk, trqy, k);
         atomic_add(tzk, trqz, k);
         if CONSTEXPR (CFLX)
            atomic_add(potk, pot, k);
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

// The pairs of emplarChgpen_cu1 within the cutoff but for the scaled ones, for tilePairs_cu1.
template <class Ver, class ETYP, Chgpen CP, bool CFLX, bool EXPOL, bool LMDA>
struct EmplarChgpenTerm
{
   using Vers = Ver;
   static constexpr bool do_e = Ver::e;
   static constexpr bool do_v = Ver::v;
   static constexpr bool do_g = Ver::g;
   static constexpr bool do_dl1 = Ver::e_dlmda1;
   static constexpr bool THOLE = CP == Chgpen::GORDON2;
   static_assert(not Ver::a, "");
   static_assert(LMDA or not do_dl1, "");
   static constexpr int NQ = 6 + CFLX;
   static constexpr int NB = NQ;

   grad_prec* gx;
   grad_prec* gy;
   grad_prec* gz;
   real* trqx;
   real* trqy;
   real* trqz;
   real* pot;
   const real (*rpole)[10];
   const real* pcore;
   const real* pval;
   const real* palpha;
   const real (*uind)[3];
   real aewald;
   real f;
   const real* chgct;
   const real* dmpct;
   real ctcut;
   real ctoff;
   const real* polarity;
   const real* kpep;
   const real* prepep;
   const real* dmppep;
   const int* lpep;
   ExpolScr scrtyp;
   real excut;
   real exoff;
   const real* pdelta;
   const int* grp;
   RdtMask live;
   GrpScale esc;
   GrpPairScale ps;
   GrpPairScale ctsc;

   struct alignas(16) Atom
   {
      real x, y, z;
      real core, val, alpha, chg, alphact, c, dx, dy, dz, qxx, qxy, qxz, qyy, qyz, qzz, ux, uy, uz;
      union
      {
         real r;
         int i;
      } opt[(2 * THOLE + 2 * LMDA + 4 * EXPOL) > 0 ? (2 * THOLE + 2 * LMDA + 4 * EXPOL) : 1];
   };

   __device__
   void load(int i, int atomi, Atom& restrict a) const
   {
      using d::jpolar;
      using d::pdamp;
      a.core = pcore[i];
      a.val = pval[i];
      a.alpha = palpha[i];
      a.chg = (chgct ? chgct[i] : 0);
      a.alphact = (dmpct ? dmpct[i] : 0);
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
      a.ux = uind[i][0];
      a.uy = uind[i][1];
      a.uz = uind[i][2];
      int iopt = 0;
      if CONSTEXPR (THOLE) {
         a.opt[iopt].r = pdamp[i];
         a.opt[iopt + 1].i = jpolar[i];
         iopt += 2;
      }
      if CONSTEXPR (LMDA) {
         a.opt[iopt].r = (pdelta ? pdelta[i] : 0);
         a.opt[iopt + 1].i = grp[i];
         iopt += 2;
      }
      if CONSTEXPR (EXPOL) {
         a.opt[iopt].r = (polarity[i] != 0 ? kpep[i] / polarity[i] : 0);
         a.opt[iopt + 1].r = prepep[i];
         a.opt[iopt + 2].r = dmppep[i];
         a.opt[iopt + 3].i = lpep[i];
      }
   }

   __device__
   bool pairLive(const Atom& ti, const Atom& tk) const
   {
      int gi = 0, gk = 0;
      int iopt = 0;
      if CONSTEXPR (THOLE) {
         iopt += 2;
      }
      if CONSTEXPR (LMDA) {
         gi = ti.opt[iopt + 1].i;
         gk = tk.opt[iopt + 1].i;
      }
      return not LMDA or grpPairLive(live, gi, gk);
   }

   __device__
   int pair(real r2, real xr, real yr, real zr, const Atom& ti, const Atom& tk, TileEnergy& restrict energy,
      real (&restrict fi)[NQ], real (&restrict fk)[NQ]) const
   {
      using d::njpolar;
      using d::thdval;
      using d::thlval;
      using ebuf_prec = real;
      constexpr real scalea = 1;
      constexpr real scaleb = 1;
      constexpr real scalec = 1;
      real corei = ti.core, vali = ti.val, alphai = ti.alpha, chgi = ti.chg, alphacti = ti.alphact, ci = ti.c,
           dix = ti.dx, diy = ti.dy, diz = ti.dz, qixx = ti.qxx, qixy = ti.qxy, qixz = ti.qxz, qiyy = ti.qyy,
           qiyz = ti.qyz, qizz = ti.qzz, uix = ti.ux, uiy = ti.uy, uiz = ti.uz;
      real corek = tk.core, valk = tk.val, alphak = tk.alpha, chgk = tk.chg, alphactk = tk.alphact, ck = tk.c,
           dkx = tk.dx, dky = tk.dy, dkz = tk.dz, qkxx = tk.qxx, qkxy = tk.qxy, qkxz = tk.qxz, qkyy = tk.qyy,
           qkyz = tk.qyz, qkzz = tk.qzz, ukx = tk.ux, uky = tk.uy, ukz = tk.uz;
      real pdi = 0, dvali = 0, springi = 0, sizi = 0, alphapi = 0, pdk = 0, dvalk = 0, springk = 0, sizk = 0,
           alphapk = 0;
      int jpi = 0, gi = 0, epli = 0, jpk = 0, gk = 0, eplk = 0;
      int iopt = 0;
      if CONSTEXPR (THOLE) {
         pdi = ti.opt[iopt].r;
         pdk = tk.opt[iopt].r;
         jpi = ti.opt[iopt + 1].i;
         jpk = tk.opt[iopt + 1].i;
         iopt += 2;
      }
      if CONSTEXPR (LMDA) {
         dvali = ti.opt[iopt].r;
         dvalk = tk.opt[iopt].r;
         gi = ti.opt[iopt + 1].i;
         gk = tk.opt[iopt + 1].i;
         iopt += 2;
      }
      if CONSTEXPR (EXPOL) {
         springi = ti.opt[iopt].r;
         springk = tk.opt[iopt].r;
         sizi = ti.opt[iopt + 1].r;
         sizk = tk.opt[iopt + 1].r;
         alphapi = ti.opt[iopt + 2].r;
         alphapk = tk.opt[iopt + 2].r;
         epli = ti.opt[iopt + 3].i;
         eplk = tk.opt[iopt + 3].i;
      }
      real gxi = 0, gyi = 0, gzi = 0, txi = 0, tyi = 0, tzi = 0, poti = 0;
      real gxk = 0, gyk = 0, gzk = 0, txk = 0, tyk = 0, tzk = 0, potk = 0;
      real ebuftl = 0;
      real demdltl = 0;

      real e, pota, potb;
      PairMPoleGrad pgrad;
      real si = 1, sk = 1;
      real vi = vali, vk = valk;
      if CONSTEXPR (LMDA) {
         si = esc.s[gi];
         sk = esc.s[gk];
         vi += dvali;
         vk += dvalk;
      }
      PairThole th;
      if CONSTEXPR (THOLE) {
         int j = njpolar * jpi + jpk;
         th = {pdi, pdk, thdval[j], thlval[j]};
      }
      pair_mplar_chgpen<do_e, do_g, ETYP, CP, CFLX, true>(r2, xr, yr, zr, scalea, scaleb, scalec, si * ci, si * dix,
         si * diy, si * diz, si * corei, si * vi, alphai, si * qixx, si * qixy, si * qixz, si * qiyy, si * qiyz,
         si * qizz, uix, uiy, uiz, sk * ck, sk * dkx, sk * dky, sk * dkz, sk * corek, sk * vk, alphak, sk * qkxx,
         sk * qkxy, sk * qkxz, sk * qkyy, sk * qkyz, sk * qkzz, ukx, uky, ukz, f, aewald, e, pota, potb, pgrad, nullptr,
         nullptr, nullptr, nullptr, th);
      if CONSTEXPR (do_dl1) {
         real dl = ps.dl[gi][gk];
         if (dl != 0) {
            real e1, pota1, potb1;
            PairMPoleGrad pgrad1;
            pair_mpole_chgpen<true, false, ETYP, CP, false>(r2, xr, yr, zr, scalea, ci, dix, diy, diz, corei, vi,
               alphai, qixx, qixy, qixz, qiyy, qiyz, qizz, ck, dkx, dky, dkz, corek, vk, alphak, qkxx, qkxy, qkxz, qkyy,
               qkyz, qkzz, f, aewald, e1, pota1, potb1, pgrad1);
            demdltl += floatTo<ebuf_prec>(dl * e1);
         }
      }
      real r = REAL_SQRT(r2);
      if (r2 <= ctoff * ctoff) {
         e_prec ec, dec;
         if CONSTEXPR (THOLE)
            pair_chgtrn_aplus<do_g>(r, ctcut, ctoff, scalea, f, alphacti, chgi, alphactk, chgk, 1, ec, dec);
         else
            pair_chgtrn<do_g>(r, ctcut, ctoff, scalea, f, alphacti, chgi, alphactk, chgk, 1, ec, dec);
         if CONSTEXPR (LMDA) {
            if CONSTEXPR (do_dl1)
               demdltl += floatTo<ebuf_prec>(ctsc.dl[gi][gk] * ec);
            ec *= ctsc.sc[gi][gk];
            dec *= ctsc.sc[gi][gk];
         }
         if CONSTEXPR (do_e)
            e += ec;
         if CONSTEXPR (do_g) {
            dec *= REAL_RECIP(r);
            pgrad.frcx -= dec * xr;
            pgrad.frcy -= dec * yr;
            pgrad.frcz -= dec * zr;
         }
      }
      if CONSTEXPR (do_g and EXPOL) {
         // at least one of the two has a spring
         if (r2 <= exoff * exoff and (epli or eplk)) {
            real frc[3];
            pair_dexpol(scrtyp, r, scaleb, excut, exoff, xr, yr, zr, uix, uiy, uiz, ukx, uky, ukz, springi, sizi,
               alphapi, springk, sizk, alphapk, 0.5f * f, frc);
            pgrad.frcx += frc[0];
            pgrad.frcy += frc[1];
            pgrad.frcz += frc[2];
         }
      }

      if CONSTEXPR (do_e)
         ebuftl += floatTo<ebuf_prec>(e);
      if CONSTEXPR (do_g) {
         gxi += pgrad.frcx;
         gyi += pgrad.frcy;
         gzi += pgrad.frcz;
         gxk -= pgrad.frcx;
         gyk -= pgrad.frcy;
         gzk -= pgrad.frcz;

         txi += pgrad.ttmi[0];
         tyi += pgrad.ttmi[1];
         tzi += pgrad.ttmi[2];
         txk += pgrad.ttmk[0];
         tyk += pgrad.ttmk[1];
         tzk += pgrad.ttmk[2];
      }
      if CONSTEXPR (CFLX) {
         poti += pota;
         potk += potb;
      }

      energy.e = ebuftl;
      energy.dl = demdltl;
      if CONSTEXPR (do_g) {
         fi[0] = gxi, fk[0] = gxk;
         fi[1] = gyi, fk[1] = gyk;
         fi[2] = gzi, fk[2] = gzk;
         fi[3] = txi, fk[3] = txk;
         fi[4] = tyi, fk[4] = tyk;
         fi[5] = tzi, fk[5] = tzk;
         int q = 6;
         if CONSTEXPR (CFLX) {
            fi[q] = poti, fk[q] = potk;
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
      if CONSTEXPR (CFLX) {
         atomic_add(frc[q], pot, i);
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
