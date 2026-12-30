// ck.py Version 3.2.0
template <class Ver, class ETYP, Chgpen CP, bool CFLX, bool PYR, bool TILES>
__global__
void empoleChgpenDlmda_cu1(int n, TINKER_IMAGE_PARAMS, CountBuffer restrict nem, EnergyBuffer restrict em,
   EnergyBuffer restrict demdl, EnergyBuffer restrict d2emdl2, VirialBuffer restrict vem,
   VirialBuffer restrict demvirdl, grad_prec* restrict gx, grad_prec* restrict gy, grad_prec* restrict gz,
   grad_prec* restrict dfmdlx, grad_prec* restrict dfmdly, grad_prec* restrict dfmdlz, real off,
   const unsigned* restrict minfo, int nexclude, const int (*restrict exclude)[2],
   const real (*restrict exclude_scale)[3], const real* restrict x, const real* restrict y, const real* restrict z,
   const Spatial::SortedAtom* restrict sorted, int nakpl, const int* restrict iakpl, int niak, const int* restrict iak,
   const int* restrict lst, const Spatial::Center* restrict akc, real* restrict trqx, real* restrict trqy,
   real* restrict trqz, real* restrict dltrqx, real* restrict dltrqy, real* restrict dltrqz, real* restrict pot,
   real* restrict dlpot, const real (*restrict rpole)[10], const real* restrict pcore, const real* restrict pval,
   const real* restrict pdelta, const real* restrict palpha, const int* restrict grp, real aewald, real f, GrpScale esc,
   GrpPairScale ps, const int* restrict pyrslot, const real (*restrict pyrdm)[MPL_TOTAL], real* restrict pyrdedu,
   real* restrict pyrdldedu)
{
   constexpr bool do_a = Ver::a;
   constexpr bool do_e = Ver::e;
   constexpr bool do_v = Ver::v;
   constexpr bool do_g = Ver::g;
   constexpr bool do_dl1 = Ver::e_dlmda1;
   constexpr bool do_dl2 = Ver::e_dlmda2;
   constexpr bool do_gdl = Ver::g_dlmda;
   constexpr bool do_vdl = Ver::v_dlmda;
   static_assert(not do_vdl or do_gdl, "");
   const int ithread = threadIdx.x + blockIdx.x * blockDim.x;
   const int iwarp = ithread / WARP_SIZE;
   const int nwarp = blockDim.x * gridDim.x / WARP_SIZE;
   const int ilane = threadIdx.x & (WARP_SIZE - 1);

   int nemtl;
   if CONSTEXPR (do_a) {
      nemtl = 0;
   }
   using ebuf_prec = EnergyBufferTraits::type;
   ebuf_prec emtl;
   if CONSTEXPR (do_e) {
      emtl = 0;
   }
   ebuf_prec demdltl;
   if CONSTEXPR (do_e) {
      demdltl = 0;
   }
   ebuf_prec d2emdl2tl;
   if CONSTEXPR (do_e) {
      d2emdl2tl = 0;
   }
   using vbuf_prec = VirialBufferTraits::type;
   vbuf_prec vemtlxx, vemtlyx, vemtlzx, vemtlyy, vemtlzy, vemtlzz;
   if CONSTEXPR (do_v) {
      vemtlxx = 0;
      vemtlyx = 0;
      vemtlzx = 0;
      vemtlyy = 0;
      vemtlzy = 0;
      vemtlzz = 0;
   }
   vbuf_prec demvirdltlxx, demvirdltlyx, demvirdltlzx, demvirdltlyy, demvirdltlzy, demvirdltlzz;
   if CONSTEXPR (do_v) {
      demvirdltlxx = 0;
      demvirdltlyx = 0;
      demvirdltlzx = 0;
      demvirdltlyy = 0;
      demvirdltlzy = 0;
      demvirdltlzz = 0;
   }
   __shared__ real xi[BLOCK_DIM], yi[BLOCK_DIM], zi[BLOCK_DIM], ci[BLOCK_DIM], dix[BLOCK_DIM], diy[BLOCK_DIM],
      diz[BLOCK_DIM], qixx[BLOCK_DIM], qixy[BLOCK_DIM], qixz[BLOCK_DIM], qiyy[BLOCK_DIM], qiyz[BLOCK_DIM],
      qizz[BLOCK_DIM], corei[BLOCK_DIM], alphai[BLOCK_DIM], vali[BLOCK_DIM], dvali[BLOCK_DIM];
   __shared__ int gi[BLOCK_DIM];
   int psi;
   __shared__ real xk[BLOCK_DIM], yk[BLOCK_DIM], zk[BLOCK_DIM], ck[BLOCK_DIM], dkx[BLOCK_DIM], dky[BLOCK_DIM],
      dkz[BLOCK_DIM];
   real qkxx, qkxy, qkxz, qkyy, qkyz, qkzz, corek, alphak, valk, dvalk;
   int gk, psk;
   real gxi, gyi, gzi, txi, tyi, tzi, dltxi, dltyi, dltzi, poti, dlpoti, pdui, pdldui;
   real gxk, gyk, gzk, txk, tyk, tzk, dltxk, dltyk, dltzk, potk, dlpotk, pduk, pdlduk;
   real dgxi, dgyi, dgzi;
   real dgxk, dgyk, dgzk;

   //* /
   for (int ii = ithread; ii < nexclude; ii += blockDim.x * gridDim.x) {
      const int klane = threadIdx.x;
      if CONSTEXPR (do_g) {
         gxi = 0;
         gyi = 0;
         gzi = 0;
         txi = 0;
         tyi = 0;
         tzi = 0;
         if CONSTEXPR (do_gdl) {
            dltxi = 0;
            dltyi = 0;
            dltzi = 0;
         }
         if CONSTEXPR ((CFLX && do_g))
            poti = 0;
         if CONSTEXPR ((CFLX && do_gdl))
            dlpoti = 0;
         if CONSTEXPR (PYR)
            pdui = 0;
         if CONSTEXPR (PYR && do_gdl)
            pdldui = 0;
         gxk = 0;
         gyk = 0;
         gzk = 0;
         txk = 0;
         tyk = 0;
         tzk = 0;
         if CONSTEXPR (do_gdl) {
            dltxk = 0;
            dltyk = 0;
            dltzk = 0;
         }
         if CONSTEXPR ((CFLX && do_g))
            potk = 0;
         if CONSTEXPR ((CFLX && do_gdl))
            dlpotk = 0;
         if CONSTEXPR (PYR)
            pduk = 0;
         if CONSTEXPR (PYR && do_gdl)
            pdlduk = 0;
      }
      if CONSTEXPR (do_gdl) {
         dgxi = 0;
         dgyi = 0;
         dgzi = 0;
         dgxk = 0;
         dgyk = 0;
         dgzk = 0;
      }

      int i = exclude[ii][0];
      int k = exclude[ii][1];
      real scalea = exclude_scale[ii][0];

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
      alphai[klane] = palpha[i];
      vali[klane] = pval[i];
      dvali[klane] = (pdelta ? pdelta[i] : 0);
      gi[klane] = grp[i];
      if CONSTEXPR (PYR)
         psi = pyrslot[i];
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
      alphak = palpha[k];
      valk = pval[k];
      dvalk = (pdelta ? pdelta[k] : 0);
      gk = grp[k];
      if CONSTEXPR (PYR)
         psk = pyrslot[k];

      constexpr bool incl = true;
      constexpr bool tile_local = false;
      real xr = xk[threadIdx.x] - xi[klane];
      real yr = yk[threadIdx.x] - yi[klane];
      real zr = zk[threadIdx.x] - zi[klane];
      real r2 = image2(xr, yr, zr);
      if (r2 <= off * off and incl and (grpPairScaleLive(ps, gi[klane], gk))) {
         real e;
         real pota, potb;
         PairMPoleGrad pgrad;
         zero(pgrad);
         real vi = vali[klane] + dvali[klane];
         real vk = valk + dvalk;
         // derivatives of the unscaled pair energy with the pyramidality of either
         // site, scaled below as the torques
         real pei = 0, pek = 0;
         const real* dmi = PYR ? pyrDmOf(pyrdm, psi) : nullptr;
         const real* dmk = PYR ? pyrDmOf(pyrdm, psk) : nullptr;
         if CONSTEXPR (CP == Chgpen::GORDON1) {
            pair_mpole_chgpen<do_e, do_g, ETYP, CFLX, PYR>(r2, xr, yr, zr, scalea,                       //
               ci[klane], dix[klane], diy[klane], diz[klane], corei[klane], vi, alphai[klane],           //
               qixx[klane], qixy[klane], qixz[klane], qiyy[klane], qiyz[klane], qizz[klane],             //
               ck[threadIdx.x], dkx[threadIdx.x], dky[threadIdx.x], dkz[threadIdx.x], corek, vk, alphak, //
               qkxx, qkxy, qkxz, qkyy, qkyz, qkzz,                                                       //
               f, aewald, e, pota, potb, pgrad, dmi, dmk, &pei, &pek);
         } else if CONSTEXPR (CP == Chgpen::GORDON2) {
            pair_mpole_chgpen_aplus<do_e, do_g, ETYP, CFLX, PYR>(r2, xr, yr, zr, scalea,                 //
               ci[klane], dix[klane], diy[klane], diz[klane], corei[klane], vi, alphai[klane],           //
               qixx[klane], qixy[klane], qixz[klane], qiyy[klane], qiyz[klane], qizz[klane],             //
               ck[threadIdx.x], dkx[threadIdx.x], dky[threadIdx.x], dkz[threadIdx.x], corek, vk, alphak, //
               qkxx, qkxy, qkxz, qkyy, qkyz, qkzz,                                                       //
               f, aewald, e, pota, potb, pgrad, dmi, dmk, &pei, &pek);
         }

         GrpPairLmda w = grpPairLmda(ps, gi[klane], gk);
         if (grpPairLmdaActive<do_dl2>(w)) {
            pair_grpscale_dl<(do_e and do_dl1), (do_e and do_dl2)>(w, e, demdltl, d2emdl2tl);
            if CONSTEXPR (do_g) {
               if CONSTEXPR (do_gdl) {
                  dgxi += w.dl * pgrad.frcx;
                  dgyi += w.dl * pgrad.frcy;
                  dgzi += w.dl * pgrad.frcz;
                  dgxk -= w.dl * pgrad.frcx;
                  dgyk -= w.dl * pgrad.frcy;
                  dgzk -= w.dl * pgrad.frcz;
                  dltxi += w.dl * pgrad.ttmi[0];
                  dltyi += w.dl * pgrad.ttmi[1];
                  dltzi += w.dl * pgrad.ttmi[2];
                  dltxk += w.dl * pgrad.ttmk[0];
                  dltyk += w.dl * pgrad.ttmk[1];
                  dltzk += w.dl * pgrad.ttmk[2];
                  if CONSTEXPR (PYR) {
                     pdldui += w.dl * pei;
                     pdlduk += w.dl * pek;
                  }
               }
            }
         }
         if CONSTEXPR (do_e) {
            e *= w.sc;
            emtl += floatTo<ebuf_prec>(e);
            if CONSTEXPR (do_a) {
               if (scalea != 0 and e != 0)
                  nemtl += 1;
            }
         }
         if CONSTEXPR (do_g) {
            gxi += w.sc * pgrad.frcx;
            gyi += w.sc * pgrad.frcy;
            gzi += w.sc * pgrad.frcz;
            gxk -= w.sc * pgrad.frcx;
            gyk -= w.sc * pgrad.frcy;
            gzk -= w.sc * pgrad.frcz;

            txi += w.sc * pgrad.ttmi[0];
            tyi += w.sc * pgrad.ttmi[1];
            tzi += w.sc * pgrad.ttmi[2];
            txk += w.sc * pgrad.ttmk[0];
            tyk += w.sc * pgrad.ttmk[1];
            tzk += w.sc * pgrad.ttmk[2];
            if CONSTEXPR (PYR) {
               pdui += w.sc * pei;
               pduk += w.sc * pek;
            }
         }
         if CONSTEXPR (do_v and not tile_local) {
            real vxx = -xr * pgrad.frcx;
            real vyx = -0.5f * (yr * pgrad.frcx + xr * pgrad.frcy);
            real vzx = -0.5f * (zr * pgrad.frcx + xr * pgrad.frcz);
            real vyy = -yr * pgrad.frcy;
            real vzy = -0.5f * (zr * pgrad.frcy + yr * pgrad.frcz);
            real vzz = -zr * pgrad.frcz;
            vemtlxx += floatTo<vbuf_prec>(w.sc * vxx);
            vemtlyx += floatTo<vbuf_prec>(w.sc * vyx);
            vemtlzx += floatTo<vbuf_prec>(w.sc * vzx);
            vemtlyy += floatTo<vbuf_prec>(w.sc * vyy);
            vemtlzy += floatTo<vbuf_prec>(w.sc * vzy);
            vemtlzz += floatTo<vbuf_prec>(w.sc * vzz);
            if CONSTEXPR (do_vdl) {
               demvirdltlxx += floatTo<vbuf_prec>(w.dl * vxx);
               demvirdltlyx += floatTo<vbuf_prec>(w.dl * vyx);
               demvirdltlzx += floatTo<vbuf_prec>(w.dl * vzx);
               demvirdltlyy += floatTo<vbuf_prec>(w.dl * vyy);
               demvirdltlzy += floatTo<vbuf_prec>(w.dl * vzy);
               demvirdltlzz += floatTo<vbuf_prec>(w.dl * vzz);
            }
         }
         // the potential of the scaled multipoles at each site, and of their
         // lambda derivative
         if CONSTEXPR (CFLX and do_g) {
            // the site scales weight the flux potentials of the pair
            poti += esc.s[gk] * pota;
            potk += esc.s[gi[klane]] * potb;
            if CONSTEXPR (do_gdl) {
               dlpoti += esc.ds[gk] * pota;
               dlpotk += esc.ds[gi[klane]] * potb;
            }
         }
      } // end if (include)

      if CONSTEXPR (do_g) {
         atomic_add(gxi, gx, i);
         atomic_add(gyi, gy, i);
         atomic_add(gzi, gz, i);
         atomic_add(txi, trqx, i);
         atomic_add(tyi, trqy, i);
         atomic_add(tzi, trqz, i);
         if CONSTEXPR (do_gdl) {
            atomic_add(dltxi, dltrqx, i);
            atomic_add(dltyi, dltrqy, i);
            atomic_add(dltzi, dltrqz, i);
         }
         if CONSTEXPR ((CFLX && do_g))
            atomic_add(poti, pot, i);
         if CONSTEXPR ((CFLX && do_gdl))
            atomic_add(dlpoti, dlpot, i);
         if CONSTEXPR (PYR)
            if (pdui != 0)
               atomic_add(pdui, pyrdedu, i);
         if CONSTEXPR (PYR && do_gdl)
            if (pdldui != 0)
               atomic_add(pdldui, pyrdldedu, i);
         atomic_add(gxk, gx, k);
         atomic_add(gyk, gy, k);
         atomic_add(gzk, gz, k);
         atomic_add(txk, trqx, k);
         atomic_add(tyk, trqy, k);
         atomic_add(tzk, trqz, k);
         if CONSTEXPR (do_gdl) {
            atomic_add(dltxk, dltrqx, k);
            atomic_add(dltyk, dltrqy, k);
            atomic_add(dltzk, dltrqz, k);
         }
         if CONSTEXPR ((CFLX && do_g))
            atomic_add(potk, pot, k);
         if CONSTEXPR ((CFLX && do_gdl))
            atomic_add(dlpotk, dlpot, k);
         if CONSTEXPR (PYR)
            if (pduk != 0)
               atomic_add(pduk, pyrdedu, k);
         if CONSTEXPR (PYR && do_gdl)
            if (pdlduk != 0)
               atomic_add(pdlduk, pyrdldedu, k);
      }
      if CONSTEXPR (do_gdl) {
         atomic_add(dgxi, dfmdlx, i);
         atomic_add(dgyi, dfmdly, i);
         atomic_add(dgzi, dfmdlz, i);
         atomic_add(dgxk, dfmdlx, k);
         atomic_add(dgyk, dfmdly, k);
         atomic_add(dgzk, dfmdlz, k);
      }
   }
   // */

   for (int iw = iwarp; TILES and iw < nakpl; iw += nwarp) {
      if CONSTEXPR (do_g) {
         gxi = 0;
         gyi = 0;
         gzi = 0;
         txi = 0;
         tyi = 0;
         tzi = 0;
         if CONSTEXPR (do_gdl) {
            dltxi = 0;
            dltyi = 0;
            dltzi = 0;
         }
         if CONSTEXPR ((CFLX && do_g))
            poti = 0;
         if CONSTEXPR ((CFLX && do_gdl))
            dlpoti = 0;
         if CONSTEXPR (PYR)
            pdui = 0;
         if CONSTEXPR (PYR && do_gdl)
            pdldui = 0;
         gxk = 0;
         gyk = 0;
         gzk = 0;
         txk = 0;
         tyk = 0;
         tzk = 0;
         if CONSTEXPR (do_gdl) {
            dltxk = 0;
            dltyk = 0;
            dltzk = 0;
         }
         if CONSTEXPR ((CFLX && do_g))
            potk = 0;
         if CONSTEXPR ((CFLX && do_gdl))
            dlpotk = 0;
         if CONSTEXPR (PYR)
            pduk = 0;
         if CONSTEXPR (PYR && do_gdl)
            pdlduk = 0;
      }
      if CONSTEXPR (do_gdl) {
         dgxi = 0;
         dgyi = 0;
         dgzi = 0;
         dgxk = 0;
         dgyk = 0;
         dgzk = 0;
      }

      int tri, tx, ty;
      tri = iakpl[iw];
      tri_to_xy(tri, tx, ty);

      int iid = ty * WARP_SIZE + ilane;
      int atomi = min(iid, n - 1);
      int i = sorted[atomi].unsorted;
      int kid = tx * WARP_SIZE + ilane;
      int atomk = min(kid, n - 1);
      int k = sorted[atomk].unsorted;
      xi[threadIdx.x] = sorted[atomi].x;
      yi[threadIdx.x] = sorted[atomi].y;
      zi[threadIdx.x] = sorted[atomi].z;
      ci[threadIdx.x] = rpole[i][MPL_PME_0];
      dix[threadIdx.x] = rpole[i][MPL_PME_X];
      diy[threadIdx.x] = rpole[i][MPL_PME_Y];
      diz[threadIdx.x] = rpole[i][MPL_PME_Z];
      qixx[threadIdx.x] = rpole[i][MPL_PME_XX];
      qixy[threadIdx.x] = rpole[i][MPL_PME_XY];
      qixz[threadIdx.x] = rpole[i][MPL_PME_XZ];
      qiyy[threadIdx.x] = rpole[i][MPL_PME_YY];
      qiyz[threadIdx.x] = rpole[i][MPL_PME_YZ];
      qizz[threadIdx.x] = rpole[i][MPL_PME_ZZ];
      corei[threadIdx.x] = pcore[i];
      alphai[threadIdx.x] = palpha[i];
      vali[threadIdx.x] = pval[i];
      dvali[threadIdx.x] = (pdelta ? pdelta[i] : 0);
      gi[threadIdx.x] = grp[i];
      if CONSTEXPR (PYR)
         psi = pyrslot[i];
      xk[threadIdx.x] = sorted[atomk].x;
      yk[threadIdx.x] = sorted[atomk].y;
      zk[threadIdx.x] = sorted[atomk].z;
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
      alphak = palpha[k];
      valk = pval[k];
      dvalk = (pdelta ? pdelta[k] : 0);
      gk = grp[k];
      if CONSTEXPR (PYR)
         psk = pyrslot[k];
      __syncwarp();

      unsigned int minfo0 = minfo[iw * WARP_SIZE + ilane];
      real xc = akc[ty].x;
      real yc = akc[ty].y;
      real zc = akc[ty].z;
      const bool ilocal = akc[ty].w != 0;
      if (ilocal) {
         real xr, yr, zr;
         xr = xi[threadIdx.x] - xc;
         yr = yi[threadIdx.x] - yc;
         zr = zi[threadIdx.x] - zc;
         image2(xr, yr, zr);
         xi[threadIdx.x] = xr;
         yi[threadIdx.x] = yr;
         zi[threadIdx.x] = zr;
         xr = xk[threadIdx.x] - xc;
         yr = yk[threadIdx.x] - yc;
         zr = zk[threadIdx.x] - zc;
         image2(xr, yr, zr);
         xk[threadIdx.x] = xr;
         yk[threadIdx.x] = yr;
         zk[threadIdx.x] = zr;
         __syncwarp();
         for (int j = 0; j < WARP_SIZE; ++j) {
            int srclane = (ilane + j) & (WARP_SIZE - 1);
            int klane = srclane + threadIdx.x - ilane;
            bool incl = iid < kid and kid < n;
            int srcmask = 1 << srclane;
            incl = incl and (minfo0 & srcmask) == 0;
            real scalea = 1;
            constexpr bool tile_local = true;
            real xr = xk[threadIdx.x] - xi[klane];
            real yr = yk[threadIdx.x] - yi[klane];
            real zr = zk[threadIdx.x] - zi[klane];
            real r2 = (xr * xr + yr * yr + zr * zr);
            if (r2 <= off * off and incl and (grpPairScaleLive(ps, gi[klane], gk))) {
               real e;
               real pota, potb;
               PairMPoleGrad pgrad;
               zero(pgrad);
               real vi = vali[klane] + dvali[klane];
               real vk = valk + dvalk;
               // derivatives of the unscaled pair energy with the pyramidality of either
               // site, scaled below as the torques
               real pei = 0, pek = 0;
               const real* dmi = PYR ? pyrDmOf(pyrdm, psi) : nullptr;
               const real* dmk = PYR ? pyrDmOf(pyrdm, psk) : nullptr;
               if CONSTEXPR (CP == Chgpen::GORDON1) {
                  pair_mpole_chgpen<do_e, do_g, ETYP, CFLX, PYR>(r2, xr, yr, zr, scalea,                       //
                     ci[klane], dix[klane], diy[klane], diz[klane], corei[klane], vi, alphai[klane],           //
                     qixx[klane], qixy[klane], qixz[klane], qiyy[klane], qiyz[klane], qizz[klane],             //
                     ck[threadIdx.x], dkx[threadIdx.x], dky[threadIdx.x], dkz[threadIdx.x], corek, vk, alphak, //
                     qkxx, qkxy, qkxz, qkyy, qkyz, qkzz,                                                       //
                     f, aewald, e, pota, potb, pgrad, dmi, dmk, &pei, &pek);
               } else if CONSTEXPR (CP == Chgpen::GORDON2) {
                  pair_mpole_chgpen_aplus<do_e, do_g, ETYP, CFLX, PYR>(r2, xr, yr, zr, scalea,                 //
                     ci[klane], dix[klane], diy[klane], diz[klane], corei[klane], vi, alphai[klane],           //
                     qixx[klane], qixy[klane], qixz[klane], qiyy[klane], qiyz[klane], qizz[klane],             //
                     ck[threadIdx.x], dkx[threadIdx.x], dky[threadIdx.x], dkz[threadIdx.x], corek, vk, alphak, //
                     qkxx, qkxy, qkxz, qkyy, qkyz, qkzz,                                                       //
                     f, aewald, e, pota, potb, pgrad, dmi, dmk, &pei, &pek);
               }

               GrpPairLmda w = grpPairLmda(ps, gi[klane], gk);
               if (grpPairLmdaActive<do_dl2>(w)) {
                  pair_grpscale_dl<(do_e and do_dl1), (do_e and do_dl2)>(w, e, demdltl, d2emdl2tl);
                  if CONSTEXPR (do_g) {
                     if CONSTEXPR (do_gdl) {
                        dgxi += w.dl * pgrad.frcx;
                        dgyi += w.dl * pgrad.frcy;
                        dgzi += w.dl * pgrad.frcz;
                        dgxk -= w.dl * pgrad.frcx;
                        dgyk -= w.dl * pgrad.frcy;
                        dgzk -= w.dl * pgrad.frcz;
                        dltxi += w.dl * pgrad.ttmi[0];
                        dltyi += w.dl * pgrad.ttmi[1];
                        dltzi += w.dl * pgrad.ttmi[2];
                        dltxk += w.dl * pgrad.ttmk[0];
                        dltyk += w.dl * pgrad.ttmk[1];
                        dltzk += w.dl * pgrad.ttmk[2];
                        if CONSTEXPR (PYR) {
                           pdldui += w.dl * pei;
                           pdlduk += w.dl * pek;
                        }
                     }
                  }
               }
               if CONSTEXPR (do_e) {
                  e *= w.sc;
                  emtl += floatTo<ebuf_prec>(e);
                  if CONSTEXPR (do_a) {
                     if (scalea != 0 and e != 0)
                        nemtl += 1;
                  }
               }
               if CONSTEXPR (do_g) {
                  gxi += w.sc * pgrad.frcx;
                  gyi += w.sc * pgrad.frcy;
                  gzi += w.sc * pgrad.frcz;
                  gxk -= w.sc * pgrad.frcx;
                  gyk -= w.sc * pgrad.frcy;
                  gzk -= w.sc * pgrad.frcz;

                  txi += w.sc * pgrad.ttmi[0];
                  tyi += w.sc * pgrad.ttmi[1];
                  tzi += w.sc * pgrad.ttmi[2];
                  txk += w.sc * pgrad.ttmk[0];
                  tyk += w.sc * pgrad.ttmk[1];
                  tzk += w.sc * pgrad.ttmk[2];
                  if CONSTEXPR (PYR) {
                     pdui += w.sc * pei;
                     pduk += w.sc * pek;
                  }
               }
               if CONSTEXPR (do_v and not tile_local) {
                  real vxx = -xr * pgrad.frcx;
                  real vyx = -0.5f * (yr * pgrad.frcx + xr * pgrad.frcy);
                  real vzx = -0.5f * (zr * pgrad.frcx + xr * pgrad.frcz);
                  real vyy = -yr * pgrad.frcy;
                  real vzy = -0.5f * (zr * pgrad.frcy + yr * pgrad.frcz);
                  real vzz = -zr * pgrad.frcz;
                  vemtlxx += floatTo<vbuf_prec>(w.sc * vxx);
                  vemtlyx += floatTo<vbuf_prec>(w.sc * vyx);
                  vemtlzx += floatTo<vbuf_prec>(w.sc * vzx);
                  vemtlyy += floatTo<vbuf_prec>(w.sc * vyy);
                  vemtlzy += floatTo<vbuf_prec>(w.sc * vzy);
                  vemtlzz += floatTo<vbuf_prec>(w.sc * vzz);
                  if CONSTEXPR (do_vdl) {
                     demvirdltlxx += floatTo<vbuf_prec>(w.dl * vxx);
                     demvirdltlyx += floatTo<vbuf_prec>(w.dl * vyx);
                     demvirdltlzx += floatTo<vbuf_prec>(w.dl * vzx);
                     demvirdltlyy += floatTo<vbuf_prec>(w.dl * vyy);
                     demvirdltlzy += floatTo<vbuf_prec>(w.dl * vzy);
                     demvirdltlzz += floatTo<vbuf_prec>(w.dl * vzz);
                  }
               }
               // the potential of the scaled multipoles at each site, and of their
               // lambda derivative
               if CONSTEXPR (CFLX and do_g) {
                  // the site scales weight the flux potentials of the pair
                  poti += esc.s[gk] * pota;
                  potk += esc.s[gi[klane]] * potb;
                  if CONSTEXPR (do_gdl) {
                     dlpoti += esc.ds[gk] * pota;
                     dlpotk += esc.ds[gi[klane]] * potb;
                  }
               }
            } // end if (include)

            iid = __shfl_sync(ALL_LANES, iid, ilane + 1);
            if CONSTEXPR (PYR)
               psi = __shfl_sync(ALL_LANES, psi, ilane + 1);
            if CONSTEXPR (do_g) {
               gxi = __shfl_sync(ALL_LANES, gxi, ilane + 1);
               gyi = __shfl_sync(ALL_LANES, gyi, ilane + 1);
               gzi = __shfl_sync(ALL_LANES, gzi, ilane + 1);
               txi = __shfl_sync(ALL_LANES, txi, ilane + 1);
               tyi = __shfl_sync(ALL_LANES, tyi, ilane + 1);
               tzi = __shfl_sync(ALL_LANES, tzi, ilane + 1);
               if CONSTEXPR (do_gdl) {
                  dltxi = __shfl_sync(ALL_LANES, dltxi, ilane + 1);
                  dltyi = __shfl_sync(ALL_LANES, dltyi, ilane + 1);
                  dltzi = __shfl_sync(ALL_LANES, dltzi, ilane + 1);
               }
               if CONSTEXPR ((CFLX && do_g))
                  poti = __shfl_sync(ALL_LANES, poti, ilane + 1);
               if CONSTEXPR ((CFLX && do_gdl))
                  dlpoti = __shfl_sync(ALL_LANES, dlpoti, ilane + 1);
               if CONSTEXPR (PYR)
                  pdui = __shfl_sync(ALL_LANES, pdui, ilane + 1);
               if CONSTEXPR (PYR && do_gdl)
                  pdldui = __shfl_sync(ALL_LANES, pdldui, ilane + 1);
            }
            if CONSTEXPR (do_gdl) {
               dgxi = __shfl_sync(ALL_LANES, dgxi, ilane + 1);
               dgyi = __shfl_sync(ALL_LANES, dgyi, ilane + 1);
               dgzi = __shfl_sync(ALL_LANES, dgzi, ilane + 1);
            }
         }

         if CONSTEXPR (do_v) {
            vemtlxx += floatTo<vbuf_prec>(xi[threadIdx.x] * gxi + xk[threadIdx.x] * gxk);
            vemtlyx += floatTo<vbuf_prec>(0.5f
               * (yi[threadIdx.x] * gxi + yk[threadIdx.x] * gxk + xi[threadIdx.x] * gyi + xk[threadIdx.x] * gyk));
            vemtlzx += floatTo<vbuf_prec>(0.5f
               * (zi[threadIdx.x] * gxi + zk[threadIdx.x] * gxk + xi[threadIdx.x] * gzi + xk[threadIdx.x] * gzk));
            vemtlyy += floatTo<vbuf_prec>(yi[threadIdx.x] * gyi + yk[threadIdx.x] * gyk);
            vemtlzy += floatTo<vbuf_prec>(0.5f
               * (zi[threadIdx.x] * gyi + zk[threadIdx.x] * gyk + yi[threadIdx.x] * gzi + yk[threadIdx.x] * gzk));
            vemtlzz += floatTo<vbuf_prec>(zi[threadIdx.x] * gzi + zk[threadIdx.x] * gzk);
         }
         if CONSTEXPR (do_vdl) {
            demvirdltlxx += floatTo<vbuf_prec>(xi[threadIdx.x] * dgxi + xk[threadIdx.x] * dgxk);
            demvirdltlyx += floatTo<vbuf_prec>(0.5f
               * (yi[threadIdx.x] * dgxi + yk[threadIdx.x] * dgxk + xi[threadIdx.x] * dgyi + xk[threadIdx.x] * dgyk));
            demvirdltlzx += floatTo<vbuf_prec>(0.5f
               * (zi[threadIdx.x] * dgxi + zk[threadIdx.x] * dgxk + xi[threadIdx.x] * dgzi + xk[threadIdx.x] * dgzk));
            demvirdltlyy += floatTo<vbuf_prec>(yi[threadIdx.x] * dgyi + yk[threadIdx.x] * dgyk);
            demvirdltlzy += floatTo<vbuf_prec>(0.5f
               * (zi[threadIdx.x] * dgyi + zk[threadIdx.x] * dgyk + yi[threadIdx.x] * dgzi + yk[threadIdx.x] * dgzk));
            demvirdltlzz += floatTo<vbuf_prec>(zi[threadIdx.x] * dgzi + zk[threadIdx.x] * dgzk);
         }
      } else {
         for (int j = 0; j < WARP_SIZE; ++j) {
            int srclane = (ilane + j) & (WARP_SIZE - 1);
            int klane = srclane + threadIdx.x - ilane;
            bool incl = iid < kid and kid < n;
            int srcmask = 1 << srclane;
            incl = incl and (minfo0 & srcmask) == 0;
            real scalea = 1;
            constexpr bool tile_local = false;
            real xr = xk[threadIdx.x] - xi[klane];
            real yr = yk[threadIdx.x] - yi[klane];
            real zr = zk[threadIdx.x] - zi[klane];
            real r2 = image2(xr, yr, zr);
            if (r2 <= off * off and incl and (grpPairScaleLive(ps, gi[klane], gk))) {
               real e;
               real pota, potb;
               PairMPoleGrad pgrad;
               zero(pgrad);
               real vi = vali[klane] + dvali[klane];
               real vk = valk + dvalk;
               // derivatives of the unscaled pair energy with the pyramidality of either
               // site, scaled below as the torques
               real pei = 0, pek = 0;
               const real* dmi = PYR ? pyrDmOf(pyrdm, psi) : nullptr;
               const real* dmk = PYR ? pyrDmOf(pyrdm, psk) : nullptr;
               if CONSTEXPR (CP == Chgpen::GORDON1) {
                  pair_mpole_chgpen<do_e, do_g, ETYP, CFLX, PYR>(r2, xr, yr, zr, scalea,                       //
                     ci[klane], dix[klane], diy[klane], diz[klane], corei[klane], vi, alphai[klane],           //
                     qixx[klane], qixy[klane], qixz[klane], qiyy[klane], qiyz[klane], qizz[klane],             //
                     ck[threadIdx.x], dkx[threadIdx.x], dky[threadIdx.x], dkz[threadIdx.x], corek, vk, alphak, //
                     qkxx, qkxy, qkxz, qkyy, qkyz, qkzz,                                                       //
                     f, aewald, e, pota, potb, pgrad, dmi, dmk, &pei, &pek);
               } else if CONSTEXPR (CP == Chgpen::GORDON2) {
                  pair_mpole_chgpen_aplus<do_e, do_g, ETYP, CFLX, PYR>(r2, xr, yr, zr, scalea,                 //
                     ci[klane], dix[klane], diy[klane], diz[klane], corei[klane], vi, alphai[klane],           //
                     qixx[klane], qixy[klane], qixz[klane], qiyy[klane], qiyz[klane], qizz[klane],             //
                     ck[threadIdx.x], dkx[threadIdx.x], dky[threadIdx.x], dkz[threadIdx.x], corek, vk, alphak, //
                     qkxx, qkxy, qkxz, qkyy, qkyz, qkzz,                                                       //
                     f, aewald, e, pota, potb, pgrad, dmi, dmk, &pei, &pek);
               }

               GrpPairLmda w = grpPairLmda(ps, gi[klane], gk);
               if (grpPairLmdaActive<do_dl2>(w)) {
                  pair_grpscale_dl<(do_e and do_dl1), (do_e and do_dl2)>(w, e, demdltl, d2emdl2tl);
                  if CONSTEXPR (do_g) {
                     if CONSTEXPR (do_gdl) {
                        dgxi += w.dl * pgrad.frcx;
                        dgyi += w.dl * pgrad.frcy;
                        dgzi += w.dl * pgrad.frcz;
                        dgxk -= w.dl * pgrad.frcx;
                        dgyk -= w.dl * pgrad.frcy;
                        dgzk -= w.dl * pgrad.frcz;
                        dltxi += w.dl * pgrad.ttmi[0];
                        dltyi += w.dl * pgrad.ttmi[1];
                        dltzi += w.dl * pgrad.ttmi[2];
                        dltxk += w.dl * pgrad.ttmk[0];
                        dltyk += w.dl * pgrad.ttmk[1];
                        dltzk += w.dl * pgrad.ttmk[2];
                        if CONSTEXPR (PYR) {
                           pdldui += w.dl * pei;
                           pdlduk += w.dl * pek;
                        }
                     }
                  }
               }
               if CONSTEXPR (do_e) {
                  e *= w.sc;
                  emtl += floatTo<ebuf_prec>(e);
                  if CONSTEXPR (do_a) {
                     if (scalea != 0 and e != 0)
                        nemtl += 1;
                  }
               }
               if CONSTEXPR (do_g) {
                  gxi += w.sc * pgrad.frcx;
                  gyi += w.sc * pgrad.frcy;
                  gzi += w.sc * pgrad.frcz;
                  gxk -= w.sc * pgrad.frcx;
                  gyk -= w.sc * pgrad.frcy;
                  gzk -= w.sc * pgrad.frcz;

                  txi += w.sc * pgrad.ttmi[0];
                  tyi += w.sc * pgrad.ttmi[1];
                  tzi += w.sc * pgrad.ttmi[2];
                  txk += w.sc * pgrad.ttmk[0];
                  tyk += w.sc * pgrad.ttmk[1];
                  tzk += w.sc * pgrad.ttmk[2];
                  if CONSTEXPR (PYR) {
                     pdui += w.sc * pei;
                     pduk += w.sc * pek;
                  }
               }
               if CONSTEXPR (do_v and not tile_local) {
                  real vxx = -xr * pgrad.frcx;
                  real vyx = -0.5f * (yr * pgrad.frcx + xr * pgrad.frcy);
                  real vzx = -0.5f * (zr * pgrad.frcx + xr * pgrad.frcz);
                  real vyy = -yr * pgrad.frcy;
                  real vzy = -0.5f * (zr * pgrad.frcy + yr * pgrad.frcz);
                  real vzz = -zr * pgrad.frcz;
                  vemtlxx += floatTo<vbuf_prec>(w.sc * vxx);
                  vemtlyx += floatTo<vbuf_prec>(w.sc * vyx);
                  vemtlzx += floatTo<vbuf_prec>(w.sc * vzx);
                  vemtlyy += floatTo<vbuf_prec>(w.sc * vyy);
                  vemtlzy += floatTo<vbuf_prec>(w.sc * vzy);
                  vemtlzz += floatTo<vbuf_prec>(w.sc * vzz);
                  if CONSTEXPR (do_vdl) {
                     demvirdltlxx += floatTo<vbuf_prec>(w.dl * vxx);
                     demvirdltlyx += floatTo<vbuf_prec>(w.dl * vyx);
                     demvirdltlzx += floatTo<vbuf_prec>(w.dl * vzx);
                     demvirdltlyy += floatTo<vbuf_prec>(w.dl * vyy);
                     demvirdltlzy += floatTo<vbuf_prec>(w.dl * vzy);
                     demvirdltlzz += floatTo<vbuf_prec>(w.dl * vzz);
                  }
               }
               // the potential of the scaled multipoles at each site, and of their
               // lambda derivative
               if CONSTEXPR (CFLX and do_g) {
                  // the site scales weight the flux potentials of the pair
                  poti += esc.s[gk] * pota;
                  potk += esc.s[gi[klane]] * potb;
                  if CONSTEXPR (do_gdl) {
                     dlpoti += esc.ds[gk] * pota;
                     dlpotk += esc.ds[gi[klane]] * potb;
                  }
               }
            } // end if (include)

            iid = __shfl_sync(ALL_LANES, iid, ilane + 1);
            if CONSTEXPR (PYR)
               psi = __shfl_sync(ALL_LANES, psi, ilane + 1);
            if CONSTEXPR (do_g) {
               gxi = __shfl_sync(ALL_LANES, gxi, ilane + 1);
               gyi = __shfl_sync(ALL_LANES, gyi, ilane + 1);
               gzi = __shfl_sync(ALL_LANES, gzi, ilane + 1);
               txi = __shfl_sync(ALL_LANES, txi, ilane + 1);
               tyi = __shfl_sync(ALL_LANES, tyi, ilane + 1);
               tzi = __shfl_sync(ALL_LANES, tzi, ilane + 1);
               if CONSTEXPR (do_gdl) {
                  dltxi = __shfl_sync(ALL_LANES, dltxi, ilane + 1);
                  dltyi = __shfl_sync(ALL_LANES, dltyi, ilane + 1);
                  dltzi = __shfl_sync(ALL_LANES, dltzi, ilane + 1);
               }
               if CONSTEXPR ((CFLX && do_g))
                  poti = __shfl_sync(ALL_LANES, poti, ilane + 1);
               if CONSTEXPR ((CFLX && do_gdl))
                  dlpoti = __shfl_sync(ALL_LANES, dlpoti, ilane + 1);
               if CONSTEXPR (PYR)
                  pdui = __shfl_sync(ALL_LANES, pdui, ilane + 1);
               if CONSTEXPR (PYR && do_gdl)
                  pdldui = __shfl_sync(ALL_LANES, pdldui, ilane + 1);
            }
            if CONSTEXPR (do_gdl) {
               dgxi = __shfl_sync(ALL_LANES, dgxi, ilane + 1);
               dgyi = __shfl_sync(ALL_LANES, dgyi, ilane + 1);
               dgzi = __shfl_sync(ALL_LANES, dgzi, ilane + 1);
            }
         }
      }
      if CONSTEXPR (do_g) {
         atomic_add(gxi, gx, i);
         atomic_add(gyi, gy, i);
         atomic_add(gzi, gz, i);
         atomic_add(txi, trqx, i);
         atomic_add(tyi, trqy, i);
         atomic_add(tzi, trqz, i);
         if CONSTEXPR (do_gdl) {
            atomic_add(dltxi, dltrqx, i);
            atomic_add(dltyi, dltrqy, i);
            atomic_add(dltzi, dltrqz, i);
         }
         if CONSTEXPR ((CFLX && do_g))
            atomic_add(poti, pot, i);
         if CONSTEXPR ((CFLX && do_gdl))
            atomic_add(dlpoti, dlpot, i);
         if CONSTEXPR (PYR)
            if (pdui != 0)
               atomic_add(pdui, pyrdedu, i);
         if CONSTEXPR (PYR && do_gdl)
            if (pdldui != 0)
               atomic_add(pdldui, pyrdldedu, i);
         atomic_add(gxk, gx, k);
         atomic_add(gyk, gy, k);
         atomic_add(gzk, gz, k);
         atomic_add(txk, trqx, k);
         atomic_add(tyk, trqy, k);
         atomic_add(tzk, trqz, k);
         if CONSTEXPR (do_gdl) {
            atomic_add(dltxk, dltrqx, k);
            atomic_add(dltyk, dltrqy, k);
            atomic_add(dltzk, dltrqz, k);
         }
         if CONSTEXPR ((CFLX && do_g))
            atomic_add(potk, pot, k);
         if CONSTEXPR ((CFLX && do_gdl))
            atomic_add(dlpotk, dlpot, k);
         if CONSTEXPR (PYR)
            if (pduk != 0)
               atomic_add(pduk, pyrdedu, k);
         if CONSTEXPR (PYR && do_gdl)
            if (pdlduk != 0)
               atomic_add(pdlduk, pyrdldedu, k);
      }
      if CONSTEXPR (do_gdl) {
         atomic_add(dgxi, dfmdlx, i);
         atomic_add(dgyi, dfmdly, i);
         atomic_add(dgzi, dfmdlz, i);
         atomic_add(dgxk, dfmdlx, k);
         atomic_add(dgyk, dfmdly, k);
         atomic_add(dgzk, dfmdlz, k);
      }
      __syncwarp();
   }

   for (int iw = iwarp; TILES and iw < niak; iw += nwarp) {
      if CONSTEXPR (do_g) {
         gxi = 0;
         gyi = 0;
         gzi = 0;
         txi = 0;
         tyi = 0;
         tzi = 0;
         if CONSTEXPR (do_gdl) {
            dltxi = 0;
            dltyi = 0;
            dltzi = 0;
         }
         if CONSTEXPR ((CFLX && do_g))
            poti = 0;
         if CONSTEXPR ((CFLX && do_gdl))
            dlpoti = 0;
         if CONSTEXPR (PYR)
            pdui = 0;
         if CONSTEXPR (PYR && do_gdl)
            pdldui = 0;
         gxk = 0;
         gyk = 0;
         gzk = 0;
         txk = 0;
         tyk = 0;
         tzk = 0;
         if CONSTEXPR (do_gdl) {
            dltxk = 0;
            dltyk = 0;
            dltzk = 0;
         }
         if CONSTEXPR ((CFLX && do_g))
            potk = 0;
         if CONSTEXPR ((CFLX && do_gdl))
            dlpotk = 0;
         if CONSTEXPR (PYR)
            pduk = 0;
         if CONSTEXPR (PYR && do_gdl)
            pdlduk = 0;
      }
      if CONSTEXPR (do_gdl) {
         dgxi = 0;
         dgyi = 0;
         dgzi = 0;
         dgxk = 0;
         dgyk = 0;
         dgzk = 0;
      }

      int ty = iak[iw];
      int atomi = ty * WARP_SIZE + ilane;
      int i = sorted[atomi].unsorted;
      int atomk = lst[iw * WARP_SIZE + ilane];
      int k = sorted[atomk].unsorted;
      xi[threadIdx.x] = sorted[atomi].x;
      yi[threadIdx.x] = sorted[atomi].y;
      zi[threadIdx.x] = sorted[atomi].z;
      ci[threadIdx.x] = rpole[i][MPL_PME_0];
      dix[threadIdx.x] = rpole[i][MPL_PME_X];
      diy[threadIdx.x] = rpole[i][MPL_PME_Y];
      diz[threadIdx.x] = rpole[i][MPL_PME_Z];
      qixx[threadIdx.x] = rpole[i][MPL_PME_XX];
      qixy[threadIdx.x] = rpole[i][MPL_PME_XY];
      qixz[threadIdx.x] = rpole[i][MPL_PME_XZ];
      qiyy[threadIdx.x] = rpole[i][MPL_PME_YY];
      qiyz[threadIdx.x] = rpole[i][MPL_PME_YZ];
      qizz[threadIdx.x] = rpole[i][MPL_PME_ZZ];
      corei[threadIdx.x] = pcore[i];
      alphai[threadIdx.x] = palpha[i];
      vali[threadIdx.x] = pval[i];
      dvali[threadIdx.x] = (pdelta ? pdelta[i] : 0);
      gi[threadIdx.x] = grp[i];
      if CONSTEXPR (PYR)
         psi = pyrslot[i];
      xk[threadIdx.x] = sorted[atomk].x;
      yk[threadIdx.x] = sorted[atomk].y;
      zk[threadIdx.x] = sorted[atomk].z;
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
      alphak = palpha[k];
      valk = pval[k];
      dvalk = (pdelta ? pdelta[k] : 0);
      gk = grp[k];
      if CONSTEXPR (PYR)
         psk = pyrslot[k];
      __syncwarp();

      real xc = akc[ty].x;
      real yc = akc[ty].y;
      real zc = akc[ty].z;
      const bool ilocal = akc[ty].w != 0;
      if (ilocal) {
         real xr, yr, zr;
         xr = xi[threadIdx.x] - xc;
         yr = yi[threadIdx.x] - yc;
         zr = zi[threadIdx.x] - zc;
         image2(xr, yr, zr);
         xi[threadIdx.x] = xr;
         yi[threadIdx.x] = yr;
         zi[threadIdx.x] = zr;
         xr = xk[threadIdx.x] - xc;
         yr = yk[threadIdx.x] - yc;
         zr = zk[threadIdx.x] - zc;
         image2(xr, yr, zr);
         xk[threadIdx.x] = xr;
         yk[threadIdx.x] = yr;
         zk[threadIdx.x] = zr;
         __syncwarp();
         for (int j = 0; j < WARP_SIZE; ++j) {
            int srclane = (ilane + j) & (WARP_SIZE - 1);
            int klane = srclane + threadIdx.x - ilane;
            bool incl = atomk > 0;
            real scalea = 1;
            constexpr bool tile_local = true;
            real xr = xk[threadIdx.x] - xi[klane];
            real yr = yk[threadIdx.x] - yi[klane];
            real zr = zk[threadIdx.x] - zi[klane];
            real r2 = (xr * xr + yr * yr + zr * zr);
            if (r2 <= off * off and incl and (grpPairScaleLive(ps, gi[klane], gk))) {
               real e;
               real pota, potb;
               PairMPoleGrad pgrad;
               zero(pgrad);
               real vi = vali[klane] + dvali[klane];
               real vk = valk + dvalk;
               // derivatives of the unscaled pair energy with the pyramidality of either
               // site, scaled below as the torques
               real pei = 0, pek = 0;
               const real* dmi = PYR ? pyrDmOf(pyrdm, psi) : nullptr;
               const real* dmk = PYR ? pyrDmOf(pyrdm, psk) : nullptr;
               if CONSTEXPR (CP == Chgpen::GORDON1) {
                  pair_mpole_chgpen<do_e, do_g, ETYP, CFLX, PYR>(r2, xr, yr, zr, scalea,                       //
                     ci[klane], dix[klane], diy[klane], diz[klane], corei[klane], vi, alphai[klane],           //
                     qixx[klane], qixy[klane], qixz[klane], qiyy[klane], qiyz[klane], qizz[klane],             //
                     ck[threadIdx.x], dkx[threadIdx.x], dky[threadIdx.x], dkz[threadIdx.x], corek, vk, alphak, //
                     qkxx, qkxy, qkxz, qkyy, qkyz, qkzz,                                                       //
                     f, aewald, e, pota, potb, pgrad, dmi, dmk, &pei, &pek);
               } else if CONSTEXPR (CP == Chgpen::GORDON2) {
                  pair_mpole_chgpen_aplus<do_e, do_g, ETYP, CFLX, PYR>(r2, xr, yr, zr, scalea,                 //
                     ci[klane], dix[klane], diy[klane], diz[klane], corei[klane], vi, alphai[klane],           //
                     qixx[klane], qixy[klane], qixz[klane], qiyy[klane], qiyz[klane], qizz[klane],             //
                     ck[threadIdx.x], dkx[threadIdx.x], dky[threadIdx.x], dkz[threadIdx.x], corek, vk, alphak, //
                     qkxx, qkxy, qkxz, qkyy, qkyz, qkzz,                                                       //
                     f, aewald, e, pota, potb, pgrad, dmi, dmk, &pei, &pek);
               }

               GrpPairLmda w = grpPairLmda(ps, gi[klane], gk);
               if (grpPairLmdaActive<do_dl2>(w)) {
                  pair_grpscale_dl<(do_e and do_dl1), (do_e and do_dl2)>(w, e, demdltl, d2emdl2tl);
                  if CONSTEXPR (do_g) {
                     if CONSTEXPR (do_gdl) {
                        dgxi += w.dl * pgrad.frcx;
                        dgyi += w.dl * pgrad.frcy;
                        dgzi += w.dl * pgrad.frcz;
                        dgxk -= w.dl * pgrad.frcx;
                        dgyk -= w.dl * pgrad.frcy;
                        dgzk -= w.dl * pgrad.frcz;
                        dltxi += w.dl * pgrad.ttmi[0];
                        dltyi += w.dl * pgrad.ttmi[1];
                        dltzi += w.dl * pgrad.ttmi[2];
                        dltxk += w.dl * pgrad.ttmk[0];
                        dltyk += w.dl * pgrad.ttmk[1];
                        dltzk += w.dl * pgrad.ttmk[2];
                        if CONSTEXPR (PYR) {
                           pdldui += w.dl * pei;
                           pdlduk += w.dl * pek;
                        }
                     }
                  }
               }
               if CONSTEXPR (do_e) {
                  e *= w.sc;
                  emtl += floatTo<ebuf_prec>(e);
                  if CONSTEXPR (do_a) {
                     if (scalea != 0 and e != 0)
                        nemtl += 1;
                  }
               }
               if CONSTEXPR (do_g) {
                  gxi += w.sc * pgrad.frcx;
                  gyi += w.sc * pgrad.frcy;
                  gzi += w.sc * pgrad.frcz;
                  gxk -= w.sc * pgrad.frcx;
                  gyk -= w.sc * pgrad.frcy;
                  gzk -= w.sc * pgrad.frcz;

                  txi += w.sc * pgrad.ttmi[0];
                  tyi += w.sc * pgrad.ttmi[1];
                  tzi += w.sc * pgrad.ttmi[2];
                  txk += w.sc * pgrad.ttmk[0];
                  tyk += w.sc * pgrad.ttmk[1];
                  tzk += w.sc * pgrad.ttmk[2];
                  if CONSTEXPR (PYR) {
                     pdui += w.sc * pei;
                     pduk += w.sc * pek;
                  }
               }
               if CONSTEXPR (do_v and not tile_local) {
                  real vxx = -xr * pgrad.frcx;
                  real vyx = -0.5f * (yr * pgrad.frcx + xr * pgrad.frcy);
                  real vzx = -0.5f * (zr * pgrad.frcx + xr * pgrad.frcz);
                  real vyy = -yr * pgrad.frcy;
                  real vzy = -0.5f * (zr * pgrad.frcy + yr * pgrad.frcz);
                  real vzz = -zr * pgrad.frcz;
                  vemtlxx += floatTo<vbuf_prec>(w.sc * vxx);
                  vemtlyx += floatTo<vbuf_prec>(w.sc * vyx);
                  vemtlzx += floatTo<vbuf_prec>(w.sc * vzx);
                  vemtlyy += floatTo<vbuf_prec>(w.sc * vyy);
                  vemtlzy += floatTo<vbuf_prec>(w.sc * vzy);
                  vemtlzz += floatTo<vbuf_prec>(w.sc * vzz);
                  if CONSTEXPR (do_vdl) {
                     demvirdltlxx += floatTo<vbuf_prec>(w.dl * vxx);
                     demvirdltlyx += floatTo<vbuf_prec>(w.dl * vyx);
                     demvirdltlzx += floatTo<vbuf_prec>(w.dl * vzx);
                     demvirdltlyy += floatTo<vbuf_prec>(w.dl * vyy);
                     demvirdltlzy += floatTo<vbuf_prec>(w.dl * vzy);
                     demvirdltlzz += floatTo<vbuf_prec>(w.dl * vzz);
                  }
               }
               // the potential of the scaled multipoles at each site, and of their
               // lambda derivative
               if CONSTEXPR (CFLX and do_g) {
                  // the site scales weight the flux potentials of the pair
                  poti += esc.s[gk] * pota;
                  potk += esc.s[gi[klane]] * potb;
                  if CONSTEXPR (do_gdl) {
                     dlpoti += esc.ds[gk] * pota;
                     dlpotk += esc.ds[gi[klane]] * potb;
                  }
               }
            } // end if (include)

            if CONSTEXPR (PYR)
               psi = __shfl_sync(ALL_LANES, psi, ilane + 1);
            if CONSTEXPR (do_g) {
               gxi = __shfl_sync(ALL_LANES, gxi, ilane + 1);
               gyi = __shfl_sync(ALL_LANES, gyi, ilane + 1);
               gzi = __shfl_sync(ALL_LANES, gzi, ilane + 1);
               txi = __shfl_sync(ALL_LANES, txi, ilane + 1);
               tyi = __shfl_sync(ALL_LANES, tyi, ilane + 1);
               tzi = __shfl_sync(ALL_LANES, tzi, ilane + 1);
               if CONSTEXPR (do_gdl) {
                  dltxi = __shfl_sync(ALL_LANES, dltxi, ilane + 1);
                  dltyi = __shfl_sync(ALL_LANES, dltyi, ilane + 1);
                  dltzi = __shfl_sync(ALL_LANES, dltzi, ilane + 1);
               }
               if CONSTEXPR ((CFLX && do_g))
                  poti = __shfl_sync(ALL_LANES, poti, ilane + 1);
               if CONSTEXPR ((CFLX && do_gdl))
                  dlpoti = __shfl_sync(ALL_LANES, dlpoti, ilane + 1);
               if CONSTEXPR (PYR)
                  pdui = __shfl_sync(ALL_LANES, pdui, ilane + 1);
               if CONSTEXPR (PYR && do_gdl)
                  pdldui = __shfl_sync(ALL_LANES, pdldui, ilane + 1);
            }
            if CONSTEXPR (do_gdl) {
               dgxi = __shfl_sync(ALL_LANES, dgxi, ilane + 1);
               dgyi = __shfl_sync(ALL_LANES, dgyi, ilane + 1);
               dgzi = __shfl_sync(ALL_LANES, dgzi, ilane + 1);
            }
         }

         if CONSTEXPR (do_v) {
            vemtlxx += floatTo<vbuf_prec>(xi[threadIdx.x] * gxi + xk[threadIdx.x] * gxk);
            vemtlyx += floatTo<vbuf_prec>(0.5f
               * (yi[threadIdx.x] * gxi + yk[threadIdx.x] * gxk + xi[threadIdx.x] * gyi + xk[threadIdx.x] * gyk));
            vemtlzx += floatTo<vbuf_prec>(0.5f
               * (zi[threadIdx.x] * gxi + zk[threadIdx.x] * gxk + xi[threadIdx.x] * gzi + xk[threadIdx.x] * gzk));
            vemtlyy += floatTo<vbuf_prec>(yi[threadIdx.x] * gyi + yk[threadIdx.x] * gyk);
            vemtlzy += floatTo<vbuf_prec>(0.5f
               * (zi[threadIdx.x] * gyi + zk[threadIdx.x] * gyk + yi[threadIdx.x] * gzi + yk[threadIdx.x] * gzk));
            vemtlzz += floatTo<vbuf_prec>(zi[threadIdx.x] * gzi + zk[threadIdx.x] * gzk);
         }
         if CONSTEXPR (do_vdl) {
            demvirdltlxx += floatTo<vbuf_prec>(xi[threadIdx.x] * dgxi + xk[threadIdx.x] * dgxk);
            demvirdltlyx += floatTo<vbuf_prec>(0.5f
               * (yi[threadIdx.x] * dgxi + yk[threadIdx.x] * dgxk + xi[threadIdx.x] * dgyi + xk[threadIdx.x] * dgyk));
            demvirdltlzx += floatTo<vbuf_prec>(0.5f
               * (zi[threadIdx.x] * dgxi + zk[threadIdx.x] * dgxk + xi[threadIdx.x] * dgzi + xk[threadIdx.x] * dgzk));
            demvirdltlyy += floatTo<vbuf_prec>(yi[threadIdx.x] * dgyi + yk[threadIdx.x] * dgyk);
            demvirdltlzy += floatTo<vbuf_prec>(0.5f
               * (zi[threadIdx.x] * dgyi + zk[threadIdx.x] * dgyk + yi[threadIdx.x] * dgzi + yk[threadIdx.x] * dgzk));
            demvirdltlzz += floatTo<vbuf_prec>(zi[threadIdx.x] * dgzi + zk[threadIdx.x] * dgzk);
         }
      } else {
         for (int j = 0; j < WARP_SIZE; ++j) {
            int srclane = (ilane + j) & (WARP_SIZE - 1);
            int klane = srclane + threadIdx.x - ilane;
            bool incl = atomk > 0;
            real scalea = 1;
            constexpr bool tile_local = false;
            real xr = xk[threadIdx.x] - xi[klane];
            real yr = yk[threadIdx.x] - yi[klane];
            real zr = zk[threadIdx.x] - zi[klane];
            real r2 = image2(xr, yr, zr);
            if (r2 <= off * off and incl and (grpPairScaleLive(ps, gi[klane], gk))) {
               real e;
               real pota, potb;
               PairMPoleGrad pgrad;
               zero(pgrad);
               real vi = vali[klane] + dvali[klane];
               real vk = valk + dvalk;
               // derivatives of the unscaled pair energy with the pyramidality of either
               // site, scaled below as the torques
               real pei = 0, pek = 0;
               const real* dmi = PYR ? pyrDmOf(pyrdm, psi) : nullptr;
               const real* dmk = PYR ? pyrDmOf(pyrdm, psk) : nullptr;
               if CONSTEXPR (CP == Chgpen::GORDON1) {
                  pair_mpole_chgpen<do_e, do_g, ETYP, CFLX, PYR>(r2, xr, yr, zr, scalea,                       //
                     ci[klane], dix[klane], diy[klane], diz[klane], corei[klane], vi, alphai[klane],           //
                     qixx[klane], qixy[klane], qixz[klane], qiyy[klane], qiyz[klane], qizz[klane],             //
                     ck[threadIdx.x], dkx[threadIdx.x], dky[threadIdx.x], dkz[threadIdx.x], corek, vk, alphak, //
                     qkxx, qkxy, qkxz, qkyy, qkyz, qkzz,                                                       //
                     f, aewald, e, pota, potb, pgrad, dmi, dmk, &pei, &pek);
               } else if CONSTEXPR (CP == Chgpen::GORDON2) {
                  pair_mpole_chgpen_aplus<do_e, do_g, ETYP, CFLX, PYR>(r2, xr, yr, zr, scalea,                 //
                     ci[klane], dix[klane], diy[klane], diz[klane], corei[klane], vi, alphai[klane],           //
                     qixx[klane], qixy[klane], qixz[klane], qiyy[klane], qiyz[klane], qizz[klane],             //
                     ck[threadIdx.x], dkx[threadIdx.x], dky[threadIdx.x], dkz[threadIdx.x], corek, vk, alphak, //
                     qkxx, qkxy, qkxz, qkyy, qkyz, qkzz,                                                       //
                     f, aewald, e, pota, potb, pgrad, dmi, dmk, &pei, &pek);
               }

               GrpPairLmda w = grpPairLmda(ps, gi[klane], gk);
               if (grpPairLmdaActive<do_dl2>(w)) {
                  pair_grpscale_dl<(do_e and do_dl1), (do_e and do_dl2)>(w, e, demdltl, d2emdl2tl);
                  if CONSTEXPR (do_g) {
                     if CONSTEXPR (do_gdl) {
                        dgxi += w.dl * pgrad.frcx;
                        dgyi += w.dl * pgrad.frcy;
                        dgzi += w.dl * pgrad.frcz;
                        dgxk -= w.dl * pgrad.frcx;
                        dgyk -= w.dl * pgrad.frcy;
                        dgzk -= w.dl * pgrad.frcz;
                        dltxi += w.dl * pgrad.ttmi[0];
                        dltyi += w.dl * pgrad.ttmi[1];
                        dltzi += w.dl * pgrad.ttmi[2];
                        dltxk += w.dl * pgrad.ttmk[0];
                        dltyk += w.dl * pgrad.ttmk[1];
                        dltzk += w.dl * pgrad.ttmk[2];
                        if CONSTEXPR (PYR) {
                           pdldui += w.dl * pei;
                           pdlduk += w.dl * pek;
                        }
                     }
                  }
               }
               if CONSTEXPR (do_e) {
                  e *= w.sc;
                  emtl += floatTo<ebuf_prec>(e);
                  if CONSTEXPR (do_a) {
                     if (scalea != 0 and e != 0)
                        nemtl += 1;
                  }
               }
               if CONSTEXPR (do_g) {
                  gxi += w.sc * pgrad.frcx;
                  gyi += w.sc * pgrad.frcy;
                  gzi += w.sc * pgrad.frcz;
                  gxk -= w.sc * pgrad.frcx;
                  gyk -= w.sc * pgrad.frcy;
                  gzk -= w.sc * pgrad.frcz;

                  txi += w.sc * pgrad.ttmi[0];
                  tyi += w.sc * pgrad.ttmi[1];
                  tzi += w.sc * pgrad.ttmi[2];
                  txk += w.sc * pgrad.ttmk[0];
                  tyk += w.sc * pgrad.ttmk[1];
                  tzk += w.sc * pgrad.ttmk[2];
                  if CONSTEXPR (PYR) {
                     pdui += w.sc * pei;
                     pduk += w.sc * pek;
                  }
               }
               if CONSTEXPR (do_v and not tile_local) {
                  real vxx = -xr * pgrad.frcx;
                  real vyx = -0.5f * (yr * pgrad.frcx + xr * pgrad.frcy);
                  real vzx = -0.5f * (zr * pgrad.frcx + xr * pgrad.frcz);
                  real vyy = -yr * pgrad.frcy;
                  real vzy = -0.5f * (zr * pgrad.frcy + yr * pgrad.frcz);
                  real vzz = -zr * pgrad.frcz;
                  vemtlxx += floatTo<vbuf_prec>(w.sc * vxx);
                  vemtlyx += floatTo<vbuf_prec>(w.sc * vyx);
                  vemtlzx += floatTo<vbuf_prec>(w.sc * vzx);
                  vemtlyy += floatTo<vbuf_prec>(w.sc * vyy);
                  vemtlzy += floatTo<vbuf_prec>(w.sc * vzy);
                  vemtlzz += floatTo<vbuf_prec>(w.sc * vzz);
                  if CONSTEXPR (do_vdl) {
                     demvirdltlxx += floatTo<vbuf_prec>(w.dl * vxx);
                     demvirdltlyx += floatTo<vbuf_prec>(w.dl * vyx);
                     demvirdltlzx += floatTo<vbuf_prec>(w.dl * vzx);
                     demvirdltlyy += floatTo<vbuf_prec>(w.dl * vyy);
                     demvirdltlzy += floatTo<vbuf_prec>(w.dl * vzy);
                     demvirdltlzz += floatTo<vbuf_prec>(w.dl * vzz);
                  }
               }
               // the potential of the scaled multipoles at each site, and of their
               // lambda derivative
               if CONSTEXPR (CFLX and do_g) {
                  // the site scales weight the flux potentials of the pair
                  poti += esc.s[gk] * pota;
                  potk += esc.s[gi[klane]] * potb;
                  if CONSTEXPR (do_gdl) {
                     dlpoti += esc.ds[gk] * pota;
                     dlpotk += esc.ds[gi[klane]] * potb;
                  }
               }
            } // end if (include)

            if CONSTEXPR (PYR)
               psi = __shfl_sync(ALL_LANES, psi, ilane + 1);
            if CONSTEXPR (do_g) {
               gxi = __shfl_sync(ALL_LANES, gxi, ilane + 1);
               gyi = __shfl_sync(ALL_LANES, gyi, ilane + 1);
               gzi = __shfl_sync(ALL_LANES, gzi, ilane + 1);
               txi = __shfl_sync(ALL_LANES, txi, ilane + 1);
               tyi = __shfl_sync(ALL_LANES, tyi, ilane + 1);
               tzi = __shfl_sync(ALL_LANES, tzi, ilane + 1);
               if CONSTEXPR (do_gdl) {
                  dltxi = __shfl_sync(ALL_LANES, dltxi, ilane + 1);
                  dltyi = __shfl_sync(ALL_LANES, dltyi, ilane + 1);
                  dltzi = __shfl_sync(ALL_LANES, dltzi, ilane + 1);
               }
               if CONSTEXPR ((CFLX && do_g))
                  poti = __shfl_sync(ALL_LANES, poti, ilane + 1);
               if CONSTEXPR ((CFLX && do_gdl))
                  dlpoti = __shfl_sync(ALL_LANES, dlpoti, ilane + 1);
               if CONSTEXPR (PYR)
                  pdui = __shfl_sync(ALL_LANES, pdui, ilane + 1);
               if CONSTEXPR (PYR && do_gdl)
                  pdldui = __shfl_sync(ALL_LANES, pdldui, ilane + 1);
            }
            if CONSTEXPR (do_gdl) {
               dgxi = __shfl_sync(ALL_LANES, dgxi, ilane + 1);
               dgyi = __shfl_sync(ALL_LANES, dgyi, ilane + 1);
               dgzi = __shfl_sync(ALL_LANES, dgzi, ilane + 1);
            }
         }
      }
      if CONSTEXPR (do_g) {
         atomic_add(gxi, gx, i);
         atomic_add(gyi, gy, i);
         atomic_add(gzi, gz, i);
         atomic_add(txi, trqx, i);
         atomic_add(tyi, trqy, i);
         atomic_add(tzi, trqz, i);
         if CONSTEXPR (do_gdl) {
            atomic_add(dltxi, dltrqx, i);
            atomic_add(dltyi, dltrqy, i);
            atomic_add(dltzi, dltrqz, i);
         }
         if CONSTEXPR ((CFLX && do_g))
            atomic_add(poti, pot, i);
         if CONSTEXPR ((CFLX && do_gdl))
            atomic_add(dlpoti, dlpot, i);
         if CONSTEXPR (PYR)
            if (pdui != 0)
               atomic_add(pdui, pyrdedu, i);
         if CONSTEXPR (PYR && do_gdl)
            if (pdldui != 0)
               atomic_add(pdldui, pyrdldedu, i);
         atomic_add(gxk, gx, k);
         atomic_add(gyk, gy, k);
         atomic_add(gzk, gz, k);
         atomic_add(txk, trqx, k);
         atomic_add(tyk, trqy, k);
         atomic_add(tzk, trqz, k);
         if CONSTEXPR (do_gdl) {
            atomic_add(dltxk, dltrqx, k);
            atomic_add(dltyk, dltrqy, k);
            atomic_add(dltzk, dltrqz, k);
         }
         if CONSTEXPR ((CFLX && do_g))
            atomic_add(potk, pot, k);
         if CONSTEXPR ((CFLX && do_gdl))
            atomic_add(dlpotk, dlpot, k);
         if CONSTEXPR (PYR)
            if (pduk != 0)
               atomic_add(pduk, pyrdedu, k);
         if CONSTEXPR (PYR && do_gdl)
            if (pdlduk != 0)
               atomic_add(pdlduk, pyrdldedu, k);
      }
      if CONSTEXPR (do_gdl) {
         atomic_add(dgxi, dfmdlx, i);
         atomic_add(dgyi, dfmdly, i);
         atomic_add(dgzi, dfmdlz, i);
         atomic_add(dgxk, dfmdlx, k);
         atomic_add(dgyk, dfmdly, k);
         atomic_add(dgzk, dfmdlz, k);
      }
      __syncwarp();
   }

   if CONSTEXPR (do_a) {
      atomic_add(nemtl, nem, ithread);
   }
   if CONSTEXPR (do_e) {
      atomic_add(emtl, em, ithread);
   }
   if CONSTEXPR (do_dl1) {
      atomic_add(demdltl, demdl, ithread);
   }
   if CONSTEXPR (do_dl2) {
      atomic_add(d2emdl2tl, d2emdl2, ithread);
   }
   if CONSTEXPR (do_v) {
      atomic_add(vemtlxx, vemtlyx, vemtlzx, vemtlyy, vemtlzy, vemtlzz, vem, ithread);
   }
   if CONSTEXPR (do_vdl) {
      atomic_add(demvirdltlxx, demvirdltlyx, demvirdltlzx, demvirdltlyy, demvirdltlzy, demvirdltlzz, demvirdl, ithread);
   }
}

// The pairs of empoleChgpenDlmda_cu1 within the cutoff but for the scaled ones, for tilePairs_cu1.
template <class Ver, class ETYP, Chgpen CP, bool CFLX, bool PYR>
struct EmpoleChgpenDlmdaTerm
{
   using Vers = Ver;
   static constexpr bool do_a = Ver::a;
   static constexpr bool do_e = Ver::e;
   static constexpr bool do_v = Ver::v;
   static constexpr bool do_g = Ver::g;
   static constexpr bool do_dl1 = Ver::e_dlmda1;
   static constexpr bool do_dl2 = Ver::e_dlmda2;
   static constexpr bool do_gdl = Ver::g_dlmda;
   static constexpr bool do_vdl = Ver::v_dlmda;
   static_assert(not do_vdl or do_gdl, "");
   static constexpr int NQ = 6 + (CFLX && do_g) + 3 * do_gdl + (CFLX && do_gdl) + PYR + (PYR && do_gdl) + 3 * do_gdl;
   static constexpr int NB = 6 + (CFLX && do_g);

   grad_prec* gx;
   grad_prec* gy;
   grad_prec* gz;
   grad_prec* dfmdlx;
   grad_prec* dfmdly;
   grad_prec* dfmdlz;
   real* trqx;
   real* trqy;
   real* trqz;
   real* dltrqx;
   real* dltrqy;
   real* dltrqz;
   real* pot;
   real* dlpot;
   const real (*rpole)[10];
   const real* pcore;
   const real* pval;
   const real* pdelta;
   const real* palpha;
   const int* grp;
   real aewald;
   real f;
   GrpScale esc;
   GrpPairScale ps;
   const int* pyrslot;
   const real (*pyrdm)[MPL_TOTAL];
   real* pyrdedu;
   real* pyrdldedu;

   struct alignas(16) Atom
   {
      real x, y, z;
      real core, alpha, val, dval;
      int g;
      real c, dx, dy, dz, qxx, qxy, qxz, qyy, qyz, qzz;
      int ps;
   };

   __device__
   void load(int i, int atomi, Atom& restrict a) const
   {
      a.core = pcore[i];
      a.alpha = palpha[i];
      a.val = pval[i];
      a.dval = (pdelta ? pdelta[i] : 0);
      a.g = grp[i];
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
      if CONSTEXPR (PYR)
         a.ps = pyrslot[i];
   }

   __device__
   bool pairLive(const Atom& ti, const Atom& tk) const
   {
      int gi = ti.g;
      int gk = tk.g;
      return grpPairScaleLive(ps, gi, gk);
   }

   __device__
   int pair(real r2, real xr, real yr, real zr, const Atom& ti, const Atom& tk, TileEnergy& restrict energy,
      real (&restrict fi)[NQ], real (&restrict fk)[NQ]) const
   {
      using ebuf_prec = real;
      constexpr real scalea = 1;
      real corei = ti.core, alphai = ti.alpha, vali = ti.val, dvali = ti.dval;
      int gi = ti.g;
      real ci = ti.c, dix = ti.dx, diy = ti.dy, diz = ti.dz, qixx = ti.qxx, qixy = ti.qxy, qixz = ti.qxz, qiyy = ti.qyy,
           qiyz = ti.qyz, qizz = ti.qzz;
      int psi = ti.ps;
      real corek = tk.core, alphak = tk.alpha, valk = tk.val, dvalk = tk.dval;
      int gk = tk.g;
      real ck = tk.c, dkx = tk.dx, dky = tk.dy, dkz = tk.dz, qkxx = tk.qxx, qkxy = tk.qxy, qkxz = tk.qxz, qkyy = tk.qyy,
           qkyz = tk.qyz, qkzz = tk.qzz;
      int psk = tk.ps;
      real gxi = 0, gyi = 0, gzi = 0, txi = 0, tyi = 0, tzi = 0, dltxi = 0, dltyi = 0, dltzi = 0, poti = 0, dlpoti = 0,
           pdui = 0, pdldui = 0;
      real gxk = 0, gyk = 0, gzk = 0, txk = 0, tyk = 0, tzk = 0, dltxk = 0, dltyk = 0, dltzk = 0, potk = 0, dlpotk = 0,
           pduk = 0, pdlduk = 0;
      real dgxi = 0, dgyi = 0, dgzi = 0;
      real dgxk = 0, dgyk = 0, dgzk = 0;
      int nemtl = 0;
      real emtl = 0;
      real demdltl = 0;
      real d2emdl2tl = 0;

      real e;
      real pota, potb;
      PairMPoleGrad pgrad;
      zero(pgrad);
      real vi = vali + dvali;
      real vk = valk + dvalk;
      // derivatives of the unscaled pair energy with the pyramidality of either
      // site, scaled below as the torques
      real pei = 0, pek = 0;
      const real* dmi = PYR ? pyrDmOf(pyrdm, psi) : nullptr;
      const real* dmk = PYR ? pyrDmOf(pyrdm, psk) : nullptr;
      if CONSTEXPR (CP == Chgpen::GORDON1) {
         pair_mpole_chgpen<do_e, do_g, ETYP, CFLX, PYR>(r2, xr, yr, zr, scalea, //
            ci, dix, diy, diz, corei, vi, alphai,                               //
            qixx, qixy, qixz, qiyy, qiyz, qizz,                                 //
            ck, dkx, dky, dkz, corek, vk, alphak,                               //
            qkxx, qkxy, qkxz, qkyy, qkyz, qkzz,                                 //
            f, aewald, e, pota, potb, pgrad, dmi, dmk, &pei, &pek);
      } else if CONSTEXPR (CP == Chgpen::GORDON2) {
         pair_mpole_chgpen_aplus<do_e, do_g, ETYP, CFLX, PYR>(r2, xr, yr, zr, scalea, //
            ci, dix, diy, diz, corei, vi, alphai,                                     //
            qixx, qixy, qixz, qiyy, qiyz, qizz,                                       //
            ck, dkx, dky, dkz, corek, vk, alphak,                                     //
            qkxx, qkxy, qkxz, qkyy, qkyz, qkzz,                                       //
            f, aewald, e, pota, potb, pgrad, dmi, dmk, &pei, &pek);
      }

      GrpPairLmda w = grpPairLmda(ps, gi, gk);
      if (grpPairLmdaActive<do_dl2>(w)) {
         pair_grpscale_dl<(do_e and do_dl1), (do_e and do_dl2)>(w, e, demdltl, d2emdl2tl);
         if CONSTEXPR (do_g) {
            if CONSTEXPR (do_gdl) {
               dgxi += w.dl * pgrad.frcx;
               dgyi += w.dl * pgrad.frcy;
               dgzi += w.dl * pgrad.frcz;
               dgxk -= w.dl * pgrad.frcx;
               dgyk -= w.dl * pgrad.frcy;
               dgzk -= w.dl * pgrad.frcz;
               dltxi += w.dl * pgrad.ttmi[0];
               dltyi += w.dl * pgrad.ttmi[1];
               dltzi += w.dl * pgrad.ttmi[2];
               dltxk += w.dl * pgrad.ttmk[0];
               dltyk += w.dl * pgrad.ttmk[1];
               dltzk += w.dl * pgrad.ttmk[2];
               if CONSTEXPR (PYR) {
                  pdldui += w.dl * pei;
                  pdlduk += w.dl * pek;
               }
            }
         }
      }
      if CONSTEXPR (do_e) {
         e *= w.sc;
         emtl += floatTo<ebuf_prec>(e);
         if CONSTEXPR (do_a) {
            if (scalea != 0 and e != 0)
               nemtl += 1;
         }
      }
      if CONSTEXPR (do_g) {
         gxi += w.sc * pgrad.frcx;
         gyi += w.sc * pgrad.frcy;
         gzi += w.sc * pgrad.frcz;
         gxk -= w.sc * pgrad.frcx;
         gyk -= w.sc * pgrad.frcy;
         gzk -= w.sc * pgrad.frcz;

         txi += w.sc * pgrad.ttmi[0];
         tyi += w.sc * pgrad.ttmi[1];
         tzi += w.sc * pgrad.ttmi[2];
         txk += w.sc * pgrad.ttmk[0];
         tyk += w.sc * pgrad.ttmk[1];
         tzk += w.sc * pgrad.ttmk[2];
         if CONSTEXPR (PYR) {
            pdui += w.sc * pei;
            pduk += w.sc * pek;
         }
      }
      // the potential of the scaled multipoles at each site, and of their
      // lambda derivative
      if CONSTEXPR (CFLX and do_g) {
         // the site scales weight the flux potentials of the pair
         poti += esc.s[gk] * pota;
         potk += esc.s[gi] * potb;
         if CONSTEXPR (do_gdl) {
            dlpoti += esc.ds[gk] * pota;
            dlpotk += esc.ds[gi] * potb;
         }
      }

      energy.e = emtl;
      energy.dl = demdltl;
      energy.d2l = d2emdl2tl;
      if CONSTEXPR (do_g) {
         fi[0] = gxi, fk[0] = gxk;
         fi[1] = gyi, fk[1] = gyk;
         fi[2] = gzi, fk[2] = gzk;
         fi[3] = txi, fk[3] = txk;
         fi[4] = tyi, fk[4] = tyk;
         fi[5] = tzi, fk[5] = tzk;
         int q = 6;
         if CONSTEXPR (CFLX && do_g) {
            fi[q] = poti, fk[q] = potk;
            q += 1;
         }
         if CONSTEXPR (do_gdl) {
            fi[q] = dltxi, fk[q] = dltxk;
            fi[q + 1] = dltyi, fk[q + 1] = dltyk;
            fi[q + 2] = dltzi, fk[q + 2] = dltzk;
            q += 3;
         }
         if CONSTEXPR (CFLX && do_gdl) {
            fi[q] = dlpoti, fk[q] = dlpotk;
            q += 1;
         }
         if CONSTEXPR (PYR) {
            fi[q] = pdui, fk[q] = pduk;
            q += 1;
         }
         if CONSTEXPR (PYR && do_gdl) {
            fi[q] = pdldui, fk[q] = pdlduk;
            q += 1;
         }
         if CONSTEXPR (do_gdl) {
            fi[q] = dgxi, fk[q] = dgxk;
            fi[q + 1] = dgyi, fk[q + 1] = dgyk;
            fi[q + 2] = dgzi, fk[q + 2] = dgzk;
         }
      }
      return nemtl;
   }

   __device__
   static constexpr real scale(int q)
   {
      return q < 3                                                                        ? TILE_SCALE_GRADIENT
         : q < 6                                                                          ? TILE_SCALE_TORQUE
         : q < 6 + (CFLX && do_g)                                                         ? TILE_SCALE_POTENTIAL
         : q < 6 + (CFLX && do_g) + 3 * do_gdl                                            ? TILE_SCALE_TORQUE
         : q < 6 + (CFLX && do_g) + 3 * do_gdl + (CFLX && do_gdl) + PYR + (PYR && do_gdl) ? TILE_SCALE_POTENTIAL
                                                                                          : TILE_SCALE_GRADIENT;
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
      if CONSTEXPR (CFLX && do_g) {
         atomic_add(frc[q], pot, i);
         q += 1;
      }
      bool any = false;
      for (int j = NB; j < NQ; ++j)
         any = any or frc[j] != 0;
      if (not any)
         return;
      if CONSTEXPR (do_gdl) {
         atomic_add(frc[q], dltrqx, i);
         atomic_add(frc[q + 1], dltrqy, i);
         atomic_add(frc[q + 2], dltrqz, i);
         q += 3;
      }
      if CONSTEXPR (CFLX && do_gdl) {
         atomic_add(frc[q], dlpot, i);
         q += 1;
      }
      if CONSTEXPR (PYR) {
         atomic_add(frc[q], pyrdedu, i);
         q += 1;
      }
      if CONSTEXPR (PYR && do_gdl) {
         atomic_add(frc[q], pyrdldedu, i);
         q += 1;
      }
      if CONSTEXPR (do_gdl) {
         atomic_add(frc[q], dfmdlx, i);
         atomic_add(frc[q + 1], dfmdly, i);
         atomic_add(frc[q + 2], dfmdlz, i);
      }
   }

   __device__
   real3 grad(const real* restrict frc) const
   {
      return make_real3(frc[0], frc[1], frc[2]);
   }

   __device__
   real3 gradDl(const real* restrict frc) const
   {
      constexpr int q = do_gdl ? 6 + (CFLX && do_g) + 3 * do_gdl + (CFLX && do_gdl) + PYR + (PYR && do_gdl) : 0;
      return make_real3(frc[q], frc[q + 1], frc[q + 2]);
   }
};
