// ck.py Version 3.2.0
template <class Ver, class ETYP, bool CFLX, bool PYR, bool TILES>
__global__
void empoledlmda_cu1(int n, TINKER_IMAGE_PARAMS, CountBuffer restrict nem, EnergyBuffer restrict em,
   EnergyBuffer restrict demdl, EnergyBuffer restrict d2emdl2, VirialBuffer restrict vem,
   VirialBuffer restrict demvirdl, grad_prec* restrict gx, grad_prec* restrict gy, grad_prec* restrict gz,
   grad_prec* restrict dfmdlx, grad_prec* restrict dfmdly, grad_prec* restrict dfmdlz, real off,
   const unsigned* restrict mdpuinfo, int nexclude, const int (*restrict exclude)[2],
   const real (*restrict exclude_scale)[4], const real* restrict x, const real* restrict y, const real* restrict z,
   const Spatial::SortedAtom* restrict sorted, int nakpl, const int* restrict iakpl, int niak, const int* restrict iak,
   const int* restrict lst, const Spatial::Center* restrict akc, real* restrict trqx, real* restrict trqy,
   real* restrict trqz, real* restrict dltrqx, real* restrict dltrqy, real* restrict dltrqz,
   const real (*restrict rpole)[10], const int* restrict grp, real f, real aewald, GrpPairScale ps,
   const int* restrict pyrslot, const real (*restrict pyrdm)[MPL_TOTAL], real* restrict pyrdedu,
   real* restrict pyrdldedu, real* restrict pot, real* restrict dlpot, GrpScale esc)
{
   constexpr bool do_e = Ver::e;
   constexpr bool do_a = Ver::a;
   constexpr bool do_g = Ver::g;
   constexpr bool do_v = Ver::v;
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
   if CONSTEXPR (do_dl1) {
      demdltl = 0;
   }
   ebuf_prec d2emdl2tl;
   if CONSTEXPR (do_dl2) {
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
      qizz[BLOCK_DIM];
   __shared__ int gi[BLOCK_DIM];
   int psi;
   __shared__ real xk[BLOCK_DIM], yk[BLOCK_DIM], zk[BLOCK_DIM], ck[BLOCK_DIM], dkx[BLOCK_DIM], dky[BLOCK_DIM],
      dkz[BLOCK_DIM];
   real qkxx, qkxy, qkxz, qkyy, qkyz, qkzz;
   int gk, psk;
   real frcxi, frcyi, frczi, trqxi, trqyi, trqzi, dltrqxi, dltrqyi, dltrqzi, poti, dlpoti, pdui, pdldui;
   real frcxk, frcyk, frczk, trqxk, trqyk, trqzk, dltrqxk, dltrqyk, dltrqzk, potk, dlpotk, pduk, pdlduk;
   real dfrcxi, dfrcyi, dfrczi;
   real dfrcxk, dfrcyk, dfrczk;

   //* /
   for (int ii = ithread; ii < nexclude; ii += blockDim.x * gridDim.x) {
      const int klane = threadIdx.x;
      if CONSTEXPR (do_g) {
         frcxi = 0;
         frcyi = 0;
         frczi = 0;
         trqxi = 0;
         trqyi = 0;
         trqzi = 0;
         if CONSTEXPR (do_gdl) {
            dltrqxi = 0;
            dltrqyi = 0;
            dltrqzi = 0;
         }
         if CONSTEXPR ((CFLX && do_g))
            poti = 0;
         if CONSTEXPR ((CFLX && do_gdl))
            dlpoti = 0;
         if CONSTEXPR (PYR)
            pdui = 0;
         if CONSTEXPR (PYR && do_gdl)
            pdldui = 0;
         frcxk = 0;
         frcyk = 0;
         frczk = 0;
         trqxk = 0;
         trqyk = 0;
         trqzk = 0;
         if CONSTEXPR (do_gdl) {
            dltrqxk = 0;
            dltrqyk = 0;
            dltrqzk = 0;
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
         dfrcxi = 0;
         dfrcyi = 0;
         dfrczi = 0;
         dfrcxk = 0;
         dfrcyk = 0;
         dfrczk = 0;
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
      gk = grp[k];
      if CONSTEXPR (PYR)
         psk = pyrslot[k];

      constexpr bool incl = true;
      constexpr bool tile_local = false;
      real xr = xk[threadIdx.x] - xi[klane];
      real yr = yk[threadIdx.x] - yi[klane];
      real zr = zk[threadIdx.x] - zi[klane];
      real r2 = image2(xr, yr, zr);
      if (scaledPairWithin<ETYP>(r2, off) and incl and (grpPairScaleLive(ps, gi[klane], gk))) {
         real e, vxx, vyx, vzx, vyy, vzy, vzz;
         real pfrcxi = 0, pfrcyi = 0, pfrczi = 0;
         real pfrcxk = 0, pfrcyk = 0, pfrczk = 0;
         real ptrqxi = 0, ptrqyi = 0, ptrqzi = 0;
         real ptrqxk = 0, ptrqyk = 0, ptrqzk = 0;
         // derivatives of the unscaled pair energy with the pyramidality of either
         // site, scaled below as the torques
         real pei = 0, pek = 0;
         real pota, potb;
         const real* dmi = PYR ? pyrDmOf(pyrdm, psi) : nullptr;
         const real* dmk = PYR ? pyrDmOf(pyrdm, psk) : nullptr;
         pair_mpole_v2<Ver, ETYP, CFLX, PYR>(r2, xr, yr, zr, scalea, ci[klane], dix[klane], diy[klane], diz[klane],
            qixx[klane], qixy[klane], qixz[klane], qiyy[klane], qiyz[klane], qizz[klane], ck[threadIdx.x],
            dkx[threadIdx.x], dky[threadIdx.x], dkz[threadIdx.x], qkxx, qkxy, qkxz, qkyy, qkyz, qkzz, f, aewald, pfrcxi,
            pfrcyi, pfrczi, pfrcxk, pfrcyk, pfrczk, ptrqxi, ptrqyi, ptrqzi, ptrqxk, ptrqyk, ptrqzk, e, vxx, vyx, vzx,
            vyy, vzy, vzz, dmi, dmk, &pei, &pek, &pota, &potb);
         GrpPairLmda w = grpPairLmda(ps, gi[klane], gk);
         if (grpPairLmdaActive<do_dl2>(w)) {
            pair_grpscale_dl<(do_e and do_dl1), (do_e and do_dl2)>(w, e, demdltl, d2emdl2tl);
            if CONSTEXPR (do_g) {
               if CONSTEXPR (do_gdl) {
                  dfrcxi += w.dl * pfrcxi;
                  dfrcyi += w.dl * pfrcyi;
                  dfrczi += w.dl * pfrczi;
                  dfrcxk += w.dl * pfrcxk;
                  dfrcyk += w.dl * pfrcyk;
                  dfrczk += w.dl * pfrczk;
                  dltrqxi += w.dl * ptrqxi;
                  dltrqyi += w.dl * ptrqyi;
                  dltrqzi += w.dl * ptrqzi;
                  dltrqxk += w.dl * ptrqxk;
                  dltrqyk += w.dl * ptrqyk;
                  dltrqzk += w.dl * ptrqzk;
                  if CONSTEXPR (PYR) {
                     pdldui += w.dl * pei;
                     pdlduk += w.dl * pek;
                  }
               }
               if CONSTEXPR (do_vdl and not tile_local) {
                  demvirdltlxx += floatTo<vbuf_prec>(w.dl * vxx);
                  demvirdltlyx += floatTo<vbuf_prec>(w.dl * vyx);
                  demvirdltlzx += floatTo<vbuf_prec>(w.dl * vzx);
                  demvirdltlyy += floatTo<vbuf_prec>(w.dl * vyy);
                  demvirdltlzy += floatTo<vbuf_prec>(w.dl * vzy);
                  demvirdltlzz += floatTo<vbuf_prec>(w.dl * vzz);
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
            frcxi += w.sc * pfrcxi;
            frcyi += w.sc * pfrcyi;
            frczi += w.sc * pfrczi;
            frcxk += w.sc * pfrcxk;
            frcyk += w.sc * pfrcyk;
            frczk += w.sc * pfrczk;
            trqxi += w.sc * ptrqxi;
            trqyi += w.sc * ptrqyi;
            trqzi += w.sc * ptrqzi;
            trqxk += w.sc * ptrqxk;
            trqyk += w.sc * ptrqyk;
            trqzk += w.sc * ptrqzk;
            if CONSTEXPR (PYR) {
               pdui += w.sc * pei;
               pduk += w.sc * pek;
            }
         }
         if CONSTEXPR (do_v and not tile_local) {
            vemtlxx += floatTo<vbuf_prec>(w.sc * vxx);
            vemtlyx += floatTo<vbuf_prec>(w.sc * vyx);
            vemtlzx += floatTo<vbuf_prec>(w.sc * vzx);
            vemtlyy += floatTo<vbuf_prec>(w.sc * vyy);
            vemtlzy += floatTo<vbuf_prec>(w.sc * vzy);
            vemtlzz += floatTo<vbuf_prec>(w.sc * vzz);
         }
         // the potential of the scaled multipoles at each site, and of their
         // lambda derivative: the site scales weight the flux potentials of the
         // pair (empole4.f:emflux4)
         if CONSTEXPR (CFLX and do_g) {
            poti += esc.s[gk] * pota;
            potk += esc.s[gi[klane]] * potb;
            if CONSTEXPR (do_gdl) {
               dlpoti += esc.ds[gk] * pota;
               dlpotk += esc.ds[gi[klane]] * potb;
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
         if CONSTEXPR (do_gdl) {
            atomic_add(dltrqxi, dltrqx, i);
            atomic_add(dltrqyi, dltrqy, i);
            atomic_add(dltrqzi, dltrqz, i);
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
         atomic_add(frcxk, gx, k);
         atomic_add(frcyk, gy, k);
         atomic_add(frczk, gz, k);
         atomic_add(trqxk, trqx, k);
         atomic_add(trqyk, trqy, k);
         atomic_add(trqzk, trqz, k);
         if CONSTEXPR (do_gdl) {
            atomic_add(dltrqxk, dltrqx, k);
            atomic_add(dltrqyk, dltrqy, k);
            atomic_add(dltrqzk, dltrqz, k);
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
         atomic_add(dfrcxi, dfmdlx, i);
         atomic_add(dfrcyi, dfmdly, i);
         atomic_add(dfrczi, dfmdlz, i);
         atomic_add(dfrcxk, dfmdlx, k);
         atomic_add(dfrcyk, dfmdly, k);
         atomic_add(dfrczk, dfmdlz, k);
      }
   }
   // */

   for (int iw = iwarp; TILES and iw < nakpl; iw += nwarp) {
      if CONSTEXPR (do_g) {
         frcxi = 0;
         frcyi = 0;
         frczi = 0;
         trqxi = 0;
         trqyi = 0;
         trqzi = 0;
         if CONSTEXPR (do_gdl) {
            dltrqxi = 0;
            dltrqyi = 0;
            dltrqzi = 0;
         }
         if CONSTEXPR ((CFLX && do_g))
            poti = 0;
         if CONSTEXPR ((CFLX && do_gdl))
            dlpoti = 0;
         if CONSTEXPR (PYR)
            pdui = 0;
         if CONSTEXPR (PYR && do_gdl)
            pdldui = 0;
         frcxk = 0;
         frcyk = 0;
         frczk = 0;
         trqxk = 0;
         trqyk = 0;
         trqzk = 0;
         if CONSTEXPR (do_gdl) {
            dltrqxk = 0;
            dltrqyk = 0;
            dltrqzk = 0;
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
         dfrcxi = 0;
         dfrcyi = 0;
         dfrczi = 0;
         dfrcxk = 0;
         dfrcyk = 0;
         dfrczk = 0;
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
      gk = grp[k];
      if CONSTEXPR (PYR)
         psk = pyrslot[k];
      __syncwarp();

      unsigned int mdpuinfo0 = mdpuinfo[iw * WARP_SIZE + ilane];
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
            incl = incl and (mdpuinfo0 & srcmask) == 0;
            real scalea = 1;
            constexpr bool tile_local = true;
            real xr = xk[threadIdx.x] - xi[klane];
            real yr = yk[threadIdx.x] - yi[klane];
            real zr = zk[threadIdx.x] - zi[klane];
            real r2 = (xr * xr + yr * yr + zr * zr);
            if (r2 <= off * off and incl and (grpPairScaleLive(ps, gi[klane], gk))) {
               real e, vxx, vyx, vzx, vyy, vzy, vzz;
               real pfrcxi = 0, pfrcyi = 0, pfrczi = 0;
               real pfrcxk = 0, pfrcyk = 0, pfrczk = 0;
               real ptrqxi = 0, ptrqyi = 0, ptrqzi = 0;
               real ptrqxk = 0, ptrqyk = 0, ptrqzk = 0;
               // derivatives of the unscaled pair energy with the pyramidality of either
               // site, scaled below as the torques
               real pei = 0, pek = 0;
               real pota, potb;
               const real* dmi = PYR ? pyrDmOf(pyrdm, psi) : nullptr;
               const real* dmk = PYR ? pyrDmOf(pyrdm, psk) : nullptr;
               pair_mpole_v2<Ver, ETYP, CFLX, PYR>(r2, xr, yr, zr, scalea, ci[klane], dix[klane], diy[klane],
                  diz[klane], qixx[klane], qixy[klane], qixz[klane], qiyy[klane], qiyz[klane], qizz[klane],
                  ck[threadIdx.x], dkx[threadIdx.x], dky[threadIdx.x], dkz[threadIdx.x], qkxx, qkxy, qkxz, qkyy, qkyz,
                  qkzz, f, aewald, pfrcxi, pfrcyi, pfrczi, pfrcxk, pfrcyk, pfrczk, ptrqxi, ptrqyi, ptrqzi, ptrqxk,
                  ptrqyk, ptrqzk, e, vxx, vyx, vzx, vyy, vzy, vzz, dmi, dmk, &pei, &pek, &pota, &potb);
               GrpPairLmda w = grpPairLmda(ps, gi[klane], gk);
               if (grpPairLmdaActive<do_dl2>(w)) {
                  pair_grpscale_dl<(do_e and do_dl1), (do_e and do_dl2)>(w, e, demdltl, d2emdl2tl);
                  if CONSTEXPR (do_g) {
                     if CONSTEXPR (do_gdl) {
                        dfrcxi += w.dl * pfrcxi;
                        dfrcyi += w.dl * pfrcyi;
                        dfrczi += w.dl * pfrczi;
                        dfrcxk += w.dl * pfrcxk;
                        dfrcyk += w.dl * pfrcyk;
                        dfrczk += w.dl * pfrczk;
                        dltrqxi += w.dl * ptrqxi;
                        dltrqyi += w.dl * ptrqyi;
                        dltrqzi += w.dl * ptrqzi;
                        dltrqxk += w.dl * ptrqxk;
                        dltrqyk += w.dl * ptrqyk;
                        dltrqzk += w.dl * ptrqzk;
                        if CONSTEXPR (PYR) {
                           pdldui += w.dl * pei;
                           pdlduk += w.dl * pek;
                        }
                     }
                     if CONSTEXPR (do_vdl and not tile_local) {
                        demvirdltlxx += floatTo<vbuf_prec>(w.dl * vxx);
                        demvirdltlyx += floatTo<vbuf_prec>(w.dl * vyx);
                        demvirdltlzx += floatTo<vbuf_prec>(w.dl * vzx);
                        demvirdltlyy += floatTo<vbuf_prec>(w.dl * vyy);
                        demvirdltlzy += floatTo<vbuf_prec>(w.dl * vzy);
                        demvirdltlzz += floatTo<vbuf_prec>(w.dl * vzz);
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
                  frcxi += w.sc * pfrcxi;
                  frcyi += w.sc * pfrcyi;
                  frczi += w.sc * pfrczi;
                  frcxk += w.sc * pfrcxk;
                  frcyk += w.sc * pfrcyk;
                  frczk += w.sc * pfrczk;
                  trqxi += w.sc * ptrqxi;
                  trqyi += w.sc * ptrqyi;
                  trqzi += w.sc * ptrqzi;
                  trqxk += w.sc * ptrqxk;
                  trqyk += w.sc * ptrqyk;
                  trqzk += w.sc * ptrqzk;
                  if CONSTEXPR (PYR) {
                     pdui += w.sc * pei;
                     pduk += w.sc * pek;
                  }
               }
               if CONSTEXPR (do_v and not tile_local) {
                  vemtlxx += floatTo<vbuf_prec>(w.sc * vxx);
                  vemtlyx += floatTo<vbuf_prec>(w.sc * vyx);
                  vemtlzx += floatTo<vbuf_prec>(w.sc * vzx);
                  vemtlyy += floatTo<vbuf_prec>(w.sc * vyy);
                  vemtlzy += floatTo<vbuf_prec>(w.sc * vzy);
                  vemtlzz += floatTo<vbuf_prec>(w.sc * vzz);
               }
               // the potential of the scaled multipoles at each site, and of their
               // lambda derivative: the site scales weight the flux potentials of the
               // pair (empole4.f:emflux4)
               if CONSTEXPR (CFLX and do_g) {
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
               frcxi = __shfl_sync(ALL_LANES, frcxi, ilane + 1);
               frcyi = __shfl_sync(ALL_LANES, frcyi, ilane + 1);
               frczi = __shfl_sync(ALL_LANES, frczi, ilane + 1);
               trqxi = __shfl_sync(ALL_LANES, trqxi, ilane + 1);
               trqyi = __shfl_sync(ALL_LANES, trqyi, ilane + 1);
               trqzi = __shfl_sync(ALL_LANES, trqzi, ilane + 1);
               if CONSTEXPR (do_gdl) {
                  dltrqxi = __shfl_sync(ALL_LANES, dltrqxi, ilane + 1);
                  dltrqyi = __shfl_sync(ALL_LANES, dltrqyi, ilane + 1);
                  dltrqzi = __shfl_sync(ALL_LANES, dltrqzi, ilane + 1);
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
               dfrcxi = __shfl_sync(ALL_LANES, dfrcxi, ilane + 1);
               dfrcyi = __shfl_sync(ALL_LANES, dfrcyi, ilane + 1);
               dfrczi = __shfl_sync(ALL_LANES, dfrczi, ilane + 1);
            }
         }

         if CONSTEXPR (do_v) {
            vemtlxx += floatTo<vbuf_prec>(xi[threadIdx.x] * frcxi + xk[threadIdx.x] * frcxk);
            vemtlyx += floatTo<vbuf_prec>(0.5f
               * (yi[threadIdx.x] * frcxi + yk[threadIdx.x] * frcxk + xi[threadIdx.x] * frcyi
                  + xk[threadIdx.x] * frcyk));
            vemtlzx += floatTo<vbuf_prec>(0.5f
               * (zi[threadIdx.x] * frcxi + zk[threadIdx.x] * frcxk + xi[threadIdx.x] * frczi
                  + xk[threadIdx.x] * frczk));
            vemtlyy += floatTo<vbuf_prec>(yi[threadIdx.x] * frcyi + yk[threadIdx.x] * frcyk);
            vemtlzy += floatTo<vbuf_prec>(0.5f
               * (zi[threadIdx.x] * frcyi + zk[threadIdx.x] * frcyk + yi[threadIdx.x] * frczi
                  + yk[threadIdx.x] * frczk));
            vemtlzz += floatTo<vbuf_prec>(zi[threadIdx.x] * frczi + zk[threadIdx.x] * frczk);
         }
         if CONSTEXPR (do_vdl) {
            demvirdltlxx += floatTo<vbuf_prec>(xi[threadIdx.x] * dfrcxi + xk[threadIdx.x] * dfrcxk);
            demvirdltlyx += floatTo<vbuf_prec>(0.5f
               * (yi[threadIdx.x] * dfrcxi + yk[threadIdx.x] * dfrcxk + xi[threadIdx.x] * dfrcyi
                  + xk[threadIdx.x] * dfrcyk));
            demvirdltlzx += floatTo<vbuf_prec>(0.5f
               * (zi[threadIdx.x] * dfrcxi + zk[threadIdx.x] * dfrcxk + xi[threadIdx.x] * dfrczi
                  + xk[threadIdx.x] * dfrczk));
            demvirdltlyy += floatTo<vbuf_prec>(yi[threadIdx.x] * dfrcyi + yk[threadIdx.x] * dfrcyk);
            demvirdltlzy += floatTo<vbuf_prec>(0.5f
               * (zi[threadIdx.x] * dfrcyi + zk[threadIdx.x] * dfrcyk + yi[threadIdx.x] * dfrczi
                  + yk[threadIdx.x] * dfrczk));
            demvirdltlzz += floatTo<vbuf_prec>(zi[threadIdx.x] * dfrczi + zk[threadIdx.x] * dfrczk);
         }
      } else {
         for (int j = 0; j < WARP_SIZE; ++j) {
            int srclane = (ilane + j) & (WARP_SIZE - 1);
            int klane = srclane + threadIdx.x - ilane;
            bool incl = iid < kid and kid < n;
            int srcmask = 1 << srclane;
            incl = incl and (mdpuinfo0 & srcmask) == 0;
            real scalea = 1;
            constexpr bool tile_local = false;
            real xr = xk[threadIdx.x] - xi[klane];
            real yr = yk[threadIdx.x] - yi[klane];
            real zr = zk[threadIdx.x] - zi[klane];
            real r2 = image2(xr, yr, zr);
            if (r2 <= off * off and incl and (grpPairScaleLive(ps, gi[klane], gk))) {
               real e, vxx, vyx, vzx, vyy, vzy, vzz;
               real pfrcxi = 0, pfrcyi = 0, pfrczi = 0;
               real pfrcxk = 0, pfrcyk = 0, pfrczk = 0;
               real ptrqxi = 0, ptrqyi = 0, ptrqzi = 0;
               real ptrqxk = 0, ptrqyk = 0, ptrqzk = 0;
               // derivatives of the unscaled pair energy with the pyramidality of either
               // site, scaled below as the torques
               real pei = 0, pek = 0;
               real pota, potb;
               const real* dmi = PYR ? pyrDmOf(pyrdm, psi) : nullptr;
               const real* dmk = PYR ? pyrDmOf(pyrdm, psk) : nullptr;
               pair_mpole_v2<Ver, ETYP, CFLX, PYR>(r2, xr, yr, zr, scalea, ci[klane], dix[klane], diy[klane],
                  diz[klane], qixx[klane], qixy[klane], qixz[klane], qiyy[klane], qiyz[klane], qizz[klane],
                  ck[threadIdx.x], dkx[threadIdx.x], dky[threadIdx.x], dkz[threadIdx.x], qkxx, qkxy, qkxz, qkyy, qkyz,
                  qkzz, f, aewald, pfrcxi, pfrcyi, pfrczi, pfrcxk, pfrcyk, pfrczk, ptrqxi, ptrqyi, ptrqzi, ptrqxk,
                  ptrqyk, ptrqzk, e, vxx, vyx, vzx, vyy, vzy, vzz, dmi, dmk, &pei, &pek, &pota, &potb);
               GrpPairLmda w = grpPairLmda(ps, gi[klane], gk);
               if (grpPairLmdaActive<do_dl2>(w)) {
                  pair_grpscale_dl<(do_e and do_dl1), (do_e and do_dl2)>(w, e, demdltl, d2emdl2tl);
                  if CONSTEXPR (do_g) {
                     if CONSTEXPR (do_gdl) {
                        dfrcxi += w.dl * pfrcxi;
                        dfrcyi += w.dl * pfrcyi;
                        dfrczi += w.dl * pfrczi;
                        dfrcxk += w.dl * pfrcxk;
                        dfrcyk += w.dl * pfrcyk;
                        dfrczk += w.dl * pfrczk;
                        dltrqxi += w.dl * ptrqxi;
                        dltrqyi += w.dl * ptrqyi;
                        dltrqzi += w.dl * ptrqzi;
                        dltrqxk += w.dl * ptrqxk;
                        dltrqyk += w.dl * ptrqyk;
                        dltrqzk += w.dl * ptrqzk;
                        if CONSTEXPR (PYR) {
                           pdldui += w.dl * pei;
                           pdlduk += w.dl * pek;
                        }
                     }
                     if CONSTEXPR (do_vdl and not tile_local) {
                        demvirdltlxx += floatTo<vbuf_prec>(w.dl * vxx);
                        demvirdltlyx += floatTo<vbuf_prec>(w.dl * vyx);
                        demvirdltlzx += floatTo<vbuf_prec>(w.dl * vzx);
                        demvirdltlyy += floatTo<vbuf_prec>(w.dl * vyy);
                        demvirdltlzy += floatTo<vbuf_prec>(w.dl * vzy);
                        demvirdltlzz += floatTo<vbuf_prec>(w.dl * vzz);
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
                  frcxi += w.sc * pfrcxi;
                  frcyi += w.sc * pfrcyi;
                  frczi += w.sc * pfrczi;
                  frcxk += w.sc * pfrcxk;
                  frcyk += w.sc * pfrcyk;
                  frczk += w.sc * pfrczk;
                  trqxi += w.sc * ptrqxi;
                  trqyi += w.sc * ptrqyi;
                  trqzi += w.sc * ptrqzi;
                  trqxk += w.sc * ptrqxk;
                  trqyk += w.sc * ptrqyk;
                  trqzk += w.sc * ptrqzk;
                  if CONSTEXPR (PYR) {
                     pdui += w.sc * pei;
                     pduk += w.sc * pek;
                  }
               }
               if CONSTEXPR (do_v and not tile_local) {
                  vemtlxx += floatTo<vbuf_prec>(w.sc * vxx);
                  vemtlyx += floatTo<vbuf_prec>(w.sc * vyx);
                  vemtlzx += floatTo<vbuf_prec>(w.sc * vzx);
                  vemtlyy += floatTo<vbuf_prec>(w.sc * vyy);
                  vemtlzy += floatTo<vbuf_prec>(w.sc * vzy);
                  vemtlzz += floatTo<vbuf_prec>(w.sc * vzz);
               }
               // the potential of the scaled multipoles at each site, and of their
               // lambda derivative: the site scales weight the flux potentials of the
               // pair (empole4.f:emflux4)
               if CONSTEXPR (CFLX and do_g) {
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
               frcxi = __shfl_sync(ALL_LANES, frcxi, ilane + 1);
               frcyi = __shfl_sync(ALL_LANES, frcyi, ilane + 1);
               frczi = __shfl_sync(ALL_LANES, frczi, ilane + 1);
               trqxi = __shfl_sync(ALL_LANES, trqxi, ilane + 1);
               trqyi = __shfl_sync(ALL_LANES, trqyi, ilane + 1);
               trqzi = __shfl_sync(ALL_LANES, trqzi, ilane + 1);
               if CONSTEXPR (do_gdl) {
                  dltrqxi = __shfl_sync(ALL_LANES, dltrqxi, ilane + 1);
                  dltrqyi = __shfl_sync(ALL_LANES, dltrqyi, ilane + 1);
                  dltrqzi = __shfl_sync(ALL_LANES, dltrqzi, ilane + 1);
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
               dfrcxi = __shfl_sync(ALL_LANES, dfrcxi, ilane + 1);
               dfrcyi = __shfl_sync(ALL_LANES, dfrcyi, ilane + 1);
               dfrczi = __shfl_sync(ALL_LANES, dfrczi, ilane + 1);
            }
         }
      }
      if CONSTEXPR (do_g) {
         atomic_add(frcxi, gx, i);
         atomic_add(frcyi, gy, i);
         atomic_add(frczi, gz, i);
         atomic_add(trqxi, trqx, i);
         atomic_add(trqyi, trqy, i);
         atomic_add(trqzi, trqz, i);
         if CONSTEXPR (do_gdl) {
            atomic_add(dltrqxi, dltrqx, i);
            atomic_add(dltrqyi, dltrqy, i);
            atomic_add(dltrqzi, dltrqz, i);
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
         atomic_add(frcxk, gx, k);
         atomic_add(frcyk, gy, k);
         atomic_add(frczk, gz, k);
         atomic_add(trqxk, trqx, k);
         atomic_add(trqyk, trqy, k);
         atomic_add(trqzk, trqz, k);
         if CONSTEXPR (do_gdl) {
            atomic_add(dltrqxk, dltrqx, k);
            atomic_add(dltrqyk, dltrqy, k);
            atomic_add(dltrqzk, dltrqz, k);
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
         atomic_add(dfrcxi, dfmdlx, i);
         atomic_add(dfrcyi, dfmdly, i);
         atomic_add(dfrczi, dfmdlz, i);
         atomic_add(dfrcxk, dfmdlx, k);
         atomic_add(dfrcyk, dfmdly, k);
         atomic_add(dfrczk, dfmdlz, k);
      }
      __syncwarp();
   }

   for (int iw = iwarp; TILES and iw < niak; iw += nwarp) {
      if CONSTEXPR (do_g) {
         frcxi = 0;
         frcyi = 0;
         frczi = 0;
         trqxi = 0;
         trqyi = 0;
         trqzi = 0;
         if CONSTEXPR (do_gdl) {
            dltrqxi = 0;
            dltrqyi = 0;
            dltrqzi = 0;
         }
         if CONSTEXPR ((CFLX && do_g))
            poti = 0;
         if CONSTEXPR ((CFLX && do_gdl))
            dlpoti = 0;
         if CONSTEXPR (PYR)
            pdui = 0;
         if CONSTEXPR (PYR && do_gdl)
            pdldui = 0;
         frcxk = 0;
         frcyk = 0;
         frczk = 0;
         trqxk = 0;
         trqyk = 0;
         trqzk = 0;
         if CONSTEXPR (do_gdl) {
            dltrqxk = 0;
            dltrqyk = 0;
            dltrqzk = 0;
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
         dfrcxi = 0;
         dfrcyi = 0;
         dfrczi = 0;
         dfrcxk = 0;
         dfrcyk = 0;
         dfrczk = 0;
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
               real e, vxx, vyx, vzx, vyy, vzy, vzz;
               real pfrcxi = 0, pfrcyi = 0, pfrczi = 0;
               real pfrcxk = 0, pfrcyk = 0, pfrczk = 0;
               real ptrqxi = 0, ptrqyi = 0, ptrqzi = 0;
               real ptrqxk = 0, ptrqyk = 0, ptrqzk = 0;
               // derivatives of the unscaled pair energy with the pyramidality of either
               // site, scaled below as the torques
               real pei = 0, pek = 0;
               real pota, potb;
               const real* dmi = PYR ? pyrDmOf(pyrdm, psi) : nullptr;
               const real* dmk = PYR ? pyrDmOf(pyrdm, psk) : nullptr;
               pair_mpole_v2<Ver, ETYP, CFLX, PYR>(r2, xr, yr, zr, scalea, ci[klane], dix[klane], diy[klane],
                  diz[klane], qixx[klane], qixy[klane], qixz[klane], qiyy[klane], qiyz[klane], qizz[klane],
                  ck[threadIdx.x], dkx[threadIdx.x], dky[threadIdx.x], dkz[threadIdx.x], qkxx, qkxy, qkxz, qkyy, qkyz,
                  qkzz, f, aewald, pfrcxi, pfrcyi, pfrczi, pfrcxk, pfrcyk, pfrczk, ptrqxi, ptrqyi, ptrqzi, ptrqxk,
                  ptrqyk, ptrqzk, e, vxx, vyx, vzx, vyy, vzy, vzz, dmi, dmk, &pei, &pek, &pota, &potb);
               GrpPairLmda w = grpPairLmda(ps, gi[klane], gk);
               if (grpPairLmdaActive<do_dl2>(w)) {
                  pair_grpscale_dl<(do_e and do_dl1), (do_e and do_dl2)>(w, e, demdltl, d2emdl2tl);
                  if CONSTEXPR (do_g) {
                     if CONSTEXPR (do_gdl) {
                        dfrcxi += w.dl * pfrcxi;
                        dfrcyi += w.dl * pfrcyi;
                        dfrczi += w.dl * pfrczi;
                        dfrcxk += w.dl * pfrcxk;
                        dfrcyk += w.dl * pfrcyk;
                        dfrczk += w.dl * pfrczk;
                        dltrqxi += w.dl * ptrqxi;
                        dltrqyi += w.dl * ptrqyi;
                        dltrqzi += w.dl * ptrqzi;
                        dltrqxk += w.dl * ptrqxk;
                        dltrqyk += w.dl * ptrqyk;
                        dltrqzk += w.dl * ptrqzk;
                        if CONSTEXPR (PYR) {
                           pdldui += w.dl * pei;
                           pdlduk += w.dl * pek;
                        }
                     }
                     if CONSTEXPR (do_vdl and not tile_local) {
                        demvirdltlxx += floatTo<vbuf_prec>(w.dl * vxx);
                        demvirdltlyx += floatTo<vbuf_prec>(w.dl * vyx);
                        demvirdltlzx += floatTo<vbuf_prec>(w.dl * vzx);
                        demvirdltlyy += floatTo<vbuf_prec>(w.dl * vyy);
                        demvirdltlzy += floatTo<vbuf_prec>(w.dl * vzy);
                        demvirdltlzz += floatTo<vbuf_prec>(w.dl * vzz);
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
                  frcxi += w.sc * pfrcxi;
                  frcyi += w.sc * pfrcyi;
                  frczi += w.sc * pfrczi;
                  frcxk += w.sc * pfrcxk;
                  frcyk += w.sc * pfrcyk;
                  frczk += w.sc * pfrczk;
                  trqxi += w.sc * ptrqxi;
                  trqyi += w.sc * ptrqyi;
                  trqzi += w.sc * ptrqzi;
                  trqxk += w.sc * ptrqxk;
                  trqyk += w.sc * ptrqyk;
                  trqzk += w.sc * ptrqzk;
                  if CONSTEXPR (PYR) {
                     pdui += w.sc * pei;
                     pduk += w.sc * pek;
                  }
               }
               if CONSTEXPR (do_v and not tile_local) {
                  vemtlxx += floatTo<vbuf_prec>(w.sc * vxx);
                  vemtlyx += floatTo<vbuf_prec>(w.sc * vyx);
                  vemtlzx += floatTo<vbuf_prec>(w.sc * vzx);
                  vemtlyy += floatTo<vbuf_prec>(w.sc * vyy);
                  vemtlzy += floatTo<vbuf_prec>(w.sc * vzy);
                  vemtlzz += floatTo<vbuf_prec>(w.sc * vzz);
               }
               // the potential of the scaled multipoles at each site, and of their
               // lambda derivative: the site scales weight the flux potentials of the
               // pair (empole4.f:emflux4)
               if CONSTEXPR (CFLX and do_g) {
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
               frcxi = __shfl_sync(ALL_LANES, frcxi, ilane + 1);
               frcyi = __shfl_sync(ALL_LANES, frcyi, ilane + 1);
               frczi = __shfl_sync(ALL_LANES, frczi, ilane + 1);
               trqxi = __shfl_sync(ALL_LANES, trqxi, ilane + 1);
               trqyi = __shfl_sync(ALL_LANES, trqyi, ilane + 1);
               trqzi = __shfl_sync(ALL_LANES, trqzi, ilane + 1);
               if CONSTEXPR (do_gdl) {
                  dltrqxi = __shfl_sync(ALL_LANES, dltrqxi, ilane + 1);
                  dltrqyi = __shfl_sync(ALL_LANES, dltrqyi, ilane + 1);
                  dltrqzi = __shfl_sync(ALL_LANES, dltrqzi, ilane + 1);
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
               dfrcxi = __shfl_sync(ALL_LANES, dfrcxi, ilane + 1);
               dfrcyi = __shfl_sync(ALL_LANES, dfrcyi, ilane + 1);
               dfrczi = __shfl_sync(ALL_LANES, dfrczi, ilane + 1);
            }
         }

         if CONSTEXPR (do_v) {
            vemtlxx += floatTo<vbuf_prec>(xi[threadIdx.x] * frcxi + xk[threadIdx.x] * frcxk);
            vemtlyx += floatTo<vbuf_prec>(0.5f
               * (yi[threadIdx.x] * frcxi + yk[threadIdx.x] * frcxk + xi[threadIdx.x] * frcyi
                  + xk[threadIdx.x] * frcyk));
            vemtlzx += floatTo<vbuf_prec>(0.5f
               * (zi[threadIdx.x] * frcxi + zk[threadIdx.x] * frcxk + xi[threadIdx.x] * frczi
                  + xk[threadIdx.x] * frczk));
            vemtlyy += floatTo<vbuf_prec>(yi[threadIdx.x] * frcyi + yk[threadIdx.x] * frcyk);
            vemtlzy += floatTo<vbuf_prec>(0.5f
               * (zi[threadIdx.x] * frcyi + zk[threadIdx.x] * frcyk + yi[threadIdx.x] * frczi
                  + yk[threadIdx.x] * frczk));
            vemtlzz += floatTo<vbuf_prec>(zi[threadIdx.x] * frczi + zk[threadIdx.x] * frczk);
         }
         if CONSTEXPR (do_vdl) {
            demvirdltlxx += floatTo<vbuf_prec>(xi[threadIdx.x] * dfrcxi + xk[threadIdx.x] * dfrcxk);
            demvirdltlyx += floatTo<vbuf_prec>(0.5f
               * (yi[threadIdx.x] * dfrcxi + yk[threadIdx.x] * dfrcxk + xi[threadIdx.x] * dfrcyi
                  + xk[threadIdx.x] * dfrcyk));
            demvirdltlzx += floatTo<vbuf_prec>(0.5f
               * (zi[threadIdx.x] * dfrcxi + zk[threadIdx.x] * dfrcxk + xi[threadIdx.x] * dfrczi
                  + xk[threadIdx.x] * dfrczk));
            demvirdltlyy += floatTo<vbuf_prec>(yi[threadIdx.x] * dfrcyi + yk[threadIdx.x] * dfrcyk);
            demvirdltlzy += floatTo<vbuf_prec>(0.5f
               * (zi[threadIdx.x] * dfrcyi + zk[threadIdx.x] * dfrcyk + yi[threadIdx.x] * dfrczi
                  + yk[threadIdx.x] * dfrczk));
            demvirdltlzz += floatTo<vbuf_prec>(zi[threadIdx.x] * dfrczi + zk[threadIdx.x] * dfrczk);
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
               real e, vxx, vyx, vzx, vyy, vzy, vzz;
               real pfrcxi = 0, pfrcyi = 0, pfrczi = 0;
               real pfrcxk = 0, pfrcyk = 0, pfrczk = 0;
               real ptrqxi = 0, ptrqyi = 0, ptrqzi = 0;
               real ptrqxk = 0, ptrqyk = 0, ptrqzk = 0;
               // derivatives of the unscaled pair energy with the pyramidality of either
               // site, scaled below as the torques
               real pei = 0, pek = 0;
               real pota, potb;
               const real* dmi = PYR ? pyrDmOf(pyrdm, psi) : nullptr;
               const real* dmk = PYR ? pyrDmOf(pyrdm, psk) : nullptr;
               pair_mpole_v2<Ver, ETYP, CFLX, PYR>(r2, xr, yr, zr, scalea, ci[klane], dix[klane], diy[klane],
                  diz[klane], qixx[klane], qixy[klane], qixz[klane], qiyy[klane], qiyz[klane], qizz[klane],
                  ck[threadIdx.x], dkx[threadIdx.x], dky[threadIdx.x], dkz[threadIdx.x], qkxx, qkxy, qkxz, qkyy, qkyz,
                  qkzz, f, aewald, pfrcxi, pfrcyi, pfrczi, pfrcxk, pfrcyk, pfrczk, ptrqxi, ptrqyi, ptrqzi, ptrqxk,
                  ptrqyk, ptrqzk, e, vxx, vyx, vzx, vyy, vzy, vzz, dmi, dmk, &pei, &pek, &pota, &potb);
               GrpPairLmda w = grpPairLmda(ps, gi[klane], gk);
               if (grpPairLmdaActive<do_dl2>(w)) {
                  pair_grpscale_dl<(do_e and do_dl1), (do_e and do_dl2)>(w, e, demdltl, d2emdl2tl);
                  if CONSTEXPR (do_g) {
                     if CONSTEXPR (do_gdl) {
                        dfrcxi += w.dl * pfrcxi;
                        dfrcyi += w.dl * pfrcyi;
                        dfrczi += w.dl * pfrczi;
                        dfrcxk += w.dl * pfrcxk;
                        dfrcyk += w.dl * pfrcyk;
                        dfrczk += w.dl * pfrczk;
                        dltrqxi += w.dl * ptrqxi;
                        dltrqyi += w.dl * ptrqyi;
                        dltrqzi += w.dl * ptrqzi;
                        dltrqxk += w.dl * ptrqxk;
                        dltrqyk += w.dl * ptrqyk;
                        dltrqzk += w.dl * ptrqzk;
                        if CONSTEXPR (PYR) {
                           pdldui += w.dl * pei;
                           pdlduk += w.dl * pek;
                        }
                     }
                     if CONSTEXPR (do_vdl and not tile_local) {
                        demvirdltlxx += floatTo<vbuf_prec>(w.dl * vxx);
                        demvirdltlyx += floatTo<vbuf_prec>(w.dl * vyx);
                        demvirdltlzx += floatTo<vbuf_prec>(w.dl * vzx);
                        demvirdltlyy += floatTo<vbuf_prec>(w.dl * vyy);
                        demvirdltlzy += floatTo<vbuf_prec>(w.dl * vzy);
                        demvirdltlzz += floatTo<vbuf_prec>(w.dl * vzz);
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
                  frcxi += w.sc * pfrcxi;
                  frcyi += w.sc * pfrcyi;
                  frczi += w.sc * pfrczi;
                  frcxk += w.sc * pfrcxk;
                  frcyk += w.sc * pfrcyk;
                  frczk += w.sc * pfrczk;
                  trqxi += w.sc * ptrqxi;
                  trqyi += w.sc * ptrqyi;
                  trqzi += w.sc * ptrqzi;
                  trqxk += w.sc * ptrqxk;
                  trqyk += w.sc * ptrqyk;
                  trqzk += w.sc * ptrqzk;
                  if CONSTEXPR (PYR) {
                     pdui += w.sc * pei;
                     pduk += w.sc * pek;
                  }
               }
               if CONSTEXPR (do_v and not tile_local) {
                  vemtlxx += floatTo<vbuf_prec>(w.sc * vxx);
                  vemtlyx += floatTo<vbuf_prec>(w.sc * vyx);
                  vemtlzx += floatTo<vbuf_prec>(w.sc * vzx);
                  vemtlyy += floatTo<vbuf_prec>(w.sc * vyy);
                  vemtlzy += floatTo<vbuf_prec>(w.sc * vzy);
                  vemtlzz += floatTo<vbuf_prec>(w.sc * vzz);
               }
               // the potential of the scaled multipoles at each site, and of their
               // lambda derivative: the site scales weight the flux potentials of the
               // pair (empole4.f:emflux4)
               if CONSTEXPR (CFLX and do_g) {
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
               frcxi = __shfl_sync(ALL_LANES, frcxi, ilane + 1);
               frcyi = __shfl_sync(ALL_LANES, frcyi, ilane + 1);
               frczi = __shfl_sync(ALL_LANES, frczi, ilane + 1);
               trqxi = __shfl_sync(ALL_LANES, trqxi, ilane + 1);
               trqyi = __shfl_sync(ALL_LANES, trqyi, ilane + 1);
               trqzi = __shfl_sync(ALL_LANES, trqzi, ilane + 1);
               if CONSTEXPR (do_gdl) {
                  dltrqxi = __shfl_sync(ALL_LANES, dltrqxi, ilane + 1);
                  dltrqyi = __shfl_sync(ALL_LANES, dltrqyi, ilane + 1);
                  dltrqzi = __shfl_sync(ALL_LANES, dltrqzi, ilane + 1);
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
               dfrcxi = __shfl_sync(ALL_LANES, dfrcxi, ilane + 1);
               dfrcyi = __shfl_sync(ALL_LANES, dfrcyi, ilane + 1);
               dfrczi = __shfl_sync(ALL_LANES, dfrczi, ilane + 1);
            }
         }
      }
      if CONSTEXPR (do_g) {
         atomic_add(frcxi, gx, i);
         atomic_add(frcyi, gy, i);
         atomic_add(frczi, gz, i);
         atomic_add(trqxi, trqx, i);
         atomic_add(trqyi, trqy, i);
         atomic_add(trqzi, trqz, i);
         if CONSTEXPR (do_gdl) {
            atomic_add(dltrqxi, dltrqx, i);
            atomic_add(dltrqyi, dltrqy, i);
            atomic_add(dltrqzi, dltrqz, i);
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
         atomic_add(frcxk, gx, k);
         atomic_add(frcyk, gy, k);
         atomic_add(frczk, gz, k);
         atomic_add(trqxk, trqx, k);
         atomic_add(trqyk, trqy, k);
         atomic_add(trqzk, trqz, k);
         if CONSTEXPR (do_gdl) {
            atomic_add(dltrqxk, dltrqx, k);
            atomic_add(dltrqyk, dltrqy, k);
            atomic_add(dltrqzk, dltrqz, k);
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
         atomic_add(dfrcxi, dfmdlx, i);
         atomic_add(dfrcyi, dfmdly, i);
         atomic_add(dfrczi, dfmdlz, i);
         atomic_add(dfrcxk, dfmdlx, k);
         atomic_add(dfrcyk, dfmdly, k);
         atomic_add(dfrczk, dfmdlz, k);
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

// The pairs of empoledlmda_cu1 within the cutoff but for the scaled ones, for tilePairs_cu1.
template <class Ver, class ETYP, bool CFLX, bool PYR>
struct EmpoledlmdaTerm
{
   using Vers = Ver;
   static constexpr bool do_e = Ver::e;
   static constexpr bool do_a = Ver::a;
   static constexpr bool do_g = Ver::g;
   static constexpr bool do_v = Ver::v;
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
   const real (*rpole)[10];
   const int* grp;
   real f;
   real aewald;
   GrpPairScale ps;
   const int* pyrslot;
   const real (*pyrdm)[MPL_TOTAL];
   real* pyrdedu;
   real* pyrdldedu;
   real* pot;
   real* dlpot;
   GrpScale esc;

   struct alignas(16) Atom
   {
      real x, y, z;
      int g;
      real c, dx, dy, dz, qxx, qxy, qxz, qyy, qyz, qzz;
      union
      {
         real r;
         int i;
      } opt[(PYR) > 0 ? (PYR) : 1];
   };

   __device__
   void load(int i, int atomi, Atom& restrict a) const
   {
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
      int iopt = 0;
      if CONSTEXPR (PYR) {
         a.opt[iopt].i = pyrslot[i];
      }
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
      int gi = ti.g;
      real ci = ti.c, dix = ti.dx, diy = ti.dy, diz = ti.dz, qixx = ti.qxx, qixy = ti.qxy, qixz = ti.qxz, qiyy = ti.qyy,
           qiyz = ti.qyz, qizz = ti.qzz;
      int gk = tk.g;
      real ck = tk.c, dkx = tk.dx, dky = tk.dy, dkz = tk.dz, qkxx = tk.qxx, qkxy = tk.qxy, qkxz = tk.qxz, qkyy = tk.qyy,
           qkyz = tk.qyz, qkzz = tk.qzz;
      int psi = 0, psk = 0;
      int iopt = 0;
      if CONSTEXPR (PYR) {
         psi = ti.opt[iopt].i;
         psk = tk.opt[iopt].i;
      }
      real frcxi = 0, frcyi = 0, frczi = 0, trqxi = 0, trqyi = 0, trqzi = 0, dltrqxi = 0, dltrqyi = 0, dltrqzi = 0,
           poti = 0, dlpoti = 0, pdui = 0, pdldui = 0;
      real frcxk = 0, frcyk = 0, frczk = 0, trqxk = 0, trqyk = 0, trqzk = 0, dltrqxk = 0, dltrqyk = 0, dltrqzk = 0,
           potk = 0, dlpotk = 0, pduk = 0, pdlduk = 0;
      real dfrcxi = 0, dfrcyi = 0, dfrczi = 0;
      real dfrcxk = 0, dfrcyk = 0, dfrczk = 0;
      int nemtl = 0;
      real emtl = 0;
      real demdltl = 0;
      real d2emdl2tl = 0;

      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      real pfrcxi = 0, pfrcyi = 0, pfrczi = 0;
      real pfrcxk = 0, pfrcyk = 0, pfrczk = 0;
      real ptrqxi = 0, ptrqyi = 0, ptrqzi = 0;
      real ptrqxk = 0, ptrqyk = 0, ptrqzk = 0;
      // derivatives of the unscaled pair energy with the pyramidality of either
      // site, scaled below as the torques
      real pei = 0, pek = 0;
      real pota, potb;
      const real* dmi = PYR ? pyrDmOf(pyrdm, psi) : nullptr;
      const real* dmk = PYR ? pyrDmOf(pyrdm, psk) : nullptr;
      pair_mpole_v2<Ver, ETYP, CFLX, PYR>(r2, xr, yr, zr, scalea, ci, dix, diy, diz, qixx, qixy, qixz, qiyy, qiyz, qizz,
         ck, dkx, dky, dkz, qkxx, qkxy, qkxz, qkyy, qkyz, qkzz, f, aewald, pfrcxi, pfrcyi, pfrczi, pfrcxk, pfrcyk,
         pfrczk, ptrqxi, ptrqyi, ptrqzi, ptrqxk, ptrqyk, ptrqzk, e, vxx, vyx, vzx, vyy, vzy, vzz, dmi, dmk, &pei, &pek,
         &pota, &potb);
      GrpPairLmda w = grpPairLmda(ps, gi, gk);
      if (grpPairLmdaActive<do_dl2>(w)) {
         pair_grpscale_dl<(do_e and do_dl1), (do_e and do_dl2)>(w, e, demdltl, d2emdl2tl);
         if CONSTEXPR (do_g) {
            if CONSTEXPR (do_gdl) {
               dfrcxi += w.dl * pfrcxi;
               dfrcyi += w.dl * pfrcyi;
               dfrczi += w.dl * pfrczi;
               dfrcxk += w.dl * pfrcxk;
               dfrcyk += w.dl * pfrcyk;
               dfrczk += w.dl * pfrczk;
               dltrqxi += w.dl * ptrqxi;
               dltrqyi += w.dl * ptrqyi;
               dltrqzi += w.dl * ptrqzi;
               dltrqxk += w.dl * ptrqxk;
               dltrqyk += w.dl * ptrqyk;
               dltrqzk += w.dl * ptrqzk;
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
         frcxi += w.sc * pfrcxi;
         frcyi += w.sc * pfrcyi;
         frczi += w.sc * pfrczi;
         frcxk += w.sc * pfrcxk;
         frcyk += w.sc * pfrcyk;
         frczk += w.sc * pfrczk;
         trqxi += w.sc * ptrqxi;
         trqyi += w.sc * ptrqyi;
         trqzi += w.sc * ptrqzi;
         trqxk += w.sc * ptrqxk;
         trqyk += w.sc * ptrqyk;
         trqzk += w.sc * ptrqzk;
         if CONSTEXPR (PYR) {
            pdui += w.sc * pei;
            pduk += w.sc * pek;
         }
      }
      // the potential of the scaled multipoles at each site, and of their
      // lambda derivative: the site scales weight the flux potentials of the
      // pair (empole4.f:emflux4)
      if CONSTEXPR (CFLX and do_g) {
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
         fi[0] = frcxi, fk[0] = frcxk;
         fi[1] = frcyi, fk[1] = frcyk;
         fi[2] = frczi, fk[2] = frczk;
         fi[3] = trqxi, fk[3] = trqxk;
         fi[4] = trqyi, fk[4] = trqyk;
         fi[5] = trqzi, fk[5] = trqzk;
         int q = 6;
         if CONSTEXPR (CFLX && do_g) {
            fi[q] = poti, fk[q] = potk;
            q += 1;
         }
         if CONSTEXPR (do_gdl) {
            fi[q] = dltrqxi, fk[q] = dltrqxk;
            fi[q + 1] = dltrqyi, fk[q + 1] = dltrqyk;
            fi[q + 2] = dltrqzi, fk[q + 2] = dltrqzk;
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
            fi[q] = dfrcxi, fk[q] = dfrcxk;
            fi[q + 1] = dfrcyi, fk[q + 1] = dfrcyk;
            fi[q + 2] = dfrczi, fk[q + 2] = dfrczk;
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
