// ck.py Version 3.2.0
template <class Ver, class IMG, class DTYP, bool SOFTCORE, bool DHAL, bool TILES>
__global__
void edisp_cu1(int n, TINKER_IMAGE_PARAMS, CountBuffer restrict nd, EnergyBuffer restrict ed,
   EnergyBuffer restrict dvdl, EnergyBuffer restrict d2vdl2, VirialBuffer restrict vd, VirialBuffer restrict dvvirdl,
   grad_prec* restrict gx, grad_prec* restrict gy, grad_prec* restrict gz, grad_prec* restrict dfvdlx,
   grad_prec* restrict dfvdly, grad_prec* restrict dfvdlz, real cut, real off, const unsigned* restrict dinfo,
   int nexclude, const int (*restrict exclude)[2], const real* restrict exclude_scale, const real* restrict x,
   const real* restrict y, const real* restrict z, const Spatial::SortedAtom* restrict sorted, int nakpl,
   const int* restrict iakpl, int niak, const int* restrict iak, const int* restrict lst,
   const Spatial::Center* restrict akc, const real* restrict csix, const real* restrict adisp, real aewald,
   const int* restrict mutg, int mutcls, DispSoft ds1, DispSoft ds2, DispHal dh)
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

   int ndtl;
   if CONSTEXPR (do_a) {
      ndtl = 0;
   }
   using ebuf_prec = EnergyBufferTraits::type;
   ebuf_prec edtl;
   if CONSTEXPR (do_e) {
      edtl = 0;
   }
   ebuf_prec dvdltl;
   if CONSTEXPR (do_dl1) {
      dvdltl = 0;
   }
   ebuf_prec d2vdl2tl;
   if CONSTEXPR (do_dl2) {
      d2vdl2tl = 0;
   }
   using vbuf_prec = VirialBufferTraits::type;
   vbuf_prec vdtlxx, vdtlyx, vdtlzx, vdtlyy, vdtlzy, vdtlzz;
   if CONSTEXPR (do_v) {
      vdtlxx = 0;
      vdtlyx = 0;
      vdtlzx = 0;
      vdtlyy = 0;
      vdtlzy = 0;
      vdtlzz = 0;
   }
   vbuf_prec dvvirdltlxx, dvvirdltlyx, dvvirdltlzx, dvvirdltlyy, dvvirdltlzy, dvvirdltlzz;
   if CONSTEXPR (do_v) {
      dvvirdltlxx = 0;
      dvvirdltlyx = 0;
      dvvirdltlzx = 0;
      dvvirdltlyy = 0;
      dvvirdltlzy = 0;
      dvvirdltlzz = 0;
   }
   real xi, yi, zi, ci, ai;
   int imutg;
   real xk, yk, zk, ck, ak;
   int kmutg;
   real gxi, gyi, gzi;
   real gxk, gyk, gzk;
   real dgxi, dgyi, dgzi;
   real dgxk, dgyk, dgzk;

   //* /
   for (int ii = ithread; ii < nexclude; ii += blockDim.x * gridDim.x) {
      if CONSTEXPR (do_g) {
         gxi = 0;
         gyi = 0;
         gzi = 0;
         gxk = 0;
         gyk = 0;
         gzk = 0;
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
      real scalea = exclude_scale[ii];

      xi = x[i];
      yi = y[i];
      zi = z[i];
      ci = csix[i];
      ai = adisp[i];
      if CONSTEXPR (SOFTCORE)
         imutg = mutg[i];
      xk = x[k];
      yk = y[k];
      zk = z[k];
      ck = csix[k];
      ak = adisp[k];
      if CONSTEXPR (SOFTCORE)
         kmutg = mutg[k];

      constexpr bool incl = true;
      constexpr int SCALE = 0;
      constexpr bool tile_local = false;
      real xr = xk - xi;
      real yr = yk - yi;
      real zr = zk - zi;
      real r2 = IMG::img2(xr, yr, zr, TINKER_IMAGE_ARGS);
      if (scaledPairWithin<DTYP>(r2, off) and incl and (not SOFTCORE or pair_mutcls(mutcls, imutg, kmutg) >= 0)) {
         int mc = SOFTCORE ? pair_mutcls(mutcls, imutg, kmutg) : 0;

         real r = REAL_SQRT(r2);
         // the same rsqrt in every kernel version (see REAL_RSQRT_V2)
         real rr1 = REAL_RSQRT_V2(r2);
         real e, de, dle, dle2, dlde;
         pair_disp<do_g, DTYP, SCALE, do_dl1, do_dl2, do_gdl, DHAL>(r, r2, rr1, scalea, aewald, ci, ai, ck, ak, mc, ds1,
            ds2, cut, off, dh, e, de, dle, dle2, dlde);
         if CONSTEXPR (do_e) {
            edtl += floatTo<ebuf_prec>(e);
            // a pair counts if its damped pair, which the tail of a hal vdW weights
            // by zero inside the vdW switch, does (edisp3.f)
            if CONSTEXPR (do_a) {
               if (scalea != 0 and e != 0 and (not DHAL or r > dh.cut))
                  ndtl += 1;
            }
         }
         if CONSTEXPR (do_g) {
            real dedx, dedy, dedz;
            de *= rr1;
            dedx = de * xr;
            dedy = de * yr;
            dedz = de * zr;
            gxi -= dedx;
            gyi -= dedy;
            gzi -= dedz;
            gxk += dedx;
            gyk += dedy;
            gzk += dedz;
            if CONSTEXPR (do_v and not tile_local) {
               vdtlxx += floatTo<vbuf_prec>(xr * dedx);
               vdtlyx += floatTo<vbuf_prec>(yr * dedx);
               vdtlzx += floatTo<vbuf_prec>(zr * dedx);
               vdtlyy += floatTo<vbuf_prec>(yr * dedy);
               vdtlzy += floatTo<vbuf_prec>(zr * dedy);
               vdtlzz += floatTo<vbuf_prec>(zr * dedz);
            }
         }
         // lambda derivatives of a mutated pair (edisp1.f)
         if CONSTEXPR (do_dl1)
            dvdltl += floatTo<ebuf_prec>(dle);
         if CONSTEXPR (do_dl2)
            d2vdl2tl += floatTo<ebuf_prec>(dle2);
         if CONSTEXPR (do_gdl) {
            pair_dlforce<true, (do_vdl and not tile_local)>(dlde * rr1, -xr, -yr, -zr, dgxi, dgyi, dgzi, dgxk, dgyk,
               dgzk, dvvirdltlxx, dvvirdltlyx, dvvirdltlzx, dvvirdltlyy, dvvirdltlzy, dvvirdltlzz);
         }
      } // end if (include)

      if CONSTEXPR (do_g) {
         atomic_add(gxi, gx, i);
         atomic_add(gyi, gy, i);
         atomic_add(gzi, gz, i);
         atomic_add(gxk, gx, k);
         atomic_add(gyk, gy, k);
         atomic_add(gzk, gz, k);
      }
      if CONSTEXPR (do_gdl) {
         atomic_add(dgxi, dfvdlx, i);
         atomic_add(dgyi, dfvdly, i);
         atomic_add(dgzi, dfvdlz, i);
         atomic_add(dgxk, dfvdlx, k);
         atomic_add(dgyk, dfvdly, k);
         atomic_add(dgzk, dfvdlz, k);
      }
   }
   // */

   for (int iw = iwarp; TILES and iw < nakpl; iw += nwarp) {
      if CONSTEXPR (do_g) {
         gxi = 0;
         gyi = 0;
         gzi = 0;
         gxk = 0;
         gyk = 0;
         gzk = 0;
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
      xi = sorted[atomi].x;
      yi = sorted[atomi].y;
      zi = sorted[atomi].z;
      ci = csix[i];
      ai = adisp[i];
      if CONSTEXPR (SOFTCORE)
         imutg = mutg[i];
      xk = sorted[atomk].x;
      yk = sorted[atomk].y;
      zk = sorted[atomk].z;
      ck = csix[k];
      ak = adisp[k];
      if CONSTEXPR (SOFTCORE)
         kmutg = mutg[k];

      unsigned int dinfo0 = dinfo[iw * WARP_SIZE + ilane];
      real xc = akc[ty].x;
      real yc = akc[ty].y;
      real zc = akc[ty].z;
      const bool ilocal = akc[ty].w != 0;
      if (ilocal) {
         real xr, yr, zr;
         xr = xi - xc;
         yr = yi - yc;
         zr = zi - zc;
         IMG::img2(xr, yr, zr, TINKER_IMAGE_ARGS);
         xi = xr;
         yi = yr;
         zi = zr;
         xr = xk - xc;
         yr = yk - yc;
         zr = zk - zc;
         IMG::img2(xr, yr, zr, TINKER_IMAGE_ARGS);
         xk = xr;
         yk = yr;
         zk = zr;
         for (int j = 0; j < WARP_SIZE; ++j) {
            int srclane = (ilane + j) & (WARP_SIZE - 1);
            bool incl = iid < kid and kid < n;
            int srcmask = 1 << srclane;
            incl = incl and (dinfo0 & srcmask) == 0;
            real scalea = 1;
            constexpr int SCALE = 1;
            constexpr bool tile_local = true;
            real xr = xk - xi;
            real yr = yk - yi;
            real zr = zk - zi;
            real r2 = (xr * xr + yr * yr + zr * zr);
            if (r2 <= off * off and incl and (not SOFTCORE or pair_mutcls(mutcls, imutg, kmutg) >= 0)) {
               int mc = SOFTCORE ? pair_mutcls(mutcls, imutg, kmutg) : 0;

               real r = REAL_SQRT(r2);
               // the same rsqrt in every kernel version (see REAL_RSQRT_V2)
               real rr1 = REAL_RSQRT_V2(r2);
               real e, de, dle, dle2, dlde;
               pair_disp<do_g, DTYP, SCALE, do_dl1, do_dl2, do_gdl, DHAL>(r, r2, rr1, scalea, aewald, ci, ai, ck, ak,
                  mc, ds1, ds2, cut, off, dh, e, de, dle, dle2, dlde);
               if CONSTEXPR (do_e) {
                  edtl += floatTo<ebuf_prec>(e);
                  // a pair counts if its damped pair, which the tail of a hal vdW weights
                  // by zero inside the vdW switch, does (edisp3.f)
                  if CONSTEXPR (do_a) {
                     if (scalea != 0 and e != 0 and (not DHAL or r > dh.cut))
                        ndtl += 1;
                  }
               }
               if CONSTEXPR (do_g) {
                  real dedx, dedy, dedz;
                  de *= rr1;
                  dedx = de * xr;
                  dedy = de * yr;
                  dedz = de * zr;
                  gxi -= dedx;
                  gyi -= dedy;
                  gzi -= dedz;
                  gxk += dedx;
                  gyk += dedy;
                  gzk += dedz;
                  if CONSTEXPR (do_v and not tile_local) {
                     vdtlxx += floatTo<vbuf_prec>(xr * dedx);
                     vdtlyx += floatTo<vbuf_prec>(yr * dedx);
                     vdtlzx += floatTo<vbuf_prec>(zr * dedx);
                     vdtlyy += floatTo<vbuf_prec>(yr * dedy);
                     vdtlzy += floatTo<vbuf_prec>(zr * dedy);
                     vdtlzz += floatTo<vbuf_prec>(zr * dedz);
                  }
               }
               // lambda derivatives of a mutated pair (edisp1.f)
               if CONSTEXPR (do_dl1)
                  dvdltl += floatTo<ebuf_prec>(dle);
               if CONSTEXPR (do_dl2)
                  d2vdl2tl += floatTo<ebuf_prec>(dle2);
               if CONSTEXPR (do_gdl) {
                  pair_dlforce<true, (do_vdl and not tile_local)>(dlde * rr1, -xr, -yr, -zr, dgxi, dgyi, dgzi, dgxk,
                     dgyk, dgzk, dvvirdltlxx, dvvirdltlyx, dvvirdltlzx, dvvirdltlyy, dvvirdltlzy, dvvirdltlzz);
               }
            } // end if (include)

            iid = __shfl_sync(ALL_LANES, iid, ilane + 1);
            xi = __shfl_sync(ALL_LANES, xi, ilane + 1);
            yi = __shfl_sync(ALL_LANES, yi, ilane + 1);
            zi = __shfl_sync(ALL_LANES, zi, ilane + 1);
            ci = __shfl_sync(ALL_LANES, ci, ilane + 1);
            ai = __shfl_sync(ALL_LANES, ai, ilane + 1);
            if CONSTEXPR (SOFTCORE)
               imutg = __shfl_sync(ALL_LANES, imutg, ilane + 1);
            if CONSTEXPR (do_g) {
               gxi = __shfl_sync(ALL_LANES, gxi, ilane + 1);
               gyi = __shfl_sync(ALL_LANES, gyi, ilane + 1);
               gzi = __shfl_sync(ALL_LANES, gzi, ilane + 1);
            }
            if CONSTEXPR (do_gdl) {
               dgxi = __shfl_sync(ALL_LANES, dgxi, ilane + 1);
               dgyi = __shfl_sync(ALL_LANES, dgyi, ilane + 1);
               dgzi = __shfl_sync(ALL_LANES, dgzi, ilane + 1);
            }
         }

         if CONSTEXPR (do_v) {
            vdtlxx += floatTo<vbuf_prec>(xi * gxi + xk * gxk);
            vdtlyx += floatTo<vbuf_prec>(yi * gxi + yk * gxk);
            vdtlzx += floatTo<vbuf_prec>(zi * gxi + zk * gxk);
            vdtlyy += floatTo<vbuf_prec>(yi * gyi + yk * gyk);
            vdtlzy += floatTo<vbuf_prec>(zi * gyi + zk * gyk);
            vdtlzz += floatTo<vbuf_prec>(zi * gzi + zk * gzk);
         }
         if CONSTEXPR (do_vdl) {
            dvvirdltlxx += floatTo<vbuf_prec>(xi * dgxi + xk * dgxk);
            dvvirdltlyx += floatTo<vbuf_prec>(yi * dgxi + yk * dgxk);
            dvvirdltlzx += floatTo<vbuf_prec>(zi * dgxi + zk * dgxk);
            dvvirdltlyy += floatTo<vbuf_prec>(yi * dgyi + yk * dgyk);
            dvvirdltlzy += floatTo<vbuf_prec>(zi * dgyi + zk * dgyk);
            dvvirdltlzz += floatTo<vbuf_prec>(zi * dgzi + zk * dgzk);
         }
      } else {
         for (int j = 0; j < WARP_SIZE; ++j) {
            int srclane = (ilane + j) & (WARP_SIZE - 1);
            bool incl = iid < kid and kid < n;
            int srcmask = 1 << srclane;
            incl = incl and (dinfo0 & srcmask) == 0;
            real scalea = 1;
            constexpr int SCALE = 1;
            constexpr bool tile_local = false;
            real xr = xk - xi;
            real yr = yk - yi;
            real zr = zk - zi;
            real r2 = IMG::img2(xr, yr, zr, TINKER_IMAGE_ARGS);
            if (r2 <= off * off and incl and (not SOFTCORE or pair_mutcls(mutcls, imutg, kmutg) >= 0)) {
               int mc = SOFTCORE ? pair_mutcls(mutcls, imutg, kmutg) : 0;

               real r = REAL_SQRT(r2);
               // the same rsqrt in every kernel version (see REAL_RSQRT_V2)
               real rr1 = REAL_RSQRT_V2(r2);
               real e, de, dle, dle2, dlde;
               pair_disp<do_g, DTYP, SCALE, do_dl1, do_dl2, do_gdl, DHAL>(r, r2, rr1, scalea, aewald, ci, ai, ck, ak,
                  mc, ds1, ds2, cut, off, dh, e, de, dle, dle2, dlde);
               if CONSTEXPR (do_e) {
                  edtl += floatTo<ebuf_prec>(e);
                  // a pair counts if its damped pair, which the tail of a hal vdW weights
                  // by zero inside the vdW switch, does (edisp3.f)
                  if CONSTEXPR (do_a) {
                     if (scalea != 0 and e != 0 and (not DHAL or r > dh.cut))
                        ndtl += 1;
                  }
               }
               if CONSTEXPR (do_g) {
                  real dedx, dedy, dedz;
                  de *= rr1;
                  dedx = de * xr;
                  dedy = de * yr;
                  dedz = de * zr;
                  gxi -= dedx;
                  gyi -= dedy;
                  gzi -= dedz;
                  gxk += dedx;
                  gyk += dedy;
                  gzk += dedz;
                  if CONSTEXPR (do_v and not tile_local) {
                     vdtlxx += floatTo<vbuf_prec>(xr * dedx);
                     vdtlyx += floatTo<vbuf_prec>(yr * dedx);
                     vdtlzx += floatTo<vbuf_prec>(zr * dedx);
                     vdtlyy += floatTo<vbuf_prec>(yr * dedy);
                     vdtlzy += floatTo<vbuf_prec>(zr * dedy);
                     vdtlzz += floatTo<vbuf_prec>(zr * dedz);
                  }
               }
               // lambda derivatives of a mutated pair (edisp1.f)
               if CONSTEXPR (do_dl1)
                  dvdltl += floatTo<ebuf_prec>(dle);
               if CONSTEXPR (do_dl2)
                  d2vdl2tl += floatTo<ebuf_prec>(dle2);
               if CONSTEXPR (do_gdl) {
                  pair_dlforce<true, (do_vdl and not tile_local)>(dlde * rr1, -xr, -yr, -zr, dgxi, dgyi, dgzi, dgxk,
                     dgyk, dgzk, dvvirdltlxx, dvvirdltlyx, dvvirdltlzx, dvvirdltlyy, dvvirdltlzy, dvvirdltlzz);
               }
            } // end if (include)

            iid = __shfl_sync(ALL_LANES, iid, ilane + 1);
            xi = __shfl_sync(ALL_LANES, xi, ilane + 1);
            yi = __shfl_sync(ALL_LANES, yi, ilane + 1);
            zi = __shfl_sync(ALL_LANES, zi, ilane + 1);
            ci = __shfl_sync(ALL_LANES, ci, ilane + 1);
            ai = __shfl_sync(ALL_LANES, ai, ilane + 1);
            if CONSTEXPR (SOFTCORE)
               imutg = __shfl_sync(ALL_LANES, imutg, ilane + 1);
            if CONSTEXPR (do_g) {
               gxi = __shfl_sync(ALL_LANES, gxi, ilane + 1);
               gyi = __shfl_sync(ALL_LANES, gyi, ilane + 1);
               gzi = __shfl_sync(ALL_LANES, gzi, ilane + 1);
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
         atomic_add(gxk, gx, k);
         atomic_add(gyk, gy, k);
         atomic_add(gzk, gz, k);
      }
      if CONSTEXPR (do_gdl) {
         atomic_add(dgxi, dfvdlx, i);
         atomic_add(dgyi, dfvdly, i);
         atomic_add(dgzi, dfvdlz, i);
         atomic_add(dgxk, dfvdlx, k);
         atomic_add(dgyk, dfvdly, k);
         atomic_add(dgzk, dfvdlz, k);
      }
   }

   for (int iw = iwarp; TILES and iw < niak; iw += nwarp) {
      if CONSTEXPR (do_g) {
         gxi = 0;
         gyi = 0;
         gzi = 0;
         gxk = 0;
         gyk = 0;
         gzk = 0;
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
      xi = sorted[atomi].x;
      yi = sorted[atomi].y;
      zi = sorted[atomi].z;
      ci = csix[i];
      ai = adisp[i];
      if CONSTEXPR (SOFTCORE)
         imutg = mutg[i];
      xk = sorted[atomk].x;
      yk = sorted[atomk].y;
      zk = sorted[atomk].z;
      ck = csix[k];
      ak = adisp[k];
      if CONSTEXPR (SOFTCORE)
         kmutg = mutg[k];

      real xc = akc[ty].x;
      real yc = akc[ty].y;
      real zc = akc[ty].z;
      const bool ilocal = akc[ty].w != 0;
      if (ilocal) {
         real xr, yr, zr;
         xr = xi - xc;
         yr = yi - yc;
         zr = zi - zc;
         IMG::img2(xr, yr, zr, TINKER_IMAGE_ARGS);
         xi = xr;
         yi = yr;
         zi = zr;
         xr = xk - xc;
         yr = yk - yc;
         zr = zk - zc;
         IMG::img2(xr, yr, zr, TINKER_IMAGE_ARGS);
         xk = xr;
         yk = yr;
         zk = zr;
         for (int j = 0; j < WARP_SIZE; ++j) {
            bool incl = atomk > 0;
            real scalea = 1;
            constexpr int SCALE = 1;
            constexpr bool tile_local = true;
            real xr = xk - xi;
            real yr = yk - yi;
            real zr = zk - zi;
            real r2 = (xr * xr + yr * yr + zr * zr);
            if (r2 <= off * off and incl and (not SOFTCORE or pair_mutcls(mutcls, imutg, kmutg) >= 0)) {
               int mc = SOFTCORE ? pair_mutcls(mutcls, imutg, kmutg) : 0;

               real r = REAL_SQRT(r2);
               // the same rsqrt in every kernel version (see REAL_RSQRT_V2)
               real rr1 = REAL_RSQRT_V2(r2);
               real e, de, dle, dle2, dlde;
               pair_disp<do_g, DTYP, SCALE, do_dl1, do_dl2, do_gdl, DHAL>(r, r2, rr1, scalea, aewald, ci, ai, ck, ak,
                  mc, ds1, ds2, cut, off, dh, e, de, dle, dle2, dlde);
               if CONSTEXPR (do_e) {
                  edtl += floatTo<ebuf_prec>(e);
                  // a pair counts if its damped pair, which the tail of a hal vdW weights
                  // by zero inside the vdW switch, does (edisp3.f)
                  if CONSTEXPR (do_a) {
                     if (scalea != 0 and e != 0 and (not DHAL or r > dh.cut))
                        ndtl += 1;
                  }
               }
               if CONSTEXPR (do_g) {
                  real dedx, dedy, dedz;
                  de *= rr1;
                  dedx = de * xr;
                  dedy = de * yr;
                  dedz = de * zr;
                  gxi -= dedx;
                  gyi -= dedy;
                  gzi -= dedz;
                  gxk += dedx;
                  gyk += dedy;
                  gzk += dedz;
                  if CONSTEXPR (do_v and not tile_local) {
                     vdtlxx += floatTo<vbuf_prec>(xr * dedx);
                     vdtlyx += floatTo<vbuf_prec>(yr * dedx);
                     vdtlzx += floatTo<vbuf_prec>(zr * dedx);
                     vdtlyy += floatTo<vbuf_prec>(yr * dedy);
                     vdtlzy += floatTo<vbuf_prec>(zr * dedy);
                     vdtlzz += floatTo<vbuf_prec>(zr * dedz);
                  }
               }
               // lambda derivatives of a mutated pair (edisp1.f)
               if CONSTEXPR (do_dl1)
                  dvdltl += floatTo<ebuf_prec>(dle);
               if CONSTEXPR (do_dl2)
                  d2vdl2tl += floatTo<ebuf_prec>(dle2);
               if CONSTEXPR (do_gdl) {
                  pair_dlforce<true, (do_vdl and not tile_local)>(dlde * rr1, -xr, -yr, -zr, dgxi, dgyi, dgzi, dgxk,
                     dgyk, dgzk, dvvirdltlxx, dvvirdltlyx, dvvirdltlzx, dvvirdltlyy, dvvirdltlzy, dvvirdltlzz);
               }
            } // end if (include)

            xi = __shfl_sync(ALL_LANES, xi, ilane + 1);
            yi = __shfl_sync(ALL_LANES, yi, ilane + 1);
            zi = __shfl_sync(ALL_LANES, zi, ilane + 1);
            ci = __shfl_sync(ALL_LANES, ci, ilane + 1);
            ai = __shfl_sync(ALL_LANES, ai, ilane + 1);
            if CONSTEXPR (SOFTCORE)
               imutg = __shfl_sync(ALL_LANES, imutg, ilane + 1);
            if CONSTEXPR (do_g) {
               gxi = __shfl_sync(ALL_LANES, gxi, ilane + 1);
               gyi = __shfl_sync(ALL_LANES, gyi, ilane + 1);
               gzi = __shfl_sync(ALL_LANES, gzi, ilane + 1);
            }
            if CONSTEXPR (do_gdl) {
               dgxi = __shfl_sync(ALL_LANES, dgxi, ilane + 1);
               dgyi = __shfl_sync(ALL_LANES, dgyi, ilane + 1);
               dgzi = __shfl_sync(ALL_LANES, dgzi, ilane + 1);
            }
         }

         if CONSTEXPR (do_v) {
            vdtlxx += floatTo<vbuf_prec>(xi * gxi + xk * gxk);
            vdtlyx += floatTo<vbuf_prec>(yi * gxi + yk * gxk);
            vdtlzx += floatTo<vbuf_prec>(zi * gxi + zk * gxk);
            vdtlyy += floatTo<vbuf_prec>(yi * gyi + yk * gyk);
            vdtlzy += floatTo<vbuf_prec>(zi * gyi + zk * gyk);
            vdtlzz += floatTo<vbuf_prec>(zi * gzi + zk * gzk);
         }
         if CONSTEXPR (do_vdl) {
            dvvirdltlxx += floatTo<vbuf_prec>(xi * dgxi + xk * dgxk);
            dvvirdltlyx += floatTo<vbuf_prec>(yi * dgxi + yk * dgxk);
            dvvirdltlzx += floatTo<vbuf_prec>(zi * dgxi + zk * dgxk);
            dvvirdltlyy += floatTo<vbuf_prec>(yi * dgyi + yk * dgyk);
            dvvirdltlzy += floatTo<vbuf_prec>(zi * dgyi + zk * dgyk);
            dvvirdltlzz += floatTo<vbuf_prec>(zi * dgzi + zk * dgzk);
         }
      } else {
         for (int j = 0; j < WARP_SIZE; ++j) {
            bool incl = atomk > 0;
            real scalea = 1;
            constexpr int SCALE = 1;
            constexpr bool tile_local = false;
            real xr = xk - xi;
            real yr = yk - yi;
            real zr = zk - zi;
            real r2 = IMG::img2(xr, yr, zr, TINKER_IMAGE_ARGS);
            if (r2 <= off * off and incl and (not SOFTCORE or pair_mutcls(mutcls, imutg, kmutg) >= 0)) {
               int mc = SOFTCORE ? pair_mutcls(mutcls, imutg, kmutg) : 0;

               real r = REAL_SQRT(r2);
               // the same rsqrt in every kernel version (see REAL_RSQRT_V2)
               real rr1 = REAL_RSQRT_V2(r2);
               real e, de, dle, dle2, dlde;
               pair_disp<do_g, DTYP, SCALE, do_dl1, do_dl2, do_gdl, DHAL>(r, r2, rr1, scalea, aewald, ci, ai, ck, ak,
                  mc, ds1, ds2, cut, off, dh, e, de, dle, dle2, dlde);
               if CONSTEXPR (do_e) {
                  edtl += floatTo<ebuf_prec>(e);
                  // a pair counts if its damped pair, which the tail of a hal vdW weights
                  // by zero inside the vdW switch, does (edisp3.f)
                  if CONSTEXPR (do_a) {
                     if (scalea != 0 and e != 0 and (not DHAL or r > dh.cut))
                        ndtl += 1;
                  }
               }
               if CONSTEXPR (do_g) {
                  real dedx, dedy, dedz;
                  de *= rr1;
                  dedx = de * xr;
                  dedy = de * yr;
                  dedz = de * zr;
                  gxi -= dedx;
                  gyi -= dedy;
                  gzi -= dedz;
                  gxk += dedx;
                  gyk += dedy;
                  gzk += dedz;
                  if CONSTEXPR (do_v and not tile_local) {
                     vdtlxx += floatTo<vbuf_prec>(xr * dedx);
                     vdtlyx += floatTo<vbuf_prec>(yr * dedx);
                     vdtlzx += floatTo<vbuf_prec>(zr * dedx);
                     vdtlyy += floatTo<vbuf_prec>(yr * dedy);
                     vdtlzy += floatTo<vbuf_prec>(zr * dedy);
                     vdtlzz += floatTo<vbuf_prec>(zr * dedz);
                  }
               }
               // lambda derivatives of a mutated pair (edisp1.f)
               if CONSTEXPR (do_dl1)
                  dvdltl += floatTo<ebuf_prec>(dle);
               if CONSTEXPR (do_dl2)
                  d2vdl2tl += floatTo<ebuf_prec>(dle2);
               if CONSTEXPR (do_gdl) {
                  pair_dlforce<true, (do_vdl and not tile_local)>(dlde * rr1, -xr, -yr, -zr, dgxi, dgyi, dgzi, dgxk,
                     dgyk, dgzk, dvvirdltlxx, dvvirdltlyx, dvvirdltlzx, dvvirdltlyy, dvvirdltlzy, dvvirdltlzz);
               }
            } // end if (include)

            xi = __shfl_sync(ALL_LANES, xi, ilane + 1);
            yi = __shfl_sync(ALL_LANES, yi, ilane + 1);
            zi = __shfl_sync(ALL_LANES, zi, ilane + 1);
            ci = __shfl_sync(ALL_LANES, ci, ilane + 1);
            ai = __shfl_sync(ALL_LANES, ai, ilane + 1);
            if CONSTEXPR (SOFTCORE)
               imutg = __shfl_sync(ALL_LANES, imutg, ilane + 1);
            if CONSTEXPR (do_g) {
               gxi = __shfl_sync(ALL_LANES, gxi, ilane + 1);
               gyi = __shfl_sync(ALL_LANES, gyi, ilane + 1);
               gzi = __shfl_sync(ALL_LANES, gzi, ilane + 1);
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
         atomic_add(gxk, gx, k);
         atomic_add(gyk, gy, k);
         atomic_add(gzk, gz, k);
      }
      if CONSTEXPR (do_gdl) {
         atomic_add(dgxi, dfvdlx, i);
         atomic_add(dgyi, dfvdly, i);
         atomic_add(dgzi, dfvdlz, i);
         atomic_add(dgxk, dfvdlx, k);
         atomic_add(dgyk, dfvdly, k);
         atomic_add(dgzk, dfvdlz, k);
      }
   }

   if CONSTEXPR (do_a) {
      atomic_add(ndtl, nd, ithread);
   }
   if CONSTEXPR (do_e) {
      atomic_add(edtl, ed, ithread);
   }
   if CONSTEXPR (do_dl1) {
      atomic_add(dvdltl, dvdl, ithread);
   }
   if CONSTEXPR (do_dl2) {
      atomic_add(d2vdl2tl, d2vdl2, ithread);
   }
   if CONSTEXPR (do_v) {
      atomic_add(vdtlxx, vdtlyx, vdtlzx, vdtlyy, vdtlzy, vdtlzz, vd, ithread);
   }
   if CONSTEXPR (do_vdl) {
      atomic_add(dvvirdltlxx, dvvirdltlyx, dvvirdltlzx, dvvirdltlyy, dvvirdltlzy, dvvirdltlzz, dvvirdl, ithread);
   }
}

// The pairs of edisp_cu1 within the cutoff but for the scaled ones, for tilePairs_cu1.
template <class Ver, class DTYP, bool SOFTCORE, bool DHAL>
struct EdispTerm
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
   static constexpr int NQ = 3 + 3 * do_gdl;
   static constexpr int NB = 3;

   grad_prec* gx;
   grad_prec* gy;
   grad_prec* gz;
   grad_prec* dfvdlx;
   grad_prec* dfvdly;
   grad_prec* dfvdlz;
   real cut;
   real off;
   const real* csix;
   const real* adisp;
   real aewald;
   const int* mutg;
   int mutcls;
   DispSoft ds1;
   DispSoft ds2;
   DispHal dh;

   struct alignas(16) Atom
   {
      real x, y, z;
      real c, a;
      union
      {
         real r;
         int i;
      } opt[(SOFTCORE) > 0 ? (SOFTCORE) : 1];
   };

   __device__
   void load(int i, int atomi, Atom& restrict a) const
   {
      a.c = csix[i];
      a.a = adisp[i];
      int iopt = 0;
      if CONSTEXPR (SOFTCORE) {
         a.opt[iopt].i = mutg[i];
      }
   }

   __device__
   bool pairLive(const Atom& ti, const Atom& tk) const
   {
      int imutg = 0, kmutg = 0;
      int iopt = 0;
      if CONSTEXPR (SOFTCORE) {
         imutg = ti.opt[iopt].i;
         kmutg = tk.opt[iopt].i;
      }
      return not SOFTCORE or pair_mutcls(mutcls, imutg, kmutg) >= 0;
   }

   __device__
   int pair(real r2, real xr, real yr, real zr, const Atom& ti, const Atom& tk, TileEnergy& restrict energy,
      real (&restrict fi)[NQ], real (&restrict fk)[NQ]) const
   {
      constexpr bool tile_local = true; // tilePairs_cu1 has the virial from the forces
      constexpr int SCALE = 1;
      using ebuf_prec = real;
      constexpr real scalea = 1;
      real ci = ti.c, ai = ti.a;
      real ck = tk.c, ak = tk.a;
      int imutg = 0, kmutg = 0;
      int iopt = 0;
      if CONSTEXPR (SOFTCORE) {
         imutg = ti.opt[iopt].i;
         kmutg = tk.opt[iopt].i;
      }
      real gxi = 0, gyi = 0, gzi = 0;
      real gxk = 0, gyk = 0, gzk = 0;
      real dgxi = 0, dgyi = 0, dgzi = 0;
      real dgxk = 0, dgyk = 0, dgzk = 0;
      int ndtl = 0;
      real edtl = 0;
      real dvdltl = 0;
      real d2vdl2tl = 0;
      real dvvirdltlxx = 0, dvvirdltlyx = 0, dvvirdltlzx = 0, dvvirdltlyy = 0, dvvirdltlzy = 0, dvvirdltlzz = 0;

      int mc = SOFTCORE ? pair_mutcls(mutcls, imutg, kmutg) : 0;

      real r = REAL_SQRT(r2);
      // the same rsqrt in every kernel version (see REAL_RSQRT_V2)
      real rr1 = REAL_RSQRT_V2(r2);
      real e, de, dle, dle2, dlde;
      pair_disp<do_g, DTYP, SCALE, do_dl1, do_dl2, do_gdl, DHAL>(r, r2, rr1, scalea, aewald, ci, ai, ck, ak, mc, ds1,
         ds2, cut, off, dh, e, de, dle, dle2, dlde);
      if CONSTEXPR (do_e) {
         edtl += floatTo<ebuf_prec>(e);
         // a pair counts if its damped pair, which the tail of a hal vdW weights
         // by zero inside the vdW switch, does (edisp3.f)
         if CONSTEXPR (do_a) {
            if (scalea != 0 and e != 0 and (not DHAL or r > dh.cut))
               ndtl += 1;
         }
      }
      if CONSTEXPR (do_g) {
         real dedx, dedy, dedz;
         de *= rr1;
         dedx = de * xr;
         dedy = de * yr;
         dedz = de * zr;
         gxi -= dedx;
         gyi -= dedy;
         gzi -= dedz;
         gxk += dedx;
         gyk += dedy;
         gzk += dedz;
      }
      // lambda derivatives of a mutated pair (edisp1.f)
      if CONSTEXPR (do_dl1)
         dvdltl += floatTo<ebuf_prec>(dle);
      if CONSTEXPR (do_dl2)
         d2vdl2tl += floatTo<ebuf_prec>(dle2);
      if CONSTEXPR (do_gdl) {
         pair_dlforce<true, (do_vdl and not tile_local)>(dlde * rr1, -xr, -yr, -zr, dgxi, dgyi, dgzi, dgxk, dgyk, dgzk,
            dvvirdltlxx, dvvirdltlyx, dvvirdltlzx, dvvirdltlyy, dvvirdltlzy, dvvirdltlzz);
      }

      energy.e = edtl;
      energy.dl = dvdltl;
      energy.d2l = d2vdl2tl;
      if CONSTEXPR (do_g) {
         fi[0] = gxi, fk[0] = gxk;
         fi[1] = gyi, fk[1] = gyk;
         fi[2] = gzi, fk[2] = gzk;
         int q = 3;
         if CONSTEXPR (do_gdl) {
            fi[q] = dgxi, fk[q] = dgxk;
            fi[q + 1] = dgyi, fk[q + 1] = dgyk;
            fi[q + 2] = dgzi, fk[q + 2] = dgzk;
         }
      }
      return ndtl;
   }

   __device__
   static constexpr real scale(int)
   {
      return TILE_SCALE_WEAK;
   }

   __device__
   void add(int i, const real* restrict frc) const
   {
      atomic_add(frc[0], gx, i);
      atomic_add(frc[1], gy, i);
      atomic_add(frc[2], gz, i);
      int q = 3;
      bool any = false;
      for (int j = NB; j < NQ; ++j)
         any = any or frc[j] != 0;
      if (not any)
         return;
      if CONSTEXPR (do_gdl) {
         atomic_add(frc[q], dfvdlx, i);
         atomic_add(frc[q + 1], dfvdly, i);
         atomic_add(frc[q + 2], dfvdlz, i);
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
      constexpr int q = do_gdl ? 3 : 0;
      return make_real3(frc[q], frc[q + 1], frc[q + 2]);
   }
};
