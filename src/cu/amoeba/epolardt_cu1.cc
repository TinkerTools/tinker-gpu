// ck.py Version 3.2.0
template <class Ver, class ETYP, bool CFLX, bool TILES>
__global__
void epolardt_cu1(int n, TINKER_IMAGE_PARAMS, CountBuffer restrict nep, EnergyBuffer restrict ep,
   VirialBuffer restrict vep, VirialBuffer restrict dvep, grad_prec* restrict gx, grad_prec* restrict gy,
   grad_prec* restrict gz, grad_prec* restrict dgx, grad_prec* restrict dgy, grad_prec* restrict dgz, real off,
   const unsigned* restrict mdpuinfo, int nexclude, const int (*restrict exclude)[2],
   const real (*restrict exclude_scale)[4], const real* restrict x, const real* restrict y, const real* restrict z,
   const Spatial::SortedAtom* restrict sorted, int nakpl, const int* restrict iakpl, int niak, const int* restrict iak,
   const int* restrict lst, const Spatial::Center* restrict akc, real (*restrict ufld)[3], real (*restrict dufld)[6],
   const real (*restrict rpole)[10], const real (*restrict uind)[3], const real (*restrict uinp)[3], real f,
   real aewald, real wa, real wb, const int* restrict grp, RdtMask live, real* restrict pot)
{
   using d::jpolar;
   using d::njpolar;
   using d::pdamp;
   using d::thlval;
   constexpr bool do_e = Ver::e;
   constexpr bool do_a = Ver::a;
   constexpr bool do_g = Ver::g;
   constexpr bool do_v = Ver::v;
   constexpr bool do_gdl = Ver::g_dlmda;
   constexpr bool do_vdl = Ver::v_dlmda;
   const int ithread = threadIdx.x + blockIdx.x * blockDim.x;
   const int iwarp = ithread / WARP_SIZE;
   const int nwarp = blockDim.x * gridDim.x / WARP_SIZE;
   const int ilane = threadIdx.x & (WARP_SIZE - 1);

   int neptl;
   if CONSTEXPR (do_a) {
      neptl = 0;
   }
   using ebuf_prec = EnergyBufferTraits::type;
   ebuf_prec eptl;
   if CONSTEXPR (do_e) {
      eptl = 0;
   }
   using vbuf_prec = VirialBufferTraits::type;
   vbuf_prec veptlxx, veptlyx, veptlzx, veptlyy, veptlzy, veptlzz;
   if CONSTEXPR (do_v) {
      veptlxx = 0;
      veptlyx = 0;
      veptlzx = 0;
      veptlyy = 0;
      veptlzy = 0;
      veptlzz = 0;
   }
   vbuf_prec dveptlxx, dveptlyx, dveptlzx, dveptlyy, dveptlzy, dveptlzz;
   if CONSTEXPR (do_v) {
      dveptlxx = 0;
      dveptlyx = 0;
      dveptlzx = 0;
      dveptlyy = 0;
      dveptlzy = 0;
      dveptlzz = 0;
   }
   __shared__ real xi[BLOCK_DIM], yi[BLOCK_DIM], zi[BLOCK_DIM], ci[BLOCK_DIM], dix[BLOCK_DIM], diy[BLOCK_DIM],
      diz[BLOCK_DIM], qixx[BLOCK_DIM], qixy[BLOCK_DIM], qixz[BLOCK_DIM], qiyy[BLOCK_DIM], qiyz[BLOCK_DIM],
      qizz[BLOCK_DIM], uidx[BLOCK_DIM], uidy[BLOCK_DIM], uidz[BLOCK_DIM], uipx[BLOCK_DIM], uipy[BLOCK_DIM],
      uipz[BLOCK_DIM], pdi[BLOCK_DIM];
   __shared__ int jpi[BLOCK_DIM], gi[BLOCK_DIM];
   __shared__ real xk[BLOCK_DIM], yk[BLOCK_DIM], zk[BLOCK_DIM], dkx[BLOCK_DIM], dky[BLOCK_DIM], dkz[BLOCK_DIM],
      ukdx[BLOCK_DIM], ukdy[BLOCK_DIM], ukdz[BLOCK_DIM], ukpx[BLOCK_DIM], ukpy[BLOCK_DIM], ukpz[BLOCK_DIM];
   real ck, qkxx, qkxy, qkxz, qkyy, qkyz, qkzz, pdk;
   int jpk, gk;
   real frcxi, frcyi, frczi, ufld0i, ufld1i, ufld2i, dufld0i, dufld1i, dufld2i, dufld3i, dufld4i, dufld5i, poti;
   real frcxk, frcyk, frczk, ufld0k, ufld1k, ufld2k, dufld0k, dufld1k, dufld2k, dufld3k, dufld4k, dufld5k, potk;

   //* /
   for (int ii = ithread; ii < nexclude; ii += blockDim.x * gridDim.x) {
      const int klane = threadIdx.x;
      if CONSTEXPR (do_g) {
         frcxi = 0;
         frcyi = 0;
         frczi = 0;
         ufld0i = 0;
         ufld1i = 0;
         ufld2i = 0;
         dufld0i = 0;
         dufld1i = 0;
         dufld2i = 0;
         dufld3i = 0;
         dufld4i = 0;
         dufld5i = 0;
         if CONSTEXPR (CFLX)
            poti = 0;
         frcxk = 0;
         frcyk = 0;
         frczk = 0;
         ufld0k = 0;
         ufld1k = 0;
         ufld2k = 0;
         dufld0k = 0;
         dufld1k = 0;
         dufld2k = 0;
         dufld3k = 0;
         dufld4k = 0;
         dufld5k = 0;
         if CONSTEXPR (CFLX)
            potk = 0;
      }

      int i = exclude[ii][0];
      int k = exclude[ii][1];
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
      xk[threadIdx.x] = x[k];
      yk[threadIdx.x] = y[k];
      zk[threadIdx.x] = z[k];
      dkx[threadIdx.x] = rpole[k][MPL_PME_X];
      dky[threadIdx.x] = rpole[k][MPL_PME_Y];
      dkz[threadIdx.x] = rpole[k][MPL_PME_Z];
      ukdx[threadIdx.x] = uind[k][0];
      ukdy[threadIdx.x] = uind[k][1];
      ukdz[threadIdx.x] = uind[k][2];
      ukpx[threadIdx.x] = uinp[k][0];
      ukpy[threadIdx.x] = uinp[k][1];
      ukpz[threadIdx.x] = uinp[k][2];
      ck = rpole[k][MPL_PME_0];
      qkxx = rpole[k][MPL_PME_XX];
      qkxy = rpole[k][MPL_PME_XY];
      qkxz = rpole[k][MPL_PME_XZ];
      qkyy = rpole[k][MPL_PME_YY];
      qkyz = rpole[k][MPL_PME_YZ];
      qkzz = rpole[k][MPL_PME_ZZ];
      pdk = pdamp[k];
      jpk = jpolar[k];
      gk = (grp ? grp[k] : 0);

      constexpr bool incl = true;
      constexpr int SCALE = 0;
      constexpr bool tile_local = false;
      real xr = xk[threadIdx.x] - xi[klane];
      real yr = yk[threadIdx.x] - yi[klane];
      real zr = zk[threadIdx.x] - zi[klane];
      real r2 = image2(xr, yr, zr);
      // a pair with a dead group has no multipole or induced dipole;
      // grp is null when every group is live
      if (scaledPairWithin<ETYP>(r2, off) and incl and (not grp or grpPairLive(live, gi[klane], gk))) {
         real pga = thlval[njpolar * jpi[klane] + jpk];
         auto part = [&](auto etyp) {
            real e, edamp, vxx, vyx, vzx, vyy, vzy, vzz;
            real pota, potb;
            pair_polar_v2<Ver, decltype(etyp), CFLX>(  //
               r2, xr, yr, zr, scaleb, scalec, scaled, //
               ci[klane], dix[klane], diy[klane], diz[klane], qixx[klane], qixy[klane], qixz[klane], qiyy[klane],
               qiyz[klane], qizz[klane], uidx[klane], uidy[klane], uidz[klane], uipx[klane], uipy[klane], uipz[klane],
               pdi[klane], pga, //
               ck, dkx[threadIdx.x], dky[threadIdx.x], dkz[threadIdx.x], qkxx, qkxy, qkxz, qkyy, qkyz, qkzz,
               ukdx[threadIdx.x], ukdy[threadIdx.x], ukdz[threadIdx.x], ukpx[threadIdx.x], ukpy[threadIdx.x],
               ukpz[threadIdx.x], pdk, //
               f, aewald,              //
               frcxi, frcyi, frczi, frcxk, frcyk, frczk, ufld0i, ufld1i, ufld2i, ufld0k, ufld1k, ufld2k, dufld0i,
               dufld1i, dufld2i, dufld3i, dufld4i, dufld5i, dufld0k, dufld1k, dufld2k, dufld3k, dufld4k, dufld5k, //
               e, edamp, vxx, vyx, vzx, vyy, vzy, vzz, &pota, &potb);
            if CONSTEXPR (do_e) {
               eptl += floatTo<ebuf_prec>(wa * e);
               if CONSTEXPR (do_a and not eq<decltype(etyp), EWALD_LESS_COULOMB>()) {
                  if (scalec != 0 and edamp != 0) // pscale != 0
                     neptl += 1;
               }
            }
            if CONSTEXPR (do_v and not tile_local) {
               veptlxx += floatTo<vbuf_prec>(wa * vxx);
               veptlyx += floatTo<vbuf_prec>(wa * vyx);
               veptlzx += floatTo<vbuf_prec>(wa * vzx);
               veptlyy += floatTo<vbuf_prec>(wa * vyy);
               veptlzy += floatTo<vbuf_prec>(wa * vzy);
               veptlzz += floatTo<vbuf_prec>(wa * vzz);
               if CONSTEXPR (do_vdl) {
                  dveptlxx += floatTo<vbuf_prec>(wb * vxx);
                  dveptlyx += floatTo<vbuf_prec>(wb * vyx);
                  dveptlzx += floatTo<vbuf_prec>(wb * vzx);
                  dveptlyy += floatTo<vbuf_prec>(wb * vyy);
                  dveptlzy += floatTo<vbuf_prec>(wb * vzy);
                  dveptlzz += floatTo<vbuf_prec>(wb * vzz);
               }
            }
            // the unweighted flux potential of the pass, which dcfluxGroup weighs
            if CONSTEXPR (CFLX) {
               poti += pota;
               potk += potb;
            }
         };
         if CONSTEXPR (SCALE == 1) {
            part(ETYP());
         } else {
            // the pair at its scales, and what the mesh has of it less that at full strength
            part(NON_EWALD());
            if CONSTEXPR (eq<ETYP, EWALD>())
               part(EWALD_LESS_COULOMB());
         }
      } // end if (include)

      if CONSTEXPR (do_g) {
         atomic_add(wa * frcxi, gx, i);
         if CONSTEXPR (do_gdl)
            atomic_add(wb * frcxi, dgx, i);
         atomic_add(wa * frcyi, gy, i);
         if CONSTEXPR (do_gdl)
            atomic_add(wb * frcyi, dgy, i);
         atomic_add(wa * frczi, gz, i);
         if CONSTEXPR (do_gdl)
            atomic_add(wb * frczi, dgz, i);
         atomic_add(ufld0i, &ufld[i][0]);
         atomic_add(ufld1i, &ufld[i][1]);
         atomic_add(ufld2i, &ufld[i][2]);
         atomic_add(dufld0i, &dufld[i][0]);
         atomic_add(dufld1i, &dufld[i][1]);
         atomic_add(dufld2i, &dufld[i][2]);
         atomic_add(dufld3i, &dufld[i][3]);
         atomic_add(dufld4i, &dufld[i][4]);
         atomic_add(dufld5i, &dufld[i][5]);
         if CONSTEXPR (CFLX)
            atomic_add(poti, pot, i);
         atomic_add(wa * frcxk, gx, k);
         if CONSTEXPR (do_gdl)
            atomic_add(wb * frcxk, dgx, k);
         atomic_add(wa * frcyk, gy, k);
         if CONSTEXPR (do_gdl)
            atomic_add(wb * frcyk, dgy, k);
         atomic_add(wa * frczk, gz, k);
         if CONSTEXPR (do_gdl)
            atomic_add(wb * frczk, dgz, k);
         atomic_add(ufld0k, &ufld[k][0]);
         atomic_add(ufld1k, &ufld[k][1]);
         atomic_add(ufld2k, &ufld[k][2]);
         atomic_add(dufld0k, &dufld[k][0]);
         atomic_add(dufld1k, &dufld[k][1]);
         atomic_add(dufld2k, &dufld[k][2]);
         atomic_add(dufld3k, &dufld[k][3]);
         atomic_add(dufld4k, &dufld[k][4]);
         atomic_add(dufld5k, &dufld[k][5]);
         if CONSTEXPR (CFLX)
            atomic_add(potk, pot, k);
      }
   }
   // */

   for (int iw = iwarp; TILES and iw < nakpl; iw += nwarp) {
      if CONSTEXPR (do_g) {
         frcxi = 0;
         frcyi = 0;
         frczi = 0;
         ufld0i = 0;
         ufld1i = 0;
         ufld2i = 0;
         dufld0i = 0;
         dufld1i = 0;
         dufld2i = 0;
         dufld3i = 0;
         dufld4i = 0;
         dufld5i = 0;
         if CONSTEXPR (CFLX)
            poti = 0;
         frcxk = 0;
         frcyk = 0;
         frczk = 0;
         ufld0k = 0;
         ufld1k = 0;
         ufld2k = 0;
         dufld0k = 0;
         dufld1k = 0;
         dufld2k = 0;
         dufld3k = 0;
         dufld4k = 0;
         dufld5k = 0;
         if CONSTEXPR (CFLX)
            potk = 0;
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
      uidx[threadIdx.x] = uind[i][0];
      uidy[threadIdx.x] = uind[i][1];
      uidz[threadIdx.x] = uind[i][2];
      uipx[threadIdx.x] = uinp[i][0];
      uipy[threadIdx.x] = uinp[i][1];
      uipz[threadIdx.x] = uinp[i][2];
      pdi[threadIdx.x] = pdamp[i];
      jpi[threadIdx.x] = jpolar[i];
      gi[threadIdx.x] = (grp ? grp[i] : 0);
      xk[threadIdx.x] = sorted[atomk].x;
      yk[threadIdx.x] = sorted[atomk].y;
      zk[threadIdx.x] = sorted[atomk].z;
      dkx[threadIdx.x] = rpole[k][MPL_PME_X];
      dky[threadIdx.x] = rpole[k][MPL_PME_Y];
      dkz[threadIdx.x] = rpole[k][MPL_PME_Z];
      ukdx[threadIdx.x] = uind[k][0];
      ukdy[threadIdx.x] = uind[k][1];
      ukdz[threadIdx.x] = uind[k][2];
      ukpx[threadIdx.x] = uinp[k][0];
      ukpy[threadIdx.x] = uinp[k][1];
      ukpz[threadIdx.x] = uinp[k][2];
      ck = rpole[k][MPL_PME_0];
      qkxx = rpole[k][MPL_PME_XX];
      qkxy = rpole[k][MPL_PME_XY];
      qkxz = rpole[k][MPL_PME_XZ];
      qkyy = rpole[k][MPL_PME_YY];
      qkyz = rpole[k][MPL_PME_YZ];
      qkzz = rpole[k][MPL_PME_ZZ];
      pdk = pdamp[k];
      jpk = jpolar[k];
      gk = (grp ? grp[k] : 0);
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
            real scaleb = 1;
            real scalec = 1;
            real scaled = 1;
            constexpr int SCALE = 1;
            constexpr bool tile_local = true;
            real xr = xk[threadIdx.x] - xi[klane];
            real yr = yk[threadIdx.x] - yi[klane];
            real zr = zk[threadIdx.x] - zi[klane];
            real r2 = (xr * xr + yr * yr + zr * zr);
            // a pair with a dead group has no multipole or induced dipole;
            // grp is null when every group is live
            if (r2 <= off * off and incl and (not grp or grpPairLive(live, gi[klane], gk))) {
               real pga = thlval[njpolar * jpi[klane] + jpk];
               auto part = [&](auto etyp) {
                  real e, edamp, vxx, vyx, vzx, vyy, vzy, vzz;
                  real pota, potb;
                  pair_polar_v2<Ver, decltype(etyp), CFLX>(  //
                     r2, xr, yr, zr, scaleb, scalec, scaled, //
                     ci[klane], dix[klane], diy[klane], diz[klane], qixx[klane], qixy[klane], qixz[klane], qiyy[klane],
                     qiyz[klane], qizz[klane], uidx[klane], uidy[klane], uidz[klane], uipx[klane], uipy[klane],
                     uipz[klane], pdi[klane], pga, //
                     ck, dkx[threadIdx.x], dky[threadIdx.x], dkz[threadIdx.x], qkxx, qkxy, qkxz, qkyy, qkyz, qkzz,
                     ukdx[threadIdx.x], ukdy[threadIdx.x], ukdz[threadIdx.x], ukpx[threadIdx.x], ukpy[threadIdx.x],
                     ukpz[threadIdx.x], pdk, //
                     f, aewald,              //
                     frcxi, frcyi, frczi, frcxk, frcyk, frczk, ufld0i, ufld1i, ufld2i, ufld0k, ufld1k, ufld2k, dufld0i,
                     dufld1i, dufld2i, dufld3i, dufld4i, dufld5i, dufld0k, dufld1k, dufld2k, dufld3k, dufld4k,
                     dufld5k, //
                     e, edamp, vxx, vyx, vzx, vyy, vzy, vzz, &pota, &potb);
                  if CONSTEXPR (do_e) {
                     eptl += floatTo<ebuf_prec>(wa * e);
                     if CONSTEXPR (do_a and not eq<decltype(etyp), EWALD_LESS_COULOMB>()) {
                        if (scalec != 0 and edamp != 0) // pscale != 0
                           neptl += 1;
                     }
                  }
                  if CONSTEXPR (do_v and not tile_local) {
                     veptlxx += floatTo<vbuf_prec>(wa * vxx);
                     veptlyx += floatTo<vbuf_prec>(wa * vyx);
                     veptlzx += floatTo<vbuf_prec>(wa * vzx);
                     veptlyy += floatTo<vbuf_prec>(wa * vyy);
                     veptlzy += floatTo<vbuf_prec>(wa * vzy);
                     veptlzz += floatTo<vbuf_prec>(wa * vzz);
                     if CONSTEXPR (do_vdl) {
                        dveptlxx += floatTo<vbuf_prec>(wb * vxx);
                        dveptlyx += floatTo<vbuf_prec>(wb * vyx);
                        dveptlzx += floatTo<vbuf_prec>(wb * vzx);
                        dveptlyy += floatTo<vbuf_prec>(wb * vyy);
                        dveptlzy += floatTo<vbuf_prec>(wb * vzy);
                        dveptlzz += floatTo<vbuf_prec>(wb * vzz);
                     }
                  }
                  // the unweighted flux potential of the pass, which dcfluxGroup weighs
                  if CONSTEXPR (CFLX) {
                     poti += pota;
                     potk += potb;
                  }
               };
               if CONSTEXPR (SCALE == 1) {
                  part(ETYP());
               } else {
                  // the pair at its scales, and what the mesh has of it less that at full strength
                  part(NON_EWALD());
                  if CONSTEXPR (eq<ETYP, EWALD>())
                     part(EWALD_LESS_COULOMB());
               }
            } // end if (include)

            iid = __shfl_sync(ALL_LANES, iid, ilane + 1);
            if CONSTEXPR (do_g) {
               frcxi = __shfl_sync(ALL_LANES, frcxi, ilane + 1);
               frcyi = __shfl_sync(ALL_LANES, frcyi, ilane + 1);
               frczi = __shfl_sync(ALL_LANES, frczi, ilane + 1);
               ufld0i = __shfl_sync(ALL_LANES, ufld0i, ilane + 1);
               ufld1i = __shfl_sync(ALL_LANES, ufld1i, ilane + 1);
               ufld2i = __shfl_sync(ALL_LANES, ufld2i, ilane + 1);
               dufld0i = __shfl_sync(ALL_LANES, dufld0i, ilane + 1);
               dufld1i = __shfl_sync(ALL_LANES, dufld1i, ilane + 1);
               dufld2i = __shfl_sync(ALL_LANES, dufld2i, ilane + 1);
               dufld3i = __shfl_sync(ALL_LANES, dufld3i, ilane + 1);
               dufld4i = __shfl_sync(ALL_LANES, dufld4i, ilane + 1);
               dufld5i = __shfl_sync(ALL_LANES, dufld5i, ilane + 1);
               if CONSTEXPR (CFLX)
                  poti = __shfl_sync(ALL_LANES, poti, ilane + 1);
            }
         }

         if CONSTEXPR (do_v) {
            veptlxx += floatTo<vbuf_prec>(wa * (xi[threadIdx.x] * frcxi + xk[threadIdx.x] * frcxk));
            veptlyx += floatTo<vbuf_prec>(wa
               * (0.5f
                  * (yi[threadIdx.x] * frcxi + yk[threadIdx.x] * frcxk + xi[threadIdx.x] * frcyi
                     + xk[threadIdx.x] * frcyk)));
            veptlzx += floatTo<vbuf_prec>(wa
               * (0.5f
                  * (zi[threadIdx.x] * frcxi + zk[threadIdx.x] * frcxk + xi[threadIdx.x] * frczi
                     + xk[threadIdx.x] * frczk)));
            veptlyy += floatTo<vbuf_prec>(wa * (yi[threadIdx.x] * frcyi + yk[threadIdx.x] * frcyk));
            veptlzy += floatTo<vbuf_prec>(wa
               * (0.5f
                  * (zi[threadIdx.x] * frcyi + zk[threadIdx.x] * frcyk + yi[threadIdx.x] * frczi
                     + yk[threadIdx.x] * frczk)));
            veptlzz += floatTo<vbuf_prec>(wa * (zi[threadIdx.x] * frczi + zk[threadIdx.x] * frczk));
         }
         if CONSTEXPR (do_vdl) {
            dveptlxx += floatTo<vbuf_prec>(wb * (xi[threadIdx.x] * frcxi + xk[threadIdx.x] * frcxk));
            dveptlyx += floatTo<vbuf_prec>(wb
               * (0.5f
                  * (yi[threadIdx.x] * frcxi + yk[threadIdx.x] * frcxk + xi[threadIdx.x] * frcyi
                     + xk[threadIdx.x] * frcyk)));
            dveptlzx += floatTo<vbuf_prec>(wb
               * (0.5f
                  * (zi[threadIdx.x] * frcxi + zk[threadIdx.x] * frcxk + xi[threadIdx.x] * frczi
                     + xk[threadIdx.x] * frczk)));
            dveptlyy += floatTo<vbuf_prec>(wb * (yi[threadIdx.x] * frcyi + yk[threadIdx.x] * frcyk));
            dveptlzy += floatTo<vbuf_prec>(wb
               * (0.5f
                  * (zi[threadIdx.x] * frcyi + zk[threadIdx.x] * frcyk + yi[threadIdx.x] * frczi
                     + yk[threadIdx.x] * frczk)));
            dveptlzz += floatTo<vbuf_prec>(wb * (zi[threadIdx.x] * frczi + zk[threadIdx.x] * frczk));
         }
      } else {
         for (int j = 0; j < WARP_SIZE; ++j) {
            int srclane = (ilane + j) & (WARP_SIZE - 1);
            int klane = srclane + threadIdx.x - ilane;
            bool incl = iid < kid and kid < n;
            int srcmask = 1 << srclane;
            incl = incl and (mdpuinfo0 & srcmask) == 0;
            real scaleb = 1;
            real scalec = 1;
            real scaled = 1;
            constexpr int SCALE = 1;
            constexpr bool tile_local = false;
            real xr = xk[threadIdx.x] - xi[klane];
            real yr = yk[threadIdx.x] - yi[klane];
            real zr = zk[threadIdx.x] - zi[klane];
            real r2 = image2(xr, yr, zr);
            // a pair with a dead group has no multipole or induced dipole;
            // grp is null when every group is live
            if (r2 <= off * off and incl and (not grp or grpPairLive(live, gi[klane], gk))) {
               real pga = thlval[njpolar * jpi[klane] + jpk];
               auto part = [&](auto etyp) {
                  real e, edamp, vxx, vyx, vzx, vyy, vzy, vzz;
                  real pota, potb;
                  pair_polar_v2<Ver, decltype(etyp), CFLX>(  //
                     r2, xr, yr, zr, scaleb, scalec, scaled, //
                     ci[klane], dix[klane], diy[klane], diz[klane], qixx[klane], qixy[klane], qixz[klane], qiyy[klane],
                     qiyz[klane], qizz[klane], uidx[klane], uidy[klane], uidz[klane], uipx[klane], uipy[klane],
                     uipz[klane], pdi[klane], pga, //
                     ck, dkx[threadIdx.x], dky[threadIdx.x], dkz[threadIdx.x], qkxx, qkxy, qkxz, qkyy, qkyz, qkzz,
                     ukdx[threadIdx.x], ukdy[threadIdx.x], ukdz[threadIdx.x], ukpx[threadIdx.x], ukpy[threadIdx.x],
                     ukpz[threadIdx.x], pdk, //
                     f, aewald,              //
                     frcxi, frcyi, frczi, frcxk, frcyk, frczk, ufld0i, ufld1i, ufld2i, ufld0k, ufld1k, ufld2k, dufld0i,
                     dufld1i, dufld2i, dufld3i, dufld4i, dufld5i, dufld0k, dufld1k, dufld2k, dufld3k, dufld4k,
                     dufld5k, //
                     e, edamp, vxx, vyx, vzx, vyy, vzy, vzz, &pota, &potb);
                  if CONSTEXPR (do_e) {
                     eptl += floatTo<ebuf_prec>(wa * e);
                     if CONSTEXPR (do_a and not eq<decltype(etyp), EWALD_LESS_COULOMB>()) {
                        if (scalec != 0 and edamp != 0) // pscale != 0
                           neptl += 1;
                     }
                  }
                  if CONSTEXPR (do_v and not tile_local) {
                     veptlxx += floatTo<vbuf_prec>(wa * vxx);
                     veptlyx += floatTo<vbuf_prec>(wa * vyx);
                     veptlzx += floatTo<vbuf_prec>(wa * vzx);
                     veptlyy += floatTo<vbuf_prec>(wa * vyy);
                     veptlzy += floatTo<vbuf_prec>(wa * vzy);
                     veptlzz += floatTo<vbuf_prec>(wa * vzz);
                     if CONSTEXPR (do_vdl) {
                        dveptlxx += floatTo<vbuf_prec>(wb * vxx);
                        dveptlyx += floatTo<vbuf_prec>(wb * vyx);
                        dveptlzx += floatTo<vbuf_prec>(wb * vzx);
                        dveptlyy += floatTo<vbuf_prec>(wb * vyy);
                        dveptlzy += floatTo<vbuf_prec>(wb * vzy);
                        dveptlzz += floatTo<vbuf_prec>(wb * vzz);
                     }
                  }
                  // the unweighted flux potential of the pass, which dcfluxGroup weighs
                  if CONSTEXPR (CFLX) {
                     poti += pota;
                     potk += potb;
                  }
               };
               if CONSTEXPR (SCALE == 1) {
                  part(ETYP());
               } else {
                  // the pair at its scales, and what the mesh has of it less that at full strength
                  part(NON_EWALD());
                  if CONSTEXPR (eq<ETYP, EWALD>())
                     part(EWALD_LESS_COULOMB());
               }
            } // end if (include)

            iid = __shfl_sync(ALL_LANES, iid, ilane + 1);
            if CONSTEXPR (do_g) {
               frcxi = __shfl_sync(ALL_LANES, frcxi, ilane + 1);
               frcyi = __shfl_sync(ALL_LANES, frcyi, ilane + 1);
               frczi = __shfl_sync(ALL_LANES, frczi, ilane + 1);
               ufld0i = __shfl_sync(ALL_LANES, ufld0i, ilane + 1);
               ufld1i = __shfl_sync(ALL_LANES, ufld1i, ilane + 1);
               ufld2i = __shfl_sync(ALL_LANES, ufld2i, ilane + 1);
               dufld0i = __shfl_sync(ALL_LANES, dufld0i, ilane + 1);
               dufld1i = __shfl_sync(ALL_LANES, dufld1i, ilane + 1);
               dufld2i = __shfl_sync(ALL_LANES, dufld2i, ilane + 1);
               dufld3i = __shfl_sync(ALL_LANES, dufld3i, ilane + 1);
               dufld4i = __shfl_sync(ALL_LANES, dufld4i, ilane + 1);
               dufld5i = __shfl_sync(ALL_LANES, dufld5i, ilane + 1);
               if CONSTEXPR (CFLX)
                  poti = __shfl_sync(ALL_LANES, poti, ilane + 1);
            }
         }
      }
      if CONSTEXPR (do_g) {
         atomic_add(wa * frcxi, gx, i);
         if CONSTEXPR (do_gdl)
            atomic_add(wb * frcxi, dgx, i);
         atomic_add(wa * frcyi, gy, i);
         if CONSTEXPR (do_gdl)
            atomic_add(wb * frcyi, dgy, i);
         atomic_add(wa * frczi, gz, i);
         if CONSTEXPR (do_gdl)
            atomic_add(wb * frczi, dgz, i);
         atomic_add(ufld0i, &ufld[i][0]);
         atomic_add(ufld1i, &ufld[i][1]);
         atomic_add(ufld2i, &ufld[i][2]);
         atomic_add(dufld0i, &dufld[i][0]);
         atomic_add(dufld1i, &dufld[i][1]);
         atomic_add(dufld2i, &dufld[i][2]);
         atomic_add(dufld3i, &dufld[i][3]);
         atomic_add(dufld4i, &dufld[i][4]);
         atomic_add(dufld5i, &dufld[i][5]);
         if CONSTEXPR (CFLX)
            atomic_add(poti, pot, i);
         atomic_add(wa * frcxk, gx, k);
         if CONSTEXPR (do_gdl)
            atomic_add(wb * frcxk, dgx, k);
         atomic_add(wa * frcyk, gy, k);
         if CONSTEXPR (do_gdl)
            atomic_add(wb * frcyk, dgy, k);
         atomic_add(wa * frczk, gz, k);
         if CONSTEXPR (do_gdl)
            atomic_add(wb * frczk, dgz, k);
         atomic_add(ufld0k, &ufld[k][0]);
         atomic_add(ufld1k, &ufld[k][1]);
         atomic_add(ufld2k, &ufld[k][2]);
         atomic_add(dufld0k, &dufld[k][0]);
         atomic_add(dufld1k, &dufld[k][1]);
         atomic_add(dufld2k, &dufld[k][2]);
         atomic_add(dufld3k, &dufld[k][3]);
         atomic_add(dufld4k, &dufld[k][4]);
         atomic_add(dufld5k, &dufld[k][5]);
         if CONSTEXPR (CFLX)
            atomic_add(potk, pot, k);
      }
      __syncwarp();
   }

   for (int iw = iwarp; TILES and iw < niak; iw += nwarp) {
      if CONSTEXPR (do_g) {
         frcxi = 0;
         frcyi = 0;
         frczi = 0;
         ufld0i = 0;
         ufld1i = 0;
         ufld2i = 0;
         dufld0i = 0;
         dufld1i = 0;
         dufld2i = 0;
         dufld3i = 0;
         dufld4i = 0;
         dufld5i = 0;
         if CONSTEXPR (CFLX)
            poti = 0;
         frcxk = 0;
         frcyk = 0;
         frczk = 0;
         ufld0k = 0;
         ufld1k = 0;
         ufld2k = 0;
         dufld0k = 0;
         dufld1k = 0;
         dufld2k = 0;
         dufld3k = 0;
         dufld4k = 0;
         dufld5k = 0;
         if CONSTEXPR (CFLX)
            potk = 0;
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
      uidx[threadIdx.x] = uind[i][0];
      uidy[threadIdx.x] = uind[i][1];
      uidz[threadIdx.x] = uind[i][2];
      uipx[threadIdx.x] = uinp[i][0];
      uipy[threadIdx.x] = uinp[i][1];
      uipz[threadIdx.x] = uinp[i][2];
      pdi[threadIdx.x] = pdamp[i];
      jpi[threadIdx.x] = jpolar[i];
      gi[threadIdx.x] = (grp ? grp[i] : 0);
      xk[threadIdx.x] = sorted[atomk].x;
      yk[threadIdx.x] = sorted[atomk].y;
      zk[threadIdx.x] = sorted[atomk].z;
      dkx[threadIdx.x] = rpole[k][MPL_PME_X];
      dky[threadIdx.x] = rpole[k][MPL_PME_Y];
      dkz[threadIdx.x] = rpole[k][MPL_PME_Z];
      ukdx[threadIdx.x] = uind[k][0];
      ukdy[threadIdx.x] = uind[k][1];
      ukdz[threadIdx.x] = uind[k][2];
      ukpx[threadIdx.x] = uinp[k][0];
      ukpy[threadIdx.x] = uinp[k][1];
      ukpz[threadIdx.x] = uinp[k][2];
      ck = rpole[k][MPL_PME_0];
      qkxx = rpole[k][MPL_PME_XX];
      qkxy = rpole[k][MPL_PME_XY];
      qkxz = rpole[k][MPL_PME_XZ];
      qkyy = rpole[k][MPL_PME_YY];
      qkyz = rpole[k][MPL_PME_YZ];
      qkzz = rpole[k][MPL_PME_ZZ];
      pdk = pdamp[k];
      jpk = jpolar[k];
      gk = (grp ? grp[k] : 0);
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
            real scaleb = 1;
            real scalec = 1;
            real scaled = 1;
            constexpr int SCALE = 1;
            constexpr bool tile_local = true;
            real xr = xk[threadIdx.x] - xi[klane];
            real yr = yk[threadIdx.x] - yi[klane];
            real zr = zk[threadIdx.x] - zi[klane];
            real r2 = (xr * xr + yr * yr + zr * zr);
            // a pair with a dead group has no multipole or induced dipole;
            // grp is null when every group is live
            if (r2 <= off * off and incl and (not grp or grpPairLive(live, gi[klane], gk))) {
               real pga = thlval[njpolar * jpi[klane] + jpk];
               auto part = [&](auto etyp) {
                  real e, edamp, vxx, vyx, vzx, vyy, vzy, vzz;
                  real pota, potb;
                  pair_polar_v2<Ver, decltype(etyp), CFLX>(  //
                     r2, xr, yr, zr, scaleb, scalec, scaled, //
                     ci[klane], dix[klane], diy[klane], diz[klane], qixx[klane], qixy[klane], qixz[klane], qiyy[klane],
                     qiyz[klane], qizz[klane], uidx[klane], uidy[klane], uidz[klane], uipx[klane], uipy[klane],
                     uipz[klane], pdi[klane], pga, //
                     ck, dkx[threadIdx.x], dky[threadIdx.x], dkz[threadIdx.x], qkxx, qkxy, qkxz, qkyy, qkyz, qkzz,
                     ukdx[threadIdx.x], ukdy[threadIdx.x], ukdz[threadIdx.x], ukpx[threadIdx.x], ukpy[threadIdx.x],
                     ukpz[threadIdx.x], pdk, //
                     f, aewald,              //
                     frcxi, frcyi, frczi, frcxk, frcyk, frczk, ufld0i, ufld1i, ufld2i, ufld0k, ufld1k, ufld2k, dufld0i,
                     dufld1i, dufld2i, dufld3i, dufld4i, dufld5i, dufld0k, dufld1k, dufld2k, dufld3k, dufld4k,
                     dufld5k, //
                     e, edamp, vxx, vyx, vzx, vyy, vzy, vzz, &pota, &potb);
                  if CONSTEXPR (do_e) {
                     eptl += floatTo<ebuf_prec>(wa * e);
                     if CONSTEXPR (do_a and not eq<decltype(etyp), EWALD_LESS_COULOMB>()) {
                        if (scalec != 0 and edamp != 0) // pscale != 0
                           neptl += 1;
                     }
                  }
                  if CONSTEXPR (do_v and not tile_local) {
                     veptlxx += floatTo<vbuf_prec>(wa * vxx);
                     veptlyx += floatTo<vbuf_prec>(wa * vyx);
                     veptlzx += floatTo<vbuf_prec>(wa * vzx);
                     veptlyy += floatTo<vbuf_prec>(wa * vyy);
                     veptlzy += floatTo<vbuf_prec>(wa * vzy);
                     veptlzz += floatTo<vbuf_prec>(wa * vzz);
                     if CONSTEXPR (do_vdl) {
                        dveptlxx += floatTo<vbuf_prec>(wb * vxx);
                        dveptlyx += floatTo<vbuf_prec>(wb * vyx);
                        dveptlzx += floatTo<vbuf_prec>(wb * vzx);
                        dveptlyy += floatTo<vbuf_prec>(wb * vyy);
                        dveptlzy += floatTo<vbuf_prec>(wb * vzy);
                        dveptlzz += floatTo<vbuf_prec>(wb * vzz);
                     }
                  }
                  // the unweighted flux potential of the pass, which dcfluxGroup weighs
                  if CONSTEXPR (CFLX) {
                     poti += pota;
                     potk += potb;
                  }
               };
               if CONSTEXPR (SCALE == 1) {
                  part(ETYP());
               } else {
                  // the pair at its scales, and what the mesh has of it less that at full strength
                  part(NON_EWALD());
                  if CONSTEXPR (eq<ETYP, EWALD>())
                     part(EWALD_LESS_COULOMB());
               }
            } // end if (include)

            if CONSTEXPR (do_g) {
               frcxi = __shfl_sync(ALL_LANES, frcxi, ilane + 1);
               frcyi = __shfl_sync(ALL_LANES, frcyi, ilane + 1);
               frczi = __shfl_sync(ALL_LANES, frczi, ilane + 1);
               ufld0i = __shfl_sync(ALL_LANES, ufld0i, ilane + 1);
               ufld1i = __shfl_sync(ALL_LANES, ufld1i, ilane + 1);
               ufld2i = __shfl_sync(ALL_LANES, ufld2i, ilane + 1);
               dufld0i = __shfl_sync(ALL_LANES, dufld0i, ilane + 1);
               dufld1i = __shfl_sync(ALL_LANES, dufld1i, ilane + 1);
               dufld2i = __shfl_sync(ALL_LANES, dufld2i, ilane + 1);
               dufld3i = __shfl_sync(ALL_LANES, dufld3i, ilane + 1);
               dufld4i = __shfl_sync(ALL_LANES, dufld4i, ilane + 1);
               dufld5i = __shfl_sync(ALL_LANES, dufld5i, ilane + 1);
               if CONSTEXPR (CFLX)
                  poti = __shfl_sync(ALL_LANES, poti, ilane + 1);
            }
         }

         if CONSTEXPR (do_v) {
            veptlxx += floatTo<vbuf_prec>(wa * (xi[threadIdx.x] * frcxi + xk[threadIdx.x] * frcxk));
            veptlyx += floatTo<vbuf_prec>(wa
               * (0.5f
                  * (yi[threadIdx.x] * frcxi + yk[threadIdx.x] * frcxk + xi[threadIdx.x] * frcyi
                     + xk[threadIdx.x] * frcyk)));
            veptlzx += floatTo<vbuf_prec>(wa
               * (0.5f
                  * (zi[threadIdx.x] * frcxi + zk[threadIdx.x] * frcxk + xi[threadIdx.x] * frczi
                     + xk[threadIdx.x] * frczk)));
            veptlyy += floatTo<vbuf_prec>(wa * (yi[threadIdx.x] * frcyi + yk[threadIdx.x] * frcyk));
            veptlzy += floatTo<vbuf_prec>(wa
               * (0.5f
                  * (zi[threadIdx.x] * frcyi + zk[threadIdx.x] * frcyk + yi[threadIdx.x] * frczi
                     + yk[threadIdx.x] * frczk)));
            veptlzz += floatTo<vbuf_prec>(wa * (zi[threadIdx.x] * frczi + zk[threadIdx.x] * frczk));
         }
         if CONSTEXPR (do_vdl) {
            dveptlxx += floatTo<vbuf_prec>(wb * (xi[threadIdx.x] * frcxi + xk[threadIdx.x] * frcxk));
            dveptlyx += floatTo<vbuf_prec>(wb
               * (0.5f
                  * (yi[threadIdx.x] * frcxi + yk[threadIdx.x] * frcxk + xi[threadIdx.x] * frcyi
                     + xk[threadIdx.x] * frcyk)));
            dveptlzx += floatTo<vbuf_prec>(wb
               * (0.5f
                  * (zi[threadIdx.x] * frcxi + zk[threadIdx.x] * frcxk + xi[threadIdx.x] * frczi
                     + xk[threadIdx.x] * frczk)));
            dveptlyy += floatTo<vbuf_prec>(wb * (yi[threadIdx.x] * frcyi + yk[threadIdx.x] * frcyk));
            dveptlzy += floatTo<vbuf_prec>(wb
               * (0.5f
                  * (zi[threadIdx.x] * frcyi + zk[threadIdx.x] * frcyk + yi[threadIdx.x] * frczi
                     + yk[threadIdx.x] * frczk)));
            dveptlzz += floatTo<vbuf_prec>(wb * (zi[threadIdx.x] * frczi + zk[threadIdx.x] * frczk));
         }
      } else {
         for (int j = 0; j < WARP_SIZE; ++j) {
            int srclane = (ilane + j) & (WARP_SIZE - 1);
            int klane = srclane + threadIdx.x - ilane;
            bool incl = atomk > 0;
            real scaleb = 1;
            real scalec = 1;
            real scaled = 1;
            constexpr int SCALE = 1;
            constexpr bool tile_local = false;
            real xr = xk[threadIdx.x] - xi[klane];
            real yr = yk[threadIdx.x] - yi[klane];
            real zr = zk[threadIdx.x] - zi[klane];
            real r2 = image2(xr, yr, zr);
            // a pair with a dead group has no multipole or induced dipole;
            // grp is null when every group is live
            if (r2 <= off * off and incl and (not grp or grpPairLive(live, gi[klane], gk))) {
               real pga = thlval[njpolar * jpi[klane] + jpk];
               auto part = [&](auto etyp) {
                  real e, edamp, vxx, vyx, vzx, vyy, vzy, vzz;
                  real pota, potb;
                  pair_polar_v2<Ver, decltype(etyp), CFLX>(  //
                     r2, xr, yr, zr, scaleb, scalec, scaled, //
                     ci[klane], dix[klane], diy[klane], diz[klane], qixx[klane], qixy[klane], qixz[klane], qiyy[klane],
                     qiyz[klane], qizz[klane], uidx[klane], uidy[klane], uidz[klane], uipx[klane], uipy[klane],
                     uipz[klane], pdi[klane], pga, //
                     ck, dkx[threadIdx.x], dky[threadIdx.x], dkz[threadIdx.x], qkxx, qkxy, qkxz, qkyy, qkyz, qkzz,
                     ukdx[threadIdx.x], ukdy[threadIdx.x], ukdz[threadIdx.x], ukpx[threadIdx.x], ukpy[threadIdx.x],
                     ukpz[threadIdx.x], pdk, //
                     f, aewald,              //
                     frcxi, frcyi, frczi, frcxk, frcyk, frczk, ufld0i, ufld1i, ufld2i, ufld0k, ufld1k, ufld2k, dufld0i,
                     dufld1i, dufld2i, dufld3i, dufld4i, dufld5i, dufld0k, dufld1k, dufld2k, dufld3k, dufld4k,
                     dufld5k, //
                     e, edamp, vxx, vyx, vzx, vyy, vzy, vzz, &pota, &potb);
                  if CONSTEXPR (do_e) {
                     eptl += floatTo<ebuf_prec>(wa * e);
                     if CONSTEXPR (do_a and not eq<decltype(etyp), EWALD_LESS_COULOMB>()) {
                        if (scalec != 0 and edamp != 0) // pscale != 0
                           neptl += 1;
                     }
                  }
                  if CONSTEXPR (do_v and not tile_local) {
                     veptlxx += floatTo<vbuf_prec>(wa * vxx);
                     veptlyx += floatTo<vbuf_prec>(wa * vyx);
                     veptlzx += floatTo<vbuf_prec>(wa * vzx);
                     veptlyy += floatTo<vbuf_prec>(wa * vyy);
                     veptlzy += floatTo<vbuf_prec>(wa * vzy);
                     veptlzz += floatTo<vbuf_prec>(wa * vzz);
                     if CONSTEXPR (do_vdl) {
                        dveptlxx += floatTo<vbuf_prec>(wb * vxx);
                        dveptlyx += floatTo<vbuf_prec>(wb * vyx);
                        dveptlzx += floatTo<vbuf_prec>(wb * vzx);
                        dveptlyy += floatTo<vbuf_prec>(wb * vyy);
                        dveptlzy += floatTo<vbuf_prec>(wb * vzy);
                        dveptlzz += floatTo<vbuf_prec>(wb * vzz);
                     }
                  }
                  // the unweighted flux potential of the pass, which dcfluxGroup weighs
                  if CONSTEXPR (CFLX) {
                     poti += pota;
                     potk += potb;
                  }
               };
               if CONSTEXPR (SCALE == 1) {
                  part(ETYP());
               } else {
                  // the pair at its scales, and what the mesh has of it less that at full strength
                  part(NON_EWALD());
                  if CONSTEXPR (eq<ETYP, EWALD>())
                     part(EWALD_LESS_COULOMB());
               }
            } // end if (include)

            if CONSTEXPR (do_g) {
               frcxi = __shfl_sync(ALL_LANES, frcxi, ilane + 1);
               frcyi = __shfl_sync(ALL_LANES, frcyi, ilane + 1);
               frczi = __shfl_sync(ALL_LANES, frczi, ilane + 1);
               ufld0i = __shfl_sync(ALL_LANES, ufld0i, ilane + 1);
               ufld1i = __shfl_sync(ALL_LANES, ufld1i, ilane + 1);
               ufld2i = __shfl_sync(ALL_LANES, ufld2i, ilane + 1);
               dufld0i = __shfl_sync(ALL_LANES, dufld0i, ilane + 1);
               dufld1i = __shfl_sync(ALL_LANES, dufld1i, ilane + 1);
               dufld2i = __shfl_sync(ALL_LANES, dufld2i, ilane + 1);
               dufld3i = __shfl_sync(ALL_LANES, dufld3i, ilane + 1);
               dufld4i = __shfl_sync(ALL_LANES, dufld4i, ilane + 1);
               dufld5i = __shfl_sync(ALL_LANES, dufld5i, ilane + 1);
               if CONSTEXPR (CFLX)
                  poti = __shfl_sync(ALL_LANES, poti, ilane + 1);
            }
         }
      }
      if CONSTEXPR (do_g) {
         atomic_add(wa * frcxi, gx, i);
         if CONSTEXPR (do_gdl)
            atomic_add(wb * frcxi, dgx, i);
         atomic_add(wa * frcyi, gy, i);
         if CONSTEXPR (do_gdl)
            atomic_add(wb * frcyi, dgy, i);
         atomic_add(wa * frczi, gz, i);
         if CONSTEXPR (do_gdl)
            atomic_add(wb * frczi, dgz, i);
         atomic_add(ufld0i, &ufld[i][0]);
         atomic_add(ufld1i, &ufld[i][1]);
         atomic_add(ufld2i, &ufld[i][2]);
         atomic_add(dufld0i, &dufld[i][0]);
         atomic_add(dufld1i, &dufld[i][1]);
         atomic_add(dufld2i, &dufld[i][2]);
         atomic_add(dufld3i, &dufld[i][3]);
         atomic_add(dufld4i, &dufld[i][4]);
         atomic_add(dufld5i, &dufld[i][5]);
         if CONSTEXPR (CFLX)
            atomic_add(poti, pot, i);
         atomic_add(wa * frcxk, gx, k);
         if CONSTEXPR (do_gdl)
            atomic_add(wb * frcxk, dgx, k);
         atomic_add(wa * frcyk, gy, k);
         if CONSTEXPR (do_gdl)
            atomic_add(wb * frcyk, dgy, k);
         atomic_add(wa * frczk, gz, k);
         if CONSTEXPR (do_gdl)
            atomic_add(wb * frczk, dgz, k);
         atomic_add(ufld0k, &ufld[k][0]);
         atomic_add(ufld1k, &ufld[k][1]);
         atomic_add(ufld2k, &ufld[k][2]);
         atomic_add(dufld0k, &dufld[k][0]);
         atomic_add(dufld1k, &dufld[k][1]);
         atomic_add(dufld2k, &dufld[k][2]);
         atomic_add(dufld3k, &dufld[k][3]);
         atomic_add(dufld4k, &dufld[k][4]);
         atomic_add(dufld5k, &dufld[k][5]);
         if CONSTEXPR (CFLX)
            atomic_add(potk, pot, k);
      }
      __syncwarp();
   }

   if CONSTEXPR (do_a) {
      atomic_add(neptl, nep, ithread);
   }
   if CONSTEXPR (do_e) {
      atomic_add(eptl, ep, ithread);
   }
   if CONSTEXPR (do_v) {
      atomic_add(veptlxx, veptlyx, veptlzx, veptlyy, veptlzy, veptlzz, vep, ithread);
   }
   if CONSTEXPR (do_vdl) {
      atomic_add(dveptlxx, dveptlyx, dveptlzx, dveptlyy, dveptlzy, dveptlzz, dvep, ithread);
   }
}

// The pairs of epolardt_cu1 within the cutoff but for the scaled ones, for tilePairs_cu1.
template <class Ver, class ETYP, bool CFLX>
struct EpolardtTerm
{
   using Vers = Ver;
   static constexpr bool do_e = Ver::e;
   static constexpr bool do_a = Ver::a;
   static constexpr bool do_g = Ver::g;
   static constexpr bool do_v = Ver::v;
   static constexpr bool do_gdl = Ver::g_dlmda;
   static constexpr bool do_vdl = Ver::v_dlmda;
   static constexpr int NQ = 12 + CFLX;
   static constexpr int NB = NQ;

   grad_prec* gx;
   grad_prec* gy;
   grad_prec* gz;
   grad_prec* dgx;
   grad_prec* dgy;
   grad_prec* dgz;
   real (*ufld)[3];
   real (*dufld)[6];
   const real (*rpole)[10];
   const real (*uind)[3];
   const real (*uinp)[3];
   real f;
   real aewald;
   real wa;
   real wb;
   real* pot;

   struct alignas(16) Atom
   {
      real x, y, z;
      real pd;
      int jp;
      real c, dx, dy, dz, qxx, qxy, qxz, qyy, qyz, qzz, udx, udy, udz, upx, upy, upz;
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
      constexpr int SCALE = 1;
      using ebuf_prec = real;
      constexpr real scaleb = 1;
      constexpr real scalec = 1;
      constexpr real scaled = 1;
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
      real frcxi = 0, frcyi = 0, frczi = 0, ufld0i = 0, ufld1i = 0, ufld2i = 0, dufld0i = 0, dufld1i = 0, dufld2i = 0,
           dufld3i = 0, dufld4i = 0, dufld5i = 0, poti = 0;
      real frcxk = 0, frcyk = 0, frczk = 0, ufld0k = 0, ufld1k = 0, ufld2k = 0, dufld0k = 0, dufld1k = 0, dufld2k = 0,
           dufld3k = 0, dufld4k = 0, dufld5k = 0, potk = 0;
      int neptl = 0;
      real eptl = 0;

      real pga = thlval[njpolar * jpi + jpk];
      auto part = [&](auto etyp) {
         real e, edamp, vxx, vyx, vzx, vyy, vzy, vzz;
         real pota, potb;
         pair_polar_v2<Ver, decltype(etyp), CFLX>(                                                               //
            r2, xr, yr, zr, scaleb, scalec, scaled,                                                              //
            ci, dix, diy, diz, qixx, qixy, qixz, qiyy, qiyz, qizz, uidx, uidy, uidz, uipx, uipy, uipz, pdi, pga, //
            ck, dkx, dky, dkz, qkxx, qkxy, qkxz, qkyy, qkyz, qkzz, ukdx, ukdy, ukdz, ukpx, ukpy, ukpz, pdk,      //
            f, aewald,                                                                                           //
            frcxi, frcyi, frczi, frcxk, frcyk, frczk, ufld0i, ufld1i, ufld2i, ufld0k, ufld1k, ufld2k, dufld0i, dufld1i,
            dufld2i, dufld3i, dufld4i, dufld5i, dufld0k, dufld1k, dufld2k, dufld3k, dufld4k, dufld5k, //
            e, edamp, vxx, vyx, vzx, vyy, vzy, vzz, &pota, &potb);
         if CONSTEXPR (do_e) {
            eptl += floatTo<ebuf_prec>(wa * e);
            if CONSTEXPR (do_a and not eq<decltype(etyp), EWALD_LESS_COULOMB>()) {
               if (scalec != 0 and edamp != 0) // pscale != 0
                  neptl += 1;
            }
         }
         // the unweighted flux potential of the pass, which dcfluxGroup weighs
         if CONSTEXPR (CFLX) {
            poti += pota;
            potk += potb;
         }
      };
      if CONSTEXPR (SCALE == 1) {
         part(ETYP());
      } else {
         // the pair at its scales, and what the mesh has of it less that at full strength
         part(NON_EWALD());
         if CONSTEXPR (eq<ETYP, EWALD>())
            part(EWALD_LESS_COULOMB());
      }

      energy.e = eptl;
      if CONSTEXPR (do_g) {
         fi[0] = frcxi, fk[0] = frcxk;
         fi[1] = frcyi, fk[1] = frcyk;
         fi[2] = frczi, fk[2] = frczk;
         fi[3] = ufld0i, fk[3] = ufld0k;
         fi[4] = ufld1i, fk[4] = ufld1k;
         fi[5] = ufld2i, fk[5] = ufld2k;
         fi[6] = dufld0i, fk[6] = dufld0k;
         fi[7] = dufld1i, fk[7] = dufld1k;
         fi[8] = dufld2i, fk[8] = dufld2k;
         fi[9] = dufld3i, fk[9] = dufld3k;
         fi[10] = dufld4i, fk[10] = dufld4k;
         fi[11] = dufld5i, fk[11] = dufld5k;
         int q = 12;
         if CONSTEXPR (CFLX) {
            fi[q] = poti, fk[q] = potk;
         }
      }
      return neptl;
   }

   __device__
   static constexpr real scale(int q)
   {
      return q < 3 ? TILE_SCALE_GRADIENT : q < 12 ? TILE_SCALE_TORQUE : TILE_SCALE_POTENTIAL;
   }

   __device__
   void add(int i, const real* restrict frc) const
   {
      atomic_add(wa * frc[0], gx, i);
      if CONSTEXPR (do_gdl)
         atomic_add(wb * frc[0], dgx, i);
      atomic_add(wa * frc[1], gy, i);
      if CONSTEXPR (do_gdl)
         atomic_add(wb * frc[1], dgy, i);
      atomic_add(wa * frc[2], gz, i);
      if CONSTEXPR (do_gdl)
         atomic_add(wb * frc[2], dgz, i);
      atomic_add(frc[3], &ufld[i][0]);
      atomic_add(frc[4], &ufld[i][1]);
      atomic_add(frc[5], &ufld[i][2]);
      atomic_add(frc[6], &dufld[i][0]);
      atomic_add(frc[7], &dufld[i][1]);
      atomic_add(frc[8], &dufld[i][2]);
      atomic_add(frc[9], &dufld[i][3]);
      atomic_add(frc[10], &dufld[i][4]);
      atomic_add(frc[11], &dufld[i][5]);
      int q = 12;
      if CONSTEXPR (CFLX) {
         atomic_add(frc[q], pot, i);
      }
   }

   __device__
   real3 grad(const real* restrict frc) const
   {
      return make_real3(wa * frc[0], wa * frc[1], wa * frc[2]);
   }

   __device__
   real3 gradDl(const real* restrict frc) const
   {
      return make_real3(wb * frc[0], wb * frc[1], wb * frc[2]);
   }
};
