// ck.py Version 3.2.0
template <class Ver, class IMG, bool TILES>
__global__
void dexpol_cu1(int n, TINKER_IMAGE_PARAMS, VirialBuffer restrict vep, VirialBuffer restrict dvep,
   grad_prec* restrict gx, grad_prec* restrict gy, grad_prec* restrict gz, grad_prec* restrict dgx,
   grad_prec* restrict dgy, grad_prec* restrict dgz, real cut, real off, const unsigned* restrict dinfo, int nexclude,
   const int (*restrict exclude)[2], const real (*restrict exclude_scale)[3], const real* restrict x,
   const real* restrict y, const real* restrict z, const Spatial::SortedAtom* restrict sorted, int nakpl,
   const int* restrict iakpl, int niak, const int* restrict iak, const int* restrict lst,
   const Spatial::Center* restrict akc, const real* restrict polarity, const real (*restrict uind)[3],
   const real* restrict kpep, const real* restrict prepep, const real* restrict dmppep, const int* restrict lpep,
   ExpolScr scrtyp, real f, real wa, real wb)
{
   constexpr bool do_g = Ver::g;
   constexpr bool do_v = Ver::v;
   constexpr bool do_gdl = Ver::g_dlmda;
   constexpr bool do_vdl = Ver::v_dlmda;
   const int ithread = threadIdx.x + blockIdx.x * blockDim.x;
   const int iwarp = ithread / WARP_SIZE;
   const int nwarp = blockDim.x * gridDim.x / WARP_SIZE;
   const int ilane = threadIdx.x & (WARP_SIZE - 1);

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
   __shared__ real xi[BLOCK_DIM], yi[BLOCK_DIM], zi[BLOCK_DIM], uix[BLOCK_DIM], uiy[BLOCK_DIM], uiz[BLOCK_DIM],
      springi[BLOCK_DIM], sizi[BLOCK_DIM], alphai[BLOCK_DIM];
   __shared__ int epli[BLOCK_DIM];
   __shared__ real xk[BLOCK_DIM], yk[BLOCK_DIM], zk[BLOCK_DIM];
   real ukx, uky, ukz, springk, sizk, alphak;
   int eplk;
   real frcxi, frcyi, frczi;
   real frcxk, frcyk, frczk;

   //* /
   for (int ii = ithread; ii < nexclude; ii += blockDim.x * gridDim.x) {
      const int klane = threadIdx.x;
      if CONSTEXPR (do_g) {
         frcxi = 0;
         frcyi = 0;
         frczi = 0;
         frcxk = 0;
         frcyk = 0;
         frczk = 0;
      }

      int i = exclude[ii][0];
      int k = exclude[ii][1];
      real scaleb = exclude_scale[ii][1];

      xi[klane] = x[i];
      yi[klane] = y[i];
      zi[klane] = z[i];
      uix[klane] = uind[i][0];
      uiy[klane] = uind[i][1];
      uiz[klane] = uind[i][2];
      springi[klane] = (polarity[i] != 0 ? kpep[i] / polarity[i] : 0);
      sizi[klane] = prepep[i];
      alphai[klane] = dmppep[i];
      epli[klane] = lpep[i];
      xk[threadIdx.x] = x[k];
      yk[threadIdx.x] = y[k];
      zk[threadIdx.x] = z[k];
      ukx = uind[k][0];
      uky = uind[k][1];
      ukz = uind[k][2];
      springk = (polarity[k] != 0 ? kpep[k] / polarity[k] : 0);
      sizk = prepep[k];
      alphak = dmppep[k];
      eplk = lpep[k];

      constexpr bool incl = true;
      constexpr bool tile_local = false;
      real xr = xk[threadIdx.x] - xi[klane];
      real yr = yk[threadIdx.x] - yi[klane];
      real zr = zk[threadIdx.x] - zi[klane];
      real r2 = IMG::img2(xr, yr, zr, TINKER_IMAGE_ARGS);
      if (r2 <= off * off and incl and (eplk or epli[klane])) {
         real r = REAL_SQRT(r2);
         real frc[3];
         pair_dexpol(scrtyp, r, scaleb, cut, off, xr, yr, zr, uix[klane], uiy[klane], uiz[klane], ukx, uky, ukz,
            springi[klane], sizi[klane], alphai[klane], springk, sizk, alphak, f, frc);
         frcxi += frc[0];
         frcyi += frc[1];
         frczi += frc[2];
         frcxk -= frc[0];
         frcyk -= frc[1];
         frczk -= frc[2];

         if CONSTEXPR (do_v and not tile_local) {
            real vxx = -xr * frc[0];
            real vxy = -0.5f * (yr * frc[0] + xr * frc[1]);
            real vxz = -0.5f * (zr * frc[0] + xr * frc[2]);
            real vyy = -yr * frc[1];
            real vyz = -0.5f * (zr * frc[1] + yr * frc[2]);
            real vzz = -zr * frc[2];
            veptlxx += floatTo<vbuf_prec>(wa * vxx);
            veptlyx += floatTo<vbuf_prec>(wa * vxy);
            veptlzx += floatTo<vbuf_prec>(wa * vxz);
            veptlyy += floatTo<vbuf_prec>(wa * vyy);
            veptlzy += floatTo<vbuf_prec>(wa * vyz);
            veptlzz += floatTo<vbuf_prec>(wa * vzz);
            if CONSTEXPR (do_vdl) {
               dveptlxx += floatTo<vbuf_prec>(wb * vxx);
               dveptlyx += floatTo<vbuf_prec>(wb * vxy);
               dveptlzx += floatTo<vbuf_prec>(wb * vxz);
               dveptlyy += floatTo<vbuf_prec>(wb * vyy);
               dveptlzy += floatTo<vbuf_prec>(wb * vyz);
               dveptlzz += floatTo<vbuf_prec>(wb * vzz);
            }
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
         atomic_add(wa * frcxk, gx, k);
         if CONSTEXPR (do_gdl)
            atomic_add(wb * frcxk, dgx, k);
         atomic_add(wa * frcyk, gy, k);
         if CONSTEXPR (do_gdl)
            atomic_add(wb * frcyk, dgy, k);
         atomic_add(wa * frczk, gz, k);
         if CONSTEXPR (do_gdl)
            atomic_add(wb * frczk, dgz, k);
      }
   }
   // */

   for (int iw = iwarp; TILES and iw < nakpl; iw += nwarp) {
      if CONSTEXPR (do_g) {
         frcxi = 0;
         frcyi = 0;
         frczi = 0;
         frcxk = 0;
         frcyk = 0;
         frczk = 0;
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
      uix[threadIdx.x] = uind[i][0];
      uiy[threadIdx.x] = uind[i][1];
      uiz[threadIdx.x] = uind[i][2];
      springi[threadIdx.x] = (polarity[i] != 0 ? kpep[i] / polarity[i] : 0);
      sizi[threadIdx.x] = prepep[i];
      alphai[threadIdx.x] = dmppep[i];
      epli[threadIdx.x] = lpep[i];
      xk[threadIdx.x] = sorted[atomk].x;
      yk[threadIdx.x] = sorted[atomk].y;
      zk[threadIdx.x] = sorted[atomk].z;
      ukx = uind[k][0];
      uky = uind[k][1];
      ukz = uind[k][2];
      springk = (polarity[k] != 0 ? kpep[k] / polarity[k] : 0);
      sizk = prepep[k];
      alphak = dmppep[k];
      eplk = lpep[k];
      __syncwarp();

      unsigned int dinfo0 = dinfo[iw * WARP_SIZE + ilane];
      real xc = akc[ty].x;
      real yc = akc[ty].y;
      real zc = akc[ty].z;
      const bool ilocal = akc[ty].w != 0;
      if (ilocal) {
         real xr, yr, zr;
         xr = xi[threadIdx.x] - xc;
         yr = yi[threadIdx.x] - yc;
         zr = zi[threadIdx.x] - zc;
         IMG::img2(xr, yr, zr, TINKER_IMAGE_ARGS);
         xi[threadIdx.x] = xr;
         yi[threadIdx.x] = yr;
         zi[threadIdx.x] = zr;
         xr = xk[threadIdx.x] - xc;
         yr = yk[threadIdx.x] - yc;
         zr = zk[threadIdx.x] - zc;
         IMG::img2(xr, yr, zr, TINKER_IMAGE_ARGS);
         xk[threadIdx.x] = xr;
         yk[threadIdx.x] = yr;
         zk[threadIdx.x] = zr;
         __syncwarp();
         for (int j = 0; j < WARP_SIZE; ++j) {
            int srclane = (ilane + j) & (WARP_SIZE - 1);
            int klane = srclane + threadIdx.x - ilane;
            bool incl = iid < kid and kid < n;
            int srcmask = 1 << srclane;
            incl = incl and (dinfo0 & srcmask) == 0;
            real scaleb = 1;
            constexpr bool tile_local = true;
            real xr = xk[threadIdx.x] - xi[klane];
            real yr = yk[threadIdx.x] - yi[klane];
            real zr = zk[threadIdx.x] - zi[klane];
            real r2 = (xr * xr + yr * yr + zr * zr);
            if (r2 <= off * off and incl and (eplk or epli[klane])) {
               real r = REAL_SQRT(r2);
               real frc[3];
               pair_dexpol(scrtyp, r, scaleb, cut, off, xr, yr, zr, uix[klane], uiy[klane], uiz[klane], ukx, uky, ukz,
                  springi[klane], sizi[klane], alphai[klane], springk, sizk, alphak, f, frc);
               frcxi += frc[0];
               frcyi += frc[1];
               frczi += frc[2];
               frcxk -= frc[0];
               frcyk -= frc[1];
               frczk -= frc[2];

               if CONSTEXPR (do_v and not tile_local) {
                  real vxx = -xr * frc[0];
                  real vxy = -0.5f * (yr * frc[0] + xr * frc[1]);
                  real vxz = -0.5f * (zr * frc[0] + xr * frc[2]);
                  real vyy = -yr * frc[1];
                  real vyz = -0.5f * (zr * frc[1] + yr * frc[2]);
                  real vzz = -zr * frc[2];
                  veptlxx += floatTo<vbuf_prec>(wa * vxx);
                  veptlyx += floatTo<vbuf_prec>(wa * vxy);
                  veptlzx += floatTo<vbuf_prec>(wa * vxz);
                  veptlyy += floatTo<vbuf_prec>(wa * vyy);
                  veptlzy += floatTo<vbuf_prec>(wa * vyz);
                  veptlzz += floatTo<vbuf_prec>(wa * vzz);
                  if CONSTEXPR (do_vdl) {
                     dveptlxx += floatTo<vbuf_prec>(wb * vxx);
                     dveptlyx += floatTo<vbuf_prec>(wb * vxy);
                     dveptlzx += floatTo<vbuf_prec>(wb * vxz);
                     dveptlyy += floatTo<vbuf_prec>(wb * vyy);
                     dveptlzy += floatTo<vbuf_prec>(wb * vyz);
                     dveptlzz += floatTo<vbuf_prec>(wb * vzz);
                  }
               }
            } // end if (include)

            iid = __shfl_sync(ALL_LANES, iid, ilane + 1);
            if CONSTEXPR (do_g) {
               frcxi = __shfl_sync(ALL_LANES, frcxi, ilane + 1);
               frcyi = __shfl_sync(ALL_LANES, frcyi, ilane + 1);
               frczi = __shfl_sync(ALL_LANES, frczi, ilane + 1);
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
            incl = incl and (dinfo0 & srcmask) == 0;
            real scaleb = 1;
            constexpr bool tile_local = false;
            real xr = xk[threadIdx.x] - xi[klane];
            real yr = yk[threadIdx.x] - yi[klane];
            real zr = zk[threadIdx.x] - zi[klane];
            real r2 = IMG::img2(xr, yr, zr, TINKER_IMAGE_ARGS);
            if (r2 <= off * off and incl and (eplk or epli[klane])) {
               real r = REAL_SQRT(r2);
               real frc[3];
               pair_dexpol(scrtyp, r, scaleb, cut, off, xr, yr, zr, uix[klane], uiy[klane], uiz[klane], ukx, uky, ukz,
                  springi[klane], sizi[klane], alphai[klane], springk, sizk, alphak, f, frc);
               frcxi += frc[0];
               frcyi += frc[1];
               frczi += frc[2];
               frcxk -= frc[0];
               frcyk -= frc[1];
               frczk -= frc[2];

               if CONSTEXPR (do_v and not tile_local) {
                  real vxx = -xr * frc[0];
                  real vxy = -0.5f * (yr * frc[0] + xr * frc[1]);
                  real vxz = -0.5f * (zr * frc[0] + xr * frc[2]);
                  real vyy = -yr * frc[1];
                  real vyz = -0.5f * (zr * frc[1] + yr * frc[2]);
                  real vzz = -zr * frc[2];
                  veptlxx += floatTo<vbuf_prec>(wa * vxx);
                  veptlyx += floatTo<vbuf_prec>(wa * vxy);
                  veptlzx += floatTo<vbuf_prec>(wa * vxz);
                  veptlyy += floatTo<vbuf_prec>(wa * vyy);
                  veptlzy += floatTo<vbuf_prec>(wa * vyz);
                  veptlzz += floatTo<vbuf_prec>(wa * vzz);
                  if CONSTEXPR (do_vdl) {
                     dveptlxx += floatTo<vbuf_prec>(wb * vxx);
                     dveptlyx += floatTo<vbuf_prec>(wb * vxy);
                     dveptlzx += floatTo<vbuf_prec>(wb * vxz);
                     dveptlyy += floatTo<vbuf_prec>(wb * vyy);
                     dveptlzy += floatTo<vbuf_prec>(wb * vyz);
                     dveptlzz += floatTo<vbuf_prec>(wb * vzz);
                  }
               }
            } // end if (include)

            iid = __shfl_sync(ALL_LANES, iid, ilane + 1);
            if CONSTEXPR (do_g) {
               frcxi = __shfl_sync(ALL_LANES, frcxi, ilane + 1);
               frcyi = __shfl_sync(ALL_LANES, frcyi, ilane + 1);
               frczi = __shfl_sync(ALL_LANES, frczi, ilane + 1);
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
         atomic_add(wa * frcxk, gx, k);
         if CONSTEXPR (do_gdl)
            atomic_add(wb * frcxk, dgx, k);
         atomic_add(wa * frcyk, gy, k);
         if CONSTEXPR (do_gdl)
            atomic_add(wb * frcyk, dgy, k);
         atomic_add(wa * frczk, gz, k);
         if CONSTEXPR (do_gdl)
            atomic_add(wb * frczk, dgz, k);
      }
      __syncwarp();
   }

   for (int iw = iwarp; TILES and iw < niak; iw += nwarp) {
      if CONSTEXPR (do_g) {
         frcxi = 0;
         frcyi = 0;
         frczi = 0;
         frcxk = 0;
         frcyk = 0;
         frczk = 0;
      }

      int ty = iak[iw];
      int atomi = ty * WARP_SIZE + ilane;
      int i = sorted[atomi].unsorted;
      int atomk = lst[iw * WARP_SIZE + ilane];
      int k = sorted[atomk].unsorted;
      xi[threadIdx.x] = sorted[atomi].x;
      yi[threadIdx.x] = sorted[atomi].y;
      zi[threadIdx.x] = sorted[atomi].z;
      uix[threadIdx.x] = uind[i][0];
      uiy[threadIdx.x] = uind[i][1];
      uiz[threadIdx.x] = uind[i][2];
      springi[threadIdx.x] = (polarity[i] != 0 ? kpep[i] / polarity[i] : 0);
      sizi[threadIdx.x] = prepep[i];
      alphai[threadIdx.x] = dmppep[i];
      epli[threadIdx.x] = lpep[i];
      xk[threadIdx.x] = sorted[atomk].x;
      yk[threadIdx.x] = sorted[atomk].y;
      zk[threadIdx.x] = sorted[atomk].z;
      ukx = uind[k][0];
      uky = uind[k][1];
      ukz = uind[k][2];
      springk = (polarity[k] != 0 ? kpep[k] / polarity[k] : 0);
      sizk = prepep[k];
      alphak = dmppep[k];
      eplk = lpep[k];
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
         IMG::img2(xr, yr, zr, TINKER_IMAGE_ARGS);
         xi[threadIdx.x] = xr;
         yi[threadIdx.x] = yr;
         zi[threadIdx.x] = zr;
         xr = xk[threadIdx.x] - xc;
         yr = yk[threadIdx.x] - yc;
         zr = zk[threadIdx.x] - zc;
         IMG::img2(xr, yr, zr, TINKER_IMAGE_ARGS);
         xk[threadIdx.x] = xr;
         yk[threadIdx.x] = yr;
         zk[threadIdx.x] = zr;
         __syncwarp();
         for (int j = 0; j < WARP_SIZE; ++j) {
            int srclane = (ilane + j) & (WARP_SIZE - 1);
            int klane = srclane + threadIdx.x - ilane;
            bool incl = atomk > 0;
            real scaleb = 1;
            constexpr bool tile_local = true;
            real xr = xk[threadIdx.x] - xi[klane];
            real yr = yk[threadIdx.x] - yi[klane];
            real zr = zk[threadIdx.x] - zi[klane];
            real r2 = (xr * xr + yr * yr + zr * zr);
            if (r2 <= off * off and incl and (eplk or epli[klane])) {
               real r = REAL_SQRT(r2);
               real frc[3];
               pair_dexpol(scrtyp, r, scaleb, cut, off, xr, yr, zr, uix[klane], uiy[klane], uiz[klane], ukx, uky, ukz,
                  springi[klane], sizi[klane], alphai[klane], springk, sizk, alphak, f, frc);
               frcxi += frc[0];
               frcyi += frc[1];
               frczi += frc[2];
               frcxk -= frc[0];
               frcyk -= frc[1];
               frczk -= frc[2];

               if CONSTEXPR (do_v and not tile_local) {
                  real vxx = -xr * frc[0];
                  real vxy = -0.5f * (yr * frc[0] + xr * frc[1]);
                  real vxz = -0.5f * (zr * frc[0] + xr * frc[2]);
                  real vyy = -yr * frc[1];
                  real vyz = -0.5f * (zr * frc[1] + yr * frc[2]);
                  real vzz = -zr * frc[2];
                  veptlxx += floatTo<vbuf_prec>(wa * vxx);
                  veptlyx += floatTo<vbuf_prec>(wa * vxy);
                  veptlzx += floatTo<vbuf_prec>(wa * vxz);
                  veptlyy += floatTo<vbuf_prec>(wa * vyy);
                  veptlzy += floatTo<vbuf_prec>(wa * vyz);
                  veptlzz += floatTo<vbuf_prec>(wa * vzz);
                  if CONSTEXPR (do_vdl) {
                     dveptlxx += floatTo<vbuf_prec>(wb * vxx);
                     dveptlyx += floatTo<vbuf_prec>(wb * vxy);
                     dveptlzx += floatTo<vbuf_prec>(wb * vxz);
                     dveptlyy += floatTo<vbuf_prec>(wb * vyy);
                     dveptlzy += floatTo<vbuf_prec>(wb * vyz);
                     dveptlzz += floatTo<vbuf_prec>(wb * vzz);
                  }
               }
            } // end if (include)

            if CONSTEXPR (do_g) {
               frcxi = __shfl_sync(ALL_LANES, frcxi, ilane + 1);
               frcyi = __shfl_sync(ALL_LANES, frcyi, ilane + 1);
               frczi = __shfl_sync(ALL_LANES, frczi, ilane + 1);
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
            constexpr bool tile_local = false;
            real xr = xk[threadIdx.x] - xi[klane];
            real yr = yk[threadIdx.x] - yi[klane];
            real zr = zk[threadIdx.x] - zi[klane];
            real r2 = IMG::img2(xr, yr, zr, TINKER_IMAGE_ARGS);
            if (r2 <= off * off and incl and (eplk or epli[klane])) {
               real r = REAL_SQRT(r2);
               real frc[3];
               pair_dexpol(scrtyp, r, scaleb, cut, off, xr, yr, zr, uix[klane], uiy[klane], uiz[klane], ukx, uky, ukz,
                  springi[klane], sizi[klane], alphai[klane], springk, sizk, alphak, f, frc);
               frcxi += frc[0];
               frcyi += frc[1];
               frczi += frc[2];
               frcxk -= frc[0];
               frcyk -= frc[1];
               frczk -= frc[2];

               if CONSTEXPR (do_v and not tile_local) {
                  real vxx = -xr * frc[0];
                  real vxy = -0.5f * (yr * frc[0] + xr * frc[1]);
                  real vxz = -0.5f * (zr * frc[0] + xr * frc[2]);
                  real vyy = -yr * frc[1];
                  real vyz = -0.5f * (zr * frc[1] + yr * frc[2]);
                  real vzz = -zr * frc[2];
                  veptlxx += floatTo<vbuf_prec>(wa * vxx);
                  veptlyx += floatTo<vbuf_prec>(wa * vxy);
                  veptlzx += floatTo<vbuf_prec>(wa * vxz);
                  veptlyy += floatTo<vbuf_prec>(wa * vyy);
                  veptlzy += floatTo<vbuf_prec>(wa * vyz);
                  veptlzz += floatTo<vbuf_prec>(wa * vzz);
                  if CONSTEXPR (do_vdl) {
                     dveptlxx += floatTo<vbuf_prec>(wb * vxx);
                     dveptlyx += floatTo<vbuf_prec>(wb * vxy);
                     dveptlzx += floatTo<vbuf_prec>(wb * vxz);
                     dveptlyy += floatTo<vbuf_prec>(wb * vyy);
                     dveptlzy += floatTo<vbuf_prec>(wb * vyz);
                     dveptlzz += floatTo<vbuf_prec>(wb * vzz);
                  }
               }
            } // end if (include)

            if CONSTEXPR (do_g) {
               frcxi = __shfl_sync(ALL_LANES, frcxi, ilane + 1);
               frcyi = __shfl_sync(ALL_LANES, frcyi, ilane + 1);
               frczi = __shfl_sync(ALL_LANES, frczi, ilane + 1);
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
         atomic_add(wa * frcxk, gx, k);
         if CONSTEXPR (do_gdl)
            atomic_add(wb * frcxk, dgx, k);
         atomic_add(wa * frcyk, gy, k);
         if CONSTEXPR (do_gdl)
            atomic_add(wb * frcyk, dgy, k);
         atomic_add(wa * frczk, gz, k);
         if CONSTEXPR (do_gdl)
            atomic_add(wb * frczk, dgz, k);
      }
      __syncwarp();
   }

   if CONSTEXPR (do_v) {
      atomic_add(veptlxx, veptlyx, veptlzx, veptlyy, veptlzy, veptlzz, vep, ithread);
   }
   if CONSTEXPR (do_vdl) {
      atomic_add(dveptlxx, dveptlyx, dveptlzx, dveptlyy, dveptlzy, dveptlzz, dvep, ithread);
   }
}

// The pairs of dexpol_cu1 within the cutoff but for the scaled ones, for tilePairs_cu1.
template <class Ver>
struct DexpolTerm
{
   using Vers = Ver;
   static constexpr bool do_g = Ver::g;
   static constexpr bool do_v = Ver::v;
   static constexpr bool do_gdl = Ver::g_dlmda;
   static constexpr bool do_vdl = Ver::v_dlmda;
   static constexpr int NQ = 3;
   static constexpr int NB = NQ;

   grad_prec* gx;
   grad_prec* gy;
   grad_prec* gz;
   grad_prec* dgx;
   grad_prec* dgy;
   grad_prec* dgz;
   real cut;
   real off;
   const real* polarity;
   const real (*uind)[3];
   const real* kpep;
   const real* prepep;
   const real* dmppep;
   const int* lpep;
   ExpolScr scrtyp;
   real f;
   real wa;
   real wb;

   struct alignas(16) Atom
   {
      real x, y, z;
      real spring, siz, alpha;
      int epl;
      real ux, uy, uz;
   };

   __device__
   void load(int i, int atomi, Atom& restrict a) const
   {
      a.spring = (polarity[i] != 0 ? kpep[i] / polarity[i] : 0);
      a.siz = prepep[i];
      a.alpha = dmppep[i];
      a.epl = lpep[i];
      a.ux = uind[i][0];
      a.uy = uind[i][1];
      a.uz = uind[i][2];
   }

   __device__
   bool pairLive(const Atom& ti, const Atom& tk) const
   {
      int epli = ti.epl;
      int eplk = tk.epl;
      return eplk or epli;
   }

   __device__
   int pair(real r2, real xr, real yr, real zr, const Atom& ti, const Atom& tk, TileEnergy& restrict energy,
      real (&restrict fi)[NQ], real (&restrict fk)[NQ]) const
   {
      constexpr real scaleb = 1;
      real springi = ti.spring, sizi = ti.siz, alphai = ti.alpha, uix = ti.ux, uiy = ti.uy, uiz = ti.uz;
      real springk = tk.spring, sizk = tk.siz, alphak = tk.alpha, ukx = tk.ux, uky = tk.uy, ukz = tk.uz;
      real frcxi = 0, frcyi = 0, frczi = 0;
      real frcxk = 0, frcyk = 0, frczk = 0;

      real r = REAL_SQRT(r2);
      real frc[3];
      pair_dexpol(scrtyp, r, scaleb, cut, off, xr, yr, zr, uix, uiy, uiz, ukx, uky, ukz, springi, sizi, alphai, springk,
         sizk, alphak, f, frc);
      frcxi += frc[0];
      frcyi += frc[1];
      frczi += frc[2];
      frcxk -= frc[0];
      frcyk -= frc[1];
      frczk -= frc[2];

      if CONSTEXPR (do_g) {
         fi[0] = frcxi, fk[0] = frcxk;
         fi[1] = frcyi, fk[1] = frcyk;
         fi[2] = frczi, fk[2] = frczk;
      }
      return 0;
   }

   __device__
   static constexpr real scale(int)
   {
      return TILE_SCALE_GRADIENT;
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
