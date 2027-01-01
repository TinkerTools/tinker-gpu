#include "ff/box.h"
#include "ff/elec.h"
#include "ff/modamoeba.h"
#include "ff/pme.h"
#include "seq/add.h"
#include "seq/launch.h"
#include "seq/prolate.h"
#include "tool/error.h"

namespace tinker {
// ONE_SET: the half spectrum, k1 <= nfft1/2, of a real grid, fftfrontOneSet,
// and of dlqgrid with DO_DL; SKEW for a monoclinic or triclinic box, the only
// shapes whose Nyquist planes need the influence function of a second point
template <bool DO_E, bool DO_V, bool DO_DL, bool ONE_SET = false, bool SKEW = false>
__global__
static void pmeConv_cu1(int nfft1, int nfft2, int nfft3, real (*restrict qgrid)[2], real (*restrict dlqgrid)[2],
   const real* restrict bsmod1, const real* restrict bsmod2, const real* restrict bsmod3, real f, real pterm,
   TINKER_IMAGE_PARAMS, real box_volume, EnergyBuffer restrict gpu_e, VirialBuffer restrict gpu_vir,
   VirialBuffer restrict dl_vir, real wdv)
{
   static_assert(not SKEW or ONE_SET, "");
   int ithread = threadIdx.x + blockIdx.x * blockDim.x;
   int stride = blockDim.x * gridDim.x;

   const int nx = ONE_SET ? nfft1 / 2 + 1 : nfft1;
   int nff = nx * nfft2;
   int ntot = nff * nfft3;

   using ebuf_prec = EnergyBufferTraits::type;
   ebuf_prec ectl;
   if CONSTEXPR (DO_E) {
      ectl = 0;
   }
   using vbuf_prec = VirialBufferTraits::type;
   vbuf_prec vctlxx, vctlyx, vctlzx, vctlyy, vctlzy, vctlzz;
   if CONSTEXPR (DO_V) {
      vctlxx = 0;
      vctlyx = 0;
      vctlzx = 0;
      vctlyy = 0;
      vctlzy = 0;
      vctlzz = 0;
   }
   vbuf_prec dvctlxx, dvctlyx, dvctlzx, dvctlyy, dvctlzy, dvctlzz;
   if CONSTEXPR (DO_V and DO_DL) {
      dvctlxx = 0;
      dvctlyx = 0;
      dvctlzx = 0;
      dvctlyy = 0;
      dvctlzy = 0;
      dvctlzz = 0;
   }

   for (int i = ithread; i < ntot; i += stride) {
      if (i == 0) {
         qgrid[0][0] = 0;
         qgrid[0][1] = 0;
         if CONSTEXPR (DO_DL) {
            dlqgrid[0][0] = 0;
            dlqgrid[0][1] = 0;
         }
         continue;
      }

      int k3 = i / nff;
      int j = i - k3 * nff;
      int k2 = j / nx;
      int k1 = j - k2 * nx;

      int r1 = (k1 < (nfft1 + 1) / 2) ? k1 : (k1 - nfft1);
      int r2 = (k2 < (nfft2 + 1) / 2) ? k2 : (k2 - nfft2);
      int r3 = (k3 < (nfft3 + 1) / 2) ? k3 : (k3 - nfft3);

      real gridx = qgrid[i][0];
      real gridy = qgrid[i][1];
      real dlgridx, dlgridy;
      if CONSTEXPR (DO_DL) {
         dlgridx = dlqgrid[i][0];
         dlgridy = dlqgrid[i][1];
      }

      // the influence function at the wavevector of the indices k taken as r,
      // with its h vector and ewald_chi() term, zero past the reach of the function
      auto influence = [&](int s1, int s2, int s3, int p1, int p2, int p3, real& h1, real& h2, real& h3, real& hsq,
                          real& term) {
         h1 = recipa.x * s1 + recipb.x * s2 + recipc.x * s3;
         h2 = recipa.y * s1 + recipb.y * s2 + recipc.y * s3;
         h3 = recipa.z * s1 + recipb.z * s2 + recipc.z * s3;
         hsq = h1 * h1 + h2 * h2 + h3 * h3;
         real ex;
         if (ewald_chi(hsq, pterm, ex, term)) {
            real denom = hsq * pi * box_volume * bsmod1[p1] * bsmod2[p2] * bsmod3[p3];
            ex /= denom;
            if (box_shape == BoxShape::UNBOUND)
               ex *= (1 - REAL_COS(pi * lvec1.x * REAL_SQRT(hsq)));
            else if (box_shape == BoxShape::OCT)
               if ((p1 + p2 + p3) & 1)
                  ex = 0; // end if ((k1 + k2 + k3) % 2 != 0)
         }
         return ex;
      };

      // The energy, virial and lambda derivative virial of one wavevector,
      // counted n times.
      auto accumulate = [&](real ex, real h1, real h2, real h3, real hsq, real term, real n) {
         if (ex == 0)
            return;
         if CONSTEXPR (DO_E or DO_V) {
            real struc2 = gridx * gridx + gridy * gridy;
            real eterm = 0.5f * f * ex * struc2 * n;
            if CONSTEXPR (DO_E) {
               ectl += floatTo<ebuf_prec>(eterm);
            }
            if CONSTEXPR (DO_V) {
               real vterm = (2 / hsq) * (1 - term) * eterm;
               real vxx = (h1 * h1 * vterm - eterm);
               real vyx = h1 * h2 * vterm;
               real vzx = h1 * h3 * vterm;
               real vyy = (h2 * h2 * vterm - eterm);
               real vzy = h2 * h3 * vterm;
               real vzz = (h3 * h3 * vterm - eterm);
               vctlxx += floatTo<vbuf_prec>(vxx);
               vctlyx += floatTo<vbuf_prec>(vyx);
               vctlzx += floatTo<vbuf_prec>(vzx);
               vctlyy += floatTo<vbuf_prec>(vyy);
               vctlzy += floatTo<vbuf_prec>(vzy);
               vctlzz += floatTo<vbuf_prec>(vzz);

               if CONSTEXPR (DO_DL) {
                  // as eterm: the cross structure factor of two real grids is
                  // the same at the partner
                  real dstruc2dl = 2 * (gridx * dlgridx + gridy * dlgridy);
                  real dldeterm = 0.5f * f * ex * dstruc2dl * n;
                  real dldvterm = (2 / hsq) * (1 - term) * dldeterm;
                  dvctlxx += floatTo<vbuf_prec>(wdv * (h1 * h1 * dldvterm - dldeterm));
                  dvctlyx += floatTo<vbuf_prec>(wdv * h1 * h2 * dldvterm);
                  dvctlzx += floatTo<vbuf_prec>(wdv * h1 * h3 * dldvterm);
                  dvctlyy += floatTo<vbuf_prec>(wdv * (h2 * h2 * dldvterm - dldeterm));
                  dvctlzy += floatTo<vbuf_prec>(wdv * h2 * h3 * dldvterm);
                  dvctlzz += floatTo<vbuf_prec>(wdv * (h3 * h3 * dldvterm - dldeterm));
               }
            }
         }
      };

      real h1, h2, h3, hsq, term;
      real expterm = influence(r1, r2, r3, k1, k2, k3, h1, h2, h3, hsq, term);
      // ONE_SET: a point with 0 < k1 < nfft1/2 also stands for its missing
      // conjugate, at the same structure factors: at -k it counts twice, but
      // on a plane of Nyquist indices it is not at -k and takes its own h, and
      // the potential, which must stay Hermitian as a full transform's real
      // part is, takes the mean influence function of the two; only a skewed
      // box gives the partner another |h| (dspWaves)
      if CONSTEXPR (ONE_SET) {
         const bool doubled = k1 != 0 and 2 * k1 != nfft1;
         const bool nyquist = 2 * k1 == nfft1 or 2 * k2 == nfft2 or 2 * k3 == nfft3;
         if (nyquist and (DO_E or DO_V or SKEW)) {
            int p1 = k1 ? nfft1 - k1 : 0;
            int p2 = k2 ? nfft2 - k2 : 0;
            int p3 = k3 ? nfft3 - k3 : 0;
            int s1 = (p1 < (nfft1 + 1) / 2) ? p1 : (p1 - nfft1);
            int s2 = (p2 < (nfft2 + 1) / 2) ? p2 : (p2 - nfft2);
            int s3 = (p3 < (nfft3 + 1) / 2) ? p3 : (p3 - nfft3);
            real g1, g2, g3, gsq, gterm, expp;
            if CONSTEXPR (SKEW) {
               expp = influence(s1, s2, s3, p1, p2, p3, g1, g2, g3, gsq, gterm);
            } else {
               g1 = recipa.x * s1 + recipb.x * s2 + recipc.x * s3;
               g2 = recipa.y * s1 + recipb.y * s2 + recipc.y * s3;
               g3 = recipa.z * s1 + recipb.z * s2 + recipc.z * s3;
               gsq = hsq, gterm = term, expp = expterm;
            }
            if (doubled)
               accumulate(expp, g1, g2, g3, gsq, gterm, 1);
            accumulate(expterm, h1, h2, h3, hsq, term, 1);
            expterm = (expterm + expp) / 2;
         } else {
            accumulate(expterm, h1, h2, h3, hsq, term, doubled ? 2 : 1);
         }
      } else {
         accumulate(expterm, h1, h2, h3, hsq, term, 1);
      }

      // complete the transformation of the PME grid
      qgrid[i][0] = gridx * expterm;
      qgrid[i][1] = gridy * expterm;
      if CONSTEXPR (DO_DL) {
         dlqgrid[i][0] = dlgridx * expterm;
         dlqgrid[i][1] = dlgridy * expterm;
      }
   }

   if CONSTEXPR (DO_E) {
      atomic_add(ectl, gpu_e, ithread);
   }
   if CONSTEXPR (DO_V) {
      atomic_add(vctlxx, vctlyx, vctlzx, vctlyy, vctlzy, vctlzz, gpu_vir, ithread);
      if CONSTEXPR (DO_DL) {
         atomic_add(dvctlxx, dvctlyx, dvctlzx, dvctlyy, dvctlzy, dvctlzz, dl_vir, ithread);
      }
   }
}

template <bool DO_E, bool DO_V, bool DO_DL, bool ONE_SET = false>
static void pmeConv_cu2(PMEUnit pme_u, real* dlgrid, EnergyBuffer gpu_e, VirialBuffer gpu_vir, VirialBuffer dl_vir,
   real wdv = 0)
{
   auto& st = *pme_u;
   real(*restrict qgrid)[2] = reinterpret_cast<real(*)[2]>(st.qgrid);
   real(*restrict dlqgrid)[2] = reinterpret_cast<real(*)[2]>(dlgrid);
   const real* bsmod1 = st.bsmod1;
   const real* bsmod2 = st.bsmod2;
   const real* bsmod3 = st.bsmod3;

   int n1 = st.nfft1;
   int n2 = st.nfft2;
   int n3 = st.nfft3;

   real f = electric / dielec;
   real pterm = ewaldRecipFactor(st.aewald);
   real box_volume = boxVolume();

   // only the half spectrum has a SKEW copy; ONE_SET stands in for true, since
   // the device code is C++14 and a plain branch would instantiate both
   constexpr bool SKEW = ONE_SET;
   auto ker = pmeConv_cu1<DO_E, DO_V, DO_DL, ONE_SET>;
   if (ONE_SET and (box_shape == BoxShape::MONO or box_shape == BoxShape::TRI))
      ker = pmeConv_cu1<DO_E, DO_V, DO_DL, ONE_SET, SKEW>;
   auto stream = use_pme_stream ? g::spme : g::s0;
   int ngrid = gpuGridSize(BLOCK_DIM);
   ker<<<ngrid, BLOCK_DIM, 0, stream>>>(n1, n2, n3, qgrid, dlqgrid, bsmod1, bsmod2, bsmod3, f, pterm,
      TINKER_IMAGE_ARGS, box_volume, gpu_e, gpu_vir, dl_vir, wdv);
}

template <bool ONE_SET>
static void pmeConv_cu3(PMEUnit pme_u, EnergyBuffer gpu_e, VirialBuffer gpu_vir)
{
   if (gpu_vir == nullptr) {
      if (gpu_e == nullptr) {
         pmeConv_cu2<false, false, false, ONE_SET>(pme_u, nullptr, nullptr, nullptr, nullptr);
      } else {
         pmeConv_cu2<true, false, false, ONE_SET>(pme_u, nullptr, gpu_e, nullptr, nullptr);
      }
   } else {
      if (gpu_e == nullptr) {
         pmeConv_cu2<false, true, false, ONE_SET>(pme_u, nullptr, nullptr, gpu_vir, nullptr);
      } else {
         pmeConv_cu2<true, true, false, ONE_SET>(pme_u, nullptr, gpu_e, gpu_vir, nullptr);
      }
   }
}

void pmeConv_cu(PMEUnit pme_u, EnergyBuffer gpu_e, VirialBuffer gpu_vir)
{
   pmeConv_cu3<false>(pme_u, gpu_e, gpu_vir);
}

void pmeConvOneSet_cu(PMEUnit pme_u)
{
   pmeConv_cu3<true>(pme_u, nullptr, nullptr);
}

void pmeConvOneSet_cu(PMEUnit pme_u, EnergyBuffer gpu_e, VirialBuffer gpu_vir)
{
   pmeConv_cu3<true>(pme_u, gpu_e, gpu_vir);
}

// Every caller of the lambda convolutions takes the second lambda derivatives,
// and lmdaDerivMask gives such a version with the virial the lambda derivative
// of the virial too, so the two come together.
static void pmeConvDlmdaVirial(VirialBuffer dl_vir)
{
   if (dl_vir == nullptr)
      TINKER_THROW("The reciprocal virial with lambda derivatives needs the lambda derivative of the virial.");
}

void pmeConvDlmda_cu(PMEUnit pme_u, PMEUnit dlpme_u, VirialBuffer gpu_vir, VirialBuffer dl_vir, real wdv)
{
   real* dlgrid = dlpme_u->qgrid;
   if (gpu_vir == nullptr) {
      pmeConv_cu2<false, false, true>(pme_u, dlgrid, nullptr, nullptr, nullptr);
      return;
   }
   pmeConvDlmdaVirial(dl_vir);
   pmeConv_cu2<false, true, true>(pme_u, dlgrid, nullptr, gpu_vir, dl_vir, wdv);
}

void pmeConvOneSetDlmda_cu(PMEUnit pme_u, real* dlgrid, EnergyBuffer gpu_e, VirialBuffer gpu_vir,
   VirialBuffer dl_vir, real wdv)
{
   if (gpu_vir)
      pmeConvDlmdaVirial(dl_vir);
   else if (dl_vir)
      TINKER_THROW("The lambda derivative of the reciprocal virial needs the virial.");
   if (gpu_vir == nullptr) {
      if (gpu_e == nullptr)
         pmeConv_cu2<false, false, true, true>(pme_u, dlgrid, nullptr, nullptr, nullptr);
      else
         pmeConv_cu2<true, false, true, true>(pme_u, dlgrid, gpu_e, nullptr, nullptr);
   } else {
      if (gpu_e == nullptr)
         pmeConv_cu2<false, true, true, true>(pme_u, dlgrid, nullptr, gpu_vir, dl_vir, wdv);
      else
         pmeConv_cu2<true, true, true, true>(pme_u, dlgrid, gpu_e, gpu_vir, dl_vir, wdv);
   }
}
}

namespace tinker {
__device__
inline void rpoleToCmpAtomI(int i, real (*restrict cmp)[10], const real (*restrict rpole)[MPL_TOTAL])
{
   cmp[i][0] = rpole[i][MPL_PME_0];
   cmp[i][1] = rpole[i][MPL_PME_X];
   cmp[i][2] = rpole[i][MPL_PME_Y];
   cmp[i][3] = rpole[i][MPL_PME_Z];
   cmp[i][4] = rpole[i][MPL_PME_XX];
   cmp[i][5] = rpole[i][MPL_PME_YY];
   cmp[i][6] = rpole[i][MPL_PME_ZZ];
   cmp[i][7] = 2 * rpole[i][MPL_PME_XY];
   cmp[i][8] = 2 * rpole[i][MPL_PME_XZ];
   cmp[i][9] = 2 * rpole[i][MPL_PME_YZ];
}

template <bool BUILD_DL>
__device__
inline void rpoleToCmpDlmdaAtomI(int i, real (*restrict cmp)[10], real (*restrict dlcmp)[10],
   const real (*restrict rpole)[MPL_TOTAL], const int* restrict grp, GrpScale esc)
{
   real m[10];
   m[0] = rpole[i][MPL_PME_0];
   m[1] = rpole[i][MPL_PME_X];
   m[2] = rpole[i][MPL_PME_Y];
   m[3] = rpole[i][MPL_PME_Z];
   m[4] = rpole[i][MPL_PME_XX];
   m[5] = rpole[i][MPL_PME_YY];
   m[6] = rpole[i][MPL_PME_ZZ];
   m[7] = 2 * rpole[i][MPL_PME_XY];
   m[8] = 2 * rpole[i][MPL_PME_XZ];
   m[9] = 2 * rpole[i][MPL_PME_YZ];

   real scale = esc.s[grp[i]];
   #pragma unroll
   for (int k = 0; k < 10; ++k)
      cmp[i][k] = scale * m[k];
   if CONSTEXPR (BUILD_DL) {
      real dscale = esc.ds[grp[i]];
      #pragma unroll
      for (int k = 0; k < 10; ++k)
         dlcmp[i][k] = dscale * m[k];
   }
}

__global__
void rpoleToCmp_cu1(int n, real (*restrict cmp)[10], const real (*restrict rpole)[MPL_TOTAL])
{
   for (int i = ITHREAD; i < n; i += STRIDE)
      rpoleToCmpAtomI(i, cmp, rpole);
}

template <bool BUILD_DL>
__global__
void rpoleToCmpDlmda_cu1(int n, real (*restrict cmp)[10], real (*restrict dlcmp)[10],
   const real (*restrict rpole)[MPL_TOTAL], const int* restrict grp, GrpScale esc)
{
   for (int i = ITHREAD; i < n; i += STRIDE)
      rpoleToCmpDlmdaAtomI<BUILD_DL>(i, cmp, dlcmp, rpole, grp, esc);
}

void rpoleToCmp_cu()
{
   launch_k1s(g::s0, n, rpoleToCmp_cu1, n, cmp, rpole);
}

void rpoleToCmpDlmda_cu(bool build_dl)
{
   if (build_dl)
      launch_k1s(g::s0, n, rpoleToCmpDlmda_cu1<true>, n, cmp, dlcmp, rpole, emGroup(), grpScale(elam));
   else
      launch_k1s(g::s0, n, rpoleToCmpDlmda_cu1<false>, n, cmp, dlcmp, rpole, emGroup(), grpScale(elam));
}

__global__
void cmpToFmp_cu1(int n, const real (*restrict cmp)[10], real (*restrict fmp)[10], int nfft1, int nfft2, int nfft3,
   TINKER_IMAGE_PARAMS)
{
   // see also subroutine cart_to_frac in pmestuf.f
   // set the reciprocal vector transformation matrix
   real a[3][3];
   a[0][0] = nfft1 * recipa.x;
   a[0][1] = nfft2 * recipb.x;
   a[0][2] = nfft3 * recipc.x;
   a[1][0] = nfft1 * recipa.y;
   a[1][1] = nfft2 * recipb.y;
   a[1][2] = nfft3 * recipc.y;
   a[2][0] = nfft1 * recipa.z;
   a[2][1] = nfft2 * recipb.z;
   a[2][2] = nfft3 * recipc.z;

   for (int iatom = ITHREAD; iatom < n; iatom += STRIDE) {
      // data qi1  / 1, 2, 3, 1, 1, 2 /
      // data qi2  / 1, 2, 3, 2, 3, 3 /
      constexpr int qi1[] = {0, 1, 2, 0, 0, 1};
      constexpr int qi2[] = {0, 1, 2, 1, 2, 2};
      real ctf6[6][6];
      // get the Cartesian to fractional conversion matrix
      for (int i1 = 0; i1 < 3; ++i1) {
         int k = qi1[i1];
         for (int i2 = 0; i2 < 6; ++i2) {
            int i = qi1[i2];
            int j = qi2[i2];
            ctf6[i2][i1] = a[i][k] * a[j][k];
         }
      }
      for (int i1 = 3; i1 < 6; ++i1) {
         int k = qi1[i1];
         int m = qi2[i1];
         for (int i2 = 0; i2 < 6; ++i2) {
            int i = qi1[i2];
            int j = qi2[i2];
            ctf6[i2][i1] = a[i][k] * a[j][m] + a[j][k] * a[i][m];
         }
      }

      // apply the transformation to get the fractional multipoles
      real cmpi[10], fmpi[10];
      cmpi[0] = cmp[iatom][0];
      cmpi[1] = cmp[iatom][1];
      cmpi[2] = cmp[iatom][2];
      cmpi[3] = cmp[iatom][3];
      cmpi[4] = cmp[iatom][4];
      cmpi[5] = cmp[iatom][5];
      cmpi[6] = cmp[iatom][6];
      cmpi[7] = cmp[iatom][7];
      cmpi[8] = cmp[iatom][8];
      cmpi[9] = cmp[iatom][9];

      fmpi[0] = cmpi[0];
      for (int j = 1; j < 4; ++j) {
         fmpi[j] = 0;
         for (int k = 1; k < 4; ++k) {
            fmpi[j] += a[k - 1][j - 1] * cmpi[k];
         }
      }
      for (int j = 4; j < 10; ++j) {
         fmpi[j] = 0;
         for (int k = 4; k < 10; ++k) {
            fmpi[j] += ctf6[k - 4][j - 4] * cmpi[k];
         }
      }

      fmp[iatom][0] = fmpi[0];
      fmp[iatom][1] = fmpi[1];
      fmp[iatom][2] = fmpi[2];
      fmp[iatom][3] = fmpi[3];
      fmp[iatom][4] = fmpi[4];
      fmp[iatom][5] = fmpi[5];
      fmp[iatom][6] = fmpi[6];
      fmp[iatom][7] = fmpi[7];
      fmp[iatom][8] = fmpi[8];
      fmp[iatom][9] = fmpi[9];
   }
}

void cmpToFmp_cu(PMEUnit pme_u, const real (*cmp)[10], real (*fmp)[10])
{
   auto& st = *pme_u;
   int nfft1 = st.nfft1;
   int nfft2 = st.nfft2;
   int nfft3 = st.nfft3;

   launch_k1s(g::s0, n, cmpToFmp_cu1, n, cmp, fmp, nfft1, nfft2, nfft3, TINKER_IMAGE_ARGS);
}

__global__
void cuindToFuind_cu1(int n, const real (*restrict cind)[3], const real (*restrict cinp)[3], real (*restrict fuind)[3],
   real (*restrict fuinp)[3], int nfft1, int nfft2, int nfft3, TINKER_IMAGE_PARAMS)
{
   real a[3][3];
   a[0][0] = nfft1 * recipa.x;
   a[0][1] = nfft2 * recipb.x;
   a[0][2] = nfft3 * recipc.x;
   a[1][0] = nfft1 * recipa.y;
   a[1][1] = nfft2 * recipb.y;
   a[1][2] = nfft3 * recipc.y;
   a[2][0] = nfft1 * recipa.z;
   a[2][1] = nfft2 * recipb.z;
   a[2][2] = nfft3 * recipc.z;

   for (int i = ITHREAD; i < n; i += STRIDE) {
      for (int j = 0; j < 3; ++j) {
         fuind[i][j] = a[0][j] * cind[i][0] + a[1][j] * cind[i][1] + a[2][j] * cind[i][2];
         if (cinp)
            fuinp[i][j] = a[0][j] * cinp[i][0] + a[1][j] * cinp[i][1] + a[2][j] * cinp[i][2];
      }
   }
}

void cuindToFuind_cu(PMEUnit pme_u, const real (*cind)[3], const real (*cinp)[3], //
   real (*fuind)[3], real (*fuinp)[3])
{
   auto& st = *pme_u;
   int nfft1 = st.nfft1;
   int nfft2 = st.nfft2;
   int nfft3 = st.nfft3;

   launch_k1s(g::s0, n, cuindToFuind_cu1, n, cind, cinp, fuind, fuinp, nfft1, nfft2, nfft3, TINKER_IMAGE_ARGS);
}

__global__
void fphiToCphi_cu1(int n, const real (*restrict fphi)[20], real (*restrict cphi)[10], int nfft1, int nfft2, int nfft3,
   TINKER_IMAGE_PARAMS)
{
   // see also subroutine frac_to_cart in pmestuf.f
   // set the reciprocal vector transformation matrix
   real a[3][3];
   a[0][0] = nfft1 * recipa.x;
   a[1][0] = nfft2 * recipb.x;
   a[2][0] = nfft3 * recipc.x;
   a[0][1] = nfft1 * recipa.y;
   a[1][1] = nfft2 * recipb.y;
   a[2][1] = nfft3 * recipc.y;
   a[0][2] = nfft1 * recipa.z;
   a[1][2] = nfft2 * recipb.z;
   a[2][2] = nfft3 * recipc.z;

   for (int iatom = ITHREAD; iatom < n; iatom += STRIDE) {
      // data qi1  / 1, 2, 3, 1, 1, 2 /
      // data qi2  / 1, 2, 3, 2, 3, 3 /
      constexpr int qi1[] = {0, 1, 2, 0, 0, 1};
      constexpr int qi2[] = {0, 1, 2, 1, 2, 2};

      real ftc6[6][6];
      // get the fractional to Cartesian conversion matrix
      for (int i1 = 0; i1 < 3; ++i1) {
         int k = qi1[i1];
         for (int i2 = 0; i2 < 3; ++i2) {
            int i = qi1[i2];
            ftc6[i2][i1] = a[i][k] * a[i][k];
         }
         for (int i2 = 3; i2 < 6; ++i2) {
            int i = qi1[i2];
            int j = qi2[i2];
            ftc6[i2][i1] = 2 * a[i][k] * a[j][k];
         }
      }

      for (int i1 = 3; i1 < 6; ++i1) {
         int k = qi1[i1];
         int m = qi2[i1];
         for (int i2 = 0; i2 < 3; ++i2) {
            int i = qi1[i2];
            ftc6[i2][i1] = a[i][k] * a[i][m];
         }
         for (int i2 = 3; i2 < 6; ++i2) {
            int i = qi1[i2];
            int j = qi2[i2];
            ftc6[i2][i1] = a[i][k] * a[j][m] + a[i][m] * a[j][k];
         }
      }

      // apply the transformation to get the Cartesian potential
      real fphii[10], cphii[10];
      fphii[0] = fphi[iatom][0];
      fphii[1] = fphi[iatom][1];
      fphii[2] = fphi[iatom][2];
      fphii[3] = fphi[iatom][3];
      fphii[4] = fphi[iatom][4];
      fphii[5] = fphi[iatom][5];
      fphii[6] = fphi[iatom][6];
      fphii[7] = fphi[iatom][7];
      fphii[8] = fphi[iatom][8];
      fphii[9] = fphi[iatom][9];

      cphii[0] = fphii[0];
      for (int j = 1; j < 4; ++j) {
         cphii[j] = 0;
         for (int k = 1; k < 4; ++k) {
            cphii[j] += a[k - 1][j - 1] * fphii[k];
         }
      }
      for (int j = 4; j < 10; ++j) {
         cphii[j] = 0;
         for (int k = 4; k < 10; ++k) {
            cphii[j] += ftc6[k - 4][j - 4] * fphii[k];
         }
      }

      cphi[iatom][0] = cphii[0];
      cphi[iatom][1] = cphii[1];
      cphi[iatom][2] = cphii[2];
      cphi[iatom][3] = cphii[3];
      cphi[iatom][4] = cphii[4];
      cphi[iatom][5] = cphii[5];
      cphi[iatom][6] = cphii[6];
      cphi[iatom][7] = cphii[7];
      cphi[iatom][8] = cphii[8];
      cphi[iatom][9] = cphii[9];
   }
}

void fphiToCphi_cu(PMEUnit pme_u, const real (*fphi)[20], real (*cphi)[10])
{
   auto& st = *pme_u;
   int nfft1 = st.nfft1;
   int nfft2 = st.nfft2;
   int nfft3 = st.nfft3;

   launch_k1s(g::s0, n, fphiToCphi_cu1, n, fphi, cphi, nfft1, nfft2, nfft3, TINKER_IMAGE_ARGS);
}
}
