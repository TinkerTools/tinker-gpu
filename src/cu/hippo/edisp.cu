#include "ff/hippo/edisp.h"
#include "ff/amoeba/upairlist.h"
#include "ff/dlmda.h"
#include "ff/image.h"
#include "ff/nblist.h"
#include "ff/pme.h"
#include "ff/pmebrick.h"
#include "ff/potent.h"
#include "ff/prolate.h"
#include "ff/spatial.h"
#include "ff/switch.h"
#include "seq/dspslot.h"
#include "seq/launch.h"
#include "seq/pair_disp.h"
#include "seq/tilepairs.h"
#include "seq/triangle.h"
#include "tool/error.h"

namespace tinker {
// On the half spectrum, k1 <= nfft1/2, of the nslot real grids of
// gridDispSlots, nslot * stride reals from qgrid, whose transforms are
// weighted pair by pair; each grid then holds the potential its sites feel,
// weighted by the pair weights of its slot, or, if raw, for the lambda
// derivative of the force, its own transform scaled by eterm alone. DL is 0 without lambda derivatives, 1 for the
// first one alone, and 2 for the second one and, with DO_V, the virial one
// (edisp1.f:edrecip1). The potentials are written only if pot, for a gradient.
template <bool DO_E, bool DO_V, int DL>
__global__
static void pmeConvDisp_cu1(int nfft1, int nfft2, int nfft3, real* restrict qgrid, int stride,
   const real* restrict bsmod1, const real* restrict bsmod2, const real* restrict bsmod3, DspFac fac,
   TINKER_IMAGE_PARAMS, EnergyBuffer restrict gpu_e, VirialBuffer restrict gpu_vir, EnergyBuffer restrict gpu_dl1,
   EnergyBuffer restrict gpu_dl2, VirialBuffer restrict gpu_vdl, DispSlots ds, bool raw, bool pot)
{
   constexpr bool DO_DL1 = DL >= 1;
   constexpr bool DO_DL2 = DL >= 2;
   constexpr bool DO_VDL = DO_DL2 and DO_V;

   using ebuf_prec = EnergyBufferTraits::type;
   ebuf_prec ectl, dl1tl, dl2tl;
   if CONSTEXPR (DO_E) {
      ectl = 0;
   }
   if CONSTEXPR (DO_DL1) {
      dl1tl = 0;
   }
   if CONSTEXPR (DO_DL2) {
      dl2tl = 0;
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
   vbuf_prec dvtlxx, dvtlyx, dvtlzx, dvtlyy, dvtlzy, dvtlzz;
   if CONSTEXPR (DO_VDL) {
      dvtlxx = 0;
      dvtlyx = 0;
      dvtlzx = 0;
      dvtlyy = 0;
      dvtlzy = 0;
      dvtlzz = 0;
   }

   const int nslot = ds.nslot;
   const int nx = nfft1 / 2 + 1;
   const int nff = nx * nfft2;
   const int ntot = nff * nfft3;

   // The energy, virial and lambda derivatives of one wavevector from the
   // structure factors of the pair weights.
   auto accumulate = [&](const DspWave& w, real struc2, real strucd, real strucd2) {
      const real eterm = w.eterm, h1 = w.h1, h2 = w.h2, h3 = w.h3, vx = w.vx, vr = w.vr;
      if (w.n != 1) {
         struc2 *= w.n;
         strucd *= w.n;
         strucd2 *= w.n;
      }
      if CONSTEXPR (DO_E or DO_V) {
         real e = eterm * struc2;
         if CONSTEXPR (DO_E) {
            ectl += floatTo<ebuf_prec>(e);
         }
         if CONSTEXPR (DO_V) {
            real vterm = 3 * vx * struc2 * vr;
            real vxx = (h1 * h1 * vterm - e);
            real vxy = h1 * h2 * vterm;
            real vxz = h1 * h3 * vterm;
            real vyy = (h2 * h2 * vterm - e);
            real vyz = h2 * h3 * vterm;
            real vzz = (h3 * h3 * vterm - e);
            vctlxx += floatTo<vbuf_prec>(vxx);
            vctlyx += floatTo<vbuf_prec>(vxy);
            vctlzx += floatTo<vbuf_prec>(vxz);
            vctlyy += floatTo<vbuf_prec>(vyy);
            vctlzy += floatTo<vbuf_prec>(vyz);
            vctlzz += floatTo<vbuf_prec>(vzz);
         }
      }
      if CONSTEXPR (DO_DL1) {
         real edl = eterm * strucd;
         dl1tl += floatTo<ebuf_prec>(edl);
         if CONSTEXPR (DO_DL2) {
            dl2tl += floatTo<ebuf_prec>(eterm * strucd2);
         }
         if CONSTEXPR (DO_VDL) {
            real vtermd = 3 * vx * strucd * vr;
            dvtlxx += floatTo<vbuf_prec>(h1 * h1 * vtermd - edl);
            dvtlyx += floatTo<vbuf_prec>(h1 * h2 * vtermd);
            dvtlzx += floatTo<vbuf_prec>(h1 * h3 * vtermd);
            dvtlyy += floatTo<vbuf_prec>(h2 * h2 * vtermd - edl);
            dvtlzy += floatTo<vbuf_prec>(h2 * h3 * vtermd);
            dvtlzz += floatTo<vbuf_prec>(h3 * h3 * vtermd - edl);
         }
      }
   };

   int ithread = ITHREAD;
   for (int i = ithread; i < ntot; i += STRIDE) {
      if (i == 0) {
         if (pot) {
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
               if (s < nslot) {
                  qgrid[s * stride] = 0;
                  qgrid[s * stride + 1] = 0;
               }
            }
         }
         continue;
      }

      int k3 = i / nff;
      int j = i - k3 * nff;
      int k2 = j / nx;
      int k1 = j - k2 * nx;

      // the transform of each slot at this wavevector
      real q[3][2];
      #pragma unroll
      for (int s = 0; s < 3; ++s) {
         if (s < nslot) {
            q[s][0] = qgrid[s * stride + 2 * i];
            q[s][1] = qgrid[s * stride + 2 * i + 1];
         }
      }

      DspWave w[2];
      real eterm;
      const int nw = dspWaves(true, k1, k2, k3, nfft1, nfft2, nfft3, recipa, recipb, recipc, box_shape, lvec1.x,
         bsmod1, bsmod2, bsmod3, fac, w, eterm);
      real struc2 = 0, strucd = 0, strucd2 = 0;
      if CONSTEXPR (DO_E or DO_V)
         struc2 = dspSlotStruc(nslot, q, ds.w);
      if CONSTEXPR (DO_DL1)
         strucd = dspSlotStruc(nslot, q, ds.dw);
      if CONSTEXPR (DO_DL2)
         strucd2 = dspSlotStruc(nslot, q, ds.d2w);
      // the half spectrum also stands for the partners of its points
      // under conjugation (dspWaves)
      accumulate(w[0], struc2, strucd, strucd2);
      if (nw > 1)
         accumulate(w[1], struc2, strucd, strucd2);

      // the potential of each slot
      #pragma unroll
      for (int s = 0; s < 3; ++s) {
         if (pot and s < nslot) {
            real p0 = q[s][0], p1 = q[s][1];
            if (not raw) {
               p0 = 0;
               p1 = 0;
               #pragma unroll
               for (int t = 0; t < 3; ++t) {
                  if (t < nslot) {
                     p0 += ds.w[s][t] * q[t][0];
                     p1 += ds.w[s][t] * q[t][1];
                  }
               }
            }
            qgrid[s * stride + 2 * i] = eterm * p0;
            qgrid[s * stride + 2 * i + 1] = eterm * p1;
         }
      }
   }

   if CONSTEXPR (DO_E) {
      atomic_add(ectl, gpu_e, ithread);
   }
   if CONSTEXPR (DO_V) {
      atomic_add(vctlxx, vctlyx, vctlzx, vctlyy, vctlzy, vctlzz, gpu_vir, ithread);
   }
   if CONSTEXPR (DO_DL1) {
      atomic_add(dl1tl, gpu_dl1, ithread);
   }
   if CONSTEXPR (DO_DL2) {
      atomic_add(dl2tl, gpu_dl2, ithread);
   }
   if CONSTEXPR (DO_VDL) {
      atomic_add(dvtlxx, dvtlyx, dvtlzx, dvtlyy, dvtlzy, dvtlzz, gpu_vdl, ithread);
   }
}

template <bool DO_E, bool DO_V, int DL>
static void pmeConvDisp_cu2(EnergyBuffer gpu_e, VirialBuffer gpu_v, real* qgrid, int stride, const DispSlots& ds,
   bool raw, bool pot)
{
   PMEUnit u = dpme_unit;
   auto ker = pmeConvDisp_cu1<DO_E, DO_V, DL>;
   int ngrid = gpuGridSize(BLOCK_DIM);
   ker<<<ngrid, BLOCK_DIM, 0, g::s0>>>(u->nfft1, u->nfft2, u->nfft3, qgrid, stride, u->bsmod1, u->bsmod2, u->bsmod3,
      dspFac(u->aewald, boxVolume()), TINKER_IMAGE_ARGS, gpu_e, gpu_v, devdl_buf, d2evdl2_buf, dvirdl_buf, ds, raw,
      pot);
}

template <int DL>
static void pmeConvDisp_cu3(int vers, real* qgrid, int stride, const DispSlots& ds)
{
   bool do_e = vers & calc::energy;
   bool do_v = vers & calc::virial;
   // the lambda derivative of the force reads the potential of every slot
   bool raw = vers & calc::grad_dlmda;
   // the potentials only feed the gradient
   bool pot = vers & calc::grad;
   if CONSTEXPR (DL > 0) {
      // the lambda derivatives always come with the energy (lmdaDerivVers)
      assert(do_e);
      if (do_v)
         pmeConvDisp_cu2<true, true, DL>(edsp, vir_edsp, qgrid, stride, ds, raw, pot);
      else
         pmeConvDisp_cu2<true, false, DL>(edsp, nullptr, qgrid, stride, ds, raw, pot);
   } else if (do_e and do_v) {
      pmeConvDisp_cu2<true, true, DL>(edsp, vir_edsp, qgrid, stride, ds, raw, pot);
   } else if (do_e and not do_v) {
      pmeConvDisp_cu2<true, false, DL>(edsp, nullptr, qgrid, stride, ds, raw, pot);
   } else if (not do_e and do_v) {
      pmeConvDisp_cu2<false, true, DL>(nullptr, vir_edsp, qgrid, stride, ds, raw, pot);
   } else {
      pmeConvDisp_cu2<false, false, DL>(nullptr, nullptr, qgrid, stride, ds, raw, pot);
   }
}

void pmeConvDispSlots_cu(int vers, DispSlots ds, real* grids, int stride)
{
   // the lambda derivatives always come with the energy (lmdaDerivVers)
   if (vers & calc::energy_dlmda2)
      pmeConvDisp_cu3<2>(vers, grids, stride, ds);
   else if (vers & calc::energy_dlmda1)
      pmeConvDisp_cu3<1>(vers, grids, stride, ds);
   else
      pmeConvDisp_cu3<0>(vers, grids, stride, ds);
}
}

namespace tinker {
#include "edisp_cu1.cc"

template <class Ver, class DTYP>
static void edisp_cu(const DispSoft& ds1, const DispSoft& ds2)
{
   const bool on_mlist = dispOnMlist();
   const auto& st = on_mlist ? *mspatial_v2_unit : *dspspatial_v2_unit;
   const unsigned* info = on_mlist ? st.si3.bit0 : st.si1.bit0;
   real cut, off;
   if CONSTEXPR (eq<DTYP, DEWALD>()) {
      off = switchOff(Switch::DEWALD);
      cut = off; // not used
   } else {
      off = switchOff(Switch::DISP);
      cut = switchCut(Switch::DISP);
   }

   real aewald = 0;
   if CONSTEXPR (eq<DTYP, DEWALD>()) {
      PMEUnit pu = dpme_unit;
      aewald = pu->aewald;
   }

   // only a mutation, or the lambda derivatives, pay for the soft core, and
   // only the tail of a hal vdW for its weight (Ewald alone)
   const bool mutated = use(Potent::MUTATE);
   constexpr bool can_hal = eq<DTYP, DEWALD>();
   const bool hal = can_hal and useDHal();
   const DispHal dh = dispHal();
   boxShapeDispatch(box_shape, [&](auto img) {
      using IMG = decltype(img);
      auto launch = [&](auto softtag, auto haltag) {
         constexpr bool SOFTCORE = decltype(softtag)::value, DHAL = decltype(haltag)::value;
         EdispTerm<Ver, DTYP, SOFTCORE, DHAL> term{dedspx, dedspy, dedspz, dfdlx, dfdly, dfdlz, cut, off, csix, adisp,
            aewald, emGroup(), vdwMutclsTable(), ds1, ds2, dh};
         // other cutoffs keep a list of their own
         constexpr bool LIST = eq<DTYP, DEWALD>() and not SOFTCORE and not DHAL and not Ver::a;
         const TileBuffers buf{ndisp, edsp, vir_edsp, devdl_buf, d2evdl2_buf, dvirdl_buf};
         constexpr bool ON = TILE_PAIRS_EWALD<DTYP>;
         auto st1 = on_mlist ? tilePairsSolved_cu<IMG, ON, LIST>(st, info, ndspexclude, off, nullptr, {}, buf, term)
                             : tilePairs_cu<IMG, ON>(st, info, ndspexclude, off, nullptr, {}, buf, term);
         edisp_cu1<Ver, IMG, DTYP, SOFTCORE, DHAL, st1.TILES><<<st1.ngrid, BLOCK_DIM, 0, g::s0>>>(st.n,
            TINKER_IMAGE_ARGS, ndisp, edsp, devdl_buf, d2evdl2_buf, vir_edsp, dvirdl_buf, dedspx, dedspy, dedspz, dfdlx,
            dfdly, dfdlz, cut, off, info, ndspexclude, dspexclude, dspexclude_scale, st.x, st.y, st.z, st.sorted,
            st1.nakpl, st.iakpl, st1.niak, st.iak, st.lst, st.akc, csix, adisp, aewald, emGroup(), vdwMutclsTable(),
            ds1, ds2, dh);
      };
      softCoreVariant<Ver>(mutated, [&](auto softtag) {
         if (hal)
            launch(softtag, std::integral_constant<bool, can_hal>{});
         else
            launch(softtag, std::false_type{});
      });
   });
}

template <class DTYP>
static void edisp_cu2(int vers, const DispSoft& ds1, const DispSoft& ds2)
{
   versDispatchAll(vers, __func__, [&](auto v) { edisp_cu<decltype(v), DTYP>(ds1, ds2); });
}

void edispEwaldReal_cu(int vers, DispSoft ds1, DispSoft ds2)
{
   edisp_cu2<DEWALD>(vers, ds1, ds2);
}

// The self energy of each site, weighted by that of its slot, whose grid starts offset[i] reals into the grids of
// gridDispSlots; a null offset puts every site in slot 0. A site of a dead group has no slot, but its self term of
// weight zero is counted (edisp.f:dspself).
template <bool DO_A>
__global__
static void edispSelf_cu1(int n, CountBuffer restrict ndisp, EnergyBuffer restrict edsp, const real* restrict csix,
   real fs, const int* restrict offset, int stride, DispSlots ds)
{
   const int ithread = ITHREAD;
   for (int i = ithread; i < n; i += STRIDE) {
      const real c = csix[i];
      if (c == 0)
         continue;
      if CONSTEXPR (DO_A)
         atomic_add(1, ndisp, ithread);
      const int off = offset ? offset[i] : 0;
      if (off < 0)
         continue;
      const int s = off / stride;
      atomic_add(fs * ds.w[s][s] * c * c, edsp, ithread);
   }
}

// The reciprocal space gradient that the grid of slot t gives: to the sites of the slot, whose potential it is, or,
// with DO_GDL for the lambda derivative of the force, to the sites of all slots, weighted by the row of their own slot
// and its lambda derivatives (edisp1.f:edrecip1).
template <class WIN, bool DO_GDL>
__global__
static void edispFphi_cu1(BrickParam p, const int* restrict offset, const BrickAtom* restrict atoms,
   const real* restrict grid, const real* restrict csix, const int* restrict start, int stride, int t, DispSlots ds,
   grad_prec* restrict gx, grad_prec* restrict gy, grad_prec* restrict gz, grad_prec* restrict dlx,
   grad_prec* restrict dly, grad_prec* restrict dlz)
{
   extern __shared__ real brick[];
   brick_load<WIN, 1, true>(p, grid, brick);
   const int iend = offset[blockIdx.x + 1];
   for (int ia = brick_first<WIN::bsorder>(offset); ia < iend; ia += brick_stride<WIN::bsorder>()) {
      const int i = atoms[ia].i;
      const int off = start ? start[i] : 0;
      if (csix[i] == 0 or (DO_GDL ? off < 0 : off != t * stride))
         continue;
      real tuv[1][4];
      brick_fphi<WIN>(atoms[ia], brick, tuv);
      const real3 d = brick_cartesian(p, tuv[0]);
      const real c = 2 * csix[i];
      real w = c;
      if CONSTEXPR (DO_GDL) {
         const int s = start[i] / stride;
         w = c * ds.w[s][t];
         const real dw = c * ds.dw[s][t];
         atomic_add(dw * d.x, dlx, i);
         atomic_add(dw * d.y, dly, i);
         atomic_add(dw * d.z, dlz, i);
      }
      atomic_add(w * d.x, gx, i);
      atomic_add(w * d.y, gy, i);
      atomic_add(w * d.z, gz, i);
   }
}

void edispEwaldRecipSelfSlots_cu(int vers, DispSlots ds, const real* grids, int stride, const int* offset)
{
   const PMEUnit u = dpme_unit;
   // the lambda derivatives of the self energy are added on the host
   if (vers & calc::energy) {
      const real fs = ewaldDispSelf(u->aewald).self;
      auto ker = (vers & calc::analyz) ? edispSelf_cu1<true> : edispSelf_cu1<false>;
      launch_k1b(g::s0, n, ker, n, ndisp, edsp, csix, fs, offset, stride, ds);
   }
   if (vers & calc::grad) {
      const Bricks& b = bricksOfGrid(u, g::s0);
      brickSpline<4>(u, [&](auto win) {
         using WIN = decltype(win);
         auto ker = (vers & calc::grad_dlmda) ? edispFphi_cu1<WIN, true> : edispFphi_cu1<WIN, false>;
         for (int t = 0; t < ds.nslot; ++t)
            launchBrickGather<WIN::bsorder>(g::s0, b, 1, grids + t * stride, ker, csix, offset, stride, t, ds, dedspx,
               dedspy, dedspz, dfdlx, dfdly, dfdlz);
      });
   }
}

void edispNonEwald_cu(int vers, DispSoft ds1, DispSoft ds2)
{
   edisp_cu2<NON_EWALD_TAPER>(vers, ds1, ds2);
}
}
