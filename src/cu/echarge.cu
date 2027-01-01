#include "ff/dlmda.h"
#include "ff/echarge.h"
#include "ff/energy.h"
#include "ff/image.h"
#include "ff/modamoeba.h"
#include "ff/pme.h"
#include "ff/pmebrick.h"
#include "ff/spatial.h"
#include "ff/switch.h"
#include "seq/launch.h"
#include "seq/pair_charge.h"
#include "seq/pair_dlmda.h"
#include "seq/triangle.h"
#include <tinker/detail/extfld.hh>

namespace tinker {
#include "echarge_cu1.cc"

template <class Ver, class ETYP>
static void echarge_cu()
{
   // Only a run with a dead atom group pays for the test (elecDeadGroups).
   const int* grp = elecDeadGroups();
   const auto& st = *cspatial_v2_unit;
   const real f = electric / dielec;
   real cut, off, aewald = 0;
   if CONSTEXPR (eq<ETYP, EWALD>()) {
      off = switchOff(Switch::EWALD);
      cut = off; // not used
      PMEUnit pu = epme_unit;
      aewald = pu->aewald;
   } else {
      off = switchOff(Switch::CHARGE);
      cut = switchCut(Switch::CHARGE);
   }

   int ngrid = gpuGridSize(BLOCK_DIM);
   const LmdaFn el = elecChain();
   boxShapeDispatch(box_shape, [&](auto img) {
      using IMG = decltype(img);
      auto ker1 = grp ? echarge_cu1<Ver, IMG, ETYP, true> : echarge_cu1<Ver, IMG, ETYP, false>;
      ker1<<<ngrid, BLOCK_DIM, 0, g::s0>>>(st.n, TINKER_IMAGE_ARGS, nec, ec, demdl_buf, d2emdl2_buf, vir_ec,
         dvirdl_buf, decx, decy, decz, dfdlx, dfdly, dfdlz, cut, off, st.si1.bit0, ncexclude, cexclude,
         cexclude_scale, st.x, st.y, st.z, st.sorted, st.nakpl, st.iakpl, st.niak, st.iak, st.lst, st.akc, ebuffer, f,
         aewald, pchg, pchg_dq, el.d1, el.d2, grp, elecLiveMask());
   });
}

template <class ETYP>
static void echarge_cu2(int vers)
{
   versDispatchAll(vers, __func__, [](auto v) { echarge_cu<decltype(v), ETYP>(); });
}

void echargeNonEwald_cu(int vers)
{
   echarge_cu2<NON_EWALD_TAPER>(vers);
}

void echargeEwaldReal_cu(int vers)
{
   echarge_cu2<EWALD>(vers);
}

// The self energy. Its lambda derivatives, and those of the reciprocal space energy in echargeFphi_cu1, are quadratic
// in the charges, so the first pairs the charges with their derivatives and the second pairs the derivatives alone,
// carried to the main lambda (echarge1.f:ecself1, ecrecip1).
template <class Ver>
__global__
static void echargeSelf_cu1(int n, CountBuffer restrict nec, EnergyBuffer restrict ec, const real* restrict pchg,
   const real* restrict chg0, real fs, const real* restrict dq, real del, real d2el, EnergyBuffer restrict dl1b,
   EnergyBuffer restrict dl2b)
{
   const int ithread = ITHREAD;
   for (int i = ithread; i < n; i += STRIDE) {
      // Tinker counts the self term of every charged atom, one whose charge
      // lambda takes to zero included (echarge3.f).
      if CONSTEXPR (Ver::a)
         if (chg0[i] != 0)
            atomic_add(1, nec, ithread);
      const real chgi = pchg[i];
      if CONSTEXPR (Ver::e)
         atomic_add(fs * chgi * chgi, ec, ithread);
      if CONSTEXPR (Ver::e_dlmda1) {
         const real d1 = 2 * fs * dq[i] * chgi;
         atomic_add(d1 * del, dl1b, ithread);
         if CONSTEXPR (Ver::e_dlmda2)
            atomic_add(2 * fs * dq[i] * dq[i] * del * del + d1 * d2el, dl2b, ithread);
      }
   }
}

// The gradient from the potential of the charges, in the real grid of the in-place C2R FFT (fftbackOneSet), and with
// lambda derivatives also the part of them that takes this potential. With DLGRID, the grid has the potential of the
// charge derivatives instead, for the rest of the second and of the lambda derivative of the force. DL is the order of
// the lambda derivatives of the energy; that of the force comes with the second.
template <class WIN, int DL, bool DLGRID>
__global__
static void echargeFphi_cu1(BrickParam p, const int* restrict offset, const BrickAtom* restrict atoms,
   const real* restrict grid, real f, const real* restrict pchg, grad_prec* restrict gx, grad_prec* restrict gy,
   grad_prec* restrict gz, const real* restrict dq, real del, real d2el, int bufsize, EnergyBuffer restrict dl1b,
   EnergyBuffer restrict dl2b, grad_prec* restrict dfx, grad_prec* restrict dfy, grad_prec* restrict dfz)
{
   constexpr bool do_dl1 = DL >= 1;
   constexpr bool do_dl2 = DL >= 2;
   const int slot = (ITHREAD) & (bufsize - 1);
   extern __shared__ real brick[];
   brick_load<WIN, 1, true>(p, grid, brick);
   const int iend = offset[blockIdx.x + 1];
   for (int ia = brick_first<WIN::bsorder>(offset); ia < iend; ia += brick_stride<WIN::bsorder>()) {
      const int i = atoms[ia].i;
      if (pchg[i] == 0 and not(do_dl1 and dq[i] != 0))
         continue;
      real tuv[1][4];
      brick_fphi<WIN>(atoms[ia], brick, tuv);
      const real3 d = brick_cartesian(p, tuv[0]);
      const real fi = f * pchg[i];
      const real dfi = do_dl1 ? f * dq[i] : 0;
      if CONSTEXPR (not DLGRID) {
         atomic_add(fi * d.x, gx, i);
         atomic_add(fi * d.y, gy, i);
         atomic_add(fi * d.z, gz, i);
         if CONSTEXPR (do_dl1)
            atomic_add(dfi * tuv[0][0] * del, dl1b, slot);
         if CONSTEXPR (do_dl2)
            atomic_add(dfi * tuv[0][0] * d2el, dl2b, slot);
      } else {
         atomic_add(dfi * tuv[0][0] * del * del, dl2b, slot);
      }
      if CONSTEXPR (do_dl2) {
         const real g = (DLGRID ? fi : dfi) * del;
         atomic_add(g * d.x, dfx, i);
         atomic_add(g * d.y, dfy, i);
         atomic_add(g * d.z, dfz, i);
      }
   }
}

template <class Ver>
static void echargeFphiSelf_cu(const real* dlgrid)
{
   const PMEUnit u = epme_unit;
   const real f = electric / dielec;
   const LmdaFn el = elecChain();
   auto stream = use_pme_stream ? g::spme : g::s0;

   if CONSTEXPR (Ver::e) {
      const real fs = -0.5 * f * ewaldSelf(u->aewald).s0;
      launch_k1b(stream, n, echargeSelf_cu1<Ver>, n, nec, ec, pchg, pchgorig ? pchgorig : pchg, fs, pchg_dq, el.d1,
         el.d2, demdl_buf, d2emdl2_buf);
   }

   if CONSTEXPR (Ver::g) {
      constexpr int DL = Ver::e_dlmda2 ? 2 : (Ver::e_dlmda1 ? 1 : 0);
      const Bricks& b = bricksOfGrid(u, stream, true);
      brickWindow<4>(u, [&](auto win) {
         using WIN = decltype(win);
         launchBrickGather<WIN::bsorder>(stream, b, 1, u->qgrid, echargeFphi_cu1<WIN, DL, false>, f, pchg, decx, decy,
            decz, pchg_dq, el.d1, el.d2, bufferSize(), demdl_buf, d2emdl2_buf, dfdlx, dfdly, dfdlz);
         // dlgrid comes with the second lambda derivative (lmdaDerivMask)
         if CONSTEXPR (Ver::e_dlmda2)
            launchBrickGather<WIN::bsorder>(stream, b, 1, dlgrid, echargeFphi_cu1<WIN, 2, true>, f, pchg, decx, decy,
               decz, pchg_dq, el.d1, el.d2, bufferSize(), demdl_buf, d2emdl2_buf, dfdlx, dfdly, dfdlz);
      });
   }
}

void echargeEwaldFphiSelf_cu(int vers, const real* dlgrid)
{
   versDispatchAll(vers, __func__, [&](auto v) { echargeFphiSelf_cu<decltype(v)>(dlgrid); });
}

// With lambda derivatives, each charge derivative takes the place of its
// charge, as the energy is linear in the charges (exfield.f:exfield4).
template <class Ver>
__global__
static void exfieldCharge_cu1(CountBuffer restrict nec, EnergyBuffer restrict ec, VirialBuffer restrict vir_ec,
   grad_prec* restrict decx, grad_prec* restrict decy, grad_prec* restrict decz, int n, real f, real ef1,
   real ef2, real ef3, const real* restrict pchg, const real* restrict x, const real* restrict y,
   const real* restrict z, const real* restrict dq, real del, real d2el, EnergyBuffer restrict dl1b,
   EnergyBuffer restrict dl2b, VirialBuffer restrict dvb, grad_prec* restrict dfx, grad_prec* restrict dfy,
   grad_prec* restrict dfz)
{
   constexpr bool do_e = Ver::e;
   constexpr bool do_a = Ver::a;
   constexpr bool do_g = Ver::g;
   constexpr bool do_v = Ver::v;
   constexpr bool do_dl1 = Ver::e_dlmda1;
   constexpr bool do_dl2 = Ver::e_dlmda2;
   constexpr bool do_gdl = Ver::g_dlmda;
   constexpr bool do_vdl = Ver::v_dlmda;

   int ithread = ITHREAD;
   for (int ii = ithread; ii < n; ii += STRIDE) {
      real xi = x[ii], yi = y[ii], zi = z[ii], ci = pchg[ii];
      real phi = xi * ef1 + yi * ef2 + zi * ef3; // negative potential

      if CONSTEXPR (do_e) {
         real e = -f * ci * phi;
         atomic_add(e, ec, ithread);
         if CONSTEXPR (do_a) {
            if (e != 0)
               atomic_add(1, nec, ithread);
         }
      }
      if CONSTEXPR (do_g) {
         real frx = -f * ef1 * ci;
         real fry = -f * ef2 * ci;
         real frz = -f * ef3 * ci;
         atomic_add(frx, decx, ii);
         atomic_add(fry, decy, ii);
         atomic_add(frz, decz, ii);
         if CONSTEXPR (do_v) {
            real vxx = xi * frx;
            real vyy = yi * fry;
            real vzz = zi * frz;
            real vxy = (yi * frx + xi * fry) / 2;
            real vxz = (zi * frx + xi * frz) / 2;
            real vyz = (zi * fry + yi * frz) / 2;
            atomic_add(vxx, vxy, vxz, vyy, vyz, vzz, vir_ec, ithread);
         }
      }
      if CONSTEXPR (do_dl1) {
         real dci = dq[ii];
         if (dci != 0) {
            real e1 = -f * dci * phi;
            atomic_add(e1 * del, dl1b, ithread);
            if CONSTEXPR (do_dl2)
               atomic_add(e1 * d2el, dl2b, ithread);
            if CONSTEXPR (do_gdl) {
               real frx = -f * ef1 * dci * del;
               real fry = -f * ef2 * dci * del;
               real frz = -f * ef3 * dci * del;
               atomic_add(frx, dfx, ii);
               atomic_add(fry, dfy, ii);
               atomic_add(frz, dfz, ii);
               if CONSTEXPR (do_vdl) {
                  real vxx = xi * frx;
                  real vyy = yi * fry;
                  real vzz = zi * frz;
                  real vxy = (yi * frx + xi * fry) / 2;
                  real vxz = (zi * frx + xi * frz) / 2;
                  real vyz = (zi * fry + yi * frz) / 2;
                  atomic_add(vxx, vxy, vxz, vyy, vyz, vzz, dvb, ithread);
               }
            }
         }
      }
   }
}

template <class Ver>
static void exfieldCharge_cu2()
{
   real f = electric / dielec;
   real ef1 = extfld::texfld[0], ef2 = extfld::texfld[1], ef3 = extfld::texfld[2];
   const LmdaFn el = elecChain();
   launch_k1b(g::s0, n, exfieldCharge_cu1<Ver>, nec, ec, vir_ec, decx, decy, decz, n, f, ef1, ef2, ef3, pchg, x, y,
      z, pchg_dq, el.d1, el.d2, demdl_buf, d2emdl2_buf, dvirdl_buf, dfdlx, dfdly, dfdlz);
}

void exfieldCharge_cu(int vers)
{
   versDispatchAll(vers, __func__, [](auto v) { exfieldCharge_cu2<decltype(v)>(); });
}

__global__
static void pchgScale_cu1(int n, real* restrict pchg, real* restrict dq, const real* restrict pchgorig,
   const int* restrict grp, GrpScale sc)
{
   for (int i = ITHREAD; i < n; i += STRIDE) {
      int g = grp[i];
      real c = pchgorig[i];
      pchg[i] = c * sc.s[g];
      if (dq)
         dq[i] = c * sc.ds[g];
   }
}

void pchgScale_cu(real* pchg, real* dq, const real* pchgorig, const int* grp, GrpScale sc)
{
   launch_k1s(g::s0, n, pchgScale_cu1, n, pchg, dq, pchgorig, grp, sc);
}

// One thread adds the Ewald uniform background charge correction, already
// evaluated on the host, into the first slot of the term's buffers.
__global__
static void ewaldBackgroundAdd_cu1(CountBuffer restrict nc, EnergyBuffer restrict eb, EnergyBuffer restrict dl1b,
   EnergyBuffer restrict dl2b, VirialBuffer restrict vb, VirialBuffer restrict dvb, int count, real e, real dl1,
   real dl2)
{
   if (nc)
      atomic_add(count, nc, 0);
   if (eb)
      atomic_add(e, eb, 0);
   if (dl1b)
      atomic_add(dl1, dl1b, 0);
   if (dl2b)
      atomic_add(dl2, dl2b, 0);
   if (vb)
      atomic_add(-e, (real)0, (real)0, -e, (real)0, -e, vb, 0);
   if (dvb)
      atomic_add(-dl1, (real)0, (real)0, -dl1, (real)0, -dl1, dvb, 0);
}

void ewaldBackgroundAdd_cu(CountBuffer nc, EnergyBuffer eb, EnergyBuffer dl1b, EnergyBuffer dl2b, VirialBuffer vb,
   VirialBuffer dvb, int count, real e, real dl1, real dl2)
{
   ewaldBackgroundAdd_cu1<<<1, 1, 0, g::s0>>>(nc, eb, dl1b, dl2b, vb, dvb, count, e, dl1, dl2);
}

// The net charge of the cell from the monopoles, and with lambda groups its
// lambda derivative, summed in fixed point so that the sum keeps its order.
__global__
static void ewaldNetCharge_cu1(int n, fixed* restrict qnet, const real (*restrict rpole)[MPL_TOTAL],
   const int* restrict grp, GrpScale esc)
{
   real q = 0, dq = 0;
   for (int i = ITHREAD; i < n; i += STRIDE) {
      real c = rpole[i][MPL_PME_0];
      if (grp) {
         q += esc.s[grp[i]] * c;
         dq += esc.ds[grp[i]] * c;
      } else {
         q += c;
      }
   }
   atomic_add(q, qnet, 0);
   if (grp)
      atomic_add(dq, qnet, 1);
}

// The background correction of a net charge that charge flux moves with the
// geometry, as ewaldBackgroundAdd adds it, and the flux potential of every
// atom, dE/dQ = 2 fterm Q, with 2 fterm dQ/dl for the lambda derivative of
// the multipoles (empole1.f, empole4.f).
__global__
static void ewaldBackgroundFlux_cu1(int n, const fixed* restrict qnet, real fterm, real deldl, real d2eldl2,
   CountBuffer restrict nc, EnergyBuffer restrict eb, EnergyBuffer restrict dl1b, EnergyBuffer restrict dl2b,
   VirialBuffer restrict vb, VirialBuffer restrict dvb, real* restrict pot, real* restrict dlpot)
{
   const real q = fixedTo<real>(qnet[0]);
   const real dq = fixedTo<real>(qnet[1]);
   if (ITHREAD == 0) {
      const bool charged = REAL_ABS(q) > (real)1.0e-10;
      const real e = fterm * q * q;
      const real dl1 = 2 * fterm * q * dq * deldl;
      const real dl2 = 2 * fterm * (dq * dq * deldl * deldl + q * dq * d2eldl2);
      if (nc and charged)
         atomic_add(1, nc, 0);
      if (eb)
         atomic_add(e, eb, 0);
      if (dl1b)
         atomic_add(dl1, dl1b, 0);
      if (dl2b)
         atomic_add(dl2, dl2b, 0);
      if (vb)
         atomic_add(-e, (real)0, (real)0, -e, (real)0, -e, vb, 0);
      if (dvb)
         atomic_add(-dl1, (real)0, (real)0, -dl1, (real)0, -dl1, dvb, 0);
   }
   const real c = 2 * fterm * q, dlc = 2 * fterm * dq;
   for (int i = ITHREAD; i < n; i += STRIDE) {
      if (pot)
         pot[i] += c;
      if (dlpot)
         dlpot[i] += dlc;
   }
}

void ewaldBackgroundFlux_cu(fixed* qnet, const int* grp, GrpScale esc, real fterm, real deldl, real d2eldl2,
   CountBuffer nc, EnergyBuffer eb, EnergyBuffer dl1b, EnergyBuffer dl2b, VirialBuffer vb, VirialBuffer dvb,
   real* pot, real* dlpot)
{
   darray::zero(g::q0, 2, qnet);
   launch_k1b(g::s0, n, ewaldNetCharge_cu1, n, qnet, rpole, grp, esc);
   launch_k1b(g::s0, n, ewaldBackgroundFlux_cu1, n, qnet, fterm, deldl, d2eldl2, nc, eb, dl1b, dl2b, vb, dvb,
      pot, dlpot);
}
}
