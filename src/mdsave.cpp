#include "ff/amoeba/empole.h"
#include "ff/dlmda.h"
#include "ff/energy.h"
#include "ff/eost.h"
#include "ff/efep.h"
#include "ff/ethrmint.h"
#include "ff/modamoeba.h"
#include "ff/modhippo.h"
#include "ff/ost.h"
#include "ff/potent.h"
#include "ff/tbias.h"
#include "md/misc.h"
#include "md/pq.h"
#include "tool/cudalib.h"
#include "tool/iofortstr.h"
#include <condition_variable>
#include <fstream>
#include <future>
#include <mutex>
#include <tinker/detail/atomid.hh>
#include <tinker/detail/atoms.hh>
#include <tinker/detail/couple.hh>
#include <tinker/detail/deriv.hh>
#include <tinker/detail/dlmda.hh>
#include <tinker/detail/expol.hh>
#include <tinker/detail/files.hh>
#include <tinker/detail/moldyn.hh>
#include <tinker/detail/mpole.hh>
#include <tinker/detail/mutant.hh>
#include <tinker/detail/ost.hh>
#include <tinker/detail/output.hh>
#include <tinker/detail/polar.hh>
#include <tinker/detail/polpot.hh>
#include <tinker/detail/fep.hh>
#include <tinker/detail/thrmint.hh>
#include <tinker/detail/titles.hh>
#include <tinker/detail/units.hh>
#include <tinker/routines.h>

#if TINKER_CUDART
#include "tool/error.h"
#include "tool/gpucard.h"
#include <cuda_runtime.h>
#endif

namespace tinker {
static std::mutex mtx_dup, mtx_write;
static std::condition_variable cv_dup, cv_write;
static bool idle_dup, idle_write;
static std::future<void> fut_dup_then_write;

static bool mdsaveUseUind()
{
   return (static_cast<bool>(output::uindsave) or static_cast<bool>(output::tefsave)
             or static_cast<bool>(output::usyssave))
      and use(Potent::POLAR);
}

static bool mdsaveUseUstc()
{
   return static_cast<bool>(output::ustcsave) or static_cast<bool>(output::uchgsave)
      or static_cast<bool>(output::usyssave);
}

static bool mdsaveUseUdir()
{
   return (static_cast<bool>(output::udirsave) or static_cast<bool>(output::defsave)) and use(Potent::POLAR);
}

static bool mdsaveUseExpolUdir()
{
   return static_cast<bool>(polpot::use_expol) and static_cast<bool>(output::udirsave) and use(Potent::POLAR);
}

static bool mdsaveUseExpolTef()
{
   return static_cast<bool>(polpot::use_expol) and static_cast<bool>(output::tefsave) and use(Potent::POLAR);
}

#if TINKER_CUDART
static cudaEvent_t mdsave_begin_event, mdsave_end_event;
#endif
static real (*dup_buf_uind)[3];
static real (*dup_buf_udir)[3];
static real (*dup_buf_rpole)[MPL_TOTAL];
static real (*dup_buf_polinv)[3][3];
static real (*dup_buf_polscale)[3][3];
static energy_prec dup_buf_esum;
static energy_prec dup_buf_eksum;
static Box dup_buf_box;
static pos_prec *dup_buf_x, *dup_buf_y, *dup_buf_z;
static vel_prec *dup_buf_vx, *dup_buf_vy, *dup_buf_vz;
static grad_prec *dup_buf_gx, *dup_buf_gy, *dup_buf_gz;
static int lmda_snap_mask;
static bool lmda_snap_active;
static double s_lambda, s_dedl;
static bool bias_snap_active;
static double s_ostdgdl, s_bdgdl, s_lmdaddgdl, s_lmdadeltag;
static double s_deltagkernel, s_deltagsample;
static double s_lmdatheta, s_lmdavtheta;
static int s_nlmdamctry, s_nlmdamcacc;
static int s_lmdastep, s_nflmda, s_fli0;
static int s_nlmdahist, s_sizelmdahist, s_hist_first;
static std::vector<int> s_khist, s_ihist;
static std::vector<double> s_lhist, s_fhist, s_hhist, s_wlhist, s_wfhist;
static int s_nmetahist, s_sizemetahist, s_meta_first;
static std::vector<double> s_mlhist, s_mhhist, s_mwhist;
static std::vector<int> s_mihist;
static bool ti_snap_active;
static int s_tinbcount, s_ti_first;
static std::vector<double> s_tihist, s_tidedl, s_tisd;

static void mdsaveDupLmda()
{
   lmda_snap_mask = lmdaDerivMask(rc_flag, use_dlmda);
   // free energy perturbation has no lambda derivative, but each frame still
   // prints the lambda of its window
   lmda_snap_active = lmda_snap_mask or use_fep;
   if (not lmda_snap_active)
      return;

   s_lambda = lambda;
   if (lmda_snap_mask & calc::energy_dlmda1)
      s_dedl = dedl;
}

static void mdsaveWriteLmda()
{
   if (not lmda_snap_active)
      return;

   mutant::lambda = s_lambda;
   if (lmda_snap_mask & calc::energy_dlmda1)
      dlmda::dedl = s_dedl;
}

static void mdsaveDupLmdaBias()
{
   bias_snap_active = use_ost or use_meta or use_abf;
   if (not bias_snap_active)
      return;

   s_lmdastep = lmdastep;
   s_nflmda = nflmda;
   s_fli0 = fli0;
   s_ostdgdl = ostdgdl;
   s_bdgdl = bdgdl;
   s_lmdaddgdl = lmdaddgdl;
   s_lmdadeltag = lmdadeltag;
   s_deltagkernel = deltagkernel;
   s_deltagsample = deltagsample;
   s_lmdatheta = lmdatheta;
   s_lmdavtheta = lmdavtheta;
   s_nlmdamctry = nlmdamctry;
   s_nlmdamcacc = nlmdamcacc;

   s_khist.clear(), s_ihist.clear(), s_lhist.clear(), s_fhist.clear();
   s_hhist.clear(), s_wlhist.clear(), s_wfhist.clear();
   s_nlmdahist = nlmdahist;
   s_sizelmdahist = sizelmdahist;
   s_hist_first = dlmda::nlmdasave + 1; // saves are serialized, so this is stable
   if (use_ost) {
      for (int k = s_hist_first; k <= s_nlmdahist; ++k) {
         s_khist.push_back(osthist[k]);
         s_ihist.push_back(lmdaihist[k]);
         s_lhist.push_back(lmdalhist[k]);
         s_fhist.push_back(lmdafhist[k]);
         s_hhist.push_back(osthhist[k]);
         s_wlhist.push_back(ostwlhist[k]);
         s_wfhist.push_back(ostwfhist[k]);
      }
   } else if (use_abf) {
      for (int k = s_hist_first; k <= s_nlmdahist; ++k) {
         s_ihist.push_back(lmdaihist[k]);
         s_lhist.push_back(lmdalhist[k]);
         s_fhist.push_back(lmdafhist[k]);
      }
   }

   s_mlhist.clear(), s_mhhist.clear(), s_mwhist.clear(), s_mihist.clear();
   s_nmetahist = nmetahist;
   s_sizemetahist = sizemetahist;
   s_meta_first = ost::nmethistsave + 1; // saves are serialized, so this is stable
   if (use_meta) {
      for (int k = s_meta_first; k <= s_nmetahist; ++k) {
         s_mlhist.push_back(metalhist[k]);
         s_mhhist.push_back(metahhist[k]);
         s_mwhist.push_back(metawhist[k]);
         s_mihist.push_back(metaihist[k]);
      }
   }
}

static void mdsaveWriteLmdaBias()
{
   if (not bias_snap_active)
      return;

   dlmda::lmdastep = s_lmdastep;
   ost::nflmda = s_nflmda;
   ost::fli0 = s_fli0;
   ost::ostdgdl = s_ostdgdl;
   ost::ostbdgdl = s_bdgdl;
   dlmda::lmdaddgdl = s_lmdaddgdl;
   dlmda::lmdadeltag = s_lmdadeltag;
   ost::deltagkernel = s_deltagkernel;
   ost::deltagsample = s_deltagsample;
   dlmda::lmdatheta = s_lmdatheta;
   dlmda::lmdavtheta = s_lmdavtheta;
   dlmda::nlmdamctry = s_nlmdamctry;
   dlmda::nlmdamcacc = s_nlmdamcacc;

   if (use_ost) {
      // grow the Fortran arrays to match the engine, preserving existing entries
      while (dlmda::sizelmdahist < s_sizelmdahist)
         tinker_f_resizeosthist();
      dlmda::nlmdahist = s_nlmdahist;
      for (int i = 0; i < (int)s_khist.size(); ++i) {
         int j = s_hist_first - 1 + i;
         ost::osthist[j] = s_khist[i];
         dlmda::lmdaihist[j] = s_ihist[i];
         dlmda::lmdalhist[j] = s_lhist[i];
         dlmda::lmdafhist[j] = s_fhist[i];
         ost::osthhist[j] = s_hhist[i];
         ost::ostwlhist[j] = s_wlhist[i];
         ost::ostwfhist[j] = s_wfhist[i];
      }
      // Fortran saveost advances nlmdasave after appending this slice.
   } else if (use_abf) {
      // grow the Fortran arrays to match the engine, preserving existing entries
      while (dlmda::sizelmdahist < s_sizelmdahist)
         tinker_f_resizeabfhist();
      dlmda::nlmdahist = s_nlmdahist;
      for (int i = 0; i < (int)s_ihist.size(); ++i) {
         int j = s_hist_first - 1 + i;
         dlmda::lmdaihist[j] = s_ihist[i];
         dlmda::lmdalhist[j] = s_lhist[i];
         dlmda::lmdafhist[j] = s_fhist[i];
      }
      // Fortran saveabf advances nlmdasave after appending this slice.
   }

   if (use_meta) {
      while (ost::sizemetahist < s_sizemetahist)
         tinker_f_resizemeta();
      ost::nmetahist = s_nmetahist;
      for (int i = 0; i < (int)s_mlhist.size(); ++i) {
         int j = s_meta_first - 1 + i;
         ost::metalhist[j] = s_mlhist[i];
         ost::metahhist[j] = s_mhhist[i];
         ost::metawhist[j] = s_mwhist[i];
         ost::metaihist[j] = s_mihist[i];
      }
   }
}

static void mdsaveDupTi()
{
   ti_snap_active = use_ti and not tilmdadedl.empty();
   if (not ti_snap_active)
      return;

   s_tihist.clear(), s_tidedl.clear(), s_tisd.clear();
   s_tinbcount = tinbcount;
   s_ti_first = thrmint::tinbsave; // saves are serialized, so this is stable
   for (int i = s_ti_first; i < s_tinbcount; ++i) {
      s_tihist.push_back(tilmdahist[i]);
      s_tidedl.push_back(tilmdadedl[i]);
      s_tisd.push_back(tilmdadedlstd[i]);
   }
}

static void mdsaveWriteTi()
{
   if (not ti_snap_active)
      return;

   for (int i = 0; i < (int)s_tihist.size(); ++i) {
      int j = s_ti_first + i;
      thrmint::tilmdahist[j] = s_tihist[i];
      thrmint::tilmdadedl[j] = s_tidedl[i];
      thrmint::tilmdadedlstd[j] = s_tisd[i];
   }
   thrmint::tinbcount = s_tinbcount;
}

static bool fep_snap_active;
static int s_nfep, s_fep_first;
static std::vector<int> s_fepstep;
static std::vector<double> s_fepene, s_feplmda, s_feptrial, s_fepvol;

static void mdsaveDupFep()
{
   fep_snap_active = use_fep and not fepene.empty();
   if (not fep_snap_active)
      return;

   s_fepstep.clear(), s_fepene.clear(), s_feplmda.clear(), s_feptrial.clear(), s_fepvol.clear();
   s_nfep = nfep;
   s_fep_first = fep::nfepsave; // saves are serialized, so this is stable
   for (int i = s_fep_first; i < s_nfep; ++i) {
      s_fepstep.push_back(fepstep[i]);
      s_fepene.push_back(fepene[i]);
      s_feplmda.push_back(feplmda[i]);
      s_feptrial.push_back(feptrial[i]);
      s_fepvol.push_back(fepvol[i]);
   }
}

static void mdsaveWriteFep()
{
   if (not fep_snap_active)
      return;

   for (int i = 0; i < (int)s_fepene.size(); ++i) {
      int j = s_fep_first + i;
      fep::fepstep[j] = s_fepstep[i];
      fep::fepene[j] = s_fepene[i];
      fep::feplmda[j] = s_feplmda[i];
      fep::feptrial[j] = s_feptrial[i];
      fep::fepvol[j] = s_fepvol[i];
   }
   fep::nfep = s_nfep;
}

// the torsional bias samples taken since the previous save
static std::vector<TbiasSample> s_tbias;

static void mdsaveDupTbias()
{
   s_tbias = tbiasTakeSamples();
}

// Before Fortran mdsave, whose savetbias writes them out.
static void mdsaveWriteTbias()
{
   tbiasAdd(s_tbias);
   s_tbias.clear();
}

// Same test as the one at the end of mdsave.f.
static bool mdsaveEndRequested()
{
   if (std::ifstream("tinker.end").good())
      return true;
   std::string endfile = FstrView(files::filename)(1, files::leng).trim() + ".end";
   return std::ifstream(endfile).good();
}

// Copies the box, coordinates, velocities and accelerations of a frame on the
// device to the Fortran modules that mdsave and prtdyn write.
static void mdsaveCopyFrame(int q, const Box& box, const pos_prec* qx, const pos_prec* qy, const pos_prec* qz,
   const vel_prec* qvx, const vel_prec* qvy, const vel_prec* qvz, const grad_prec* qgx, const grad_prec* qgy,
   const grad_prec* qgz)
{
   boxSetTinker(box);
   if (sizeof(pos_prec) == sizeof(double)) {
      darray::copyout(q, n, atoms::x, qx);
      darray::copyout(q, n, atoms::y, qy);
      darray::copyout(q, n, atoms::z, qz);
      waitFor(q);
   } else {
      std::vector<pos_prec> arrx(n), arry(n), arrz(n);
      darray::copyout(q, n, arrx.data(), qx);
      darray::copyout(q, n, arry.data(), qy);
      darray::copyout(q, n, arrz.data(), qz);
      waitFor(q);
      for (int i = 0; i < n; ++i) {
         atoms::x[i] = arrx[i];
         atoms::y[i] = arry[i];
         atoms::z[i] = arrz[i];
      }
   }

   {
      std::vector<vel_prec> arrx(n), arry(n), arrz(n);
      darray::copyout(q, n, arrx.data(), qvx);
      darray::copyout(q, n, arry.data(), qvy);
      darray::copyout(q, n, arrz.data(), qvz);
      waitFor(q);
      for (int i = 0; i < n; ++i) {
         int j = 3 * i;
         moldyn::v[j] = arrx[i];
         moldyn::v[j + 1] = arry[i];
         moldyn::v[j + 2] = arrz[i];
      }
   }

   {
      std::vector<double> arrx(n), arry(n), arrz(n);
      copyGradientSync(calc::grad, arrx.data(), arry.data(), arrz.data(), qgx, qgy, qgz, q);
      // convert gradient to acceleration
      const double ekcal = units::ekcal;
      for (int i = 0; i < n; ++i) {
         int j = 3 * i;
         deriv::desum[j + 0] = arrx[i];
         deriv::desum[j + 1] = arry[i];
         deriv::desum[j + 2] = arrz[i];
         double invmass = 1.0 / atomid::mass[i];
         moldyn::a[j + 0] = -ekcal * arrx[i] * invmass;
         moldyn::a[j + 1] = -ekcal * arry[i] * invmass;
         moldyn::a[j + 2] = -ekcal * arrz[i] * invmass;
         moldyn::aalt[j + 0] = 0;
         moldyn::aalt[j + 1] = 0;
         moldyn::aalt[j + 2] = 0;
      }
   }
}

static void mdsaveDupThenWrite(int istep, time_prec dt)
{
#if TINKER_CUDART
   // This function (mdsaveDupThenWrite) will run in another CPU thread.
   // There is no guarantee that the CUDA runtime will use the same GPU card as
   // the main thread, unless cudaSetDevice() is called explicitly.
   //
   // Of course this is not a problem if the computer has only one GPU card.
   check_rt(cudaSetDevice(idevice));
#endif

   // duplicate

   dup_buf_esum = esum;
   // the main thread moves on, and a thermostat may overwrite eksum, once the
   // duplicates are made
   dup_buf_eksum = eksum;
   boxGetCurrent(dup_buf_box);
   darray::copy(g::q0, n, dup_buf_x, xpos);
   darray::copy(g::q0, n, dup_buf_y, ypos);
   darray::copy(g::q0, n, dup_buf_z, zpos);

   darray::copy(g::q0, n, dup_buf_vx, vx);
   darray::copy(g::q0, n, dup_buf_vy, vy);
   darray::copy(g::q0, n, dup_buf_vz, vz);

   darray::copy(g::q0, n, dup_buf_gx, gx);
   darray::copy(g::q0, n, dup_buf_gy, gy);
   darray::copy(g::q0, n, dup_buf_gz, gz);

   if (mdsaveUseUind())
      darray::copy(g::q0, 3 * n, &dup_buf_uind[0][0], &uind[0][0]);

   if (mdsaveUseUstc())
      darray::copy(g::q0, MPL_TOTAL * n, &dup_buf_rpole[0][0], &rpole[0][0]);

   if (mdsaveUseUdir())
      darray::copy(g::q0, 3 * n, &dup_buf_udir[0][0], &udir[0][0]);

   if (mdsaveUseExpolUdir())
      darray::copy(g::q0, 9 * n, &dup_buf_polinv[0][0][0], &polinv[0][0][0]);

   if (mdsaveUseExpolTef())
      darray::copy(g::q0, 9 * n, &dup_buf_polscale[0][0][0], &polscale[0][0][0]);

   mdsaveDupLmda();
   mdsaveDupLmdaBias();
   mdsaveDupTi();
   mdsaveDupFep();
   mdsaveDupTbias();

      // Record mdsave_begin_event when g::s0 is available.
      // g::s1 will wait until mdsave_begin_event is recorded.
#if TINKER_CUDART
   check_rt(cudaEventRecord(mdsave_begin_event, g::s0));
   check_rt(cudaStreamWaitEvent(g::s1, mdsave_begin_event, 0));
#endif

   mtx_dup.lock();
   idle_dup = true;
   cv_dup.notify_all();
   mtx_dup.unlock();

   // get gpu buffer and write to external files

   energy_prec epot = dup_buf_esum;
   mdsaveCopyFrame(g::q1, dup_buf_box, dup_buf_x, dup_buf_y, dup_buf_z, dup_buf_vx, dup_buf_vy, dup_buf_vz,
      dup_buf_gx, dup_buf_gy, dup_buf_gz);

   if (mdsaveUseUind()) {
      darray::copyout(g::q1, n, polar::uind, dup_buf_uind);
      waitFor(g::q1);
   }

   if (mdsaveUseUstc()) {
      std::vector<real> rpolev(n * MPL_TOTAL);
      darray::copyout(g::q1, n * MPL_TOTAL, rpolev.data(), &dup_buf_rpole[0][0]);
      waitFor(g::q1);
      for (int i = 0; i < n; ++i) {
         int c1 = 13 * i;
         int c2 = MPL_TOTAL * i;
         mpole::rpole[c1 + 0] = rpolev[c2 + MPL_PME_0];
         mpole::rpole[c1 + 1] = rpolev[c2 + MPL_PME_X];
         mpole::rpole[c1 + 2] = rpolev[c2 + MPL_PME_Y];
         mpole::rpole[c1 + 3] = rpolev[c2 + MPL_PME_Z];
      }
   }

   if (mdsaveUseUdir()) {
      darray::copyout(g::q1, n, polar::udir, dup_buf_udir);
      waitFor(g::q1);
   }

   if (mdsaveUseExpolUdir()) {
      darray::copyout(g::q1, 9 * n, &expol::polinv[0], &dup_buf_polinv[0][0][0]);
      waitFor(g::q1);
   }

   if (mdsaveUseExpolTef()) {
      darray::copyout(g::q1, 9 * n, &expol::polscale[0], &dup_buf_polscale[0][0][0]);
      waitFor(g::q1);
   }

   // Record mdsave_end_event when g::s1 is available.
   // g::s0 will wait until mdsave_end_event is recorded, so that the dup_
   // arrays are idle and ready to be written.
#if TINKER_CUDART
   check_rt(cudaEventRecord(mdsave_end_event, g::s1));
   check_rt(cudaStreamWaitEvent(g::s0, mdsave_end_event, 0));
#endif

   mdsaveWriteLmda();
   mdsaveWriteLmdaBias();
   mdsaveWriteTi();
   mdsaveWriteFep();
   mdsaveWriteTbias();

   double dt1 = dt;
   double epot1 = epot;
   double eksum1 = dup_buf_eksum;
   tinker_f_mdsave(&istep, &dt1, &epot1, &eksum1);

   mtx_write.lock();
   idle_write = true;
   cv_write.notify_all();
   mtx_write.unlock();
}
}

namespace tinker {
void mdsaveAsync(int istep, time_prec dt)
{
   std::unique_lock<std::mutex> lck_write(mtx_write);
   cv_write.wait(lck_write, [=]() { return idle_write; });
   idle_write = false;

   // The terms leave rpole in whatever state they last needed; the saved
   // dipoles are the physical ones. Done here, on the thread that owns the
   // multipole state, before the copy is queued behind it.
   if (mdsaveUseUstc() and (use(Potent::MPOLE) or use(Potent::POLAR)))
      mpoleEnsurePhysical();

   // Fortran mdsave ends the program (fatal) after writing the frame if it
   // finds an end file. The exit destroys fut_dup_then_write, which joins the
   // writing thread, so it must not happen on that thread. Write this frame on
   // the calling thread instead.
   if (mdsaveEndRequested()) {
      lck_write.unlock();
      mdsaveSynchronize();
      mdsaveDupThenWrite(istep, dt);
      // only reached if the end file was removed in the meantime
      idle_dup = false;
      return;
   }

   fut_dup_then_write = std::async(std::launch::async, mdsaveDupThenWrite, istep, dt);

   std::unique_lock<std::mutex> lck_copy(mtx_dup);
   cv_dup.wait(lck_copy, [=]() { return idle_dup; });
   idle_dup = false;
}

void mdsaveSynchronize()
{
   if (fut_dup_then_write.valid())
      fut_dup_then_write.get();
}

void mdsaveFinalDyn()
{
   // the Fortran modules hold the frame of the last save, so copy the current
   // one before the restart file is written
   mdsaveSynchronize();
   Box p;
   boxGetCurrent(p);
   mdsaveCopyFrame(g::q0, p, xpos, ypos, zpos, vx, vy, vz, gx, gy, gz);
   tinker_f_prtdyn();
}

void mdsaveLmdaFinal(int istep)
{
   mdsaveDupLmda();
   mdsaveWriteLmda();
   mdsaveDupLmdaBias();
   mdsaveWriteLmdaBias();
   mdsaveDupTi();
   mdsaveWriteTi();
   mdsaveDupFep();
   mdsaveWriteFep();

   if (dlmda::use_ostdyn)
      tinker_f_saveost();
   if (dlmda::use_metadyn)
      tinker_f_savemeta();
   if (dlmda::use_abfdyn)
      tinker_f_saveabf();
   if (dlmda::use_ti)
      tinker_f_saveti();
   if (dlmda::use_fep)
      tinker_f_savefep();
}

void mdsaveData(RcOp op)
{
   if (op & RcOp::DEALLOC) {
#if TINKER_CUDART
      check_rt(cudaEventDestroy(mdsave_begin_event));
      check_rt(cudaEventDestroy(mdsave_end_event));
#endif

      if (mdsaveUseUind())
         darray::deallocate(dup_buf_uind);

      if (mdsaveUseUstc())
         darray::deallocate(dup_buf_rpole);

      if (mdsaveUseUdir())
         darray::deallocate(dup_buf_udir);

      if (mdsaveUseExpolUdir())
         darray::deallocate(dup_buf_polinv);

      if (mdsaveUseExpolTef())
         darray::deallocate(dup_buf_polscale);

      darray::deallocate(dup_buf_x, dup_buf_y, dup_buf_z);
      darray::deallocate(dup_buf_vx, dup_buf_vy, dup_buf_vz);
      darray::deallocate(dup_buf_gx, dup_buf_gy, dup_buf_gz);

      bias_snap_active = false;
      lmda_snap_mask = 0;
      s_khist.clear(), s_ihist.clear(), s_lhist.clear(), s_fhist.clear();
      s_hhist.clear(), s_wlhist.clear(), s_wfhist.clear();
      s_mlhist.clear(), s_mhhist.clear(), s_mwhist.clear(), s_mihist.clear();
      ti_snap_active = false;
      s_tihist.clear(), s_tidedl.clear(), s_tisd.clear();
      s_tbias.clear();
   }

   if (op & RcOp::ALLOC) {
#if TINKER_CUDART
      check_rt(cudaEventCreateWithFlags(&mdsave_begin_event, cudaEventDisableTiming));
      check_rt(cudaEventCreateWithFlags(&mdsave_end_event, cudaEventDisableTiming));
#endif

      if (mdsaveUseUind()) {
         darray::allocate(n, &dup_buf_uind);
      } else {
         dup_buf_uind = nullptr;
      }

      if (mdsaveUseUstc()) {
         darray::allocate(n, &dup_buf_rpole);
      } else {
         dup_buf_rpole = nullptr;
      }

      if (mdsaveUseUdir()) {
         darray::allocate(n, &dup_buf_udir);
      } else {
         dup_buf_udir = nullptr;
      }

      if (mdsaveUseExpolUdir()) {
         darray::allocate(n, &dup_buf_polinv);
      } else {
         dup_buf_polinv = nullptr;
      }

      if (mdsaveUseExpolTef()) {
         darray::allocate(n, &dup_buf_polscale);
      } else {
         dup_buf_polscale = nullptr;
      }

      darray::allocate(n, &dup_buf_x, &dup_buf_y, &dup_buf_z);
      darray::allocate(n, &dup_buf_vx, &dup_buf_vy, &dup_buf_vz);
      darray::allocate(n, &dup_buf_gx, &dup_buf_gy, &dup_buf_gz);
   }

   if (op & RcOp::INIT) {
      idle_dup = false;
      idle_write = true;
      lmda_snap_mask = 0;
      bias_snap_active = false;
      ti_snap_active = false;
   }
}
}
