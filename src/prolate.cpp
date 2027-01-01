// Prolate spheroidal wave functions, and the coefficients of the Ewald split and of the mesh window made of them.
//
// The function psi(x) on [-1,1] with bandwidth c is even and entire. It is found as a Legendre series, whose
// coefficients satisfy a three-term recurrence, and turned into a power series in y = x^2. Its Fourier transform is a
// multiple of psi(k/c), so the same power series is also the transform, inside the band and beyond it.
#include "ff/prolate.h"
#include "ff/atom.h"
#include "ff/box.h"
#include "ff/elec.h"
#include "ff/hippo/edisp.h"
#include "ff/nblist.h"
#include "ff/pme.h"
#include "ff/potent.h"
#include "ff/switch.h"
#include "math/maxmin.h"
#include "tool/argkey.h"
#include "tool/error.h"
#include "tool/externfunc.h"
#include "tool/iofortstr.h"
#include "tool/ioprint.h"
#include "tool/iotext.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <map>
#include <tinker/detail/ewald.hh>
#include <tinker/detail/inform.hh>
#include <tinker/detail/limits.hh>
#include <tinker/detail/pme.hh>
#include <tinker/detail/polpot.hh>
#include <tinker/detail/vdwpot.hh>
#include <tinker/routines.h>
#include <vector>

namespace tinker {
TINKER_FVOID2(acc0, cu1, prolateUpload, const Prolate&, const ProlateDisp&, const MeshWindow&);

typedef long double ldouble;

static constexpr ldouble PI = 3.14159265358979323846264338327950288L;
static constexpr int NLEG = 40; // number of Legendre terms P_0, P_2, ...
static constexpr int NPOW = 56; // number of terms of a power series in y

/// The value of a polynomial with the coefficients \c coef at \c y.
template <class T>
static T polyval(const T* coef, int ncoef, T y)
{
   T sum = 0;
   for (int i = ncoef - 1; i >= 0; --i)
      sum = sum * y + coef[i];
   return sum;
}

static ldouble polyval(const std::vector<ldouble>& coef, ldouble y)
{
   return polyval(coef.data(), (int)coef.size(), y);
}

/// The wave functions psi_2n of bandwidth c, n from 0 to \c taper, combined so that the value (taper 1) and the slope
/// (taper 2) vanish at the ends.
class ProlateFunc
{
public:
   ldouble c;                 ///< Bandwidth.
   std::vector<ldouble> func; ///< The function in powers of y. Half of its integral over [-1,1] is 1.
   std::vector<ldouble> hat;  ///< Its transform at k = c x in powers of y, 1 at k = 0.

   ProlateFunc(ldouble bandwidth, int taper);

private:
   // The recurrence of the coefficients of unnormalized Legendre polynomials is
   // upper(i) a[i+1] + (diag(i) - chi) a[i] + lower(i) a[i-1] = 0.
   ldouble upper(int i) const
   {
      const ldouble k = 2 * i;
      return (k + 2) * (k + 1) / ((2 * k + 3) * (2 * k + 5)) * c * c;
   }

   ldouble diag(int i) const
   {
      const ldouble k = 2 * i;
      return k * (k + 1) + (2 * k * (k + 1) - 1) / ((2 * k + 3) * (2 * k - 1)) * c * c;
   }

   ldouble lower(int i) const
   {
      const ldouble k = 2 * i;
      return k * (k - 1) / ((2 * k - 3) * (2 * k - 1)) * c * c;
   }

   std::vector<ldouble> legendre(int n) const;
   static std::vector<ldouble> legendreToPower(const std::vector<ldouble>& a);
};

/// The Legendre coefficients of psi_2n.
std::vector<ldouble> ProlateFunc::legendre(int n) const
{
   // eigenvalue n by bisection with the Sturm sequence
   ldouble lo = -1, hi = 4 * c * c + 4 * NLEG * NLEG;
   for (int iter = 0; iter < 120; ++iter) {
      const ldouble mid = (lo + hi) / 2;
      int below = 0;
      ldouble q = 1;
      for (int i = 0; i < NLEG; ++i) {
         q = diag(i) - mid - (i ? upper(i - 1) * lower(i) / q : 0);
         if (q == 0)
            q = 1e-30L;
         if (q < 0)
            ++below;
      }
      if (below > n)
         hi = mid;
      else
         lo = mid;
   }
   const ldouble chi = (lo + hi) / 2;

   // the ratios a[i] / a[i-1], from the top, keep the relative accuracy of the small coefficients
   std::vector<ldouble> ratio(NLEG + 1, 0), a(NLEG, 0);
   for (int i = NLEG - 1; i > 0; --i)
      ratio[i] = -lower(i) / (diag(i) - chi + upper(i) * ratio[i + 1]);
   a[0] = 1;
   for (int i = 1; i < NLEG; ++i)
      a[i] = a[i - 1] * ratio[i];
   return a;
}

/// The sum of a[i] P_2i(x) as a power series in y.
std::vector<ldouble> ProlateFunc::legendreToPower(const std::vector<ldouble>& a)
{
   std::vector<ldouble> b(NPOW, 0);
   for (int i = 0; i < NLEG; ++i) {
      // P_2i = sum_j (-1)^(i-j) (2i+2j)! / (4^i (i-j)! (i+j)! (2j)!) y^j
      ldouble term = 1;
      for (int m = 1; m <= i; ++m)
         term *= -(ldouble)(2 * m - 1) / (2 * m);
      for (int j = 0; j <= i and j < NPOW; ++j) {
         b[j] += a[i] * term;
         term *= -(ldouble)(i - j) * (2 * i + 2 * j + 1) / ((ldouble)(j + 1) * (2 * j + 1));
      }
   }
   return b;
}

ProlateFunc::ProlateFunc(ldouble bandwidth, int taper)
   : c(bandwidth)
   , func(NPOW, 0)
   , hat(NPOW, 0)
{
   // the values and slopes of the wave functions at the end
   std::vector<std::vector<ldouble>> a;
   ldouble val[3] = {0}, slope[3] = {0};
   for (int n = 0; n <= taper; ++n) {
      a.push_back(legendre(n));
      for (int i = NLEG - 1; i >= 0; --i) {
         const ldouble l = 2 * i;
         val[n] += a[n][i];
         slope[n] += a[n][i] * l * (l + 1) / 2;
      }
   }

   ldouble wt[3] = {1, 0, 0};
   if (taper == 1) {
      wt[1] = -val[0] / val[1];
   } else if (taper == 2) {
      const ldouble det = val[1] * slope[2] - val[2] * slope[1];
      wt[1] = (-val[0] * slope[2] + val[2] * slope[0]) / det;
      wt[2] = (-val[1] * slope[0] + val[0] * slope[1]) / det;
   }

   ldouble norm = 0;
   for (int n = 0; n <= taper; ++n) {
      const std::vector<ldouble> b = legendreToPower(a[n]);
      const ldouble eigen = a[n][0] / b[0];
      norm += wt[n] * a[n][0];
      for (int i = 0; i < NPOW; ++i) {
         func[i] += wt[n] * b[i];
         hat[i] += wt[n] * eigen * b[i];
      }
   }
   for (int i = 0; i < NPOW; ++i) {
      func[i] /= norm;
      hat[i] /= norm;
   }
}

/// The coefficients, in powers of v on [-1,1], of the polynomial that fits func(v) at the Chebyshev points.
template <class F, class T>
static void polyfit(int ncoef, F&& func, T* coef)
{
   const int npt = ncoef + 8;
   std::vector<ldouble> f(npt), cheb(ncoef);
   for (int i = 0; i < npt; ++i)
      f[i] = func(std::cos(PI * (i + 0.5L) / npt));
   for (int k = 0; k < ncoef; ++k) {
      ldouble sum = 0;
      for (int i = 0; i < npt; ++i)
         sum += f[i] * std::cos(PI * k * (i + 0.5L) / npt);
      cheb[k] = sum * (k ? 2 : 1) / npt;
   }

   // from the Chebyshev polynomials to the powers, by their recurrence
   std::vector<ldouble> p0(ncoef, 0), p1(ncoef, 0), p2(ncoef, 0), out(ncoef, 0);
   p0[0] = 1;
   if (ncoef > 1)
      p1[1] = 1;
   for (int k = 0; k < ncoef; ++k) {
      for (int i = 0; i < ncoef; ++i) {
         out[i] += cheb[k] * p0[i];
         p2[i] = (i ? 2 * p1[i - 1] : 0) - p0[i];
      }
      p0 = p1;
      p1 = p2;
   }
   std::copy(out.begin(), out.end(), coef);
}
}

namespace tinker {
/// What prolateSelfSum() needs of the window at a point of the Brillouin zone of the grid.
struct ZonePoint
{
   static constexpr int NMOM = 5;
   /// The squares of its transform there and in the nearest images, times the powers of their wave numbers in radians
   /// per grid spacing, summed and divided by the modulus.
   double mom[NMOM];
};

/// The coefficients in double precision, for the moduli and the self terms.
struct ProlateHost
{
   int bsorder;               ///< Points of the window.
   double chi[Prolate::NCHI]; ///< The influence function.
   double window[MeshWindow::MAXORDER / 2][MeshWindow::NWIN];
   double k2cut; ///< The influence function is 0 from this squared wave number, in radians.
   double self;  ///< Self term of the charges with the influence function cut at k2cut.
   std::map<int, std::vector<ZonePoint>> zone; ///< By the number of points along an axis.
};

static ProlateHost prolate_host;
static Prolate prolate_coef;
static MeshWindow mesh_window;

// The PME grid points per cutoff that there are bandwidths for.
static constexpr double RHO_MIN = 3;
static constexpr double RHO_MAX = 16;

/// The relative force error that the best bandwidths leave, by the number of grid points per cutoff (rho) from RHO_MIN,
/// in equal steps. Past the end of the table, no grid makes it smaller.
class ErrorTable
{
public:
   /// The smallest EWALD-EPS within reach of a cutoff.
   double smallestEps(double cutoff) const
   {
      return (1 + 1.0e-9) * m_err.back() / std::pow(cutoff, m_power) / asked(1);
   }

   /// The grid points per cutoff that meet EWALD-EPS, or 0 if none do.
   double pointsNeeded(double cutoff, double eps) const;

protected:
   /// \param err   The errors times the cutoff to the power \c power.
   /// \param err0  The error that EWALD-EPS stands for at its default; the two scale together.
   ErrorTable(std::initializer_list<double> err, double step, double power, double err0)
      : m_err(err)
      , m_step(step)
      , m_power(power)
      , m_err0(err0)
   {}

private:
   std::vector<double> m_err;
   double m_step, m_power, m_err0;

   double asked(double eps) const
   {
      return m_err0 * (eps / 5.0e-6);
   }
};

double ErrorTable::pointsNeeded(double cutoff, double eps) const
{
   const double err = asked(eps) * std::pow(cutoff, m_power);
   if (err < m_err.back())
      return 0;
   if (err >= m_err[0])
      return RHO_MIN;
   int i = 1;
   while (err < m_err[i])
      ++i;
   const double a = std::log(m_err[i - 1]);
   const double b = std::log(m_err[i]);
   return RHO_MIN + m_step * (i - 1 + (std::log(err) - a) / (b - a));
}

/// The bandwidth for \c rho grid points per cutoff from the \c n ones of a table, which start at RHO_MIN and are 0.5
/// apart. Past its end, it is the last one.
static double bandwidth(const double* table, int n, double rho)
{
   const double t = std::max(0.0, std::min(n - 1 - 1e-9, (rho - RHO_MIN) / 0.5));
   const int i = (int)t;
   return table[i] + (t - i) * (table[i + 1] - table[i]);
}

/// The error in water. For the Gaussian, EWALD-EPS is an error of the potential at the cutoff; at its default, the
/// prolate split gives this error, below that of the Gaussian.
struct WindowError : public ErrorTable
{
   WindowError(std::initializer_list<double> err)
      : ErrorTable(err, 0.25, 1.5, 2.4e-4)
   {}
};

/// The best bandwidths of the split and of a window, by the number of grid points per cutoff. They minimize the force
/// error of an error model with the spectrum of a dipolar liquid, which predicted the errors measured in water and in a
/// solvated protein to 15%.
struct WindowFit
{
   int nrho;   ///< Number of bandwidths.
   int taper;  ///< Of the window. It costs the charges and dipoles accuracy, less so with more points, and halves the
               ///< errors of the quadrupoles, which feel the jump of the derivatives at the ends of the window.
   double rho; ///< Fewest grid points per cutoff. The forces allow a coarser grid, but from here, with 6 points or more
               ///< and a cutoff of MIN_CUTOFF or more, the energy of water, salt water and a solvated protein is
               ///< within 3.5e-5 kcal/mol per atom, as with the Gaussian, and the pressure within 3 atm.
   double work; ///< About the time that an atom takes more than with 5 points, measured with AMOEBA water, in units
                ///< of the time that a grid point takes in the Fourier transforms.
   WindowError err;
   double cs[17]; ///< Bandwidth of the split.
   double cw[17]; ///< Bandwidth of the window.
};

// windows of 4 to 8 points
static const WindowFit window_fit[] = {
   {5, 0, 3.6, 0,
      {3.39e-2, 3.01e-2, 2.72e-2, 2.48e-2, 2.33e-2, 2.23e-2, 2.14e-2, 2.07e-2, 2.05e-2},
      {7.78, 8.18, 8.44, 8.54, 8.68},
      {9.53, 10.01, 10.36, 10.63, 10.82}},
   {11, 0, 3.6, 0,
      {1.51e-2, 1.08e-2, 8.39e-3, 6.95e-3, 5.77e-3, 4.85e-3, 4.30e-3, 3.92e-3, 3.55e-3, 3.26e-3, 3.10e-3, 2.94e-3,
         2.79e-3, 2.63e-3, 2.43e-3, 2.23e-3, 2.05e-3, 1.92e-3, 1.82e-3, 1.75e-3, 1.72e-3},
      {8.81, 9.85, 10.36, 10.88, 11.06, 11.38, 11.40, 11.39, 11.54, 11.82, 12.06},
      {10.54, 11.20, 11.81, 12.24, 12.65, 12.96, 13.28, 13.54, 13.70, 13.78, 13.83}},
   {9, 0, 4.0, 1.2,
      {8.93e-3, 6.62e-3, 4.29e-3, 2.82e-3, 2.05e-3, 1.64e-3, 1.30e-3, 1.03e-3, 8.68e-4, 7.53e-4, 6.64e-4, 5.85e-4,
         4.99e-4, 4.29e-4, 3.77e-4, 3.43e-4, 3.22e-4},
      {9.90, 10.45, 11.68, 12.27, 12.91, 13.25, 13.44, 13.85, 14.25},
      {10.66, 12.18, 12.82, 13.53, 14.10, 14.62, 15.10, 15.36, 15.51}},
   {11, 0, 4.2, 3.4,
      {5.50e-3, 3.33e-3, 2.41e-3, 1.85e-3, 1.19e-3, 7.57e-4, 5.08e-4, 3.73e-4, 3.02e-4, 2.46e-4, 1.87e-4, 1.46e-4,
         1.19e-4, 1.02e-4, 8.88e-5, 7.73e-5, 6.70e-5, 5.82e-5, 5.09e-5, 4.60e-5, 4.30e-5},
      {10.14, 11.74, 12.10, 13.33, 14.25, 14.58, 15.29, 15.73, 15.96, 16.28, 16.70},
      {11.88, 12.16, 13.70, 14.52, 15.10, 16.08, 16.52, 16.87, 17.27, 17.68, 17.95}},
   {17, 2, 4.2, 5.8,
      {5.14e-3, 2.70e-3, 1.46e-3, 8.65e-4, 6.12e-4, 4.74e-4, 3.27e-4, 2.10e-4, 1.30e-4, 8.92e-5, 6.84e-5, 5.54e-5,
         4.27e-5, 3.16e-5, 2.35e-5, 1.83e-5, 1.51e-5, 1.33e-5, 1.20e-5, 1.07e-5, 9.39e-6, 7.82e-6, 6.43e-6, 5.33e-6,
         4.54e-6, 4.08e-6, 3.67e-6, 3.35e-6, 3.06e-6, 2.80e-6, 2.56e-6, 2.36e-6, 2.17e-6, 2.05e-6},
      {10.16, 11.90, 13.58, 13.89, 14.80, 15.99, 16.59, 17.33, 17.6, 17.9, 18.1, 18.6, 19.0, 19.3, 19.6, 19.8, 20.0},
      {13.28, 13.30, 13.37, 14.41, 16.08, 16.6, 17.1, 17.6, 18.2, 18.8, 19.3, 19.8, 20.2, 20.6, 20.9, 21.2, 21.5}}};

static const WindowFit& windowFit(int bsorder)
{
   return window_fit[bsorder - MeshWindow::MINORDER];
}

// The cutoff in Angstroms unless the key file or another term asks for one: the fastest whose errors of the energy and
// of the forces are both no more than those of the Gaussian at its defaults, in AMOEBA, AMOEBA+ and HIPPO alike. The
// energy is what decides. It is 1 to 2e-4 kcal/mol per atom too high with 5.5 Angstroms.
static constexpr double MIN_CUTOFF = 6.3;

// The cutoff in Angstroms that a small EWALD-EPS may take on its own. It does so sooner than RHO_FREE grid points per
// cutoff, from where a longer cutoff is faster than a finer grid.
static constexpr double EPS_CUTOFF = 7;
static constexpr double RHO_FREE = 5.25;

static void prolateBandwidth(int bsorder, double rho, double& cs, double& cw)
{
   const WindowFit& w = windowFit(bsorder);
   cs = bandwidth(w.cs, w.nrho, rho);
   cw = bandwidth(w.cw, w.nrho, rho);
   // On a finer grid the quadrupoles, which are not in the model, want a wider window. These are measured, as are the
   // last ones of 8 points in the table.
   if (bsorder == 6 and rho > 7)
      cw = std::min(18.0, w.cw[w.nrho - 1] + 0.9 * (rho - 7));
   if (bsorder == 8 and rho > 11)
      cw = w.cw[w.nrho - 1] + 0.4 * (rho - 11);
}

/// The coefficients of a window and its derivatives. \c func(u) is its value for a site that is u grid spacings past
/// the start of the support.
template <int NK, int NCOEF, class F>
static void windowCoef(int bsorder, F&& func, real (&coef)[4][NK][NCOEF], double (*host)[NCOEF] = nullptr)
{
   for (int k = 0; k < (bsorder + 1) / 2; ++k) {
      ldouble c[4][NCOEF] = {{0}};
      polyfit(NCOEF, [&](ldouble v) { return func((v + 1) / 2 + bsorder - 1 - k); }, c[0]);
      for (int l = 1; l < 4; ++l)
         for (int i = 0; i + 1 < NCOEF; ++i)
            c[l][i] = 2 * (i + 1) * c[l - 1][i + 1];
      for (int l = 0; l < 4; ++l)
         std::copy(c[l], c[l] + NCOEF, coef[l][k]);
      if (host)
         std::copy(c[0], c[0] + NCOEF, host[k]);
   }
}

/// The B-spline of order \c bsorder, whose support is [0,bsorder].
static ldouble bspline(int bsorder, ldouble u)
{
   if (bsorder == 1)
      return u >= 0 and u < 1 ? 1 : 0;
   return (u * bspline(bsorder - 1, u) + (bsorder - u) * bspline(bsorder - 1, u - 1)) / (bsorder - 1);
}

/// Sets the coefficients of the split and of the window.
static void prolateCoef(int bsorder, double cutoff, double cs, double cw)
{
   constexpr int NCHI = Prolate::NCHI;
   const ProlateFunc split(cs, 2);
   const ProlateFunc window(cw, windowFit(bsorder).taper);
   Prolate& p = prolate_coef;
   ProlateHost& h = prolate_host;
   h.zone.clear();

   p.use = 1;
   p.rc2inv = 1 / (cutoff * cutoff);

   // L_0(r) = (integral of the split density from 0 to r/rc) / r is a power series in y, on which each operator
   // -1/r d/dr is -2/rc^2 d/dy
   std::vector<ldouble> lj(NPOW);
   for (int i = 0; i < NPOW; ++i)
      lj[i] = split.func[i] / (2 * i + 1) / cutoff;
   for (int j = 0; j < 6; ++j) {
      polyfit(Prolate::NPOT, [&](ldouble v) { return polyval(lj, (v + 1) / 2); }, p.pot[j]);
      for (int i = 0; i + 1 < NPOW; ++i)
         lj[i] = -2 * (i + 1) * lj[i + 1] / ((ldouble)cutoff * cutoff);
      lj[NPOW - 1] = 0;
   }

   // Cut at its first zero, the influence function would double the error, so it is kept up to the third.
   ldouble xcut = 1.0001L;
   ldouble chi0 = polyval(split.hat, xcut * xcut);
   for (int nzero = 0; nzero < 3 and xcut < 4;) {
      xcut += 0.002L;
      const ldouble chi1 = polyval(split.hat, xcut * xcut);
      if ((chi0 < 0) != (chi1 < 0))
         ++nzero;
      chi0 = chi1;
   }
   const ldouble kcut = xcut * cs / cutoff;
   h.k2cut = kcut * kcut;
   p.h2cutinv = 4 * PI * PI / (kcut * kcut);

   // the influence function and its derivative
   std::vector<ldouble> dhat(NPOW, 0);
   for (int i = 0; i + 1 < NPOW; ++i)
      dhat[i] = (i + 1) * split.hat[i + 1];
   polyfit(NCHI, [&](ldouble v) { return polyval(split.hat, (v + 1) / 2 * xcut * xcut); }, h.chi);
   polyfit(NCHI, [&](ldouble v) { return xcut * xcut / 2 * polyval(dhat, (v + 1) / 2 * xcut * xcut); }, p.dchi);
   std::copy(h.chi, h.chi + NCHI, p.chi);

   // 2/pi times the integral of the influence function, by the midpoint rule
   constexpr int npt = 4000;
   ldouble area = 0;
   for (int i = 0; i < npt; ++i) {
      const ldouble x = (i + 0.5L) / npt * xcut;
      area += polyval(split.hat, x * x);
   }
   h.self = 2 / PI * area * kcut / npt;

   h.bsorder = bsorder;
   auto func = [&](ldouble u) {
      const ldouble x = 2 * u / bsorder - 1;
      return polyval(window.func, x * x);
   };
   windowCoef(bsorder, func, mesh_window.prolate, h.window);
}
}

namespace tinker {
static ProlateDisp prolate_disp;
static EwaldDispSelf prolate_disp_self;

/// The error in HIPPO water; at the default EWALD-EPS, that of the Gaussian.
struct DispError : public ErrorTable
{
   DispError(std::initializer_list<double> err)
      : ErrorTable(err, 0.5, 5.5, 2.0e-4)
   {}
};

/// The best bandwidth of the split of dispersion with the B-splines of an order, by the number of grid points per
/// cutoff. It minimizes the force error of the grid in HIPPO water, whose energy is then within 2e-5 kcal/mol per atom
/// at the default accuracy.
struct DispFit
{
   static constexpr int N = 9;
   double work; ///< About the time that an atom takes more than with 4 points, measured with HIPPO water, in units of
                ///< the time that a grid point takes in the Fourier transforms.
   DispError err;
   double c[N];
};

// B-splines of 4 to 6 points
static constexpr int DISP_MINORDER = 4, DISP_MAXORDER = 6;
static const DispFit disp_fit[] = {
   {0, {10.4, 6.42, 3.96, 2.59, 1.78, 1.28, 0.976, 0.738, 0.581},
      {6.15, 6.71, 7.44, 7.69, 7.88, 7.89, 8.06, 8.07, 8.17}},
   {3, {7.53, 4.32, 2.37, 1.40, 0.856, 0.565, 0.392, 0.284, 0.204},
      {7.04, 7.94, 8.60, 9.14, 9.36, 9.55, 9.81, 9.96, 10.10}},
   {7, {5.86, 3.05, 1.55, 0.824, 0.467, 0.287, 0.184, 0.127, 0.0855},
      {7.50, 8.69, 9.38, 10.07, 10.40, 10.75, 11.06, 11.32, 11.51}}};

static const DispFit& dispFit(int bsorder)
{
   return disp_fit[std::min(bsorder, DISP_MAXORDER) - DISP_MINORDER];
}

/// On a finer grid than those of the table, the bandwidth grows with the logarithm of the points per cutoff: the error
/// of the B-splines falls as a power of them, and that of the split exponentially with the bandwidth.
static double dispBandwidth(int bsorder, double rho)
{
   const DispFit& f = dispFit(bsorder);
   constexpr int last = DispFit::N - 1;
   constexpr double rho_last = RHO_MIN + 0.5 * last;
   if (rho >= rho_last)
      return f.c[last] + (f.c[last] - f.c[last - 1]) / 0.5 * rho_last * std::log(std::min(rho, RHO_MAX) / rho_last);
   return bandwidth(f.c, DispFit::N, rho);
}

/// Sets the coefficients of the split of dispersion.
static void prolateDispCoef(double cutoff, double c)
{
   const ProlateFunc split(c, 2);
   const ldouble rc = cutoff;
   ProlateDisp& p = prolate_disp;
   p.use = 1;
   p.rc2inv = 1 / (cutoff * cutoff);

   // L is the integral of t^5 psi from 0 to r/rc, over norm and r^6
   ldouble norm = 0;
   for (int i = 0; i < NPOW; ++i)
      norm += split.func[i] / (2 * i + 6);
   std::vector<ldouble> pot(NPOW), dpot(NPOW, 0);
   for (int i = 0; i < NPOW; ++i)
      pot[i] = split.func[i] / (2 * i + 6) / (norm * std::pow(rc, 6));
   for (int i = 0; i + 1 < NPOW; ++i)
      dpot[i] = 2 * (i + 1) * pot[i + 1] / (rc * rc);
   polyfit(ProlateDisp::NPOT, [&](ldouble v) { return polyval(pot, (v + 1) / 2); }, p.pot);
   polyfit(ProlateDisp::NPOT, [&](ldouble v) { return polyval(dpot, (v + 1) / 2); }, p.dpot);

   // 6 L + r dL/dr is a multiple of psi(r/rc), whose transform in space is the derivative of split.hat over k. With
   // T(k) that of L, it is 3 T - k dT/dk, which leaves out a cubic term of T, that of 1/r^6. The series are in
   // (k rc / c)^2.
   const ldouble unit = rc / c;
   std::vector<ldouble> hat(NPOW, 0), dhat(NPOW, 0);
   for (int i = 0; i + 1 < NPOW; ++i)
      hat[i] = 8 * PI / (norm * rc * rc * rc * c * c) * (i + 1) * split.hat[i + 1] / (2 * i - 3);
   for (int i = 0; i + 1 < NPOW; ++i)
      dhat[i] = 2 * (i + 1) * hat[i + 1] * unit * unit;
   auto potHat = [&](ldouble k) { return polyval(hat, k * k * unit * unit) + PI * PI / 12 * k * k * k; };
   auto dpotHat = [&](ldouble k) { return polyval(dhat, k * k * unit * unit) + PI * PI / 4 * k; }; // its slope over k

   // Up to its seventh zero, the influence function gives the errors of the whole one; what the fifth leaves out shows
   // on a fine grid.
   ldouble kcut = 1.0001L / unit;
   ldouble pot0 = potHat(kcut);
   for (int nzero = 0; nzero < 7 and kcut * unit < 6;) {
      kcut += 0.002L / unit;
      const ldouble pot1 = potHat(kcut);
      if ((pot0 < 0) != (pot1 < 0))
         ++nzero;
      pot0 = pot1;
   }
   p.hcutinv = 2 * PI / kcut;
   // in the units of DspFac
   const ldouble sqrtpi = std::sqrt(PI);
   polyfit(ProlateDisp::NCHI, [&](ldouble v) { return -3 / (PI * sqrtpi) * potHat((v + 1) / 2 * kcut); }, p.chi);
   polyfit(ProlateDisp::NCHI, [&](ldouble v) { return 4 * sqrtpi * dpotHat((v + 1) / 2 * kcut); }, p.dchi);

   prolate_disp_self.self = pot[0] / 2;
   prolate_disp_self.zero = potHat(0) / 2;
}

bool useProlateDisp()
{
   return prolate_disp.use;
}

EwaldDispSelf ewaldDispSelf(double aewald)
{
   if (useProlateDisp())
      return prolate_disp_self;
   const double a3 = aewald * aewald * aewald;
   return EwaldDispSelf{a3 * a3 / 12, a3 * std::pow(M_PI, 1.5) / 6};
}
}

namespace tinker {
/// The transform of the window at \c k radians per grid spacing.
static double windowHat(double k)
{
   // Gauss-Legendre quadrature with 8 points on each half of a grid spacing
   constexpr int NHALF = 2, NGAUSS = 8;
   static const double xg[4] = {0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363};
   static const double wg[4] = {0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763};
   const int bsorder = prolate_host.bsorder;
   double sum = 0;
   for (int j = 0; j < (bsorder + 1) / 2; ++j)
      for (int half = 0; half < NHALF; ++half)
         for (int g = 0; g < NGAUSS; ++g) {
            const double w = (half + 0.5 * ((g < 4 ? xg[g] : -xg[g - 4]) + 1)) / NHALF;
            const double val = polyval(prolate_host.window[j], MeshWindow::NWIN, 2 * w - 1);
            const double x = w + bsorder - 1 - j - 0.5 * bsorder;
            // twice, for the mirror image, which the middle point of an odd window is itself
            const int mirror = 2 * j == bsorder - 1 ? 1 : 2;
            sum += mirror * wg[g % 4] * 0.5 / NHALF * val * std::cos(k * x);
         }
   return sum;
}

bool useProlate()
{
   return prolate_coef.use;
}

void prolateModuli(int nfft, double* bsmod)
{
   for (int i = 0; i < nfft; ++i) {
      const double r = (i < (nfft + 1) / 2 ? i : i - nfft);
      double sum = 0, w0 = 0;
      for (int m = -4; m <= 4; ++m) {
         const double w = windowHat(2 * M_PI * (r / nfft + m));
         sum += w * w;
         if (m == 0)
            w0 = w;
      }
      bsmod[i] = sum * sum / (w0 * w0);
   }
}

/// The self terms averaged over the positions of a site in the cell of the grid: an integral over the Brillouin zone of
/// the grid with its nearest images, by the midpoint rule with 2 npt points along each axis. That of the charge has the
/// exact one as a difference, since the influence function is singular at k = 0.
///
/// The wave number along the axis a of the grid is n_a, and k^2 = sum g_ab n_a n_b. At a point of the zone, the sums of
/// 1, k^2 and k^4 over the images are then made of the moments of each axis, which do not depend on the box.
static EwaldSelf prolateSelfSum(const double (&recip)[3][3], double volcell, int npt)
{
   const int nzone = 2 * npt;
   auto wave = [&](int i) { return 2 * M_PI * ((i + 0.5) / nzone - 0.5); };
   std::vector<ZonePoint>& zone = prolate_host.zone[npt];
   if (zone.empty())
      for (int i = 0; i < nzone; ++i) {
         ZonePoint p = {};
         const double w0 = windowHat(wave(i));
         for (int m = -1; m <= 1; ++m) {
            const double k = wave(i + m * nzone);
            const double w = windowHat(k);
            double term = w * w;
            for (double& mom : p.mom) {
               mom += term;
               term *= k;
            }
         }
         const double sum = p.mom[0];
         for (double& mom : p.mom)
            mom *= w0 * w0 / (sum * sum);
         zone.push_back(p);
      }

   auto influence = [](double k2) {
      const double v = 2 * k2 / prolate_host.k2cut - 1;
      return v < 1 ? polyval(prolate_host.chi, Prolate::NCHI, v) * 4 * M_PI / k2 : 0.0;
   };

   // the metric, with twice the products of two axes
   auto dot = [&](int a, int b) {
      return recip[a][0] * recip[b][0] + recip[a][1] * recip[b][1] + recip[a][2] * recip[b][2];
   };
   const double g11 = dot(0, 0), g22 = dot(1, 1), g33 = dot(2, 2);
   const double g12 = 2 * dot(0, 1), g13 = 2 * dot(0, 2), g23 = 2 * dot(1, 2);
   const bool ortho = g12 == 0 and g13 == 0 and g23 == 0;

   // Of the wave vectors in the zone, from 0 to nzone, and its images, half are enough, and one octant if the axes are
   // orthogonal. The influence function leaves those of a sphere.
   const int start = ortho ? npt : -nzone;
   double s0 = 0, s1 = 0, s2 = 0;
   for (int i1 = npt; i1 < 2 * nzone; ++i1)
      for (int i2 = start; i2 < 2 * nzone; ++i2) {
         // k^2 = c0 + c1 n3 + g33 n3^2
         const double n1 = wave(i1), n2 = wave(i2);
         const double c0 = g11 * n1 * n1 + g12 * n1 * n2 + g22 * n2 * n2;
         const double c1 = g13 * n1 + g23 * n2;
         const double disc = c1 * c1 - 4 * g33 * (c0 - prolate_host.k2cut);
         if (disc <= 0)
            continue;
         auto place = [&](double n3) { return (n3 / (2 * M_PI) + 0.5) * nzone - 0.5; }; // where wave() is n3
         const int lo = std::max(start, (int)std::ceil(place((-c1 - std::sqrt(disc)) / (2 * g33))));
         const int hi = std::min(2 * nzone - 1, (int)std::floor(place((-c1 + std::sqrt(disc)) / (2 * g33))));

         // the sums over the images along the first two axes, by the power of n3
         const bool inside = i1 < nzone and i2 >= 0 and i2 < nzone;
         double p0 = 0, p1[3] = {0}, p2[5] = {0};
         if (inside) {
            const double(&x)[ZonePoint::NMOM] = zone[i1].mom;
            const double(&y)[ZonePoint::NMOM] = zone[i2].mom;
            p0 = x[0] * y[0];
            p1[0] = g11 * x[2] * y[0] + g12 * x[1] * y[1] + g22 * x[0] * y[2];
            p1[1] = g13 * x[1] * y[0] + g23 * x[0] * y[1];
            p1[2] = g33 * p0;
            p2[0] = g11 * g11 * x[4] * y[0] + 2 * g11 * g12 * x[3] * y[1] + (g12 * g12 + 2 * g11 * g22) * x[2] * y[2]
               + 2 * g12 * g22 * x[1] * y[3] + g22 * g22 * x[0] * y[4];
            p2[1] = 2 * (g11 * g13 * x[3] * y[0] + (g11 * g23 + g12 * g13) * x[2] * y[1]
                           + (g12 * g23 + g22 * g13) * x[1] * y[2] + g22 * g23 * x[0] * y[3]);
            p2[2] = g13 * g13 * x[2] * y[0] + 2 * g13 * g23 * x[1] * y[1] + g23 * g23 * x[0] * y[2] + 2 * g33 * p1[0];
            p2[3] = 2 * g33 * p1[1];
            p2[4] = g33 * p1[2];
         }

         for (int i3 = lo; i3 <= hi; ++i3) {
            const double n3 = wave(i3);
            const double chi = influence(c0 + n3 * (c1 + n3 * g33));
            s0 -= chi;
            if (inside and i3 >= 0 and i3 < nzone) {
               const double(&z)[ZonePoint::NMOM] = zone[i3].mom;
               s0 += chi * p0 * z[0];
               s1 += chi * (p1[0] * z[0] + p1[1] * z[1] + p1[2] * z[2]);
               s2 += chi * (p2[0] * z[0] + p2[1] * z[1] + p2[2] * z[2] + p2[3] * z[3] + p2[4] * z[4]);
            }
         }
      }
   const int n23 = ortho ? npt : nzone;
   const double vol = 1. / (npt * n23 * n23) / volcell;
   return EwaldSelf{prolate_host.self + s0 * vol, s1 * vol / 3, s2 * vol / 15};
}

const EwaldSelf& prolateSelf()
{
   static EwaldSelf self;
   static double saved[14] = {0};
   // reciprocal lattice vectors of the cell of the grid, without 2 pi
   const int nfft[3] = {pme::nefft1, pme::nefft2, pme::nefft3};
   const real3 rec[3] = {recipa, recipb, recipc};
   const ProlateHost& h = prolate_host;
   double recip[3][3];
   double now[14] = {h.self, h.k2cut, h.window[0][0], h.window[1][0], (double)h.bsorder};
   for (int i = 0; i < 3; ++i) {
      recip[i][0] = (double)nfft[i] * rec[i].x;
      recip[i][1] = (double)nfft[i] * rec[i].y;
      recip[i][2] = (double)nfft[i] * rec[i].z;
      std::copy(recip[i], recip[i] + 3, now + 5 + 3 * i);
   }
   if (not std::equal(now, now + 14, saved)) {
      const auto& b = recip;
      const double det = b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[2][1])
         - b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0]) + b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0]);
      const double volcell = 1 / std::fabs(det);
      // The sum is that of the real space over a lattice with a period of 2 npt grid spacings, which must be beyond the
      // cutoff. The error left is of the third order in the spacing of its points; without this order it is below 1e-6.
      double most = 0;
      for (int i = 0; i < 3; ++i)
         most = std::max(most, limits::ewaldcut * std::sqrt(b[i][0] * b[i][0] + b[i][1] * b[i][1] + b[i][2] * b[i][2]));
      const int npt = std::max(6, (int)std::ceil(0.5 * most));
      const EwaldSelf a = prolateSelfSum(recip, volcell, npt);
      const EwaldSelf c = prolateSelfSum(recip, volcell, 2 * npt);
      self = EwaldSelf{(8 * c.s0 - a.s0) / 7, (8 * c.s1 - a.s1) / 7, (8 * c.s2 - a.s2) / 7};
      std::copy(now, now + 14, saved);
   }
   return self;
}

EwaldSelf ewaldSelf(real aewald)
{
   if (useProlate())
      return prolateSelf();
   const double a = aewald;
   const double a2 = 2 * a * a;
   const double s0 = M_2_SQRTPI * a;
   return EwaldSelf{s0, s0 * a2 / 3, s0 * a2 * a2 / 5};
}

real3 empoleSelfFactors(real f, real aewald)
{
   const EwaldSelf s = ewaldSelf(aewald);
   const double term = -0.5 * f;
   return make_real3(term * s.s0, term * s.s1, 2 * term * s.s2);
}
}

namespace tinker {
/// The variables of Tinker that the split changes, as they were before.
struct EwaldSettings
{
   static constexpr int NREAL = 4, NINT = 9;
   double rval[NREAL];
   int ival[NINT];

   /// Calls \c func with each of the variables and its place here.
   template <class F>
   void forEach(F&& func)
   {
      double* const vreal[NREAL] = {&limits::ewaldcut, &limits::dewaldcut, &ewald::aeewald, &ewald::apewald};
      int* const vint[NINT] = {&pme::nefft1, &pme::nefft2, &pme::nefft3, &pme::ndfft1, &pme::ndfft2, &pme::ndfft3,
         &pme::bseorder, &pme::bsporder, &pme::bsdorder};
      for (int i = 0; i < NREAL; ++i)
         func(*vreal[i], rval[i]);
      for (int i = 0; i < NINT; ++i)
         func(*vint[i], ival[i]);
   }
};
static EwaldSettings gaussian_settings; // to be put back

/// The search for a cutoff, a grid and the points of a window.
class MeshSearch
{
public:
   double eps; ///< EWALD-EPS, or the smallest within reach if that is larger.
   double cutoff;
   int nfft[3];
   int bsorder = 0; ///< 0 if nothing is found.

   /// Grid points per cutoff along the axis with the fewest.
   double pointsPerCutoff() const
   {
      return cutoff * std::min(nfft[0] * recip[0], std::min(nfft[1] * recip[1], nfft[2] * recip[2]));
   }

protected:
   double recip[3];    ///< The distance of the grid planes of axis i is 1 / (nfft[i] recip[i]).
   int order1, order2; ///< The windows allowed.

   void setCutoff(double cut);
   void tryWindow(int bso, double need, double atomwork, const int* key);

private:
   double work;     // of the best so far
   double ext = -1; // the extent of the atoms, once it is needed
};

/// The search for the settings of the prolate split that the key file leaves open.
class ProlateSearch : public MeshSearch
{
public:
   double rho; ///< Grid points per cutoff.

   /// \param asked  Whether the key file has EWALD-SPLIT PROLATE.
   /// \return  Why there are no settings, or an empty string.
   std::string run(bool asked);

private:
   bool key_cutoff, key_mesh, key_grid; // whether the key file sets the cutoff, the mesh, and that by its size

   std::array<int, 3> keyMesh(int bso) const;
   void setMesh();
};

static bool keyGiven(const char* k)
{
   std::string v;
   getKV(k, v, "");
   return v != "";
}

/// The smallest size of a grid axis from \c size that a window allows, as in kewald.f.
static int meshSize(double size, int bsorder)
{
   for (int m = std::max(12, 2 * (int)std::ceil(size / 2 - 1e-8));; m += 2) {
      int rest = m;
      for (int p : {2, 3, 5})
         while (rest % p == 0)
            rest /= p;
      if (rest == 1 and meshFits(m, bsorder))
         return m;
   }
}

void MeshSearch::setCutoff(double cut)
{
   cutoff = cut;
   const real3 r[3] = {recipa, recipb, recipc};
   for (int i = 0; i < 3; ++i)
      recip[i] = std::sqrt((double)r[i].x * r[i].x + (double)r[i].y * r[i].y + (double)r[i].z * r[i].z);
   if (box_shape == BoxShape::UNBOUND) {
      // pmeData() may still enlarge the box
      if (ext < 0)
         tinker_f_extent(&ext);
      const double maxcut = std::max(cutoff, useDEwald() ? limits::dewaldcut : 0.0);
      recip[0] = recip[1] = recip[2] = 1 / std::max((double)lvec1.x, 2 * (ext + maxcut));
   }
}

/// Takes the window of \c bso points with the grid \c key, or the smallest one that has \c need points per cutoff if
/// \c key is null, unless that falls short of \c need or is no clear gain over what there is. The work is that of the
/// points of the grid, and \c atomwork for the atoms.
void MeshSearch::tryWindow(int bso, double need, double atomwork, const int* key)
{
   int m[3];
   for (int i = 0; i < 3; ++i) {
      m[i] = key ? key[i] : meshSize(need / cutoff / recip[i], bso);
      if (cutoff * m[i] * recip[i] < need * (1 - 1.0e-6) or not meshFits(m[i], bso))
         return;
   }
   const double w = (double)m[0] * m[1] * m[2] + atomwork;
   if (bsorder == 0 or w < 0.9 * work) {
      work = w;
      bsorder = bso;
      std::copy(m, m + 3, nfft);
   }
}

/// The grid that the key file sets. More points per cutoff than the smallest error of the window takes only add to the
/// work, so PME-DENSITY stops there; PME-GRID is taken as it is.
std::array<int, 3> ProlateSearch::keyMesh(int bso) const
{
   std::array<int, 3> m = {pme::nefft1, pme::nefft2, pme::nefft3};
   if (not key_grid) {
      const ErrorTable& err = windowFit(bso).err;
      const double most = err.pointsNeeded(cutoff, err.smallestEps(cutoff));
      for (int i = 0; i < 3; ++i)
         m[i] = std::min(m[i], meshSize(most / cutoff / recip[i], bso));
   }
   return m;
}

/// Sets the grid and the window to the fastest ones that meet EWALD-EPS with this cutoff, if there are any.
void ProlateSearch::setMesh()
{
   for (int bso = order1; bso <= order2; ++bso) {
      double need = windowFit(bso).err.pointsNeeded(cutoff, eps);
      if (need == 0)
         continue;
      if (not key_mesh or not key_cutoff)
         need = std::max(need, windowFit(bso).rho);
      if (not key_cutoff and not key_mesh and cutoff <= EPS_CUTOFF - 1.0e-6 and need > RHO_FREE)
         continue;
      const auto key = keyMesh(bso);
      tryWindow(bso, need, windowFit(bso).work * n, key_mesh ? key.data() : nullptr);
   }
}

std::string ProlateSearch::run(bool asked)
{
   constexpr int MINORDER = MeshWindow::MINORDER;
   constexpr int MAXORDER = MeshWindow::MAXORDER;
   if (not nblistKeepsCuda())
      return "is not supported by the OpenACC kernels";
   if (keyGiven("EWALD-ALPHA") or keyGiven("PEWALD-ALPHA"))
      return "has no EWALD-ALPHA";

   getKV("EWALD-EPS", eps, 5.0e-6);
   key_grid = keyGiven("PME-GRID");
   key_mesh = key_grid or keyGiven("PME-DENSITY");
   key_cutoff = keyGiven("EWALD-CUTOFF") or keyGiven("CUTOFF");

   // Four and five points are not taken unasked. With four the energy drifts, as this window is far from zero at its
   // ends, and with five it is off by up to 2e-4 kcal/mol per atom on any grid. Key files have these orders for
   // B-splines.
   constexpr int AUTOORDER = 6;
   int order;
   getKV("PME-ORDER", order, 0);
   if (order == 0 or (order < AUTOORDER and not asked)) {
      order1 = AUTOORDER;
      order2 = MAXORDER;
   } else if (order < MINORDER or order > MAXORDER) {
      return format("needs a PME-ORDER from %d to %d", MINORDER, MAXORDER);
   } else {
      order1 = order2 = order;
   }

   double cut = limits::ewaldcut;
   if (not key_cutoff) {
      // Charges share the pairs of a Lennard-Jones term, which has the longer cutoff, so theirs is as long and the grid
      // coarse. The list of the multipoles also serves the terms below.
      cut = MIN_CUTOFF;
      const FstrView vdwtyp = vdwpot::vdwtyp;
      if (use(Potent::CHARGE) and use(Potent::VDW) and vdwtyp == "LENNARD-JONES" and limits::vdwcut <= 12)
         cut = std::max(cut, limits::vdwcut);
      if (use(Potent::REPULS) or polpot::use_expol)
         cut = std::max(cut, limits::repcut);
      if (use(Potent::CHGTRN))
         cut = std::max(cut, limits::ctrncut);
   }
   double least = 1;
   for (int bso = order1; bso <= order2; ++bso)
      least = std::min(least, windowFit(bso).err.smallestEps(key_cutoff ? cut : std::max(cut, EPS_CUTOFF)));
   eps = std::max(eps, least);

   setCutoff(cut);
   setMesh();
   // EWALD-EPS may take a longer cutoff, as may a coarse grid, but a pair has one image only
   double most = 12;
   if (box_shape != BoxShape::UNBOUND) {
      double half[3];
      tinker_f_boxlim(&half[0], &half[1], &half[2]);
      most = std::min(most, std::min(half[0], std::min(half[1], half[2])));
   }
   while (bsorder == 0 and not key_cutoff) {
      cut += 0.1;
      if (cut > most)
         return "cannot reach this EWALD-EPS with this PME grid";
      setCutoff(cut);
      setMesh();
   }
   // a grid and a cutoff of the key file take the widest window
   for (int bso = order2; bsorder == 0 and bso >= order1; --bso)
      tryWindow(bso, 0, 0, keyMesh(bso).data());
   if (bsorder == 0)
      return "has no window for this PME grid";

   rho = pointsPerCutoff();
   if (rho < RHO_MIN)
      return format("needs %.0f PME grid points per EWALD-CUTOFF; there are %.2f", RHO_MIN, rho);
   if (rho > RHO_MAX)
      return format("loses accuracy with more than %.0f PME grid points per EWALD-CUTOFF; there are %.2f", RHO_MAX,
         rho);
   return "";
}

/// The same for dispersion.
class DispSearch : public MeshSearch
{
public:
   /// \return  Whether there are settings. If not, the Gaussian takes its place.
   bool run();
};

bool DispSearch::run()
{
   // The tail of a buffered 14-7 term has a cutoff of its own, beyond that of the term.
   if (not nblistKeepsCuda() or useDHal() or keyGiven("DEWALD-ALPHA") or keyGiven("EWALD-ALPHA"))
      return false;

   getKV("EWALD-EPS", eps, 5.0e-6);
   int order;
   getKV("DPME-ORDER", order, 0);
   order1 = order ? order : DISP_MINORDER;
   order2 = order ? order : DISP_MAXORDER;
   if (order1 < MeshWindow::MINORDER or order2 > MeshWindow::MAXORDER)
      return false;

   // the cutoff of the multipoles, whose list of pairs then also serves dispersion
   if (keyGiven("DEWALD-CUTOFF") or keyGiven("CUTOFF"))
      setCutoff(limits::dewaldcut);
   else
      setCutoff(useEwald() ? limits::ewaldcut : MIN_CUTOFF);

   const bool key_mesh = keyGiven("DPME-GRID") or keyGiven("PME-DENSITY");
   const int key_nfft[3] = {pme::ndfft1, pme::ndfft2, pme::ndfft3};
   if (not key_mesh) {
      double least = 1;
      for (int bso = order1; bso <= order2; ++bso)
         least = std::min(least, dispFit(bso).err.smallestEps(cutoff));
      eps = std::max(eps, least);
   }

   for (int bso = order1; bso <= order2; ++bso) {
      const double need = dispFit(bso).err.pointsNeeded(cutoff, eps);
      if (need > 0)
         tryWindow(bso, need, dispFit(bso).work * n, key_mesh ? key_nfft : nullptr);
   }
   // a grid of the key file that does not meet EWALD-EPS takes the most points
   for (int bso = order2; bsorder == 0 and key_mesh and bso >= order1; --bso)
      tryWindow(bso, 0, 0, key_nfft);

   return bsorder != 0 and pointsPerCutoff() >= RHO_MIN;
}

static void epsRaised(double eps, double cutoff, const char* what)
{
   double asked;
   getKV("EWALD-EPS", asked, eps);
   if (asked < eps)
      print(stdout,
         "\n EWALD-EPS  --  Raised from %.1E to %.1E, the Smallest"
         " for %s with a Cutoff of %.1f Angstroms\n",
         asked, eps, what, cutoff);
}

// The parameters that Tinker printed are those of the Gaussian.
static void printMesh(const MeshSearch& s, const char* what, const char* order)
{
   if (inform::verbose)
      print(stdout,
         "\n Prolate Ewald Parameters%s in Place of the Above :\n"
         "\n    Real Space Cutoff      Grid Dimensions      %s\n\n"
         "%17.2f%14d%7d%7d%13d\n",
         what, order, s.cutoff, s.nfft[0], s.nfft[1], s.nfft[2], s.bsorder);
}

static void prolateDispSetup(const DispSearch& ds)
{
   prolateDispCoef(ds.cutoff, dispBandwidth(ds.bsorder, ds.pointsPerCutoff()));
   limits::dewaldcut = ds.cutoff;
   pme::ndfft1 = ds.nfft[0];
   pme::ndfft2 = ds.nfft[1];
   pme::ndfft3 = ds.nfft[2];
   pme::bsdorder = ds.bsorder;

   epsRaised(ds.eps, ds.cutoff, "the Prolates of Dispersion");
   printMesh(ds, " of Dispersion", "B-Spline Order");
}

static void prolateSetup(const ProlateSearch& ps)
{
   double cs, cw;
   prolateBandwidth(ps.bsorder, ps.rho, cs, cw);
   prolateCoef(ps.bsorder, ps.cutoff, cs, cw);

   // The Gaussian with the same curvature of the influence function at k = 0 has the same background energy of a
   // charged cell, the only use of the Ewald coefficient left.
   double slope = 0;
   for (int i = 1; i < Prolate::NCHI; ++i)
      slope += (i % 2 ? i : -i) * prolate_host.chi[i]; // d chi / d v at v = -1
   limits::ewaldcut = ps.cutoff;
   ewald::aeewald = ewald::apewald = std::sqrt(-prolate_host.k2cut / (8 * slope));
   pme::nefft1 = ps.nfft[0];
   pme::nefft2 = ps.nfft[1];
   pme::nefft3 = ps.nfft[2];
   pme::bseorder = pme::bsporder = ps.bsorder;

   epsRaised(ps.eps, ps.cutoff, "Prolates");
   printMesh(ps, "", "Window Points");
}

void prolateData(RcOp op)
{
   if (op & RcOp::DEALLOC) {
      if (useProlate() or useProlateDisp())
         gaussian_settings.forEach([](auto& var, auto saved) { var = saved; });
      prolate_coef.use = prolate_disp.use = 0;
   }

   if (op & RcOp::ALLOC) {
      prolate_coef.use = prolate_disp.use = 0;
      std::string split;
      getKV("EWALD-SPLIT", split, "");
      if (split != "" and split != "GAUSSIAN" and split != "PROLATE")
         TINKER_THROW(format("EWALD-SPLIT %s is not known; use GAUSSIAN or PROLATE.", split));
      const bool ewald = useEwald() and (use(Potent::CHARGE) or use(Potent::MPOLE) or use(Potent::POLAR));
      gaussian_settings.forEach([](auto var, auto& saved) { saved = var; });
      if (ewald and split != "GAUSSIAN") {
         ProlateSearch ps;
         const std::string why = ps.run(split == "PROLATE");
         if (why == "")
            prolateSetup(ps);
         else if (split == "PROLATE")
            TINKER_THROW(format("EWALD-SPLIT PROLATE %s.", why));
      }
      if (useDEwald() and split != "GAUSSIAN") {
         DispSearch ds;
         if (ds.run())
            prolateDispSetup(ds);
      }
   }

   if (op & RcOp::INIT) {
      if (pltfm_config & Platform::CUDA) {
         for (int bso = MeshWindow::MINORDER; bso <= MeshWindow::MAXORDER; ++bso) {
            auto func = [bso](ldouble u) { return bspline(bso, u); };
            windowCoef(bso, func, mesh_window.spline[bso - MeshWindow::MINORDER]);
         }
         TINKER_FCALL2(acc0, cu1, prolateUpload, prolate_coef, prolate_disp, mesh_window);
      }
   }
}
}
