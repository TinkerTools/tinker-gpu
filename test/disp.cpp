#include "ff/dlmda.h"
#include "ff/hippo/edisp.h"
#include "seq/pair_disp.h"
#include "tool/platform.h"
#include "tool/xtesthelper.h"

#include "test.h"
#include "testrt.h"

#include <cmath>
#include <limits>
#include <vector>

using namespace tinker;

TEST_CASE("EDISP-1-NONDEWALD", "[ff][hippo][edisp][nondewald][L1]")
{
   TestFile fx1(TINKER9_DIRSTR "/test/file/c5h12acnh2/c5h12acnh2.xyz");
   TestFile fk1(TINKER9_DIRSTR "/test/file/disp/ndewald.key");
   TestFile fp1(TINKER9_DIRSTR "/test/file/disp/hippo19.prm");
   const char* xn = "c5h12acnh2.xyz";
   const char* kn = "ndewald.key";
   const char* argv[] = {"dummy", xn, "-k", kn};
   int argc = 4;

   const double eps_e = testGetEps(0.0001, 0.0001);
   const double eps_g = testGetEps(0.0001, 0.0001);
   const double eps_v = testGetEps(0.001, 0.001);

   TestReference r(TINKER9_DIRSTR "/test/ref/disp.1.txt");
   auto ref_c = r.getCount();
   auto ref_e = r.getEnergy();
   auto ref_v = r.getVirial();
   auto ref_g = r.getGradient();

   rc_flag = calc::xyz | calc::vmask;
   TestSession session(argc, argv);
   session.init();

   energy(calc::v0);
   COMPARE_REALS(esum, ref_e, eps_e);

   energy(calc::v1);
   COMPARE_REALS(esum, ref_e, eps_e);
   COMPARE_GRADIENT(ref_g, eps_g);
   for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
         COMPARE_REALS(vir[i * 3 + j], ref_v[i][j], eps_v);

   energy(calc::v3);
   COMPARE_REALS(esum, ref_e, eps_e);
   COMPARE_INTS(countReduce(ndisp), ref_c);

   energy(calc::v4);
   COMPARE_REALS(esum, ref_e, eps_e);
   COMPARE_GRADIENT(ref_g, eps_g);

   energy(calc::v5);
   COMPARE_GRADIENT(ref_g, eps_g);

   energy(calc::v6);
   COMPARE_GRADIENT(ref_g, eps_g);
   for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
         COMPARE_REALS(vir[i * 3 + j], ref_v[i][j], eps_v);

   session.end();
}

TEST_CASE("EDISP-2-DEWALD", "[ff][hippo][edisp][dewald][L1]")
{
   TestFile fx1(TINKER9_DIRSTR "/test/file/c5h12acnh2/c5h12acnh2.xyz");
   TestFile fk1(TINKER9_DIRSTR "/test/file/disp/dewald.key");
   TestFile fp1(TINKER9_DIRSTR "/test/file/disp/hippo19.prm");
   const char* xn = "c5h12acnh2.xyz";
   const char* kn = "dewald.key";
   const char* argv[] = {"dummy", xn, "-k", kn};
   int argc = 4;

   const double eps_e = testGetEps(0.0030, 0.0001);
   const double eps_g = testGetEps(0.0006, 0.0001);
   const double eps_v = testGetEps(0.0065, 0.001);

   TestReference r(TINKER9_DIRSTR "/test/ref/disp.2.txt");
   auto ref_c = r.getCount();
   auto ref_e = r.getEnergy();
   auto ref_v = r.getVirial();
   auto ref_g = r.getGradient();

   rc_flag = calc::xyz | calc::vmask;
   TestSession session(argc, argv);
   session.init();

   energy(calc::v0);
   COMPARE_REALS(esum, ref_e, eps_e);

   energy(calc::v1);
   COMPARE_REALS(esum, ref_e, eps_e);
   COMPARE_GRADIENT(ref_g, eps_g);
   for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
         COMPARE_REALS(vir[i * 3 + j], ref_v[i][j], eps_v);

   energy(calc::v3);
   COMPARE_REALS(esum, ref_e, eps_e);
   COMPARE_INTS(countReduce(ndisp), ref_c);

   energy(calc::v4);
   COMPARE_REALS(esum, ref_e, eps_e);
   COMPARE_GRADIENT(ref_g, eps_g);

   energy(calc::v5);
   COMPARE_GRADIENT(ref_g, eps_g);

   energy(calc::v6);
   COMPARE_GRADIENT(ref_g, eps_g);
   for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
         COMPARE_REALS(vir[i * 3 + j], ref_v[i][j], eps_v);

   session.end();
}

// No dispersion on the methyl H, so its excluded pairs have no energy. The
// neighbor loop never counts them, so the exclusion loop must not take them
// away either (edisp3.f).
TEST_CASE("EDISP-3-DEWALD-ZEROC6", "[ff][hippo][edisp][dewald][L1]")
{
   TestFile fx1(TINKER9_DIRSTR "/test/file/c5h12acnh2/c5h12acnh2.xyz");
   const char* xn = "c5h12acnh2.xyz";
   const char* kn = "dewald.key";
   std::string ke = "\ndispersion         2          0.0     4.3225\n";
   TestFile fk1(TINKER9_DIRSTR "/test/file/disp/dewald.key", kn, ke);
   TestFile fp1(TINKER9_DIRSTR "/test/file/disp/hippo19.prm");
   const char* argv[] = {"dummy", xn, "-k", kn};
   int argc = 4;

   const double eps_e = testGetEps(0.0030, 0.0001);
   // Mixed precision misses the double precision gradient by up to ~6.2e-4
   // here; the double build matches the reference.
   const double eps_g = testGetEps(0.0010, 0.0001);
   const double eps_v = testGetEps(0.0065, 0.001);

   TestReference r(TINKER9_DIRSTR "/test/ref/disp.3.txt");
   auto ref_c = r.getCount();
   auto ref_e = r.getEnergy();
   auto ref_v = r.getVirial();
   auto ref_g = r.getGradient();

   rc_flag = calc::xyz | calc::vmask;
   TestSession session(argc, argv);
   // The OpenACC build runs this on its own kernels, whose interaction count
   // this case exists to check.
   session.useAccKernels();
   session.init();

   energy(calc::v1);
   COMPARE_REALS(esum, ref_e, eps_e);
   COMPARE_GRADIENT(ref_g, eps_g);
   for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
         COMPARE_REALS(vir[i * 3 + j], ref_v[i][j], eps_v);

   energy(calc::v3);
   COMPARE_REALS(esum, ref_e, eps_e);
   COMPARE_INTS(countReduce(ndisp), ref_c);

   session.end();
}

namespace {
// The Ewald share (t-1)/r^6 and its distance derivative, t = e^-x (1+x+x^2/2)
// and x = (alpha r)^2, from the converged series near contact.
void ewaldExact(long double r, long double alpha, long double& g, long double& dg)
{
   long double x = alpha * alpha * r * r;
   if (x < 1) {
      long double a6 = powl(alpha, 6), term = -a6 / 2;
      g = 0, dg = 0;
      for (int k = 0; k < 30; ++k) {
         g += term / (k + 3);
         dg += 2 * k * term / ((k + 3) * r);
         term *= -x / (k + 1);
      }
   } else {
      long double ex = expl(-x);
      g = (ex * (1 + x + x * x / 2) - 1) / powl(r, 6);
      dg = -6 * g / r - x * x * x * ex / powl(r, 7);
   }
}

// The damping factor and its distance derivative (damping.f:dampdisp): the
// closed form of the derivative, expanded in powers of r near contact and
// integrated term by term.
void dampExact(long double r, long double ai, long double ak, long double& damp, long double& ddamp)
{
   long double a = ai * r, b = ak * r, a2 = a * a, b2 = b * b;
   bool same = ai == ak;
   if (a + b < 2) {
      damp = 0, ddamp = 0;
      long double ea = 1, eb = 1, ea1 = 0, eb1 = 0; // (-a)^m/m! and that of m-1
      for (int m = 0; m < 45; ++m) {
         long double s;
         if (same) {
            // a^3 (a^3-3a-3) e^-a / 96
            long double ea3 = m < 3 ? 0 : -ea * m * (m - 1) * (m - 2);
            s = a2 * a / 96 * (ea3 - 3 * a * ea1 - 3 * ea);
         } else {
            long double d = b2 - a2;
            s = powl(a * b, 3) / (4 * d * d)
               * (b * (a * ea1 - (1 + 4 * a2 / d) * ea) + a * (b * eb1 + (4 * b2 / d - 1) * eb));
         }
         damp += s / (m + 3);
         ddamp += s / r;
         ea1 = ea, eb1 = eb;
         ea *= -a / (m + 1), eb *= -b / (m + 1);
      }
      return;
   }
   long double ea = expl(-a), eb = expl(-b), damp3, damp5;
   if (same) {
      long double a3 = a2 * a;
      damp3 = 1 - (1 + a + a2 / 2 + 7 * a3 / 48 + a2 * a2 / 48) * ea;
      damp5 = 1 - (1 + a + a2 / 2 + a3 / 6 + a2 * a2 / 24 + a2 * a3 / 144) * ea;
      ddamp = ai * ea * (a2 * a3 - 3 * a3 - 3 * a2) / 96;
   } else {
      long double ti = b2 / (b2 - a2), tk = 1 - ti, ti2 = ti * ti, tk2 = tk * tk;
      damp3 = 1 - ti2 * (1 + a + a2 / 2) * ea - tk2 * (1 + b + b2 / 2) * eb - 2 * ti2 * tk * (1 + a) * ea
         - 2 * tk2 * ti * (1 + b) * eb;
      damp5 = 1 - ti2 * (1 + a + a2 / 2 + a * a2 / 6) * ea - tk2 * (1 + b + b2 / 2 + b * b2 / 6) * eb
         - 2 * ti2 * tk * (1 + a + a2 / 3) * ea - 2 * tk2 * ti * (1 + b + b2 / 3) * eb;
      ddamp = (a2 * ti2 * ai * ea * (a + 4 * tk - 1) + b2 * tk2 * ak * eb * (b + 4 * ti - 1)) / 4;
   }
   damp = (3 * damp5 - damp3) / 2;
}

// The largest errors of the damping, of the Ewald share, and of the five
// outputs of an Ewald pair_disp of a mutated pair. The error of a sum is
// relative to the sizes of the terms that go in, which may cancel.
struct ContactErr
{
   double damp = 0, ewald = 0, pair = 0;
};

template <bool DHAL>
void contactScan(real ai, real ak, ContactErr& err)
{
   auto rel = [](double& mx, real v, long double ref, long double size) {
      REQUIRE(std::isfinite(v));
      mx = std::fmax(mx, (double)fabsl((v - ref) / size));
   };
   const real aew = 0.45, ci = 16, ck = 3.7, sc = 0.4;
   const DispSoft ds = {0.16, 0.004096, 0.8, 0.06144, 2.0, 0.768, 1, 1};
   const DispHal dh = {2, 3, true};
   for (int i = 0; i <= 8000; ++i) {
      real r = 0.0005 * std::pow(14000.0, i / 8000.0); // 0.0005 to 7 Angstroms
      real r2 = r * r, rr1 = 1 / r, rr2 = rr1 * rr1, rr6 = rr2 * rr2 * rr2;
      long double x = r;
      CAPTURE(r, ai, ak);

      long double damp, ddamp, g, dg;
      dampExact(x, ai, ak, damp, ddamp);
      ewaldExact(x, aew, g, dg);

      real dmp[2], dmp0[1], gg, dgg, gg0, unused;
      damp_hippodisp<1>(dmp, r, rr1, ai, ak);
      damp_hippodisp<0>(dmp0, r, rr1, ai, ak);
      pair_dspewald<true>(r, rr1, rr6, aew, gg, dgg);
      pair_dspewald<false>(r, rr1, rr6, aew, gg0, unused);
      // the energy-only versions agree with these to a few roundings of the
      // differences from one
      const double few = 4 * std::numeric_limits<real>::epsilon();
      REQUIRE(std::fabs(dmp0[0] - dmp[0]) <= few);
      REQUIRE(std::fabs(gg0 - gg) <= few * rr6);
      // each changes sign once, where the other sets its scale
      long double dsz = fabsl(damp) + fabsl(x * ddamp);
      rel(err.damp, dmp[0], damp, dsz);
      rel(err.damp, dmp0[0], damp, dsz);
      rel(err.damp, dmp[1], ddamp, dsz / x);
      rel(err.ewald, gg, g, fabsl(g));
      rel(err.ewald, gg0, g, fabsl(g));
      rel(err.ewald, dgg, dg, fabsl(dg));

      real e, de, dle, dle2, dlde;
      pair_disp<true, DEWALD, 0, true, true, true, DHAL>(
         r, r2, rr1, sc, aew, ci, ai, ck, ak, 1, ds, ds, 7, 7, dh, e, de, dle, dle2, dlde);

      long double w = 1, dw = 0;
      if (DHAL) {
         long double t = x < 2 ? 0 : (x > 3 ? 1 : x - 2);
         w = t * t * t * (10 - 15 * t + 6 * t * t);
         dw = 30 * t * t * (1 - t) * (1 - t);
      }
      long double c6 = -(long double)ci * ck, r6 = powl(x, 6);
      long double u = sc * w * damp * damp / r6;
      long double du = sc * (dw * damp * damp + 2 * w * damp * ddamp - 6 * w * damp * damp / x) / r6;
      long double s = x < 1 ? powl(1 - x * x, 3) : 0, sp = x < 1 ? -6 * x * (1 - x * x) * (1 - x * x) : 0;
      auto mix = [&](real lsc, real lsq, long double& f, long double& df) {
         f = (long double)lsc * (1 - s) + (long double)lsq * s;
         df = ((long double)lsq - lsc) * sp;
      };
      long double f, df, f1, df1, f2, df2;
      mix(ds.dlsc, ds.dlsq, f, df);
      mix(ds.dlsc1, ds.dlsq1, f1, df1);
      mix(ds.dlsc2, ds.dlsq2, f2, df2);
      // the soft core is itself a difference, of the size of its larger power
      long double usize = sc * dsz * dsz / r6;
      auto size = [&](real lsc) { return -c6 * lsc * (usize + fabsl(g)); };
      auto dsize = [&](real lsc) { return -c6 * lsc * ((dw + 6 / x) * usize + fabsl(dg)); };
      rel(err.pair, e, c6 * (f * u + ds.dlsc * g), size(ds.dlsc));
      rel(err.pair, dle, c6 * (f1 * u + ds.dlsc1 * g), size(ds.dlsc1));
      rel(err.pair, dle2, c6 * (f2 * u + ds.dlsc2 * g), size(ds.dlsc2));
      rel(err.pair, de, c6 * (f * du + df * u + ds.dlsc * dg), dsize(ds.dlsc));
      rel(err.pair, dlde, c6 * (f1 * du + df1 * u + ds.dlsc1 * dg), dsize(ds.dlsc1));
   }
}
}

// At contact the Ewald share and the damping factor are both small differences
// from one over a high power of the distance. In single precision they used to
// leave forces of thousands of kcal/mol/A within 0.05 A, where a soft core lets
// a ligand atom go.
TEST_CASE("EDISP-Pair-Contact", "[ff][hippo][edisp][dewald][L1]")
{
   ContactErr err;
   const real alphas[][2] = {{4.28982, 4.28982}, {5.21764, 5.21764}, {4.28982, 5.21764}, {5.5, 3.0}};
   for (const auto& a : alphas) {
      contactScan<false>(a[0], a[1], err);
      contactScan<true>(a[0], a[1], err);
   }
   // about ten times the largest errors of the host build
   CAPTURE(err.damp, err.ewald, err.pair);
   REQUIRE(err.damp < testGetEps(6.0e-4, 1.5e-10));
   REQUIRE(err.ewald < testGetEps(5.0e-4, 1.0e-10));
   REQUIRE(err.pair < testGetEps(1.0e-4, 1.0e-11));
}

// The same contacts through the kernels: three water pairs with O-O at 0.06,
// H-O at 0.05 and H-H at 0.04 Angstroms, one water of each in the ligand. The
// lambda derivatives run on the CUDA platform only.
TEST_CASE("EDISP-4-DEWALD-CONTACT", "[ff][hippo][edisp][dewald][L2]")
{
   const bool dolmda = TINKER_GPULANG_CUDA;
   TestLmdaFlagReset lmdaReset;
   TestFile fx1(TINKER9_DIRSTR "/test/file/disp/contact.xyz");
   TestFile fk1(TINKER9_DIRSTR "/test/file/disp/contact.key", "contact.key", dolmda ? "\nlambda-deriv2\n" : "");
   TestFile fp1(TINKER9_DIRSTR "/test/file/commit_aad9340c/water21.prm");
   const char* argv[] = {"dummy", "contact.xyz", "-k", "contact.key"};
   int argc = 4;

   const double eps = testGetEps(1.0e-3, 1.0e-4);
   const double eps_v = testGetEps(2.0e-3, 1.0e-3);

   TestReference r(TINKER9_DIRSTR "/test/ref/disp.4.txt");
   auto ref_e = r.getEnergy();
   auto ref_v = r.getVirial();
   auto ref_g = r.getGradient();
   auto ref_l = r.getLmda();

   rc_flag = calc::xyz | calc::vmask;
   TestSession session(argc, argv);
   session.useAccKernels();
   session.init();

   energy(calc::v0);
   COMPARE_REALS(esum, ref_e, eps);

   energy(calc::v1);
   COMPARE_REALS(esum, ref_e, eps);
   COMPARE_GRADIENT(ref_g, eps);
   COMPARE_VIR9(vir, ref_v, eps_v);
   if (dolmda) {
      REQUIRE((int)ref_l.lgrad.size() >= n);
      COMPARE_REALS(dedl, ref_l.dedl[0], eps);
      COMPARE_REALS(d2edl2, ref_l.d2edl2[0], eps);
      COMPARE_VIR9(dvirdl, ref_l.dvdl, eps_v);
      std::vector<double> f;
      copyGradientFlat(calc::grad, f, dfdlx, dfdly, dfdlz);
      COMPARE_GRADIENT_FLAT(f, ref_l.lgrad, eps);
   }

   session.end();
}
