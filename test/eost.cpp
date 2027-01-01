#include "ff/energy.h"
#include "ff/eost.h"
#include "ff/ost.h"
#include "ff/dlmda.h"
#include "ff/tbias.h"
#include "math/const.h"
#include "md/misc.h"
#include "test.h"
#include "testrt.h"
#include "tinker9.h"
#include "tool/iofortstr.h"
#include <tinker/detail/bath.hh>
#include <tinker/detail/dlmda.hh>
#include <tinker/detail/files.hh>
#include <tinker/detail/mutant.hh>
#include <tinker/detail/ost.hh>
#include <tinker/detail/tbias.hh>
#include <tinker/detail/units.hh>
#include <tinker/routines.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

// Faithful 1:1 port of the Fortran OST unit-test suite tinker/test/test_eost.f.
// It seeds the OST histogram/kernel state (namespace tinker) with
// deterministic inputs and checks each engine routine against hand-computed
// values. Pure host math -- no molecular system, no GPU; only kelvin is set.
//
// The expected values and tolerances are copied verbatim from test_eost.f. A
// failing REQUIRE indicates a real discrepancy in src/eost.cpp, to be fixed
// there -- do not adjust the expected values.

using namespace tinker;

namespace {
// 2-D accessors so the port reads like the Fortran gkernel(i,j) etc.
double& GK(int i, int j) { return gkernel[gidx(i, j)]; }
double& GF(int i, int j) { return gfkernel[gidx(i, j)]; }
double& GL(int i, int j) { return glkernel[gidx(i, j)]; }
double& GLF(int i, int j) { return glfkernel[gidx(i, j)]; }
int& HEAD(int i, int j) { return osthead[gidx(i, j)]; }

// the largest difference between two vectors of the same size, relative to the
// second one where its values exceed one, or infinity if any is not finite
double near(const std::vector<double>& a, const std::vector<double>& b)
{
   REQUIRE(a.size() == b.size());
   double d = 0.0;
   for (size_t i = 0; i < a.size(); ++i) {
      const double di = std::fabs(a[i] - b[i]) / std::max(1.0, std::fabs(b[i]));
      if (not std::isfinite(di))
         return INFINITY;
      d = std::max(d, di);
   }
   return d;
}

// resetost -- allocate OST arrays and set scalar state to unit-test defaults
// (test_eost.f:resetost).
void resetost(int nl, int nf, int nhist)
{
   lmdastep = 0; // the deposits are stamped with it
   nlmda = nl;
   nflmda = nf;
   fli0 = (nflmda + 1) / 2;
   wlmda = 1.0 / (double)(nlmda - 1);
   wflmda = 1.0;
   wlmda2 = 0.5 * wlmda;
   wflmda2 = 0.5 * wflmda;
   wlhist = 0.005;
   wfhist = 1.0;
   maxwlhist = wlhist;
   maxwfhist = wfhist;
   nlmdahist = 0;
   sizelmdahist = nhist;
   lmdathmap = LmdaThMap::SIN;
   lmdathalpha = 0.999999999;
   lmdaintv = 10;
   lmdanpa = 3;
   lmdanpb = 3;
   lmdanpc = 4;
   lambda = 0.0;
   lmdaavg = 0.0;
   lmdastd = 0.0;
   dedl = 0.0;
   dedlavg = 0.0;
   dedlstd = 0.0;
   deffdl = 0.0;
   plmdamap.type = Lmdamap::QNT;
   elmdamap.type = Lmdamap::QNT;
   vlmdamap.type = Lmdamap::QNT;
   plmdamap.exp = 1;
   elmdamap.exp = 1;
   vlmdamap.exp = 1;
   plmdamap.invn = 1;
   elmdamap.invn = 1;
   vlmdamap.invn = 1;
   plmdamap.inveps = 0.0;
   elmdamap.inveps = 0.0;
   vlmdamap.inveps = 0.0;
   lmdaparatio = 0.3;
   lmdapbratio = 0.3;
   hbias = 0.0;
   lmdadeltag = 0.0;
   oststdev = 1.0;
   ostinterpol = false;
   // tempering off by default, so every pre-existing case keeps the untempered
   // behavior regardless of the (randomized) case order.
   use_ostgtemp = false;
   use_ostltemp = false;
   ostgthresh = 1.0;
   ostgtempgamma = 1.0;
   ostlthresh = 1.0;
   ostltempgamma = 1.0;

   osthist.assign(sizelmdahist + 1, 0);
   lmdaihist.assign(sizelmdahist + 1, 0);
   ostnext.assign(sizelmdahist + 1, 0);
   lmdalhist.assign(sizelmdahist + 1, 0.0);
   lmdafhist.assign(sizelmdahist + 1, 0.0);
   osthhist.assign(sizelmdahist + 1, 0.0);
   ostghist.assign(sizelmdahist + 1, 0.0);
   ostwlhist.assign(sizelmdahist + 1, 0.0);
   ostwfhist.assign(sizelmdahist + 1, 0.0);
   lmdallist.assign(lmdaintv, 0.0);
   lmdaflist.assign(lmdaintv, 0.0);
   osthead.assign((size_t)nlmda * nflmda, 0);
   clearKernels();
   use_lmdadrop = false;
   lmdadropf = 0.5;
   use_lmdakeep = false;
   lmdakeepn = 50000;
   clearLmdaBias();
   // the unit cases flatten with the kernel mean force and weight the samples
   // by the whole bias unless they select otherwise, as the Fortran resetost of
   // test_eost.f does
   ostsampmean = false;
   ostoffset = false;

   use_lmdacv = false;
   lmdacvstd = 0.0;
   lmdacvrat = 0.0;
   use_ost = false;
   use_meta = false;
   use_abf = false;
   // the cases that write the mean force by hand leave the bin weights unset,
   // so the fill is off unless a case turns it on
   use_lmdafill = false;
   lmdafillr = 0.1;
   use_lmdalast = false;
}

// resetmeta -- allocate metadynamics history arrays and the bin lookup
// (test_eost.f:resetmeta).
void resetmeta(int nhist)
{
   lmdastep = 0;
   sizemetahist = nhist;
   nmetahist = 0;
   metalhist.assign(sizemetahist + 1, 0.0);
   metahhist.assign(sizemetahist + 1, 0.0);
   metawhist.assign(sizemetahist + 1, 0.0);
   metaihist.assign(sizemetahist + 1, 0);
   metanext.assign(sizemetahist + 1, 0);
   // sized off nlmda, so resetost must run first
   metahead.assign(nlmda + 1, 0);
   vmetagrid.assign(nlmda + 1, 0.0);
   dvmetagrid.assign(nlmda + 1, 0.0);
}

// sethist -- store one gaussian history entry and its packed bin
// (test_eost.f:sethist).
void sethist(int ihist, double lambda, double flmda, double height, double sigl, double sigf)
{
   int ilmda = lmdaBin(lambda);
   int iflmda = flambdaBin(flmda);
   int k;
   ijToK(ilmda, iflmda, nlmda, k);
   osthist[ihist] = k;
   lmdalhist[ihist] = lambda;
   lmdafhist[ihist] = flmda;
   osthhist[ihist] = height;
   ostwlhist[ihist] = sigl;
   ostwfhist[ihist] = sigf;
   maxwlhist = std::max(maxwlhist, sigl);
   maxwfhist = std::max(maxwfhist, sigf);
   ostnext[ihist] = 0;
}

// brutegkmax -- max of the g kernel over the whole flambda axis for one lambda
// bin, computed the slow way. Seeded at 0 to match gkernelmax, whose untouched
// bins stay 0 (deposited heights are positive, so no cell is ever negative).
double brutegkmax(int i)
{
   double m = 0.0;
   for (int j = 1; j <= nflmda; ++j)
      m = std::max(m, GK(i, j));
   return m;
}

// kerneltag -- unique numeric tag for a kernel array and bin (test_eost.f:kerneltag).
double kerneltag(int ikern, int i, int j)
{
   return 1000.0 * (double)ikern + 10.0 * (double)i + (double)j;
}

// seedkernels -- fill each flambda-dependent kernel with index tags
// (test_eost.f:seedkernels).
void seedkernels()
{
   for (int i = 1; i <= nlmda; ++i) {
      for (int j = 1; j <= nflmda; ++j) {
         GK(i, j) = kerneltag(1, i, j);
         GF(i, j) = kerneltag(2, i, j);
         GL(i, j) = kerneltag(3, i, j);
         GLF(i, j) = kerneltag(4, i, j);
      }
   }
}

// checkkernels -- compare resized kernels against references whose seeded block
// has shifted by offset bins (test_eost.f:checkkernels).
void checkkernels(const std::string& label, int nold, int offset)
{
   INFO(label);
   for (int i = 1; i <= nlmda; ++i) {
      for (int j = 1; j <= nold; ++j) {
         CAPTURE(i, j);
         COMPARE_REALS(GK(i, j + offset), kerneltag(1, i, j), 1.0e-12);
         COMPARE_REALS(GF(i, j + offset), kerneltag(2, i, j), 1.0e-12);
         COMPARE_REALS(GL(i, j + offset), kerneltag(3, i, j), 1.0e-12);
         COMPARE_REALS(GLF(i, j + offset), kerneltag(4, i, j), 1.0e-12);
      }
   }
   // bins outside the copied block must be zero after the resize
   for (int i = 1; i <= nlmda; ++i) {
      for (int j = 1; j <= nflmda; ++j) {
         bool inblock = (j > offset && j - offset <= nold);
         if (!inblock) {
            CAPTURE(i, j);
            COMPARE_REALS(GK(i, j), 0.0, 1.0e-12);
            COMPARE_REALS(GF(i, j), 0.0, 1.0e-12);
            COMPARE_REALS(GL(i, j), 0.0, 1.0e-12);
            COMPARE_REALS(GLF(i, j), 0.0, 1.0e-12);
         }
      }
   }
}
}

TEST_CASE("EOST-index", "[ff][eost][L2]")
{
   int i, j, k;
   ijToK(3, 4, 7, k);
   COMPARE_INTS(k, 24);
   kToIj(24, 7, i, j);
   COMPARE_INTS(i, 3);
   COMPARE_INTS(j, 4);
}

TEST_CASE("EOST-resize", "[ff][eost][L2]")
{
   TestLmdaFlagGuard guard;
   resetost(5, 5, 2);
   nlmdahist = 2;
   for (int i = 1; i <= 2; ++i) {
      osthist[i] = 10 + i;
      lmdaihist[i] = 100 + i;
      ostnext[i] = i - 1;
      lmdalhist[i] = 0.25 * (double)i;
      lmdafhist[i] = -3.0 + 2.0 * (double)i;
      osthhist[i] = 1.0 + (double)i;
      ostwlhist[i] = 0.25;
      ostwfhist[i] = 1.0;
   }
   resizeOstHist();
   COMPARE_INTS(sizelmdahist, 4);
   for (int i = 1; i <= 4; ++i) {
      CAPTURE(i);
      if (i <= 2) {
         COMPARE_INTS(osthist[i], 10 + i);
         COMPARE_INTS(lmdaihist[i], 100 + i);
         COMPARE_INTS(ostnext[i], i - 1);
         COMPARE_REALS(lmdalhist[i], 0.25 * (double)i, 1.0e-12);
         COMPARE_REALS(lmdafhist[i], -3.0 + 2.0 * (double)i, 1.0e-12);
         COMPARE_REALS(osthhist[i], 1.0 + (double)i, 1.0e-12);
         COMPARE_REALS(ostwlhist[i], 0.25, 1.0e-12);
         COMPARE_REALS(ostwfhist[i], 1.0, 1.0e-12);
      } else {
         COMPARE_INTS(osthist[i], 0);
         COMPARE_INTS(lmdaihist[i], 0);
         COMPARE_INTS(ostnext[i], 0);
         COMPARE_REALS(lmdalhist[i], 0.0, 1.0e-12);
         COMPARE_REALS(lmdafhist[i], 0.0, 1.0e-12);
         COMPARE_REALS(osthhist[i], 0.0, 1.0e-12);
         COMPARE_REALS(ostwlhist[i], 0.0, 1.0e-12);
         COMPARE_REALS(ostwfhist[i], 0.0, 1.0e-12);
      }
   }
}

TEST_CASE("EOST-buildindex", "[ff][eost][L2]")
{
   TestLmdaFlagGuard guard;
   resetost(5, 5, 3);
   nlmdahist = 3;
   sethist(1, 0.50, 0.0, 1.0, wlmda, wflmda);
   sethist(2, 0.50, 0.0, 2.0, wlmda, wflmda);
   sethist(3, 0.75, 1.0, 3.0, wlmda, wflmda);
   buildOstIndex();
   int ilmda = 3, iflmda = 3, k;
   ijToK(ilmda, iflmda, nlmda, k);
   COMPARE_INTS(osthist[1], k);
   COMPARE_INTS(HEAD(ilmda, iflmda), 2);
   COMPARE_INTS(ostnext[2], 1);
   COMPARE_INTS(ostnext[1], 0);
}

TEST_CASE("EOST-ensure", "[ff][eost][L2]")
{
   TestLmdaFlagGuard guard;
   int k, nold, oldfli0, ilmda, iflmda;

   // high-side expansion preserves fli0 and old gkernel values
   resetost(3, 5, 1);
   GK(2, 3) = 7.0;
   ensureFlambda(2000.0);
   COMPARE_INTS(nflmda, 2105);
   COMPARE_INTS(fli0, 3);
   COMPARE_REALS(GK(2, 3), 7.0, 1.0e-12);

   // low-side expansion shifts fli0 and old gkernel values
   resetost(3, 5, 1);
   GK(2, 3) = 7.0;
   ensureFlambda(-2000.0);
   COMPARE_INTS(nflmda, 2105);
   COMPARE_INTS(fli0, 2103);
   COMPARE_REALS(GK(2, 2103), 7.0, 1.0e-12);

   // low-side expansion also rebuilds osthead, ostnext and osthist
   resetost(3, 5, 2);
   nlmdahist = 2;
   sethist(1, 0.50, 0.0, 1.0, wlmda, wflmda);
   sethist(2, 0.50, 0.0, 2.0, wlmda, wflmda);
   buildOstIndex();
   ensureFlambda(-2000.0);
   ilmda = 2;
   iflmda = 2103;
   ijToK(ilmda, iflmda, nlmda, k);
   COMPARE_INTS(osthist[1], k);
   COMPARE_INTS(osthist[2], k);
   COMPARE_INTS(HEAD(ilmda, iflmda), 2);
   COMPARE_INTS(ostnext[2], 1);
   COMPARE_INTS(ostnext[1], 0);

   // the resize copies four separate kernels; seed all, then require every
   // entry to land where it belongs
   resetost(3, 5, 1);
   nold = nflmda;
   oldfli0 = fli0;
   seedkernels();
   ensureFlambda(2000.0);
   checkkernels("ensureflambda high", nold, fli0 - oldfli0);
   resetost(3, 5, 1);
   nold = nflmda;
   oldfli0 = fli0;
   seedkernels();
   ensureFlambda(-2000.0);
   checkkernels("ensureflambda low", nold, fli0 - oldfli0);
}

TEST_CASE("EOST-gkernels", "[ff][eost][L2]")
{
   TestLmdaFlagGuard guard;
   double egbias, dgdl, dgdfl, expected, height;

   // choose height so the normalized gaussian prefactor is one
   resetost(5, 5, 3);
   height = 2.0 * M_PI * wlmda * wflmda;
   nlmdahist = 1;
   sethist(1, 0.50, 0.0, height, wlmda, wflmda);
   buildOstIndex();

   // addkernelhist g from a single interior gaussian
   addKernelHist(1, false);
   COMPARE_REALS(GK(3, 3), 1.0, 1.0e-12);
   expected = std::exp(-1.0);
   COMPARE_REALS(GK(4, 4), expected, 1.0e-12);

   // addkernelhist g includes left-boundary mirror image
   resetost(5, 5, 3);
   height = 2.0 * M_PI * wlmda * wflmda;
   nlmdahist = 1;
   sethist(1, 0.0, 0.0, height, wlmda, wflmda);
   buildOstIndex();
   addKernelHist(1, false);
   COMPARE_REALS(GK(1, 3), 2.0, 1.0e-12);
   expected = 2.0 * std::exp(-0.5);
   COMPARE_REALS(GK(2, 3), expected, 1.0e-12);

   // addkernelhist g includes right-boundary mirror image
   resetost(5, 5, 3);
   height = 2.0 * M_PI * wlmda * wflmda;
   nlmdahist = 1;
   sethist(1, 1.0, 0.0, height, wlmda, wflmda);
   buildOstIndex();
   addKernelHist(1, false);
   COMPARE_REALS(GK(5, 3), 2.0, 1.0e-12);
   expected = 2.0 * std::exp(-0.5);
   COMPARE_REALS(GK(4, 3), expected, 1.0e-12);

   // rebuild the original interior gaussian for later checks
   resetost(5, 5, 3);
   height = 2.0 * M_PI * wlmda * wflmda;
   nlmdahist = 1;
   sethist(1, 0.50, 0.0, height, wlmda, wflmda);
   buildOstIndex();

   // buildgkernel rebuilds the same full grid
   buildGkernel();
   COMPARE_REALS(GK(3, 3), 1.0, 1.0e-12);
   expected = std::exp(-1.0);
   COMPARE_REALS(GK(4, 4), expected, 1.0e-12);

   // addKernelHist adds only the newest gaussian to current grid
   std::fill(gkernel.begin(), gkernel.end(), 0.0);
   addKernelHist(nlmdahist, false);
   COMPARE_REALS(GK(3, 3), 1.0, 1.0e-12);

   // adding a taller gaussian updates only from the new history entry
   nlmdahist = 2;
   sethist(2, 0.75, 1.0, 2.0 * height, wlmda, wflmda);
   buildOstIndex();
   addKernelHist(nlmdahist, false);
   expected = 2.0 + std::exp(-1.0);
   COMPARE_REALS(GK(4, 4), expected, 1.0e-12);
   expected = 1.0 + 2.0 * std::exp(-1.0);
   COMPARE_REALS(GK(3, 3), expected, 1.0e-12);

   // egkernel evaluates the continuous gaussian and derivatives
   lambda = 0.75;
   dedl = 1.0;
   egkernel(egbias, dgdl, dgdfl);
   expected = 2.0 + std::exp(-1.0);
   COMPARE_REALS(egbias, expected, 1.0e-12);
   COMPARE_REALS(dgdl, -4.0 * std::exp(-1.0), 1.0e-12);
   COMPARE_REALS(dgdfl, -std::exp(-1.0), 1.0e-12);

   // two gaussians in the same bin are both followed by ostnext
   resetost(5, 5, 3);
   height = 2.0 * M_PI * wlmda * wflmda;
   nlmdahist = 2;
   sethist(1, 0.50, 0.0, height, wlmda, wflmda);
   sethist(2, 0.50, 0.0, height, wlmda, wflmda);
   buildOstIndex();
   lambda = 0.50;
   dedl = 0.0;
   egkernel(egbias, dgdl, dgdfl);
   COMPARE_REALS(egbias, 2.0, 1.0e-12);
   COMPARE_REALS(dgdl, 0.0, 1.0e-12);
   COMPARE_REALS(dgdfl, 0.0, 1.0e-12);

   // multiple bins are found through osthead lookup
   resetost(5, 5, 4);
   height = 2.0 * M_PI * wlmda * wflmda;
   nlmdahist = 3;
   sethist(1, 0.50, 0.0, 1.0 * height, wlmda, wflmda);
   sethist(2, 0.50, 0.0, 2.0 * height, wlmda, wflmda);
   sethist(3, 0.75, 1.0, 3.0 * height, wlmda, wflmda);
   buildOstIndex();
   lambda = 0.75;
   dedl = 1.0;
   egkernel(egbias, dgdl, dgdfl);
   expected = 3.0 + 3.0 * std::exp(-1.0);
   COMPARE_REALS(egbias, expected, 1.0e-12);
   COMPARE_REALS(dgdl, -12.0 * std::exp(-1.0), 1.0e-12);
   COMPARE_REALS(dgdfl, -3.0 * std::exp(-1.0), 1.0e-12);

   // left endpoint includes both real and mirror gaussian images
   resetost(5, 5, 3);
   height = 2.0 * M_PI * wlmda * wflmda;
   nlmdahist = 1;
   sethist(1, 0.0, 0.0, height, wlmda, wflmda);
   buildOstIndex();
   lambda = 0.0;
   dedl = 0.0;
   egkernel(egbias, dgdl, dgdfl);
   COMPARE_REALS(egbias, 2.0, 1.0e-12);
   COMPARE_REALS(dgdl, 0.0, 1.0e-12);

   // right endpoint includes both real and mirror gaussian images
   resetost(5, 5, 3);
   height = 2.0 * M_PI * wlmda * wflmda;
   nlmdahist = 1;
   sethist(1, 1.0, 0.0, height, wlmda, wflmda);
   buildOstIndex();
   lambda = 1.0;
   dedl = 0.0;
   egkernel(egbias, dgdl, dgdfl);
   COMPARE_REALS(egbias, 2.0, 1.0e-12);
   COMPARE_REALS(dgdl, 0.0, 1.0e-12);

   // wide histogram widths are used for both grid and continuous bias
   resetost(41, 81, 3);
   wlhist = 0.05;
   wfhist = 10.0;
   maxwlhist = wlhist;
   maxwfhist = wfhist;
   height = 2.0 * M_PI * wlhist * wfhist;
   {
      double targetl = 0.525;
      double targetf = 5.0;
      nlmdahist = 1;
      sethist(1, 0.50, 0.0, height, wlhist, wfhist);
      buildOstIndex();
      buildGkernel();
      expected = std::exp(-0.25);
      COMPARE_REALS(GK(22, 46), expected, 1.0e-12);
      lambda = targetl;
      dedl = targetf;
      egkernel(egbias, dgdl, dgdfl);
      COMPARE_REALS(egbias, expected, 1.0e-12);
      COMPARE_REALS(dgdl, -10.0 * expected, 1.0e-12);
      COMPARE_REALS(dgdfl, -0.05 * expected, 1.0e-12);
   }

   // if dU/dlambda is outside the current flambda grid, egkernel returns zero
   resetost(5, 5, 3);
   height = 2.0 * M_PI * wlmda * wflmda;
   nlmdahist = 1;
   sethist(1, 0.50, 0.0, height, wlmda, wflmda);
   buildOstIndex();
   lambda = 0.50;
   dedl = 100.0;
   egkernel(egbias, dgdl, dgdfl);
   COMPARE_REALS(egbias, 0.0, 1.0e-12);
   COMPARE_REALS(dgdl, 0.0, 1.0e-12);
   COMPARE_REALS(dgdfl, 0.0, 1.0e-12);
}

TEST_CASE("EOST-fkernel", "[ff][eost][L2]")
{
   TestLmdaFlagGuard guard;
   bath::kelvin = 300.0;
   double rt, expected, height;

   // two nonzero gkernel weights at flambda=-1 and +1
   resetost(5, 5, 1);
   rt = units::gasconst * bath::kelvin;
   GK(3, 2) = std::log(2.0) * rt;
   GK(3, 4) = std::log(4.0) * rt;
   gkernelmax[3] = std::log(4.0) * rt;
   buildFkernel();
   expected = 1.0 / 3.0;
   COMPARE_REALS(fkernelmean[3], expected, 1.0e-12);
   COMPARE_REALS(fkernelmean[1], 0.0, 1.0e-12);

   // build gkernel incrementally from multiple gaussians, then build f kernel
   resetost(5, 5, 4);
   rt = units::gasconst * bath::kelvin;
   height = 2.0 * M_PI * wlmda * wflmda;

   nlmdahist = 1;
   sethist(1, 0.25, -1.0, 1.0 * height, wlmda, wflmda);
   buildOstIndex();
   addKernelHist(nlmdahist, false);

   nlmdahist = 2;
   sethist(2, 0.50, 0.0, 2.0 * height, wlmda, wflmda);
   buildOstIndex();
   addKernelHist(nlmdahist, false);

   nlmdahist = 3;
   sethist(3, 0.75, 1.0, 3.0 * height, wlmda, wflmda);
   buildOstIndex();
   addKernelHist(nlmdahist, false);

   buildFkernel();

   double w1 = std::exp(GK(3, 1) / rt);
   double w2 = std::exp(GK(3, 2) / rt);
   double w3 = std::exp(GK(3, 3) / rt);
   double w4 = std::exp(GK(3, 4) / rt);
   double w5 = std::exp(GK(3, 5) / rt);
   expected = (-2.0 * w1 - w2 + w4 + 2.0 * w5) / (w1 + w2 + w3 + w4 + w5);
   COMPARE_REALS(fkernelmean[3], expected, 1.0e-12);

   // a deeply filled bin overflows exp(g/kT) unless the largest bias in the
   // row is factored out; unshifted this returns a NaN
   resetost(5, 5, 1);
   rt = units::gasconst * bath::kelvin;
   GK(3, 2) = 500.0;
   GK(3, 4) = 499.0;
   gkernelmax[3] = 500.0;
   buildFkernel();
   double wratio = std::exp((499.0 - 500.0) / rt);
   expected = (-1.0 + wratio) / (1.0 + wratio);
   COMPARE_REALS(fkernelmean[3], expected, 1.0e-12);
}

TEST_CASE("EOST-kernelbuilds", "[ff][eost][L2]")
{
   TestLmdaFlagGuard guard;
   bath::kelvin = 300.0;
   double rt, height;
   int nhist;

   // build a mixed history with overlapping gaussians, endpoint mirror images,
   // and multiple gaussian widths
   resetost(9, 9, 8);
   rt = units::gasconst * bath::kelvin;
   nhist = 6;
   nlmdahist = nhist;
   height = 2.0 * M_PI * wlmda * wflmda;
   sethist(1, 0.00, 0.0, 0.7 * height, wlmda, wflmda);
   sethist(2, 0.25, -1.0, 1.1 * height, wlmda, wflmda);
   sethist(3, 0.50, 0.0, 1.6 * height, wlmda, wflmda);
   sethist(4, 0.50, 0.0, 0.4 * height, wlmda, wflmda);
   sethist(5, 0.75, 1.0, 2.3 * height, wlmda, wflmda);
   sethist(6, 1.00, 0.0, 0.9 * height, wlmda, wflmda);
   ostwlhist[5] = 2.0 * wlmda;
   ostwfhist[5] = 2.0 * wflmda;
   buildOstIndex();

   // buildgkernel must clear stale values before rebuilding
   std::fill(gkernel.begin(), gkernel.end(), -123.0);
   buildGkernel();
   buildFkernel();

   std::vector<double> gref = gkernel;
   std::vector<double> fref(nlmda + 1, 0.0);
   for (int i = 1; i <= nlmda; ++i)
      fref[i] = fkernelmean[i];
   COMPARE_REALS(GK(1, 1), 0.0, 1.0e-12);

   // compute the buildfkernel result independently from gkernel
   std::vector<double> fmanual(nlmda + 1, 0.0);
   std::vector<double> fsumref(nlmda + 1, 0.0);
   std::vector<double> pfref(nlmda + 1, 0.0);
   for (int i = 1; i <= nlmda; ++i) {
      double partfunc = 0.0, fsum = 0.0;
      // the accumulators factor out the largest bias in the row, so the
      // reference has to be built with the same shift
      double gmaxref = brutegkmax(i);
      for (int j = 1; j <= nflmda; ++j) {
         if (gref[gidx(i, j)] != 0.0) {
            double flmda = (double)(j - fli0) * wflmda;
            double weight = std::exp((gref[gidx(i, j)] - gmaxref) / rt);
            fsum += flmda * weight;
            partfunc += weight;
         }
      }
      fmanual[i] = (partfunc == 0.0) ? 0.0 : fsum / partfunc;
      fsumref[i] = fsum;
      pfref[i] = partfunc;
   }
   for (int i = 1; i <= nlmda; ++i) {
      CAPTURE(i);
      COMPARE_REALS(fkernelmean[i], fmanual[i], 1.0e-12);
      COMPARE_REALS(fkernelsum[i], fsumref[i], 1.0e-12);
      COMPARE_REALS(fkernelwt[i], pfref[i], 1.0e-12);
   }

   // buildkernels must reproduce gkernel, the kernel mean force and its accumulators
   std::fill(gkernel.begin(), gkernel.end(), -123.0);
   for (int i = 1; i <= nlmda; ++i) {
      fkernelmean[i] = -123.0;
      fkernelsum[i] = -123.0;
      fkernelwt[i] = -123.0;
   }
   buildKernels();
   for (int j = 1; j <= nflmda; ++j) {
      for (int i = 1; i <= nlmda; ++i) {
         CAPTURE(i, j);
         COMPARE_REALS(GK(i, j), gref[gidx(i, j)], 1.0e-12);
      }
   }
   for (int i = 1; i <= nlmda; ++i) {
      CAPTURE(i);
      COMPARE_REALS(fkernelmean[i], fref[i], 1.0e-12);
      COMPARE_REALS(fkernelsum[i], fsumref[i], 1.0e-12);
      COMPARE_REALS(fkernelwt[i], pfref[i], 1.0e-12);
   }

   // incremental updates one history at a time must match a full rebuild
   resetost(9, 9, 8);
   height = 2.0 * M_PI * wlmda * wflmda;
   for (int ihist = 1; ihist <= nhist; ++ihist) {
      nlmdahist = ihist;
      if (ihist == 1)
         sethist(ihist, 0.00, 0.0, 0.7 * height, wlmda, wflmda);
      else if (ihist == 2)
         sethist(ihist, 0.25, -1.0, 1.1 * height, wlmda, wflmda);
      else if (ihist == 3)
         sethist(ihist, 0.50, 0.0, 1.6 * height, wlmda, wflmda);
      else if (ihist == 4)
         sethist(ihist, 0.50, 0.0, 0.4 * height, wlmda, wflmda);
      else if (ihist == 5) {
         sethist(ihist, 0.75, 1.0, 2.3 * height, wlmda, wflmda);
         ostwlhist[ihist] = 2.0 * wlmda;
         ostwfhist[ihist] = 2.0 * wflmda;
      } else
         sethist(ihist, 1.00, 0.0, 0.9 * height, wlmda, wflmda);
      buildOstIndex();
      addKernelHist(nlmdahist, true);
   }
   for (int j = 1; j <= nflmda; ++j) {
      for (int i = 1; i <= nlmda; ++i) {
         CAPTURE(i, j);
         COMPARE_REALS(GK(i, j), gref[gidx(i, j)], 1.0e-12);
      }
   }
   for (int i = 1; i <= nlmda; ++i) {
      CAPTURE(i);
      COMPARE_REALS(fkernelmean[i], fref[i], 1.0e-12);
      COMPARE_REALS(fkernelsum[i], fsumref[i], 1.0e-12);
      COMPARE_REALS(fkernelwt[i], pfref[i], 1.0e-12);
   }
}

TEST_CASE("EOST-depcriteria", "[ff][eost][L2]")
{
   TestLmdaFlagGuard guard;

   // with the gate off every interval is accepted
   use_lmdacv = false;
   lmdacvstd = 0.0;
   lmdacvrat = 0.0;
   REQUIRE(depcriteria(0.0, 1.0e6));

   // the tolerance is lmdacvstd plus lmdacvrat times the average
   use_lmdacv = true;
   lmdacvstd = 10.0;
   lmdacvrat = 0.2;

   REQUIRE(depcriteria(0.0, 9.9));
   REQUIRE_FALSE(depcriteria(0.0, 10.0));
   REQUIRE(depcriteria(50.0, 19.9));
   REQUIRE_FALSE(depcriteria(50.0, 20.0));
   REQUIRE(depcriteria(-50.0, 19.9));
   REQUIRE_FALSE(depcriteria(-50.0, 20.0));

   // a vanishing tolerance rejects every interval
   lmdacvstd = 0.0;
   lmdacvrat = 0.0;
   REQUIRE_FALSE(depcriteria(1.0, 0.0));
}

TEST_CASE("EOST-eginterpolate", "[ff][eost][L2]")
{
   TestLmdaFlagGuard guard;
   bath::kelvin = 300.0;
   double egbias0, dgdl0, dgdfl0;
   double egbias1, dgdl1, dgdfl1;
   double height, sigl, sigf;

   // grid-point interpolation reproduces the analytic gaussian sum to roundoff
   resetost(9, 9, 4);
   sigl = 2.0 * wlmda;
   sigf = 2.0 * wflmda;
   height = 2.0 * M_PI * sigl * sigf;
   oststdev = 4.0;
   nlmdahist = 3;
   sethist(1, 0.25, -1.0, 1.1 * height, sigl, sigf);
   sethist(2, 0.50, 0.0, 1.6 * height, sigl, sigf);
   sethist(3, 0.75, 1.0, 2.3 * height, sigl, sigf);
   buildOstIndex();
   buildKernels();
   lambda = 0.50;
   dedl = 0.0;
   ostinterpol = false;
   egkernel(egbias0, dgdl0, dgdfl0);
   egkernelInterpolate(egbias1, dgdl1, dgdfl1);
   COMPARE_REALS(egbias1, egbias0, 1.0e-12);
   COMPARE_REALS(dgdl1, dgdl0, 1.0e-12);
   COMPARE_REALS(dgdfl1, dgdfl0, 1.0e-12);

   // off-grid interpolation is approximate; wide gaussians keep errors small
   resetost(17, 17, 4);
   sigl = 4.0 * wlmda;
   sigf = 4.0 * wflmda;
   height = 2.0 * M_PI * sigl * sigf;
   oststdev = 4.0;
   nlmdahist = 3;
   sethist(1, 0.25, -2.0, 0.8 * height, sigl, sigf);
   sethist(2, 0.50, 0.0, 1.2 * height, sigl, sigf);
   sethist(3, 0.75, 2.0, 1.6 * height, sigl, sigf);
   buildOstIndex();
   buildKernels();
   lambda = 0.53125;
   dedl = 0.25;
   ostinterpol = false;
   egkernel(egbias0, dgdl0, dgdfl0);
   egkernelInterpolate(egbias1, dgdl1, dgdfl1);
   COMPARE_REALS(egbias1, egbias0, 1.0e-3);
   COMPARE_REALS(dgdl1, dgdl0, 2.0e-2);
   COMPARE_REALS(dgdfl1, dgdfl0, 2.0e-2);

   // the separate g and f kernel builds keep the same derivatives, so the
   // interpolated bias matches that of the fused build
   std::fill(gfkernel.begin(), gfkernel.end(), -123.0);
   std::fill(glkernel.begin(), glkernel.end(), -123.0);
   std::fill(glfkernel.begin(), glfkernel.end(), -123.0);
   buildGkernel();
   buildFkernel();
   double egbias2, dgdl2, dgdfl2;
   egkernelInterpolate(egbias2, dgdl2, dgdfl2);
   COMPARE_REALS(egbias2, egbias1, 1.0e-12);
   COMPARE_REALS(dgdl2, dgdl1, 1.0e-12);
   COMPARE_REALS(dgdfl2, dgdfl1, 1.0e-12);
}

TEST_CASE("EOST-efkernel", "[ff][eost][L2]")
{
   TestLmdaFlagGuard guard;
   double eostlmda, dfdl, expected;

   // use lmdafmean(lambda)=lambda and integrate to lambda=0.375
   resetost(5, 5, 1);
   for (int i = 1; i <= nlmda; ++i)
      lmdafmean[i] = (double)(i - 1) * wlmda;
   lambda = 0.375;
   efreeLmda(lambda, eostlmda, dfdl);
   expected = 0.5 * lambda * lambda;
   COMPARE_REALS(eostlmda, expected, 1.0e-12);
   COMPARE_REALS(dfdl, lambda, 1.0e-12);

   // use lmdafmean(lambda)=1+lambda so endpoint mean forces are nonzero
   resetost(5, 5, 1);
   for (int i = 1; i <= nlmda; ++i)
      lmdafmean[i] = 1.0 + (double)(i - 1) * wlmda;

   lambda = 0.0;
   efreeLmda(lambda, eostlmda, dfdl);
   COMPARE_REALS(eostlmda, 0.0, 1.0e-12);
   COMPARE_REALS(dfdl, 1.0, 1.0e-12);
   lambda = -0.25;
   efreeLmda(lambda, eostlmda, dfdl);
   COMPARE_REALS(eostlmda, 0.0, 1.0e-12);
   COMPARE_REALS(dfdl, 1.0, 1.0e-12);

   lambda = 1.0;
   efreeLmda(lambda, eostlmda, dfdl);
   COMPARE_REALS(eostlmda, 1.5, 1.0e-12);
   COMPARE_REALS(dfdl, 2.0, 1.0e-12);
   lambda = 1.25;
   efreeLmda(lambda, eostlmda, dfdl);
   COMPARE_REALS(eostlmda, 1.5, 1.0e-12);
   COMPARE_REALS(dfdl, 2.0, 1.0e-12);

   COMPARE_REALS(efreeTot(), 1.5, 1.0e-12);

   for (int i = 1; i <= nlmda; ++i)
      lmdafmean[i] = 2.5;
   COMPARE_REALS(efreeTot(), 2.5, 1.0e-12);

   for (int i = 1; i <= nlmda; ++i)
      lmdafmean[i] = 0.0;
   COMPARE_REALS(efreeTot(), 0.0, 1.0e-12);
}

TEST_CASE("EOST-fill", "[ff][eost][L2]")
{
   // The OST bias takes its f term from the mean force with the rows lacking g
   // kernel support filled, while the free energy estimate keeps the sampled
   // rows only; the rows a gaussian reaches count as sampled, with the same row
   // weights from both kernel build paths (test_eost.f:test_eost_fill).
   TestLmdaFlagGuard guard;
   bath::kelvin = 300.0;

   // give data and a mean force to the two top rows only, with no gaussian at
   // the current point so the g term is zero
   resetost(5, 5, 4);
   use_ost = true;
   testSetLmdaBin(4, -20.0);
   testSetLmdaBin(5, -40.0);
   dedl = 0.0;

   // the f term holds a mean force of -20 below lambda 0.75 with a reach that
   // fills every row
   use_lmdafill = true;
   lmdafillr = 1.0;
   lambda = 1.0;
   esum = 0.0;
   eostBias(calc::energy);
   COMPARE_REALS(bgbias - bostlmda, 22.5, 1.0e-12);
   COMPARE_REALS(esum, 22.5, 1.0e-12);
   REQUIRE(lmdadfdl == -40.0);
   lambda = 0.3;
   eostBias(calc::energy);
   COMPARE_REALS(bgbias - bostlmda, 6.0, 1.0e-12);
   REQUIRE(lmdadfdl == -20.0);

   // the estimate keeps zero mean force in the unsupported rows
   COMPARE_REALS(efreeTot(), -10.0, 1.0e-12);
   REQUIRE(lmdafmean[1] == 0.0);

   // a reach of one row fills only the row below lambda 0.75
   lmdafillr = 0.25;
   eostBias(calc::energy);
   COMPARE_REALS(bgbias - bostlmda, 0.1, 1.0e-12);
   COMPARE_REALS(lmdadfdl, -4.0, 1.0e-12);

   // without the fill the f term is the sampled free energy
   use_lmdafill = false;
   eostBias(calc::energy);
   REQUIRE(bgbias - bostlmda == 0.0);
   REQUIRE(lmdadfdl == 0.0);

   // a gaussian at lambda 1 reaches only the two top rows
   resetost(5, 5, 4);
   use_ost = true;
   nlmdahist = 1;
   sethist(1, 1.0, 0.0, 1.0, 0.3, 1.0);
   buildOstIndex();
   buildKernels();
   for (int i = 1; i <= nlmda; ++i) {
      CAPTURE(i);
      REQUIRE(lmdaSampled(i) == (i >= 4));
   }
   REQUIRE(fkernelmean[3] == 0.0);

   // the g kernel and f kernel path sets the same row weights
   std::vector<double> wtref(nlmda + 1, 0.0);
   for (int i = 1; i <= nlmda; ++i) {
      wtref[i] = fkernelwt[i];
      fkernelwt[i] = -123.0;
   }
   buildGkernel();
   buildFkernel();
   for (int i = 1; i <= nlmda; ++i) {
      CAPTURE(i);
      COMPARE_REALS(fkernelwt[i], wtref[i], 1.0e-12);
      REQUIRE(lmdaSampled(i) == (i >= 4));
   }

   // a gaussian of zero height, as a fully tempered deposit gives, leaves
   // every row without data
   resetost(5, 5, 4);
   use_ost = true;
   nlmdahist = 1;
   sethist(1, 1.0, 0.0, 0.0, 0.3, 1.0);
   buildOstIndex();
   buildKernels();
   for (int i = 1; i <= nlmda; ++i) {
      CAPTURE(i);
      REQUIRE_FALSE(lmdaSampled(i));
      REQUIRE(fkernelsum[i] == 0.0);
      REQUIRE(fkernelmean[i] == 0.0);
   }

   // beside a gaussian of positive height, one of zero height that reaches
   // other cells of the same rows adds no weight, so both kernel build paths
   // agree on the rows
   nlmdahist = 2;
   sethist(1, 1.0, 0.0, 1.0, 0.3, 1.0);
   sethist(2, 1.0, 1.0, 0.0, 0.3, 1.0);
   buildOstIndex();
   buildKernels();
   std::vector<double> sumref(nlmda + 1, 0.0);
   for (int i = 1; i <= nlmda; ++i) {
      wtref[i] = fkernelwt[i];
      sumref[i] = fkernelsum[i];
   }
   buildGkernel();
   buildFkernel();
   for (int i = 1; i <= nlmda; ++i) {
      CAPTURE(i);
      COMPARE_REALS(fkernelwt[i], wtref[i], 1.0e-12);
      COMPARE_REALS(fkernelsum[i], sumref[i], 1.0e-12);
      REQUIRE(lmdaSampled(i) == (i >= 4));
   }
}

TEST_CASE("EOST-drop", "[ff][eost][L2]")
{
   // the g bias at each saved gaussian is kept for LAMBDA-BIASDROP, the kept
   // mean force equals the sample mean force when nothing is dropped and
   // otherwise weights the kept samples by exp(g/RT), and the bias reads it
   // while the free energy estimates keep every sample
   // (test_eost.f:test_eost_drop).
   TestLmdaFlagGuard guard;
   const double lmdas[8] = {0.5, 0.5, 0.25, 0.5, 0.25, 0.75, 0.5, 0.25};
   const double fs[8] = {0.5, 1.0, -0.5, 0.2, 1.5, -1.0, 0.8, -1.2};

   // save eight overlapping gaussians at steps 10 to 80 and build the kernels
   // and the sample mean force from them
   bath::kelvin = 300.0;
   resetost(5, 5, 10);
   use_ost = true;
   ostsampmean = true;
   oststdev = 4.0;
   nlmdahist = 8;
   for (int i = 1; i <= nlmdahist; ++i) {
      sethist(i, lmdas[i - 1], fs[i - 1], 2.0, 0.3, 1.0);
      lmdaihist[i] = 10 * i;
   }
   buildOstIndex();
   buildGkernel();
   buildFkernel();

   // each sample keeps the bias of the gaussians saved before it
   REQUIRE(ostghist[1] == 0.0);
   for (int i = 1; i <= nlmdahist; ++i) {
      CAPTURE(i);
      REQUIRE(ostghist[i] == ostGDep(i));
   }
   REQUIRE(ostghist[8] > 0.0);

   // a cutoff before the first sample keeps every sample, and the kept mean
   // force is then the sample mean force exactly
   const double dgsave = deltagsample;
   use_lmdadrop = true;
   lmdadropf = 0.05;
   lmdaDropUpd(true);
   REQUIRE(nlmdadrop == 0);
   for (int i = 1; i <= nlmda; ++i) {
      CAPTURE(i);
      REQUIRE(lmdabmean[i] == fsamplemean[i]);
      REQUIRE(lmdabwt[i] == fsamplewt[i]);
   }

   // dropping half the run keeps the samples after step 40, which are
   // weighted by the bias saved for each of them
   lmdadropf = 0.5;
   lmdaDropUpd(true);
   REQUIRE(nlmdadrop == 4);
   const double rt = units::gasconst * bath::kelvin;
   const double w5 = std::exp(ostghist[5] / rt);
   const double w8 = std::exp(ostghist[8] / rt);
   const double f2 = (w5 * fs[4] + w8 * fs[7]) / (w5 + w8);
   COMPARE_REALS(lmdabmean[2], f2, 1.0e-10);
   COMPARE_REALS(lmdabmean[3], fs[6], 1.0e-12);
   COMPARE_REALS(lmdabmean[4], fs[5], 1.0e-12);
   REQUIRE(lmdabwt[1] == 0.0);

   // keeping the four most recent samples alone leaves out the same samples, so
   // it gives the same kept mean force exactly
   const std::vector<double> fdrop = lmdabmean, wdrop = lmdabwt;
   use_lmdadrop = false;
   use_lmdakeep = true;
   lmdakeepn = 4;
   lmdaDropUpd(true);
   REQUIRE(nlmdadrop == 4);
   REQUIRE(lmdabmean == fdrop);
   REQUIRE(lmdabwt == wdrop);
   use_lmdakeep = false;
   use_lmdadrop = true;

   // the bias reads the kept mean force, while the sample estimate keeps every
   // sample
   use_lmdafill = false;
   double eb, db, ep, dp;
   efreeBias(0.6, eb, db);
   efreeProf(0.6, lmdabmean, ep, dp);
   REQUIRE(eb == ep);
   REQUIRE(db == dp);
   REQUIRE(deltagsample == dgsave);
   use_lmdadrop = false;
   efreeBias(0.6, eb, db);
   efreeProf(0.6, lmdafmean, ep, dp);
   REQUIRE(eb == ep);
   REQUIRE(db == dp);
}

namespace {
// ostDropAdd -- saves history entry ihist at step 10*ihist with the given
// lambda, dU/dlambda and deposit bias, then updates the samples the bias keeps
// as a deposit does (test_eost.f:eostdropadd).
void ostDropAdd(int ihist, double lmda, double dudl, double g)
{
   lmdaihist[ihist] = 10 * ihist;
   lmdalhist[ihist] = lmda;
   lmdafhist[ihist] = dudl;
   ostghist[ihist] = g;
   nlmdahist = ihist;
   lmdaDropUpd(false);
}

// ostDropCheck -- whether the linked entries of every lambda bin are exactly its
// kept entries in the order they were saved, linked both ways, and the kept mean
// force and weights match a rebuild over the kept entries
// (test_eost.f:eostdropcheck).
bool ostDropCheck()
{
   // each bin lists only kept entries of that bin in saved order, and the lists
   // together hold every kept entry
   bool ok = true;
   int nseen = 0;
   for (int b = 1; b <= nlmda; ++b) {
      int last = 0;
      for (int i = lmdabfirst[b]; i != 0; i = lmdabnext[i]) {
         // a broken link could cycle, so stop at the first one
         if (i <= nlmdadrop or i > nlmdahist or i <= last)
            return false;
         if (lmdaBin(lmdalhist[i]) != b or lmdabprev[i] != last)
            ok = false;
         last = i;
         ++nseen;
      }
      if (lmdablast[b] != last)
         ok = false;
   }
   if (nseen != nlmdahist - nlmdadrop)
      ok = false;

   // rebuild the kept mean force
   std::vector<double> rs(nlmda + 1, 0.0), rw(nlmda + 1, 0.0), rg(nlmda + 1, 0.0), rm(nlmda + 1, 0.0);
   for (int j = nlmdadrop + 1; j <= nlmdahist; ++j)
      addBinSample(lmdaBin(lmdalhist[j]), lmdafhist[j], ostghist[j], true, rs, rw, rg, rm);

   // the weights of a bin are kept relative to its largest kept g, and are
   // compared at the reference of the rebuild
   const double rt = units::gasconst * bath::kelvin;
   for (int b = 1; b <= nlmda; ++b) {
      const double wt = lmdabwt[b] * std::exp((lmdabgmax[b] - rg[b]) / rt);
      // written so that a NaN fails
      if (not(std::fabs(lmdabmean[b] - rm[b]) <= 1.0e-10 * std::max(1.0, std::fabs(rm[b]))))
         ok = false;
      if (not(std::fabs(wt - rw[b]) <= 1.0e-10 * std::max(1.0, std::fabs(rw[b]))))
         ok = false;
   }
   return ok;
}
}

TEST_CASE("EOST-dropupd", "[ff][eost][L2]")
{
   // the samples the OST bias keeps are updated one at a time to match the
   // cutoff exactly, the removal of the sample holding the largest g of a bin,
   // alone or as g falls along the bin, loses no precision, and a long history
   // under both limits stays equal to a full rebuild
   // (test_eost.f:test_eost_dropupd).
   TestLmdaFlagGuard guard;
   bath::kelvin = 300.0;

   // three samples, the first two in the bin at lambda 0.5 with the first one
   // 30 kcal/mol higher in g, keeping only two samples
   resetost(5, 5, 10);
   use_ost = true;
   use_lmdakeep = true;
   lmdakeepn = 2;
   clearLmdaBias();
   ostDropAdd(1, 0.5, 10.0, 30.0);
   ostDropAdd(2, 0.5, 20.0, 0.0);
   ostDropAdd(3, 0.25, 30.0, 0.0);

   // after the first sample is removed, the total of its bin is that of the kept
   // sample alone, with its reference g and weight one
   REQUIRE(nlmdadrop == 1);
   COMPARE_REALS(lmdabmean[3], 20.0, 1.0e-12);
   COMPARE_REALS(lmdabwt[3], 1.0, 1.0e-12);
   REQUIRE(lmdabgmax[3] == 0.0);
   REQUIRE(ostDropCheck());

   // a bin whose deposit bias falls by 6 kcal/mol with each sample loses its
   // largest g at every removal, and stays equal to a rebuild of the two samples
   // it keeps after every deposit
   resetost(5, 5, 10);
   use_ost = true;
   use_lmdakeep = true;
   lmdakeepn = 2;
   clearLmdaBias();
   for (int i = 1; i <= 6; ++i) {
      CAPTURE(i);
      ostDropAdd(i, 0.5, (double)i, -6.0 * (double)(i - 1));
      REQUIRE(ostDropCheck());
   }
   REQUIRE(nlmdadrop == 4);
   REQUIRE(lmdabgmax[3] == -24.0);

   // a long history under both limits leaves out exactly the samples either
   // limit drops, and stays equal to a full rebuild
   resetost(5, 5, 3000);
   use_ost = true;
   use_lmdadrop = true;
   lmdadropf = 0.5;
   use_lmdakeep = true;
   lmdakeepn = 300;
   clearLmdaBias();
   for (int i = 1; i <= 3000; ++i) {
      CAPTURE(i);
      const int k = (7 * i + i / 3) % 5;
      ostDropAdd(i, 0.25 * (double)k, (double)((13 * i) % 29) - 14.0,
         0.3 * (double)((17 * i) % 11) + (i % 97 == 0 ? 20.0 : 0.0));
      REQUIRE(nlmdadrop == std::max(std::min(i / 2, i - 1), i - 300));
      REQUIRE(ostDropCheck());
   }

   // a full update of the long history keeps the same samples, and matches the
   // rebuild too
   lmdaDropUpd(true);
   REQUIRE(nlmdadrop == 2700);
   REQUIRE(ostDropCheck());
}

TEST_CASE("EOST-meta", "[ff][eost][L2]")
{
   TestLmdaFlagGuard guard;
   double vbias, dvdl, pref, expected;

   // one normalized 1D gaussian centered at lambda=0.5
   resetost(5, 5, 1);
   resetmeta(2);
   nmetahist = 1;
   metalhist[1] = 0.5;
   metahhist[1] = 2.0;
   metawhist[1] = 0.25;
   pref = metahhist[1] / (metawhist[1] * std::sqrt(2.0 * M_PI));

   // a cutoff of many widths keeps every image term
   oststdev = 100.0;
   maxwlhist = metawhist[1];
   buildMetaIndex();

   // the three reflecting images sit at lambda = 0.5, -0.5 and 1.5; sig2 = 0.0625.
   // at the center the two images are equidistant, so they cancel in dvdl.
   eMetaBias(0.5, vbias, dvdl);
   expected = pref * (1.0 + 2.0 * std::exp(-8.0));
   COMPARE_REALS(vbias, expected, 1.0e-12);
   COMPARE_REALS(dvdl, 0.0, 1.0e-12);

   // off center the image offsets are 0.25, 1.25 and -0.75
   eMetaBias(0.75, vbias, dvdl);
   double b1 = pref * std::exp(-0.5);
   double b2 = pref * std::exp(-12.5);
   double b3 = pref * std::exp(-4.5);
   COMPARE_REALS(vbias, b1 + b2 + b3, 1.0e-12);
   COMPARE_REALS(dvdl, -(0.25 * b1 + 1.25 * b2 - 0.75 * b3) / 0.0625, 1.0e-12);

   // symmetric gaussian has zero endpoint free energy difference, read from
   // the end points of the bias grid
   addMetaGrid(1);
   COMPARE_REALS(vmetagrid[1], pref * (2.0 * std::exp(-2.0) + std::exp(-18.0)), 1.0e-12);
   COMPARE_REALS(metaDeltaG(), 0.0, 1.0e-12);

   // a four width cutoff drops the image five widths away
   oststdev = 4.0;
   eMetaBias(0.75, vbias, dvdl);
   expected = pref * (std::exp(-0.5) + std::exp(-4.5));
   COMPARE_REALS(vbias, expected, 1.0e-12);
   expected = -16.0 * pref * (0.25 * std::exp(-0.5) - 0.75 * std::exp(-4.5));
   COMPARE_REALS(dvdl, expected, 1.0e-12);

   // resizing preserves old history and zeros new slots
   nmetahist = 2;
   metalhist[2] = 0.25;
   metahhist[2] = 3.0;
   metawhist[2] = 0.125;
   metaihist[2] = 42;
   resizeMeta();
   COMPARE_INTS(sizemetahist, 4);
   COMPARE_REALS(metalhist[2], 0.25, 1.0e-12);
   COMPARE_REALS(metalhist[3], 0.0, 1.0e-12);
   COMPARE_INTS(metaihist[2], 42);
   COMPARE_INTS(metaihist[3], 0);
   COMPARE_INTS((int)metanext.size(), sizemetahist + 1); // the bin links grow too
}

TEST_CASE("EOST-metadyn", "[ff][eost][L2]")
{
   // drive elmdaDyn across two intervals and check the deposited gaussian,
   // and that metadynamics ignores the convergence gate and moves lambda on
   // every step.
   TestLmdaFlagGuard guard;
   resetost(5, 5, 1);
   use_meta = true;
   resetmeta(2);
   lmdaintv = 4;
   lmdanpa = 1;
   lmdanpb = 1;
   lmdanpc = 2;
   hbias = 2.0;
   wlmda = 0.25;
   wlhist = 0.3;
   maxwlhist = wlhist;
   dedl = 0.0;
   lmdadt = 0.0; // no-op lmdaLangevin, so the sampled lambda values stay controlled

   // sampled lambda per step (lam is indexed by istep, not by buffer slot);
   // elmdaDyn averages the fixed-lambda slice, indices
   // lmdanpa+lmdanpb..lmdaintv-1 = 2..3, holding the last two samples.
   double lam[5] = {0.0, 0.1, 0.2, 0.4, 0.6};
   for (int istep = 1; istep <= lmdaintv; ++istep) {
      lambda = lam[istep];
      elmdaDyn();
      if (istep < lmdaintv)
         COMPARE_INTS(nmetahist, 0); // no deposit before the interval boundary
   }

   double avgref = (lam[3] + lam[4]) / (double)lmdanpc; // 0.5
   COMPARE_INTS(nmetahist, 1);
   COMPARE_REALS(metalhist[1], avgref, 1.0e-12);
   COMPARE_REALS(metahhist[1], hbias, 1.0e-12);
   COMPARE_REALS(metawhist[1], wlhist, 1.0e-12);
   COMPARE_INTS(metaihist[1], lmdaintv); // step stamp at the deposit boundary

   // meta ignores the convergence gate and moves a deterministic frictionless
   // lambda particle on every step of the interval
   use_lmdacv = true;
   lmdacvstd = 1.0;
   lmdacvrat = 0.0;
   lmdadt = 0.1;
   lmdamass = 1.0;
   lmdafric = 0.0;
   lmdatheta = 0.25 * M_PI;
   lmdavtheta = 0.0;
   bdgdl = 0.0;
   double lmv[5] = {0.0};
   for (int istep = lmdaintv + 1; istep <= 2 * lmdaintv; ++istep) {
      dedl = 1.0;
      if (istep % 2 == 0)
         dedl = 11.0;
      elmdaDyn();
      lmv[istep - lmdaintv] = lambda;
   }
   COMPARE_INTS(nmetahist, 2); // a noisy interval still deposits
   for (int k = 2; k <= lmdaintv; ++k) {
      CAPTURE(k);
      REQUIRE(lmv[k] != lmv[k - 1]);
   }
   use_lmdacv = false;

   // a one-step interval centers each gaussian on the lambda of its own step,
   // rather than on an empty average
   resetost(5, 5, 1);
   use_meta = true;
   resetmeta(2);
   lmdaintv = 1;
   setLmdaPhase();
   hbias = 2.0;
   wlmda = 0.25;
   wlhist = 0.3;
   maxwlhist = wlhist;
   dedl = 0.0;
   lmdadt = 0.0;
   for (int istep = 1; istep <= 2; ++istep) {
      lambda = lam[istep + 1];
      elmdaDyn();
      COMPARE_INTS(nmetahist, istep);
      COMPARE_REALS(metalhist[istep], lam[istep + 1], 1.0e-12);
   }
}

TEST_CASE("EOST-gkernelmax", "[ff][eost][L2]")
{
   TestLmdaFlagGuard guard;
   // gkernelmax must hold max_j gkernel(i,j) for every lambda bin, however the
   // kernel was filled, and ostVminimax must be the minimum of it over lambda.
   bath::kelvin = 300.0;
   resetost(5, 5, 4);

   nlmdahist = 2;
   sethist(1, 0.25, 0.0, 1.0, 0.25, 1.0);
   sethist(2, 0.75, 1.0, 2.0, 0.25, 1.0);
   buildOstIndex();
   buildKernels();

   double vmin = 1.0e30;
   for (int i = 1; i <= nlmda; ++i) {
      CAPTURE(i);
      COMPARE_REALS(gkernelmax[i], brutegkmax(i), 1.0e-12);
      vmin = std::min(vmin, brutegkmax(i));
   }
   COMPARE_REALS(ostVminimax(), vmin, 1.0e-12);
   REQUIRE(vmin > 0.0); // the two sources reach every lambda bin

   // the incremental update through addKernelHist must stay exact
   nlmdahist = 3;
   sethist(3, 0.5, -1.0, 1.5, 0.25, 1.0);
   buildOstIndex();
   addKernelHist(nlmdahist, true);
   for (int i = 1; i <= nlmda; ++i) {
      CAPTURE(i);
      COMPARE_REALS(gkernelmax[i], brutegkmax(i), 1.0e-12);
   }

   // buildGkernel rebuilds through the same cell update without the f kernel
   // sums (dofkern false); it must reproduce both the kernel and the running
   // max
   std::vector<double> gsave = gkernel;
   buildGkernel();
   for (size_t k = 0; k < gsave.size(); ++k) {
      CAPTURE(k);
      COMPARE_REALS(gkernel[k], gsave[k], 1.0e-12);
   }
   for (int i = 1; i <= nlmda; ++i) {
      CAPTURE(i);
      COMPARE_REALS(gkernelmax[i], brutegkmax(i), 1.0e-12);
   }
}

TEST_CASE("EOST-tempering", "[ff][eost][L2]")
{
   TestLmdaFlagGuard guard;
   bath::kelvin = 300.0;
   resetost(5, 5, 1);
   hbias = 1.0e-5;
   double rt = units::gasconst * bath::kelvin;

   // disabled: the height is hbias no matter how filled or uneven the path is
   use_ostgtemp = false;
   use_ostltemp = false;
   ostgthresh = 1.0;
   ostgtempgamma = 1.0;
   ostlthresh = 1.0;
   ostltempgamma = 1.0;
   COMPARE_REALS(temperedHeight(0.0, 0.0), hbias, 1.0e-18);
   COMPARE_REALS(temperedHeight(50.0, 50.0), hbias, 1.0e-18);
   COMPARE_REALS(temperedHeight(50.0, 500.0), hbias, 1.0e-18);

   // both enabled, at or below both thresholds: still exactly hbias
   use_ostgtemp = true;
   use_ostltemp = true;
   COMPARE_REALS(temperedHeight(0.0, 0.0), hbias, 1.0e-18);
   COMPARE_REALS(temperedHeight(1.0, 1.0), hbias, 1.0e-18);
   COMPARE_REALS(temperedHeight(1.0, 2.0), hbias, 1.0e-18);
   COMPARE_REALS(temperedHeight(0.5, 1.5), hbias, 1.0e-18);

   // the global factor alone decays with the path bias level and ignores how
   // far the deposit bin is ahead of that level
   use_ostltemp = false;
   double vstar[4] = {1.5, 2.0, 3.0, 5.0};
   double prev = hbias;
   for (int k = 0; k < 4; ++k) {
      CAPTURE(vstar[k]);
      double h = temperedHeight(vstar[k], vstar[k]);
      COMPARE_REALS(h, hbias * std::exp(-(vstar[k] - 1.0) / rt), 1.0e-18);
      COMPARE_REALS(temperedHeight(vstar[k], vstar[k] + 50.0), h, 1.0e-18);
      REQUIRE(h < prev);
      prev = h;
   }

   // a larger global gamma decays more slowly at the same level
   ostgtempgamma = 1.0;
   double h1 = temperedHeight(3.0, 3.0);
   ostgtempgamma = 2.0;
   double h2 = temperedHeight(3.0, 3.0);
   REQUIRE(h2 > h1);
   COMPARE_REALS(h2, hbias * std::exp(-2.0 / (2.0 * rt)), 1.0e-18);

   // the local factor alone depends only on the excess of the deposit bin over
   // the path bias level
   use_ostgtemp = false;
   use_ostltemp = true;
   ostgtempgamma = 1.0;
   double delta[5] = {0.0, 1.0, 1.5, 3.0, 5.0};
   prev = hbias;
   for (int k = 0; k < 5; ++k) {
      CAPTURE(delta[k]);
      double h = temperedHeight(50.0, 50.0 + delta[k]);
      COMPARE_REALS(h, hbias * std::exp(-std::max(0.0, delta[k] - 1.0) / rt), 1.0e-18);
      COMPARE_REALS(temperedHeight(0.0, delta[k]), h, 1.0e-18);
      REQUIRE(h <= prev);
      prev = h;
   }
   COMPARE_REALS(temperedHeight(50.0, 50.0), hbias, 1.0e-18);

   // both factors multiply, so with equal settings the path bias level cancels
   // and only the deposit bin bias level remains
   use_ostgtemp = true;
   use_ostltemp = true;
   ostgthresh = 1.0;
   ostlthresh = 1.0;
   ostgtempgamma = 2.0;
   ostltempgamma = 2.0;
   double h = temperedHeight(3.0, 6.0);
   double hg = std::exp(-2.0 / (2.0 * rt));
   double hl = std::exp(-2.0 / (2.0 * rt));
   COMPARE_REALS(h, hbias * hg * hl, 1.0e-18);
   COMPARE_REALS(h, hbias * std::exp((2.0 - 6.0) / (2.0 * rt)), 1.0e-18);
   ostltempgamma = 0.5;
   hl = std::exp(-2.0 / (0.5 * rt));
   COMPARE_REALS(temperedHeight(3.0, 6.0), hbias * hg * hl, 1.0e-18);

   // over a sweep of levels the height stays positive, never exceeds the full
   // height, and never grows with either level
   double vgrid[6] = {0.0, 0.5, 1.0, 2.0, 5.0, 20.0};
   double dgrid[6] = {0.0, 0.5, 1.0, 2.0, 5.0, 20.0};
   double gpair[3][2] = {{1.0, 1.0}, {2.0, 0.5}, {0.5, 2.0}};
   double hgrid[6][6];
   for (int p = 0; p < 3; ++p) {
      ostgtempgamma = gpair[p][0];
      ostltempgamma = gpair[p][1];
      for (int i = 0; i < 6; ++i) {
         for (int j = 0; j < 6; ++j) {
            CAPTURE(p, i, j);
            double hij = temperedHeight(vgrid[i], vgrid[i] + dgrid[j]);
            hgrid[i][j] = hij;
            REQUIRE(hij > 0.0);
            REQUIRE(hij <= hbias);
            if (i > 0) {
               REQUIRE(hij <= hgrid[i - 1][j]);
            }
            if (j > 0) {
               REQUIRE(hij <= hgrid[i][j - 1]);
            }
         }
      }
   }

   // a non-positive gamma disables its factor rather than dividing by zero
   ostgtempgamma = 0.0;
   ostltempgamma = 0.0;
   COMPARE_REALS(temperedHeight(50.0, 500.0), hbias, 1.0e-18);
   ostgtempgamma = -1.0;
   ostltempgamma = -1.0;
   COMPARE_REALS(temperedHeight(50.0, 500.0), hbias, 1.0e-18);
}

TEST_CASE("EOST-ostphase", "[ff][eost][L2]")
{
   // setLmdaPhase divides the deposit interval into propagation, equilibration
   // and averaging phases; the clamps keep a propagation step and enough
   // samples to average without ever losing a sample from the interval.
   TestLmdaFlagGuard guard;
   use_lmdahold = true;

   // the requested ratios divide the interval by truncation
   lmdaintv = 10;
   lmdaparatio = 0.3;
   lmdapbratio = 0.3;
   setLmdaPhase();
   COMPARE_INTS(lmdanpa, 3);
   COMPARE_INTS(lmdanpb, 3);
   COMPARE_INTS(lmdanpc, 4);
   COMPARE_INTS(lmdanpa + lmdanpb + lmdanpc, lmdaintv);

   // a zero propagation ratio still keeps one propagation step
   lmdaintv = 10;
   lmdaparatio = 0.0;
   lmdapbratio = 0.3;
   setLmdaPhase();
   COMPARE_INTS(lmdanpa, 1);
   COMPARE_INTS(lmdanpa + lmdanpb + lmdanpc, lmdaintv);

   // a crowded interval gives back samples to the averaging phase, taking
   // them from the equilibration phase first
   lmdaintv = 10;
   lmdaparatio = 0.4;
   lmdapbratio = 0.5;
   setLmdaPhase();
   COMPARE_INTS(lmdanpc, 2);
   COMPARE_INTS(lmdanpa, 4);
   COMPARE_INTS(lmdanpb, 4);
   COMPARE_INTS(lmdanpa + lmdanpb + lmdanpc, lmdaintv);

   // the shortest usable interval still holds all three phases
   lmdaintv = 3;
   lmdaparatio = 0.4;
   lmdapbratio = 0.4;
   setLmdaPhase();
   COMPARE_INTS(lmdanpa, 1);
   COMPARE_INTS(lmdanpc, 2);
   COMPARE_INTS(lmdanpa + lmdanpb + lmdanpc, lmdaintv);

   // a moving ABF or OST interval propagates and averages every step, whatever
   // the ratios, down to a single step
   use_lmdahold = false;
   use_meta = false;
   use_ost = false;
   use_abf = true;
   lmdaintv = 10;
   lmdaparatio = 0.3;
   lmdapbratio = 0.3;
   setLmdaPhase();
   COMPARE_INTS(lmdanpa, 10);
   COMPARE_INTS(lmdanpb, 0);
   COMPARE_INTS(lmdanpc, 10);
   lmdaintv = 1;
   setLmdaPhase();
   COMPARE_INTS(lmdanpa, 1);
   COMPARE_INTS(lmdanpb, 0);
   COMPARE_INTS(lmdanpc, 1);
   use_abf = false;
   use_ost = true;
   lmdaintv = 10;
   setLmdaPhase();
   COMPARE_INTS(lmdanpa, 10);
   COMPARE_INTS(lmdanpb, 0);
   COMPARE_INTS(lmdanpc, 10);

   // metadynamics keeps the held split when the moving flag is set
   use_ost = false;
   use_meta = true;
   setLmdaPhase();
   COMPARE_INTS(lmdanpa, 3);
   COMPARE_INTS(lmdanpb, 3);
   COMPARE_INTS(lmdanpc, 4);

   // a held one-step interval averages its single propagation step
   use_lmdahold = true;
   lmdaintv = 1;
   setLmdaPhase();
   COMPARE_INTS(lmdanpa, 1);
   COMPARE_INTS(lmdanpb, 0);
   COMPARE_INTS(lmdanpc, 1);
}

TEST_CASE("EOST-ostdyn", "[ff][eost][L2]")
{
   // drive elmdaDyn over three deposit intervals and check that a settled
   // interval deposits, an unsettled one is rejected, and only the averaging
   // phase samples are averaged.
   TestLmdaFlagGuard guard;

   // a settled interval deposits one gaussian at the interval end
   bath::kelvin = 300.0;
   resetost(5, 5, 4);
   use_ost = true;
   lmdaintv = 4;
   lmdanpa = 0;
   lmdanpb = 0;
   lmdanpc = 4;
   use_lmdacv = true;
   lmdacvstd = 1.0;
   lmdacvrat = 0.0;
   hbias = 1.0;
   lmdadt = 0.0;
   fastkernel = true;
   d2edl2 = 0.0;
   bdgdl = 0.0;
   bdgdfl = 0.0;
   lmdadfdl = 0.0;
   for (int istep = 1; istep <= lmdaintv; ++istep) {
      lambda = 0.5;
      dedl = 1.0;
      elmdaDyn();
      if (istep < lmdaintv)
         COMPARE_INTS(nlmdahist, 0); // waits for the interval end
   }
   COMPARE_INTS(nlmdahist, 1);
   COMPARE_INTS(lmdaihist[1], lmdaintv);
   COMPARE_REALS(lmdalhist[1], 0.5, 1.0e-12);
   COMPARE_REALS(lmdafhist[1], 1.0, 1.0e-12);
   COMPARE_REALS(osthhist[1], hbias, 1.0e-12);
   COMPARE_REALS(ostwlhist[1], wlhist, 1.0e-12);

   // an unsettled interval is rejected and changes nothing
   double eostsave = lmdadeltag;
   for (int istep = lmdaintv + 1; istep <= 2 * lmdaintv; ++istep) {
      lambda = 0.5;
      dedl = 1.0;
      if (istep % 2 == 0)
         dedl = 11.0;
      elmdaDyn();
   }
   COMPARE_REALS(dedlavg, 6.0, 1.0e-12);
   COMPARE_REALS(dedlstd, 5.0, 1.0e-12);
   COMPARE_INTS(nlmdahist, 1);
   COMPARE_REALS(lmdadeltag, eostsave, 1.0e-12);

   // only the samples after the equilibration prefix are averaged
   lmdanpa = 1;
   lmdanpb = 1;
   lmdanpc = 2;
   for (int istep = 2 * lmdaintv + 1; istep <= 3 * lmdaintv; ++istep) {
      int isamp = (istep - 1) % lmdaintv + 1;
      lambda = 0.1;
      dedl = 50.0;
      if (isamp > lmdanpa + lmdanpb) {
         lambda = 0.5;
         dedl = 2.0;
      }
      elmdaDyn();
   }
   COMPARE_INTS(nlmdahist, 2);
   COMPARE_REALS(lmdalhist[2], 0.5, 1.0e-12);
   COMPARE_REALS(lmdafhist[2], 2.0, 1.0e-12);
}

TEST_CASE("EOST-ostgate", "[ff][eost][L2]")
{
   // drive elmdaDyn over one deposit interval and check that the lambda
   // particle moves only during the leading propagation phase, that lambda is
   // then held exactly fixed, and that the deposited gaussian sits on it.
   TestLmdaFlagGuard guard;
   bath::kelvin = 300.0;
   resetost(5, 5, 4);
   use_ost = true;
   lmdaintv = 6;
   lmdanpa = 2;
   lmdanpb = 2;
   lmdanpc = 2;
   use_lmdacv = true;
   lmdacvstd = 1.0;
   lmdacvrat = 0.0;
   hbias = 1.0;

   // a deterministic frictionless lambda particle, so that any lambda motion
   // comes from the gate alone
   lmdadt = 0.1;
   lmdamass = 1.0;
   lmdafric = 0.0;
   lmdatheta = 0.25 * M_PI;
   lmdavtheta = 0.0;
   lambda = 0.5;
   fastkernel = true;
   d2edl2 = 0.0;
   bdgdl = 0.0;
   bdgdfl = 0.0;
   lmdadfdl = 0.0;

   double lam[7] = {0.0};
   for (int istep = 1; istep <= lmdaintv; ++istep) {
      dedl = 1.0;
      elmdaDyn();
      lam[istep] = lambda;
   }

   // the particle moves while the interval is in its first phase
   REQUIRE(lam[1] != lam[2]);

   // lambda is then bit identical for the rest of the interval
   double frozen = lam[2];
   for (int istep = 3; istep <= lmdaintv; ++istep) {
      CAPTURE(istep);
      REQUIRE(lam[istep] == frozen);
   }

   // the averaged lambda is the frozen value, not a smear, so the gaussian is
   // deposited exactly on it
   COMPARE_INTS(nlmdahist, 1);
   REQUIRE(lmdaavg == frozen);
   REQUIRE(lmdalhist[1] == frozen);
   COMPARE_REALS(lmdafhist[1], 1.0, 1.0e-12);
}

TEST_CASE("EOST-record", "[ff][eost][L2]")
{
   // the gaussian of an interval sits on the lambda and dU/dlambda of the last
   // step, which the bias acted on, or on the interval averages, for a moving
   // and a held lambda, and the convergence gate judges the whole interval
   // rather than its last step (test_eost.f:test_eost_record)
   TestLmdaFlagGuard guard;
   bath::kelvin = 300.0;
   auto start = [](bool last, bool hold) {
      resetost(5, 5, 8);
      use_ost = true;
      use_lmdalast = last;
      use_lmdahold = hold;
      lmdaintv = 4;
      setLmdaPhase();
      hbias = 1.0;
      lmdadt = 0.1;
      lmdamass = 1.0;
      lmdafric = 0.0;
      lmdatheta = 0.25 * M_PI;
      lmdavtheta = 0.0;
      lambda = 0.5;
      fastkernel = true;
      d2edl2 = 0.0;
      bdgdl = 0.0;
      bdgdfl = 0.0;
      lmdadfdl = 0.0;
   };

   // takes one step for each dU/dlambda, and returns the lambda of each step,
   // followed by the lambda after the last one
   auto run = [](const std::vector<double>& f) {
      std::vector<double> lam;
      for (double x : f) {
         lam.push_back(lambda);
         dedl = x;
         elmdaDyn();
      }
      lam.push_back(lambda);
      return lam;
   };

   // a moving lambda records the last step, before lambda moves on
   start(true, false);
   auto lam = run({1, 2, 3, 4});
   const double lavg = 0.25 * (lam[0] + lam[1] + lam[2] + lam[3]);
   COMPARE_INTS(nlmdahist, 1);
   REQUIRE(lmdalhist[1] == lam[3]);
   REQUIRE(lmdafhist[1] == 4.0);
   REQUIRE(std::fabs(lam[3] - lavg) > 1.0e-6);
   REQUIRE(std::fabs(lam[3] - lam[4]) > 1.0e-6);

   // the same path records the averages on request
   start(false, false);
   run({1, 2, 3, 4});
   COMPARE_INTS(nlmdahist, 1);
   COMPARE_REALS(lmdalhist[1], lavg, 1.0e-12);
   COMPARE_REALS(lmdafhist[1], 2.5, 1.0e-12);

   // a held lambda records the last step, not the average of the two steps in
   // its averaging phase
   start(true, true);
   lmdanpa = 1;
   lmdanpb = 1;
   lmdanpc = 2;
   lam = run({1, 2, 3, 4});
   COMPARE_INTS(nlmdahist, 1);
   REQUIRE(lmdalhist[1] == lam[3]);
   REQUIRE(lmdafhist[1] == 4.0);

   // the gate rejects a noisy interval on its average of 4 and its deviation of
   // 3.46, though its last value of 10 would raise the relative tolerance enough
   // to accept it
   start(true, false);
   use_lmdacv = true;
   lmdacvstd = 0.0;
   lmdacvrat = 0.5;
   run({2, 2, 2, 10});
   COMPARE_INTS(nlmdahist, 0);
   COMPARE_REALS(dedlavg, 4.0, 1.0e-12);

   // a settled interval passes and still records its last step
   lam = run({10, 10, 10, 6});
   COMPARE_INTS(nlmdahist, 1);
   REQUIRE(lmdalhist[1] == lam[3]);
   REQUIRE(lmdafhist[1] == 6.0);
}

TEST_CASE("EOST-ostlocal", "[ff][eost][L2]")
{
   // deposit into an unevenly filled kernel with both tempering factors on:
   // elmdaDyn takes the height from the pre-deposit bias levels, the least
   // filled lambda bin deposits at the global height alone, and growing the
   // flambda grid keeps the bin bias levels.
   TestLmdaFlagGuard guard;
   bath::kelvin = 300.0;
   double rt = units::gasconst * bath::kelvin;

   // fill the kernel much higher near lambda of zero
   resetost(5, 5, 8);
   use_ost = true;
   oststdev = 4.0;
   nlmdahist = 2;
   sethist(1, 0.0, 0.0, 5.0, 0.25, 1.0);
   sethist(2, 0.75, 0.0, 1.0, 0.25, 1.0);
   buildOstIndex();
   buildKernels();

   // settle each deposit interval with both tempering factors on
   lmdaintv = 4;
   lmdanpa = 0;
   lmdanpb = 0;
   lmdanpc = 4;
   use_lmdacv = true;
   lmdacvstd = 1.0;
   lmdacvrat = 0.0;
   hbias = 1.0;
   lmdadt = 0.0;
   fastkernel = true;
   d2edl2 = 0.0;
   bdgdl = 0.0;
   bdgdfl = 0.0;
   lmdadfdl = 0.0;
   use_ostgtemp = true;
   use_ostltemp = true;
   ostgthresh = 0.1;
   ostlthresh = 0.1;
   ostgtempgamma = 1.0;
   ostltempgamma = 1.0;

   // a deposit in the most filled bin is tempered by both factors
   int imax = 1;
   for (int i = 2; i <= nlmda; ++i) {
      if (brutegkmax(i) > brutegkmax(imax))
         imax = i;
   }
   double gmin = ostVminimax();
   double gl = gkernelmax[imax];
   REQUIRE(gmin > ostgthresh);      // the global factor is active
   REQUIRE(gl - gmin > ostlthresh); // the local factor is active
   for (int istep = 1; istep <= lmdaintv; ++istep) {
      lambda = (double)(imax - 1) * wlmda;
      dedl = 0.0;
      elmdaDyn();
   }
   double hglobal = hbias * std::exp(-(gmin - ostgthresh) / rt);
   COMPARE_INTS(nlmdahist, 3);
   COMPARE_REALS(osthhist[3], temperedHeight(gmin, gl), 1.0e-12);
   REQUIRE(osthhist[3] < hglobal);

   // a deposit in the least filled bin sees no local excess
   int imin = 1;
   for (int i = 2; i <= nlmda; ++i) {
      if (gkernelmax[i] < gkernelmax[imin])
         imin = i;
   }
   gmin = ostVminimax();
   for (int istep = lmdaintv + 1; istep <= 2 * lmdaintv; ++istep) {
      lambda = (double)(imin - 1) * wlmda;
      dedl = 0.0;
      elmdaDyn();
   }
   hglobal = hbias * std::exp(-std::max(0.0, gmin - ostgthresh) / rt);
   COMPARE_INTS(nlmdahist, 4);
   COMPARE_REALS(osthhist[4], hglobal, 1.0e-12);

   // growing the flambda grid keeps the running bin maxima
   ensureFlambda(500.0);
   for (int i = 1; i <= nlmda; ++i) {
      CAPTURE(i);
      COMPARE_REALS(gkernelmax[i], brutegkmax(i), 1.0e-12);
   }
}

TEST_CASE("EOST-temperkeys", "[ff][eost][L2]")
{
   TestLmdaFlagGuard guard;
   // ost_mech must mirror the tempering settings parsed by the Fortran
   // mutate_ost; the keyword parsing itself is covered by test_eost.f.
   int fg0 = ost::use_ostgtemp, fl0 = ost::use_ostltemp;
   double fgt0 = ost::ostgthresh, fgg0 = ost::ostgtempgamma;
   double flt0 = ost::ostlthresh, flg0 = ost::ostltempgamma;

   // ost_mech also copies state that resetost does not restore
   double theta0 = lmdatheta, vtheta0 = lmdavtheta;
   double mass0 = lmdamass, friction0 = lmdafric, dt0 = lmdadt;
   bool fast0 = fastkernel;

   ost::use_ostgtemp = 1;
   ost::use_ostltemp = 0;
   ost::ostgthresh = 2.0;
   ost::ostgtempgamma = 3.0;
   ost::ostlthresh = 0.5;
   ost::ostltempgamma = 0.25;
   ost_mech();
   REQUIRE(use_ostgtemp);
   REQUIRE_FALSE(use_ostltemp);
   COMPARE_REALS(ostgthresh, 2.0, 1.0e-12);
   COMPARE_REALS(ostgtempgamma, 3.0, 1.0e-12);
   COMPARE_REALS(ostlthresh, 0.5, 1.0e-12);
   COMPARE_REALS(ostltempgamma, 0.25, 1.0e-12);

   ost::use_ostgtemp = 0;
   ost::use_ostltemp = 1;
   ost_mech();
   REQUIRE_FALSE(use_ostgtemp);
   REQUIRE(use_ostltemp);

   // restore the Fortran settings and a clean OST state
   ost::use_ostgtemp = fg0;
   ost::use_ostltemp = fl0;
   ost::ostgthresh = fgt0;
   ost::ostgtempgamma = fgg0;
   ost::ostlthresh = flt0;
   ost::ostltempgamma = flg0;
   resetost(5, 5, 1);
   lmdatheta = theta0;
   lmdavtheta = vtheta0;
   lmdamass = mass0;
   lmdafric = friction0;
   lmdadt = dt0;
   fastkernel = fast0;
}

TEST_CASE("EOST-metaimage", "[ff][eost][L2]")
{
   TestLmdaFlagGuard guard;
   // eMetaBias sums the same three reflecting lambda images as the g kernel.
   double vbias, dvdl;
   resetost(5, 5, 1);
   resetmeta(2);
   nmetahist = 1;
   metalhist[1] = 0.1;
   metahhist[1] = 2.0;
   metawhist[1] = 0.25;
   oststdev = 100.0;
   maxwlhist = metawhist[1];
   buildMetaIndex();
   double pref = metahhist[1] / (metawhist[1] * std::sqrt(2.0 * M_PI));
   double sig2 = metawhist[1] * metawhist[1];
   double src[3] = {0.1, -0.1, 1.9};

   double lam[4] = {0.0, 0.1, 0.5, 1.0};
   for (int t = 0; t < 4; ++t) {
      CAPTURE(lam[t]);
      double vr = 0.0, dr = 0.0;
      for (int m = 0; m < 3; ++m) {
         double delta = lam[t] - src[m];
         double b = pref * std::exp(-0.5 * delta * delta / sig2);
         vr += b;
         dr -= delta * b / sig2;
      }
      eMetaBias(lam[t], vbias, dvdl);
      COMPARE_REALS(vbias, vr, 1.0e-12);
      COMPARE_REALS(dvdl, dr, 1.0e-12);
   }

   // right at the lambda = 0 wall the nearby image doubles the bias
   double single = pref * std::exp(-0.5 * 0.01 / sig2);
   double far = pref * std::exp(-0.5 * 1.9 * 1.9 / sig2);
   eMetaBias(0.0, vbias, dvdl);
   COMPARE_REALS(vbias, 2.0 * single + far, 1.0e-12);
   REQUIRE(vbias > single);
}

TEST_CASE("EOST-metatemper", "[ff][eost][L2]")
{
   // drive elmdaDyn across several deposit intervals with tempering on.
   TestLmdaFlagGuard guard;
   bath::kelvin = 300.0;
   resetost(5, 5, 1);
   use_meta = true;
   resetmeta(8);
   lmdaintv = 4;
   lmdanpa = 1;
   lmdanpb = 1;
   lmdanpc = 2;
   hbias = 2.0;
   dedl = 0.0;
   lmdadt = 0.0; // no-op lmdaLangevin, so the sampled lambda values stay controlled
   use_ostgtemp = true;
   ostgthresh = 0.5;
   ostgtempgamma = 1.0;
   wlhist = 0.3;
   maxwlhist = wlhist;
   oststdev = 100.0;

   // a low local threshold would lower the heights if it were used
   use_ostltemp = true;
   ostlthresh = 0.01;
   ostltempgamma = 1.0;

   // V* over the deposits already stored, summed independently of vmetagrid
   auto refVstar = [&](int upto) {
      double vmin = 1.0e30;
      for (int il = 1; il <= nlmda; ++il) {
         double lambda = (double)(il - 1) * wlmda;
         double v = 0.0;
         for (int j = 1; j <= upto; ++j) {
            double sig = metawhist[j];
            double sig2 = sig * sig;
            double pref = metahhist[j] / (sig * std::sqrt(2.0 * M_PI));
            double src[3] = {metalhist[j], -metalhist[j], 2.0 - metalhist[j]};
            for (int m = 0; m < 3; ++m) {
               double delta = lambda - src[m];
               v += pref * std::exp(-0.5 * delta * delta / sig2);
            }
         }
         vmin = std::min(vmin, v);
      }
      return vmin;
   };

   const int ndep = 5;
   for (int istep = 1; istep <= ndep * lmdaintv; ++istep) {
      lambda = 0.5;
      elmdaDyn();
   }
   COMPARE_INTS(nmetahist, ndep);

   // the first deposit sees an empty bias, so it is untempered
   COMPARE_REALS(metahhist[1], hbias, 1.0e-12);
   REQUIRE(refVstar(1) > ostgthresh); // the threshold really is crossed

   // every later height follows the rule applied to the pre-deposit V*, the
   // sequence decays monotonically, and each width is wlhist
   for (int k = 2; k <= ndep; ++k) {
      CAPTURE(k);
      COMPARE_REALS(metahhist[k], temperedHeight(refVstar(k - 1), refVstar(k - 1)), 1.0e-12);
      REQUIRE(metahhist[k] < metahhist[k - 1]);
      COMPARE_REALS(metawhist[k], wlhist, 1.0e-12);
   }
   use_ostltemp = false;

   // the accumulated grid matches the direct sum at every bin center, and the
   // Hermite evaluation reproduces it exactly at those nodes
   for (int il = 1; il <= nlmda; ++il) {
      CAPTURE(il);
      double lambda = (double)(il - 1) * wlmda;
      double vd, dd, vi, di;
      ostinterpol = false;
      eMetaBias(lambda, vd, dd);
      COMPARE_REALS(vmetagrid[il], vd, 1.0e-12);
      COMPARE_REALS(dvmetagrid[il], dd, 1.0e-12);
      ostinterpol = true;
      eMetaBias(lambda, vi, di);
      COMPARE_REALS(vi, vd, 1.0e-12);
      COMPARE_REALS(di, dd, 1.0e-12);
   }
   ostinterpol = false;
}

namespace {
// six gaussians of several widths, including the end bins, on a grid of 21
// lambda bins with a cutoff of three widths (test_eost.f:test_eost_metacut)
const int metacutNg = 6;
const double metacutCen[6] = {0.0, 0.02, 0.33, 0.5, 0.97, 1.0};
const double metacutHgt[6] = {1.0, 2.0, 0.5, 3.0, 1.5, 0.7};
const double metacutWid[6] = {0.05, 0.1, 0.2, 0.08, 0.15, 0.03};

void setmetacut()
{
   resetost(21, 5, 1);
   resetmeta(metacutNg);
   nmetahist = metacutNg;
   maxwlhist = 0.0;
   for (int i = 1; i <= metacutNg; ++i) {
      metalhist[i] = metacutCen[i - 1];
      metahhist[i] = metacutHgt[i - 1];
      metawhist[i] = metacutWid[i - 1];
      metaihist[i] = i;
      maxwlhist = std::max(maxwlhist, metacutWid[i - 1]);
   }
   oststdev = 3.0;
   ostinterpol = false;
   buildMetaIndex();
}

// brutemeta -- sum the first upto saved metadynamics gaussians and their two
// images directly at one lambda, keeping only the terms within the cutoff of
// oststdev widths (test_eost.f:brutemeta).
void brutemeta(double lmda, int upto, double& v, double& d)
{
   v = 0.0;
   d = 0.0;
   for (int j = 1; j <= upto; ++j) {
      double sig = metawhist[j];
      double sig2 = sig * sig;
      double pref = metahhist[j] / (sig * std::sqrt(2.0 * M_PI));
      double src[3] = {metalhist[j], -metalhist[j], 2.0 - metalhist[j]};
      for (int m = 0; m < 3; ++m) {
         double delta = lmda - src[m];
         if (std::fabs(delta) <= oststdev * sig) {
            double bias = pref * std::exp(-0.5 * delta * delta / sig2);
            v += bias;
            d -= delta * bias / sig2;
         }
      }
   }
}
}

TEST_CASE("EOST-metacut", "[ff][eost][L2]")
{
   // the bias found through the bin lookup, the grid built bin by bin and the
   // bias of a partly replayed history all match a direct sum over every
   // gaussian and image within the cutoff
   setmetacut();

   // the lookup sum matches the direct sum across lambda
   double dvmax = 0.0, ddmax = 0.0;
   for (int t = 0; t <= 40; ++t) {
      double lmda = 0.025 * t, vbias, dvdl, vref, dref;
      eMetaBias(lmda, vbias, dvdl);
      brutemeta(lmda, metacutNg, vref, dref);
      dvmax = std::max(dvmax, std::fabs(vbias - vref));
      ddmax = std::max(ddmax, std::fabs(dvdl - dref));
   }
   REQUIRE(dvmax <= 1.0e-11);
   REQUIRE(ddmax <= 1.0e-10);

   // the grid built within the cutoff matches the direct sum
   for (int i = 1; i <= metacutNg; ++i)
      addMetaGrid(i);
   dvmax = 0.0, ddmax = 0.0;
   for (int il = 1; il <= nlmda; ++il) {
      double vref, dref;
      brutemeta((il - 1) * wlmda, metacutNg, vref, dref);
      dvmax = std::max(dvmax, std::fabs(vmetagrid[il] - vref));
      ddmax = std::max(ddmax, std::fabs(dvmetagrid[il] - dref));
   }
   REQUIRE(dvmax <= 1.0e-11);
   REQUIRE(ddmax <= 1.0e-10);

   // a partly replayed history counts only its first gaussians
   nmetahist = 3;
   dvmax = 0.0;
   for (int t = 0; t <= 40; ++t) {
      double lmda = 0.025 * t, vbias, dvdl, vref, dref;
      eMetaBias(lmda, vbias, dvdl);
      brutemeta(lmda, 3, vref, dref);
      dvmax = std::max(dvmax, std::fabs(vbias - vref));
   }
   REQUIRE(dvmax <= 1.0e-11);
   nmetahist = metacutNg;
}

TEST_CASE("EOST-meta-matches-fortran", "[ff][eost][L2]")
{
   // Both engines are linked into this binary, so hold the C++ metadynamics
   // bias, grid and free energy against eost.f on the same history.
   struct FortranMetaScope
   {
      int nlmda = dlmda::nlmda, lmdaintv = dlmda::lmdaintv, use_meta = dlmda::use_meta;
      double wlmda = dlmda::wlmda, wlmda2 = dlmda::wlmda2;
      double oststdev = ost::oststdev, maxwlhist = ost::maxwlhist;
      int ostinterpol = ost::ostinterpol, nmetahist = ost::nmetahist, nmethistsave = ost::nmethistsave;
      ~FortranMetaScope()
      {
         // the arrays stay allocated at the size mutate_meta gave them, so
         // sizemetahist is left to match them
         dlmda::nlmda = nlmda, dlmda::lmdaintv = lmdaintv, dlmda::use_meta = use_meta;
         dlmda::wlmda = wlmda, dlmda::wlmda2 = wlmda2;
         ost::oststdev = oststdev, ost::maxwlhist = maxwlhist;
         ost::ostinterpol = ostinterpol, ost::nmetahist = nmetahist, ost::nmethistsave = nmethistsave;
      }
   } fscope;

   setmetacut();
   for (int i = 1; i <= metacutNg; ++i)
      addMetaGrid(i);

   // allocate the Fortran history, bin lookup and grid, then fill them alike
   dlmda::nlmda = nlmda;
   dlmda::wlmda = wlmda;
   dlmda::wlmda2 = wlmda2;
   dlmda::lmdaintv = lmdaintv;
   dlmda::use_meta = 1;
   tinker_f_mutate_meta();
   ost::oststdev = oststdev;
   ost::maxwlhist = maxwlhist;
   ost::ostinterpol = 0;
   ost::nmetahist = metacutNg;
   for (int i = 1; i <= metacutNg; ++i) {
      ost::metalhist[i - 1] = metalhist[i];
      ost::metahhist[i - 1] = metahhist[i];
      ost::metawhist[i - 1] = metawhist[i];
      ost::metaihist[i - 1] = metaihist[i];
   }
   tinker_f_buildmetaindex();
   for (int i = 1; i <= metacutNg; ++i)
      tinker_f_addmetagrid(&i);

   for (int t = 0; t <= 40; ++t) {
      double lmda = 0.025 * t, v9, d9, vf, df;
      eMetaBias(lmda, v9, d9);
      tinker_f_emetabias(&lmda, &vf, &df);
      CAPTURE(lmda);
      REQUIRE(std::fabs(v9 - vf) <= 1.0e-13);
      REQUIRE(std::fabs(d9 - df) <= 1.0e-12);
   }
   for (int il = 1; il <= nlmda; ++il) {
      CAPTURE(il);
      REQUIRE(std::fabs(vmetagrid[il] - ost::vmetagrid[il - 1]) <= 1.0e-13);
      REQUIRE(std::fabs(dvmetagrid[il] - ost::dvmetagrid[il - 1]) <= 1.0e-12);
   }
   REQUIRE(metaDeltaG() != 0.0);
   REQUIRE(std::fabs(metaDeltaG() - tinker_f_metadeltag()) <= 1.0e-13);
}

namespace {
// Starts the Fortran runtime for a case that writes a bias history file under
// a temporary base name, and puts back the base name and the Fortran method
// flags, removing the file, as the case leaves scope however it leaves.
struct HistoryFileScope
{
   char savedname[240];
   int savedleng;
   std::string histfile;

   explicit HistoryFileScope(const char* base)
   {
      const char* argv[] = {"dummy"};
      tinkerFortranRuntimeBegin(1, (char**)argv);
      initial();
      std::memcpy(savedname, files::filename, 240);
      savedleng = files::leng;
      FstrView fname = files::filename;
      fname = base;
      files::leng = std::strlen(base);

      // start with no adaptive bias method on, as the destructor leaves it, so
      // a flag an earlier case left set cannot open a second history whose
      // reader overwrites the free energy of the one under test
      dlmda::use_ost = 0;
      dlmda::use_ostdyn = 0;
      dlmda::use_meta = 0;
      dlmda::use_metadyn = 0;
      dlmda::use_abf = 0;
      dlmda::use_abfdyn = 0;
   }

   ~HistoryFileScope()
   {
      try {
         if (histfile.size()) {
            fileExistsAndDelete(histfile);
            fileExistsAndDelete(histfile + "_2");
         }
         std::memcpy(files::filename, savedname, 240);
         files::leng = savedleng;
         dlmda::use_ost = 0;
         dlmda::use_ostdyn = 0;
         dlmda::use_meta = 0;
         dlmda::use_metadyn = 0;
         dlmda::use_abf = 0;
         dlmda::use_abfdyn = 0;
         testEnd();
      } catch (...) {
      }
   }
};

// the Fortran settings mutate.f would have read, stored in the history header
void setBiasSettings()
{
   bath::kelvin = 300.0;
   dlmda::nlmda = 5;
   dlmda::wlmda = 0.25;
   dlmda::wlmda2 = 0.125;
   dlmda::lmdaintv = 10;
   dlmda::lmdamass = 2.0;
   dlmda::lmdafric = 0.5;
   dlmda::lmdadt = 0.002;
   // the default theta map (dlambda.f:lmdathkey) and lambda temperature
   // (mutate.f) of the Fortran setup, which lmdaBiasOpen copies along with the
   // particle and the history header saves, whatever an earlier session set
   std::memcpy(dlmda::lmdathmap, "TRI", 3);
   dlmda::lmdathalpha = 0.999999999;
   dlmda::lmdakelvin = 0.0;
}

// the lambda particle and step count of a run that has not started
void setFreshParticle()
{
   dlmda::lmdastep = 0;
   mutant::lambda = 0.5;
   dlmda::lmdatheta = 0.0;
   dlmda::lmdavtheta = 0.0;
}

// the number of records after the fixed-size header of a history file
int historyRecords(const std::string& file)
{
   std::ifstream f(file);
   int nline = 0;
   for (std::string line; std::getline(f, line);)
      ++nline;
   return nline - 8;
}
}

// A fresh run continues an OST history in place, restoring the gaussians, the
// kernels, the flambda grid and the lambda particle on an interval boundary,
// through the calls of the dynamic program (test_eost.f:test_eost_restart).
TEST_CASE("EOST-restart", "[ff][eost][L2]")
{
   // the mean force OST-MEANFORCE selects and the evaluation of the bias that
   // weights the sample one, set alike in tinker9 and in the Fortran setup
   // whose rebuild a continued run copies; both mean forces are built either way,
   // with or without the level of the lambda bin in the sample weights
   const bool sample = GENERATE(true, false);
   const bool offset = GENERATE(true, false);
   const bool interp = GENERATE(true, false);
   CAPTURE(sample, offset, interp);
   HistoryFileScope scope("ostrst_tmp");
   TestLmdaFlagGuard guard;

   dlmda::use_ost = 1;
   dlmda::use_ostdyn = 1;
   setBiasSettings();
   setFreshParticle();
   tinker_f_mutate_ost();
   ost::ostsampmean = sample ? 1 : 0;
   ost::ostoffset = offset ? 1 : 0;
   ost::ostinterpol = interp ? 1 : 0;
   ostsampmean = sample;
   ostoffset = offset;
   ostinterpol = interp;
   fastkernel = (ost::fastkernel != 0);
   lmdaBiasOpen();
   scope.histfile = FstrView(dlmda::lmdasavefile).trim();
   eostData(RcOp::INIT);
   REQUIRE(nlmdahist == 0);

   // a small history, saved partway into the next interval; the second and
   // third gaussians share a lambda bin and overlap, so the sample weights of
   // that bin differ and depend on the bias each one saw
   sethist(1, 0.1, 1.0, 2.0, 0.1, 1.0);
   sethist(2, 0.5, 2.0, 3.0, 0.1, 1.0);
   sethist(3, 0.55, 2.4, 3.0, 0.1, 1.0);
   sethist(4, 0.8, -1.0, 4.0, 0.1, 1.0);
   const int nhist0 = 4;
   for (int k = 1; k <= nhist0; ++k)
      lmdaihist[k] = 10 * k;
   nlmdahist = nhist0;
   buildOstIndex();
   buildKernels();
   const int ishared = lmdaBin(0.5);
   REQUIRE(lmdaBin(0.55) == ishared);
   REQUIRE(fsamplewt[ishared] < 2.0 - 1.0e-6);
   const std::vector<double> gk0 = gkernel, gf0 = gfkernel, gl0 = glkernel, glf0 = glfkernel;
   const std::vector<double> gm0 = gkernelmax, fm0 = lmdafmean, fs0 = lmdafsum, fw0 = lmdafwt;
   const std::vector<double> km0 = fkernelmean, ks0 = fkernelsum, kw0 = fkernelwt;
   const std::vector<double> sm0 = fsamplemean, ss0 = fsamplesum, sw0 = fsamplewt;
   const std::vector<double> sg0 = gsamplemax;
   const std::vector<double> gh0(ostghist.begin(), ostghist.begin() + nhist0 + 1);
   const double dgk0 = deltagkernel, dgs0 = deltagsample;
   const std::vector<int> head0 = osthead;
   const std::vector<int> next0(ostnext.begin(), ostnext.begin() + nhist0 + 1);
   const double dg0 = lmdadeltag;
   const int nflmda0 = nflmda, fli00 = fli0;
   REQUIRE(*std::max_element(gk0.begin(), gk0.end()) > 0.0);
   lmdastep = 47;
   lambda = 0.4;
   mutant::lambda = 0.4;
   lmdatheta = 0.6;
   lmdavtheta = 0.2;
   mdsaveLmdaFinal(0);

   // a fresh run, set up with another flambda grid, continues the file
   setFreshParticle();
   tinker_f_mutate_ost();
   ost::ostsampmean = sample ? 1 : 0;
   ost::ostoffset = offset ? 1 : 0;
   ost::ostinterpol = interp ? 1 : 0;
   ost::nflmda = 1201;
   ost::fli0 = (1201 + 1) / 2 + (1201 - 1) / 4;
   // the sample mean force run also drops half the samples from the bias and
   // keeps no more than three, so the fraction decides at first
   dlmda::use_lmdadrop = sample ? 1 : 0;
   dlmda::lmdadropf = 0.5;
   dlmda::use_lmdakeep = sample ? 1 : 0;
   dlmda::lmdakeepn = 3;
   lmdaBiasOpen();
   REQUIRE(FstrView(dlmda::lmdasavefile).trim() == scope.histfile);
   eostData(RcOp::INIT);
   COMPARE_INTS(nlmdahist, nhist0);
   COMPARE_INTS(dlmda::nlmdasave, nhist0);
   COMPARE_INTS(lmdastep, 40);
   COMPARE_INTS(nflmda, nflmda0);
   COMPARE_INTS(fli0, fli00);
   REQUIRE(lambda == 0.4);
   REQUIRE(lmdatheta == 0.6);
   REQUIRE(lmdavtheta == 0.2);
   for (int k = 1; k <= nhist0; ++k)
      COMPARE_INTS(lmdaihist[k], 10 * k);

   // the lookup, the kernels and both mean forces that the restart copies
   // from the Fortran rebuild match those built here before the save
   REQUIRE(near(gkernel, gk0) <= 1.0e-12);
   REQUIRE(near(gfkernel, gf0) <= 1.0e-12);
   REQUIRE(near(glkernel, gl0) <= 1.0e-12);
   REQUIRE(near(glfkernel, glf0) <= 1.0e-12);
   REQUIRE(near(gkernelmax, gm0) <= 1.0e-12);
   REQUIRE(near(lmdafmean, fm0) <= 1.0e-12);
   REQUIRE(near(lmdafsum, fs0) <= 1.0e-12);
   REQUIRE(near(lmdafwt, fw0) <= 1.0e-12);
   REQUIRE(near(fkernelmean, km0) <= 1.0e-12);
   REQUIRE(near(fkernelsum, ks0) <= 1.0e-12);
   REQUIRE(near(fkernelwt, kw0) <= 1.0e-12);
   REQUIRE(near(fsamplemean, sm0) <= 1.0e-12);
   REQUIRE(near(fsamplesum, ss0) <= 1.0e-12);
   REQUIRE(near(fsamplewt, sw0) <= 1.0e-12);
   REQUIRE(near(gsamplemax, sg0) <= 1.0e-12);
   REQUIRE(osthead == head0);
   for (int k = 1; k <= nhist0; ++k)
      COMPARE_INTS(ostnext[k], next0[k]);
   REQUIRE(std::fabs(lmdadeltag - dg0) <= 1.0e-12);
   REQUIRE(std::fabs(deltagkernel - dgk0) <= 1.0e-12);
   REQUIRE(std::fabs(deltagsample - dgs0) <= 1.0e-12);

   // the bias saved at each gaussian comes back with the history, and the kept
   // mean force built here matches the one that rdost built; with half the run
   // dropped, the samples up to step 20 are left out
   for (int k = 1; k <= nhist0; ++k) {
      CAPTURE(k);
      REQUIRE(std::fabs(ostghist[k] - gh0[k]) <= 1.0e-12 * std::max(1.0, std::fabs(gh0[k])));
   }
   REQUIRE(use_lmdadrop == sample);
   if (sample) {
      REQUIRE(use_lmdakeep);
      COMPARE_INTS(lmdakeepn, 3);
      COMPARE_INTS(nlmdadrop, 2);
      COMPARE_INTS(dlmda::nlmdadrop, 2);
      REQUIRE(*std::max_element(lmdabwt.begin(), lmdabwt.end()) > 0.0);
      for (int i = 1; i <= nlmda; ++i) {
         CAPTURE(i);
         COMPARE_REALS(lmdabmean[i], dlmda::lmdabmean[i - 1], 1.0e-12);
         COMPARE_REALS(lmdabwt[i], dlmda::lmdabwt[i - 1], 1.0e-12);
         COMPARE_REALS(lmdabgmax[i], dlmda::lmdabgmax[i - 1], 1.0e-12);
      }
   }

   // a gaussian deposited after the restart, in the shared bin, joins the
   // copied state as ostDeposit adds it and matches a rebuild from scratch
   const int knew = nhist0 + 1;
   sethist(knew, 0.45, 2.2, 1.0, 0.1, 1.0);
   lmdaihist[knew] = 10 * knew;
   const int g = gidx(lmdaBin(0.45), flambdaBin(2.2));
   ostnext[knew] = osthead[g];
   osthead[g] = knew;
   nlmdahist = knew;
   addOstHist(knew);
   lmdaDropUpd(false);
   if (sample) {
      COMPARE_INTS(nlmdadrop, 2);
      REQUIRE(ostDropCheck());
   }
   const std::vector<double> gk1 = gkernel, fm1 = lmdafmean, fw1 = lmdafwt;
   const std::vector<double> km1 = fkernelmean, sm1 = fsamplemean, sg1 = gsamplemax;
   const double dg1 = lmdadeltag, dgk1 = deltagkernel, dgs1 = deltagsample;
   buildOstIndex();
   buildKernels();
   REQUIRE(near(gk1, gkernel) <= 1.0e-12);
   REQUIRE(near(fm1, lmdafmean) <= 1.0e-12);
   REQUIRE(near(fw1, lmdafwt) <= 1.0e-12);
   REQUIRE(near(km1, fkernelmean) <= 1.0e-12);
   REQUIRE(near(sm1, fsamplemean) <= 1.0e-12);
   REQUIRE(near(sg1, gsamplemax) <= 1.0e-12);
   REQUIRE(std::fabs(dg1 - lmdadeltag) <= 1.0e-12);
   REQUIRE(std::fabs(dgk1 - deltagkernel) <= 1.0e-12);
   REQUIRE(std::fabs(dgs1 - deltagsample) <= 1.0e-12);

   // the new gaussian is appended to the same file
   mdsaveLmdaFinal(0);
   REQUIRE(not fileExistsAndDelete(scope.histfile + "_2"));
   COMPARE_INTS(historyRecords(scope.histfile), knew);
}

// A fresh run continues a metadynamics history in place, restoring the
// gaussians, the bias grid and the lambda particle on an interval boundary
// (test_eost.f:test_eost_metarestart).
TEST_CASE("EOST-metarestart", "[ff][eost][L2]")
{
   HistoryFileScope scope("metarst_tmp");
   TestLmdaFlagGuard guard;

   dlmda::use_meta = 1;
   dlmda::use_metadyn = 1;
   setBiasSettings();
   setFreshParticle();
   tinker_f_mutate_ost();
   tinker_f_mutate_meta();
   lmdaBiasOpen();
   scope.histfile = FstrView(ost::metasavefile).trim();
   eostData(RcOp::INIT);
   REQUIRE(nmetahist == 0);

   // a small history, saved partway into the next interval
   const double lam[4] = {0.0, 0.1, 0.5, 0.8};
   for (int k = 1; k <= 3; ++k) {
      metaihist[k] = 10 * k;
      metalhist[k] = lam[k];
      metahhist[k] = (double)(k + 1);
      metawhist[k] = 0.1;
   }
   nmetahist = 3;
   maxwlhist = 0.1;
   buildMetaIndex();
   for (int k = 1; k <= nmetahist; ++k)
      addMetaGrid(k);
   lmdadeltag = metaDeltaG();
   const std::vector<double> vg0 = vmetagrid, dvg0 = dvmetagrid;
   const double dg0 = lmdadeltag;
   REQUIRE(*std::max_element(vg0.begin(), vg0.end()) > 0.0);
   lmdastep = 37;
   lambda = 0.4;
   mutant::lambda = 0.4;
   lmdatheta = 0.6;
   lmdavtheta = 0.2;
   mdsaveLmdaFinal(0);

   // a fresh run continues the file
   setFreshParticle();
   tinker_f_mutate_ost();
   tinker_f_mutate_meta();
   lmdaBiasOpen();
   REQUIRE(FstrView(ost::metasavefile).trim() == scope.histfile);
   eostData(RcOp::INIT);
   COMPARE_INTS(nmetahist, 3);
   COMPARE_INTS(ost::nmethistsave, 3);
   COMPARE_INTS(lmdastep, 30);
   REQUIRE(lambda == 0.4);
   REQUIRE(lmdatheta == 0.6);
   REQUIRE(lmdavtheta == 0.2);
   for (int k = 1; k <= 3; ++k)
      COMPARE_INTS(metaihist[k], 10 * k);
   for (int i = 1; i <= nlmda; ++i) {
      REQUIRE(std::fabs(vmetagrid[i] - vg0[i]) <= 1.0e-12);
      REQUIRE(std::fabs(dvmetagrid[i] - dvg0[i]) <= 1.0e-12);
   }
   REQUIRE(std::fabs(lmdadeltag - dg0) <= 1.0e-12);

   // a new gaussian is appended to the same file
   metaihist[4] = 40;
   metalhist[4] = 0.3;
   metahhist[4] = 1.0;
   metawhist[4] = 0.1;
   nmetahist = 4;
   mdsaveLmdaFinal(0);
   REQUIRE(not fileExistsAndDelete(scope.histfile + "_2"));
   COMPARE_INTS(historyRecords(scope.histfile), 4);
}

// The cases below cover OST-MEANFORCE, which selects the mean force that both
// the flattening bias and the free energy estimate integrate, the sample one by
// default (test_eost.f:test_eost_meanforce), and check the sample mean force
// against hand and brute-force values.

namespace {
// Restores the OST state the mean force cases set beyond what TestLmdaFlagGuard
// restores, which every mean force case also declares.
struct OstMeanForceStateGuard
{
   double kelvin = bath::kelvin, lmda = lambda, dudl = dedl, fwidth = wflmda, fwidth2 = wflmda2;
   ~OstMeanForceStateGuard()
   {
      bath::kelvin = kelvin;
      lambda = lmda;
      dedl = dudl;
      wflmda = fwidth;
      wflmda2 = fwidth2;
   }
};
}

// Lambda dynamics needs the CUDA platform (dlmdaData2).
#if TINKER_GPULANG_CUDA
namespace {
// sets up an OST run with the lines extra added to its key, and returns what
// setting reads from it
template <class F>
bool ostKeySetting(const std::string& extra, F setting)
{
   const char* xyz = "test_eostkeys.xyz";
   const char* key = "test_eostkeys.key";
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fxy(TINKER9_DIRSTR "/test/file/nacl/nacl1.xyz", xyz);
   TestFile fke("", key,
      "parameters amoeba09\ncvterm only\ncv-atoms na 1\ncv-atoms cl 2\ncv r distance na cl\n"
      "lambda 0.5\nrestrain-cv r 10.0 2.0 to 4.0\ncv-lmda-map exp\nlambda-mode ost\n"
         + extra);
   const char* argv[] = {"dummy", xyz};
   TestSession session(2, argv);
   rc_flag = calc::xyz | calc::mass | calc::energy;
   session.init();
   REQUIRE(use_ost);
   const bool value = setting();
   session.end();
   return value;
}
}

// OST-MEANFORCE is read by the Fortran setup, which tinker9 follows: the sample
// mean force by default, KERNEL or SAMPLE in any case, and with either way of
// evaluating the bias.
TEST_CASE("EOST-meanforce-keys", "[ff][eost][L2]")
{
   TestLmdaFlagReset lmdaReset;
   TestLmdaFlagGuard guard;
   auto sampmean = [](const std::string& extra) {
      return ostKeySetting(extra, [] {
         REQUIRE(ostsampmean == (ost::ostsampmean != 0));
         return ostsampmean;
      });
   };

   REQUIRE(sampmean("") == true);
   REQUIRE(sampmean("ost-meanforce kernel\n") == false);
   REQUIRE(sampmean("OST-MEANFORCE KERNEL\n") == false);
   REQUIRE(sampmean("ost-meanforce sample\n") == true);
   REQUIRE(sampmean("ost-interpolate none\nost-meanforce sample\n") == true);
}

// OST-OFFSET is read by the Fortran setup too: the level of the lambda bin is
// taken off the sample weights by default, and NONE or ROWSUM sets it in any
// case.
TEST_CASE("EOST-offset-keys", "[ff][eost][L2]")
{
   TestLmdaFlagReset lmdaReset;
   TestLmdaFlagGuard guard;
   auto offset = [](const std::string& extra) {
      return ostKeySetting(extra, [] {
         REQUIRE(ostoffset == (ost::ostoffset != 0));
         return ostoffset;
      });
   };

   // the opposite value first, so a setup that never sets the flag fails
   ostoffset = false;
   REQUIRE(offset("") == true);
   REQUIRE(offset("ost-offset none\n") == false);
   REQUIRE(offset("OST-OFFSET ROWSUM\n") == true);
   REQUIRE(offset("OST-OFFSET NONE\n") == false);
   REQUIRE(offset("ost-offset rowsum\n") == true);
}

// The gaussian heights are tempered both ways by default, and NONE in any case
// turns off the tempering it is given for and leaves the other on, while a
// threshold replaces the default one (test_eost.f:test_eost_temperkeys).
TEST_CASE("EOST-temper-keys", "[ff][eost][L2]")
{
   TestLmdaFlagReset lmdaReset;
   TestLmdaFlagGuard guard;
   auto check = [](const std::string& extra, bool global, double gthresh, bool local, double lthresh) {
      INFO(extra);
      // the opposite values first, so a setup that never sets them fails
      use_ostgtemp = not global;
      use_ostltemp = not local;
      ostgthresh = 0;
      ostlthresh = 0;
      ostKeySetting(extra, [&] {
         REQUIRE(use_ostgtemp == global);
         REQUIRE(use_ostltemp == local);
         REQUIRE(ostgthresh == gthresh);
         REQUIRE(ostlthresh == lthresh);
         REQUIRE(ostgtempgamma == 1.0);
         REQUIRE(ostltempgamma == 1.0);
         return true;
      });
   };

   check("", true, 5.0, true, 2.5);
   check("OST-TEMPER-GLOBAL NONE\n", false, 5.0, true, 2.5);
   check("ost-temper-local none\n", true, 5.0, false, 2.5);
   check("ost-temper-global none\nost-temper-local none\n", false, 5.0, false, 2.5);
   check("ost-temper-global 3.0\n", true, 3.0, true, 2.5);
}
#endif

// Three gaussians at lambda one half on grid nodes, whose peak bias is half of
// RT, give a sample mean force found by hand: the bias before each one comes
// from the earlier ones alone. Both mean forces are built whatever the
// selection, the kernel one matches the separate kernel build, both built one
// gaussian at a time, by the fused or the unfused kernel update, match a
// rebuild, the interpolated bias gives the same weights as the direct sum at
// the nodes, and ostMeanForce sets both free energy estimates and copies the
// selected mean force, which the free energy, the bias and the sampled bins
// then read, so a change of the selection needs no rebuild
// (test_eost.f:test_eost_meanforce).
TEST_CASE("EOST-meanforce-hand", "[ff][eost][L2]")
{
   TestLmdaFlagGuard guard;
   OstMeanForceStateGuard state;
   bath::kelvin = 300.0;
   resetost(9, 9, 4);
   const double rt = units::gasconst * bath::kelvin;
   const double pref = 0.5 * rt;
   const double height = pref * 2.0 * M_PI * wlmda * wflmda;
   const int nhist = 3;
   sethist(1, 0.5, 0.0, height, wlmda, wflmda);
   sethist(2, 0.5, 1.0, height, wlmda, wflmda);
   sethist(3, 0.5, 0.0, height, wlmda, wflmda);
   nlmdahist = nhist;
   buildOstIndex();

   const double g2 = pref * std::exp(-0.5);
   const double g3 = pref + pref * std::exp(-0.5);
   const double w2 = std::exp(g2 / rt), w3 = std::exp(g3 / rt);
   const double fref = (0.0 + 1.0 * w2 + 0.0 * w3) / (1.0 + w2 + w3);
   const int ilmda = lmdaBin(0.5);

   // a rebuild with the direct sum of the bias, with the kernel mean force
   // selected; the sample mean force is built anyway and fills only the bin of
   // the gaussians, while the kernel one also fills its neighbors
   ostsampmean = false;
   ostinterpol = false;
   fastkernel = true;
   buildKernels();
   COMPARE_REALS(fsamplemean[ilmda], fref, 1.0e-12);
   COMPARE_REALS(fsamplewt[ilmda] * std::exp(g3 / rt), 1.0 + w2 + w3, 1.0e-12);
   for (int i = 1; i <= nlmda; ++i)
      if (i != ilmda)
         REQUIRE(fsamplewt[i] == 0.0);
   REQUIRE(fkernelwt[ilmda + 1] > 0.0);
   const std::vector<double> meandir = fsamplemean, wtdir = fsamplewt;
   const std::vector<double> kmean = fkernelmean, kwt = fkernelwt;

   // the separate g and f kernel builds give the same two mean forces
   buildGkernel();
   buildFkernel();
   for (int i = 1; i <= nlmda; ++i) {
      COMPARE_REALS(fkernelmean[i], kmean[i], 1.0e-12);
      COMPARE_REALS(fsamplemean[i], meandir[i], 1.0e-12);
   }

   // the selection changes neither mean force
   ostsampmean = true;
   buildKernels();
   for (int i = 1; i <= nlmda; ++i) {
      COMPARE_REALS(fkernelmean[i], kmean[i], 1.0e-12);
      COMPARE_REALS(fsamplemean[i], meandir[i], 1.0e-12);
   }

   // one gaussian at a time, as each deposit adds it, from a clear state
   // whose estimate is zeroed too
   lmdadeltag = 1.0;
   clearKernels();
   REQUIRE(lmdadeltag == 0.0);
   for (int k = 1; k <= nhist; ++k) {
      nlmdahist = k;
      addOstHist(k);
   }
   for (int i = 1; i <= nlmda; ++i) {
      COMPARE_REALS(fsamplemean[i], meandir[i], 1.0e-12);
      COMPARE_REALS(fsamplewt[i], wtdir[i], 1.0e-12);
      COMPARE_REALS(fkernelmean[i], kmean[i], 1.0e-12);
      COMPARE_REALS(fkernelwt[i], kwt[i], 1.0e-12);
   }

   // the unfused path, a g kernel update followed by a full f kernel build for
   // each gaussian, gives the same mean forces and estimates
   const double dgk = deltagkernel, dgs = deltagsample;
   fastkernel = false;
   clearKernels();
   for (int k = 1; k <= nhist; ++k) {
      nlmdahist = k;
      addOstHist(k);
   }
   fastkernel = true;
   for (int i = 1; i <= nlmda; ++i) {
      COMPARE_REALS(fsamplemean[i], meandir[i], 1.0e-12);
      COMPARE_REALS(fsamplewt[i], wtdir[i], 1.0e-12);
      COMPARE_REALS(fkernelmean[i], kmean[i], 1.0e-12);
      COMPARE_REALS(fkernelwt[i], kwt[i], 1.0e-12);
   }
   COMPARE_REALS(deltagkernel, dgk, 1.0e-12);
   COMPARE_REALS(deltagsample, dgs, 1.0e-12);
   REQUIRE(lmdadeltag == deltagsample);

   // the interpolated bias equals the grid at the nodes
   ostinterpol = true;
   buildKernels();
   for (int i = 1; i <= nlmda; ++i) {
      COMPARE_REALS(fsamplemean[i], meandir[i], 1.0e-12);
      COMPARE_REALS(fsamplewt[i], wtdir[i], 1.0e-12);
   }

   // the rebuild sets both estimates, each following its own mean force, and
   // the free energy, the bias and the sampled bins read the selected one,
   // which a new selection replaces without a rebuild
   use_ost = true;
   use_lmdafill = false;
   double eref, ekref, dref, ef, dfdl;
   efreeProf(1.0, meandir, eref, dref);
   efreeProf(1.0, kmean, ekref, dref);
   for (int i = 1; i <= nlmda; ++i)
      REQUIRE(lmdafmean[i] == meandir[i]);
   COMPARE_REALS(deltagsample, eref, 1.0e-12);
   COMPARE_REALS(deltagkernel, ekref, 1.0e-12);
   REQUIRE(lmdadeltag == deltagsample);
   COMPARE_REALS(efreeTot(), eref, 1.0e-12);
   efreeBias(0.5, ef, dfdl);
   efreeProf(0.5, meandir, eref, dref);
   COMPARE_REALS(ef, eref, 1.0e-12);
   COMPARE_REALS(dfdl, dref, 1.0e-12);
   REQUIRE(lmdaSampled(ilmda));
   REQUIRE(not lmdaSampled(ilmda + 1));
   ostsampmean = false;
   ostMeanForce();
   for (int i = 1; i <= nlmda; ++i)
      REQUIRE(lmdafmean[i] == kmean[i]);
   REQUIRE(lmdadeltag == deltagkernel);
   COMPARE_REALS(efreeTot(), ekref, 1.0e-12);
   efreeBias(0.5, ef, dfdl);
   efreeProf(0.5, kmean, eref, dref);
   COMPARE_REALS(ef, eref, 1.0e-12);
   COMPARE_REALS(dfdl, dref, 1.0e-12);
   REQUIRE(lmdaSampled(ilmda + 1));
}

// With OST-OFFSET ROWSUM each sample weight leaves out the level of its lambda
// bin, found here from the gaussians themselves by a loop over the flambda bins.
// Every way to build the kernels gives the same weights, the kernel mean force
// does not depend on the setting, a larger flambda grid changes nothing, and the
// samples the bias keeps use the same weights (test_eost.f:test_eost_offset).
TEST_CASE("EOST-offset-hand", "[ff][eost][L2]")
{
   TestLmdaFlagGuard guard;
   OstMeanForceStateGuard state;
   bath::kelvin = 300.0;

   // three gaussians at lambda of one half, on grid nodes, whose peak bias is
   // half of RT and which reach one flambda bin away
   resetost(9, 9, 4);
   const double rt = units::gasconst * bath::kelvin;
   const double pref = 0.5 * rt;
   const double height = pref * 2.0 * M_PI * wlmda * wflmda;
   const int nhist = 3;
   const double fs[nhist] = {0.0, 1.0, 0.0};
   for (int i = 1; i <= nhist; ++i) {
      sethist(i, 0.5, fs[i - 1], height, wlmda, wflmda);
      lmdaihist[i] = 10 * i;
   }
   nlmdahist = nhist;
   buildOstIndex();
   const int ilmda = lmdaBin(0.5);

   // the weight of each sample from the earlier gaussians alone: the bias at
   // its center less the level summed over the bins that hold bias, where the
   // first sample finds no bias and takes its level from the three bins its own
   // gaussian covers
   double gref[nhist], wsum = 0.0, fsum = 0.0;
   for (int i = 0; i < nhist; ++i) {
      // the bias in each of the nine flambda bins, centered at -4 to 4
      double g[9] = {};
      bool held[9] = {};
      for (int k = 0; k < i; ++k) {
         for (int j = 0; j < 9; ++j) {
            const double d = (j - 4) - fs[k];
            if (std::fabs(d) <= 1.0) {
               g[j] += pref * std::exp(-0.5 * d * d);
               held[j] = true;
            }
         }
      }
      double rowsum = (i == 0) ? 3.0 : 0.0;
      for (int j = 0; j < 9; ++j)
         if (held[j])
            rowsum += std::exp(g[j] / rt);
      gref[i] = g[4 + (int)fs[i]] - rt * std::log(rowsum);
      wsum += std::exp(gref[i] / rt);
      fsum += fs[i] * std::exp(gref[i] / rt);
   }
   const double fref = fsum / wsum;

   // the plain weights first, for the values that must not change
   ostinterpol = false;
   fastkernel = true;
   ostsampmean = true;
   buildKernels();
   const double foff = fsamplemean[ilmda], dgk = deltagkernel;
   const std::vector<double> kmean = fkernelmean, kwt = fkernelwt;

   // the fused rebuild gives the weights found above, which differ from the
   // plain ones, and the same kernel mean force
   ostoffset = true;
   buildKernels();
   for (int i = 1; i <= nhist; ++i) {
      CAPTURE(i);
      REQUIRE(std::fabs(ostghist[i] - gref[i - 1]) <= 1.0e-12);
   }
   REQUIRE(std::fabs(fsamplemean[ilmda] - fref) <= 1.0e-12);
   REQUIRE(std::fabs(fsamplewt[ilmda] * std::exp(gsamplemax[ilmda] / rt) - wsum) <= 1.0e-12);
   REQUIRE(std::fabs(fref - foff) > 0.02);
   REQUIRE(fkernelmean == kmean);
   REQUIRE(fkernelwt == kwt);
   REQUIRE(deltagkernel == dgk);
   const std::vector<double> smean = fsamplemean, swt = fsamplewt;
   const double dgs = deltagsample;

   // the separate g and f kernel builds give the same weights
   buildGkernel();
   buildFkernel();
   REQUIRE(near(fsamplemean, smean) <= 1.0e-12);
   REQUIRE(near(fsamplewt, swt) <= 1.0e-12);
   REQUIRE(near(fkernelmean, kmean) <= 1.0e-12);
   REQUIRE(std::fabs(deltagsample - dgs) <= 1.0e-12);

   // so do the gaussians added one at a time, as each deposit does, by the
   // fused and by the unfused kernel update
   for (bool fast : {true, false}) {
      CAPTURE(fast);
      fastkernel = fast;
      clearKernels();
      for (int k = 1; k <= nhist; ++k) {
         nlmdahist = k;
         addOstHist(k);
      }
      REQUIRE(near(fsamplemean, smean) <= 1.0e-12);
      REQUIRE(near(fsamplewt, swt) <= 1.0e-12);
      REQUIRE(near(fkernelmean, kmean) <= 1.0e-12);
   }
   fastkernel = true;

   // the interpolated bias equals the grid at the nodes
   ostinterpol = true;
   buildKernels();
   REQUIRE(near(fsamplemean, smean) <= 1.0e-12);
   ostinterpol = false;

   // with no sample dropped, the samples the bias keeps have the same weights,
   // so their mean force is the sample mean force exactly
   use_ost = true;
   use_lmdadrop = true;
   lmdadropf = 0.05;
   buildKernels();
   lmdaDropUpd(true);
   REQUIRE(nlmdadrop == 0);
   for (int i = 1; i <= nlmda; ++i) {
      CAPTURE(i);
      REQUIRE(lmdabmean[i] == fsamplemean[i]);
      REQUIRE(lmdabwt[i] == fsamplewt[i]);
   }
   use_lmdadrop = false;
   use_ost = false;

   // flambda bins without bias carry no weight, so a much larger grid gives the
   // same mean force
   ensureFlambda(-50.0);
   REQUIRE(nflmda > 100);
   buildKernels();
   REQUIRE(near(fsamplemean, smean) <= 1.0e-12);
   REQUIRE(near(fsamplewt, swt) <= 1.0e-12);
}

// Where the g bias is negligible, the sample mean force is the plain average
// of the deposits in their lambda bin, so a rare high dU/dlambda counts once,
// while the kernel mean force counts every cell the gaussians reach once and so
// follows the outlier; the bias and the free energy estimate read whichever
// mean force OST-MEANFORCE selects.
TEST_CASE("EOST-meanforce-sparse", "[ff][eost][L2]")
{
   TestLmdaFlagGuard guard;
   OstMeanForceStateGuard state;
   bath::kelvin = 298.0;
   resetost(11, 401, 64);
   oststdev = 4.0;

   // forty deposits at dU/dlambda 18 and one at 130, all at lambda 0.5
   const double h = 1.0e-8;
   for (int k = 1; k <= 40; ++k)
      sethist(k, 0.5, 18.0, h, 0.1, 1.0);
   sethist(41, 0.5, 130.0, h, 0.1, 1.0);
   nlmdahist = 41;
   buildOstIndex();

   // the deposits all count in the bin of lambda 0.5
   ostsampmean = true;
   buildKernels();
   const double expect = (40.0 * 18.0 + 130.0) / 41.0;
   COMPARE_REALS(fsamplemean[6], expect, 1.0e-6);
   for (int i = 1; i <= nlmda; ++i) {
      CAPTURE(i);
      REQUIRE((fsamplewt[i] > 0.0) == (i == 6));
   }
   use_ost = true;
   use_lmdafill = false;
   double ef, dfdl;
   efreeBias(0.5, ef, dfdl);
   COMPARE_REALS(dfdl, expect, 1.0e-6);
   efreeLmda(0.5, ef, dfdl);
   COMPARE_REALS(dfdl, expect, 1.0e-6);
   efreeBias(0.45, ef, dfdl);
   COMPARE_REALS(dfdl, 0.5 * expect, 1.0e-6);

   // the fill completes the profile of the bias from its sampled bin within
   // the reach of one bin, while the estimate keeps the unsampled bins empty
   use_lmdafill = true;
   lmdafillr = 0.1;
   efreeBias(0.45, ef, dfdl);
   COMPARE_REALS(dfdl, expect, 1.0e-6);
   efreeBias(0.25, ef, dfdl);
   COMPARE_REALS(dfdl, 0.0, 1.0e-12);
   efreeLmda(0.45, ef, dfdl);
   COMPARE_REALS(dfdl, 0.5 * expect, 1.0e-6);
   use_lmdafill = false;

   // the kernel mean force, built alongside, reaches every bin within the
   // lambda cutoff and follows the outlier; selecting it needs no rebuild
   for (int i = 2; i <= 10; ++i)
      REQUIRE(fkernelwt[i] > 0.0);
   REQUIRE(fkernelmean[6] > 70.0);
   ostsampmean = false;
   ostMeanForce();
   efreeBias(0.5, ef, dfdl);
   COMPARE_REALS(dfdl, fkernelmean[6], 1.0e-12);

   // the bias energy takes the free energy term from the selected profile
   ostinterpol = true;
   fastkernel = true;
   lambda = 0.5;
   dedl = 18.0;
   double g, dgdl, dgdfl;
   gkernelHermite(0.5, 18.0, g, dgdl, dgdfl);
   double efk, efs;
   efreeBias(0.5, efk, dfdl);
   COMPARE_REALS(ostVBias(), g - efk, 1.0e-12);
   ostsampmean = true;
   ostMeanForce();
   efreeBias(0.5, efs, dfdl);
   COMPARE_REALS(ostVBias(), g - efs, 1.0e-12);
   REQUIRE(efk > efs + 1.0);
}

// With gaussians tall enough that exp(g/RT) overflows a double many times
// over, the sample mean force, kept relative to the largest g of each bin,
// matches a long double sum taken in one pass per bin over the deposits in that
// bin, each weighted by the bicubic g before it was added, less the level of the
// bin with OST-OFFSET ROWSUM; deposits made one at a time leave the sums a
// rebuild from them recovers exactly.
TEST_CASE("EOST-meanforce-reference", "[ff][eost][L2]")
{
   TestLmdaFlagGuard guard;
   OstMeanForceStateGuard state;
   bath::kelvin = 298.0;
   const double rt = units::gasconst * bath::kelvin;
   const int nhist = 300;
   const bool offset = GENERATE(true, false);
   CAPTURE(offset);
   resetost(21, 2001, nhist);
   oststdev = 4.0;
   ostsampmean = true;
   ostoffset = offset;
   // the bicubic bias weights the deposits, as the reference below takes it
   ostinterpol = true;
   fastkernel = true;

   std::mt19937 gen(20261120);
   std::uniform_real_distribution<double> ul(0.0, 1.0), uf(-40.0, 80.0);
   for (int k = 1; k <= nhist; ++k) {
      // draw in a fixed order, as the deposits below do
      const double l = ul(gen);
      const double f = uf(gen);
      sethist(k, l, f, 200.0, 0.05, 4.0);
   }
   nlmdahist = nhist;
   buildOstIndex();

   // the level of the bias in lambda bin i before deposit k, from every flambda
   // bin that holds bias, or in an empty bin from the bins that the deposit
   // covers
   auto level = [&](int i, int k) {
      long double gm = 0.0L, sum = 0.0L;
      for (int j = 1; j <= nflmda; ++j)
         gm = std::max(gm, (long double)GK(i, j));
      for (int j = 1; j <= nflmda; ++j)
         if (GK(i, j) != 0.0)
            sum += std::exp(((long double)GK(i, j) - gm) / (long double)rt);
      if (sum == 0.0L)
         sum = std::floor(lmdafhist[k] + 16.0) - std::ceil(lmdafhist[k] - 16.0) + 1.0;
      return (double)(gm + (long double)rt * std::log(sum));
   };

   // the g each deposit saw, from the kernels built one deposit at a time
   clearKernels();
   std::vector<double> gk(nhist + 1);
   double gtop = 0.0;
   for (int k = 1; k <= nhist; ++k) {
      double dgdl, dgdfl;
      gkernelHermite(lmdalhist[k], lmdafhist[k], gk[k], dgdl, dgdfl);
      gtop = std::max(gtop, gk[k]);
      if (offset)
         gk[k] -= level(lmdaBin(lmdalhist[k]), k);
      addKernelHist(k, true);
   }
   REQUIRE(gtop / rt > 1000.0); // exp(g/RT) alone would overflow

   // the reference: every deposit centered in the bin
   std::vector<double> ref(nlmda + 1, 0.0);
   std::vector<bool> hit(nlmda + 1, false);
   for (int i = 1; i <= nlmda; ++i) {
      long double gm = -1.0e300L, a = 0.0L, b = 0.0L;
      for (int k = 1; k <= nhist; ++k)
         if (lmdaBin(lmdalhist[k]) == i)
            gm = std::max(gm, (long double)gk[k]);
      for (int k = 1; k <= nhist; ++k) {
         if (lmdaBin(lmdalhist[k]) != i)
            continue;
         long double w = std::exp(((long double)gk[k] - gm) / (long double)rt);
         a += w * lmdafhist[k];
         b += w;
      }
      hit[i] = b > 0.0L;
      ref[i] = hit[i] ? (double)(a / b) : 0.0;
   }

   buildKernels();
   for (int i = 1; i <= nlmda; ++i) {
      CAPTURE(i);
      REQUIRE(std::isfinite(fsamplemean[i]));
      REQUIRE((fsamplewt[i] > 0.0) == hit[i]);
      REQUIRE(std::fabs(fsamplemean[i] - ref[i]) <= 1.0e-9 * std::max(1.0, std::fabs(ref[i])));
   }

   // deposits made one at a time leave the sums a rebuild from them recovers
   const std::vector<double> mean0 = fsamplemean;
   resetost(21, 2001, nhist);
   oststdev = 4.0;
   ostsampmean = true;
   ostoffset = offset;
   ostinterpol = true;
   fastkernel = true;
   hbias = 200.0;
   wlhist = 0.05;
   wfhist = 4.0;
   std::mt19937 gen2(20261120);
   for (int k = 1; k <= nhist; ++k) {
      lmdaavg = ul(gen2);
      dedlavg = uf(gen2);
      ostDeposit(10 * k);
   }
   const std::vector<double> mean1 = fsamplemean, wt1 = fsamplewt;
   buildKernels();
   for (int i = 1; i <= nlmda; ++i) {
      CAPTURE(i);
      REQUIRE(fsamplewt[i] == wt1[i]);
      REQUIRE(fsamplemean[i] == mean1[i]);
      // the same deposits as above, with heights tempered off
      REQUIRE(std::fabs(fsamplemean[i] - mean0[i]) <= 1.0e-9 * std::max(1.0, std::fabs(mean0[i])));
   }
}

// The flambda grid grows at both ends while deposits are made, shifting the
// kernels already built, and a restart rebuilds every deposit on the final
// grid; the g each deposit saw sits at the same dU/dlambda either way, so the
// sample mean force made one deposit at a time matches the rebuild, and a run
// whose grid held every deposit from the start, here with a flambda width that
// is not a whole number, with or without the level of the lambda bin in the
// weights.
TEST_CASE("EOST-meanforce-grow", "[ff][eost][L2]")
{
   TestLmdaFlagGuard guard;
   OstMeanForceStateGuard state;
   bath::kelvin = 298.0;
   const int nhist = 200, half = nhist / 2;
   const bool offset = GENERATE(true, false);
   CAPTURE(offset);

   // the first half of the deposits fits the starting grid of nf bins, the
   // second half reaches past both of its ends
   int nflmda1 = 0, fli01 = 0;
   auto deposit = [&](int nf) {
      resetost(21, nf, nhist);
      wflmda = 0.7;
      wflmda2 = 0.5 * wflmda;
      oststdev = 4.0;
      ostsampmean = true;
      ostoffset = offset;
      ostinterpol = true;
      fastkernel = true;
      hbias = 200.0;
      wlhist = 0.05;
      wfhist = 1.0;
      std::mt19937 gen(20261121);
      std::uniform_real_distribution<double> ul(0.0, 1.0), unear(-20.0, 20.0), ufar(-100.0, 120.0);
      for (int k = 1; k <= nhist; ++k) {
         if (k == half + 1) {
            nflmda1 = nflmda;
            fli01 = fli0;
         }
         lmdaavg = ul(gen);
         dedlavg = (k <= half) ? unear(gen) : ufar(gen);
         ostDeposit(10 * k);
      }
   };
   auto close = [](double a, double b) { return std::fabs(a - b) <= 1.0e-9 * std::max(1.0, std::fabs(b)); };

   deposit(401);
   REQUIRE(nflmda1 == 401);
   REQUIRE(fli01 == 201);
   REQUIRE(fli0 > 201);
   REQUIRE(nflmda - fli0 > 401 - 201);
   const std::vector<double> mean1 = fsamplemean, wt1 = fsamplewt;

   // a restart rebuilds the same deposits on the grown grid
   buildKernels();
   for (int i = 1; i <= nlmda; ++i) {
      CAPTURE(i);
      REQUIRE((fsamplewt[i] > 0.0) == (wt1[i] > 0.0));
      REQUIRE(close(fsamplemean[i], mean1[i]));
   }

   // a grid that never grows
   deposit(1001);
   REQUIRE(nflmda == 1001);
   for (int i = 1; i <= nlmda; ++i) {
      CAPTURE(i);
      REQUIRE((fsamplewt[i] > 0.0) == (wt1[i] > 0.0));
      REQUIRE(close(fsamplemean[i], mean1[i]));
   }
}

// Each torsional bias sample of an OST run keeps the g kernel bias that drove
// its step, from the history before the step adds a deposit to it
// (tbiasdyn.f:tbiasdyn, called first in dlambda.f:lmdawindyn).
TEST_CASE("EOST-tbias-vost", "[ff][eost][tbias][L2]")
{
   TestLmdaFlagGuard guard;
   TestFile fx(TINKER9_DIRSTR "/test/file/trpcage/trpcage.xyz", "trpcage.xyz");
   TestFile fk(TINKER9_DIRSTR "/test/file/trpcage/trpcage.key", "trpcage.key",
      "tbiasterm only\ntorsion-bias 3 1 2 3 2.0 180.0 2\ntorsion-bias-interval 1\nintegrator verlet\n");
   TestFile fp(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoebapro13.prm");
   TestRemoveFileOnExit fbias("trpcage.bias"), fbias2("trpcage.bias_2");
   const char* argv[] = {"dummy", "trpcage.xyz"};
   TestSession session(2, argv);
   rc_flag = calc::xyz | calc::vel | calc::mass | calc::energy | calc::grad | calc::md;
   testMdInit(300.0);
   session.init();

   for (bool interp : {false, true}) {
      CAPTURE(interp);
      double dt = 0.001;
      tinker_f_prttbiashead(&dt);

      // two intervals of four steps, the first ending in a deposit, as in
      // EOST-ostdyn
      resetost(5, 5, 4);
      use_ost = true;
      ostinterpol = interp;
      lmdaintv = 4;
      lmdanpa = 0;
      lmdanpb = 0;
      lmdanpc = 4;
      use_lmdacv = true;
      lmdacvstd = 1.0;
      lmdacvrat = 0.0;
      hbias = 1.0;
      lmdadt = 0.0;
      fastkernel = true;
      d2edl2 = 0.0;
      bdgdl = 0.0;
      bdgdfl = 0.0;
      lmdadfdl = 0.0;
      std::vector<double> gref;
      for (int istep = 1; istep <= 2 * lmdaintv; ++istep) {
         lambda = 0.5;
         dedl = 1.0;
         double g, dgdl, dgdfl;
         if (interp)
            egkernelInterpolate(g, dgdl, dgdfl);
         else
            egkernel(g, dgdl, dgdfl);
         gref.push_back(g);
         lmdaWinDyn(istep);
      }
      // both intervals settle, so each ends in a deposit
      COMPARE_INTS(nlmdahist, 2);
      tbiasAdd(tbiasTakeSamples());
      COMPARE_INTS(tbias::ntbbuf, 8);
      for (int i = 0; i < 8; ++i) {
         CAPTURE(i);
         COMPARE_REALS(tbias::tbvost[i], gref[i], 1.0e-12);
         COMPARE_REALS(tbias::tblmda[i], 0.5, 0.0);
      }
      // the deposits of steps 4 and 8 came after their samples, and the bias
      // is the g kernel alone, without the free energy term
      REQUIRE(gref[3] == 0.0);
      REQUIRE(gref[4] > 1.0e-3);
      REQUIRE(ostGBias() > gref[7] + 1.0e-3);
      REQUIRE(std::fabs(ostVBias() - ostGBias()) > 1.0e-6);
      tinker_f_savetbias();
   }
   use_ost = false;
   session.end();
}
