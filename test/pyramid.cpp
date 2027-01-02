#include "ff/pyramid.h"
#include "ff/amoeba/emplar.h"
#include "ff/atom.h"
#include "ff/dlmda.h"
#include "ff/energy.h"
#include "ff/prolate.h"
#include "seq/pyramid.h"
#include "tool/xtesthelper.h"

#include "test.h"
#include "testrt.h"
#include "tinker9.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <regex>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <tinker/detail/atoms.hh>
#include <tinker/detail/mpole.hh>
#include <tinker/detail/pyramid.hh>
#include <vector>

using namespace tinker;

// Pyramid multipole sites (pyramid.f): the cases of test_pyramid.f, each at
// the same level, run here with the tinker9 kernels. The energy cases loop
// over the measures V, H and A: the fixture keys give the references as V,
// and a symmetric center of the same V gives those of H and A (pyrmkey).
//
// The fixture keys are those of the CPU suite, less what tinker9 does not
// run: the vacuum cell dipole boundary is dropped (pme, lmda_list,
// bond_pme), and the replica fixture has a box without replicas (lmda_rep).
// Group weights are refused by tinker9 (grp, hippo_grp). lmda_list_st and
// bond_list run the fused kernels here, single topology and bond frame.
//
// The cases run the kernels the build and GPU_PACKAGE pick, sessions and
// programs alike; PYRAMID-grad-acc, -ref-acc and -dedu-acc repeat three of
// them on the OpenACC kernels of the OpenACC GPU builds, which pick CUDA.
//
// The tolerances are absolute (pyrRequireNear), without the relative slack
// of Approx. PYRAMID-ref compares with the energies and gradients of the CPU
// code in test/ref/pyramid, which test/file/pyramid/make_refs.py writes with
// Tinker testgrad on one thread from the keys pyrMeasKey makes here.

namespace {
const std::string kDir = TINKER9_DIRSTR "/test/file/pyramid/";
const char kMeas[] = {'V', 'H', 'A'};
const char* kKey = "test_pyramid.key";
// the terms left on alone, as make_refs.py has them
const char* kRepelOnly = "multipoleterm  none\npolarizeterm  none\nchgtrnterm  none\nchgflxterm  none\n";
const char* kPolarOnly = "multipoleterm  none\n";
// settings of the references that make the errors of the Ewald sums small, as make_refs.py has them
const char* kTight = "ewald-eps  1.0D-10\npme-density  5.0\n";

// |a - b| <= eps, with no relative margin
#define PYR_REQUIRE_NEAR(a, b, eps)                         \
   do {                                                     \
      const double pyr_a = (a), pyr_b = (b);                \
      INFO(#a " = " << pyr_a << ", " #b " = " << pyr_b);    \
      REQUIRE(std::fabs(pyr_a - pyr_b) <= (eps));           \
   } while (0)

void pyrRequireNear(const std::vector<double>& a, const std::vector<double>& b, double eps)
{
   REQUIRE(a.size() == b.size());
   for (size_t k = 0; k < a.size(); ++k) {
      INFO(k);
      PYR_REQUIRE_NEAR(a[k], b[k], eps);
   }
}

std::string readText(const std::string& path)
{
   std::ifstream f(path);
   REQUIRE(f.good());
   std::stringstream ss;
   ss << f.rdbuf();
   return ss.str();
}

// The H and A references of a symmetric (C3v) center with volume measure v:
// v = (3 sqrt3/2) h (1 - h^2) on h < 1/sqrt3, and A = (2/3) atan2(v, -D) with
// D = (9 h^2 - 1)/2, in degrees (pyrmkey).
double pyrRefFromV(double v, char meas)
{
   if (meas == 'V')
      return v;
   const double c = 1.5 * std::sqrt(3.0);
   double h = v / c;
   for (int it = 0; it < 100; ++it) {
      double fh = c * h * (1 - h * h) - v;
      double dh = c * (1 - 3 * h * h);
      h -= fh / dh;
   }
   if (meas == 'H')
      return h;
   double d = (9 * h * h - 1) / 2;
   return (2.0 / 3.0) * std::atan2(v, -d) * 180 / M_PI;
}

// The text of a fixture key with each "pyramid T vref" line given measure
// meas; a PYRAMID line of another form fails, and so does an H or A key with
// none to convert.
std::string pyrMeasKey(const std::string& key, char meas)
{
   std::istringstream in(readText(kDir + key + ".key"));
   std::ostringstream out;
   const std::regex re(R"(^\s*pyramid\s+(\d+)\s+([0-9.eE+-]+)\s*$)", std::regex::icase);
   const std::regex word(R"(^\s*pyramid(\s.*)?$)", std::regex::icase);
   std::string line;
   int nconv = 0;
   while (std::getline(in, line)) {
      std::smatch m;
      bool match = std::regex_match(line, m, re);
      if (not match and std::regex_match(line, word)) {
         INFO(key + ".key: " + line);
         FAIL("not a \"pyramid type value\" line");
      }
      if (meas != 'V' and match) {
         double v = std::stod(m[2].str());
         char buf[128];
         std::snprintf(buf, sizeof(buf), "pyramid %8s %16.10f  %c", m[1].str().c_str(), pyrRefFromV(v, meas), meas);
         out << buf << "\n";
         ++nconv;
      } else {
         out << line << "\n";
      }
   }
   if (meas != 'V') {
      INFO(key);
      REQUIRE(nconv > 0);
   }
   return out.str();
}

// The files of one fixture in the current directory: its coordinates, the
// parameter files of the suite, and its key with measure meas and any extra
// lines.
struct PyrFiles
{
   std::string xyzname;
   TestFile fxyz, fprm1, fprm2, fprm3, fkey;
   PyrFiles(const std::string& base, const std::string& key, char meas, const std::string& extra = "")
      : xyzname(base + ".xyz")
      , fxyz(kDir + base + ".xyz", base + ".xyz")
      , fprm1(kDir + "pyramid.prm")
      , fprm2(kDir + "pyramid_kw.prm")
      , fprm3(kDir + "ammonia.prm")
      , fkey("", kKey, pyrMeasKey(key, meas) + extra)
   {}
};

// A session of one fixture, started with rc_flag set to flags.
struct PyrSession
{
   PyrFiles files;
   const char* argv[4];
   TestSession session;
   PyrSession(const std::string& base, const std::string& key, char meas, int flags, const std::string& extra = "",
      bool acc = false)
      : files(base, key, meas, extra)
      , argv{"dummy", files.xyzname.c_str(), "-k", kKey}
      , session(4, argv)
   {
      rc_flag = flags;
      // with acc the OpenACC kernels of a build that has them, which would
      // otherwise run the kernels its platform picks
      if (acc)
         session.useAccKernels();
      session.init();
      // every fixture has sites, and the device has all of them
      REQUIRE(pyramidOn());
      REQUIRE(npyrsite == pyramid::npyr);
   }
};

const int kFlags = calc::xyz | calc::mass | calc::energy | calc::grad | calc::virial;

std::string caseName(const char* what, const std::string& key, char meas)
{
   return std::string(what) + " " + key + " " + meas;
}

// The energy, and the gradient in the interleaved layout.
double energyGradient(std::vector<double>& g)
{
   energy(calc::energy | calc::grad | calc::virial);
   copyGradientFlat(calc::grad, g);
   return esum;
}

// Host copies of the coordinates in the precision of the kernels.
struct HostXyz
{
   std::vector<real> x, y, z;
   HostXyz()
      : x(atoms::x, atoms::x + n)
      , y(atoms::y, atoms::y + n)
      , z(atoms::z, atoms::z + n)
   {}
   real* c(int q)
   {
      return q == 0 ? x.data() : q == 1 ? y.data() : z.data();
   }
};

real hostU(const PyrSite& s, HostXyz& h, real (*dudr)[3] = nullptr)
{
   real u, dst, d[4][3];
   pyrMeasure(s, h.x.data(), h.y.data(), h.z.data(), u, dudr ? dudr : d, dst);
   return u;
}

// The output of a tinker9 program run, and its exit status in \c status.
std::string runTinker9(const std::string& args, int& status)
{
   const std::string log = "test_pyramid.log";
   TestRemoveFileOnExit rm(log);
   const std::string cmd = std::string(TINKER9_BINDIRSTR) + "/tinker9 " + args + " > " + log + " 2>&1";
   int rc = std::system(cmd.c_str());
   status = WIFEXITED(rc) ? WEXITSTATUS(rc) : -1;
   return readText(log);
}

// The output of a tinker9 program run that has to succeed; an uncaught
// exception also leaves the status 0.
std::string runTinker9Ok(const std::string& args)
{
   int status;
   std::string out = runTinker9(args, status);
   INFO(out);
   REQUIRE(status == 0);
   REQUIRE(out.find("Terminating") == std::string::npos);
   return out;
}
}

//====================================================================//
//              Energies and their derivatives, each measure          //
//====================================================================//

namespace {
// test_pyramid_grad: the analytic gradient against central differences of
// the energy and, for a free system, the virial against r x g.
// The gradient is the same without the virial and with the gradient alone.
// \c scale loosens the single precision tolerances.
void pyramidGrad(bool acc, const char* key, const char* base, bool dovir, double scale = 1, const char* extra = "")
{
   for (char meas : kMeas) {
      INFO(caseName("grad", key, meas) + " " + extra);
      TestLmdaFlagReset lmdaReset;
      FdTestOptions opts;
      opts.analyt = true;
      opts.numer = true;
      // single precision energies leave the central differences noisy to
      // about 0.1 at this step, pyramid sites or not; the double precision
      // builds check to 1e-5
      opts.eps = testGetEps(2.0e-3, 1.0e-5);
      PyrSession ps(base, key, meas, testgradFlags(opts) | calc::virial, extra, acc);
      auto r = testgradEvaluate(opts);
      const double eps = testGetEpsAcc(scale * 1.0e-1, scale * 2.0e-1, 1.0e-5);
      pyrRequireNear(r.ganlyt, r.gnumer, eps);

      std::vector<double> g, ge, gg;
      energyGradient(g);
      energy(calc::energy | calc::grad);
      copyGradientFlat(calc::grad, ge);
      energy(calc::grad);
      copyGradientFlat(calc::grad, gg);
      pyrRequireNear(ge, g, testGetEps(1.0e-4, 1.0e-10));
      pyrRequireNear(gg, g, testGetEps(1.0e-4, 1.0e-10));

      if (dovir) {
         energyGradient(g);
         double vnum[9] = {};
         for (int i = 0; i < n; ++i) {
            double pos[3] = {atoms::x[i], atoms::y[i], atoms::z[i]};
            for (int j = 0; j < 3; ++j)
               for (int k = 0; k < 3; ++k)
                  vnum[3 * j + k] += 0.5 * (pos[k] * g[3 * i + j] + pos[j] * g[3 * i + k]);
         }
         for (int j = 0; j < 9; ++j)
            PYR_REQUIRE_NEAR(vir[j], vnum[j], testGetEps(scale * 1.0e-3, 1.0e-6));
      }
   }
}

// The energy and gradient against those of the CPU code (make_refs.py). The CPU code has the Gaussian Ewald split only,
// so prolates differ from it by the errors of the two meshes.
void pyramidRef(bool acc, const char* name, const char* base, const char* key, const std::string& extra = "")
{
   bool prolate = false;
   for (char meas : kMeas) {
      INFO(caseName("ref", name, meas));
      TestReference ref(std::string(TINKER9_DIRSTR "/test/ref/pyramid/") + name + "_" + meas + ".txt");
      PyrSession ps(base, key, meas, kFlags, extra + kTight, acc);
      prolate = useProlate();
      std::vector<double> g;
      double e = energyGradient(g);
      REQUIRE(ref.getGradientCount() == n);
      const double(*rg)[3] = ref.getGradient();
      std::vector<double> gref(&rg[0][0], &rg[0][0] + 3 * n);
      PYR_REQUIRE_NEAR(e, ref.getEnergy(), testGetEps(5.0e-4, prolate ? 2.0e-4 : 1.0e-6));
      pyrRequireNear(g, gref, testGetEpsAcc(5.0e-3, 1.0e-2, prolate ? 2.0e-4 : 1.0e-6));
   }
   if (prolate)
      pyramidRef(acc, name, base, key, extra + "ewald-split gaussian\n");
}

// test_pyramid_dedu: the derivative of the energy with u at each site,
// summed over the terms, against central differences in the testing offset.
void pyramidDedu(bool acc, const char* key)
{
   for (char meas : kMeas) {
      INFO(caseName("dedu", key, meas));
      TestLmdaFlagReset lmdaReset;
      PyrSession ps("clus", key, meas, kFlags, "", acc);
      REQUIRE(pyramid::npyr == 13);
      for (int i = 0; i < n; ++i)
         pyramid::pyrdedu[i] = 0;
      pyramid::pyrsave = 1;
      std::vector<double> g;
      energyGradient(g);
      pyramid::pyrsave = 0;
      const double h = testGetEps(1.0e-3, 1.0e-5);
      for (int ii = 0; ii < pyramid::npyr; ++ii) {
         int i = pyramid::ipyr[ii] - 1;
         pyramid::pyrudel[i] = h;
         pyramidUdelChanged();
         double ep = evaluateEnergy();
         pyramid::pyrudel[i] = -h;
         pyramidUdelChanged();
         double em = evaluateEnergy();
         pyramid::pyrudel[i] = 0;
         pyramidUdelChanged();
         INFO(i + 1);
         PYR_REQUIRE_NEAR(pyramid::pyrdedu[i], (ep - em) / (2 * h), testGetEpsAcc(2.0e-2, 4.0e-2, 1.0e-6));
      }
   }
}

// test_pyramid_perm: atoms 6 and 7 swapped give the same energy and gradient.
void pyramidPerm(const char* key)
{
   static const int map[7] = {1, 2, 3, 4, 5, 7, 6};
   for (char meas : kMeas) {
      INFO(caseName("perm", key, meas));
      std::vector<double> g1, g2;
      double e1, e2;
      {
         PyrSession ps("clus", key, meas, kFlags);
         e1 = energyGradient(g1);
      }
      {
         PyrSession ps("clus_perm", key, meas, kFlags);
         e2 = energyGradient(g2);
      }
      PYR_REQUIRE_NEAR(e2, e1, testGetEps(2.0e-4, 1.0e-10));
      std::vector<double> gm(g2);
      for (int i = 0; i < 7; ++i)
         for (int j = 0; j < 3; ++j)
            gm[3 * i + j] = g2[3 * (map[i] - 1) + j];
      pyrRequireNear(gm, g1, testGetEps(2.0e-4, 1.0e-10));
   }
}

// test_pyramid_ammonia: renumbered ammonias give the same energy and
// gradient; u flips sign with a reversed triple, and the x-axis atom moves
// only when the triple atom 1 is one of three equivalent atoms.
void pyramidAmmonia(const char* key)
{
   static const int ic[3] = {1, 5, 9};
   static const int map[2][12] = {{9, 11, 10, 12, 5, 6, 8, 7, 1, 4, 3, 2}, {12, 11, 9, 10, 4, 2, 3, 1, 8, 6, 7, 5}};
   static const int usgn[2][3] = {{-1, -1, 1}, {1, -1, 1}};
   static const bool xmove[2][3] = {{true, false, false}, {true, false, false}};
   for (char meas : kMeas) {
      INFO(caseName("ammonia", key, meas));
      std::vector<double> g1, g2;
      double e1, u1[3];
      int xat[3];
      {
         PyrSession ps("ammonia", key, meas, kFlags);
         REQUIRE(n == 12);
         REQUIRE(pyramid::npyr == 12);
         e1 = energyGradient(g1);
         HostXyz h;
         for (int k = 0; k < 3; ++k) {
            u1[k] = hostU(pyramidSiteFromFortran(ic[k] - 1), h);
            xat[k] = pyramid::pyrtri[3 * (ic[k] - 1)];
         }
      }
      for (int ip = 0; ip < 2; ++ip) {
         INFO(ip + 1);
         PyrSession ps("ammonia_perm" + std::to_string(ip + 1), key, meas, kFlags);
         REQUIRE(n == 12);
         double e2 = energyGradient(g2);
         std::vector<double> gm(g2);
         for (int i = 0; i < n; ++i)
            for (int j = 0; j < 3; ++j)
               gm[3 * i + j] = g2[3 * (map[ip][i] - 1) + j];
         PYR_REQUIRE_NEAR(e2, e1, testGetEps(2.0e-4, 1.0e-10));
         pyrRequireNear(gm, g1, testGetEps(2.0e-4, 1.0e-10));
         HostXyz h;
         for (int k = 0; k < 3; ++k) {
            int jc = map[ip][ic[k] - 1];
            double u = hostU(pyramidSiteFromFortran(jc - 1), h);
            PYR_REQUIRE_NEAR(u, usgn[ip][k] * u1[k], testGetEps(1.0e-5, 1.0e-12));
            bool moved = pyramid::pyrtri[3 * (jc - 1)] != map[ip][xat[k] - 1];
            REQUIRE(moved == xmove[ip][k]);
         }
      }
   }
}

// test_pyramid_mirror: the mirror image of the cluster has the same local
// multipoles at its chiral center, the same energy and the mirrored gradient.
void pyramidMirror(const char* key)
{
   for (char meas : kMeas) {
      INFO(caseName("mirror", key, meas));
      std::vector<double> g1, g2;
      double e1, e2, p1[13];
      int ic = -1;
      {
         PyrSession ps("clus", key, meas, kFlags);
         for (int i = 0; i < n; ++i)
            if (atoms::type[i] == 422)
               ic = i;
         REQUIRE(ic >= 0);
         for (int j = 0; j < 13; ++j)
            p1[j] = mpole::pole[13 * ic + j];
         e1 = energyGradient(g1);
      }
      {
         PyrSession ps("clus_mirror", key, meas, kFlags);
         for (int j = 0; j < 13; ++j)
            PYR_REQUIRE_NEAR(mpole::pole[13 * ic + j], p1[j], 1.0e-14);
         e2 = energyGradient(g2);
      }
      // the session has ended, so n is no longer the atom count
      for (size_t i = 0; i < g2.size(); i += 3)
         g2[i] = -g2[i];
      PYR_REQUIRE_NEAR(e2, e1, testGetEps(2.0e-4, 1.0e-10));
      pyrRequireNear(g2, g1, testGetEps(2.0e-3, 1.0e-8));
   }
}

// test_pyramid_lmda: the lambda derivatives against central differences in
// lambda, in the polarization topology of the fixture; the second and force
// derivatives exist only in dual topology.
void pyramidLmda(const char* key, bool dual)
{
   for (char meas : kMeas) {
      INFO(caseName("lmda", key, meas));
      TestLmdaFlagReset lmdaReset;
      FdTestOptions opts;
      opts.analyt = true;
      opts.numer = true;
      // a larger lambda step in single precision, as testlmda.cpp takes
      opts.eps = testGetEps(1.0e-2, 1.0e-4);
      PyrSession ps("clus", key, meas, testlmdaFlags(opts));
      REQUIRE(use_epdt == dual);
      // the second and force derivatives are built in dual topology
      REQUIRE(use_d2lmda == dual);
      auto r = testlmdaEvaluate(opts);
      for (int k = 0; k < 4; ++k)
         PYR_REQUIRE_NEAR(r.dedl[k], r.ndedl[k], testGetEps(5.0e-2, 1.0e-4));
      if (dual) {
         for (int k = 0; k < 4; ++k)
            PYR_REQUIRE_NEAR(r.d2edl2[k], r.nd2edl2[k], testGetEps(5.0e-1, 5.0e-4));
         pyrRequireNear(r.dfdl, r.ndfdl, testGetEps(1.0e-1, 1.0e-4));
         for (int k = 0; k < 9; ++k)
            PYR_REQUIRE_NEAR(r.dvirdl[k], r.ndvirdl[k], testGetEps(5.0e-1, 5.0e-4));
      }
   }
}

// test_pyramid_vir: the analytical virial of a periodic fixture against the
// one from central differences in the lattice vectors.
void pyramidVir(const char* key)
{
   for (char meas : kMeas) {
      INFO(caseName("vir", key, meas));
      TestLmdaFlagReset lmdaReset;
      PyrSession ps("clus", key, meas, testvirFlags());
      auto r = testvirEvaluate();
      REQUIRE(r.numer);
      for (int j = 0; j < 9; ++j)
         PYR_REQUIRE_NEAR(r.vanlyt[j], r.vnumer[j], testGetEps(5.0e-2, 1.0e-2));
   }
}
}

namespace {
void pyramidGradCases(bool acc)
{
   pyramidGrad(acc, "vac", "clus", true);
   pyramidGrad(acc, "pme", "clus", false);
   pyramidGrad(acc, "list", "clus", false);
   pyramidGrad(acc, "hippo", "clus", false);
   pyramidGrad(acc, "aplus", "clus", true);
   pyramidGrad(acc, "aplus_pme", "clus", false);
   pyramidGrad(acc, "vac", "chiral", true);
   pyramidGrad(acc, "exf", "clus", true, 3);
   pyramidGrad(acc, "ammonia", "ammonia", true);
   pyramidGrad(acc, "bond", "clus", true);
   pyramidGrad(acc, "bond_pme", "clus", false);
   pyramidGrad(acc, "bond_hippo", "clus", false);
   pyramidGrad(acc, "bond_aplus", "clus", true);
   pyramidGrad(acc, "ammonia_bond", "ammonia", true);
   pyramidGrad(acc, "hippo", "clus", false, 1, kRepelOnly);
   pyramidGrad(acc, "vac", "clus", true, 1, kPolarOnly);
}
}

TEST_CASE("PYRAMID-grad", "[ff][pyramid][L3]")
{
   pyramidGradCases(false);
}

namespace {
void pyramidRefCases(bool acc)
{
   pyramidRef(acc, "vac", "clus", "vac");
   pyramidRef(acc, "pme", "clus", "pme");
   pyramidRef(acc, "list", "clus", "list");
   pyramidRef(acc, "hippo", "clus", "hippo");
   pyramidRef(acc, "aplus", "clus", "aplus");
   pyramidRef(acc, "aplus_pme", "clus", "aplus_pme");
   pyramidRef(acc, "chiral_vac", "chiral", "vac");
   pyramidRef(acc, "exf", "clus", "exf");
   pyramidRef(acc, "ammonia", "ammonia", "ammonia");
   pyramidRef(acc, "bond", "clus", "bond");
   pyramidRef(acc, "bond_pme", "clus", "bond_pme");
   pyramidRef(acc, "bond_list", "clus", "bond_list");
   pyramidRef(acc, "bond_hippo", "clus", "bond_hippo");
   pyramidRef(acc, "bond_aplus", "clus", "bond_aplus");
   pyramidRef(acc, "ammonia_bond", "ammonia", "ammonia_bond");
   pyramidRef(acc, "hippo_repel", "clus", "hippo", kRepelOnly);
   pyramidRef(acc, "vac_polar", "clus", "vac", kPolarOnly);
}
}

TEST_CASE("PYRAMID-ref", "[ff][pyramid][L2]")
{
   pyramidRefCases(false);
}

namespace {
void pyramidDeduCases(bool acc)
{
   pyramidDedu(acc, "vac");
   pyramidDedu(acc, "pme");
   pyramidDedu(acc, "hippo");
   pyramidDedu(acc, "aplus");
   pyramidDedu(acc, "exf");
   pyramidDedu(acc, "bond");
   pyramidDedu(acc, "bond_hippo");
   pyramidDedu(acc, "bond_aplus");
}
}

TEST_CASE("PYRAMID-dedu", "[ff][pyramid][L3]")
{
   pyramidDeduCases(false);
}

// The same on the OpenACC kernels in the OpenACC GPU builds, whose platform
// picks the CUDA ones by default; the host OpenACC build runs them already.
#if TINKER_GPULANG_OPENACC
TEST_CASE("PYRAMID-grad-acc", "[ff][pyramid][L3]")
{
   pyramidGradCases(true);
}

TEST_CASE("PYRAMID-ref-acc", "[ff][pyramid][L2]")
{
   pyramidRefCases(true);
}

TEST_CASE("PYRAMID-dedu-acc", "[ff][pyramid][L3]")
{
   pyramidDeduCases(true);
}
#endif

TEST_CASE("PYRAMID-perm", "[ff][pyramid][L1]")
{
   pyramidPerm("vac");
   pyramidPerm("bond");
}

TEST_CASE("PYRAMID-ammonia", "[ff][pyramid][L1]")
{
   pyramidAmmonia("ammonia");
   pyramidAmmonia("ammonia_bond");
}

TEST_CASE("PYRAMID-mirror", "[ff][pyramid][L1]")
{
   pyramidMirror("vac");
   pyramidMirror("hippo");
   pyramidMirror("aplus");
   pyramidMirror("bond");
   pyramidMirror("bond_hippo");
}

// test_pyramid_bond: the bond frame of each bond site, z from the site to
// its center, y the plane frame y and x the plane normal less its z part,
// and the frame derivatives against central differences of the axes.
TEST_CASE("PYRAMID-bond", "[ff][pyramid][L1]")
{
   for (char meas : kMeas) {
      INFO(meas);
      PyrSession ps("clus", "bond", meas, kFlags);
      HostXyz h;
      int nb = 0;
      double worst = 0;
      const double eps = testGetEps(1.0e-3, 1.0e-6);
      for (int ii = 0; ii < pyramid::npyr; ++ii) {
         int i = pyramid::ipyr[ii] - 1;
         if (not pyramid::pyrbnd[i])
            continue;
         ++nb;
         PyrSite s = pyramidSiteFromFortran(i);
         real ab[3][3], a[3][3];
         PyrFrameWork wk, wk0;
         pyrFrame(s, h.x.data(), h.y.data(), h.z.data(), ab, wk);
         int j = s.cen;
         double zb[3] = {h.x[j] - h.x[i], h.y[j] - h.y[i], h.z[j] - h.z[i]};
         double rn = std::sqrt(zb[0] * zb[0] + zb[1] * zb[1] + zb[2] * zb[2]);
         for (int q = 0; q < 3; ++q)
            zb[q] /= rn;
         PyrSite sp = s;
         sp.bnd = 0;
         pyrFrame(sp, h.x.data(), h.y.data(), h.z.data(), a, wk0);
         int k = s.tri[0], l = s.tri[1], m = s.tri[2];
         double b[3] = {h.x[l] - h.x[k], h.y[l] - h.y[k], h.z[l] - h.z[k]};
         double c[3] = {h.x[m] - h.x[k], h.y[m] - h.y[k], h.z[m] - h.z[k]};
         double nv[3] = {b[1] * c[2] - b[2] * c[1], b[2] * c[0] - b[0] * c[2], b[0] * c[1] - b[1] * c[0]};
         double dot = nv[0] * zb[0] + nv[1] * zb[1] + nv[2] * zb[2];
         double xb[3];
         for (int q = 0; q < 3; ++q)
            xb[q] = nv[q] - dot * zb[q];
         rn = std::sqrt(xb[0] * xb[0] + xb[1] * xb[1] + xb[2] * xb[2]);
         for (int q = 0; q < 3; ++q) {
            PYR_REQUIRE_NEAR(ab[2][q], zb[q], testGetEps(1.0e-6, 1.0e-12));
            PYR_REQUIRE_NEAR(ab[1][q], a[1][q], testGetEps(1.0e-6, 1.0e-12));
            PYR_REQUIRE_NEAR(ab[0][q], xb[q] / rn, testGetEps(1.0e-6, 1.0e-12));
         }
         int iat[4] = {s.tri[0], s.tri[1], s.tri[2], s.cen};
         for (int sl = 0; sl < 4; ++sl) {
            for (int q = 0; q < 3; ++q) {
               real da[3][3], ap[3][3], am[3][3];
               pyrFrameDeriv(s, wk, sl, q, da);
               real* cq = h.c(q);
               real save = cq[iat[sl]];
               cq[iat[sl]] = save + eps;
               pyrFrame(s, h.x.data(), h.y.data(), h.z.data(), ap, wk0);
               cq[iat[sl]] = save - eps;
               pyrFrame(s, h.x.data(), h.y.data(), h.z.data(), am, wk0);
               cq[iat[sl]] = save;
               for (int ax = 0; ax < 3; ++ax)
                  for (int l2 = 0; l2 < 3; ++l2)
                     worst = std::fmax(worst, std::fabs((ap[ax][l2] - am[ax][l2]) / (2 * eps) - da[ax][l2]));
            }
         }
      }
      REQUIRE(nb == 8);
      PYR_REQUIRE_NEAR(worst, 0, testGetEps(1.0e-2, 1.0e-7));
   }
}

// test_pyramid_frame: plane frame lines for every neighbor type match the
// plane frame default, and the last of contradicting frame lines wins.
TEST_CASE("PYRAMID-frame", "[ff][pyramid][L1]")
{
   for (char meas : kMeas) {
      INFO(meas);
      std::vector<double> g;
      double e1, e2;
      {
         PyrSession ps("clus", "vac", meas, kFlags);
         e1 = energyGradient(g);
      }
      {
         PyrSession ps("clus", "frame_type", meas, kFlags);
         e2 = energyGradient(g);
         for (int i = 0; i < n; ++i)
            REQUIRE(not pyramid::pyrbnd[i]);
      }
      PYR_REQUIRE_NEAR(e2, e1, testGetEps(2.0e-4, 1.0e-10));
      std::vector<int> bsave;
      {
         PyrSession ps("clus", "bond", meas, kFlags);
         e1 = energyGradient(g);
         bsave.assign(pyramid::pyrbnd, pyramid::pyrbnd + n);
      }
      {
         PyrSession ps("clus", "frame_order", meas, kFlags);
         e2 = energyGradient(g);
         for (int i = 0; i < n; ++i)
            REQUIRE((pyramid::pyrbnd[i] != 0) == (bsave[i] != 0));
      }
      PYR_REQUIRE_NEAR(e2, e1, testGetEps(2.0e-4, 1.0e-10));
   }
}

// test_pyramid_rot: a rigid rotation of the free cluster keeps its energy.
TEST_CASE("PYRAMID-rot", "[ff][pyramid][L1]")
{
   for (char meas : kMeas) {
      INFO(meas);
      PyrSession ps("clus", "vac", meas, kFlags);
      double e1 = evaluateEnergy();
      double c = std::cos(0.7), s = std::sin(0.7);
      for (int i = 0; i < n; ++i) {
         double xi = atoms::x[i], yi = atoms::y[i], zi = atoms::z[i];
         atoms::x[i] = c * xi - s * yi;
         atoms::y[i] = s * c * xi + c * c * yi - s * zi;
         atoms::z[i] = s * s * xi + s * c * yi + c * zi;
      }
      syncXyzFromHost();
      double e2 = evaluateEnergy();
      PYR_REQUIRE_NEAR(e2, e1, testGetEps(2.0e-4, 1.0e-9));
   }
}

// test_pyramid_scan: the N of a methylamine moved along the normal of its
// neighbor plane through planar to the mirror side, with a smooth energy.
TEST_CASE("PYRAMID-scan", "[ff][pyramid][L3]")
{
   for (char meas : kMeas) {
      INFO(meas);
      PyrSession ps("meth", "vac", meas, kFlags);
      auto at = [](int i, int q) -> double& {
         return q == 0 ? atoms::x[i - 1] : q == 1 ? atoms::y[i - 1] : atoms::z[i - 1];
      };
      double a[3], b[3], cn[3];
      for (int q = 0; q < 3; ++q) {
         a[q] = at(6, q) - at(1, q);
         b[q] = at(7, q) - at(1, q);
      }
      cn[0] = a[1] * b[2] - a[2] * b[1];
      cn[1] = a[2] * b[0] - a[0] * b[2];
      cn[2] = a[0] * b[1] - a[1] * b[0];
      double rn = std::sqrt(cn[0] * cn[0] + cn[1] * cn[1] + cn[2] * cn[2]);
      double h = 0;
      for (int q = 0; q < 3; ++q) {
         cn[q] /= rn;
         h += (at(2, q) - at(1, q)) * cn[q];
      }
      double p0[3] = {at(2, 0), at(2, 1), at(2, 2)};
      const int nstep = 120;
      double step = 2 * h / nstep;
      std::vector<double> e(nstep + 1);
      for (int k = 0; k <= nstep; ++k) {
         for (int q = 0; q < 3; ++q)
            at(2, q) = p0[q] - k * step * cn[q];
         syncXyzFromHost();
         e[k] = evaluateEnergy();
      }
      double d2max = 0;
      for (int k = 1; k < nstep; ++k)
         d2max = std::fmax(d2max, std::fabs(e[k + 1] - 2 * e[k] + e[k - 1]));
      PYR_REQUIRE_NEAR(d2max, 0, 1.0e-3);
   }
}

#if TINKER_GPULANG_CUDA
TEST_CASE("PYRAMID-grad-lambda", "[ff][pyramid][lambda][L3]")
{
   pyramidGrad(false, "lmda", "clus", true);
   pyramidGrad(false, "hippo_lmda", "clus", false);
   pyramidGrad(false, "aplus_lmda", "clus", false);
   pyramidGrad(false, "lmda_list", "clus", false);
   pyramidGrad(false, "lmda_list_st", "clus", false);
   pyramidGrad(false, "hippo_lmda_st", "clus", false);
   pyramidGrad(false, "lmda_rep", "clus", false);
   pyramidGrad(false, "lmda_exf", "clus", true, 3);
   pyramidGrad(false, "bond_lmda", "clus", true);
   pyramidGrad(false, "cflux_lmda", "clus", false);
}

// the references are Tinker's, which has no dual topology electrostatics
static const char* const kSingle = "ele-singletopo\n";
TEST_CASE("PYRAMID-ref-lambda", "[ff][pyramid][lambda][L2]")
{
   pyramidRef(false, "lmda", "clus", "lmda", kSingle);
   pyramidRef(false, "hippo_lmda", "clus", "hippo_lmda");
   pyramidRef(false, "aplus_lmda", "clus", "aplus_lmda");
   pyramidRef(false, "lmda_list", "clus", "lmda_list", kSingle);
   pyramidRef(false, "lmda_list_st", "clus", "lmda_list_st");
   pyramidRef(false, "hippo_lmda_st", "clus", "hippo_lmda_st");
   pyramidRef(false, "lmda_rep", "clus", "lmda_rep", kSingle);
   pyramidRef(false, "lmda_exf", "clus", "lmda_exf", kSingle);
   pyramidRef(false, "bond_lmda", "clus", "bond_lmda", kSingle);
   pyramidRef(false, "cflux_lmda", "clus", "cflux_lmda");
}

TEST_CASE("PYRAMID-dedu-lambda", "[ff][pyramid][lambda][L3]")
{
   pyramidDedu(false, "lmda");
   pyramidDedu(false, "hippo_lmda");
   pyramidDedu(false, "aplus_lmda");
   pyramidDedu(false, "lmda_list");
   pyramidDedu(false, "lmda_exf");
   pyramidDedu(false, "cflux_lmda");
}

TEST_CASE("PYRAMID-lmda", "[ff][pyramid][lambda][L3]")
{
   pyramidLmda("lmda", true);
   pyramidLmda("hippo_lmda", true);
   pyramidLmda("aplus_lmda", true);
   pyramidLmda("lmda_list", true);
   pyramidLmda("lmda_list_st", false);
   pyramidLmda("lmda_rep", true);
   pyramidLmda("hippo_lmda_st", false);
   pyramidLmda("lmda_exf", true);
   pyramidLmda("bond_lmda", true);
   pyramidLmda("cflux_lmda", true);
}

TEST_CASE("PYRAMID-vir-lambda", "[ff][pyramid][lambda][L3]")
{
   pyramidVir("hippo_lmda");
   pyramidVir("aplus_lmda");
   pyramidVir("cflux_lmda");
}
#endif

TEST_CASE("PYRAMID-vir", "[ff][pyramid][L3]")
{
   pyramidVir("pme");
   pyramidVir("hippo");
   pyramidVir("aplus_pme");
}

//====================================================================//
//                 Measures, keywords and invalid input               //
//====================================================================//

// test_pyramid_meas: the measures at the four centers of the cluster against
// independent values, each neighbor site equal in size to its center, and
// du/dr against central differences, with the host routines the kernels use.
TEST_CASE("PYRAMID-meas", "[ff][pyramid][L1]")
{
   static const int cen[4] = {2, 9, 15, 20};
   static const double qval[3][4] = {{-0.7879338948, -0.1175668915, -0.5763871768, -0.6986568977},
      {-0.3442429134, -0.0453670763, -0.2349065624, -0.2945957114},
      {-61.6474586126, -8.9944283590, -44.3064482525, -54.0950272590}};
   PyrSession ps("clus", "vac", 'V', kFlags);
   HostXyz h;
   const double eps = testGetEps(1.0e-3, 1.0e-6);
   for (int im = 0; im < 3; ++im) {
      INFO(kMeas[im]);
      auto site = [&](int i) {
         PyrSite s = pyramidSiteFromFortran(i);
         s.meas = im;
         s.qref = 1;
         return s;
      };
      double fac = im == PYR_A ? 180 / M_PI : 1;
      for (int k = 0; k < 4; ++k)
         PYR_REQUIRE_NEAR(fac * hostU(site(cen[k] - 1), h), qval[im][k], fac * testGetEps(1.0e-5, 1.0e-9));
      double wperm = 0, worst = 0;
      for (int ii = 0; ii < pyramid::npyr; ++ii) {
         int i = pyramid::ipyr[ii] - 1;
         PyrSite s = site(i);
         real dudr[4][3];
         double u = hostU(s, h, dudr);
         double uc = hostU(site(s.cen), h);
         wperm = std::fmax(wperm, std::fabs(std::fabs(u) - std::fabs(uc)));
         int iat[4] = {s.tri[0], s.tri[1], s.tri[2], s.cen};
         for (int sl = 0; sl < 4; ++sl) {
            for (int q = 0; q < 3; ++q) {
               real* cq = h.c(q);
               real save = cq[iat[sl]];
               cq[iat[sl]] = save + eps;
               double up = hostU(s, h);
               cq[iat[sl]] = save - eps;
               double um = hostU(s, h);
               cq[iat[sl]] = save;
               worst = std::fmax(worst, std::fabs((up - um) / (2 * eps) - dudr[sl][q]));
            }
         }
      }
      PYR_REQUIRE_NEAR(wperm, 0, testGetEps(1.0e-5, 1.0e-12));
      PYR_REQUIRE_NEAR(worst, 0, testGetEps(1.0e-2, 1.0e-8));
   }
}

// The frame atoms of torque.f, which the device finds from the triple and
// the center (pyrSiteForce), in the plane and bond frames.
TEST_CASE("PYRAMID-frame-atoms", "[ff][pyramid][L1]")
{
   for (const char* key : {"vac", "bond"}) {
      INFO(key);
      PyrSession ps("clus", key, 'V', kFlags);
      for (int ii = 0; ii < pyramid::npyr; ++ii) {
         int i = pyramid::ipyr[ii] - 1;
         INFO(i + 1);
         PyrSite s = pyramidSiteFromFortran(i);
         int iz = (s.cen == s.atom) ? s.tri[0] : s.cen;
         REQUIRE(iz == mpole::zaxis[i] - 1);
         REQUIRE(s.tri[1] == mpole::xaxis[i] - 1);
         REQUIRE(s.tri[2] == std::abs(mpole::yaxis[i]) - 1);
      }
   }
}

// test_pyramid_fold: the ammonia hydrogens at a tilt beta from 90 degrees
// (planar) to 20 degrees; |u| grows at every step with H and A but not V,
// and |H| = cos(beta).
TEST_CASE("PYRAMID-fold", "[ff][pyramid][L1]")
{
   PyrSession ps("clus", "vac", 'V', kFlags);
   const int ic = 14;
   REQUIRE(pyramid::pyrcen[ic] == ic + 1);
   HostXyz h;
   const double rb = 1.01;
   double worst = 0;
   for (int im = 0; im < 3; ++im) {
      PyrSite s = pyramidSiteFromFortran(ic);
      s.meas = im;
      s.qref = 1;
      int ndown = 0;
      double uold = 0;
      for (int k = 0; k <= 70; ++k) {
         double beta = (90.0 - k) * M_PI / 180;
         for (int l = 0; l < 3; ++l) {
            int ia = s.tri[l];
            double phi = l * 2 * M_PI / 3;
            h.x[ia] = h.x[ic] + rb * std::sin(beta) * std::cos(phi);
            h.y[ia] = h.y[ic] + rb * std::sin(beta) * std::sin(phi);
            h.z[ia] = h.z[ic] + rb * std::cos(beta);
         }
         double u = hostU(s, h);
         if (k > 0 and std::fabs(u) <= uold)
            ++ndown;
         uold = std::fabs(u);
         if (im == PYR_H)
            worst = std::fmax(worst, std::fabs(std::fabs(u) - std::cos(beta)));
      }
      INFO(kMeas[im]);
      if (im == PYR_V)
         REQUIRE(ndown > 0);
      else
         REQUIRE(ndown == 0);
   }
   PYR_REQUIRE_NEAR(worst, 0, testGetEps(1.0e-5, 1.0e-12));
}

namespace {
// The number of sites whose center has type it that do not take measure meas
// and reference ref, or -1 if no center has that type.
int pyrBad(int it, char meas, double ref)
{
   int nbad = 0, nfound = 0;
   for (int ii = 0; ii < pyramid::npyr; ++ii) {
      int i = pyramid::ipyr[ii] - 1;
      int c = pyramid::pyrcen[i] - 1;
      if (atoms::type[c] != it)
         continue;
      ++nfound;
      if (pyramid::pyrmeas[i][0] != meas or std::fabs(pyramid::pyrqref[i] - ref) > 1.0e-8)
         ++nbad;
   }
   return nfound ? nbad : -1;
}
}

// test_pyramid_prm: the keywords in the parameter file, a keyfile override,
// and the measure letters on later PYRAMID lines.
TEST_CASE("PYRAMID-prm", "[ff][pyramid][L1]")
{
   std::vector<double> g;
   double e1;
   {
      PyrSession ps("clus", "vac", 'V', kFlags);
      e1 = energyGradient(g);
   }
   {
      PyrSession ps("clus", "prmkw", 'V', kFlags);
      REQUIRE(pyramid::npyr == 13);
      PYR_REQUIRE_NEAR(energyGradient(g), e1, testGetEps(2.0e-4, 1.0e-10));
   }
   {
      PyrSession ps("clus", "prmkw_over", 'V', kFlags);
      PYR_REQUIRE_NEAR(pyramid::pyrqref[1], 0.8, 1.0e-12);
   }
   {
      PyrSession ps("clus", "vac", 'V', kFlags, "pyramid  402  0.35  H\n");
      REQUIRE(pyrBad(402, 'H', 0.35) == 0);
      REQUIRE(pyrBad(411, 'V', 0.84491834) == 0);
   }
   {
      PyrSession ps("clus", "vac", 'V', kFlags, "pyramid  411  45.5  a\n");
      REQUIRE(pyrBad(411, 'A', 45.5 * M_PI / 180) == 0);
   }
   {
      PyrSession ps("clus", "vac", 'V', kFlags, "pyramid  402  0.78793392  V\n");
      PYR_REQUIRE_NEAR(energyGradient(g), e1, testGetEps(2.0e-4, 1.0e-10));
   }
   {
      PyrSession ps("clus", "vac", 'H', kFlags, "pyramid  402  0.78793392\n");
      REQUIRE(pyrBad(402, 'V', 0.78793392) == 0);
      REQUIRE(pyrBad(422, 'H', 0.3439744057) == 0);
   }
}

//====================================================================//
//                      Tinker9 only: kernels and flag                //
//====================================================================//

// The fused multipole and polarization kernel, which analysis turns off,
// against the separate kernels; CUDA only, with the spatial list it needs.
#if TINKER_GPULANG_CUDA
TEST_CASE("PYRAMID-emplar", "[ff][pyramid][L1]")
{
   for (const char* key : {"list", "bond_list"}) {
      for (char meas : kMeas) {
         INFO(caseName("emplar", key, meas));
         std::vector<double> g1, g2;
         double e1, e2, v1[9];
         {
            PyrSession ps("clus", key, meas, kFlags);
            REQUIRE(useEmplar());
            e1 = energyGradient(g1);
            for (int j = 0; j < 9; ++j)
               v1[j] = vir[j];
         }
         {
            PyrSession ps("clus", key, meas, kFlags | calc::analyz);
            REQUIRE_FALSE(useEmplar());
            e2 = energyGradient(g2);
            for (int j = 0; j < 9; ++j)
               PYR_REQUIRE_NEAR(vir[j], v1[j], testGetEps(2.0e-3, 1.0e-8));
         }
         PYR_REQUIRE_NEAR(e2, e1, testGetEps(2.0e-4, 1.0e-9));
         pyrRequireNear(g2, g1, testGetEps(2.0e-3, 1.0e-8));
      }
   }
}
#endif

namespace {
// The atoms of site 15 of the cluster, an ammonia N, and its triple.
const int kDegCen = 14;

// A triple driven degenerate for measure meas after setup stops the run with
// the pyrchk message where the energy is read back, and not on a gradient
// alone.
void pyramidDegenerate(char meas, const double (*d)[3])
{
   INFO(meas);
   PyrSession ps("clus", "vac", meas, kFlags);
   int ic = kDegCen;
   for (int l = 0; l < 3; ++l) {
      int ia = pyramid::pyrtri[3 * ic + l] - 1;
      atoms::x[ia] = atoms::x[ic] + d[l][0];
      atoms::y[ia] = atoms::y[ic] + d[l][1];
      atoms::z[ia] = atoms::z[ic] + d[l][2];
   }
   syncXyzFromHost();
   REQUIRE_NOTHROW(energy(calc::grad));
   std::string what = std::string("Pyramid Site 15 Has a Degenerate Triple for Measure ") + meas;
   REQUIRE_THROWS_WITH(energy(calc::energy | calc::grad), Catch::Matchers::ContainsSubstring(what));
   // the flag is cleared with the message
   REQUIRE_NOTHROW(energy(calc::grad));
}
}

TEST_CASE("PYRAMID-degenerate", "[ff][pyramid][L1]")
{
   const double rb = 1.01;
   // A: the hydrogens in a T in the plane through the N
   const double t[3][3] = {{rb, 0, 0}, {-rb, 0, 0}, {0, rb, 0}};
   pyramidDegenerate('A', t);
   // H: two hydrogens 1e-4 radians apart, whose unit vector tips leave the
   // plane through all three nearly undefined
   const double c = std::cos(1.0e-4), s = std::sin(1.0e-4);
   const double h[3][3] = {{rb, 0, 0}, {1.2 * rb * c, 1.2 * rb * s, 0}, {0, 0.6 * rb, 0.8 * rb}};
   pyramidDegenerate('H', h);
}

// Refused by tinker9 with pyramid sites as without them.
TEST_CASE("PYRAMID-refused", "[ff][pyramid][L1]")
{
   const int flags = calc::xyz | calc::mass | calc::energy | calc::grad;
   testRefusedFixture("pyramid", "grp", "pyramid/clus.xyz", "pyramid/pyramid.prm", flags, "Atom group weights");
   testRefusedFixture("pyramid", "hippo_grp", "pyramid/clus.xyz", "pyramid/pyramid.prm", flags, "Atom group weights");
}

// Pyramid sites, once refused by tinker9, set up and give the CPU energy.
TEST_CASE("PYRAMID-accepted", "[ff][pyramid][L1]")
{
   std::unique_ptr<PyrSession> ps;
   REQUIRE_NOTHROW(ps.reset(new PyrSession("clus", "vac", 'V', calc::xyz | calc::mass | calc::energy | calc::grad)));
   energy(calc::energy | calc::grad);
   PYR_REQUIRE_NEAR(esum, 1.95947416, testGetEps(2.0e-4, 1.0e-7));
}

//====================================================================//
//                    Program runs: setup errors, output              //
//====================================================================//

namespace {
// test_pyramid_refuse: analyze stops with the message of an invalid key.
void pyramidRefuse(const char* xyz, const char* key, const char* what)
{
   INFO(key);
   TestFile fxyz(kDir + xyz);
   TestFile fprm1(kDir + "pyramid.prm");
   TestFile fprm2(kDir + "pyramid_kw.prm");
   TestFile fprm3(kDir + "ammonia.prm");
   TestFile fkey(kDir + key + ".key");
   int status;
   std::string out = runTinker9(std::string("analyze ") + xyz + " -k " + key + ".key E", status);
   INFO(out);
   REQUIRE(out.find(what) != std::string::npos);
}
}

TEST_CASE("PYRAMID-refuse", "[ff][pyramid][L5]")
{
   pyramidRefuse("clus.xyz", "bad_sym", "Breaks the Symmetry");
   pyramidRefuse("clus.xyz", "bad_mpole", "Breaks the Symmetry");
   pyramidRefuse("clus.xyz", "bad_frame", "a Bisector Frame");
   pyramidRefuse("clus.xyz", "bad_even", "Requires PYRAMID");
   pyramidRefuse("clus.xyz", "bad_comp", "EVEN Needs a Type");
   pyramidRefuse("clus.xyz", "bad_solv", "with Solvation");
   pyramidRefuse("clus.xyz", "bad_bond_cen", "PYRAMID-BOND Type");
   pyramidRefuse("clus.xyz", "bad_bond_site", "PYRAMID-BOND Type");
   pyramidRefuse("clus.xyz", "bad_bond_comp", "Odd in the Bond");
   pyramidRefuse("clus.xyz", "bad_plane_comp", "Odd in the Plane");
   pyramidRefuse("clus.xyz", "bad_bond_sym", "Breaks the Symmetry");
   pyramidRefuse("clus.xyz", "bad_bond_nopyr", "BOND Requires");
   pyramidRefuse("clus.xyz", "bad_frame_over", "Odd in the Bond");
   pyramidRefuse("clus.xyz", "bad_plane_cen", "PYRAMID-PLANE Type");
   pyramidRefuse("clus.xyz", "bad_plane_nopyr", "PLANE Requires");
   pyramidRefuse("clus.xyz", "bad_frame_nopyr", "FRAME Requires");
   pyramidRefuse("clus.xyz", "bad_frame_word", "FRAME Needs");
   pyramidRefuse("clus.xyz", "bad_meas", "Must Be V, H or A");
   pyramidRefuse("clus.xyz", "bad_comma", "Atom Type and a Ref");
   pyramidRefuse("clus.xyz", "bad_trail", "Text after the Meas");
   pyramidRefuse("clus.xyz", "bad_href", "Reference Outside");
   pyramidRefuse("clus.xyz", "bad_aref", "Reference Outside");
   pyramidRefuse("tshape.xyz", "tshape", "Degenerate Triple");
   pyramidRefuse("halfplane.xyz", "halfplane", "Degenerate Triple");
}

// test_pyramid_archive: a frame of an archive with a degenerate triple
// stops analyze after the frames before it.
TEST_CASE("PYRAMID-archive", "[ff][pyramid][L5]")
{
   TestFile farc(kDir + "tshape.arc");
   TestFile fprm(kDir + "ammonia.prm");
   TestFile fkey(kDir + "tshape.key");
   int status;
   std::string out = runTinker9("analyze tshape.arc -k tshape.key E", status);
   INFO(out);
   auto pa = out.find("Archive Structure");
   auto pd = out.find("Degenerate Triple");
   REQUIRE(pa != std::string::npos);
   REQUIRE(pd != std::string::npos);
   REQUIRE(pa < pd);
}

// test_pyramid_off: without a term that uses multipoles the keywords are
// ignored.
TEST_CASE("PYRAMID-off", "[ff][pyramid][L5]")
{
   TestFile fxyz(kDir + "clus.xyz");
   TestFile fprm(kDir + "pyramid_kw.prm");
   TestFile fkey(kDir + "off.key");
   std::string out = runTinker9Ok("analyze clus.xyz -k off.key E");
   REQUIRE(out.find("Total Potential Energy") != std::string::npos);
   REQUIRE(out.find("KPYRAMID") == std::string::npos);
}

namespace {
// The numbers on the lines of out that start with \c head after blanks, all
// of which have to be finite; at least one such line.
void pyrRequireFiniteRows(const std::string& out, const std::string& head)
{
   std::istringstream in(out);
   std::string line;
   int nrow = 0;
   while (std::getline(in, line)) {
      std::istringstream ls(line);
      std::string first;
      if (not(ls >> first) or first != head)
         continue;
      ++nrow;
      std::string tok;
      while (ls >> tok) {
         INFO(line);
         char* end;
         double v = std::strtod(tok.c_str(), &end);
         if (end != tok.c_str())
            REQUIRE(std::isfinite(v));
         REQUIRE(tok.find('*') == std::string::npos);
      }
   }
   INFO(head);
   REQUIRE(nrow > 0);
}
}

// A few steps of dynamics with pyramid sites under PME, Verlet and RESPA,
// with the energies read at each save. At 0.5 fs RESPA would take one inner
// step, i.e. Verlet steps, so RESPA-INNER asks for two.
TEST_CASE("PYRAMID-dynamic", "[ff][pyramid][L4]")
{
   const std::vector<const char*> itgs = {"verlet", "vrespa\nrespa-inner  2"};
   for (const char* itg : itgs) {
      for (char meas : kMeas) {
         INFO(std::string(itg) + " " + meas);
         TestFile fxyz(kDir + "clus.xyz");
         TestFile fprm(kDir + "pyramid.prm");
         TestFile fkey("", "test_pyramid_dyn.key", pyrMeasKey("pme", meas) + "integrator  " + itg + "\n");
         TestRemoveFileOnExit rmarc("clus.arc");
         TestRemoveFileOnExit rmdyn("clus.dyn");
         std::string out = runTinker9Ok("dynamic clus.xyz -k test_pyramid_dyn.key 40 0.5 0.005 1");
         REQUIRE(out.find("Frame Number") != std::string::npos);
         REQUIRE(out.find("Performance:") != std::string::npos);
         pyrRequireFiniteRows(out, "Current");
      }
   }
}

// A minimization step with pyramid sites; the fixtures have no valence
// terms, so the cluster collapses after a few more, and the next line search
// already takes the ammonia at atom 15 to a degenerate triple for A, where
// the CPU code stops too.
TEST_CASE("PYRAMID-minimize", "[ff][pyramid][L4]")
{
   for (char meas : kMeas) {
      INFO(meas);
      TestFile fxyz(kDir + "clus.xyz");
      TestFile fprm(kDir + "pyramid.prm");
      TestFile fkey("", "test_pyramid_min.key", pyrMeasKey("vac", meas) + "maxiter  1\n");
      TestRemoveFileOnExit rmout("clus.xyz_2");
      std::string out = runTinker9Ok("minimize clus.xyz -k test_pyramid_min.key 0.01");
      REQUIRE(out.find("Final Function Value") != std::string::npos);
      pyrRequireFiniteRows(out, "Final");
   }
}
