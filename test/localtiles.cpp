#include "ff/amoeba/emplar.h"
#include "ff/amoeba/induce.h"
#include "ff/atom.h"
#include "ff/dlmda.h"
#include "ff/echglj.h"
#include "ff/energy.h"
#include "ff/hippo/emplar.h"
#include "ff/hippo/induce.h"
#include "ff/spatial.h"
#include "test.h"
#include "testrt.h"
#include "tool/darray.h"
#include "tool/gpucard.h"
#include "tool/xtesthelper.h"
#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

using namespace tinker;

#if TINKER_GPULANG_CUDA
namespace {
// A tile whose blocks lie within half a box of their centers images its atoms
// once and takes its virial from the forces summed over the tile (LOCAL_TILES
// in ck3.py), which needs a box over twice the cutoff and the list buffer.
// Each case runs twice: with a list buffer under which blocks are local, and
// with one so wide that none is, the same physics by the imaged path.
enum class Precond
{
   NONE,
   AMOEBA,
   HIPPO,
   APLUS
};

// The fused kernel a case runs without analysis, so that a change of the rules
// that choose it cannot leave its tiles untested.
enum class Fuse
{
   NONE,
   EMPLAR,       ///< multipoles with polarization (useEmplar)
   EMPLARCHGPEN, ///< the same of HIPPO and AMOEBA+, with charge transfer (useEmplarChgpen)
   ECHGLJ        ///< partial charges with Lennard-Jones (echgljAvailable)
};

struct LocalCase
{
   const char* xyz; ///< Coordinates, under test/file.
   const char* key; ///< Key file under test/file, or null for extra alone.
   const char* prm; ///< Parameter file under test/file, if any.
   std::string extra;
   std::vector<SpatialUnit*> units; ///< The lists whose blocks are counted.
   Precond precond = Precond::NONE;
   Fuse fuse = Fuse::NONE;
};

// Without analysis, the fused kernel of a case is the one that runs. The second
// lambda derivatives take dual topology polarization, which never fuses.
void requireFused(const LocalCase& c, int lmdaOrder = 0)
{
   if (c.fuse == Fuse::EMPLAR)
      REQUIRE(useEmplar() == (lmdaOrder != 2));
   else if (c.fuse == Fuse::EMPLARCHGPEN)
      REQUIRE(useEmplarChgpen() == (lmdaOrder != 2));
   else if (c.fuse == Fuse::ECHGLJ)
      REQUIRE(echgljAvailable());
}

struct LocalEval
{
   TestLmdaSnapshot s;
   std::vector<int> nlocal; ///< Local blocks of each list.
   double dprecond = 0;     ///< See precondLocalDiff().
};

// The preconditioner list takes its pairs within a fixed 4.5 A, cutoff and
// buffer together (cutoffs.f), so its blocks are local at any list buffer.
// Its output on a fixed vector, as built and with every tile forced through
// the imaged path, relative to the largest element.
double precondLocalDiff(Precond p)
{
   testPrecondList();
   const auto& st = *uspatial_v2_unit;
   std::vector<Spatial::Center> akc;
   REQUIRE(testCountLocal(st, akc) > 0);

   std::vector<real> v(3 * n);
   for (int k = 0; k < 3 * n; ++k)
      v[k] = std::sin(0.37 * k + 0.1);
   real(*rsd)[3], (*rsdp)[3], (*zrsd)[3], (*zrsdp)[3];
   darray::allocate(n, &rsd, &rsdp, &zrsd, &zrsdp);
   darray::copyin(g::q0, n, rsd, reinterpret_cast<const real(*)[3]>(v.data()));
   darray::copyin(g::q0, n, rsdp, reinterpret_cast<const real(*)[3]>(v.data()));
   auto apply = [&](std::vector<real>& z) {
      darray::zero(g::q0, n, zrsd, zrsdp);
      if (p == Precond::AMOEBA)
         sparsePrecondApply(rsd, rsdp, zrsd, zrsdp);
      else if (p == Precond::HIPPO)
         sparsePrecondApply2(rsd, zrsd);
      else
         sparsePrecondApply3(rsd, zrsd);
      z.resize(3 * n);
      darray::copyout(g::q0, n, reinterpret_cast<real(*)[3]>(z.data()), zrsd);
      waitFor(g::q0);
   };
   std::vector<real> za, zb;
   apply(za);
   for (auto& b : akc)
      b.w = 0;
   darray::copyin(g::q0, akc.size(), st.akc, akc.data());
   apply(zb);
   darray::deallocate(rsd, rsdp, zrsd, zrsdp);

   double d = 0, zmax = 0;
   for (int k = 0; k < 3 * n; ++k) {
      d = std::max(d, (double)std::abs(za[k] - zb[k]));
      zmax = std::max(zmax, (double)std::abs(za[k]));
   }
   return d / zmax;
}

LocalEval localEval(const LocalCase& c, const std::string& buffer, bool analyz)
{
   TestLmdaFlagReset lmdaReset;
   const std::string files = TINKER9_DIRSTR "/test/file/";
   const std::string xyz = testBaseName(c.xyz), key = c.key ? testBaseName(c.key) : "local.key";
   TestFile fx(files + c.xyz, xyz);
   TestFile fk(c.key ? files + c.key : "", key, c.extra + "\nlist-buffer " + buffer + "\n");
   std::unique_ptr<TestFile> fp;
   if (c.prm)
      fp.reset(new TestFile(files + c.prm));

   const char* argv[] = {"dummy", xyz.c_str(), "-k", key.c_str()};
   TestSession session(4, argv);
   rc_flag = calc::xyz | calc::mass | calc::vmask;
   if (not analyz)
      rc_flag &= ~calc::analyz;
   session.init();
   if (not analyz)
      requireFused(c);
   else
      REQUIRE_FALSE((useEmplar() or useEmplarChgpen()));

   LocalEval r;
   r.s = testLmdaSnapshot();
   for (auto* unit : c.units)
      r.nlocal.push_back(testCountLocal(**unit));
   if (c.precond != Precond::NONE)
      r.dprecond = precondLocalDiff(c.precond);
   session.end();
   return r;
}

// The two agree to the round-off of summing in another order, a local tile
// taking its distances from coordinates shifted to the center of its block
// and its virial from those coordinates times the summed forces, whose
// round-off grows with the box.
void localCompare(const LocalCase& c, const char* local, const char* wide, bool analyz)
{
   const double eps_e = 1.0e-4;
   const double eps_g = 1.0e-3;
   const double eps_v = 1.0e-2;
   LocalEval a = localEval(c, local, analyz);
   LocalEval b = localEval(c, wide, analyz);
   for (size_t k = 0; k < c.units.size(); ++k) {
      INFO("list " << k);
      REQUIRE(a.nlocal[k] > 0);
      REQUIRE(b.nlocal[k] == 0);
   }
   testLmdaCompare(a.s, b.s, eps_e, eps_g, eps_v);
   CHECK(a.dprecond <= 1.0e-5);
   CHECK(b.dprecond <= 1.0e-5);
}

// The van der Waals lambda derivatives, to the first or second order.
std::string vdwLmda(int order)
{
   return std::string("\nvdw-lmda-map exp\nvdw-lmda-exp 1\nlambda 0.5\n")
      + (order == 2 ? "lambda-deriv2\n" : "lambda-deriv\n");
}

// The lambda derivatives of the first water's multipoles, polarizability and
// van der Waals, to the first or second order.
std::string polLmda(int order)
{
   return std::string("\nligand -1 3\nele-lmda-map exp\nele-lmda-exp 1\npol-lmda-map exp\npol-lmda-exp 1\n")
      + "vdw-lmda-map exp\nvdw-lmda-exp 1\nlambda 0.5\n" + (order == 2 ? "lambda-deriv2\n" : "lambda-deriv\n");
}

// A multipole box: plain, then each order of lambda derivative, in both
// analysis modes, the multipoles fusing with polarization without analysis.
void polCompare(const LocalCase& c)
{
   for (bool analyz : {false, true}) {
      INFO("analysis " << analyz);
      localCompare(c, "1.0", "7.0", analyz);
      for (int order : {1, 2}) {
         INFO("lambda order " << order);
         LocalCase l = c;
         l.extra += polLmda(order);
         if (order == 2)
            l.fuse = Fuse::NONE; // see requireFused
         localCompare(l, "1.0", "7.0", analyz);
      }
   }
}

const char* kWater = "water30/water30_iso.xyz";
const std::string kCut6 = "\nneighbor-list\newald\newald-cutoff 6.0\nvdw-cutoff 6.0\npolar-eps 0.00001\n";

LocalCase amoebaCase(const char* xyz)
{
   return {xyz, nullptr, "commit_6fe8e913/water03.prm", "parameters water03.prm\n" + kCut6,
      {&mspatial_v2_unit, &vspatial_v2_unit}, Precond::AMOEBA, Fuse::EMPLAR};
}

// some terms of a case, without its fused kernel
LocalCase apart(LocalCase c, const std::string& terms)
{
   c.extra += terms;
   c.fuse = Fuse::NONE;
   return c;
}

// its van der Waals term alone
LocalCase amoebaVdwCase(const char* xyz)
{
   return apart(amoebaCase(xyz), "vdwterm only\n");
}

LocalCase hippoCase(const char* xyz)
{
   return {xyz, nullptr, "hippo/water19.prm",
      "parameters water19.prm\ndewald\ndewald-cutoff 6.0\nrepulsion-cutoff 6.0\nchgtrn-cutoff 6.0\n" + kCut6,
      {&mspatial_v2_unit, &dspspatial_v2_unit}, Precond::HIPPO, Fuse::EMPLARCHGPEN};
}

LocalCase aplusCase(const char* xyz)
{
   return {xyz, nullptr, "commit_152ecec0/AMOEBAplus_Org.prm",
      "parameters AMOEBAplus_Org.prm\nchgtrn-cutoff 6.0\n" + kCut6, {&mspatial_v2_unit}, Precond::APLUS,
      Fuse::EMPLARCHGPEN};
}
}

// Partial charges and Lennard-Jones, by the fused kernel without analysis and
// by the separate charge and Lennard-Jones kernels with it: the TIP4P box of
// 31 A at a 7 A cutoff, plain and with the lambda derivatives of a water to
// the second and, as dynamics takes them, the first order, and the TIP3P
// truncated octahedron of 26 A at 5 A, whose criterion is stricter.
TEST_CASE("LocalTiles-ChargeLJ", "[ff][localtiles][echglj][echarge][lj][water4][L2]")
{
   const std::string cut7 = "\newald-cutoff 7.0\nvdw-cutoff 7.0\nneighbor-list\n";
   const std::string lmda = "\nligand -1 4\nele-lmda-map exp\nele-lmda-exp 1\n";
   auto tip4 = [&](const std::string& extra) {
      return LocalCase{"tip4p/tip4p.xyz", "tip4p/tip4p.key", nullptr, cut7 + extra, {&cspatial_v2_unit}, Precond::NONE,
         Fuse::ECHGLJ};
   };
   const LocalCase oct = {"trunc8/octwater.xyz", "trunc8/octtip3p.key", nullptr, "\ncutoff 5.0\n", {&cspatial_v2_unit},
      Precond::NONE, Fuse::ECHGLJ};
   for (bool analyz : {false, true}) {
      INFO("analysis " << analyz);
      localCompare(tip4(""), "1.0", "7.0", analyz);
      localCompare(tip4(lmda + vdwLmda(2)), "1.0", "7.0", analyz);
      localCompare(tip4(lmda + vdwLmda(1)), "1.0", "7.0", analyz);
      localCompare(oct, "0.5", "3.0", analyz);
   }
}

// The buffered 14-7 van der Waals of the AMOEBA water box of 30 A at a 6 A
// cutoff, plain and with the lambda derivatives of a water to the second and,
// as dynamics takes them, the first order, with and without analysis.
TEST_CASE("LocalTiles-Hal", "[ff][localtiles][ehal][vdw][L2]")
{
   const std::string cut6 = "\nvdwterm only\nvdw-cutoff 6.0\nneighbor-list\n";
   const char* prm = "commit_6fe8e913/water03.prm";
   auto w30 = [&](const std::string& extra) {
      return LocalCase{kWater, "water30/water30.key", prm, cut6 + extra, {&vspatial_v2_unit}};
   };
   for (bool analyz : {false, true}) {
      INFO("analysis " << analyz);
      localCompare(w30(""), "1.0", "7.0", analyz);
      localCompare(w30("\nligand -1 3\n" + vdwLmda(2)), "1.0", "7.0", analyz);
      localCompare(w30("\nligand -1 3\n" + vdwLmda(1)), "1.0", "7.0", analyz);
   }
}

// The AMOEBA water box of 30 A at a 6 A cutoff: multipoles, polarization and
// its preconditioner, fused and apart, plain and with lambda derivatives.
TEST_CASE("LocalTiles-Amoeba", "[ff][localtiles][amoeba][emplar][mpole][polar][L2]")
{
   polCompare(amoebaCase(kWater));
}

// The HIPPO water box: charge penetration multipoles and polarization,
// repulsion, Ewald dispersion and charge transfer.
TEST_CASE("LocalTiles-Hippo", "[ff][localtiles][hippo][mpole][polar][repuls][disp][chgtrn][L2]")
{
   polCompare(hippoCase(kWater));
}

// The AMOEBA+ water box: Thole damped polarization, charge penetration
// multipoles with charge flux, and charge transfer.
TEST_CASE("LocalTiles-AmoebaPlus", "[ff][localtiles][aplus][mpole][polar][chgtrn][L2]")
{
   polCompare(aplusCase(kWater));
}

// Exchange polarization of the HIPPO water box: the overlap scaling of the
// polarizabilities and its gradient.
TEST_CASE("LocalTiles-Expol", "[ff][localtiles][hippo][expol][polar][L2]")
{
   const LocalCase c = {kWater, "expol/expolw.key", "expol/expol.prm", kCut6, {&mspatial_v2_unit}, Precond::HIPPO};
   polCompare(c);
}

namespace {
// The fused kernel of a case, against the separate ones, which analysis takes and which find the pairs and their terms
// by other code. In double precision they agree to round-off, so a pair lost or a term wrong in either shows.
void fusedCompare(const LocalCase& c, bool dlmda = false)
{
   INFO(c.xyz << "\n" << c.extra);
   const TestLmdaSnapshot a = localEval(c, "1.0", false).s;
   const TestLmdaSnapshot b = localEval(c, "1.0", true).s;

   double dv = 0, dg = 0;
   for (int k = 0; k < 9; ++k)
      dv = std::max(dv, std::fabs(a.vir[k] - b.vir[k]));
   REQUIRE(a.g.size() == b.g.size());
   for (size_t k = 0; k < a.g.size(); ++k)
      dg = std::max(dg, std::fabs(a.g[k] - b.g[k]));
   const double de = std::fabs(a.e - b.e), ddl = std::fabs(a.dedl - b.dedl);
   CAPTURE(a.e, b.e, de, ddl, dv, dg, a.dedl);
   REQUIRE((a.dedl != 0) == dlmda);
   CHECK(de < testGetEps(2.0e-2, 1.0e-7));
   CHECK(ddl < testGetEps(1.0e-3, 1.0e-7));
   CHECK(dv < testGetEps(3.0e-2, 1.0e-7));
   // 5e-4 for AMOEBA if the scaled pairs were taken in full and then corrected
   CHECK(dg < testGetEps(2.0e-4, 1.0e-7));
}
}

// AMOEBA multipoles and polarization, plain and with the lambda derivative of a water.
TEST_CASE("Emplar-Separate", "[ff][localtiles][amoeba][emplar][mpole][polar][testlmda][L2]")
{
   const std::string elec = "multipoleterm only\npolarizeterm\npolar-eps 0.0000001\n";
   const std::string cutoff = "parameters water03.prm\nneighbor-list\nmpole-cutoff 6.0\nvdw-cutoff 6.0\n";
   for (const char* xyz : {kWater, "water30/water30_aniso.xyz"}) {
      for (bool ewald : {true, false}) {
         for (int order : {0, 1}) {
            LocalCase c = amoebaCase(xyz);
            c.units.clear();
            c.precond = Precond::NONE;
            c.extra = (ewald ? c.extra : cutoff) + elec + (order ? polLmda(order) : "");
            fusedCompare(c, order == 1);
         }
      }
   }
}

// The multipoles, polarization and charge flux of HIPPO, plain or with exchange polarization, and of AMOEBA+, with and
// without charge transfer. The terms of a pair have cutoffs of their own. Then a water at a fixed lambda, all or none
// left of it, and with its lambda derivative.
TEST_CASE("Emplar-Separate-Chgpen", "[ff][localtiles][hippo][aplus][emplar][expol][mpole][polar][chgtrn][testlmda][L2]")
{
   const std::string elec = "multipoleterm only\npolarizeterm\nchgflxterm\npolar-eps 0.0000001\n";
   const std::string cutoff = "neighbor-list\nmpole-cutoff 6.0\nrepulsion-cutoff 4.5\n";
   const std::string chgtrn = "chgtrnterm\nchgtrn-cutoff 5.0\n";
   const std::string field = "external-field 30.0 -20.0 50.0\n";
   const std::string expolct = "chgtrn 1 3.5551 0.0\nchgtrn 2 0.0 3.2812\n";
   auto fixed = [](const char* l) {
      return std::string("ligand -1 3\nele-lambda ") + l + "\npol-lambda " + l + "\nvdw-lambda 1.0\n";
   };
   const std::string lmdas[] = {"", polLmda(1), fixed("0.6"), fixed("0.0"), fixed("1.0")};
   for (const char* xyz : {kWater, "water30/water30_aniso.xyz"}) {
      const LocalCase models[] = {
         {xyz, nullptr, "hippo/water19.prm", "parameters water19.prm\n", {}, Precond::NONE, Fuse::EMPLARCHGPEN},
         {xyz, "expol/expolw.key", "expol/expol.prm", expolct, {}, Precond::NONE, Fuse::EMPLARCHGPEN},
         {xyz, nullptr, "commit_152ecec0/AMOEBAplus_Org.prm", "parameters AMOEBAplus_Org.prm\n", {}, Precond::NONE,
            Fuse::EMPLARCHGPEN},
      };
      for (const LocalCase& m : models) {
         for (bool ewald : {true, false}) {
            for (const std::string& lmda : lmdas) {
               for (bool ct : {true, false}) {
                  if (not ct and not lmda.empty())
                     continue;
                  LocalCase c = m;
                  c.extra += cutoff + (ewald ? "ewald\newald-cutoff 6.0\n" : "") + elec + (ct ? chgtrn : "") + lmda;
                  fusedCompare(c, lmda == lmdas[1]);
                  // the external field takes the multipoles before lambda scales them
                  if (ewald and ct) {
                     c.extra += field;
                     fusedCompare(c, lmda == lmdas[1]);
                  }
               }
            }
         }
      }
   }
}

// The same in a truncated octahedron, for which the kernels are compiled on their own.
TEST_CASE("Emplar-Separate-Octahedron",
   "[ff][localtiles][octahedron][amoeba][hippo][aplus][emplar][mpole][polar][chgtrn][testlmda][L2]")
{
   const std::string elec = "multipoleterm only\npolarizeterm\npolar-eps 0.0000001\n";
   const std::string flux = elec + "chgflxterm\nchgtrnterm\nchgtrn-cutoff 6.0\n";
   const char* xyz = "trunc8/octwater.xyz";
   const LocalCase models[] = {
      {xyz, "trunc8/octamoeba.key", "commit_6fe8e913/water03.prm", elec, {}, Precond::NONE, Fuse::EMPLAR},
      {xyz, "trunc8/octhippo.key", "commit_aad9340c/water21.prm", flux, {}, Precond::NONE, Fuse::EMPLARCHGPEN},
      {xyz, "trunc8/octaplus.key", "aplus2022/AMOEBAplus_Org.prm", flux, {}, Precond::NONE, Fuse::EMPLARCHGPEN},
   };
   for (LocalCase c : models) {
      fusedCompare(c);
      c.extra += polLmda(1);
      fusedCompare(c, true);
   }
}

// Molecules, whose scales differ from pair to pair, and AMOEBA+ water with each atom a polarization group, whose direct
// and polarization scales differ (type 3 is not in it).
TEST_CASE("Emplar-Separate-Molecule", "[ff][localtiles][hippo][aplus][emplar][mpole][polar][chgtrn][testlmda][L2]")
{
   const std::string elec = "neighbor-list\newald\newald-cutoff 6.0\nmultipoleterm only\npolarizeterm\nchgtrnterm\n"
                            "chgtrn-cutoff 5.0\npolar-eps 0.0000001\n";
   const LocalCase models[] = {
      {"dmso/dmso.xyz", nullptr, "hippo/hippo19.prm", "parameters hippo19.prm\na-axis 25.0\n", {}, Precond::NONE,
         Fuse::EMPLARCHGPEN},
      {"aplus2022/tetramer.xyz", nullptr, "aplus2022/AMOEBAplus_Org.prm",
         "parameters AMOEBAplus_Org.prm\na-axis 20.0\n", {}, Precond::NONE, Fuse::EMPLARCHGPEN},
      {kWater, nullptr, "aplus2022/AMOEBAplus_Org.prm",
         "parameters AMOEBAplus_Org.prm\npolarize 1 0.976 0.390 0.700 3\npolarize 2 0.428 0.390 0.700 3\n", {},
         Precond::NONE, Fuse::EMPLARCHGPEN},
   };
   for (const LocalCase& m : models) {
      for (int order : {0, 1}) {
         LocalCase c = m;
         c.extra += elec + (order ? polLmda(order) : "");
         fusedCompare(c, order == 1);
      }
   }
}

// The triclinic water box of 33 x 28.5 x 37.5 A (92, 101 and 88 degrees) at a
// 6 A cutoff, where the kernels image by the box shape passed at run time:
// AMOEBA, HIPPO and AMOEBA+.
TEST_CASE("LocalTiles-Triclinic", "[ff][localtiles][amoeba][hippo][aplus][mpole][polar][L2]")
{
   const char* tri = "water30/water30_aniso.xyz";
   polCompare(amoebaCase(tri));
   polCompare(hippoCase(tri));
   polCompare(aplusCase(tri));
}

namespace {
const std::string kNoFlux = "chgflxterm none\n"; // AMOEBA+ without its charge flux

// Moves the waters of a running session, whose atoms are in the order O, H, H.
struct WaterMover
{
   std::vector<pos_prec> p[3];

   WaterMover()
   {
      const pos_prec* pos[3] = {xpos, ypos, zpos};
      for (int d = 0; d < 3; ++d) {
         p[d].resize(n);
         darray::copyout(g::q0, n, p[d].data(), pos[d]);
      }
      waitFor(g::q0);
   }

   void put()
   {
      pos_prec* pos[3] = {xpos, ypos, zpos};
      for (int d = 0; d < 3; ++d)
         darray::copyin(g::q0, n, pos[d], p[d].data());
      waitFor(g::q0);
      copyPosToXyz(true);
   }

   double dist(int a, int b) const
   {
      return std::hypot(std::hypot(p[0][b] - p[0][a], p[1][b] - p[1][a]), p[2][b] - p[2][a]);
   }

   // The water closest to water a, not across the boundary.
   int closest(int a) const
   {
      int b = -1;
      for (int k = 0; k < n; k += 3)
         if (k != a and (b < 0 or dist(a, k) < dist(a, b)))
            b = k;
      return b;
   }

   // Moves water b until its oxygen is r away from that of water a.
   void pull(int a, int b, double r)
   {
      const double f = 1 - r / dist(a, b);
      for (auto& v : p) {
         const double shift = f * (v[a] - v[b]);
         for (int i = b; i < b + 3; ++i)
            v[i] += shift;
      }
      put();
   }

   // Every version of the energy routines, of which a step takes the one that has just what it needs, gives the same
   // energy, gradient, whose largest component is gmax, and virial as the one that has them all.
   static void checkVersions(double gmax)
   {
      const TestVersions v = testEvalVersions();
      constexpr int ALL = 1;
      REQUIRE(v.vers[ALL] == calc::v1);
      std::vector<double> dg0, dg;
      if (use_d2lmda) {
         energy(calc::v1);
         copyGradientFlat(calc::grad, dg0, dfdlx, dfdly, dfdlz);
      }
      for (int k = 0; k < TestVersions::nv; ++k) {
         const int vers = v.vers[k];
         INFO("version " << vers);
         if (vers & calc::energy)
            CHECK(std::fabs(v.e[k] - v.e[ALL]) < 1.0e-3);
         double d = 0, dv = 0, dd = 0, vmax = 0;
         if (vers & calc::grad) {
            REQUIRE(v.g[k].size() == v.g[ALL].size());
            for (size_t i = 0; i < v.g[ALL].size(); ++i)
               d = std::max(d, std::fabs(v.g[k][i] - v.g[ALL][i]));
            // the lambda derivative of the gradient is only taken with the energy
            if (use_d2lmda and vers & calc::energy) {
               energy(vers);
               copyGradientFlat(calc::grad, dg, dfdlx, dfdly, dfdlz);
               for (size_t i = 0; i < dg0.size(); ++i)
                  dd = std::max(dd, std::fabs(dg[i] - dg0[i]));
            }
         }
         if (vers & calc::virial) {
            for (int i = 0; i < 9; ++i) {
               vmax = std::max(vmax, std::fabs(v.v[ALL][i]));
               dv = std::max(dv, std::fabs(v.v[k][i] - v.v[ALL][i]));
            }
         }
         CAPTURE(d, dd, dv, vmax);
         CHECK(d < 2.0e-5 * gmax);
         CHECK(dd < 4.0e-5 * gmax);
         CHECK(dv <= 2.0e-5 * vmax);
      }
   }

   // The largest difference between the gradient g of waters a and b, as testLmdaSnapshot has it, and the slope of the
   // energy; gmax is the largest component.
   double gradError(int a, int b, const std::vector<double>& g, double& gmax)
   {
      const double h = 0.001;
      double err = 0;
      gmax = 0;
      for (int i : {a, a + 1, a + 2, b, b + 1, b + 2}) {
         for (int d = 0; d < 3; ++d) {
            const pos_prec p0 = p[d][i];
            energy_prec e[2];
            for (int m = 0; m < 2; ++m) {
               p[d][i] = p0 + (m ? h : -h);
               put();
               energy(calc::v0);
               copyEnergy(calc::energy, &e[m]);
            }
            p[d][i] = p0;
            const double gi = getGradientComponent(g, i, d);
            gmax = std::max(gmax, std::fabs(gi));
            err = std::max(err, std::fabs((e[1] - e[0]) / (2 * h) - gi));
         }
      }
      put();
      return err;
   }
};
}

// tilePairs_cu1 sums the pairs of a tile in 32-bit fixed point, and adds a pair with a force above 32 kcal/mol/A on
// its own, since 32 of them might not fit. A water is drawn close to another, which makes such pairs of repulsion,
// multipoles and polarization, and, at the shortest distance, pairs of repulsion above 1024 kcal/mol/A, any of which
// would overflow the sums. The gradient of the two waters is the slope of the energy.
TEST_CASE("TilePairs-Contact", "[ff][localtiles][amoeba][aplus][hippo][expol][mpole][polar][repuls][L2]")
{
   const std::string water = "parameters water19.prm\nrepulsion-cutoff 6.0\n" + kCut6;
   const std::string elec = "multipoleterm only\npolarizeterm\npolar-eps 0.0000001\n";
   struct Term
   {
      LocalCase c;
      double r;    // between the oxygens
      double gmin; // the largest component of the gradient is above it
   };
   auto add = [](LocalCase c, const std::string& extra) {
      c.extra += extra;
      return c;
   };
   const Term terms[] = {
      {{kWater, nullptr, "hippo/water19.prm", water + "repulsionterm only\n", {}}, 1.0, 4096},
      {{kWater, nullptr, "hippo/water19.prm", water + "multipoleterm only\n", {}}, 1.6, 128},
      {add(hippoCase(kWater), elec + "chgtrnterm\n"), 1.6, 128},
      {{kWater, "expol/expolw.key", "expol/expol.prm", kCut6 + "polar-eps 0.0000001\n", {}}, 1.6, 128},
      {{kWater, "expol/expolw.key", "expol/expol.prm", kCut6 + elec, {}, Precond::NONE, Fuse::EMPLARCHGPEN}, 1.6, 128},
      {add(amoebaCase(kWater), elec), 1.6, 128},
      {add(aplusCase(kWater), elec), 1.6, 128},
      {add(aplusCase(kWater), elec + kNoFlux), 1.6, 128},
   };
   for (const Term& t : terms) {
      INFO(t.c.prm << "\n" << t.c.extra);
      const std::string files = TINKER9_DIRSTR "/test/file/";
      TestFile fx(files + t.c.xyz, "contact.xyz");
      TestFile fk(t.c.key ? files + t.c.key : "", "contact.key", t.c.extra);
      TestFile fp(files + t.c.prm);
      const char* argv[] = {"dummy", "contact.xyz"};
      TestSession session(2, argv);
      rc_flag = calc::xyz | calc::mass | (calc::vmask & ~calc::analyz);
      session.init();
      requireFused(t.c);

      WaterMover w;
      int a = 0, b = w.closest(0);
      for (int i = 3; i < n; i += 3) {
         const int k = w.closest(i);
         if (w.dist(i, k) < w.dist(a, b))
            a = i, b = k;
      }
      w.pull(a, b, t.r);
      const TestLmdaSnapshot s = testLmdaSnapshot();
      double gmax;
      const double err = w.gradError(a, b, s.g, gmax);
      CAPTURE(gmax, err);
      CHECK(gmax > t.gmin);
      CHECK(err < 1.5e-3 * gmax);
      w.checkVersions(gmax);
      session.end();
   }
}

// The same with a half charged, or half grown, water drawn to another: the first derivatives take single topology
// polarization, and the second ones dual topology. The derivatives with lambda of the energy and of the gradient are
// their slopes.
TEST_CASE("TilePairs-Contact-Lambda",
   "[ff][localtiles][amoeba][aplus][hippo][expol][mpole][polar][repuls][disp][chgtrn][ehal][echglj][testlmda][L2]")
{
   const std::string elec = "multipoleterm only\npolarizeterm\npolar-eps 0.0000001\n";
   auto add = [](LocalCase c, const std::string& extra) {
      c.extra += extra;
      return c;
   };
   struct Term
   {
      LocalCase c;
      double lambda; // the soft cores leave little of the forces at a half
      double gmin;   // the largest component of the gradient is above it
      double dmin;   // and that of its derivative with lambda
   };
   const Term terms[] = {
      {add(amoebaCase(kWater), elec), 0.5, 64, 64},
      {add(aplusCase(kWater), elec), 0.5, 64, 64},
      {add(aplusCase(kWater), elec + kNoFlux), 0.5, 64, 64},
      {add(hippoCase(kWater), elec), 0.5, 64, 64},
      {{kWater, "expol/expolw.key", "expol/expol.prm", kCut6 + elec, {}, Precond::NONE, Fuse::EMPLARCHGPEN}, 0.5, 64,
         64},
      {amoebaVdwCase(kWater), 0.9, 8, 64},
      {apart(hippoCase(kWater), "repulsionterm only\n"), 0.9, 64, 64},
      {apart(hippoCase(kWater), "dispersionterm only\n"), 0.9, 4, 32},
      {apart(hippoCase(kWater), "chgtrnterm only\n"), 0.9, 64, 64},
      {{"trunc8/octwater.xyz", "trunc8/octtip3p.key", nullptr, "\ncutoff 5.0\nvdwterm only\nchargeterm\n", {},
          Precond::NONE, Fuse::ECHGLJ},
         0.9, 64, 64},
   };
   for (const Term& t : terms) {
      const LocalCase& c = t.c;
      for (int order : {1, 2}) {
         INFO(c.extra << ", order " << order);
         TestLmdaFlagReset lmdaReset;
         const std::string files = TINKER9_DIRSTR "/test/file/";
         TestFile fx(files + c.xyz, "contact.xyz");
         TestFile fk(c.key ? files + c.key : "", "contact.key",
            c.extra + polLmda(order)
               + "ele-lmda-exp 2\npol-lmda-exp 2\nvdw-lmda-exp 2\n" // a second derivative that is not zero
               + "lambda " + std::to_string(t.lambda) + "\n");
         std::unique_ptr<TestFile> fp;
         if (c.prm)
            fp.reset(new TestFile(files + c.prm));
         const char* argv[] = {"dummy", "contact.xyz"};
         TestSession session(2, argv);
         rc_flag = calc::xyz | calc::mass | (calc::vmask & ~calc::analyz);
         session.init();
         requireFused(c, order);

         WaterMover w;
         const int a = 0, b = w.closest(a);
         w.pull(a, b, 1.6);
         const TestLmdaSnapshot s = testLmdaSnapshot();
         double gmax;
         const double err = w.gradError(a, b, s.g, gmax);
         w.checkVersions(gmax);

         const double h = t.lambda > 0.5 ? 0.001 : 0.01;
         TestLmdaSnapshot m[2];
         for (int k = 0; k < 2; ++k) {
            lambda = t.lambda + (k ? h : -h);
            mapSubLambda();
            m[k] = testLmdaSnapshot();
         }
         const double dedl = (m[1].e - m[0].e) / (2 * h);
         CAPTURE(gmax, err, s.dedl, dedl);
         CHECK(gmax > t.gmin);
         CHECK(err < 1.5e-3 * gmax);
         CHECK(std::fabs(s.dedl - dedl) < 2.0e-3 * std::fabs(dedl));
         if (order == 2) {
            double dmax = 0, derr = 0;
            for (size_t i = 0; i < s.dfdl.size(); ++i) {
               dmax = std::max(dmax, std::fabs(s.dfdl[i]));
               derr = std::max(derr, std::fabs((m[1].g[i] - m[0].g[i]) / (2 * h) - s.dfdl[i]));
            }
            const double d2 = (m[1].dedl - m[0].dedl) / (2 * h);
            CAPTURE(dmax, derr, s.d2edl2, d2);
            CHECK(dmax > t.dmin);
            CHECK(derr < 2.0e-3 * dmax);
            CHECK(std::fabs(s.d2edl2 - d2) < 5.0e-3 * std::fabs(d2));
         }
         session.end();
      }
   }
}

// An annihilated water may lie on top of another. The tiles must leave out its pairs, whose terms are not finite, and
// the energy and the gradient do not depend on where it is.
TEST_CASE("TilePairs-Overlap-Lambda",
   "[ff][localtiles][amoeba][aplus][hippo][mpole][polar][repuls][disp][chgtrn][ehal][testlmda][L2]")
{
   const std::string elec = "multipoleterm only\npolarizeterm\n";
   auto add = [](LocalCase c, const std::string& extra) {
      c.extra += extra;
      return c;
   };
   const LocalCase cases[] = {add(amoebaCase(kWater), elec), add(aplusCase(kWater), elec), add(hippoCase(kWater), elec),
      amoebaVdwCase(kWater),
      apart(hippoCase(kWater), "repulsionterm only\ndispersionterm\nchgtrnterm\nvdw-annihilate\n")};
   for (const LocalCase& c : cases) {
      for (int order : {1, 2}) {
         INFO(c.prm << ", order " << order);
         TestLmdaFlagReset lmdaReset;
         const std::string files = TINKER9_DIRSTR "/test/file/";
         TestFile fx(files + c.xyz, "contact.xyz");
         // the cube of lambda, so that the scales have no slope or curvature at zero either
         TestFile fk("", "contact.key",
            c.extra + "ligand -1 3\nele-lmda-map exp\nele-lmda-exp 3\npol-lmda-map exp\npol-lmda-exp 3\n"
               + "vdw-lmda-map exp\nvdw-lmda-exp 3\nlambda 0.0\n"
               + (order == 2 ? "lambda-deriv2\n" : "lambda-deriv\n"));
         TestFile fp(files + c.prm);
         const char* argv[] = {"dummy", "contact.xyz"};
         TestSession session(2, argv);
         rc_flag = calc::xyz | calc::mass | (calc::vmask & ~calc::analyz);
         session.init();
         requireFused(c, order);

         WaterMover w;
         const TestLmdaSnapshot apart = testLmdaSnapshot();
         const int b = w.closest(0);
         // dispersion and repulsion divide by the distance
         const double shift = c.extra.find("repulsionterm") == std::string::npos ? 0 : 0.05;
         for (auto& v : w.p)
            for (int i = 0; i < 3; ++i)
               v[i] = v[b + i] + shift;
         w.put();
         const TestLmdaSnapshot over = testLmdaSnapshot();
         REQUIRE(std::isfinite(over.e));
         REQUIRE(std::isfinite(over.dedl));
         testLmdaCompare(apart, over, 1.0e-3, 1.0e-3, 1.0e-2);
         session.end();
      }
   }
}
#endif
