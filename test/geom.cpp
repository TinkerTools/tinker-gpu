#include "ff/atom.h"
#include "ff/colvar.h"
#include "ff/energy.h"
#include "ff/potent.h"
#include "tool/ioprint.h"
#include "tool/xtesthelper.h"

#include "test.h"
#include "testrt.h"

#include <cmath>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <tinker/detail/atomid.hh>
#include <tinker/detail/atoms.hh>
#include <tinker/detail/boxes.hh>
#include <tinker/detail/group.hh>
#include <tinker/detail/molcul.hh>
#include <tinker/detail/restrn.hh>
#include <tinker/routines.h>
#include <vector>

using namespace tinker;

TEST_CASE("Geom-Group-Local-Frame2", "[ff][egeom][local-frame2][L1]")
{
   const char* k = "test_local_frame2.key";
   const char* k0 = R"**(
a-axis   30.0

group 1     5
group 2   7,8
group 3 -9,14

# force dist1 (dist2)
restrain-groups 1 2  2.1     1.3
restrain-groups 2 3  5.3     2.9 3.7
restrainterm        only
)**";
   const char* x = "test_local_frame2.xyz";
   const char* argv[] = {"dummy", x};
   int argc = 2;
   int usage = calc::xyz | calc::mass | calc::vmask;

   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fx1(TINKER9_DIRSTR "/test/file/local_frame/local_frame2.xyz", x);
   TestFile fke(TINKER9_DIRSTR "/test/file/local_frame/local_frame.key", k, k0);

   TestReference r(TINKER9_DIRSTR "/test/ref/geom.1.txt");
   auto ref_e = r.getEnergy();
   auto ref_v = r.getVirial();
   auto ref_count = r.getCount();
   auto ref_g = r.getGradient();

   const double eps_e = 0.0001;
   const double eps_g = 0.0001;
   const double eps_v = 0.001;

   TestSession session(argc, argv);
   rc_flag = usage;
   session.init();

   energy(calc::v3);
   COMPARE_REALS(esum, ref_e, eps_e);
   COMPARE_INTS(countBondedTerm(Potent::GEOM), ref_count);

   energy(calc::v1);
   COMPARE_REALS(esum, ref_e, eps_e);
   COMPARE_GRADIENT(ref_g, eps_g);
   for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
         COMPARE_REALS(vir[i * 3 + j], ref_v[i][j], eps_v);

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

TEST_CASE("Geom-Distance-Local-Frame2", "[ff][egeom][local-frame2][L1]")
{
   const char* k = "test_local_frame2.key";
   const char* k0 = R"**(
a-axis   30.0

restrain-distance   3  4  10.0  0.1  0.5
restrainterm        only
)**";
   const char* x = "test_local_frame2.xyz";
   const char* argv[] = {"dummy", x};
   int argc = 2;
   int usage = calc::xyz | calc::mass | calc::vmask;

   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fx1(TINKER9_DIRSTR "/test/file/local_frame/local_frame2.xyz", x);
   TestFile fke(TINKER9_DIRSTR "/test/file/local_frame/local_frame.key", k, k0);

   TestReference r(TINKER9_DIRSTR "/test/ref/geom.2.txt");
   auto ref_e = r.getEnergy();
   auto ref_v = r.getVirial();
   auto ref_count = r.getCount();
   auto ref_g = r.getGradient();

   const double eps_e = 0.0001;
   const double eps_g = 0.0001;
   const double eps_v = 0.001;

   TestSession session(argc, argv);
   rc_flag = usage;
   session.init();

   energy(calc::v3);
   COMPARE_REALS(esum, ref_e, eps_e);
   COMPARE_INTS(countBondedTerm(Potent::GEOM), ref_count);

   energy(calc::v1);
   COMPARE_REALS(esum, ref_e, eps_e);
   COMPARE_GRADIENT(ref_g, eps_g);
   for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
         COMPARE_REALS(vir[i * 3 + j], ref_v[i][j], eps_v);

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

TEST_CASE("Geom-Angle-Local-Frame2", "[ff][egeom][local-frame2][L1]")
{
   const char* k = "test_local_frame2.key";
   const char* k0 = R"**(
a-axis   30.0

restrain-angle      4  3  5  16414.0317501  115.0 # 5.0*radian**2
restrainterm        only
)**";
   const char* x = "test_local_frame2.xyz";
   const char* argv[] = {"dummy", x};
   int argc = 2;
   int usage = calc::xyz | calc::mass | calc::vmask;

   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fx1(TINKER9_DIRSTR "/test/file/local_frame/local_frame2.xyz", x);
   TestFile fke(TINKER9_DIRSTR "/test/file/local_frame/local_frame.key", k, k0);

   TestReference r(TINKER9_DIRSTR "/test/ref/geom.3.txt");
   auto ref_e = r.getEnergy();
   auto ref_v = r.getVirial();
   auto ref_count = r.getCount();
   auto ref_g = r.getGradient();

   const double eps_e = 0.0001;
   const double eps_g = 0.0001;
   const double eps_v = 0.001;

   TestSession session(argc, argv);
   rc_flag = usage;
   session.init();

   energy(calc::v3);
   COMPARE_REALS(esum, ref_e, eps_e);
   COMPARE_INTS(countBondedTerm(Potent::GEOM), ref_count);

   energy(calc::v1);
   COMPARE_REALS(esum, ref_e, eps_e);
   COMPARE_GRADIENT(ref_g, eps_g);
   for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
         COMPARE_REALS(vir[i * 3 + j], ref_v[i][j], eps_v);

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

TEST_CASE("Geom-Torsion-Local-Frame2", "[ff][egeom][local-frame2][L1]")
{
   const char* k = "test_local_frame2.key";
   const char* k0 = R"**(
a-axis   30.0

restrain-torsion    9  10  11  12  3282.80635001  -160.0 # radian**2
restrainterm        only
)**";
   const char* x = "test_local_frame2.xyz";
   const char* argv[] = {"dummy", x};
   int argc = 2;
   int usage = calc::xyz | calc::mass | calc::vmask;

   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fx1(TINKER9_DIRSTR "/test/file/local_frame/local_frame2.xyz", x);
   TestFile fke(TINKER9_DIRSTR "/test/file/local_frame/local_frame.key", k, k0);

   TestReference r(TINKER9_DIRSTR "/test/ref/geom.4.txt");
   auto ref_e = r.getEnergy();
   auto ref_v = r.getVirial();
   auto ref_count = r.getCount();
   auto ref_g = r.getGradient();

   const double eps_e = testGetEps(0.00075, 0.0005);
   const double eps_g = testGetEps(0.15, 0.1);
   const double eps_v = testGetEps(0.0025, 0.0015);

   TestSession session(argc, argv);
   rc_flag = usage;
   session.init();

   energy(calc::v3);
   COMPARE_REALS(esum, ref_e, eps_e);
   COMPARE_INTS(countBondedTerm(Potent::GEOM), ref_count);

   energy(calc::v1);
   COMPARE_REALS(esum, ref_e, eps_e);
   COMPARE_GRADIENT(ref_g, eps_g);
   for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
         COMPARE_REALS(vir[i * 3 + j], ref_v[i][j], eps_v);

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

TEST_CASE("Geom-Position-Local-Frame2", "[ff][egeom][local-frame2][L1]")
{
   const char* k = "test_local_frame2.key";
   const char* k0 = R"**(
a-axis   30.0

restrain-position   3  0.0  0.0  0.0  5.0  0.0
restrainterm        only
)**";
   const char* x = "test_local_frame2.xyz";
   const char* argv[] = {"dummy", x};
   int argc = 2;
   int usage = calc::xyz | calc::mass | calc::vmask;

   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fx1(TINKER9_DIRSTR "/test/file/local_frame/local_frame2.xyz", x);
   TestFile fke(TINKER9_DIRSTR "/test/file/local_frame/local_frame.key", k, k0);

   TestReference r(TINKER9_DIRSTR "/test/ref/geom.5.txt");
   auto ref_e = r.getEnergy();
   auto ref_v = r.getVirial();
   auto ref_count = r.getCount();
   auto ref_g = r.getGradient();

   const double eps_e = 0.0005;
   const double eps_g = 0.1000;
   const double eps_v = 0.0015;

   TestSession session(argc, argv);
   rc_flag = usage;
   session.init();

   energy(calc::v3);
   COMPARE_REALS(esum, ref_e, eps_e);
   COMPARE_INTS(countBondedTerm(Potent::GEOM), ref_count);

   energy(calc::v1);
   COMPARE_REALS(esum, ref_e, eps_e);
   COMPARE_GRADIENT(ref_g, eps_g);
   for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
         COMPARE_REALS(vir[i * 3 + j], ref_v[i][j], eps_v);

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

namespace {
// The keys of test/file/geom, mirrored from tinker test/file/geom, all on the
// local frame fixture: a 30 A cube in which Na+ (atom 1) sits across the box
// edge from the other molecules, so every restraint on it spans the edge.
const char* kLfKey = "test_local_frame2.key";
const char* kLfXyz = "test_local_frame2.xyz";
const char* kLfPrm = TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm";
const char* kLfSrc = TINKER9_DIRSTR "/test/file/local_frame/local_frame2.xyz";

std::string geomKey(const char* name)
{
   return std::string(TINKER9_DIRSTR "/test/file/geom/") + name + ".key";
}

// One key of test/file/geom against its reference, as the Fortran
// test_geom_case: energy and count, gradient and virial, and analysis.
void geomMultiCase(const char* name, const char* ref)
{
   TestFile fpr(kLfPrm);
   TestFile fxy(kLfSrc, kLfXyz);
   TestFile fke(geomKey(name), kLfKey);
   const char* argv[] = {"dummy", kLfXyz};

   TestReference r(ref);
   const auto ref_e = r.getEnergy();
   const auto ref_v = r.getVirial();
   const auto ref_g = r.getGradient();
   double ref_eg;
   int ref_count;
   r.getEnergyCountByName("Geometric Restraints", ref_eg, ref_count);
   REQUIRE(r.getGradientCount() == 18);

   const double eps_e = 1.0e-3, eps_g = 1.0e-3, eps_v = 2.0e-3;
   TestSession session(2, argv);
   rc_flag = calc::xyz | calc::mass | calc::vmask;
   session.init();

   energy(calc::v3);
   COMPARE_REALS(energy_eg, ref_eg, eps_e);
   COMPARE_INTS(countBondedTerm(Potent::GEOM), ref_count);

   for (int vers : {calc::v1, calc::v4, calc::v5, calc::v6}) {
      INFO("vers " << vers);
      energy(vers);
      if (vers & calc::energy)
         COMPARE_REALS(esum, ref_e, eps_e);
      COMPARE_GRADIENT(ref_g, eps_g);
      if (vers & calc::virial)
         for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
               COMPARE_REALS(vir[i * 3 + j], ref_v[i][j], eps_v);
   }
   session.end();
}

// Moves each molecule by a different lattice vector, without wrapping, as the
// Fortran geom_molshift: Na+, the first molecule, by minus the sum of the
// lattice vectors, next to the others. On the host coordinates, then copied
// to the device; the Fortran lvec(m,j), component j of lattice vector m, is
// lvec[j][m] here.
void geomMolShift()
{
   const int ks[6][3] = {{-1, -1, -1}, {1, 0, 0}, {0, -1, 0}, {0, 0, 1}, {1, 1, 0}, {-1, 0, 1}};
   for (int m = 0; m < molcul::nmol; ++m) {
      const int* k = ks[m % 6];
      double t[3];
      for (int j = 0; j < 3; ++j)
         t[j] = k[0] * boxes::lvec[j][0] + k[1] * boxes::lvec[j][1] + k[2] * boxes::lvec[j][2];
      for (int i = molcul::imol[2 * m] - 1; i < molcul::imol[2 * m + 1]; ++i) {
         const int a = molcul::kmol[i] - 1;
         atoms::x[a] += t[0];
         atoms::y[a] += t[1];
         atoms::z[a] += t[2];
      }
   }
   syncXyzFromHost();
}
}

TEST_CASE("Geom-Distance-Multi", "[ff][egeom][local-frame2][L1]")
{
   geomMultiCase("distance_multi", TINKER9_DIRSTR "/test/ref/geom.6.txt");
}

TEST_CASE("Geom-Angle-Multi", "[ff][egeom][local-frame2][L1]")
{
   geomMultiCase("angle_multi", TINKER9_DIRSTR "/test/ref/geom.7.txt");
}

TEST_CASE("Geom-Torsion-Multi", "[ff][egeom][local-frame2][L1]")
{
   geomMultiCase("torsion_multi", TINKER9_DIRSTR "/test/ref/geom.8.txt");
}

TEST_CASE("Geom-All-Multi", "[ff][egeom][local-frame2][L1]")
{
   geomMultiCase("restrain_all", TINKER9_DIRSTR "/test/ref/geom.9.txt");
}

TEST_CASE("Geom-Latshift", "[ff][egeom][local-frame2][L2]")
{
   // Each molecule moved by its own lattice vector leaves the energy,
   // gradient, virial and analysis of every key unchanged; the default
   // targets give no energy before and after the moves.
   TestFile fpr(kLfPrm);
   TestFile fxy(kLfSrc, kLfXyz);
   const char* argv[] = {"dummy", kLfXyz};
   for (const char* name : {"distance_multi", "angle_multi", "torsion_multi", "restrain_all", "default_multi"}) {
      INFO(name);
      TestFile fke(geomKey(name), kLfKey);
      TestSession session(2, argv);
      rc_flag = calc::xyz | calc::mass | calc::vmask;
      session.init();

      std::vector<double> g0, g1;
      energy(calc::v1);
      const double e0 = esum;
      copyGradientFlat(calc::grad, g0);
      const std::vector<double> v0(vir, vir + 9);
      energy(calc::v3);
      const double ea0 = energy_eg;
      REQUIRE(ea0 == Approx(e0).margin(1.0e-6));
      if (std::string(name) == "default_multi")
         REQUIRE(e0 == Approx(0).margin(1.0e-4));

      geomMolShift();
      energy(calc::v0);
      REQUIRE(esum == Approx(e0).margin(1.0e-4));
      energy(calc::v1);
      REQUIRE(esum == Approx(e0).margin(1.0e-4));
      copyGradientFlat(calc::grad, g1);
      // relative too: a stiff angle (K 2000) has gradients over 100, whose
      // float round-off from atoms moved 30 A is about 1e-2
      REQUIRE(g1.size() == g0.size());
      for (size_t k = 0; k < g0.size(); ++k) {
         INFO("gradient " << k);
         REQUIRE(g1[k] == Approx(g0[k]).epsilon(1.0e-4).margin(1.0e-4));
      }
      for (int k = 0; k < 9; ++k) {
         INFO("virial " << k);
         REQUIRE(vir[k] == Approx(v0[k]).epsilon(1.0e-4).margin(1.0e-2));
      }
      energy(calc::v3);
      REQUIRE(energy_eg == Approx(ea0).margin(1.0e-4));
      session.end();
   }
}

TEST_CASE("Geom-Massless", "[ff][egeom][local-frame2][L2]")
{
   // As the Fortran test_geom_massless: Cl- and NH3 have no mass in the
   // groups of massless.key, Cl- as the anchor molecule of group 1 and NH3 as
   // another molecule of group 2. Neither moves a group center, so energy,
   // gradient, virial and analysis must match massless_ref.key, whose groups
   // leave them out. The fixture is moved by half the box along x and y, where
   // a massless center taken at the origin would be past the placement limit,
   // and each molecule then by a lattice vector.
   TestFile fpr(kLfPrm);
   std::ifstream in(kLfSrc);
   std::string text, line;
   for (int i = 0; std::getline(in, line); ++i) {
      if (i > 0) {
         std::istringstream ss(line);
         int k;
         std::string name, rest;
         double c[3];
         ss >> k >> name >> c[0] >> c[1] >> c[2];
         std::getline(ss, rest);
         line = format("%6d  %-3s%12.6f%12.6f%12.6f", k, name, c[0] + 15, c[1] + 15, c[2]) + rest;
      }
      text += line + "\n";
   }
   TestFile fxy("", kLfXyz, text);
   const char* argv[] = {"dummy", kLfXyz};

   double e0 = 0, ea0 = 0;
   std::vector<double> g0, v0;
   for (const char* name : {"massless_ref", "massless"}) {
      INFO(name);
      TestFile fke(geomKey(name), kLfKey);
      TestSession session(2, argv);
      rc_flag = calc::xyz | calc::mass | calc::vmask;
      session.init();
      geomMolShift();
      if (g0.empty()) {
         energy(calc::v1);
         e0 = esum;
         copyGradientFlat(calc::grad, g0);
         v0.assign(vir, vir + 9);
         energy(calc::v3);
         ea0 = energy_eg;
         REQUIRE(e0 == Approx(41.6414).margin(1.0e-3));
         REQUIRE(ea0 == Approx(e0).margin(1.0e-4));
      } else {
         std::vector<double> g;
         energy(calc::v0);
         REQUIRE(esum == Approx(e0).margin(1.0e-4));
         energy(calc::v1);
         REQUIRE(esum == Approx(e0).margin(1.0e-4));
         copyGradientFlat(calc::grad, g);
         REQUIRE(g.size() == g0.size());
         for (size_t k = 0; k < g0.size(); ++k) {
            INFO("gradient " << k);
            REQUIRE(g[k] == Approx(g0[k]).margin(1.0e-4));
         }
         for (int k = 0; k < 9; ++k) {
            INFO("virial " << k);
            REQUIRE(vir[k] == Approx(v0[k]).margin(1.0e-3));
         }
         energy(calc::v3);
         REQUIRE(energy_eg == Approx(ea0).margin(1.0e-4));
      }
      session.end();
   }
}

TEST_CASE("Geom-Multi-FD", "[ff][egeom][local-frame2][L3]")
{
   // One restraint of each kind, every molecule moved by a lattice vector:
   // the gradient against central differences of the energy, and the
   // diagonal virial against strains of the coordinates and the box (the
   // tethered restraints are at the origin, which strains leave in place).
   TestFile fpr(kLfPrm);
   TestFile fxy(kLfSrc, kLfXyz);
   TestFile fke(geomKey("restrain_all"), kLfKey);
   const char* argv[] = {"dummy", kLfXyz};
   {
      TestSession session(2, argv);
      FdTestOptions opts;
      // round-off in mixed precision falls as 1/step: the shifted
      // coordinates (up to 60 A) leave 5e-3 at a step of 5e-3, 2.4e-3 at 1e-2
      opts.eps = sizeof(real) == 8 ? 5.0e-3 : 1.0e-2;
      rc_flag = testgradFlags(opts);
      session.init();
      geomMolShift();
      const auto r = testgradEvaluate(opts);
      REQUIRE(r.energy > 1.0);
      testRequireNear(r.gnumer, r.ganlyt, sizeof(real) == 8 ? 1.0e-4 : 5.0e-3);
      session.end();
   }
   {
      TestSession session(2, argv);
      rc_flag = testvirFlags();
      session.init();
      geomMolShift();
      const auto r = testvirEvaluate(0.02);
      REQUIRE(r.numer);
      // the same round-off reaches the strained energies, 0.02 of 52 in mixed
      // precision on some builds
      const double vtol = sizeof(real) == 8 ? 2.0e-2 : 5.0e-2;
      for (int k : {0, 4, 8}) {
         INFO("virial " << k);
         REQUIRE(r.vnumer[k] == Approx(r.vanlyt[k]).margin(vtol));
      }
      session.end();
   }
}

namespace {
// The B-DNA duplex of test/file/bdna3, mirrored from tinker test/file/geom:
// two strands of 379 atoms, restrained by groups that span both strands.
const char* kDnaXyzSrc = TINKER9_DIRSTR "/test/file/bdna3/bdna3.xyz";
const char* kDnaPrmSrc = TINKER9_DIRSTR "/test/file/commit_4f11c0d4/charmm36m.prm";
const char* kDnaXyz = "test_geom_dna.xyz";
const char* kDnaKey = "test_geom_dna.key";

// Turned copy irot (1 to 8) of the stored coordinates x0, as the Fortran
// geom_dnaturn: about their mean by a fixed angle and axis, then shifted
// toward or past the faces of the box; on the host.
void dnaTurn(int irot, const std::vector<double>& x0)
{
   const double ang[8] = {0, 2, 37, 90, 133, 200, 290, 61};
   const double ax[8][3] = {{0, 0, 1}, {0, 0, 1}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}, {1, 1, 1}, {1, -1, 2}, {2, 1, -3}};
   const double sh[8][3] = {
      {0, 0, 0}, {0, 0, 0}, {24, 0, 0}, {0, 23, 11}, {-20, 7, 24}, {13, -24, 5}, {25, 25, 25}, {-17, 30, -9}};
   const int i = irot - 1;
   const double norm = std::sqrt(ax[i][0] * ax[i][0] + ax[i][1] * ax[i][1] + ax[i][2] * ax[i][2]);
   const double k[3] = {ax[i][0] / norm, ax[i][1] / norm, ax[i][2] / norm};
   const double ct = std::cos(ang[i] * M_PI / 180), st = std::sin(ang[i] * M_PI / 180);
   const double r[3][3] = {{ct + (1 - ct) * k[0] * k[0], (1 - ct) * k[0] * k[1] - st * k[2],
                              (1 - ct) * k[0] * k[2] + st * k[1]},
      {(1 - ct) * k[1] * k[0] + st * k[2], ct + (1 - ct) * k[1] * k[1], (1 - ct) * k[1] * k[2] - st * k[0]},
      {(1 - ct) * k[2] * k[0] - st * k[1], (1 - ct) * k[2] * k[1] + st * k[0], ct + (1 - ct) * k[2] * k[2]}};
   const int na = atoms::n;
   double c[3] = {0, 0, 0};
   for (int a = 0; a < na; ++a)
      for (int j = 0; j < 3; ++j)
         c[j] += x0[3 * a + j] / na;
   double* p[3] = {atoms::x, atoms::y, atoms::z};
   for (int a = 0; a < na; ++a) {
      const double d[3] = {x0[3 * a] - c[0], x0[3 * a + 1] - c[1], x0[3 * a + 2] - c[2]};
      for (int j = 0; j < 3; ++j)
         p[j][a] = c[j] + sh[i][j] + r[j][0] * d[0] + r[j][1] * d[1] + r[j][2] * d[2];
   }
}

// Moves one strand by a lattice vector, as the Fortran geom_dnashift: strand 2
// for an even irot and strand 1 for an odd one; copy 1 is left as wrapped.
void dnaShift(int irot)
{
   if (irot <= 1)
      return;
   const int first = (irot % 2 == 0 ? 379 : 0), last = (irot % 2 == 0 ? atoms::n : 379);
   const int j = irot % 3;
   const double sgn = (irot % 4 >= 2 ? -1 : 1);
   for (int a = first; a < last; ++a) {
      atoms::x[a] += sgn * boxes::lvec[0][j];
      atoms::y[a] += sgn * boxes::lvec[1][j];
      atoms::z[a] += sgn * boxes::lvec[2][j];
   }
}

// The group energy from the whole host coordinates, as the Fortran
// geom_dnatrue: the sum over the restraints, all of force 1 with walls at 0,
// of the squared distance between the group centers, nothing imaged.
double dnaTrue()
{
   double e = 0;
   for (int i = 0; i < restrn::ngfix; ++i) {
      double c[2][3] = {};
      for (int m = 0; m < 2; ++m) {
         const int ig = restrn::igfix[2 * i + m];
         for (int jj = group::igrp[2 * ig] - 1; jj < group::igrp[2 * ig + 1]; ++jj) {
            const int k = group::kgrp[jj] - 1;
            c[m][0] += atomid::mass[k] * atoms::x[k];
            c[m][1] += atomid::mass[k] * atoms::y[k];
            c[m][2] += atomid::mass[k] * atoms::z[k];
         }
         for (int j = 0; j < 3; ++j)
            c[m][j] /= std::max(1.0, group::grpmass[ig]);
      }
      for (int j = 0; j < 3; ++j)
         e += (c[0][j] - c[1][j]) * (c[0][j] - c[1][j]);
   }
   return e;
}

// Group restraints spanning both strands of the duplex, in a box that holds
// it only once from its first atom: each turned copy, wrapped by "bounds" and
// with one strand moved by a lattice vector, must give the energy of its whole
// coordinates (for the default targets, zero) on every path.
void dnaCase(const char* box, bool dflt)
{
   TestFile fpr(kDnaPrmSrc);
   TestFile fxy(kDnaXyzSrc, kDnaXyz);
   TestFile fke(std::string(TINKER9_DIRSTR "/test/file/bdna3/bdna3_") + box + ".key", kDnaKey);
   const char* argv[] = {"dummy", kDnaXyz};
   TestSession session(2, argv);
   rc_flag = calc::xyz | calc::mass | calc::vmask;
   session.init();
   std::vector<double> x0(3 * atoms::n);
   for (int a = 0; a < atoms::n; ++a) {
      x0[3 * a] = atoms::x[a];
      x0[3 * a + 1] = atoms::y[a];
      x0[3 * a + 2] = atoms::z[a];
   }
   for (int irot = 1; irot <= 8; ++irot) {
      INFO("turn " << irot);
      dnaTurn(irot, x0);
      const double etrue = (dflt ? 0 : dnaTrue());
      tinker_f_bounds();
      dnaShift(irot);
      syncXyzFromHost();
      const double eps = 1.0e-3 * std::max(1.0, etrue * 1.0e-2);
      energy(calc::v0);
      REQUIRE(esum == Approx(etrue).margin(eps));
      energy(calc::v1);
      REQUIRE(esum == Approx(etrue).margin(eps));
      energy(calc::v3);
      REQUIRE(energy_eg == Approx(etrue).margin(eps));
   }
   session.end();
}
}

TEST_CASE("Geom-Duplex-Cube", "[ff][egeom][bdna3][L2]")
{
   dnaCase("cube", false);
}

TEST_CASE("Geom-Duplex-Oct", "[ff][egeom][bdna3][L2]")
{
   dnaCase("oct", false);
}

TEST_CASE("Geom-Duplex-Default", "[ff][egeom][bdna3][L2]")
{
   dnaCase("default", true);
}

TEST_CASE("Geom-Torsion-Turn", "[ff][egeom][local-frame2][L1]")
{
   // Walls of 180 and -180 hold the torsion at 180, as one wall of 180 does
   // (57.0382 from the Fortran analyze); walls of -180 and 180 are a whole
   // turn and hold nothing.
   TestFile fpr(kLfPrm);
   TestFile fxy(kLfSrc, kLfXyz);
   const char* argv[] = {"dummy", kLfXyz};
   auto check = [&](const char* walls, double e) {
      INFO(walls);
      TestFile fke("", kLfKey,
         std::string("parameters amoeba09\na-axis 30.0\nrestrainterm only\nrestrain-torsion 16 15 9 10 10.0 ") + walls
            + "\n");
      TestSession session(2, argv);
      rc_flag = calc::xyz | calc::mass | calc::vmask;
      session.init();
      COMPARE_INTS(countBondedTerm(Potent::GEOM), 1);
      energy(calc::v0);
      COMPARE_REALS(esum, e, 1.0e-3);
      session.end();
   };
   check("180.0 -180.0", 57.0382);
   check("180.0", 57.0382);
   check("-180.0 180.0", 0.0);
}

namespace {
std::string testFileText(const char* file)
{
   std::ifstream in(file);
   return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// The local frame fixture with hydrogen 5 of the water of oxygen 3 moved by
// the box edge, so that the water is split.
std::string splitWater()
{
   std::ifstream in(kLfSrc);
   std::string text, line;
   for (int i = 0; std::getline(in, line); ++i)
      text += (i == 5 ? "     5  H     28.404961   -1.273391    2.032285    37     3" : line) + "\n";
   return text;
}
}

TEST_CASE("Geom-Position-Split", "[ff][egeom][local-frame2][L1]")
{
   // A position restraint of one atom reads nothing of its molecule, so a
   // molecule split across the box edge runs, with the energy, gradient and
   // virial of the whole one; a set that takes offsets in the molecule, or
   // takes part in another CV, still needs it whole.
   TestFile fpr(kLfPrm);
   const char* argv[] = {"dummy", kLfXyz};
   const std::string head = "parameters amoeba09\na-axis 30.0\n";
   const std::string rest = head + "restrainterm only\nrestrain-position 3 0.0 0.0 0.0 5.0 0.0\n"
                                   "restrain-plane X 3 0.5 2.0 0.1\n";
   const std::string cvs = head + "cvterm only\ncv-atoms o 3\ncv-atoms w -3 5\ncv-atoms cl 2\n"
                                  "cv t position o 0.0 0.0 0.0\nrestrain-cv t 5.0 0.0\n";

   std::vector<double> e, g[2], v[2];
   for (int i = 0; i < 2; ++i) {
      TestFile fxy("", kLfXyz, i == 0 ? testFileText(kLfSrc) : splitWater());
      TestFile fke("", kLfKey, rest);
      TestSession session(2, argv);
      rc_flag = calc::xyz | calc::mass | calc::vmask;
      session.init();
      energy(calc::v1);
      e.push_back(esum);
      copyGradientFlat(calc::grad, g[i]);
      v[i].assign(vir, vir + 9);
      session.end();
   }
   REQUIRE(e[0] > 44.0);
   REQUIRE(e[1] == Approx(e[0]).margin(1.0e-6));
   testRequireNear(g[1], g[0], 1.0e-6);
   testRequireNear(v[1], v[0], 1.0e-6);

   TestFile fxy("", kLfXyz, splitWater());
   auto init = [&](const std::string& keys, bool refused) {
      INFO(keys);
      TestFile fke("", kLfKey, keys);
      TestSession session(2, argv);
      rc_flag = calc::xyz | calc::mass | calc::vmask;
      if (refused) {
         REQUIRE_THROWS_WITH(session.init(), Catch::Matchers::ContainsSubstring("Its Molecules Must Be Whole"));
         // refused before any device array of the CVs is allocated
         REQUIRE(colvar.satom == nullptr);
      } else {
         session.init();
         energy(calc::v0);
         // 5 r^2 from the origin to oxygen 3
         COMPARE_REALS(esum, 44.1548, 1.0e-3);
         session.end();
      }
   };
   init(cvs, false);
   init(cvs + "cv s position w 0.0 0.0 0.0\nrestrain-cv s 1.0 0.0\n", true);
   init(cvs + "cv d distance o cl\nrestrain-cv d 1.0 0.0\n", true);
   init(rest + "restrain-distance 3 4 5.0 1.0\n", true);
}

TEST_CASE("Geom-Colvar-Mixed", "[ff][egeom][colvar][local-frame2][L1]")
{
   // The restrain-* lines of restrain_all.key and RESTRAIN-CV lines in one
   // key: the energy, gradient and virial are the sums of the two keys run
   // alone, and the Geometric Restraints count takes both. The CV sets "cl"
   // and "na" are the atoms of restrain-* lines too.
   TestFile fpr(kLfPrm);
   TestFile fxy(kLfSrc, kLfXyz);
   const char* argv[] = {"dummy", kLfXyz};
   const std::string rest = testFileText(geomKey("restrain_all").c_str());
   const std::string cvs = "cv-atoms cl 2\ncv-atoms na 1\ncv-atoms w -6 8\n"
                           "cv d distance cl w\nrestrain-cv d 3.0 1.0\n"
                           "cv n distance na w\nrestrain-cv n 0.5 12.0 13.0\n";
   struct Run
   {
      double e;
      std::vector<double> g, v;
   };
   auto run = [&](const std::string& key, int nall, int nuser) {
      INFO(key);
      TestFile fke("", kLfKey, key);
      TestSession session(2, argv);
      rc_flag = calc::xyz | calc::mass | calc::vmask;
      session.init();
      REQUIRE(colvarCount() == nall);
      REQUIRE(countBondedTerm(Potent::GEOM) == nall);
      REQUIRE(countBondedTerm(Potent::COLVAR) == nuser);
      Run r;
      energy(calc::v1);
      r.e = esum;
      copyGradientFlat(calc::grad, r.g);
      r.v.assign(vir, vir + 9);
      energy(calc::v3);
      REQUIRE(esum == Approx(r.e).margin(1.0e-4));
      session.end();
      return r;
   };
   const std::string head = "parameters amoeba09\na-axis 30.0\ncvterm only\n";
   const auto r1 = run(rest, 10, 0);
   const auto r2 = run(head + cvs, 2, 2);
   const auto r3 = run(rest + "cvterm\n" + cvs, 12, 2);
   REQUIRE(r1.e > 1.0);
   REQUIRE(r2.e > 1.0);
   REQUIRE(r3.e == Approx(r1.e + r2.e).margin(1.0e-4));
   for (size_t k = 0; k < r3.g.size(); ++k) {
      INFO("gradient " << k);
      REQUIRE(r3.g[k] == Approx(r1.g[k] + r2.g[k]).margin(1.0e-4));
   }
   for (int k = 0; k < 9; ++k) {
      INFO("virial " << k);
      REQUIRE(r3.v[k] == Approx(r1.v[k] + r2.v[k]).margin(1.0e-3));
   }
}

TEST_CASE("Geom-Refused", "[ff][egeom][L1]")
{
   // The restraints nothing evaluates, and atoms out of range.
   auto refused = [](const char* xyz, const char* prm, const std::string& keys, const char* message) {
      INFO(keys);
      TestFile fpr(prm);
      TestFile fxy(xyz, kLfXyz);
      TestFile fke("", kLfKey, "restrainterm only\n" + keys);
      const char* argv[] = {"dummy", kLfXyz};
      TestSession session(2, argv);
      rc_flag = calc::xyz | calc::mass | calc::vmask;
      REQUIRE_THROWS_WITH(session.init(), Catch::Matchers::ContainsSubstring(message));
   };
   refused(TINKER9_DIRSTR "/test/file/ala/ala.xyz", TINKER9_DIRSTR "/test/file/commit_350df099/amber99sb.prm",
      "parameters amber99sb\nenforce-chirality\n", "ENFORCE-CHIRALITY  --  Chirality Restraints Are Not Evaluated");
   const std::string lf = "parameters amoeba09\na-axis 30.0\n";
   refused(kLfSrc, kLfPrm, lf + "basin -1.0 0.1 2.0\n", "BASIN  --  The Gaussian Basin Restraint Is Not Evaluated");
   refused(kLfSrc, kLfPrm, lf + "wall 20.0\n", "WALL  --  The Spherical Droplet Boundary Is Not Evaluated");
   // 18 atoms; Tinker checks the atoms of a RESTRAIN-POSITION line only
   refused(kLfSrc, kLfPrm, lf + "restrain-plane X 19 0.0 5.0 0.2\n", "RESTRAIN-PLANE  --  Atom 19 Is Out of Range");
   refused(kLfSrc, kLfPrm, lf + "restrain-distance 3 0 5.0 1.0\n", "RESTRAIN-DISTANCE  --  Atom 0 Is Out of Range");
   refused(kLfSrc, kLfPrm, lf + "restrain-angle 3 -4 5 5.0 90.0\n", "RESTRAIN-ANGLE  --  Atom -4 Is Out of Range");
}
