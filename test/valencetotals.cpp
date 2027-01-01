#include "ff/energy.h"

#include "test.h"
#include "testrt.h"

using namespace tinker;

#define VT_FILE(f) TINKER9_DIRSTR "/test/file/" f
#define VT_REF(f)  TINKER9_DIRSTR "/test/ref/" f

// Each valence term without calc::analyz, where the term buffers alias the
// total energy, virial and gradient buffers and the CUDA platform sums every
// term inside the fused valence kernel. Fixtures, keys and tolerances follow
// the first test of each term, which runs with calc::analyz.
namespace {
struct ValenceTotals
{
   const char* xyz; // source xyz file
   const char* key; // source key file
   const char* prm; // source parameter file
   const char* add; // keywords appended to the key file
   const char* ref; // Fortran reference
   double eps_e;
   double eps_g;
   double eps_v;
};

void checkValenceTotals(const ValenceTotals& t)
{
   const char* x = "test_totals.xyz";
   TestFile fx(t.xyz, x);
   TestFile fk(t.key, "test_totals.key", t.add);
   TestFile fp(t.prm);

   TestReference r(t.ref);
   auto ref_e = r.getEnergy();
   auto ref_v = r.getVirial();
   auto ref_g = r.getGradient();

   const char* argv[] = {"dummy", x};
   int argc = 2;
   TestSession session(argc, argv);
   rc_flag = calc::xyz | calc::mass | calc::energy | calc::grad | calc::virial;
   session.init();

   auto check_virial = [&]() {
      for (int i = 0; i < 3; ++i)
         for (int j = 0; j < 3; ++j)
            COMPARE_REALS(vir[i * 3 + j], ref_v[i][j], t.eps_v);
   };

   energy(calc::v0);
   COMPARE_REALS(esum, ref_e, t.eps_e);

   energy(calc::v1);
   COMPARE_REALS(esum, ref_e, t.eps_e);
   COMPARE_GRADIENT(ref_g, t.eps_g);
   check_virial();

   energy(calc::v4);
   COMPARE_REALS(esum, ref_e, t.eps_e);
   COMPARE_GRADIENT(ref_g, t.eps_g);

   energy(calc::v5);
   COMPARE_GRADIENT(ref_g, t.eps_g);

   energy(calc::v6);
   COMPARE_GRADIENT(ref_g, t.eps_g);
   check_virial();

   session.end();
}

const char* const trpXyz = VT_FILE("trpcage/trpcage.xyz");
const char* const trpKey = VT_FILE("trpcage/trpcage.key");
const char* const pro13 = VT_FILE("commit_6fe8e913/amoebapro13.prm");
const char* const a4Xyz = VT_FILE("nuc/a4.xyz");
const char* const a4Key = VT_FILE("nuc/a4.key");
}

TEST_CASE("Totals-Bond", "[ff][valence][totals][L1]")
{
   checkValenceTotals({trpXyz, trpKey, pro13, "bondterm only\n", VT_REF("bond.txt"), 0.0001, testGetEps(0.006, 0.0001),
      testGetEps(0.009, 0.001)});
}

TEST_CASE("Totals-Angle", "[ff][valence][totals][L1]")
{
   checkValenceTotals({trpXyz, trpKey, VT_FILE("commit_291a85c1/amoebapro13.prm"), "angleterm only\n",
      VT_REF("angle.1.txt"), 0.0001, testGetEps(0.0015, 0.0001), testGetEps(0.0045, 0.001)});
}

TEST_CASE("Totals-Strbnd", "[ff][valence][totals][L1]")
{
   checkValenceTotals({trpXyz, trpKey, pro13, "strbndterm only\n", VT_REF("strbnd.txt"), 0.0001,
      testGetEps(0.0005, 0.0001), 0.001});
}

TEST_CASE("Totals-Urey", "[ff][valence][totals][L1]")
{
   checkValenceTotals({VT_FILE("water10/h2o10.xyz"), VT_FILE("water10/h2o10.key"),
      VT_FILE("commit_6fe8e913/water03.prm"), "ureybradterm only\n", VT_REF("urey.txt"), 0.0001, 0.0001, 0.001});
}

TEST_CASE("Totals-Opbend", "[ff][valence][totals][L1]")
{
   checkValenceTotals({trpXyz, trpKey, pro13, "opbendterm only\n", VT_REF("opbend.txt"), 0.0001,
      testGetEps(0.0006, 0.0001), 0.001});
}

TEST_CASE("Totals-Improp", "[ff][valence][totals][L1]")
{
   checkValenceTotals({VT_FILE("trpcage/trp_charmm.xyz"), VT_FILE("trpcage/trp_charmm.key"),
      VT_FILE("commit_4f11c0d4/charmm19.prm"), "impropterm only\n", VT_REF("improp.1.txt"), testGetEps(0.0001, 0.0001),
      testGetEps(0.0005, 0.0001), testGetEps(0.001, 0.001)});
}

TEST_CASE("Totals-Imptor", "[ff][valence][totals][L1]")
{
   checkValenceTotals({VT_FILE("ala/ala.xyz"), VT_FILE("ala/ala.key"), VT_FILE("commit_350df099/amber99sb.prm"),
      "imptorterm only\n"
      "imptorunit 100\n",
      VT_REF("imptor.txt"), testGetEps(0.0002, 0.0001), 0.0001, 0.001});
}

TEST_CASE("Totals-Torsion", "[ff][valence][totals][L1]")
{
   checkValenceTotals({trpXyz, trpKey, pro13, "torsionterm only\n", VT_REF("torsion.txt"), 0.0001,
      testGetEps(0.0005, 0.0001), 0.001});
}

TEST_CASE("Totals-Pitors", "[ff][valence][totals][L1]")
{
   checkValenceTotals({trpXyz, trpKey, pro13, "pitorsterm only\n", VT_REF("pitors.txt"), 0.0001, 0.0001, 0.001});
}

TEST_CASE("Totals-Strtor", "[ff][valence][totals][L1]")
{
   checkValenceTotals({a4Xyz, a4Key, VT_FILE("commit_25b7ee7a/amoebanuc17.prm"),
      "strtorunit 10.0\n"
      "strtorterm only\n",
      VT_REF("strtor.txt"), testGetEps(0.00015, 0.0001), testGetEps(0.00015, 0.0001), 0.001});
}

TEST_CASE("Totals-Angtor", "[ff][valence][totals][L1]")
{
   checkValenceTotals({a4Xyz, a4Key, VT_FILE("commit_080e8f1d/amoebanuc17.prm"), "angtorterm only\n",
      VT_REF("angtor.txt"), 0.0001, 0.0001, 0.001});
}

TEST_CASE("Totals-Tortor", "[ff][valence][totals][L1]")
{
   checkValenceTotals({trpXyz, trpKey, pro13, "tortorterm only\n", VT_REF("tortor.txt"), 0.0001, 0.0001, 0.001});
}

TEST_CASE("Totals-Geom", "[ff][valence][totals][L1]")
{
   checkValenceTotals({VT_FILE("local_frame/local_frame2.xyz"), VT_FILE("local_frame/local_frame.key"),
      VT_FILE("commit_6fe8e913/amoeba09.prm"),
      R"**(
a-axis   30.0

group 1     5
group 2   7,8
group 3 -9,14

# force dist1 (dist2)
restrain-groups 1 2  2.1     1.3
restrain-groups 2 3  5.3     2.9 3.7
restrainterm        only
)**",
      VT_REF("geom.1.txt"), 0.0001, 0.0001, 0.001});
}
