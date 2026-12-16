#include "ff/evalence.h"

#include "test.h"
#include "testrt.h"

#include <cmath>

using namespace tinker;

TEST_CASE("Tortor-Trpcage", "[ff][etortor][tortor][trpcage][L1]")
{
   const char* k = "test_trpcage.key";
   const char* k0 = "tortorterm  only\n";
   const char* x1 = "test_trpcage.xyz";

   TestFile fke(TINKER9_DIRSTR "/test/file/trpcage/trpcage.key", k, k0);
   TestFile fx1(TINKER9_DIRSTR "/test/file/trpcage/trpcage.xyz", x1);
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoebapro13.prm");

   TestReference r(TINKER9_DIRSTR "/test/ref/tortor.txt");
   auto ref_e = r.getEnergy();
   auto ref_v = r.getVirial();
   auto ref_count = r.getCount();
   auto ref_g = r.getGradient();

   const double eps_e = 0.0001;
   const double eps_g = 0.0001;
   const double eps_v = 0.001;

   const char* argv[] = {"dummy", x1};
   int argc = 2;
   TestSession session(argc, argv);
   rc_flag = calc::xyz | calc::vmask;
   session.init();

   energy(calc::v3);
   COMPARE_REALS(esum, ref_e, eps_e);
   COMPARE_INTS(ntortor, ref_count);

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
// Atom-specific TORTORS lines (test_tortor.f:test_tortor_atom) take the
// angles as written, without the chirality check, and replace the class
// parameter of their bitorsion, or add one to a bitorsion without it; each run
// is required to equal the Fortran terms (ttgrid.f:ttbitor) in every version.
void tortorAtom(bool acc)
{
   const auto& p = testTtProbe();
   const std::string only = "tortorterm only\n";
   const std::string cls = p.clsGrid("tortors", 1);
   const std::string atm = "tortors" + testTtAtoms(p.atoms) + " 13 13";
   const auto eclass = testTtTrpcage(only + cls, true, false, acc);

   // the raw grid equal to the class grid on the first bitorsion, given on
   // its atoms in either order (flag 2 and -2)
   const auto fwd = testTtTrpcage(only + cls + testTtGrid(atm, p.kind), true, false, acc);
   COMPARE_REALS(fwd.e, eclass.e, 1.0e-10);
   const auto rev = testTtTrpcage(only + cls + testTtGrid("tortors" + testTtAtoms(p.atoms, true) + " 13 13", p.rkind),
      true, false, acc);
   COMPARE_REALS(rev.e, eclass.e, 1.0e-10);

   // the class grid on the atoms, taken as written where the class line flips
   // it, differs from the class parameter
   const auto raw = testTtTrpcage(only + cls + testTtGrid(atm, 1), true, false, acc);
   REQUIRE(std::fabs(raw.e - eclass.e) > 1.0e-3);

   // a bitorsion without a parameter gains the same term as a bias line on
   // its atoms would give
   const auto added = testTtTrpcage(only + cls + testTtGrid("tortors" + testTtAtoms(p.free) + " 13 13", 1), true, false,
      acc);
   const auto bias = testTtTrpcage("tbiasterm only\n" + testTtGrid("tortors-bias" + testTtAtoms(p.free) + " 13 13", 1),
      false, true, acc);
   REQUIRE(std::fabs(bias.e) > 1.0e-3);
   COMPARE_REALS(added.e - eclass.e, bias.e, 1.0e-10);
}

// The grid cell is found by bisection as in ttgrid.f:ttval, so grids that
// are uneven or do not span -180 to 180, as the nucleic acid grids of
// amoebabio09 do not, take the Fortran values; the two angles of each grid
// have different nodes, and those of the first different numbers, so that
// mixing up the axes changes the energy.
void tortorLookup(bool acc)
{
   const auto& p = testTtProbe();
   const std::vector<double> part = testTtNodes(-120, 20, 13);
   const std::vector<double> party = testTtNodes(-150, 20, 14);
   const std::vector<double> uneven = testTtUnevenNodes();
   testTtTrpcage("tortorterm only\n" + testTtGrid("tortors " + p.cls + " 13 14", 1, part, party), true, false, acc);
   testTtTrpcage("tortorterm only\n" + testTtGrid("tortors " + p.cls + " 13 13", 1, uneven, part), true, false, acc);
}
}

TEST_CASE("Tortor-atom", "[ff][etortor][tortor][trpcage][L1]")
{
   tortorAtom(false);
}

// the same on the OpenACC kernels, which an OpenACC build with CUDA does not
// run otherwise; a CUDA build repeats the CUDA kernels
TEST_CASE("Tortor-atom-acc", "[ff][etortor][tortor][trpcage][L1]")
{
   tortorAtom(true);
}

TEST_CASE("Tortor-grid-lookup", "[ff][etortor][tortor][trpcage][L1]")
{
   tortorLookup(false);
}

TEST_CASE("Tortor-grid-lookup-acc", "[ff][etortor][tortor][trpcage][L1]")
{
   tortorLookup(true);
}
