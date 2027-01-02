#include "ff/colvar.h"
#include "ff/atom.h"
#include "ff/box.h"
#include "ff/dlmda.h"
#include "ff/efep.h"
#include "ff/energy.h"
#include "ff/eost.h"
#include "ff/modamoeba.h"
#include "ff/potent.h"
#include "md/integrator.h"
#include "md/misc.h"
#include "tool/darray.h"
#include "tool/iofortstr.h"
#include "tool/xtesthelper.h"

#include "test.h"
#include "testrt.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <tinker/detail/atomid.hh>
#include <tinker/detail/bath.hh>
#include <tinker/detail/boxes.hh>
#include <tinker/detail/molcul.hh>
#include <tinker/detail/mutant.hh>
#include <vector>

using namespace tinker;

namespace {
const char* kXyz = "test_colvar.xyz";
const char* kKey = "test_colvar.key";

// three waters; the second one sits a box edge (18.643) away from the first
const char* kWater3 = "     9  Water\n"
                      "     1  O     -2.037380    1.597451   -3.481484     1     2     3\n"
                      "     2  H     -1.125125    1.412994   -3.213200     2     1\n"
                      "     3  H     -2.541095    1.754841   -2.666805     2     1\n"
                      "     4  O     17.790469   -0.894103    0.301909     1     5     6\n"
                      "     5  H     17.534545   -1.104566   -0.607506     2     4\n"
                      "     6  H     18.112422    0.011819    0.268479     2     4\n"
                      "     7  O      1.259139   -2.415289    1.790163     1     8     9\n"
                      "     8  H      1.999646   -1.796414    1.703920     2     7\n"
                      "     9  H      0.543913   -2.030812    1.270042     2     7\n";

struct Ref
{
   double q;
   std::vector<int> atom;
   std::vector<double> grad;
   double w[9];
};

// the device coordinates, which the CVs see
std::vector<double> devicePos(const real* p)
{
   std::vector<double> h(n);
   darray::copyout(g::q0, n, h.data(), p);
   waitFor(g::q0);
   return h;
}

// the minimum image in a cubic box of edge a, or none for a = 0
void imageCubic(double r[3], double a)
{
   if (a > 0)
      for (int k = 0; k < 3; ++k)
         r[k] -= a * std::round(r[k] / a);
}

using Pos = std::vector<double>; // x, y and z of each atom

// the first `count` positions of a Tinker xyz file, three per atom; a box
// line has a number where an atom line has its name
Pos readXyzPos(const std::string& file, int count)
{
   std::ifstream in(file);
   std::string line;
   std::getline(in, line);
   Pos p;
   while ((int)p.size() < 3 * count and std::getline(in, line)) {
      std::istringstream ss(line);
      std::vector<std::string> w{std::istream_iterator<std::string>(ss), std::istream_iterator<std::string>()};
      char* end = nullptr;
      if (w.size() < 5 or (std::strtod(w[1].c_str(), &end), *end == '\0'))
         continue;
      for (int j = 2; j < 5; ++j)
         p.push_back(std::stod(w[j]));
   }
   return p;
}

// the molecule of atom k, 0-based
int molOf(int k)
{
   return molcul::molcule[k] - 1;
}

// the mass-weighted center of the whole molecule m from positions p
void molCenter(double c[3], const Pos& p, int m)
{
   c[0] = c[1] = c[2] = 0;
   double mt = 0;
   for (int i = molcul::imol[2 * m] - 1; i < molcul::imol[2 * m + 1]; ++i) {
      const int k = molcul::kmol[i] - 1;
      for (int j = 0; j < 3; ++j)
         c[j] += atomid::mass[k] * p[3 * k + j];
      mt += atomid::mass[k];
   }
   for (int j = 0; j < 3; ++j)
      c[j] /= mt;
}

using Shifts = std::map<int, std::array<double, 3>>;

// the lattice vector that moves the center of molecule m to its copy nearest
// the point o, in a cubic box of edge a
std::array<double, 3> shiftTo(const Pos& p, int m, const double o[3], double a)
{
   double c[3], d[3], di[3];
   molCenter(c, p, m);
   for (int j = 0; j < 3; ++j)
      di[j] = d[j] = c[j] - o[j];
   imageCubic(di, a);
   return {di[0] - d[0], di[1] - d[1], di[2] - d[2]};
}

// The shifts that place the molecules of a set whole, as the CVs do: each at
// the copy whose whole-molecule center is nearest that of the molecule of the
// first atom of the set, in a cubic box of edge a; none for a = 0.
Shifts shiftsOf(const std::vector<int>& set, const Pos& p, double a)
{
   Shifts sh;
   const int m0 = molOf(set[0]);
   sh[m0] = {0, 0, 0};
   double c0[3];
   molCenter(c0, p, m0);
   for (int k : set)
      if (sh.count(molOf(k)) == 0)
         sh[molOf(k)] = (a > 0 ? shiftTo(p, molOf(k), c0, a) : std::array<double, 3>{0, 0, 0});
   return sh;
}

// the mass-weighted center of a set, its molecules placed by #shiftsOf
void center(const std::vector<int>& set, const std::vector<double> (&p)[3], double a, double c[3])
{
   Pos q(3 * n);
   for (int k = 0; k < n; ++k)
      for (int j = 0; j < 3; ++j)
         q[3 * k + j] = p[j][k];
   const auto sh = shiftsOf(set, q, a);
   double m = 0;
   for (int k : set)
      m += atomid::mass[k];
   c[0] = c[1] = c[2] = 0;
   for (int k : set)
      for (int j = 0; j < 3; ++j)
         c[j] += atomid::mass[k] / m * (q[3 * k + j] + sh.at(molOf(k))[j]);
}

// The waters of a water box, water w being atoms 3w to 3w + 2, in the order of
// the distance of their oxygens from that of water c, imaged in a cubic box of
// edge a; c first.
std::vector<int> watersNear(const Pos& p, int c, double a)
{
   const int nw = p.size() / 9;
   std::vector<std::pair<double, int>> d;
   for (int w = 0; w < nw; ++w) {
      double r[3] = {p[9 * w] - p[9 * c], p[9 * w + 1] - p[9 * c + 1], p[9 * w + 2] - p[9 * c + 2]};
      imageCubic(r, a);
      d.push_back({r[0] * r[0] + r[1] * r[1] + r[2] * r[2], w});
   }
   std::stable_sort(d.begin(), d.end());
   std::vector<int> ws;
   for (const auto& v : d)
      ws.push_back(v.second);
   return ws;
}

// the water whose oxygen is nearest the origin, the middle of a water box
int middleWater(const Pos& p)
{
   int best = 0;
   double b = 1e300;
   for (int w = 0; w < (int)p.size() / 9; ++w) {
      const double d = p[9 * w] * p[9 * w] + p[9 * w + 1] * p[9 * w + 1] + p[9 * w + 2] * p[9 * w + 2];
      if (d < b)
         b = d, best = w;
   }
   return best;
}

// CV-ATOMS lines that append the atoms (0-based) to the set, ten to a line
std::string atomLines(const std::string& name, const std::vector<int>& atoms)
{
   std::string key;
   for (size_t i = 0; i < atoms.size(); ++i) {
      if (i % 10 == 0)
         key += (i ? "\n" : "") + std::string("cv-atoms ") + name;
      key += " " + std::to_string(atoms[i] + 1);
   }
   return key + "\n";
}

// the reference DISTANCE CV between the centers of sets sa and sb
Ref refDistance(const std::vector<int>& sa, const std::vector<int>& sb, double a)
{
   const std::vector<double> p[3] = {devicePos(x), devicePos(y), devicePos(z)};
   double ca[3], cb[3];
   center(sa, p, a, ca);
   center(sb, p, a, cb);
   double r[3] = {ca[0] - cb[0], ca[1] - cb[1], ca[2] - cb[2]};
   if (molcul::molcule[sa[0]] != molcul::molcule[sb[0]])
      imageCubic(r, a);
   Ref f;
   f.q = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
   const double u[3] = {r[0] / f.q, r[1] / f.q, r[2] / f.q};
   for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
         f.w[3 * i + j] = r[i] * u[j];
   double ma = 0, mb = 0;
   for (int k : sa)
      ma += atomid::mass[k];
   for (int k : sb)
      mb += atomid::mass[k];
   for (int k : sa) {
      f.atom.push_back(k);
      for (int j = 0; j < 3; ++j)
         f.grad.push_back(atomid::mass[k] / ma * u[j]);
   }
   for (int k : sb) {
      f.atom.push_back(k);
      for (int j = 0; j < 3; ++j)
         f.grad.push_back(-atomid::mass[k] / mb * u[j]);
   }
   return f;
}

void compareCv(const char* name, const Ref& f, double eps)
{
   INFO(name);
   const int i = colvarFind(name);
   REQUIRE(i >= 0);
   ColvarValue v;
   colvarCopyOut(i, v);
   REQUIRE(v.atom == f.atom);
   REQUIRE(v.grad.size() == f.grad.size());
   REQUIRE(v.q == Approx(f.q).margin(eps));
   for (size_t k = 0; k < f.grad.size(); ++k)
      REQUIRE(v.grad[k] == Approx(f.grad[k]).margin(eps));
   for (int k = 0; k < 9; ++k)
      REQUIRE(v.w[k] == Approx(f.w[k]).margin(eps));
}

// Only the CVs a RESTRAIN-CV line restrains are set up, so the keys restrain every
// CV a case reads back.
const int kUsage = calc::xyz | calc::mass | calc::vmask;
}

TEST_CASE("Colvar-distance-pair", "[ff][colvar][L1]")
{
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fxy(TINKER9_DIRSTR "/test/file/nacl/nacl1.xyz", kXyz);
   TestFile fke("", kKey,
      "parameters amoeba09\n"
      "cvterm only\n"
      "lambda 0.5\n"
      "CV-Atoms  Na  1\n"
      "cv-atoms  cl  2\n"
      "cv  r  Distance  na  CL\n"
      "restrain-cv  r  1.0  2.0  to  3.0\n");
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();

   REQUIRE(colvarCount() == 1);
   REQUIRE(colvarFind("R") == 0);
   REQUIRE(colvarFind("r") == 0);
   REQUIRE(colvarFind("q") == -1);
   REQUIRE(colvarName(0) == "R");

   energy(calc::v0);
   ColvarValue v;
   colvarCopyOut(0, v);
   // Na at the origin, Cl at x = 2.2; dq/dx of Na points away from Cl
   const double eps = 1.0e-6;
   REQUIRE(v.q == Approx(2.2).margin(eps));
   REQUIRE(v.atom == std::vector<int>{0, 1});
   const double g[] = {-1, 0, 0, 1, 0, 0};
   for (int k = 0; k < 6; ++k)
      REQUIRE(v.grad[k] == Approx(g[k]).margin(eps));
   for (int k = 0; k < 9; ++k)
      REQUIRE(v.w[k] == Approx(k == 0 ? 2.2 : 0.0).margin(eps));
   compareCv("r", refDistance({0}, {1}, 0), eps);

   session.end();
}

TEST_CASE("Colvar-distance-image", "[ff][colvar][L1]")
{
   // Na and Cl are two molecules on the opposite faces of the box
   const double a = 18.643;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fxy("", kXyz,
      "     2  NaCl\n"
      "     1  Na+   -9.000000    0.200000    0.100000     7\n"
      "     2  Cl-    8.900000   -0.300000    0.500000    15\n");
   TestFile fke("", kKey,
      "parameters amoeba09\n"
      "cvterm only\n"
      "lambda 0.5\n"
      "a-axis 18.643\n"
      "cv-atoms  na  1\n"
      "cv-atoms  cl  2\n"
      "cv  r  distance  na  cl\n"
      "restrain-cv  r  1.0  0.0  to  1.0\n");
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();

   energy(calc::v0);
   ColvarValue v;
   colvarCopyOut(0, v);
   const double dx = -9.0 - 8.9 + a, dy = 0.5, dz = -0.4;
   const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
   const double eps = 1.0e-5;
   REQUIRE(v.q == Approx(r).margin(eps));
   REQUIRE(v.grad[0] == Approx(dx / r).margin(eps));
   REQUIRE(v.grad[3] == Approx(-dx / r).margin(eps));
   compareCv("r", refDistance({0}, {1}, a), eps);

   session.end();
}

TEST_CASE("Colvar-distance-com", "[ff][colvar][L1]")
{
   // Three waters; the second one sits a box edge away from the first, so the
   // set made of the first oxygen and the second water must image its atoms.
   const double a = 18.643;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fke("", kKey,
      "parameters water03\n"
      "cvterm only\n"
      "lambda 0.5\n"
      "a-axis 18.643\n"
      "cv-atoms  pair  1\n"
      "cv-atoms  pair  4,-5 6\n"
      "cv-atoms  w3    -7 9\n"
      "cv-atoms  h     2 3\n"
      "cv-atoms  odd   1 4 5 8\n"
      "cv  d1  distance  pair  w3\n"
      "cv  d2  distance  h     w3\n"
      "cv  d3  distance  odd   h\n"
      "restrain-cv  d1  1.0  0.0  to  1.0\n"
      "restrain-cv  d2  1.0  0.0  to  1.0\n"
      "restrain-cv  d3  1.0  0.0  to  1.0\n");
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();

   REQUIRE(colvarCount() == 3);
   energy(calc::v0);
   const double eps = 1.0e-5;
   const Ref d1 = refDistance({0, 3, 4, 5}, {6, 7, 8}, a);
   compareCv("d1", d1, eps);
   compareCv("d2", refDistance({1, 2}, {6, 7, 8}, a), eps);
   // a set of scattered atoms from all three waters
   compareCv("d3", refDistance({0, 3, 4, 7}, {1, 2}, a), eps);

   // without imaging the second water, the center of "pair" would be off by
   // most of a box edge
   REQUIRE(d1.q < 5.0);

   // dq/dx sums to zero over the slots
   ColvarValue v;
   colvarCopyOut(colvarFind("d1"), v);
   for (int j = 0; j < 3; ++j) {
      double s = 0;
      for (size_t k = 0; k < v.atom.size(); ++k)
         s += v.grad[3 * k + j];
      REQUIRE(s == Approx(0).margin(eps));
   }

   session.end();
}

TEST_CASE("Colvar-keys", "[ff][colvar][L1]")
{
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fxy(TINKER9_DIRSTR "/test/file/nacl/nacl1.xyz", kXyz);
   const char* argv[] = {"dummy", kXyz};

   // the CV lines are read only with the restraint on: CVTERM and a RESTRAIN-CV
   // line; the sets and CVs are parsed before the couplings, wherever the
   // lines are, so their errors come first
   const std::string on = "parameters amoeba09\ncvterm only\nlambda 0.5\nrestrain-cv r 1.0 0.0 to 1.0\n";
   auto refused = [&](const std::string& keys, const char* message) {
      INFO(keys);
      TestFile fke("", kKey, on + keys);
      TestSession session(2, argv);
      rc_flag = kUsage;
      REQUIRE_THROWS_WITH(session.init(), Catch::Matchers::ContainsSubstring(message));
   };
   const std::string sets = "cv-atoms na 1\ncv-atoms cl 2\n";
   refused(sets + "cv r distance na\n", "Takes Two Atom Sets");
   refused(sets + "cv r distance na cl na\n", "Takes Two Atom Sets");
   refused(sets + "cv r distance na xx\n", "Set XX of CV R Is Not Defined by CV-ATOMS");
   refused(sets + "cv r distance na na\n", "Needs Two Different Atom Sets");
   refused(sets + "cv r distance na cl\ncv R distance cl na\n", "CV R Is Defined Twice");
   refused(sets + "cv r dihedral na cl\n", "Unknown Type DIHEDRAL of CV R");
   refused(sets + "cv 1r distance na cl\n", "Must Start with a Letter");
   refused(sets + "cv r\n", "Give the Name and the Type");
   refused("cv-atoms na\n", "Give the Name and the Atoms");
   refused("cv-atoms 2na 1\n", "Must Start with a Letter");
   refused("cv-atoms na 1\ncv-atoms na 1\n", "Atom 1 Is Listed Twice in Set NA");
   refused("cv-atoms na 3\n", "Atom 3 of Set NA Is Out of Range");
   refused("cv-atoms na 0\n", "Atom 0 of Set NA Is Out of Range");
   refused("cv-atoms na 1-2\n", "Cannot Read the Atoms of Set NA");
   refused("cv-atoms na x\n", "Cannot Read the Atoms of Set NA");
   refused("cv-atoms na -2 1\n", "Atom Range 2 to 1 of Set NA Is Empty");

   // the centers of the sets need the atomic masses on the device
   {
      TestFile fke("", kKey, on + sets + "cv r distance na cl\n");
      TestSession session(2, argv);
      rc_flag = calc::xyz | calc::vmask;
      REQUIRE_THROWS_WITH(session.init(), Catch::Matchers::ContainsSubstring("Atomic Masses the CVs Need"));
   }

   // with the restraint off nothing is set up
   TestFile fke("", kKey, "parameters amoeba09\nvdwterm only\n" + sets + "cv r distance na cl\n");
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();
   REQUIRE_FALSE(use(Potent::COLVAR));
   REQUIRE(colvarCount() == 0);
   session.end();
}

TEST_CASE("Colvar-uncoupled", "[ff][colvar][L1]")
{
   // A CV no RESTRAIN-CV line restrains is read and checked, then left out with
   // the atom sets only it uses; the coupled CV keeps its own sets.
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy(TINKER9_DIRSTR "/test/file/water10/h2o10.xyz", kXyz);
   TestFile fke("", kKey,
      "parameters water03\n"
      "cvterm only\n"
      "lambda 0.5\n"
      "cv-atoms  lig   10 11 12\n"
      "cv-atoms  pock  3 7\n"
      "cv-atoms  na    20\n"
      "cv  d1  distance  lig  pock\n"
      "cv  d2  distance  na   lig\n"
      "restrain-cv  d2  5.0  3.0  to  6.0\n");
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();

   REQUIRE(colvarCount() == 1);
   REQUIRE(colvarFind("d1") == -1);
   REQUIRE(colvarFind("d2") == 0);
   REQUIRE(countBondedTerm(Potent::COLVAR) == 1);
   const auto& c = colvar;
   REQUIRE(c.nset == 2); // na and lig; pock is left out with d1
   REQUIRE(c.nsat == 4);
   REQUIRE(c.nslot == 4);
   energy(calc::v0);
   compareCv("d2", refDistance({19}, {9, 10, 11}, 0), 1.0e-5);
   session.end();
}

TEST_CASE("Colvar-distance-large", "[ff][colvar][L1]")
{
   // A 2700-atom water box. Set A is the 100 whole waters nearest the middle
   // one, so whole warps hold one set and add their sums at once; set B is the
   // oxygens of the 240 waters nearest another water, 7 A away, given on 24
   // lines that append, some of them across the box edge, so their molecules
   // are placed; a warp straddles the two. CV "o" shares set B. The sets stay
   // well within the inscribed radius less 1 A (14 A) of their first molecule.
   const double a = 30.0;
   const std::string xyz = TINKER9_DIRSTR "/test/file/water30/water30_iso.xyz";
   const Pos p0 = readXyzPos(xyz, 2700);
   REQUIRE(p0.size() == 3 * 2700);
   const auto near1 = watersNear(p0, middleWater(p0), a);
   const auto near2 = watersNear(p0, near1[49], a);
   std::vector<int> sa, sb;
   for (int i = 0; i < 100; ++i)
      for (int j = 0; j < 3; ++j)
         sa.push_back(3 * near1[i] + j);
   for (int i = 0; i < 240; ++i)
      sb.push_back(3 * near2[i]);
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy(xyz, kXyz);
   std::string key = "parameters water03\ncvterm only\nlambda 0.5\n" + atomLines("a", sa) + atomLines("b", sb)
      + "cv-atoms o 2700\n";
   key += "cv big distance a b\ncv o distance b o\nrestrain-cv big 1.0 0.0 to 1.0\nrestrain-cv o 1.0 0.0 to 1.0\n";
   TestFile fke("", kKey, key);
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();

   energy(calc::v0);
   const double eps = 1.0e-4;
   compareCv("big", refDistance(sa, sb, a), eps);
   compareCv("o", refDistance(sb, {2699}, a), eps);

   // a second evaluation starts the sums from zero again
   energy(calc::v0);
   compareCv("big", refDistance(sa, sb, a), eps);

   session.end();
}

TEST_CASE("Colvar-layout", "[ff][colvar][L1]")
{
   // the example in the colvar page of include/ff/colvar.h, array by array
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy(TINKER9_DIRSTR "/test/file/water10/h2o10.xyz", kXyz);
   TestFile fke("", kKey,
      "parameters water03\n"
      "cvterm only\n"
      "lambda 0.5\n"
      "cv-atoms  lig   10 11 12\n"
      "cv-atoms  pock  3 7\n"
      "cv-atoms  na    20\n"
      "cv  d1  distance  lig  pock\n"
      "cv  d2  distance  na   lig\n"
      "restrain-cv  d1  10.0  2.5  to  8.0\n"
      "restrain-cv  d2   5.0  3.0  to  6.0\n");
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();

   const auto& c = colvar;
   REQUIRE(c.nset == 3);
   REQUIRE(c.nsat == 6);
   REQUIRE(c.ncv == 2);
   REQUIRE(c.nslot == 9);

   auto ints = [](int nelem, const int* p) {
      std::vector<int> h(nelem);
      darray::copyout(g::q0, nelem, h.data(), p);
      waitFor(g::q0);
      return h;
   };
   REQUIRE(ints(6, c.satom) == std::vector<int>{9, 10, 11, 2, 6, 19});
   REQUIRE(ints(6, &c.srange[0][0]) == std::vector<int>{0, 3, 3, 5, 5, 6});
   REQUIRE(ints(6, c.sown) == std::vector<int>{0, 0, 0, 1, 1, 2});
   REQUIRE(ints(2, c.type) == std::vector<int>{(int)ColvarType::DISTANCE, (int)ColvarType::DISTANCE});
   const auto iarg = ints(8, &c.iarg[0][0]);
   REQUIRE(iarg[0] == 0);
   REQUIRE(iarg[1] == 1);
   REQUIRE(iarg[4] == 2);
   REQUIRE(iarg[5] == 0);
   REQUIRE(ints(4, &c.slot[0][0]) == std::vector<int>{0, 5, 5, 9});
   REQUIRE(ints(9, c.gatom) == std::vector<int>{9, 10, 11, 2, 6, 19, 9, 10, 11});
   REQUIRE(ints(9, c.gcv) == std::vector<int>{0, 0, 0, 0, 0, 1, 1, 1, 1});

   energy(calc::v0);
   const double eps = 1.0e-5;
   compareCv("d1", refDistance({9, 10, 11}, {2, 6}, 0), eps);
   const Ref d2 = refDistance({19}, {9, 10, 11}, 0);
   compareCv("d2", d2, eps);
   // slot 7, the third slot of d2, is stored atom 10 (input atom 11) of lig,
   // on the B side:
   // grad = -(m10/M_lig) u, where u is the gradient of na, the one atom of A
   ColvarValue v;
   colvarCopyOut(1, v);
   REQUIRE(v.atom[2] == 10);
   const double mlig = atomid::mass[9] + atomid::mass[10] + atomid::mass[11];
   for (int k = 0; k < 3; ++k)
      REQUIRE(v.grad[6 + k] == Approx(-atomid::mass[10] / mlig * v.grad[k]).margin(eps));
   session.end();
}

//====================================================================//
// RESTRAIN-CV

namespace {
// a RESTRAIN-CV line: CENTER moves the center, E = K (q - q0)^2 with
// q0 = qmin + g (qmax - qmin); ON and OFF switch a flat bottom with walls qmin
// and qmax, and FIXED holds it; a periodic one (TORSION, radians) wraps its
// deviations and takes qmin > qmax as the arc through pi; a WINDOW moves
// from the walls qmin and qmax to qlo1 and qhi1 (qlo qhi TO qlo1 qhi1)
struct Couple
{
   double k, qmin, qmax;
   int mode = (int)ColvarCouple::CENTER;
   bool periodic = false;
   double qlo1 = 0, qhi1 = 0;
};

constexpr int kCenter = (int)ColvarCouple::CENTER, kWindow = (int)ColvarCouple::WINDOW;
constexpr int kFixed = (int)ColvarCouple::FIXED;

// an angle in radians wrapped into [-pi, pi)
double wrapAngle(double d)
{
   return d - 2 * M_PI * std::floor((d + M_PI) / (2 * M_PI));
}

struct CoupleExpect
{
   double e;      // energy
   double de;     // dE/dq
   double dedl;   // dE/dL
   double d2edl2; // d2E/dL2
   double fdl;    // d(dE/dL)/dq
};

// with the collective variable sub-lambda g and its derivatives g1, g2
CoupleExpect expectCoupleMap(const Couple& c, double q, double g, double g1, double g2)
{
   if (c.mode == kWindow) {
      // the walls at g; a periodic CV takes the image of q nearest the window
      // (0 if any image is inside), searched over a few turns either way
      const double dlo = c.qlo1 - c.qmin, dhi = c.qhi1 - c.qmax;
      const double lo = c.qmin + g * dlo, hi = c.qmax + g * dhi;
      double dev = 0;
      bool inside = false, first = true;
      const int turns = (c.periodic ? 4 : 0);
      for (int t = -turns; t <= turns; ++t) {
         const double qq = q + 2 * M_PI * t;
         if (qq >= lo and qq <= hi) {
            inside = true;
            break;
         }
         const double d = (qq > hi ? qq - hi : qq - lo);
         if (first or std::fabs(d) < std::fabs(dev))
            dev = d;
         first = false;
      }
      if (inside)
         dev = 0;
      // a window of zero width is the moving center, with one move everywhere
      const bool point = (c.qmin == c.qmax and dlo == dhi);
      const double dw = (point or dev < 0 ? dlo : (dev > 0 ? dhi : 0)), dw1 = g1 * dw;
      return {c.k * dev * dev, 2 * c.k * dev, -2 * c.k * dev * dw1, 2 * c.k * dw1 * dw1 - 2 * c.k * dev * dw * g2,
         -2 * c.k * dw1};
   }
   if (c.mode != kCenter) {
      // E = s K f with s = g (on), 1 - g (off) or 1 (fixed), f the square past
      // a wall
      const bool fixed = (c.mode == kFixed);
      const double s = (fixed ? 1 : (c.mode > 0 ? g : 1 - g));
      const double s1 = (fixed ? 0 : c.mode * g1), s2 = (fixed ? 0 : c.mode * g2);
      double dev = (q > c.qmax ? q - c.qmax : (q < c.qmin ? q - c.qmin : 0));
      if (c.periodic) {
         const bool inside = (c.qmin <= c.qmax ? (q >= c.qmin and q <= c.qmax) : (q >= c.qmin or q <= c.qmax));
         const double dlo = wrapAngle(q - c.qmin), dhi = wrapAngle(q - c.qmax);
         dev = (inside ? 0 : (std::fabs(dlo) < std::fabs(dhi) ? dlo : dhi));
      }
      const double kf = c.k * dev * dev, kf1 = 2 * c.k * dev;
      return {s * kf, s * kf1, s1 * kf, s2 * kf, s1 * kf1};
   }
   const double dq = c.qmax - c.qmin;
   double dev = q - (c.qmin + g * dq);
   if (c.periodic)
      dev = wrapAngle(dev);
   const double dq0 = g1 * dq;
   return {c.k * dev * dev, 2 * c.k * dev, -2 * c.k * dq0 * dev, 2 * c.k * dq0 * dq0 - 2 * c.k * dev * g2 * dq,
      -2 * c.k * dq0};
}

// the sub-lambda following the main lambda one to one
CoupleExpect expectCouple(const Couple& c, double q, double lmda)
{
   return expectCoupleMap(c, q, lmda, 1, 0);
}

const Couple kNacl = {10.0, 2.0, 4.0};

// a lambda derivative needs the map of the sub-lambda it drives
// (mutate.f:mutate_dlmda); this one follows the main lambda one to one
const std::string kMap = "cv-lmda-map exp\n";
const Couple kW3 = {5.0, 1.0, 6.0};
const int kRcPlain = calc::xyz | calc::mass | calc::energy | calc::grad | calc::virial;

// Na at the origin and Cl at x = 2.2, the restraint alone
std::string naclKey(const std::string& extra)
{
   return "parameters amoeba09\ncvterm only\ncv-atoms na 1\ncv-atoms cl 2\ncv r distance na cl\n" + extra;
}

// the three waters of kWater3 in a box, a CV across two molecules and the image
std::string water3Key(const std::string& extra)
{
   return "parameters water03\ncvterm only\na-axis 18.643\n"
          "cv-atoms pair 1\ncv-atoms pair 4,-5 6\ncv-atoms w3 -7 9\ncv d1 distance pair w3\n"
      + extra;
}

// f times the slot gradients of CV i, summed per atom into a 3n array
std::vector<double> slotGradient(int i, double f)
{
   ColvarValue v;
   colvarCopyOut(i, v);
   std::vector<double> g(3 * n, 0.0);
   for (size_t s = 0; s < v.atom.size(); ++s)
      for (int j = 0; j < 3; ++j)
         g[3 * v.atom[s] + j] += f * v.grad[3 * s + j];
   return g;
}

ColvarValue evalCv(int i)
{
   energy(calc::v0);
   ColvarValue v;
   colvarCopyOut(i, v);
   return v;
}

}

TEST_CASE("Colvar-lambda-keys", "[ff][colvar][L1]")
{
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fxy(TINKER9_DIRSTR "/test/file/nacl/nacl1.xyz", kXyz);
   const char* argv[] = {"dummy", kXyz};

   auto refused = [&](const std::string& extra, const char* message) {
      INFO(extra);
      TestFile fke("", kKey, naclKey(extra));
      TestSession session(2, argv);
      rc_flag = kUsage;
      REQUIRE_THROWS_WITH(session.init(), Catch::Matchers::ContainsSubstring(message));
   };
   refused("restrain-cv r 10.0 2.0 to 4.0\n", "Coupling a CV to Lambda Requires the LAMBDA Keyword");
   refused("lambda 0.5\nrestrain-cv q 10.0 2.0 to 4.0\n", "CV Q Is Not Defined by CV");
   refused("lambda 0.5\nrestrain-cv r ten 2.0 to 4.0\n", "Cannot Read the Force Constant and Range of CV R");
   refused("lambda 0.5\nrestrain-cv r 10.0 2.0 to 4.0x\n", "Cannot Read the Force Constant and Range of CV R");
   refused("lambda 0.5\nrestrain-cv r 0.0 2.0 to 4.0\n", "The Force Constant of CV R Must Be Positive");
   refused("lambda 0.5\nrestrain-cv r 10.0 2.0 to 2.0\n", "RESTRAIN-CV  --  CV R Needs Different q0 and q1");
   refused("lambda 0.5\nrestrain-cv r 10.0 2.0 to 4.0\nrestrain-cv R 5.0 2.0 to 4.0\n", "CV R Is Coupled Twice");
   refused("lambda 0.5\nrestrain-cv r 10.0 nan to 4.0\n", "Range of CV R Must Be Finite");
   refused("lambda 0.5\nrestrain-cv r 10.0 2.0 to inf\n", "Range of CV R Must Be Finite");
   // the switched flat bottom
   refused("lambda 0.5\nrestrain-cv r 0.0 2.0 4.0 on\n", "The Force Constant of CV R Must Be Positive");
   refused("lambda 0.5\nrestrain-cv r 10.0 4.0 2.0 on\n", "The Walls of CV R Need qlo Not Above qhi");
   refused("lambda 0.5\nrestrain-cv r 10.0 2.0 inf off\n", "Range of CV R Must Be Finite");
   refused("lambda 0.5\nrestrain-cv r 10.0 x 4.0 on\n", "Cannot Read the Force Constant and Range of CV R");
}

TEST_CASE("Colvar-lambda-term", "[ff][colvar][L1]")
{
   // CVTERM and the ONLY keywords of the other terms switch the restraint
   // like any term (potent::use_colvar): CVTERM NONE leaves no restraint,
   // and VDWTERM ONLY gives the same energy as the key without RESTRAIN-CV
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fxy(TINKER9_DIRSTR "/test/file/nacl/nacl1.xyz", kXyz);
   const char* argv[] = {"dummy", kXyz};
   const std::string cvs = "cv-atoms na 1\ncv-atoms cl 2\ncv r distance na cl\nlambda 0.3\n";
   const std::string couple = "restrain-cv r 10.0 2.0 to 4.0\n";

   auto run = [&](const std::string& key, bool on) {
      INFO(key);
      TestFile fke("", kKey, "parameters amoeba09\n" + key);
      TestSession session(2, argv);
      rc_flag = kUsage;
      session.init();
      REQUIRE(use(Potent::COLVAR) == on);
      REQUIRE(countBondedTerm(Potent::COLVAR) == (on ? 1 : 0));
      energy(calc::v3);
      const double e = esum;
      session.end();
      return e;
   };
   const double eps = 1.0e-6;
   REQUIRE(run("cvterm only\n" + cvs + couple, true) == Approx(expectCouple(kNacl, 2.2, 0.3).e).margin(eps));
   REQUIRE(run("restrainterm only\ncvterm none\n" + cvs + couple, false) == Approx(0.0).margin(eps));
   const double evdw = run("vdwterm only\n" + cvs, false);
   REQUIRE(run("vdwterm only\n" + cvs + couple, false) == Approx(evdw).margin(eps));
   REQUIRE(evdw != 0);
}

TEST_CASE("Colvar-lambda-mcstate", "[ff][colvar][L1]")
{
   // a lambda Monte Carlo trial that is turned down puts back the lambda
   // derivatives of the step, those of the RESTRAIN-CV channel too
   decvdl = 1.5;
   d2ecvdl2 = 2.5;
   const LmdaStepState step;
   decvdl = -7.0;
   d2ecvdl2 = -9.0;
   step.restore();
   REQUIRE(decvdl == 1.5);
   REQUIRE(d2ecvdl2 == 2.5);
   decvdl = 0;
   d2ecvdl2 = 0;
}

// Lambda derivatives and lambda dynamics need the CUDA platform (dlmdaData2).
#if TINKER_GPULANG_CUDA
TEST_CASE("Colvar-lambda-analytic", "[ff][colvar][L1]")
{
   // Under analysis the term keeps its energy and its lambda derivatives in
   // its own buffers and channel; the restraint is the only term.
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fxy(TINKER9_DIRSTR "/test/file/nacl/nacl1.xyz", kXyz);
   TestFile fke("", kKey, naclKey("lambda 0.3\nlambda-deriv2\nrestrain-cv r 10.0 2.0 to 4.0\n" + kMap));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();
   REQUIRE(use(Potent::COLVAR));
   REQUIRE(countBondedTerm(Potent::COLVAR) == 1);
   REQUIRE(use_cvdlmda);

   const double eps = 1.0e-4;
   // the lambda of the key, then moved as a lambda move would
   for (double l : {0.3, 0.0, 1.0}) {
      INFO(l);
      lambda = l;
      energy(calc::v1);
      const auto x = expectCouple(kNacl, 2.2, l);
      COMPARE_REALS(esum, x.e, eps);
      COMPARE_REALS(energy_eg, x.e, eps);
      COMPARE_REALS(dedl, x.dedl, eps);
      COMPARE_REALS(decvdl, x.dedl, eps);
      COMPARE_REALS(d2edl2, x.d2edl2, eps);
      COMPARE_REALS(d2ecvdl2, x.d2edl2, eps);

      // dq/dx is (-1,0,0) on Na and (1,0,0) on Cl; W = diag(2.2, 0, 0)
      std::vector<double> g, f;
      copyGradientFlat(calc::grad, g);
      copyGradientFlat(calc::grad, f, dfdlx, dfdly, dfdlz);
      testRequireNear(g, {-x.de, 0, 0, x.de, 0, 0}, eps);
      testRequireNear(f, {-x.fdl, 0, 0, x.fdl, 0, 0}, eps);
      for (int k = 0; k < 9; ++k) {
         INFO(k);
         REQUIRE(vir[k] == Approx(k == 0 ? x.de * 2.2 : 0.0).margin(eps));
         REQUIRE(dvirdl[k] == Approx(k == 0 ? x.fdl * 2.2 : 0.0).margin(eps));
      }
   }
   lambda = 0.3;
   session.end();
}

TEST_CASE("Colvar-lambda-fd", "[ff][colvar][L2]")
{
   // testlmda, analytical against numerical, for a CV between two molecules
   // that needs the image; the restraint is quadratic in lambda, so a large
   // step costs no truncation error
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fke("", kKey, water3Key("lambda 0.37\nlambda-deriv2\nrestrain-cv d1 5.0 1.0 to 6.0\n" + kMap));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   FdTestOptions opts;
   opts.eps = 0.05;
   rc_flag = testlmdaFlags(opts);
   session.init();

   const auto r = testlmdaEvaluate(opts);
   const auto v = evalCv(0);
   const auto x = expectCouple(kW3, v.q, 0.37);
   COMPARE_REALS(r.dedl[0], x.dedl, 1.0e-3);
   COMPARE_REALS(r.ndedl[0], x.dedl, 1.0e-3);
   COMPARE_REALS(r.d2edl2[0], x.d2edl2, 1.0e-3);
   COMPARE_REALS(r.nd2edl2[0], x.d2edl2, 1.0e-2);
   // nothing in the van der Waals, multipole or polarization columns
   for (int k = 1; k < nlmdacol; ++k) {
      REQUIRE(r.dedl[k] == 0);
      REQUIRE(r.d2edl2[k] == 0);
   }
   testRequireNear(r.dfdl, slotGradient(0, x.fdl), 1.0e-4);
   testRequireNear(r.ndfdl, r.dfdl, 1.0e-3);
   for (int k = 0; k < 9; ++k) {
      INFO(k);
      REQUIRE(r.dvirdl[k] == Approx(x.fdl * v.w[k]).margin(1.0e-3));
      REQUIRE(r.ndvirdl[k] == Approx(r.dvirdl[k]).margin(1.0e-3));
   }
   session.end();
}

#endif

TEST_CASE("Colvar-lambda-gradvir", "[ff][colvar][L2]")
{
   // testgrad and testvir with the restraint at the lambda of the key, which
   // applies without LAMBDA-DERIV
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fke("", kKey, water3Key("lambda 0.37\nrestrain-cv d1 5.0 1.0 to 6.0\n"));
   const char* argv[] = {"dummy", kXyz};

   {
      TestSession session(2, argv);
      FdTestOptions opts;
      opts.eps = 1.0e-2;
      rc_flag = testgradFlags(opts);
      session.init();
      REQUIRE_FALSE(use_cvdlmda);
      const auto r = testgradEvaluate(opts);
      const auto v = evalCv(0);
      const auto x = expectCouple(kW3, v.q, 0.37);
      REQUIRE(r.energy == Approx(x.e).margin(1.0e-4));
      testRequireNear(r.ganlyt, slotGradient(0, x.de), 1.0e-4);
      testRequireNear(r.gnumer, r.ganlyt, 1.0e-2);
      session.end();
   }
   {
      TestSession session(2, argv);
      rc_flag = testvirFlags();
      session.init();
      const auto r = testvirEvaluate(0.02);
      REQUIRE(r.numer);
      const auto v = evalCv(0);
      const auto x = expectCouple(kW3, v.q, 0.37);
      for (int k = 0; k < 9; ++k) {
         INFO(k);
         REQUIRE(r.vanlyt[k] == Approx(x.de * v.w[k]).margin(1.0e-3));
         REQUIRE(r.vnumer[k] == Approx(r.vanlyt[k]).margin(2.0e-2));
      }
      session.end();
   }
}

// Lambda derivatives and lambda dynamics need the CUDA platform (dlmdaData2).
#if TINKER_GPULANG_CUDA
TEST_CASE("Colvar-lambda-versions", "[ff][colvar][L2]")
{
   // Without analysis the term adds into the shared buffers; every version
   // agrees, and only v1 and v4 take the lambda derivatives (v9 and v10 with
   // LAMBDA-DERIV2, v7 and v8 with LAMBDA-DERIV, none without).
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   const char* argv[] = {"dummy", kXyz};

   auto run = [&](const std::string& deriv) {
      INFO(deriv);
      TestFile fke("", kKey, water3Key("lambda 0.37\n" + deriv + "restrain-cv d1 5.0 1.0 to 6.0\n" + kMap));
      TestSession session(2, argv);
      rc_flag = kRcPlain;
      session.init();
      testRequireSharedLmdaBuffers();

      const auto v = evalCv(0);
      const auto x = expectCouple(kW3, v.q, 0.37);
      const auto ge = slotGradient(0, x.de);
      const auto fe = slotGradient(0, x.fdl);
      const double eps = 1.0e-4;
      for (int vers : {calc::v0, calc::v1, calc::v4, calc::v5, calc::v6}) {
         INFO(vers);
         energy(vers);
         if (vers & calc::energy)
            COMPARE_REALS(esum, x.e, eps);
         if (vers & calc::grad) {
            std::vector<double> g;
            copyGradientFlat(calc::grad, g);
            testRequireNear(g, ge, eps);
         }
         if (vers & calc::virial)
            for (int k = 0; k < 9; ++k)
               REQUIRE(vir[k] == Approx(x.de * v.w[k]).margin(eps));
         if (vers == calc::v1 or vers == calc::v4) {
            COMPARE_REALS(dedl, use_dlmda ? x.dedl : 0.0, eps);
            COMPARE_REALS(d2edl2, use_d2lmda ? x.d2edl2 : 0.0, eps);
            if (use_d2lmda) {
               std::vector<double> f;
               copyGradientFlat(calc::grad, f, dfdlx, dfdly, dfdlz);
               testRequireNear(f, fe, eps);
               if (vers == calc::v1)
                  for (int k = 0; k < 9; ++k)
                     REQUIRE(dvirdl[k] == Approx(x.fdl * v.w[k]).margin(eps));
            }
         }
      }
      session.end();
   };
   run("lambda-deriv2\n");
   run("lambda-deriv\n");
   run("");
}

TEST_CASE("Colvar-lambda-ost", "[ff][colvar][L2]")
{
   // With no mutated atoms, OST sees the dE/dL of the restraint, and an energy
   // at another lambda, as a Monte Carlo trial or a BAR window evaluates it,
   // follows the lambda of the moment.
   TestLmdaFlagReset lmdaReset;
   TestLmdaFlagGuard guard;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fxy(TINKER9_DIRSTR "/test/file/nacl/nacl1.xyz", kXyz);
   TestFile fke("", kKey, naclKey("lambda 0.5\nlambda-mode ost\nrestrain-cv r 10.0 2.0 to 4.0\n" + kMap));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kRcPlain;
   session.init();
   REQUIRE(use_ost);
   REQUIRE(use_d2lmda); // OST takes the second lambda derivatives

   const double eps = 1.0e-4;
   energy(calc::v1);
   const auto x = expectCouple(kNacl, 2.2, 0.5);
   COMPARE_REALS(dedl, x.dedl, eps);
   COMPARE_REALS(d2edl2, x.d2edl2, eps);

   lambda = 0.8;
   energy(calc::v0);
   COMPARE_REALS(esum, expectCouple(kNacl, 2.2, 0.8).e, eps);
   lambda = 0.5;
   session.end();
}

TEST_CASE("Colvar-lambda-dynamic", "[ff][colvar][L3]")
{
   // 200 steps of stochastic dynamics of NaCl, driven by the restraint alone,
   // under each lambda method: OST, metadynamics and ABF, then TI and FEP over
   // two windows. Stochastic dynamics removes no motion of the center or
   // rotation, so the pair keeps its six degrees of freedom. Each run ends
   // cleanly (a Fortran stop exits 0, so read the log), with a frame at each
   // 0.1 ps and the file of its method; the TI blocks are at the windows.
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fxy(TINKER9_DIRSTR "/test/file/nacl/nacl1.xyz", "cvdyn.xyz");
   TestRemoveFileOnExit farc("cvdyn.arc"), fdyn("cvdyn.dyn"), flog("cvdyn.log");
   const std::string windows = "lambda-window 0.4\nlambda-window 0.6\nlambda-eqratio 0.5\n";
   const std::pair<const char*, std::string> modes[] = {{"ost", ""}, {"meta", ""}, {"abf", ""},
      {"ti", windows + "ti-nstepavg 10\n"}, {"fep", windows}};
   for (const auto& m : modes) {
      const std::string mode = m.first;
      INFO(mode);
      const std::string hist = "cvdyn." + mode;
      std::remove(hist.c_str());
      TestRemoveFileOnExit fhist(hist);
      TestFile fke("", "cvdyn.key",
         naclKey("lambda 0.5\nlambda-mode " + mode
            + "\nlambda-interval 10\nrestrain-cv r 10.0 2.0 to 4.0\n"
              "integrator stochastic\nrandomseed 1\n"
            + m.second + kMap));
      const std::string cmd = std::string(TINKER9_BINDIRSTR)
         + "/tinker9 dynamic cvdyn.xyz 200 1.0 0.1 2 298 > cvdyn.log 2>&1";
      const int rc = std::system(cmd.c_str());
      std::ifstream log("cvdyn.log");
      const std::string text((std::istreambuf_iterator<char>(log)), std::istreambuf_iterator<char>());
      INFO(text);
      REQUIRE(rc == 0);
      REQUIRE(text.find("Unable to Continue") == std::string::npos);
      std::ifstream farcin("cvdyn.arc");
      int lines = 0;
      for (std::string line; std::getline(farcin, line);)
         ++lines;
      REQUIRE(lines == 2 * 3); // two frames of a header and two atoms
      std::ifstream fh(hist);
      REQUIRE(fh.good());
      if (mode == "ti") {
         // the rows after the column labels: index, lambda, dE/dL, deviation
         int nblock = 0;
         bool rows = false;
         for (std::string line; std::getline(fh, line);) {
            if (line.find("Index") != std::string::npos) {
               rows = true;
               continue;
            }
            std::istringstream row(line);
            int i;
            double l, d, sd;
            if (rows and (row >> i >> l >> d >> sd)) {
               INFO(line);
               REQUIRE(i == ++nblock);
               REQUIRE((l == 0.4 or l == 0.6));
               REQUIRE(std::isfinite(d));
               REQUIRE(d != 0);
            }
         }
         REQUIRE(nblock == 10); // five blocks of ten steps in each window
      }
      std::remove("cvdyn.arc");
      std::remove("cvdyn.dyn");
   }
}
TEST_CASE("Colvar-lambda-qnt", "[ff][colvar][L2]")
{
   // A QNT window on the collective variable sub-lambda: the chain rule
   // through g' and g'', against the smoothstep g = u^3 (10 - 15u + 6u^2)
   // with u = (L - 0.2)/0.6, and testlmda analytical against numerical.
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fke("", kKey,
      water3Key("lambda 0.37\nlambda-deriv2\ncv-lmda-map qnt\ncv-lmda-range 0.2 0.8\nrestrain-cv d1 5.0 1.0 to 6.0\n"));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   // unlike a linear map, the taper puts a large third derivative into E(L),
   // so the central differences need a small step
   FdTestOptions opts;
   opts.eps = 1.0e-3;
   rc_flag = testlmdaFlags(opts);
   session.init();

   const double w = 0.6, u = (0.37 - 0.2) / w;
   const double g = u * u * u * (10 - 15 * u + 6 * u * u);
   const double g1 = 30 * u * u * (1 - u) * (1 - u) / w;
   const double g2 = 60 * u * (1 - u) * (1 - 2 * u) / (w * w);
   REQUIRE(cvlam == Approx(g).epsilon(1.0e-12));
   REQUIRE(dcvldlmda == Approx(g1).epsilon(1.0e-12));
   REQUIRE(d2cvldlmda2 == Approx(g2).epsilon(1.0e-12));

   const auto r = testlmdaEvaluate(opts);
   const auto v = evalCv(0);
   const auto x = expectCoupleMap(kW3, v.q, g, g1, g2);
   REQUIRE(r.dedl[0] == Approx(x.dedl).epsilon(1.0e-4));
   REQUIRE(r.d2edl2[0] == Approx(x.d2edl2).epsilon(1.0e-4));
   REQUIRE(r.ndedl[0] == Approx(x.dedl).epsilon(1.0e-3));
   REQUIRE(r.nd2edl2[0] == Approx(x.d2edl2).epsilon(1.0e-2));
   testRequireNear(r.dfdl, slotGradient(0, x.fdl), 1.0e-3);
   testRequireNear(r.ndfdl, r.dfdl, 5.0e-2);
   for (int k = 0; k < 9; ++k) {
      INFO(k);
      REQUIRE(r.dvirdl[k] == Approx(x.fdl * v.w[k]).margin(1.0e-3));
      REQUIRE(r.ndvirdl[k] == Approx(r.dvirdl[k]).margin(5.0e-2));
   }
   session.end();
}

TEST_CASE("Colvar-lambda-held", "[ff][colvar][L2]")
{
   // Naming another map but not CV-LMDA-MAP holds the collective variable
   // sub-lambda at CV-LAMBDA: a fixed restraint that does not follow the main
   // lambda and adds nothing to its derivatives.
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fke("", kKey,
      water3Key("lambda 0.37\nlambda-deriv2\nvdw-lmda-map exp\ncv-lambda 0.6\nrestrain-cv d1 5.0 1.0 to 6.0\n"));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kRcPlain;
   session.init();
   REQUIRE(cvlam == 0.6);
   REQUIRE(dcvldlmda == 0);
   REQUIRE_FALSE(use_cvdlmda); // no CV-LMDA-MAP (mutate.f:setdlmdaterms)
   REQUIRE_FALSE(cvdlmdaActive());

   const auto v = evalCv(0);
   const auto x = expectCoupleMap(kW3, v.q, 0.6, 0, 0);
   const double eps = 1.0e-4;
   for (double l : {0.37, 0.9}) {
      INFO(l);
      lambda = l;
      energy(calc::v1);
      COMPARE_REALS(esum, x.e, eps);
      COMPARE_REALS(dedl, 0.0, eps);
      COMPARE_REALS(d2edl2, 0.0, eps);
      std::vector<double> gr;
      copyGradientFlat(calc::grad, gr);
      testRequireNear(gr, slotGradient(0, x.de), eps);
   }
   lambda = 0.37;
   session.end();
}
TEST_CASE("Colvar-lambda-multi", "[ff][colvar][L2]")
{
   // two CVs coupled with their own K and range, both following the same
   // sub-lambda: the energy, gradient and lambda derivatives add up
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fke("", kKey,
      water3Key("lambda 0.37\nlambda-deriv2\ncv-atoms h 2 3\ncv d2 distance h w3\n"
                "restrain-cv d1 5.0 1.0 to 6.0\nrestrain-cv d2 3.0 4.0 to 2.0\n"
         + kMap));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kRcPlain;
   session.init();
   REQUIRE(countBondedTerm(Potent::COLVAR) == 2);

   energy(calc::v1);
   ColvarValue v1, v2;
   colvarCopyOut(colvarFind("d1"), v1);
   colvarCopyOut(colvarFind("d2"), v2);
   const auto x1 = expectCouple(kW3, v1.q, 0.37);
   const auto x2 = expectCouple(Couple{3.0, 4.0, 2.0}, v2.q, 0.37);
   const double eps = 1.0e-4;
   COMPARE_REALS(esum, x1.e + x2.e, eps);
   COMPARE_REALS(dedl, x1.dedl + x2.dedl, eps);
   COMPARE_REALS(d2edl2, x1.d2edl2 + x2.d2edl2, eps);
   auto ge = slotGradient(colvarFind("d1"), x1.de);
   const auto ge2 = slotGradient(colvarFind("d2"), x2.de);
   for (size_t k = 0; k < ge.size(); ++k)
      ge[k] += ge2[k];
   std::vector<double> g;
   copyGradientFlat(calc::grad, g);
   testRequireNear(g, ge, eps);
   session.end();
}

namespace {
// the bath that testMdInit sets, put back to none when the case ends
struct BathReset
{
   ~BathReset()
   {
      bath::kelvin = 0;
      bath::atmsph = 0;
      bath::isothermal = 0;
      bath::isobaric = 0;
   }
};

// the bias inside esum for the method in use (eost.h)
double biasInEsum()
{
   if (use_meta)
      return bgbias;
   if (use_abf)
      return -bostlmda;
   return bgbias - bostlmda;
}

template <class T>
std::vector<T> grabDev(int len, const T* dev)
{
   std::vector<T> v(len);
   darray::copyout(g::q0, len, v.data(), dev);
   waitFor(g::q0);
   return v;
}

std::vector<real> grabUind()
{
   std::vector<real> v(3 * n);
   darray::copyout(g::q0, n, reinterpret_cast<real(*)[3]>(v.data()), uind);
   waitFor(g::q0);
   return v;
}

// what a lambda move turned down puts back, bit for bit; the energies of the
// terms under analysis are not among them
struct McState
{
   double lmda, g, g1, g2;
   energy_prec dl[7];
   std::vector<virial_prec> v;
   std::vector<grad_prec> gx, gy, gz;

   McState()
      : lmda(lambda)
      , g(cvlam)
      , g1(dcvldlmda)
      , g2(d2cvldlmda2)
      , dl{dedl, d2edl2, decvdl, d2ecvdl2, demdl, depdl, devdl}
      , v(vir, vir + 9)
      , gx(grabDev(n, tinker::gx))
      , gy(grabDev(n, tinker::gy))
      , gz(grabDev(n, tinker::gz))
   {}

   void requireSame(const McState& o) const
   {
      REQUIRE(lmda == o.lmda);
      REQUIRE(g == o.g);
      REQUIRE(g1 == o.g1);
      REQUIRE(g2 == o.g2);
      for (int k = 0; k < 7; ++k) {
         INFO(k);
         REQUIRE(dl[k] == o.dl[k]);
      }
      REQUIRE(v == o.v);
      REQUIRE(gx == o.gx);
      REQUIRE(gy == o.gy);
      REQUIRE(gz == o.gz);
   }
};

// a lambda Monte Carlo move tried at every step of the adaptive bias
// method mode; stochastic dynamics keeps every degree of freedom of a pair
std::string mcKey(const char* mode)
{
   return std::string("lambda 0.5\nlambda-mode ") + mode
      + "\nlambda-propagate mc\nlambda-mc-trial 1\nlambda-mc-move 0.05\nlambda-interval 4\n"
        "integrator stochastic\n";
}
}

TEST_CASE("Colvar-lambda-mc", "[ff][colvar][L2]")
{
   // A lambda Monte Carlo move with the restraint alone and no bias history.
   // A step energy far below any trial turns the move down and leaves the step
   // as it was; far above, the move is taken, and the energy it keeps is that
   // of the restraint at the new lambda, as a fresh energy call finds it.
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fxy(TINKER9_DIRSTR "/test/file/nacl/nacl1.xyz", kXyz);
   const char* argv[] = {"dummy", kXyz};
   // without analysis, as in dynamics, and with it, where the channel of the
   // restraint keeps its own sums for the turned-down move to put back
   for (int rc : {kRcPlain, kUsage})
      for (const char* mode : {"meta", "ost"}) {
         INFO(mode << " analysis " << (rc == kUsage));
         BathReset bathReset;
         TestLmdaFlagReset lmdaReset;
         TestLmdaFlagGuard guard;
         TestFile fke("", kKey, naclKey(mcKey(mode) + "restrain-cv r 10.0 2.0 to 4.0\n" + kMap));
         TestSession session(2, argv);
         testMdInit(298., 0.);
         rc_flag = rc;
         session.init();
         REQUIRE(use_lmdamc);
         REQUIRE((use_ost or use_meta));

         // the step: energy, forces, virial and lambda derivatives at 0.5
         const double eps = 1.0e-4;
         energy(calc::v1);
         COMPARE_REALS(esum - biasInEsum(), expectCouple(kNacl, 2.2, 0.5).e, eps);
         if (rc == kUsage)
            COMPARE_REALS(decvdl, expectCouple(kNacl, 2.2, 0.5).dedl, eps);
         const McState before;

         lmdastep = 1;
         esum = -1.0e30;
         lmdaMonte();
         REQUIRE(nlmdamctry == 1);
         REQUIRE(nlmdamcacc == 0);
         REQUIRE(esum == -1.0e30);
         McState().requireSame(before);

         lmdastep = 1;
         esum = 1.0e30;
         lmdaMonte();
         REQUIRE(nlmdamctry == 2);
         REQUIRE(nlmdamcacc == 1);
         REQUIRE(lambda != 0.5);
         REQUIRE(std::fabs(lambda - 0.5) <= 0.05);
         REQUIRE(cvlam == Approx(lambda).epsilon(1.0e-12));
         const auto x = expectCouple(kNacl, 2.2, lambda);
         const double eacc = esum - biasInEsum();
         COMPARE_REALS(eacc, x.e, eps);
         energy(calc::v1);
         COMPARE_REALS(esum - biasInEsum(), eacc, eps);
         COMPARE_REALS(dedl, x.dedl, eps);
         session.end();
      }
}

TEST_CASE("Colvar-lambda-fep", "[ff][colvar][L2]")
{
   // The FEP trial energies at the windows are those of the restraint at the
   // window lambdas, and the native lambda, that of the first window, comes
   // back.
   TestLmdaFlagReset lmdaReset;
   TestLmdaFlagGuard guard;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fxy(TINKER9_DIRSTR "/test/file/nacl/nacl1.xyz", kXyz);
   TestFile fke("", kKey,
      naclKey("lambda 0.3\nlambda-mode fep\nlambda-window 0.3\nlambda-window 0.5\nlambda-window 0.7\n"
              "restrain-cv r 10.0 2.0 to 4.0\n"
         + kMap));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kRcPlain;
   session.init();
   REQUIRE(use_fep);
   REQUIRE(lambda == 0.3);

   const double ltrial[2] = {0.5, 0.7};
   double etrial[2], enative;
   efepTrial(2, ltrial, etrial, enative);
   const double eps = 1.0e-4;
   COMPARE_REALS(etrial[0], expectCouple(kNacl, 2.2, 0.5).e, eps);
   COMPARE_REALS(etrial[1], expectCouple(kNacl, 2.2, 0.7).e, eps);
   COMPARE_REALS(enative, expectCouple(kNacl, 2.2, 0.3).e, eps);
   REQUIRE(lambda == 0.3);
   REQUIRE(cvlam == 0.3);
   session.end();
}

TEST_CASE("Colvar-lambda-full", "[ff][colvar][L2]")
{
   // A geometric lambda with no mutated atoms and the whole AMOEBA water field
   // on, multipoles and mutual polarization with the predictor: next to the
   // same system with no lambda, the restraint adds just its own energy,
   // forces and virial, and the only lambda derivative is its own. A FEP
   // trial and a lambda move turned down leave the step as it was. The
   // analysis buffers keep the lambda derivative of each term apart.
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   const char* argv[] = {"dummy", kXyz};
   const std::string base = "parameters water03\na-axis 18.643\nvdw-cutoff 7.0\nmpole-cutoff 6.5\n"
                            "polarization mutual\npolar-eps 0.00001\npolar-predict aspc\n"
                            "cv-atoms pair 1\ncv-atoms pair 4,-5 6\ncv-atoms w3 -7 9\ncv d1 distance pair w3\n";

   double e0;
   std::vector<double> g0;
   std::vector<double> v0(9);
   {
      TestFile fke("", kKey, base);
      TestSession session(2, argv);
      rc_flag = kUsage;
      session.init();
      REQUIRE_FALSE(use(Potent::COLVAR));
      REQUIRE(use(Potent::POLAR));
      energy(calc::v1);
      e0 = esum;
      copyGradientFlat(calc::grad, g0);
      for (int k = 0; k < 9; ++k)
         v0[k] = vir[k];
      session.end();
   }

   BathReset bathReset;
   TestLmdaFlagReset lmdaReset;
   TestLmdaFlagGuard guard;
   TestFile fke("", kKey, base + mcKey("meta") + "lambda-deriv\nrestrain-cv d1 5.0 1.0 to 6.0\n" + kMap);
   TestSession session(2, argv);
   testMdInit(298., 0.);
   rc_flag = kUsage;
   session.init();
   REQUIRE(mutant::nmut == 0);
   REQUIRE(use(Potent::COLVAR));
   REQUIRE(use(Potent::POLAR));

   energy(calc::v1);
   const double estep = esum;
   const auto v = [] {
      ColvarValue c;
      colvarCopyOut(0, c);
      return c;
   }();
   const auto x = expectCouple(kW3, v.q, 0.5);
   const double eps = 1.0e-4;
   COMPARE_REALS(esum - biasInEsum() - e0, x.e, eps);
   std::vector<double> g;
   copyGradientFlat(calc::grad, g);
   auto ge = slotGradient(0, x.de);
   for (size_t k = 0; k < ge.size(); ++k)
      ge[k] += g0[k];
   testRequireNear(g, ge, eps);
   for (int k = 0; k < 9; ++k) {
      INFO(k);
      REQUIRE(vir[k] - v0[k] == Approx(x.de * v.w[k]).margin(eps));
   }
   COMPARE_REALS(dedl, x.dedl, eps);
   COMPARE_REALS(decvdl, x.dedl, eps);
   REQUIRE(demdl == 0);
   REQUIRE(depdl == 0);
   REQUIRE(devdl == 0);

   // a FEP trial at another lambda: the restraint alone changes
   const auto u0 = grabUind();
   const double ltrial = 0.8;
   double etrial, enative;
   efepTrial(1, &ltrial, &etrial, enative);
   COMPARE_REALS(etrial - biasInEsum() - e0, expectCouple(kW3, v.q, 0.8).e, eps);
   COMPARE_REALS(enative, estep, eps);
   REQUIRE(lambda == 0.5);
   const auto u1 = grabUind();
   for (size_t k = 0; k < u0.size(); ++k) {
      INFO(k);
      REQUIRE(u1[k] == Approx(u0[k]).margin(1.0e-5));
   }

   // a lambda move turned down puts back the step
   energy(calc::v1);
   const McState step;
   const auto u2 = grabUind();
   lmdastep = 1;
   esum = -1.0e30;
   lmdaMonte();
   REQUIRE(nlmdamcacc == 0);
   McState().requireSame(step);
   REQUIRE(grabUind() == u2);
   session.end();
}

namespace {
// the numbers of the rows that follow the line holding label in file, with
// Fortran D exponents, up to the first row of another length or a blank line
std::vector<std::vector<double>> readRows(const std::string& file, const std::string& label)
{
   std::ifstream fin(file);
   std::vector<std::vector<double>> rows;
   bool on = false;
   for (std::string line; std::getline(fin, line);) {
      if (not on) {
         on = line.find(label) != std::string::npos;
         continue;
      }
      std::replace(line.begin(), line.end(), 'D', 'E');
      std::istringstream ss(line);
      std::vector<double> row;
      for (double v; ss >> v;)
         row.push_back(v);
      if (row.empty() or (not rows.empty() and row.size() != rows[0].size()))
         break;
      rows.push_back(row);
   }
   return rows;
}
}

TEST_CASE("Colvar-lambda-trajectory", "[ff][colvar][L2]")
{
   // 20 steps of ABF and OST stochastic dynamics of NaCl under the restraint
   // alone, with a fixed random seed, against stored values: the positions,
   // the lambda particle (lambda, theta and its velocity) and the dU/dL that
   // the history keeps at each interval. The restraint reaches the forces, the
   // lambda derivative, the bias and the lambda particle in these few steps;
   // a change in any of them moves the numbers. The stored values come from
   // this code, which the exact free energy of the pair checked: a long TI,
   // ABF and OST run reproduced -kT ln int 4 pi r^2 exp(-E/kT) dr (2026-11-14).
   // The mixed and double precision builds agree to about 1e-8 in the
   // positions and 1e-5 in dU/dL. The OST row keeps the kernel mean force it
   // was stored with (ost-meanforce kernel), which ABF ignores, and the key
   // names the lambda particle, the held interval, the interval averages and the
   // gaussians the values were stored with, which are not the defaults.
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fxy(TINKER9_DIRSTR "/test/file/nacl/nacl1.xyz", "cvtraj.xyz");
   TestRemoveFileOnExit farc("cvtraj.arc"), fdyn("cvtraj.dyn"), flog("cvtraj.log");
   struct Ref
   {
      const char* mode;
      double pos[6];
      double lmda[3];    // lambda, theta and its velocity
      double dudl[2][2]; // lambda and dU/dL at steps 10 and 20
   };
   const Ref refs[] = {
      {"abf",
         {0.3147124517834309e-02, 0.1479797042612912e+00, 0.2011461538417913e+00, 0.2418175651593189e+01,
            -0.1881702318345878e+00, -0.1049676748591733e-01},
         {0.3000099142266247e+00, 0.4712634147344069e+00, 0.2276486546435835e-02},
         {{0.3000005951572286e+00, 0.1381219625473022e+02}, {0.3000099142266247e+00, 0.6981115341186523e+01}}},
      {"ost",
         {0.3142616638218754e-02, 0.1479800635908273e+00, 0.2011464132770521e+00, 0.2418178574645047e+01,
            -0.1881704648616453e+00, -0.1049693570574691e-01},
         {0.3000097899701811e+00, 0.4712632195583983e+00, 0.2227980236963097e-02},
         {{0.3000005951572286e+00, 0.1381219625473022e+02}, {0.3000097899701811e+00, 0.6980845928192139e+01}}},
   };
   for (const auto& r : refs) {
      const std::string mode = r.mode, hist = "cvtraj." + mode;
      INFO(mode);
      std::remove(hist.c_str());
      std::remove("cvtraj.dyn");
      std::remove("cvtraj.arc");
      TestRemoveFileOnExit fhist(hist);
      TestFile fke("", "cvtraj.key",
         naclKey("restrain-cv r 10.0 2.0 to 4.0\n" + kMap
            + "integrator stochastic\nfriction 10.0\nrandomseed 7\nlambda 0.3\nlambda-mode " + mode
            + "\nlambda-dt 0.002\nlambda-mass 25.0\nlambda-friction 0.01\nlambda-sample held\n"
              "lambda-interval 10\nost-meanforce kernel\nhbias 0.00001\nwlhist 0.005\nwfhist 1.0\n"
              "ost-temper-global none\nost-temper-local none\nlambda-record average\n"));
      const std::string cmd = std::string(TINKER9_BINDIRSTR)
         + "/tinker9 dynamic cvtraj.xyz 20 2.0 0.04 2 298 > cvtraj.log 2>&1";
      const int rc = std::system(cmd.c_str());
      std::ifstream log("cvtraj.log");
      const std::string text((std::istreambuf_iterator<char>(log)), std::istreambuf_iterator<char>());
      INFO(text);
      REQUIRE(rc == 0);
      REQUIRE(text.find("Unable to Continue") == std::string::npos);

      const auto pos = readRows("cvtraj.dyn", "Current Atomic Positions");
      REQUIRE(pos.size() == 2);
      for (int k = 0; k < 6; ++k) {
         INFO(k);
         REQUIRE(pos[k / 3].at(k % 3) == Approx(r.pos[k]).margin(1.0e-5));
      }
      const auto lst = readRows(hist, "Lambda State");
      REQUIRE(lst.size() == 1);
      REQUIRE(lst[0].at(0) == Approx(r.lmda[0]).margin(1.0e-8));
      REQUIRE(lst[0].at(1) == Approx(r.lmda[1]).margin(1.0e-8));
      REQUIRE(lst[0].at(2) == Approx(r.lmda[2]).margin(1.0e-6));
      // ABF rows: step, lambda, dU/dL; OST rows: step, seed, lambda, dU/dL, ...
      const auto rows = readRows(hist, mode == "abf" ? "Sample History" : "Gaussian History");
      REQUIRE(rows.size() == 2);
      const int c = mode == "abf" ? 1 : 2;
      for (int i = 0; i < 2; ++i) {
         INFO(i);
         REQUIRE(rows[i].at(0) == 10 * (i + 1));
         REQUIRE(rows[i].at(c) == Approx(r.dudl[i][0]).margin(1.0e-8));
         REQUIRE(rows[i].at(c + 1) == Approx(r.dudl[i][1]).margin(1.0e-3));
      }
   }
}
#endif

//====================================================================//
// RMSD

namespace {
const char* kRef1 = "test_colvar_ref1.xyz";
const char* kRef2 = "test_colvar_ref2.xyz";

// the positions of kWater3, three per atom; atom k is in molecule k/3
const double kW3Pos[27] = {-2.037380, 1.597451, -3.481484, -1.125125, 1.412994, -3.213200, -2.541095, 1.754841,
   -2.666805, 17.790469, -0.894103, 0.301909, 17.534545, -1.104566, -0.607506, 18.112422, 0.011819, 0.268479, 1.259139,
   -2.415289, 1.790163, 1.999646, -1.796414, 1.703920, 0.543913, -2.030812, 1.270042};

void rotation(double r[3][3], double angle, const double axis[3])
{
   const double norm = std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
   const double u[3] = {axis[0] / norm, axis[1] / norm, axis[2] / norm};
   const double c = std::cos(angle), s = std::sin(angle);
   for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
         r[i][j] = (i == j ? c : 0) + (1 - c) * u[i] * u[j];
   r[0][1] -= s * u[2], r[0][2] += s * u[1];
   r[1][0] += s * u[2], r[1][2] -= s * u[0];
   r[2][0] -= s * u[1], r[2][1] += s * u[0];
}

// A reference structure for kWater3: the waters made whole around atom 1 in
// a cubic box of edge a (none for a = 0), then rotated, moved and displaced
// atom by atom by up to `noise`.
Pos makeRef(double a, double angle, double noise)
{
   const double axis[3] = {1, 2, 3}, shift[3] = {1.5, -2.0, 0.5};
   double r[3][3];
   rotation(r, angle, axis);
   Pos ref(27);
   for (int k = 0; k < 9; ++k) {
      double d[3] = {kW3Pos[3 * k] - kW3Pos[0], kW3Pos[3 * k + 1] - kW3Pos[1], kW3Pos[3 * k + 2] - kW3Pos[2]};
      if (k / 3 != 0)
         imageCubic(d, a);
      for (int i = 0; i < 3; ++i)
         ref[3 * k + i] = kW3Pos[i] + shift[i] + r[i][0] * d[0] + r[i][1] * d[1] + r[i][2] * d[2] +
            noise * std::sin(1.7 * k + 2.3 * i + 0.4);
   }
   return ref;
}

// a Tinker xyz of the positions, with a cubic box line of edge `box` unless
// it is zero
std::string xyzText(const Pos& ref, double box)
{
   char line[128];
   const int na = ref.size() / 3;
   std::snprintf(line, sizeof(line), "%6d  reference\n", na);
   std::string s = line;
   if (box > 0) {
      std::snprintf(line, sizeof(line), "%13.6f %13.6f %13.6f   90.000000   90.000000   90.000000\n", box, box, box);
      s += line;
   }
   for (int k = 0; k < na; ++k) {
      std::snprintf(line, sizeof(line), "%6d  X  %12.6f %12.6f %12.6f     1\n", k + 1, ref[3 * k], ref[3 * k + 1],
         ref[3 * k + 2]);
      s += line;
   }
   return s;
}

// kWater3 with its atoms at p, names, types and bonds as there
std::string water3Xyz(const Pos& p)
{
   std::istringstream in(kWater3);
   std::string line;
   std::getline(in, line);
   std::string out = line + "\n";
   for (int k = 0; k < 9 and std::getline(in, line); ++k) {
      std::istringstream ss(line);
      int idx;
      std::string name, rest;
      double x0, y0, z0;
      ss >> idx >> name >> x0 >> y0 >> z0;
      std::getline(ss, rest);
      char buf[128];
      std::snprintf(buf, sizeof(buf), "%6d  %-3s %12.6f %12.6f %12.6f", idx, name.c_str(), p[3 * k], p[3 * k + 1],
         p[3 * k + 2]);
      out += buf + rest + "\n";
   }
   return out;
}

// the device positions, three per atom
Pos devicePos3()
{
   const std::vector<double> p[3] = {devicePos(x), devicePos(y), devicePos(z)};
   Pos r(3 * n);
   for (int k = 0; k < n; ++k)
      for (int j = 0; j < 3; ++j)
         r[3 * k + j] = p[j][k];
   return r;
}

// sets the device positions to p, three per atom
void setDevicePos3(const Pos& p)
{
   std::vector<pos_prec> h[3];
   for (int j = 0; j < 3; ++j)
      for (int k = 0; k < n; ++k)
         h[j].push_back(p[3 * k + j]);
   darray::copyin(g::q0, n, xpos, h[0].data());
   darray::copyin(g::q0, n, ypos, h[1].data());
   darray::copyin(g::q0, n, zpos, h[2].data());
   waitFor(g::q0);
   copyPosToXyz();
}

std::vector<double> weightsOf(const std::vector<int>& s, bool mass)
{
   std::vector<double> w(s.size(), 1.0 / s.size());
   if (mass) {
      double m = 0;
      for (int k : s)
         m += atomid::mass[k];
      for (size_t j = 0; j < s.size(); ++j)
         w[j] = atomid::mass[s[j]] / m;
   }
   return w;
}

// RMSD of set a; f empty fits on a itself, `none` does not fit at all
struct RmsdSpec
{
   std::vector<int> a, f;
   bool none, mass;
};

// The positions p with the atoms of the CV placed as the RMSD CVs place them:
// the molecules of the fit set by #shiftsOf, and a molecule of set a with no
// atom in the fit set at the copy whose center is nearest the weighted center
// of the placed fit set; as they are with no fit or no box (box = 0).
Pos placeRmsd(const RmsdSpec& s, const Pos& p, double box)
{
   Pos q = p;
   if (s.none or box <= 0)
      return q;
   const auto& fs = (s.f.empty() ? s.a : s.f);
   auto sh = shiftsOf(fs, p, box);
   const auto wf = weightsOf(fs, s.mass);
   double fc[3] = {0, 0, 0};
   for (size_t j = 0; j < fs.size(); ++j)
      for (int i = 0; i < 3; ++i)
         fc[i] += wf[j] * (p[3 * fs[j] + i] + sh.at(molOf(fs[j]))[i]);
   for (int k : s.a)
      if (sh.count(molOf(k)) == 0)
         sh[molOf(k)] = shiftTo(p, molOf(k), fc, box);
   for (const auto* set : {&s.a, &fs})
      for (int k : *set)
         for (int i = 0; i < 3; ++i)
            q[3 * k + i] = p[3 * k + i] + sh.at(molOf(k))[i];
   return q;
}

// The RMSD in double precision, independent of the device code: the
// quaternion fit by power iteration on N + sI instead of Jacobi rotations.
// The atoms and the reference are placed by #placeRmsd in the cubic box of
// edge `box`, as offsets from the anchor.
double rmsdValue(const RmsdSpec& s, const Pos& ref, const Pos& p, double box)
{
   const auto wa = weightsOf(s.a, s.mass);
   double d2 = 0;
   if (s.none) {
      for (size_t j = 0; j < s.a.size(); ++j)
         for (int i = 0; i < 3; ++i)
            d2 += wa[j] * (p[3 * s.a[j] + i] - ref[3 * s.a[j] + i]) * (p[3 * s.a[j] + i] - ref[3 * s.a[j] + i]);
      return std::sqrt(d2);
   }
   const auto& fs = (s.f.empty() ? s.a : s.f);
   const auto wf = weightsOf(fs, s.mass);
   const int k0 = fs[0];
   const Pos pp = placeRmsd(s, p, box), rp = placeRmsd(s, ref, box);
   // the placed offsets of atom k from the anchor
   auto cvPos = [&](double x[3], int k) {
      for (int i = 0; i < 3; ++i)
         x[i] = pp[3 * k + i] - pp[3 * k0 + i];
   };
   auto yof = [&](double y[3], int k) {
      for (int i = 0; i < 3; ++i)
         y[i] = rp[3 * k + i] - rp[3 * k0 + i];
   };
   double yc[3] = {0, 0, 0}, xc[3] = {0, 0, 0}, c[3][3] = {};
   for (size_t j = 0; j < fs.size(); ++j) {
      double y[3];
      yof(y, fs[j]);
      for (int i = 0; i < 3; ++i)
         yc[i] += wf[j] * y[i];
   }
   for (size_t j = 0; j < fs.size(); ++j) {
      double x[3], y[3];
      cvPos(x, fs[j]);
      yof(y, fs[j]);
      for (int u = 0; u < 3; ++u) {
         xc[u] += wf[j] * x[u];
         for (int v = 0; v < 3; ++v)
            c[u][v] += wf[j] * x[u] * (y[v] - yc[v]);
      }
   }
   const double xx = c[0][0], xy = c[0][1], xz = c[0][2], yx = c[1][0], yy = c[1][1], yz = c[1][2], zx = c[2][0],
                zy = c[2][1], zz = c[2][2];
   const double nm[4][4] = {{xx + yy + zz, yz - zy, zx - xz, xy - yx}, {yz - zy, xx - yy - zz, xy + yx, zx + xz},
      {zx - xz, xy + yx, -xx + yy - zz, yz + zy}, {xy - yx, zx + xz, yz + zy, -xx - yy + zz}};
   double shift = 1;
   for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j)
         shift += std::fabs(nm[i][j]);
   double q[4] = {1, 0.5, 0.3, 0.2};
   for (int it = 0; it < 5000; ++it) {
      double t[4];
      for (int i = 0; i < 4; ++i)
         t[i] = shift * q[i] + nm[i][0] * q[0] + nm[i][1] * q[1] + nm[i][2] * q[2] + nm[i][3] * q[3];
      const double norm = std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2] + t[3] * t[3]);
      for (int i = 0; i < 4; ++i)
         q[i] = t[i] / norm;
   }
   const double qa = q[0], qb = q[1], qc = q[2], qd = q[3];
   const double r[3][3] = {
      {qa * qa + qb * qb - qc * qc - qd * qd, 2 * (qb * qc - qa * qd), 2 * (qb * qd + qa * qc)},
      {2 * (qb * qc + qa * qd), qa * qa - qb * qb + qc * qc - qd * qd, 2 * (qc * qd - qa * qb)},
      {2 * (qb * qd - qa * qc), 2 * (qc * qd + qa * qb), qa * qa - qb * qb - qc * qc + qd * qd}};
   for (size_t j = 0; j < s.a.size(); ++j) {
      double x[3], y[3];
      cvPos(x, s.a[j]);
      yof(y, s.a[j]);
      for (int i = 0; i < 3; ++i) {
         const double res = r[i][0] * (x[0] - xc[0]) + r[i][1] * (x[1] - xc[1]) + r[i][2] * (x[2] - xc[2]) -
            (y[i] - yc[i]);
         d2 += wa[j] * res * res;
      }
   }
   return std::sqrt(d2);
}

struct RmsdRef
{
   double q;
   std::vector<double> g; // dq/dx per atom, by central differences
   double w[9];           // sum over the atoms of x_a dq/dx_b
};

// the least RMSD over the references, each a labelling of one reference
// (CV-PERMUTE), by #rmsdValue
double rmsdMin(const RmsdSpec& s, const std::vector<Pos>& refs, const Pos& p, double box)
{
   double d = rmsdValue(s, refs.at(0), p, box);
   for (size_t r = 1; r < refs.size(); ++r)
      d = std::min(d, rmsdValue(s, refs[r], p, box));
   return d;
}

// q, the gradient by central differences and W of the least RMSD over the
// references
RmsdRef refRmsd(const RmsdSpec& s, const std::vector<Pos>& refs, double box)
{
   Pos p = devicePos3();
   RmsdRef f;
   f.q = rmsdMin(s, refs, p, box);
   f.g.assign(3 * n, 0.0);
   std::vector<int> atoms = s.a;
   if (not s.none)
      atoms.insert(atoms.end(), s.f.begin(), s.f.end());
   std::sort(atoms.begin(), atoms.end());
   atoms.erase(std::unique(atoms.begin(), atoms.end()), atoms.end());
   const double h = 1.0e-5;
   for (int k : atoms)
      for (int j = 0; j < 3; ++j) {
         const double p0 = p[3 * k + j];
         p[3 * k + j] = p0 + h;
         const double vp = rmsdMin(s, refs, p, box);
         p[3 * k + j] = p0 - h;
         const double vm = rmsdMin(s, refs, p, box);
         p[3 * k + j] = p0;
         f.g[3 * k + j] = (vp - vm) / (2 * h);
      }
   // the positions as the CV places them, from the anchor (absolute with no fit)
   const int k0 = (s.none ? -1 : (s.f.empty() ? s.a[0] : s.f[0]));
   const Pos pp = placeRmsd(s, p, box);
   for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) {
         double sum = 0;
         for (int k : atoms)
            sum += (pp[3 * k + a] - (k0 < 0 ? 0 : pp[3 * k0 + a])) * f.g[3 * k + b];
         f.w[3 * a + b] = sum;
      }
   return f;
}

RmsdRef refRmsd(const RmsdSpec& s, const Pos& ref, double box)
{
   return refRmsd(s, std::vector<Pos>{ref}, box);
}

void compareRmsd(const char* name, const RmsdRef& f, double eps)
{
   INFO(name);
   const int i = colvarFind(name);
   REQUIRE(i >= 0);
   ColvarValue v;
   colvarCopyOut(i, v);
   REQUIRE(v.q == Approx(f.q).margin(eps));
   testRequireNear(slotGradient(i, 1.0), f.g, eps);
   for (int k = 0; k < 9; ++k) {
      INFO(k);
      REQUIRE(v.w[k] == Approx(f.w[k]).margin(10 * eps));
   }
}

const double kBox = 18.643;
const std::vector<int> kW1 = {0, 1, 2}, kW23 = {3, 4, 5, 6, 7, 8}, kAll = {0, 1, 2, 3, 4, 5, 6, 7, 8};

std::string rmsdKey(const std::string& extra, bool box = true)
{
   return std::string("parameters water03\ncvterm only\nlambda 0.5\n") + (box ? "a-axis 18.643\n" : "") +
      "cv-atoms w1 1 2 3\ncv-atoms w23 -4 9\ncv-atoms all -1 9\n" + extra;
}
}

TEST_CASE("Colvar-rmsd-fit", "[ff][colvar][L1]")
{
   // Fitted on another set (water 1 in the frame of waters 2 and 3, the
   // second water a box edge away, so imaged), fitted on itself, uniform and
   // mass weights; the references are made whole around atom 1 and stored
   // with a box line.
   const Pos ref = makeRef(kBox, 0.7, 0.15);
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fre("", kRef1, xyzText(ref, kBox));
   TestFile fke("", kKey,
      rmsdKey("cv-reference r1 " + std::string(kRef1) +
         "\n"
         "cv dbc rmsd w1 r1 fit w23\n"
         "cv self rmsd all r1\n"
         "cv selfm rmsd all r1 mass\n"
         "cv dbcm rmsd w1 r1 fit w23 mass\n"
         "cv d1 distance w1 w23\n"
         "restrain-cv dbc 1.0 0.0 to 1.0\nrestrain-cv self 1.0 0.0 to 1.0\nrestrain-cv selfm 1.0 0.0 to 1.0\n"
         "restrain-cv dbcm 1.0 0.0 to 1.0\nrestrain-cv d1 1.0 0.0 to 1.0\n"));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();

   const auto& c = colvar;
   REQUIRE(c.ncv == 5);
   REQUIRE(c.nrmsd == 4);
   // (w23, uniform), (w23, mass), (all, uniform), (all, mass)
   REQUIRE(c.nfit == 4);
   REQUIRE(c.nfent == 6 + 6 + 9 + 9);

   const double eps = 2.0e-4;
   for (int pass = 0; pass < 2; ++pass) {
      // a second evaluation starts the sums from zero again
      INFO(pass);
      energy(calc::v0);
      compareRmsd("dbc", refRmsd({kW1, kW23, false, false}, ref, kBox), eps);
      compareRmsd("dbcm", refRmsd({kW1, kW23, false, true}, ref, kBox), eps);
      compareRmsd("self", refRmsd({kAll, {}, false, false}, ref, kBox), eps);
      compareRmsd("selfm", refRmsd({kAll, {}, false, true}, ref, kBox), eps);
      compareCv("d1", refDistance(kW1, kW23, kBox), 1.0e-5);
   }

   // the slots: set A, then the fit set; a self-fit has the slots of A only
   ColvarValue v;
   colvarCopyOut(colvarFind("dbc"), v);
   REQUIRE(v.atom == kAll);
   colvarCopyOut(colvarFind("self"), v);
   REQUIRE(v.atom == kAll);
   REQUIRE(v.q > 0.1);
   session.end();
}

TEST_CASE("Colvar-rmsd-zero", "[ff][colvar][L1]")
{
   // a reference that is the structure moved and rotated: RMSD zero, and a
   // finite gradient
   const Pos ref = makeRef(kBox, 2.1, 0.0);
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fre("", kRef1, xyzText(ref, 0));
   TestFile fke("", kKey,
      rmsdKey("cv-reference r1 " + std::string(kRef1) +
         "\ncv dbc rmsd w1 r1 fit w23\ncv self rmsd all r1\n"
         "restrain-cv dbc 1.0 0.0 to 1.0\nrestrain-cv self 1.0 0.0 to 1.0\n"));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();
   energy(calc::v0);
   for (const char* name : {"dbc", "self"}) {
      INFO(name);
      ColvarValue v;
      colvarCopyOut(colvarFind(name), v);
      REQUIRE(v.q == Approx(0).margin(1.0e-3));
      for (double g : v.grad)
         REQUIRE(std::isfinite(g));
   }
   session.end();
}

TEST_CASE("Colvar-rmsd-fixed", "[ff][colvar][L1]")
{
   // no fit and no box: the RMSD of the absolute positions
   const Pos ref = makeRef(0, 0.05, 0.2);
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fre("", kRef1, xyzText(ref, 0));
   TestFile fke("", kKey,
      rmsdKey("cv-reference r1 " + std::string(kRef1) +
            "\ncv gas rmsd w23 r1 fit none\ncv gasm rmsd all r1 fit none mass\n"
            "restrain-cv gas 1.0 0.0 to 1.0\nrestrain-cv gasm 1.0 0.0 to 1.0\n",
         false));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();
   REQUIRE(colvar.nfit == 0);
   energy(calc::v0);
   const double eps = 2.0e-4;
   compareRmsd("gas", refRmsd({kW23, {}, true, false}, ref, 0), eps);
   compareRmsd("gasm", refRmsd({kAll, {}, true, true}, ref, 0), eps);
   session.end();
}

TEST_CASE("Colvar-rmsd-shared", "[ff][colvar][L1]")
{
   // one set with two references (as apo and holo): two fit records over the
   // entries of the one set, and a CV fitted on that set with each
   const Pos r1 = makeRef(kBox, 0.7, 0.15), r2 = makeRef(kBox, -1.2, 0.3);
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fr1("", kRef1, xyzText(r1, 0));
   TestFile fr2("", kRef2, xyzText(r2, kBox));
   TestFile fke("", kKey,
      rmsdKey("cv-reference holo " + std::string(kRef1) + "\ncv-reference apo " + kRef2 +
         "\ncv h1 rmsd all holo\ncv h2 rmsd all apo\ncv l1 rmsd w1 holo fit all\ncv l2 rmsd w1 apo fit all\n"
         "restrain-cv h1 1.0 0.0 to 1.0\nrestrain-cv h2 1.0 0.0 to 1.0\n"
         "restrain-cv l1 1.0 0.0 to 1.0\nrestrain-cv l2 1.0 0.0 to 1.0\n"));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();
   REQUIRE(colvar.nfit == 2);
   REQUIRE(colvar.nfent == 18);
   energy(calc::v0);
   const double eps = 2.0e-4;
   compareRmsd("h1", refRmsd({kAll, {}, false, false}, r1, kBox), eps);
   compareRmsd("h2", refRmsd({kAll, {}, false, false}, r2, kBox), eps);
   // set A inside the fit set: its atoms get a slot of each
   compareRmsd("l1", refRmsd({kW1, kAll, false, false}, r1, kBox), eps);
   compareRmsd("l2", refRmsd({kW1, kAll, false, false}, r2, kBox), eps);
   session.end();
}

TEST_CASE("Colvar-rmsd-wrapped", "[ff][colvar][L1]")
{
   // References stored with their molecules wrapped into the box, as a saved
   // frame has them: waters 2 and 3 box edges away from water 1. r1 has the
   // box line of the system, r2 a larger box of its own (its waters wrapped
   // in that box, so the box of the system would leave them 0.857 off), and
   // r3 no box line, so the box of the system applies. Each reads as the
   // whole reference does, and the box of the system is left as it was.
   const Pos ref = makeRef(kBox, 0.7, 0.15);
   const double big = 19.5;
   auto wrapped = [&](double a) {
      Pos r = ref;
      for (int k = 3; k < 9; ++k) {
         r[3 * k] += a;
         if (k >= 6)
            r[3 * k + 2] -= 2 * a;
      }
      return r;
   };
   const char* kRef3 = "test_colvar_ref3.xyz";
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fr1("", kRef1, xyzText(wrapped(kBox), kBox));
   TestFile fr2("", kRef2, xyzText(wrapped(big), big));
   TestFile fr3("", kRef3, xyzText(wrapped(kBox), 0));
   std::string key = "cv-reference r1 " + std::string(kRef1) + "\ncv-reference r2 " + std::string(kRef2) +
      "\ncv-reference r3 " + std::string(kRef3) + "\ncv d1 distance w1 w23\nrestrain-cv d1 1.0 0.0 to 1.0\n";
   for (int r = 1; r <= 3; ++r) {
      const std::string n = std::to_string(r);
      key += "cv dbc" + n + " rmsd w1 r" + n + " fit w23\ncv self" + n + " rmsd all r" + n + "\nrestrain-cv dbc" + n +
         " 1.0 0.0 to 1.0\nrestrain-cv self" + n + " 1.0 0.0 to 1.0\n";
   }
   TestFile fke("", kKey, rmsdKey(key));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();
   REQUIRE(boxes::xbox == Approx(kBox).margin(1.0e-12));
   REQUIRE(boxes::lvec[0][0] == Approx(kBox).margin(1.0e-12));

   energy(calc::v0);
   const double eps = 2.0e-4;
   const auto dbc = refRmsd({kW1, kW23, false, false}, ref, kBox);
   const auto self = refRmsd({kAll, {}, false, false}, ref, kBox);
   for (const char* n : {"1", "2", "3"}) {
      compareRmsd(("dbc" + std::string(n)).c_str(), dbc, eps);
      compareRmsd(("self" + std::string(n)).c_str(), self, eps);
   }
   compareCv("d1", refDistance(kW1, kW23, kBox), 1.0e-5);
   session.end();
}

TEST_CASE("Colvar-rmsd-large", "[ff][colvar][L1]")
{
   // A 2700-atom water box, so whole warps hold one set or the slots of one
   // CV and add their sums at once: a host of the 100 whole waters nearest the
   // middle one, fitted on itself with uniform and with mass weights (two fit
   // records over one set), and the 7 nearest waters fitted on the 33 after
   // them, whose slots share a warp with those of the fit set and whose
   // molecules are placed against the fit center, beside a DISTANCE on the
   // same sets. The reference is the box turned about the middle oxygen and
   // displaced atom by atom, not imaged; the sets stay well within the
   // inscribed radius less 1 A (14 A).
   const double a = 30.0;
   const std::string xyz = TINKER9_DIRSTR "/test/file/water30/water30_iso.xyz";
   const int na = 2700;
   const Pos p0 = readXyzPos(xyz, na);
   REQUIRE((int)p0.size() == 3 * na);
   const auto near = watersNear(p0, middleWater(p0), a);
   const int k1 = 3 * near[0];
   Pos ref(3 * na);
   {
      const double axis[3] = {1, 2, 3};
      double r[3][3];
      rotation(r, 0.3, axis);
      for (int k = 0; k < na; ++k) {
         const double d[3] = {p0[3 * k] - p0[3 * k1], p0[3 * k + 1] - p0[3 * k1 + 1], p0[3 * k + 2] - p0[3 * k1 + 2]};
         for (int i = 0; i < 3; ++i)
            ref[3 * k + i] = p0[3 * k1 + i] + 0.5 + r[i][0] * d[0] + r[i][1] * d[1] + r[i][2] * d[2]
               + 0.1 * std::sin(1.7 * k + 2.3 * i + 0.4);
      }
   }
   std::vector<int> host, lig, site;
   for (int i = 0; i < 100; ++i)
      for (int j = 0; j < 3; ++j) {
         const int k = 3 * near[i] + j;
         host.push_back(k);
         if (i < 7)
            lig.push_back(k);
         else if (i < 40)
            site.push_back(k);
      }
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy(xyz, kXyz);
   TestFile fre("", kRef1, xyzText(ref, a));
   TestFile fke("", kKey,
      "parameters water03\ncvterm only\nlambda 0.5\n" + atomLines("host", host) + atomLines("lig", lig)
         + atomLines("site", site) + "cv-reference r1 " + std::string(kRef1)
         + "\ncv hst rmsd host r1\ncv hstm rmsd host r1 mass\ncv dbc rmsd lig r1 fit site\ncv d1 distance lig site\n"
           "restrain-cv hst 1.0 0.0 to 1.0\nrestrain-cv hstm 1.0 0.0 to 1.0\nrestrain-cv dbc 1.0 0.0 to 1.0\n"
           "restrain-cv d1 1.0 0.0 to 1.0\n");
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();
   REQUIRE(colvar.nfit == 3);
   // the 100 host waters and the 33 site waters are placed before the sets,
   // the 7 ligand waters against the fit center (all in the host already)
   REQUIRE(colvar.nmc == 100);

   energy(calc::v0);
   const auto hst = refRmsd({host, {}, false, false}, ref, a);
   const auto hstm = refRmsd({host, {}, false, true}, ref, a);
   const auto dbc = refRmsd({lig, site, false, false}, ref, a);
   const auto d1 = refDistance(lig, site, a);
   const double eps = 2.0e-4;
   for (int pass = 0; pass < 2; ++pass) {
      // a second evaluation starts the sums from zero again
      INFO(pass);
      if (pass)
         energy(calc::v0);
      compareRmsd("hst", hst, eps);
      compareRmsd("hstm", hstm, eps);
      compareRmsd("dbc", dbc, eps);
      compareCv("d1", d1, 1.0e-4);
   }
   session.end();
}

namespace {
// The B-DNA dodecamer: two strands of 379 atoms (1 to 379 and 380 to 758),
// 40 A long, in a box that does not hold it twice from atom 1 along an axis,
// the case of a fit set spanning molecules that the old atom-by-atom imaging
// read wrong. Sets: both strands; the first 60 atoms of each strand, at
// opposite ends of the duplex (35 A apart), whose molecule centers are still
// 1 A apart; the last 60 atoms of strand 2 fitted on the first 60 of strand
// 1, strand 2 placed against the fit center (18 A away); a DISTANCE and an
// ANGLE on the split set.
const char* kDnaXyz = TINKER9_DIRSTR "/test/file/bdna3/bdna3.xyz";
const char* kDnaPrm = TINKER9_DIRSTR "/test/file/commit_4f11c0d4/charmm36m.prm";
const int kDnaN = 758;

// The DBC CV "dbc" fits on the first 60 atoms of strand 1; in a small box
// (36 A, where they are 18 A from the center of strand 2, past the limit of
// 17 A) it fits on the whole of strand 1 instead, whose center is 1 A from
// that of strand 2 but whose first atom is 21 A from it, past half the box:
// strand 2 must be placed against the fit center, not the anchor atom.
std::string dnaKey(const std::string& box, bool small = false)
{
   return "parameters charmm36m\ncvterm only\nlambda 0.5\n" + box
      + "cv-atoms both -1 758\ncv-atoms ends -1 60\ncv-atoms ends -380 439\ncv-atoms tip -699 758\n"
        "cv-atoms base -1 60\ncv-atoms s1 -1 379\ncv-atoms mid -180 240\ncv-atoms tail -320 379\n"
        "cv-reference r1 "
      + std::string(kRef1) + "\ncv both rmsd both r1\ncv ends rmsd ends r1\ncv dbc rmsd tip r1 fit "
      + (small ? "s1" : "base")
      + "\ncv d1 distance ends mid\ncv a1 angle ends mid tail\n"
        "restrain-cv both 1.0 0.0 to 1.0\nrestrain-cv ends 1.0 0.0 to 1.0\nrestrain-cv dbc 1.0 0.0 to 1.0\n"
        "restrain-cv d1 1.0 0.0 to 1.0\nrestrain-cv a1 1.0 0.0 to 1.0\n";
}

// the set of 0-based atoms from i to j, 1-based and inclusive
std::vector<int> atomRange(int i, int j)
{
   std::vector<int> a;
   for (int k = i - 1; k < j; ++k)
      a.push_back(k);
   return a;
}

// p turned by r about the center of its atoms
Pos turned(const Pos& p, const double (&r)[3][3])
{
   const int na = p.size() / 3;
   double c[3] = {0, 0, 0};
   for (int k = 0; k < na; ++k)
      for (int i = 0; i < 3; ++i)
         c[i] += p[3 * k + i] / na;
   Pos q(p.size());
   for (int k = 0; k < na; ++k) {
      const double d[3] = {p[3 * k] - c[0], p[3 * k + 1] - c[1], p[3 * k + 2] - c[2]};
      for (int i = 0; i < 3; ++i)
         q[3 * k + i] = c[i] + r[i][0] * d[0] + r[i][1] * d[1] + r[i][2] * d[2];
   }
   return q;
}

double cvValue(const char* name)
{
   const int i = colvarFind(name);
   REQUIRE(i >= 0);
   ColvarValue v;
   colvarCopyOut(i, v);
   return v.q;
}

// the distance between the centers of the atoms (mass-weighted) and the angle
// at the second, from whole coordinates in double
double centerOf(const Pos& p, const std::vector<int>& a, int i)
{
   double c = 0, m = 0;
   for (int k : a) {
      c += atomid::mass[k] * p[3 * k + i];
      m += atomid::mass[k];
   }
   return c / m;
}
}

TEST_CASE("Colvar-rmsd-duplex", "[ff][colvar][L1]")
{
   // The structure turned rigidly reads RMSD 0 and the DISTANCE and ANGLE of
   // the file, in a cube, a truncated octahedron and a small cube (#dnaKey);
   // the old imaging read up to 20 A here.
   const Pos p0 = readXyzPos(kDnaXyz, kDnaN);
   REQUIRE((int)p0.size() == 3 * kDnaN);
   TestFile fpr(kDnaPrm);
   TestFile fxy(kDnaXyz, kXyz);
   TestFile fre(kDnaXyz, kRef1);
   const char* argv[] = {"dummy", kXyz};
   for (const std::string box : {"a-axis 50.0\n", "a-axis 60.0\noctahedron\n", "a-axis 36.0\n"}) {
      INFO(box);
      TestFile fke("", kKey, dnaKey(box, box == "a-axis 36.0\n"));
      TestSession session(2, argv);
      rc_flag = kUsage;
      session.init();

      // the DISTANCE and ANGLE of the whole duplex as read
      const auto ends = atomRange(1, 60), mid = atomRange(180, 240), tail = atomRange(320, 379);
      auto sends = ends;
      for (int k : atomRange(380, 439))
         sends.push_back(k);
      double u[3], v[3];
      for (int i = 0; i < 3; ++i) {
         u[i] = centerOf(p0, sends, i) - centerOf(p0, mid, i);
         v[i] = centerOf(p0, tail, i) - centerOf(p0, mid, i);
      }
      const double d1 = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
      const double a1 = std::acos((u[0] * v[0] + u[1] * v[1] + u[2] * v[2])
         / (d1 * std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])));

      struct Turn
      {
         double deg, axis[3];
      };
      const Turn turns[] = {{0, {0, 0, 1}}, {2, {0, 0, 1}}, {10, {0, 0, 1}}, {45, {0, 0, 1}}, {37, {1, 2, 3}},
         {113, {-2, 1, 0.5}}, {171, {0.3, -1, 2}}, {250, {1, 1, -1}}};
      for (const auto& t : turns) {
         INFO(t.deg);
         double r[3][3];
         rotation(r, t.deg * M_PI / 180, t.axis);
         setDevicePos3(turned(p0, r));
         energy(calc::v0);
         REQUIRE(cvValue("both") == Approx(0).margin(1.0e-3));
         REQUIRE(cvValue("ends") == Approx(0).margin(1.0e-3));
         REQUIRE(cvValue("dbc") == Approx(0).margin(1.0e-3));
         REQUIRE(cvValue("d1") == Approx(d1).margin(1.0e-3));
         REQUIRE(cvValue("a1") == Approx(a1).margin(1.0e-4));
      }
      colvarCheckWrap();
      session.end();
   }
}

TEST_CASE("Colvar-rmsd-continuity", "[ff][colvar][L1]")
{
   // Atom 548 of strand 2 lies 0.0024 A inside half the 50 A cube from atom 1
   // along x. Placed 0.005 A to either side of that line, the RMSD of the
   // duplex stays at its true value (the old imaging jumped from 0 to 1.81 A).
   const Pos p0 = readXyzPos(kDnaXyz, kDnaN);
   TestFile fpr(kDnaPrm);
   TestFile fxy(kDnaXyz, kXyz);
   TestFile fre(kDnaXyz, kRef1);
   TestFile fke("", kKey, dnaKey("a-axis 50.0\n"));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();
   const int k = 547;
   const double dx = p0[3 * k] - p0[0];
   REQUIRE(std::fabs(dx) == Approx(25.0 - 0.0024).margin(1.0e-4));
   const RmsdSpec both = {atomRange(1, 758), {}, false, false};
   double q[2];
   for (int side = 0; side < 2; ++side) {
      INFO(side);
      Pos p = p0;
      p[3 * k] = p0[0] + (dx > 0 ? 1 : -1) * (25.0 + (side ? 0.005 : -0.005));
      setDevicePos3(p);
      energy(calc::v0);
      q[side] = cvValue("both");
      REQUIRE(q[side] == Approx(rmsdValue(both, p0, p, 50.0)).margin(1.0e-4));
   }
   REQUIRE(q[0] == Approx(q[1]).margin(1.0e-3));
   session.end();
}

TEST_CASE("Colvar-place-refuse", "[ff][colvar][L1]")
{
   // Sets placed molecule by molecule are refused when a molecule center
   // starts, or sits in the reference, farther than the inscribed radius less
   // 1 A from where it is placed against, and references with a molecule that
   // is not whole or not all there are refused.
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   const char* argv[] = {"dummy", kXyz};
   auto refused = [&](const std::string& key, const std::string& ref, const char* message) {
      INFO(key);
      TestFile fre("", kRef1, ref);
      TestFile fke("", kKey, key);
      TestSession session(2, argv);
      rc_flag = kUsage;
      REQUIRE_THROWS_WITH(session.init(), Catch::Matchers::ContainsSubstring(message));
   };
   const std::string good = xyzText(makeRef(kBox, 0.7, 0.15), kBox);

   // at the start: waters 1 and 3 are 7.4 A apart, past 8 - 1 A in a 16 A box
   refused("parameters water03\ncvterm only\nlambda 0.5\na-axis 16.0\ncv-atoms w13 -1 3\ncv-atoms w13 -7 9\n"
           "cv-atoms w2 -4 6\ncv d distance w13 w2\nrestrain-cv d 1.0 0.0 to 1.0\n",
      good, "The Molecule of Atom 7 in Set W13 Is 7.");
   refused("parameters water03\ncvterm only\nlambda 0.5\na-axis 16.0\ncv-atoms w13 -1 3\ncv-atoms w13 -7 9\n"
           "cv-atoms w2 -4 6\ncv d distance w13 w2\nrestrain-cv d 1.0 0.0 to 1.0\n",
      good, "at the Start");

   // in the reference: water 3 moved out to 8.8 A from water 1, past
   // 9.32 - 1 A in the 18.643 A box (8.8 A stays its nearest copy)
   Pos far = makeRef(kBox, 0.7, 0.15);
   {
      const double m[3] = {15.999, 1.008, 1.008};
      double c1[3] = {0, 0, 0}, c3[3] = {0, 0, 0}, mt = 0;
      for (int j = 0; j < 3; ++j) {
         for (int i = 0; i < 3; ++i) {
            c1[i] += m[j] * far[3 * j + i];
            c3[i] += m[j] * far[3 * (6 + j) + i];
         }
         mt += m[j];
      }
      double d[3], r = 0;
      for (int i = 0; i < 3; ++i) {
         d[i] = (c3[i] - c1[i]) / mt;
         r += d[i] * d[i];
      }
      r = std::sqrt(r);
      for (int k = 6; k < 9; ++k)
         for (int i = 0; i < 3; ++i)
            far[3 * k + i] += d[i] / r * (8.8 - r);
   }
   refused(rmsdKey("cv-reference r1 " + std::string(kRef1) +
              "\ncv self rmsd all r1\nrestrain-cv self 1.0 0.0 to 1.0\n"),
      xyzText(far, kBox), "in Reference R1");

   // a reference with water 2 broken across the box
   Pos broken = makeRef(kBox, 0.7, 0.15);
   broken[3 * 4] += kBox;
   refused(rmsdKey("cv-reference r1 " + std::string(kRef1) +
              "\ncv self rmsd all r1\nrestrain-cv self 1.0 0.0 to 1.0\n"),
      xyzText(broken, kBox), "Its Molecules Must Be Whole");

   // a reference that holds atom 7 of the set but not all of its water
   Pos short8 = makeRef(kBox, 0.7, 0.15);
   short8.resize(3 * 8);
   refused(rmsdKey("cv-reference r1 " + std::string(kRef1)
              + "\ncv-atoms x 1 2 7\ncv self rmsd x r1\nrestrain-cv self 1.0 0.0 to 1.0\n"),
      xyzText(short8, kBox), "Too Few for Atom 9 in a Molecule of Set X");
}

TEST_CASE("Colvar-place-broken-start", "[ff][colvar][L1]")
{
   // Every molecule of a set must be whole at the start, since offsets inside
   // a molecule are not imaged and a run moves molecules whole: water 3 broken
   // across the box in set w23 of a DISTANCE, and water 1 broken in the fit
   // set of an RMSD, a set of one molecule that the sums do not place.
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fre("", kRef1, xyzText(makeRef(kBox, 0.7, 0.15), kBox));
   const char* argv[] = {"dummy", kXyz};
   auto refused = [&](const Pos& p, const std::string& key, const std::string& bond) {
      INFO(key);
      TestFile fxy("", kXyz, water3Xyz(p));
      TestFile fke("", kKey, key);
      TestSession session(2, argv);
      rc_flag = kUsage;
      REQUIRE_THROWS_WITH(session.init(),
         Catch::Matchers::ContainsSubstring(bond)
            && Catch::Matchers::ContainsSubstring("Angstroms at the Start: Its Molecules Must Be Whole"));
   };
   Pos b3(kW3Pos, kW3Pos + 27);
   b3[3 * 7] += kBox;
   refused(b3, rmsdKey("cv d distance w1 w23\nrestrain-cv d 1.0 0.0 to 1.0\n"), "Bond 7-8 Spans");
   Pos b1(kW3Pos, kW3Pos + 27);
   b1[0] += kBox;
   refused(b1,
      rmsdKey("cv-reference r1 " + std::string(kRef1)
         + "\ncv-atoms w3 -7 9\ncv dbc rmsd w3 r1 fit w1\nrestrain-cv dbc 1.0 0.0 to 1.0\n"),
      "Bond 1-2 Spans");
}

TEST_CASE("Colvar-rmsd-split-a", "[ff][colvar][L1]")
{
   // Set A of an RMSD CV fitted on another set is placed against the fit set,
   // never molecule against molecule. Waters 2 and 3 of A are 8.8 A apart,
   // past the 8.32 A limit of the 18.643 A cube from one another, and each
   // 4.4 A from water 1, the fit set: the start is taken, the sums place no
   // set, and the RMSD from a reference of the same frame turned and moved
   // is 0.
   const double m[3] = {15.999, 1.008, 1.008};
   auto centerOfWater = [&](const Pos& p, int w, double c[3]) {
      double mt = 0;
      c[0] = c[1] = c[2] = 0;
      for (int j = 0; j < 3; ++j) {
         for (int i = 0; i < 3; ++i)
            c[i] += m[j] * p[3 * (3 * w + j) + i];
         mt += m[j];
      }
      for (int i = 0; i < 3; ++i)
         c[i] /= mt;
   };
   Pos p(kW3Pos, kW3Pos + 27);
   double c1[3];
   centerOfWater(p, 0, c1);
   for (int w = 1; w < 3; ++w) {
      double c[3];
      centerOfWater(p, w, c);
      const double to[3] = {c1[0] + (w == 1 ? 4.4 : -4.4), c1[1], c1[2]};
      for (int j = 0; j < 3; ++j)
         for (int i = 0; i < 3; ++i)
            p[3 * (3 * w + j) + i] += to[i] - c[i];
   }
   Pos ref(27);
   {
      const double axis[3] = {1, -2, 0.5}, shift[3] = {1.0, 0.5, -1.5};
      double r[3][3];
      rotation(r, 0.6, axis);
      for (int k = 0; k < 9; ++k) {
         const double d[3] = {p[3 * k] - c1[0], p[3 * k + 1] - c1[1], p[3 * k + 2] - c1[2]};
         for (int i = 0; i < 3; ++i)
            ref[3 * k + i] = c1[i] + shift[i] + r[i][0] * d[0] + r[i][1] * d[1] + r[i][2] * d[2];
      }
   }
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, water3Xyz(p));
   TestFile fre("", kRef1, xyzText(ref, kBox));
   TestFile fke("", kKey,
      rmsdKey("cv-reference r1 " + std::string(kRef1) +
         "\ncv dbc rmsd w23 r1 fit w1\nrestrain-cv dbc 1.0 0.0 to 1.0\n"));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();
   REQUIRE(colvar.nmc == 2);
   REQUIRE(colvar.nmcpre == 0);
   energy(calc::v0);
   REQUIRE(cvValue("dbc") == Approx(0).margin(1.0e-3));
   REQUIRE_NOTHROW(colvarCheckWrap());
   session.end();
}

namespace {
// p with water 3 moved out to 8.8 A from water 2, past the inscribed radius of
// the box of kWater3 less 1 A
Pos waterPushedOut(Pos p)
{
   double c2[3], c3[3], d[3], r = 0;
   molCenter(c2, p, 1);
   molCenter(c3, p, 2);
   for (int i = 0; i < 3; ++i)
      d[i] = c3[i] - c2[i];
   imageCubic(d, kBox);
   for (int i = 0; i < 3; ++i)
      r += d[i] * d[i];
   r = std::sqrt(r);
   for (int k = 6; k < 9; ++k)
      for (int i = 0; i < 3; ++i)
         p[3 * k + i] += d[i] / r * (8.8 - r);
   return p;
}
}

TEST_CASE("Colvar-place-runflag", "[ff][colvar][L1]")
{
   // A molecule placed past the inscribed radius less 1 A during a run raises
   // the flag that colvarCheckWrap reads: here water 3 moved out to 8.8 A from
   // water 2, the anchor molecule of set w23.
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fke("", kKey, rmsdKey("cv d1 distance w1 w23\nrestrain-cv d1 1.0 0.0 to 1.0\n"));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();
   REQUIRE(colvar.nmc == 2);
   energy(calc::v0);
   REQUIRE_NOTHROW(colvarCheckWrap());

   setDevicePos3(waterPushedOut(devicePos3()));
   energy(calc::v0);
   // any atom of water 3 may be the one reported
   REQUIRE_THROWS_WITH(colvarCheckWrap(), Catch::Matchers::ContainsSubstring("Was Placed More Than Half the Box"));
   session.end();
}

TEST_CASE("Colvar-place-barostat", "[ff][colvar][L1]")
{
   // A volume move that shrinks the box lowers the limit, half the box less
   // 1 A, faster than it brings the centers in. Water 3 at 8.30 A from water
   // 2, the anchor molecule of set w23, against 8.32 A in the 18.643 A cube:
   // a trial box below 0.979 of the edge places it past the limit. Rejected
   // trials leave the flag down; an accepted box raises it exactly when it
   // places water 3 past its own limit.
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fke("", kKey, rmsdKey("randomseed 7\ncv d1 distance w1 w23\nrestrain-cv d1 1.0 0.0 to 1.0\n"));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();
   REQUIRE(colvar.nmc == 2);

   // the distance of the centers of waters 2 and 3, and the box edge
   auto distance23 = [](const Pos& p, double a) {
      double c2[3], c3[3], d[3], r = 0;
      molCenter(c2, p, 1);
      molCenter(c3, p, 2);
      for (int i = 0; i < 3; ++i)
         d[i] = c3[i] - c2[i];
      imageCubic(d, a);
      for (int i = 0; i < 3; ++i)
         r += d[i] * d[i];
      return std::sqrt(r);
   };
   auto edge = [] {
      Box b;
      boxGetCurrent(b);
      return (double)b.lvec1.x;
   };
   {
      Pos p = devicePos3();
      double c2[3], c3[3], d[3];
      molCenter(c2, p, 1);
      molCenter(c3, p, 2);
      for (int i = 0; i < 3; ++i)
         d[i] = c3[i] - c2[i];
      imageCubic(d, kBox);
      const double r = distance23(p, kBox);
      for (int k = 6; k < 9; ++k)
         for (int i = 0; i < 3; ++i)
            p[3 * k + i] += d[i] / r * (8.30 - r);
      setDevicePos3(p);
   }
   REQUIRE(distance23(devicePos3(), kBox) == Approx(8.30).margin(1.0e-4));
   energy(calc::v0);
   REQUIRE_NOTHROW(colvarCheckWrap());

   // molecular scaling, the default of mdinit.f, which this case does not
   // call: a blank volscale, as in a process that has run no dynamics, scales
   // the atoms instead, and an earlier case may have left either
   const double volmove0 = bath::volmove;
   FstrView volscale = bath::volscale;
   const std::string volscale0 = volscale.trim();
   volscale = "MOLECULAR";
   bath::volmove = 2000.;
   {
      MonteCarloBarostat mc;
      // an old energy far below any trial energy rejects every move; about
      // two in five of these trial boxes are small enough
      for (int i = 0; i < 20; ++i)
         monteCarloBarostat(-1.0e30, 298., false, false);
      REQUIRE(edge() == Approx(kBox).margin(1.0e-6));
      REQUIRE_NOTHROW(colvarCheckWrap());

      // far above, every move is taken, until one is past the limit
      bool past = false;
      for (int i = 0; i < 20 and not past; ++i) {
         monteCarloBarostat(1.0e30, 298., false, false);
         const double a = edge();
         past = distance23(devicePos3(), a) > colvarPlaceLimit(0.5 * a);
         CAPTURE(i, a);
         if (past)
            REQUIRE_THROWS_WITH(colvarCheckWrap(),
               Catch::Matchers::ContainsSubstring("Was Placed More Than Half the Box"));
         else
            REQUIRE_NOTHROW(colvarCheckWrap());
      }
      REQUIRE(past);
   }
   bath::volmove = volmove0;
   volscale = volscale0;
   session.end();
}

TEST_CASE("Colvar-rmsd-partial-ref", "[ff][colvar][L1]")
{
   // A reference must hold every atom of a molecule only where the center of
   // the molecule places others. r1 holds the first 100 of the 379 atoms of
   // strand 1, and r2 all of strand 1 and the first 60 atoms of strand 2.
   // Atoms 1-60 fitted on themselves, and atoms 61-90 on them, need only r1;
   // a set over both strands, or atoms of strand 2 fitted on strand 1, need
   // the center of strand 2 and so all of it. A bond broken among the atoms
   // the file holds is refused all the same.
   const Pos p0 = readXyzPos(kDnaXyz, kDnaN);
   const Pos part1(p0.begin(), p0.begin() + 3 * 100), part2(p0.begin(), p0.begin() + 3 * 439);
   Pos broken = part1;
   broken[3 * 49] += 50.0;
   TestFile fpr(kDnaPrm);
   TestFile fxy(kDnaXyz, kXyz);
   TestFile fr1("", kRef1, xyzText(part1, 50.0));
   TestFile fr2("", kRef2, xyzText(part2, 50.0));
   const char* kRef3 = "test_colvar_ref3.xyz";
   TestFile fr3("", kRef3, xyzText(broken, 50.0));
   const char* argv[] = {"dummy", kXyz};
   const std::string head = "parameters charmm36m\ncvterm only\nlambda 0.5\na-axis 50.0\n"
                            "cv-atoms base -1 60\ncv-atoms next -61 90\ncv-atoms ends -1 60\ncv-atoms ends -380 439\n"
                            "cv-atoms head2 -380 420\ncv-reference r1 "
      + std::string(kRef1) + "\ncv-reference r2 " + std::string(kRef2) + "\ncv-reference r3 " + std::string(kRef3)
      + "\n";
   {
      TestFile fke("", kKey,
         head + "cv b rmsd base r1\ncv n rmsd next r1 fit base\nrestrain-cv b 1.0 0.0 to 1.0\n"
                "restrain-cv n 1.0 0.0 to 1.0\n");
      TestSession session(2, argv);
      rc_flag = kUsage;
      session.init();
      energy(calc::v0);
      REQUIRE(cvValue("b") == Approx(0).margin(1.0e-3));
      REQUIRE(cvValue("n") == Approx(0).margin(1.0e-3));
      session.end();
   }
   auto refused = [&](const std::string& cv, const std::string& message) {
      INFO(cv);
      TestFile fke("", kKey, head + cv + "restrain-cv x 1.0 0.0 to 1.0\n");
      TestSession session(2, argv);
      rc_flag = kUsage;
      REQUIRE_THROWS_WITH(session.init(), Catch::Matchers::ContainsSubstring(message));
   };
   refused("cv x rmsd ends r1\n", "Reference R1 Has 100 Atoms, Too Few for Atom 380 of Set ENDS");
   // the sets of these two are in r2, but the center of strand 2 is not
   refused("cv x rmsd ends r2\n", "Reference R2 Has 439 Atoms, Too Few for Atom 440 in a Molecule of Set ENDS");
   refused("cv x rmsd head2 r2 fit base\n",
      "Reference R2 Has 439 Atoms, Too Few for Atom 440 in a Molecule of Set HEAD2");
   refused("cv x rmsd base r3\n", "in Reference R3: Its Molecules Must Be Whole");
}

TEST_CASE("Colvar-rmsd-keys", "[ff][colvar][L1]")
{
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fre("", kRef1, xyzText(makeRef(kBox, 0.7, 0.15), kBox));
   const char* argv[] = {"dummy", kXyz};
   auto refused = [&](const std::string& extra, const std::string& message, bool box = true) {
      INFO(extra);
      TestFile fke("", kKey, rmsdKey(extra + "restrain-cv d 1.0 0.0 to 1.0\n", box));
      TestSession session(2, argv);
      rc_flag = kUsage;
      REQUIRE_THROWS_WITH(session.init(), Catch::Matchers::ContainsSubstring(message));
   };
   const std::string r1 = "cv-reference r1 " + std::string(kRef1) + "\n";
   refused("cv-reference r1\ncv d rmsd all r1\n", "Give the Name and the File of the Reference");
   // the line splits at blanks only, so a comma does not separate the file
   refused("cv-reference r1," + std::string(kRef1) + "\ncv d rmsd all r1\n",
      "Give the Name and the File of the Reference");
   refused("cv-reference 1r x.xyz\ncv d rmsd all r1\n", "Reference Name 1R Must Start with a Letter");
   refused("cv-reference r1 no_such_file.xyz\ncv d rmsd all r1\n", "Cannot Open File no_such_file.xyz");
   refused(r1 + r1 + "cv d rmsd all r1\n", "Reference R1 Is Defined Twice");
   refused(r1 + "cv d rmsd all\n", "RMSD CV D Takes an Atom Set and a Reference");
   refused(r1 + "cv d rmsd all r2\n", "Reference R2 of CV D Is Not Defined by CV-REFERENCE");
   refused(r1 + "cv d rmsd all r1 fit\n", "Cannot Read the Options of RMSD CV D");
   refused(r1 + "cv d rmsd all r1 mass mass\n", "Cannot Read the Options of RMSD CV D");
   refused(r1 + "cv d rmsd all r1 fit w1 fit w23\n", "Cannot Read the Options of RMSD CV D");
   refused(r1 + "cv d rmsd all r1 fit xx\n", "Set XX of CV D Is Not Defined by CV-ATOMS");
   refused(r1 + "cv-atoms two 1 2\ncv d rmsd all r1 fit two\n", "Fit Set TWO of CV D Needs at Least Three Atoms");
   refused(r1 + "cv d rmsd all r1 fit none\n", "RMSD CV D Cannot Use FIT NONE in a Periodic Box");

   // a reference of fewer atoms than a set needs, a file cut short, and a fit
   // set on a line
   {
      TestFile fsh("", kRef2, "     2  short\n     1  X  0.0 0.0 0.0  1\n     2  X  1.0 0.0 0.0  1\n");
      refused("cv-reference r2 " + std::string(kRef2) + "\ncv d rmsd all r2\n", "Reference R2 Has 2 Atoms, Too Few for Atom 3");
   }
   {
      TestFile fcut("", kRef2, "     9  cut\n     1  X  0.0 0.0 0.0  1\n");
      refused("cv-reference r2 " + std::string(kRef2) + "\ncv d rmsd all r2\n", "File " + std::string(kRef2) + " Ends Before Atom 2");
   }
   {
      Pos line(27, 0.0);
      for (int k = 0; k < 9; ++k)
         line[3 * k] = 1.1 * k;
      TestFile flin("", kRef2, xyzText(line, 0));
      refused("cv-reference r2 " + std::string(kRef2) + "\ncv d rmsd all r2\n", "Fit Set ALL of CV D Is Too Close to a Line");
   }
}

TEST_CASE("Colvar-rmsd-gradvir", "[ff][colvar][L2]")
{
   // testgrad and testvir with RESTRAIN-CV on an RMSD CV fitted on another set,
   // one fitted on itself, and a DISTANCE, all in one key
   TestLmdaFlagReset lmdaReset;
   const Pos ref = makeRef(kBox, 0.7, 0.15);
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fre("", kRef1, xyzText(ref, kBox));
   TestFile fke("", kKey,
      rmsdKey("cv-reference r1 " + std::string(kRef1) +
         "\ncv dbc rmsd w1 r1 fit w23\ncv self rmsd all r1 mass\ncv d1 distance w1 w23\n"
         "restrain-cv dbc 3.0 0.0 to 1.0\nrestrain-cv self 2.0 0.1 to 0.6\nrestrain-cv d1 5.0 1.0 to 6.0\n"));
   const char* argv[] = {"dummy", kXyz};
   const Couple cp[3] = {{3.0, 0.0, 1.0}, {2.0, 0.1, 0.6}, {5.0, 1.0, 6.0}};
   const char* names[3] = {"dbc", "self", "d1"};

   {
      TestSession session(2, argv);
      // the RMSD energy carries float round-off of ~1e-6, so a 1e-3 step would put
      // ~1e-2 of noise into the central differences
      FdTestOptions opts;
      opts.eps = 1.0e-2;
      rc_flag = testgradFlags(opts);
      session.init();
      const auto r = testgradEvaluate(opts);
      double e = 0;
      std::vector<double> g(3 * n, 0.0);
      for (int k = 0; k < 3; ++k) {
         const auto v = evalCv(colvarFind(names[k]));
         const auto x = expectCouple(cp[k], v.q, 0.5);
         e += x.e;
         const auto gk = slotGradient(colvarFind(names[k]), x.de);
         for (int j = 0; j < 3 * n; ++j)
            g[j] += gk[j];
      }
      REQUIRE(r.energy == Approx(e).margin(1.0e-4));
      testRequireNear(r.ganlyt, g, 1.0e-4);
      testRequireNear(r.gnumer, r.ganlyt, 1.0e-2);
      session.end();
   }
   {
      TestSession session(2, argv);
      rc_flag = testvirFlags();
      session.init();
      const auto r = testvirEvaluate(0.02);
      REQUIRE(r.numer);
      double vir9[9] = {};
      for (int k = 0; k < 3; ++k) {
         const auto v = evalCv(colvarFind(names[k]));
         const auto x = expectCouple(cp[k], v.q, 0.5);
         for (int j = 0; j < 9; ++j)
            vir9[j] += x.de * v.w[j];
      }
      for (int k = 0; k < 9; ++k) {
         INFO(k);
         REQUIRE(r.vanlyt[k] == Approx(vir9[k]).margin(1.0e-3));
         REQUIRE(r.vnumer[k] == Approx(r.vanlyt[k]).margin(2.0e-2));
      }
      session.end();
   }
}

// Lambda derivatives need the CUDA platform (dlmdaData2).
#if TINKER_GPULANG_CUDA
TEST_CASE("Colvar-rmsd-versions", "[ff][colvar][L2]")
{
   // Without analysis the RMSD and DISTANCE CVs add into the shared buffers;
   // every version agrees, and v1 takes the lambda derivatives of both.
   TestLmdaFlagReset lmdaReset;
   const Pos ref = makeRef(kBox, 0.7, 0.15);
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fre("", kRef1, xyzText(ref, kBox));
   TestFile fke("", kKey,
      rmsdKey("lambda-deriv2\ncv-reference r1 " + std::string(kRef1) +
         "\ncv dbc rmsd w1 r1 fit w23\ncv d1 distance w1 w23\n"
         "restrain-cv dbc 3.0 0.0 to 1.0\nrestrain-cv d1 5.0 1.0 to 6.0\n" +
         kMap));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kRcPlain;
   session.init();
   testRequireSharedLmdaBuffers();

   const Couple cp[2] = {{3.0, 0.0, 1.0}, {5.0, 1.0, 6.0}};
   double e = 0, dl = 0, d2l = 0, vir9[9] = {};
   std::vector<double> ge(3 * n, 0.0), fe(3 * n, 0.0);
   for (int k = 0; k < 2; ++k) {
      const auto v = evalCv(k);
      const auto x = expectCouple(cp[k], v.q, 0.5);
      e += x.e, dl += x.dedl, d2l += x.d2edl2;
      const auto gk = slotGradient(k, x.de), fk = slotGradient(k, x.fdl);
      for (int j = 0; j < 3 * n; ++j)
         ge[j] += gk[j], fe[j] += fk[j];
      for (int j = 0; j < 9; ++j)
         vir9[j] += x.de * v.w[j];
   }
   const double eps = 1.0e-4;
   for (int vers : {calc::v0, calc::v1, calc::v4, calc::v5, calc::v6}) {
      INFO(vers);
      energy(vers);
      if (vers & calc::energy)
         COMPARE_REALS(esum, e, eps);
      if (vers & calc::grad) {
         std::vector<double> g;
         copyGradientFlat(calc::grad, g);
         testRequireNear(g, ge, eps);
      }
      if (vers & calc::virial)
         for (int k = 0; k < 9; ++k)
            REQUIRE(vir[k] == Approx(vir9[k]).margin(eps));
      if (vers == calc::v1) {
         COMPARE_REALS(dedl, dl, eps);
         COMPARE_REALS(d2edl2, d2l, eps);
         std::vector<double> f;
         copyGradientFlat(calc::grad, f, dfdlx, dfdly, dfdlz);
         testRequireNear(f, fe, eps);
      }
   }
   session.end();
}
#endif

//====================================================================//
// CV-PERMUTE: symmetric atoms of an RMSD CV

namespace {
// ref relabelled: atom a[k] takes the reference position of atom b[k], 0-based
Pos relabel(const Pos& ref, const std::vector<int>& a, const std::vector<int>& b)
{
   Pos r = ref;
   for (size_t k = 0; k < a.size(); ++k)
      for (int i = 0; i < 3; ++i)
         r[3 * a[k] + i] = ref[3 * b[k] + i];
   return r;
}

// the H atoms of waters 1 and 2, and waters 1 and 2 swapped, 0-based
const std::vector<int> kH1 = {1, 2}, kH1s = {2, 1}, kH2 = {4, 5}, kH2s = {5, 4};
const std::vector<int> kW12 = {0, 1, 2, 3, 4, 5}, kW12s = {3, 4, 5, 0, 1, 2}, kWat3 = {6, 7, 8};

// the CV-PERMUTE sets: p1, water 1 with its H atoms swapped; h12, waters 1
// and 2 with the H atoms of each swapped (two groups); m12, waters 1 and 2
// swapped whole; w12, waters 1 and 2 without groups; w3, water 3
std::string permKey(const std::string& extra, bool box = true)
{
   return rmsdKey("cv-atoms p1 1 2 3\ncv-permute p1 2 3/3 2\n"
                  "cv-atoms h12 -1 6\ncv-permute h12 2 3 / 3 2\ncv-permute h12 5 6 / 6 5\n"
                  "cv-atoms m12 -1 6\ncv-permute m12 -1 6 / -4 6 -1 3\n"
                  "cv-atoms w12 -1 6\ncv-atoms w3 -7 9\n" +
         extra,
      box);
}
}

TEST_CASE("Colvar-permute-keys", "[ff][colvar][L1]")
{
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fre("", kRef1, xyzText(makeRef(kBox, 0.7, 0.15), kBox));
   const char* argv[] = {"dummy", kXyz};
   const std::string r1 = "cv-reference r1 " + std::string(kRef1) + "\n";
   auto refused = [&](const std::string& extra, const std::string& message) {
      INFO(extra);
      TestFile fke("", kKey, rmsdKey(r1 + extra + "restrain-cv d 1.0 0.0 to 1.0\n"));
      TestSession session(2, argv);
      rc_flag = kUsage;
      REQUIRE_THROWS_WITH(session.init(), Catch::Matchers::ContainsSubstring(message));
   };
   const std::string d = "cv d rmsd w1 r1 fit w23\n";
   refused("cv-permute\n" + d, "CV-PERMUTE  --  Give the Atom Set, Its Atoms and the Other Labellings");
   refused("cv-permute xx 2 3 / 3 2\n" + d, "Atom Set XX Is Not Defined by CV-ATOMS");
   refused("cv-permute w1 2 3\n" + d, "Give the Atoms of a Group of Set W1, Then Each Other Labelling After /");
   refused("cv-permute w1 2 3 /\n" + d, "Give the Atoms of a Group of Set W1, Then Each Other Labelling After /");
   refused("cv-permute w1 / 2 3\n" + d, "Give the Atoms of a Group of Set W1, Then Each Other Labelling After /");
   refused("cv-permute w1 2 x / 3 2\n" + d, "CV-PERMUTE  --  Cannot Read the Atoms of Set W1");
   refused("cv-permute w1 2 12 / 12 2\n" + d, "CV-PERMUTE  --  Atom 12 of Set W1 Is Out of Range");
   refused("cv-permute w1 2 / 2\n" + d, "A Group of Set W1 Needs at Least Two Atoms");
   refused("cv-permute w1 2 2 / 2 2\n" + d, "Atom 2 Is Listed Twice in a Group of Set W1");
   refused("cv-permute w1 2 4 / 4 2\n" + d, "Atom 4 Is Not in Set W1");
   refused("cv-permute w1 2 3 / 3 2\ncv-permute w1 3 2 / 2 3\n" + d, "Atom 3 Is in Two Groups of Set W1");
   refused("cv-permute w1 2 3 / 3\n" + d, "Labelling 2 of a Group of Set W1 Lists 1 Atom(s) Where the Group Has 2");
   refused("cv-permute w1 2 3 / 3 1\n" + d, "Labelling 2 of a Group of Set W1 Is Not a Reordering of Its Atoms");
   refused("cv-permute w1 2 3 / 2 3\n" + d, "Labelling 2 of a Group of Set W1 Repeats Labelling 1");
   refused("cv-permute w1 2 3 / 3 2 / 3 2\n" + d, "Labelling 3 of a Group of Set W1 Repeats Labelling 2");
   refused("cv-permute w1 1 2 / 2 1\n" + d, "Atoms 1 and 2 of Set W1 Differ in Atom Type or Mass");
   // a range, and the type check on its first pair
   refused("cv-permute w1 -1 3 / 2 1 3\n" + d, "Atoms 1 and 2 of Set W1 Differ in Atom Type or Mass");

   // a labelling may not move the fit: no self-fit, no fit set with groups,
   // and no atom of a group in the fit set; a CV no line restrains is checked
   refused("cv-permute all 2 3 / 3 2\ncv d rmsd all r1\n", "RMSD CV D Fits Set ALL on Itself, Which Has CV-PERMUTE");
   refused("cv-permute all 2 3 / 3 2\ncv d rmsd all r1 fit all\n", "RMSD CV D Fits Set ALL on Itself");
   refused("cv-permute all 5 6 / 6 5\ncv d rmsd w1 r1 fit all\n",
      "Fit Set ALL of RMSD CV D Has CV-PERMUTE Groups, Which a Fit Set Cannot Have");
   refused("cv-permute all 5 6 / 6 5\ncv d rmsd all r1 fit w23\n",
      "Atom 5 of a CV-PERMUTE Group of Set ALL Is in Fit Set W23 of RMSD CV D");
   refused("cv-permute all 2 3 / 3 2\ncv u rmsd all r1\n" + d, "RMSD CV U Fits Set ALL on Itself");

   // allowed: a group outside the fit set, on a set that a DISTANCE also
   // uses (FIT NONE is allowed too, out of a box: Colvar-permute-direction)
   {
      TestFile fke("", kKey,
         rmsdKey(r1 + "cv-permute all 2 3 / 3 2\ncv d rmsd all r1 fit w23\ncv e distance all w1\n"
                      "restrain-cv d 1.0 0.0 to 1.0\nrestrain-cv e 1.0 0.0 to 1.0\n"));
      TestSession session(2, argv);
      rc_flag = kUsage;
      session.init();
      REQUIRE(colvar.nperm == 1);
      session.end();
   }
}

TEST_CASE("Colvar-permute-value", "[ff][colvar][L1]")
{
   // Water 1 in the frame of waters 2 and 3 with its two H atoms as one
   // group. Against a reference with the H atoms swapped the CV is the least
   // RMSD of the two labellings, well below the labelled CV; against the
   // reference as it is, the identity, the same as the labelled CV. Two sets
   // whose places in the set are not their atom numbers, as in a real key:
   // p2, water 2 alone (atoms 4 to 6), and q, water 2 then water 1.
   const Pos base = makeRef(kBox, 0.7, 0.15);
   const Pos r1 = relabel(base, kH1, kH1s), r3 = relabel(base, kH2, kH2s);
   const char* kRef3 = "test_colvar_ref3.xyz";
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fr1("", kRef1, xyzText(r1, kBox));
   TestFile fr2("", kRef2, xyzText(base, kBox));
   TestFile fr3("", kRef3, xyzText(r3, kBox));
   TestFile fke("", kKey,
      permKey("cv-reference r1 " + std::string(kRef1) + "\ncv-reference r2 " + kRef2 + "\ncv-reference r3 " + kRef3 +
         "\ncv sym rmsd p1 r1 fit w23\ncv symm rmsd p1 r1 fit w23 mass\ncv lab rmsd w1 r1 fit w23\n"
         "cv symid rmsd p1 r2 fit w23\ncv labid rmsd w1 r2 fit w23\n"
         "cv dp distance p1 w23\ncv dw distance w1 w23\n"
         "cv-atoms p2 4 5 6\ncv-permute p2 5 6 / 6 5\ncv-atoms w13 1 2 3 7 8 9\ncv off rmsd p2 r3 fit w13\n"
         "cv-atoms q -4 6 -1 3\ncv-permute q 2 3 / 3 2\ncv ooo rmsd q r1 fit w3\n"
         "restrain-cv sym 1.0 0.0 to 1.0\nrestrain-cv symm 1.0 0.0 to 1.0\nrestrain-cv lab 1.0 0.0 to 1.0\n"
         "restrain-cv symid 1.0 0.0 to 1.0\nrestrain-cv labid 1.0 0.0 to 1.0\n"
         "restrain-cv dp 1.0 0.0 to 1.0\nrestrain-cv dw 1.0 0.0 to 1.0\n"
         "restrain-cv off 1.0 0.0 to 1.0\nrestrain-cv ooo 1.0 0.0 to 1.0\n"));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();
   // one record per RMSD CV of p1 (sym, symm and symid), of p2 and of q
   REQUIRE(colvar.nperm == 5);

   const std::vector<Pos> refs1 = {r1, relabel(r1, kH1, kH1s)};
   const double eps = 2.0e-4;
   for (int pass = 0; pass < 2; ++pass) {
      INFO(pass);
      energy(calc::v0);
      compareRmsd("sym", refRmsd({kW1, kW23, false, false}, refs1, kBox), eps);
      compareRmsd("symm", refRmsd({kW1, kW23, false, true}, refs1, kBox), eps);
      compareRmsd("lab", refRmsd({kW1, kW23, false, false}, r1, kBox), eps);
      compareRmsd("symid", refRmsd({kW1, kW23, false, false}, base, kBox), eps);
      compareRmsd("off", refRmsd({{3, 4, 5}, {0, 1, 2, 6, 7, 8}, false, false}, {r3, relabel(r3, kH2, kH2s)}, kBox),
         eps);
      compareRmsd("ooo", refRmsd({{3, 4, 5, 0, 1, 2}, kWat3, false, false}, {r1, relabel(r1, kH1, kH1s)}, kBox), eps);
   }
   ColvarValue sym, lab;
   colvarCopyOut(colvarFind("sym"), sym);
   colvarCopyOut(colvarFind("lab"), lab);
   REQUIRE(sym.q < 0.5);
   REQUIRE(lab.q > sym.q + 0.5);

   // the identity: the labelled CV to round-off, and the centers alike
   const double tiny = 1.0e-6;
   for (auto names : {std::make_pair("symid", "labid"), std::make_pair("dp", "dw")}) {
      INFO(names.first);
      ColvarValue a, b;
      colvarCopyOut(colvarFind(names.first), a);
      colvarCopyOut(colvarFind(names.second), b);
      REQUIRE(a.q == Approx(b.q).margin(tiny));
      testRequireNear(slotGradient(colvarFind(names.first), 1.0), slotGradient(colvarFind(names.second), 1.0), tiny);
      for (int k = 0; k < 9; ++k)
         REQUIRE(a.w[k] == Approx(b.w[k]).margin(tiny));
   }
   session.end();
}

TEST_CASE("Colvar-permute-direction", "[ff][colvar][L1]")
{
   // Out of a box with no fit: the waters turned round by one, as one group
   // of whole molecules. The reference holds water 1 where water 2 is, water
   // 2 where water 3 is and water 3 where water 1 is, give or take 0.05 A,
   // so the labelling that gives atom a_k the reference of b_k reads near 0
   // (not at 0, where the RMSD has no derivative) and its inverse does not.
   Pos ref(27);
   const std::vector<int> a = {0, 1, 2, 3, 4, 5, 6, 7, 8}, fwd = {3, 4, 5, 6, 7, 8, 0, 1, 2},
                          inv = {6, 7, 8, 0, 1, 2, 3, 4, 5};
   for (int k = 0; k < 9; ++k)
      for (int i = 0; i < 3; ++i)
         ref[3 * fwd[k] + i] = kW3Pos[3 * a[k] + i] + 0.05 * std::sin(1.7 * k + 2.3 * i + 0.4);
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fre("", kRef1, xyzText(ref, 0));
   TestFile fke("", kKey,
      rmsdKey("cv-atoms tri -1 9\ncv-permute tri -1 9 / -4 9 -1 3\ncv-atoms back -1 9\n"
              "cv-permute back -1 9 / -7 9 -1 6\ncv-reference r1 " +
            std::string(kRef1) +
            "\ncv fwd rmsd tri r1 fit none\ncv inv rmsd back r1 fit none\ncv lab rmsd all r1 fit none\n"
            "restrain-cv fwd 1.0 0.0 to 1.0\nrestrain-cv inv 1.0 0.0 to 1.0\nrestrain-cv lab 1.0 0.0 to 1.0\n",
         false));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();
   energy(calc::v0);
   const double eps = 2.0e-4;
   compareRmsd("fwd", refRmsd({kAll, {}, true, false}, {ref, relabel(ref, a, fwd)}, 0), eps);
   compareRmsd("inv", refRmsd({kAll, {}, true, false}, {ref, relabel(ref, a, inv)}, 0), eps);
   ColvarValue v;
   colvarCopyOut(colvarFind("fwd"), v);
   REQUIRE(v.q < 0.1);
   colvarCopyOut(colvarFind("inv"), v);
   REQUIRE(v.q > 1.0);
   colvarCopyOut(colvarFind("lab"), v);
   REQUIRE(v.q > 1.0);
   session.end();
}

TEST_CASE("Colvar-permute-chunks", "[ff][colvar][L1]")
{
   // The three water oxygens out of a box with no fit, every order of them
   // a labelling: six. The reference fits the last, so the CV reads near 0
   // only if every labelling is scored: on CUDA by the pick pass, with
   // OpenACC across more than one chunk of kPermChunk (4), the last in the
   // second.
   const std::vector<int> a = {0, 3, 6}, last = {6, 3, 0};
   Pos ref(27, 0.0);
   for (int k = 0; k < 9; ++k)
      for (int i = 0; i < 3; ++i)
         ref[3 * k + i] = kW3Pos[3 * k + i];
   for (int k = 0; k < 3; ++k)
      for (int i = 0; i < 3; ++i)
         ref[3 * last[k] + i] = kW3Pos[3 * a[k] + i] + 0.05 * std::sin(1.3 * k + 2.1 * i + 0.2);
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fre("", kRef1, xyzText(ref, 0));
   TestFile fke("", kKey,
      rmsdKey("cv-atoms oxy 1 4 7\ncv-permute oxy 1 4 7 / 1 7 4 / 4 1 7 / 4 7 1 / 7 1 4 / 7 4 1\n"
              "cv-reference r1 " +
            std::string(kRef1) + "\ncv o rmsd oxy r1 fit none\nrestrain-cv o 1.0 0.0 to 1.0\n",
         false));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();
   energy(calc::v0);
   std::vector<Pos> refs;
   for (const auto& b : std::vector<std::vector<int>>{
           {0, 3, 6}, {0, 6, 3}, {3, 0, 6}, {3, 6, 0}, {6, 0, 3}, {6, 3, 0}})
      refs.push_back(relabel(ref, a, b));
   compareRmsd("o", refRmsd({a, {}, true, false}, refs, 0), 2.0e-4);
   ColvarValue v;
   colvarCopyOut(colvarFind("o"), v);
   REQUIRE(v.q < 0.1);
   session.end();
}

TEST_CASE("Colvar-permute-warp", "[ff][colvar][L1]")
{
   // A group larger than a warp: the 12 waters nearest the middle of the
   // water30 box (36 atoms, so the CUDA pick pass makes a second trip through
   // atoms 33 to 36), fitted on the next 8, in the gas phase. The labellings
   // are the identity, the H swap of water 12 and a shift of the waters by
   // one; the reference has water 12's H atoms swapped, so the right choice
   // turns on atoms 35 and 36 alone, both on the second trip.
   const double box = 30.0;
   const Pos p0 = readXyzPos(TINKER9_DIRSTR "/test/file/water30/water30_iso.xyz", 2700);
   REQUIRE(p0.size() == 3 * 2700);
   const int mid = middleWater(p0);
   const auto near = watersNear(p0, mid, box);
   const int nw = 20;
   Pos p(9 * nw);
   std::string xyz = std::to_string(3 * nw) + "  Water\n";
   char line[128];
   for (int w = 0; w < nw; ++w) {
      // each water whole, imaged next to the middle one
      double r[3];
      for (int i = 0; i < 3; ++i)
         r[i] = p0[9 * near[w] + i] - p0[9 * mid + i];
      imageCubic(r, box);
      for (int j = 0; j < 3; ++j) {
         const int k = 3 * w + j;
         for (int i = 0; i < 3; ++i)
            p[3 * k + i] = p0[9 * near[w] + 3 * j + i] - p0[9 * near[w] + i] + p0[9 * mid + i] + r[i];
         if (j == 0)
            std::snprintf(line, sizeof(line), "%6d  O  %12.6f %12.6f %12.6f     1 %5d %5d\n", k + 1, p[3 * k],
               p[3 * k + 1], p[3 * k + 2], k + 2, k + 3);
         else
            std::snprintf(line, sizeof(line), "%6d  H  %12.6f %12.6f %12.6f     2 %5d\n", k + 1, p[3 * k],
               p[3 * k + 1], p[3 * k + 2], 3 * w + 1);
         xyz += line;
      }
   }
   std::vector<int> a, f, swapH, shift;
   for (int k = 0; k < 36; ++k) {
      a.push_back(k);
      swapH.push_back(k == 34 ? 35 : (k == 35 ? 34 : k));
      shift.push_back((k + 3) % 36);
   }
   for (int k = 36; k < 3 * nw; ++k)
      f.push_back(k);
   Pos ref = relabel(p, {34, 35}, {35, 34});
   for (int k = 0; k < 3 * nw; ++k)
      for (int i = 0; i < 3; ++i)
         ref[3 * k + i] += 0.05 * std::sin(1.3 * k + 2.1 * i + 0.2);
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, xyz);
   TestFile fre("", kRef1, xyzText(ref, 0));
   TestFile fke("", kKey,
      rmsdKey("cv-atoms g -1 36\ncv-atoms f -37 60\ncv-permute g -1 36 / -1 34 36 35 / -4 36 -1 3\n"
              "cv-reference r1 " +
            std::string(kRef1) + "\ncv c rmsd g r1 fit f\nrestrain-cv c 1.0 0.0 to 1.0\n",
         false));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();
   energy(calc::v0);
   std::vector<Pos> refs;
   for (const auto& b : {a, swapH, shift})
      refs.push_back(relabel(ref, a, b));
   compareRmsd("c", refRmsd({a, f, false, false}, refs, 0), 2.0e-4);
   ColvarValue v;
   colvarCopyOut(colvarFind("c"), v);
   REQUIRE(v.q < 0.1);
   // the labelled CV reads far from it
   const auto lab = refRmsd({a, f, false, false}, ref, 0);
   REQUIRE(lab.q > v.q + 0.2);
   session.end();
}

TEST_CASE("Colvar-permute-invariance", "[ff][colvar][L1]")
{
   // swapping the positions of the two H atoms of the group leaves the CV
   // as it was and swaps their gradients; the fit set keeps its own
   const Pos ref = makeRef(kBox, 0.7, 0.15);
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fre("", kRef1, xyzText(ref, kBox));
   TestFile fke("", kKey,
      permKey("cv-reference r1 " + std::string(kRef1) + "\ncv sym rmsd p1 r1 fit w23\nrestrain-cv sym 1.0 0.0 to 1.0\n"));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();
   const int i = colvarFind("sym");
   const auto v1 = evalCv(i);
   const auto g1 = slotGradient(i, 1.0);
   setDevicePos3(relabel(devicePos3(), kH1, kH1s));
   const auto v2 = evalCv(i);
   const auto g2 = slotGradient(i, 1.0);
   const double tiny = 1.0e-6;
   REQUIRE(v2.q == Approx(v1.q).margin(tiny));
   REQUIRE(v1.q > 0.05);
   testRequireNear(g2, relabel(g1, kH1, kH1s), tiny);
   for (int k = 0; k < 9; ++k)
      REQUIRE(v2.w[k] == Approx(v1.w[k]).margin(1.0e-5));
   session.end();
}

TEST_CASE("Colvar-permute-molecules", "[ff][colvar][L1]")
{
   // Waters 1 and 2, the second a box edge away, in the frame of water 3:
   // two groups in one set (the H atoms of each water), and the two waters
   // swapped whole, each molecule placed against the fit center.
   const Pos base = makeRef(kBox, 0.7, 0.15);
   const Pos r1 = relabel(base, kH1, kH1s), r2 = relabel(base, kW12, kW12s);
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fr1("", kRef1, xyzText(r1, kBox));
   TestFile fr2("", kRef2, xyzText(r2, kBox));
   TestFile fke("", kKey,
      permKey("cv-reference r1 " + std::string(kRef1) + "\ncv-reference r2 " + kRef2 +
         "\ncv hh rmsd h12 r1 fit w3\ncv lab rmsd w12 r1 fit w3\ncv mm rmsd m12 r2 fit w3\n"
         "cv labm rmsd w12 r2 fit w3\n"
         "restrain-cv hh 1.0 0.0 to 1.0\nrestrain-cv lab 1.0 0.0 to 1.0\nrestrain-cv mm 1.0 0.0 to 1.0\n"
         "restrain-cv labm 1.0 0.0 to 1.0\n"));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();
   REQUIRE(colvar.nperm == 3);
   energy(calc::v0);
   const double eps = 2.0e-4;
   const Pos r1a = relabel(r1, kH1, kH1s);
   const std::vector<Pos> hrefs = {r1, r1a, relabel(r1, kH2, kH2s), relabel(r1a, kH2, kH2s)};
   compareRmsd("hh", refRmsd({kW12, kWat3, false, false}, hrefs, kBox), eps);
   compareRmsd("lab", refRmsd({kW12, kWat3, false, false}, r1, kBox), eps);
   compareRmsd("mm", refRmsd({kW12, kWat3, false, false}, {r2, relabel(r2, kW12, kW12s)}, kBox), eps);
   ColvarValue hh, lab, mm, labm;
   colvarCopyOut(colvarFind("hh"), hh);
   colvarCopyOut(colvarFind("lab"), lab);
   colvarCopyOut(colvarFind("mm"), mm);
   colvarCopyOut(colvarFind("labm"), labm);
   REQUIRE(lab.q > hh.q + 0.1);
   REQUIRE(labm.q > mm.q + 1.0);
   session.end();
}

TEST_CASE("Colvar-permute-gradvir", "[ff][colvar][L2]")
{
   // testgrad and testvir with RESTRAIN-CV on two symmetric RMSD CVs, one of
   // H atoms and one of whole waters, away from a tie
   TestLmdaFlagReset lmdaReset;
   const Pos base = makeRef(kBox, 0.7, 0.15);
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fr1("", kRef1, xyzText(relabel(base, kH1, kH1s), kBox));
   TestFile fr2("", kRef2, xyzText(relabel(base, kW12, kW12s), kBox));
   TestFile fke("", kKey,
      permKey("cv-reference r1 " + std::string(kRef1) + "\ncv-reference r2 " + kRef2 +
         "\ncv sym rmsd p1 r1 fit w23\ncv mm rmsd m12 r2 fit w3 mass\n"
         "restrain-cv sym 3.0 0.0 to 1.0\nrestrain-cv mm 2.0 0.1 to 0.6\n"));
   const char* argv[] = {"dummy", kXyz};
   const Couple cp[2] = {{3.0, 0.0, 1.0}, {2.0, 0.1, 0.6}};
   const char* names[2] = {"sym", "mm"};

   {
      TestSession session(2, argv);
      // the RMSD energy carries float round-off of ~1e-6 (Colvar-rmsd-gradvir)
      FdTestOptions opts;
      opts.eps = 1.0e-2;
      rc_flag = testgradFlags(opts);
      session.init();
      const auto r = testgradEvaluate(opts);
      double e = 0;
      std::vector<double> g(3 * n, 0.0);
      for (int k = 0; k < 2; ++k) {
         const auto v = evalCv(colvarFind(names[k]));
         const auto x = expectCouple(cp[k], v.q, 0.5);
         e += x.e;
         const auto gk = slotGradient(colvarFind(names[k]), x.de);
         for (int j = 0; j < 3 * n; ++j)
            g[j] += gk[j];
      }
      REQUIRE(r.energy == Approx(e).margin(1.0e-4));
      testRequireNear(r.ganlyt, g, 1.0e-4);
      testRequireNear(r.gnumer, r.ganlyt, 1.0e-2);
      session.end();
   }
   {
      TestSession session(2, argv);
      rc_flag = testvirFlags();
      session.init();
      const auto r = testvirEvaluate(0.02);
      REQUIRE(r.numer);
      double vir9[9] = {};
      for (int k = 0; k < 2; ++k) {
         const auto v = evalCv(colvarFind(names[k]));
         const auto x = expectCouple(cp[k], v.q, 0.5);
         for (int j = 0; j < 9; ++j)
            vir9[j] += x.de * v.w[j];
      }
      for (int k = 0; k < 9; ++k) {
         INFO(k);
         REQUIRE(r.vanlyt[k] == Approx(vir9[k]).margin(1.0e-3));
         REQUIRE(r.vnumer[k] == Approx(r.vanlyt[k]).margin(2.0e-2));
      }
      session.end();
   }
}

// Lambda derivatives need the CUDA platform (dlmdaData2).
#if TINKER_GPULANG_CUDA
TEST_CASE("Colvar-permute-versions", "[ff][colvar][L2]")
{
   // Without analysis a symmetric RMSD CV and a DISTANCE add into the shared
   // buffers; every version agrees, and v1 takes the lambda derivatives.
   TestLmdaFlagReset lmdaReset;
   const Pos base = makeRef(kBox, 0.7, 0.15);
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fre("", kRef1, xyzText(relabel(base, kH1, kH1s), kBox));
   TestFile fke("", kKey,
      permKey("lambda-deriv2\ncv-reference r1 " + std::string(kRef1) +
         "\ncv sym rmsd p1 r1 fit w23\ncv d1 distance p1 w23\n"
         "restrain-cv sym 3.0 0.0 to 1.0\nrestrain-cv d1 5.0 1.0 to 6.0\n" +
         kMap));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kRcPlain;
   session.init();
   testRequireSharedLmdaBuffers();

   const Couple cp[2] = {{3.0, 0.0, 1.0}, {5.0, 1.0, 6.0}};
   double e = 0, dl = 0, d2l = 0, vir9[9] = {};
   std::vector<double> ge(3 * n, 0.0), fe(3 * n, 0.0);
   for (int k = 0; k < 2; ++k) {
      const auto v = evalCv(k);
      const auto x = expectCouple(cp[k], v.q, 0.5);
      e += x.e, dl += x.dedl, d2l += x.d2edl2;
      const auto gk = slotGradient(k, x.de), fk = slotGradient(k, x.fdl);
      for (int j = 0; j < 3 * n; ++j)
         ge[j] += gk[j], fe[j] += fk[j];
      for (int j = 0; j < 9; ++j)
         vir9[j] += x.de * v.w[j];
   }
   const double eps = 1.0e-4;
   for (int vers : {calc::v0, calc::v1, calc::v4, calc::v5, calc::v6}) {
      INFO(vers);
      energy(vers);
      if (vers & calc::energy)
         COMPARE_REALS(esum, e, eps);
      if (vers & calc::grad) {
         std::vector<double> g;
         copyGradientFlat(calc::grad, g);
         testRequireNear(g, ge, eps);
      }
      if (vers & calc::virial)
         for (int k = 0; k < 9; ++k)
            REQUIRE(vir[k] == Approx(vir9[k]).margin(eps));
      if (vers == calc::v1) {
         COMPARE_REALS(dedl, dl, eps);
         COMPARE_REALS(d2edl2, d2l, eps);
         std::vector<double> f;
         copyGradientFlat(calc::grad, f, dfdlx, dfdly, dfdlz);
         testRequireNear(f, fe, eps);
      }
   }
   session.end();
}

namespace {
// Everything a call of the restraint at vers leaves behind, in one list: the
// CVs, the energy, virial and gradient (of the restraint alone under analysis),
// the lambda derivatives, and whether a molecule was placed too far.
std::vector<double> colvarResults(int vers)
{
   std::vector<double> r;
   if (colvar.wrapflag)
      darray::zero(g::q0, 1, colvar.wrapflag);
   energy(vers);
   if (colvar.wrapflag) {
      // the atom reported may be any one of the molecule
      int k = 0;
      darray::copyout(g::q0, 1, &k, colvar.wrapflag);
      waitFor(g::q0);
      r.push_back(k != 0);
   }
   for (int i = 0; i < colvarCount(); ++i) {
      ColvarValue v;
      colvarCopyOut(i, v);
      r.push_back(v.q);
      r.insert(r.end(), v.grad.begin(), v.grad.end());
      r.insert(r.end(), v.w, v.w + 9);
   }
   auto addGradient = [&](const grad_prec* x, const grad_prec* y, const grad_prec* z) {
      std::vector<double> g;
      copyGradientFlat(calc::grad, g, x, y, z);
      r.insert(r.end(), g.begin(), g.end());
   };
   const bool alone = rc_flag & calc::analyz;
   if (vers & calc::energy)
      r.push_back(alone ? energy_eg : esum);
   if (vers & calc::virial)
      r.insert(r.end(), alone ? virial_eg : vir, (alone ? virial_eg : vir) + 9);
   if (vers & calc::grad)
      addGradient(gx, gy, gz);
   if (dfdlx and (vers == calc::v1 or vers == calc::v4)) {
      r.push_back(dedl);
      r.push_back(d2edl2);
      addGradient(dfdlx, dfdly, dfdlz);
   }
   if (dfdlx and vers == calc::v1)
      r.insert(r.end(), dvirdl, dvirdl + 9);
   return r;
}

// One kernel for every pass (Colvar::oneblock) and a kernel per pass agree, in
// every version, whichever of them the key takes by itself.
void requireSameKernels(bool oneblock)
{
   REQUIRE(colvar.oneblock == oneblock);
   std::vector<int> versions = {calc::v0, calc::v1, calc::v4, calc::v5, calc::v6};
   if (rc_flag & calc::analyz)
      versions.insert(versions.end(), {calc::v3});
   for (int vers : versions) {
      INFO(vers);
      colvar.oneblock = true;
      const auto one = colvarResults(vers);
      colvar.oneblock = false;
      const auto many = colvarResults(vers);
      testRequireNear(one, many, 1.0e-5);
      // the sums of the first call are not left in the next
      colvar.oneblock = true;
      testRequireNear(colvarResults(vers), many, 1.0e-5);
   }
   colvar.oneblock = oneblock;
}
}

TEST_CASE("Colvar-oneblock", "[ff][colvar][L1]")
{
   TestLmdaFlagReset lmdaReset;
   const char* argv[] = {"dummy", kXyz};

   SECTION("few atoms: CV-PERMUTE, fits on other sets, and the lambda derivatives")
   {
      const Pos base = makeRef(kBox, 0.7, 0.15);
      TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
      TestFile fxy("", kXyz, kWater3);
      TestFile fre("", kRef1, xyzText(relabel(base, kH1, kH1s), kBox));
      TestFile fke("", kKey,
         permKey("lambda-deriv2\ncv-reference r1 " + std::string(kRef1) +
            "\ncv sym rmsd p1 r1 fit w23\ncv mm rmsd m12 r1 fit w3 mass\ncv d1 distance p1 w23\n"
            "restrain-cv sym 3.0 0.0 to 1.0\nrestrain-cv mm 2.0 0.1 to 0.6\nrestrain-cv d1 5.0 1.0 to 6.0\n" +
            kMap));
      TestSession session(2, argv);
      rc_flag = kRcPlain;
      session.init();
      REQUIRE(colvar.nperm > 0);
      REQUIRE(dfdlx);
      requireSameKernels(true);
      session.end();
   }

   SECTION("only distances")
   {
      TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
      TestFile fxy("", kXyz, kWater3);
      TestFile fke("", kKey, permKey("cv d1 distance p1 w23\nrestrain-cv d1 5.0 1.0 to 6.0\n"));
      TestSession session(2, argv);
      rc_flag = kRcPlain;
      session.init();
      REQUIRE(colvar.nmore == 0);
      requireSameKernels(true);
      session.end();
   }

   SECTION("every type of center, under analysis")
   {
      TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
      TestFile fxy("", kXyz, kWater3);
      TestFile fke("", kKey,
         water3Key("lambda 0.37\ncv-atoms o1 1\ncv-atoms h1 2 3\ncv-atoms w2 -4 6\n"
                   "cv t1 torsion h1 o1 w2 w3\ncv a1 angle o1 w2 w3\ncv p1 position o1 10.0 0.0 -3.0\n"
                   "cv p2 plane w2 y 3.0\ncv p4 position pair 0.0 0.0 0.0\n"
                   "restrain-cv t1 1.0 10.0 to 50.0\nrestrain-cv a1 1.0 10.0 to 50.0\nrestrain-cv p1 1.0 0.5\n"
                   "restrain-cv p2 1.0 0.5\nrestrain-cv p4 1.0 0.5\nrestrain-cv d1 1.0 0.0 to 1.0\n"));
      TestSession session(2, argv);
      rc_flag = kRcPlain | calc::analyz;
      session.init();
      REQUIRE(eg != eng_buf);
      requireSameKernels(true);
      session.end();
   }

   SECTION("a molecule placed too far")
   {
      // as in Colvar-place-runflag: water 3 moved out from water 2
      TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
      TestFile fxy("", kXyz, kWater3);
      TestFile fke("", kKey, rmsdKey("cv d1 distance w1 w23\nrestrain-cv d1 1.0 0.0 to 1.0\n"));
      TestSession session(2, argv);
      rc_flag = kRcPlain;
      session.init();
      setDevicePos3(waterPushedOut(devicePos3()));
      REQUIRE(colvarResults(calc::v0)[0] == 1);
      requireSameKernels(true);
      session.end();
   }

   SECTION("many atoms: self-fits, an angle, and two molecules placed whole")
   {
      // the reference is turned and displaced, so that no RMSD is zero
      const Pos p0 = readXyzPos(kDnaXyz, kDnaN);
      const double axis[3] = {1, 2, 3};
      double rot[3][3];
      rotation(rot, 0.3, axis);
      Pos ref = turned(p0, rot);
      for (size_t k = 0; k < ref.size(); ++k)
         ref[k] += 0.3 * std::sin(1.7 * k + 0.4);
      TestFile fpr(kDnaPrm);
      TestFile fxy(kDnaXyz, kXyz);
      TestFile fre("", kRef1, xyzText(ref, 50.0));
      TestFile fke("", kKey, dnaKey("a-axis 50.0\n"));
      TestSession session(2, argv);
      rc_flag = kRcPlain;
      session.init();
      REQUIRE(colvar.nmc > 0);
      requireSameKernels(false);
      session.end();
   }
}
#endif

//====================================================================//
// switched flat-bottom restraints

namespace {
// NaCl at r = 2.2 with three distance CVs between the same atoms, coupled by
// switched flat bottoms that put r below the lower wall, between the walls
// and above the upper wall
const Couple kSwBelow = {10.0, 2.5, 3.0, 1}, kSwInside = {4.0, 2.0, 2.4, 1}, kSwAbove = {6.0, 0.0, 1.5, 1};

// the RESTRAIN-CV line of a coupling, its walls and centers divided by f
// (kDeg for an angular CV, whose line is in degrees)
std::string restrainLine(const char* cv, const Couple& c, double f)
{
   char line[200];
   const double lo = c.qmin / f, hi = c.qmax / f;
   if (c.mode == kCenter)
      std::snprintf(line, sizeof(line), "restrain-cv %s %.6f %.6f to %.6f\n", cv, c.k, lo, hi);
   else if (c.mode == kWindow)
      std::snprintf(line, sizeof(line), "restrain-cv %s %.6f %.6f %.6f to %.6f %.6f\n", cv, c.k, lo, hi, c.qlo1 / f,
         c.qhi1 / f);
   else
      std::snprintf(line, sizeof(line), "restrain-cv %s %.6f %.6f %.6f%s\n", cv, c.k, lo, hi,
         c.mode == kFixed ? "" : (c.mode < 0 ? " off" : " on"));
   return line;
}

std::string flatLine(const char* cv, const Couple& c)
{
   return restrainLine(cv, c, 1);
}

// a moving flat bottom from the walls lo0 and hi0 to lo1 and hi1, each times
// unit (kDeg for an angular CV, whose walls are kept in radians)
Couple moveCouple(double k, double lo0, double hi0, double lo1, double hi1, bool periodic = false, double unit = 1)
{
   Couple c = {k, lo0 * unit, hi0 * unit, kWindow, periodic};
   c.qlo1 = lo1 * unit, c.qhi1 = hi1 * unit;
   return c;
}

Couple turnedOff(Couple c)
{
   c.mode = -1;
   return c;
}
}

TEST_CASE("Colvar-flat-keys", "[ff][colvar][L1]")
{
   // walls that meet are a harmonic about one point; a relative leg is
   // refused, while mutated atoms otherwise share the main lambda
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   const char* argv[] = {"dummy", kXyz};
   {
      TestFile fke("", kKey, water3Key("lambda 0.5\nrestrain-cv d1 5.0 2.0 2.0 on\n"));
      TestSession session(2, argv);
      rc_flag = kRcPlain;
      session.init();
      REQUIRE(colvar.ncv == 1);
      session.end();
   }
   {
      TestFile fke("", kKey, water3Key("lambda 0.5\nligand -4 6\nrestrain-cv d1 5.0 2.0 3.0 on\n"));
      TestSession session(2, argv);
      rc_flag = kRcPlain;
      session.init();
      REQUIRE(mutant::nmut == 3);
      session.end();
   }
   {
      TestFile fke("", kKey,
         water3Key("lambda 0.5\nligand1 -1 3\nligand2 -4 6\nrel-stage lig1 0.0 1.0\nrestrain-cv d1 5.0 1.0 to 6.0\n"));
      TestSession session(2, argv);
      rc_flag = kUsage;
      REQUIRE_THROWS_WITH(session.init(),
         Catch::Matchers::ContainsSubstring("A Relative Leg (REL-STAGE) and a CV Restraint That Follows Lambda"));
   }
}

TEST_CASE("Colvar-flat-gradvir", "[ff][colvar][L2]")
{
   // testgrad and testvir: at lambda 0.5, a DBC switched on and past its
   // upper wall, and a distance switched off and below its lower wall
   TestLmdaFlagReset lmdaReset;
   const Pos ref = makeRef(kBox, 0.7, 0.15);
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fre("", kRef1, xyzText(ref, kBox));
   const Couple cp[2] = {{3.0, 0.0, 0.05, 1}, {5.0, 7.0, 8.0, -1}};
   TestFile fke("", kKey,
      rmsdKey("cv-reference r1 " + std::string(kRef1) + "\ncv dbc rmsd w1 r1 fit w23\ncv d1 distance w1 w23\n" +
         flatLine("dbc", cp[0]) + flatLine("d1", cp[1])));
   const char* argv[] = {"dummy", kXyz};
   const char* names[2] = {"dbc", "d1"};
   {
      TestSession session(2, argv);
      // the RMSD energy carries float round-off of ~1e-6
      FdTestOptions opts;
      opts.eps = 1.0e-2;
      rc_flag = testgradFlags(opts);
      session.init();
      const auto r = testgradEvaluate(opts);
      double e = 0;
      std::vector<double> g(3 * n, 0.0);
      for (int k = 0; k < 2; ++k) {
         const auto v = evalCv(colvarFind(names[k]));
         INFO(names[k]);
         // away from the wall: the DBC above its upper one, d1 below its lower
         if (k == 0)
            REQUIRE(v.q > cp[k].qmax + 0.05);
         else
            REQUIRE(v.q < cp[k].qmin - 0.05);
         const auto x = expectCouple(cp[k], v.q, 0.5);
         REQUIRE(x.e > 0);
         e += x.e;
         const auto gk = slotGradient(colvarFind(names[k]), x.de);
         for (int j = 0; j < 3 * n; ++j)
            g[j] += gk[j];
      }
      REQUIRE(r.energy == Approx(e).margin(1.0e-4));
      testRequireNear(r.ganlyt, g, 1.0e-4);
      testRequireNear(r.gnumer, r.ganlyt, 1.0e-2);
      session.end();
   }
   {
      TestSession session(2, argv);
      rc_flag = testvirFlags();
      session.init();
      const auto r = testvirEvaluate(0.02);
      REQUIRE(r.numer);
      double vir9[9] = {};
      for (int k = 0; k < 2; ++k) {
         const auto v = evalCv(colvarFind(names[k]));
         const auto x = expectCouple(cp[k], v.q, 0.5);
         for (int j = 0; j < 9; ++j)
            vir9[j] += x.de * v.w[j];
      }
      for (int k = 0; k < 9; ++k) {
         INFO(k);
         REQUIRE(r.vanlyt[k] == Approx(vir9[k]).margin(1.0e-3));
         REQUIRE(r.vnumer[k] == Approx(r.vanlyt[k]).margin(2.0e-2));
      }
      session.end();
   }
}

// Lambda derivatives need the CUDA platform (dlmdaData2).
#if TINKER_GPULANG_CUDA
namespace {
// NaCl at r = 2.2: the three switched restraints, on or off, against their
// analytic energy, gradient, virial and lambda derivatives at three lambdas
void checkFlatNacl(bool off)
{
   TestLmdaFlagReset lmdaReset;
   const Couple cp[3] = {off ? turnedOff(kSwBelow) : kSwBelow, off ? turnedOff(kSwInside) : kSwInside,
      off ? turnedOff(kSwAbove) : kSwAbove};
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fxy(TINKER9_DIRSTR "/test/file/nacl/nacl1.xyz", kXyz);
   TestFile fke("", kKey,
      naclKey("cv rlo distance na cl\ncv rhi distance na cl\nlambda 0.3\nlambda-deriv2\n" + flatLine("r", cp[0]) +
         flatLine("rlo", cp[1]) + flatLine("rhi", cp[2]) + kMap));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();
   REQUIRE(colvar.ncv == 3);

   const double eps = 1.0e-4;
   for (double l : {0.3, 0.0, 1.0}) {
      INFO(l);
      lambda = l;
      energy(calc::v1);
      CoupleExpect x = {};
      for (const auto& c : cp) {
         const auto y = expectCouple(c, 2.2, l);
         x.e += y.e, x.de += y.de, x.dedl += y.dedl, x.d2edl2 += y.d2edl2, x.fdl += y.fdl;
      }
      // full strength at one end, none at the other; the restraint between
      // the walls adds nothing
      const double full = expectCouple(kSwBelow, 2.2, 1).e + expectCouple(kSwAbove, 2.2, 1).e;
      REQUIRE(full > 1);
      REQUIRE(x.e == Approx((off ? 1 - l : l) * full).margin(1.0e-12));
      COMPARE_REALS(esum, x.e, eps);
      COMPARE_REALS(energy_eg, x.e, eps);
      COMPARE_REALS(dedl, x.dedl, eps);
      COMPARE_REALS(decvdl, x.dedl, eps);
      COMPARE_REALS(d2edl2, 0.0, eps);
      COMPARE_REALS(d2ecvdl2, 0.0, eps);
      std::vector<double> g, f;
      copyGradientFlat(calc::grad, g);
      copyGradientFlat(calc::grad, f, dfdlx, dfdly, dfdlz);
      testRequireNear(g, {-x.de, 0, 0, x.de, 0, 0}, eps);
      testRequireNear(f, {-x.fdl, 0, 0, x.fdl, 0, 0}, eps);
      for (int k = 0; k < 9; ++k) {
         INFO(k);
         REQUIRE(vir[k] == Approx(k == 0 ? x.de * 2.2 : 0.0).margin(eps));
         REQUIRE(dvirdl[k] == Approx(k == 0 ? x.fdl * 2.2 : 0.0).margin(eps));
      }
   }
   lambda = 0.3;
   session.end();
}
}

TEST_CASE("Colvar-flat-analytic", "[ff][colvar][L1]")
{
   checkFlatNacl(false);
}

TEST_CASE("Colvar-flat-off", "[ff][colvar][L1]")
{
   checkFlatNacl(true);
}

TEST_CASE("Colvar-flat-qnt", "[ff][colvar][L2]")
{
   // a QNT window: the chain rule through g' and g'', with the sign of OFF,
   // for one restraint switched on and one switched off on the same distance
   TestLmdaFlagReset lmdaReset;
   const Couple cp[2] = {{5.0, 0.0, 1.0, 1}, {3.0, 0.5, 1.5, -1}};
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fke("", kKey,
      water3Key("cv d2 distance pair w3\nlambda 0.37\nlambda-deriv2\ncv-lmda-map qnt\ncv-lmda-range 0.2 0.8\n" +
         flatLine("d1", cp[0]) + flatLine("d2", cp[1])));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   FdTestOptions opts;
   opts.eps = 1.0e-3;
   rc_flag = testlmdaFlags(opts);
   session.init();

   const double w = 0.6, u = (0.37 - 0.2) / w;
   const double g = u * u * u * (10 - 15 * u + 6 * u * u);
   const double g1 = 30 * u * u * (1 - u) * (1 - u) / w;
   const double g2 = 60 * u * (1 - u) * (1 - 2 * u) / (w * w);
   const auto r = testlmdaEvaluate(opts);
   const auto v = evalCv(0);
   REQUIRE(v.q > 1.6); // past both upper walls
   CoupleExpect x = {};
   for (int k = 0; k < 2; ++k) {
      const auto y = expectCoupleMap(cp[k], v.q, g, g1, g2);
      x.dedl += y.dedl, x.d2edl2 += y.d2edl2, x.fdl += y.fdl;
   }
   REQUIRE(r.dedl[0] == Approx(x.dedl).epsilon(1.0e-4));
   REQUIRE(r.d2edl2[0] == Approx(x.d2edl2).epsilon(1.0e-4));
   REQUIRE(r.ndedl[0] == Approx(x.dedl).epsilon(1.0e-3));
   REQUIRE(r.nd2edl2[0] == Approx(x.d2edl2).epsilon(1.0e-2));
   // both CVs have the same slots, so the sum of their d(dE/dL)/dq
   testRequireNear(r.dfdl, slotGradient(0, x.fdl), 1.0e-3);
   testRequireNear(r.ndfdl, r.dfdl, 5.0e-2);
   for (int k = 0; k < 9; ++k) {
      INFO(k);
      REQUIRE(r.dvirdl[k] == Approx(x.fdl * v.w[k]).margin(1.0e-3));
      REQUIRE(r.ndvirdl[k] == Approx(r.dvirdl[k]).margin(5.0e-2));
   }
   session.end();
}

TEST_CASE("Colvar-flat-fd", "[ff][colvar][L2]")
{
   // testlmda for a DBC switched on and a distance switched off, against the
   // analytic lambda derivatives; E is linear in lambda, so d2E/dL2 is zero
   TestLmdaFlagReset lmdaReset;
   const Pos ref = makeRef(kBox, 0.7, 0.15);
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fre("", kRef1, xyzText(ref, kBox));
   const Couple cp[2] = {{3.0, 0.0, 0.05, 1}, {5.0, 0.0, 1.0, -1}};
   TestFile fke("", kKey,
      rmsdKey("lambda-deriv2\ncv-reference r1 " + std::string(kRef1) +
         "\ncv dbc rmsd w1 r1 fit w23\ncv d1 distance w1 w23\n" + flatLine("dbc", cp[0]) + flatLine("d1", cp[1]) +
         kMap));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   FdTestOptions opts;
   opts.eps = 0.05;
   rc_flag = testlmdaFlags(opts);
   session.init();

   const auto r = testlmdaEvaluate(opts);
   double dl = 0, vdl[9] = {};
   std::vector<double> fe(3 * n, 0.0);
   for (int k = 0; k < 2; ++k) {
      const auto v = evalCv(k);
      const auto x = expectCouple(cp[k], v.q, 0.5);
      dl += x.dedl;
      const auto fk = slotGradient(k, x.fdl);
      for (int j = 0; j < 3 * n; ++j)
         fe[j] += fk[j];
      for (int j = 0; j < 9; ++j)
         vdl[j] += x.fdl * v.w[j];
   }
   REQUIRE(std::fabs(dl) > 0.1);
   COMPARE_REALS(r.dedl[0], dl, 1.0e-3);
   COMPARE_REALS(r.ndedl[0], dl, 1.0e-3);
   COMPARE_REALS(r.d2edl2[0], 0.0, 1.0e-6);
   COMPARE_REALS(r.nd2edl2[0], 0.0, 1.0e-2);
   testRequireNear(r.dfdl, fe, 1.0e-4);
   testRequireNear(r.ndfdl, r.dfdl, 1.0e-2);
   for (int k = 0; k < 9; ++k) {
      INFO(k);
      REQUIRE(r.dvirdl[k] == Approx(vdl[k]).margin(1.0e-3));
      REQUIRE(r.ndvirdl[k] == Approx(r.dvirdl[k]).margin(1.0e-2));
   }
   session.end();
}

TEST_CASE("Colvar-flat-versions", "[ff][colvar][L2]")
{
   // without analysis, a switched DBC, a switched-off distance, a moving
   // center and a fixed flat bottom add into the shared buffers; every
   // version agrees
   TestLmdaFlagReset lmdaReset;
   const Pos ref = makeRef(kBox, 0.7, 0.15);
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fre("", kRef1, xyzText(ref, kBox));
   const Couple cp[4] = {{3.0, 0.0, 0.05, 1}, {5.0, 0.0, 1.0, -1}, {2.0, 1.0, 6.0}, {4.0, 0.5, 1.0, kFixed}};
   TestFile fke("", kKey,
      rmsdKey("lambda-deriv2\ncv-reference r1 " + std::string(kRef1) +
         "\ncv dbc rmsd w1 r1 fit w23\ncv d1 distance w1 w23\ncv d2 distance w1 all\ncv d3 distance w23 all\n" +
         flatLine("dbc", cp[0]) + flatLine("d1", cp[1]) + "restrain-cv d2 2.0 1.0 to 6.0\n" + flatLine("d3", cp[3]) +
         kMap));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kRcPlain;
   session.init();
   testRequireSharedLmdaBuffers();

   double e = 0, dl = 0, d2l = 0, vir9[9] = {};
   std::vector<double> ge(3 * n, 0.0), fe(3 * n, 0.0);
   for (int k = 0; k < 4; ++k) {
      const auto v = evalCv(k);
      const auto x = expectCouple(cp[k], v.q, 0.5);
      e += x.e, dl += x.dedl, d2l += x.d2edl2;
      const auto gk = slotGradient(k, x.de), fk = slotGradient(k, x.fdl);
      for (int j = 0; j < 3 * n; ++j)
         ge[j] += gk[j], fe[j] += fk[j];
      for (int j = 0; j < 9; ++j)
         vir9[j] += x.de * v.w[j];
   }
   const double eps = 1.0e-4;
   for (int vers : {calc::v0, calc::v1, calc::v4, calc::v5, calc::v6}) {
      INFO(vers);
      energy(vers);
      if (vers & calc::energy)
         COMPARE_REALS(esum, e, eps);
      if (vers & calc::grad) {
         std::vector<double> g;
         copyGradientFlat(calc::grad, g);
         testRequireNear(g, ge, eps);
      }
      if (vers & calc::virial)
         for (int k = 0; k < 9; ++k)
            REQUIRE(vir[k] == Approx(vir9[k]).margin(eps));
      if (vers == calc::v1) {
         COMPARE_REALS(dedl, dl, eps);
         COMPARE_REALS(d2edl2, d2l, eps);
         std::vector<double> f;
         copyGradientFlat(calc::grad, f, dfdlx, dfdly, dfdlz);
         testRequireNear(f, fe, eps);
      }
   }
   session.end();
}

TEST_CASE("Colvar-flat-mutate", "[ff][colvar][L1]")
{
   // NaCl with Cl mutated and every term on: (a) the restraint leg drives
   // the CV sub-lambda with the ligand held whole, so dE/dL is the
   // restraint's alone; (b) the electrostatic leg holds the restraint at full
   // strength and drives the ligand, so the restraint adds energy but no
   // lambda derivative; (c) a moving center runs with mutated atoms as well.
   // Without analysis, the restraint and the mutated terms add into the
   // shared buffers to the same totals.
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fxy(TINKER9_DIRSTR "/test/file/nacl/nacl1.xyz", kXyz);
   const char* argv[] = {"dummy", kXyz};
   const std::string base = "parameters amoeba09\ncv-atoms na 1\ncv-atoms cl 2\ncv r distance na cl\n"
                            "lambda 0.4\nlambda-deriv2\nligand 2\n";
   const double eps = 1.0e-4;
   auto run = [&](const std::string& extra, const Couple& c, bool cvdriven) {
      INFO(extra);
      TestFile fke("", kKey, base + extra);
      TestSession session(2, argv);
      rc_flag = kUsage;
      session.init();
      REQUIRE(mutant::nmut == 1);
      energy(calc::v1);
      const double g = (cvdriven ? 0.4 : 1.0);
      const auto x = expectCoupleMap(c, 2.2, g, cvdriven ? 1 : 0, 0);
      COMPARE_REALS(energy_eg, x.e, eps);
      COMPARE_REALS(decvdl, x.dedl, eps);
      const double etotal = esum, total = dedl, d2total = d2edl2;
      std::vector<double> g0, f0;
      copyGradientFlat(calc::grad, g0);
      copyGradientFlat(calc::grad, f0, dfdlx, dfdly, dfdlz);
      session.end();

      TestSession plain(2, argv);
      rc_flag = kRcPlain;
      plain.init();
      testRequireSharedLmdaBuffers();
      energy(calc::v1);
      COMPARE_REALS(esum, etotal, eps);
      COMPARE_REALS(dedl, total, eps);
      COMPARE_REALS(d2edl2, d2total, eps);
      std::vector<double> g1, f1;
      copyGradientFlat(calc::grad, g1);
      copyGradientFlat(calc::grad, f1, dfdlx, dfdly, dfdlz);
      testRequireNear(g1, g0, eps);
      testRequireNear(f1, f0, eps);
      plain.end();
      return total;
   };
   const std::string held = "ele-lambda 1\npol-lambda 1\nvdw-lambda 1\n";
   {
      const double total = run("cv-lmda-map exp\n" + held + flatLine("r", kSwBelow), kSwBelow, true);
      COMPARE_REALS(total, expectCouple(kSwBelow, 2.2, 0.4).dedl, eps);
   }
   {
      const double total = run("ele-lmda-map exp\npol-lmda-map exp\nvdw-lambda 1\ncv-lambda 1\n" +
            flatLine("r", kSwBelow), kSwBelow, false);
      REQUIRE(std::fabs(total) > 1.0e-2);
   }
   {
      const double total = run("cv-lmda-map exp\n" + held + "restrain-cv r 10.0 2.0 to 4.0\n", kNacl, true);
      COMPARE_REALS(total, expectCouple(kNacl, 2.2, 0.4).dedl, eps);
   }
}
#endif

//====================================================================//
// ANGLE and TORSION

namespace {
const double kDeg = M_PI / 180;

// a coupling of an angular CV from degrees; the CV and its walls in radians
Couple degCouple(double k, double lo, double hi, int mode, bool periodic)
{
   return {k, lo * kDeg, hi * kDeg, mode, periodic};
}

// the RESTRAIN-CV line of an angular CV, in degrees
std::string geomLine(const char* cv, const Couple& c)
{
   return restrainLine(cv, c, kDeg);
}

// four atoms in the gas phase: the torsion of 1-2-3-4 is -175 degrees, so
// every wall of a torsion near 180 is reached around the circle, and the
// angle 1-2-3 is 116.565 degrees
const char* kTor4 = "     4  Torsion\n"
                    "     1  Na+   -0.600000    1.200000    0.000000     7\n"
                    "     2  Cl-    0.000000    0.000000    0.000000    15\n"
                    "     3  Na+    1.500000    0.000000    0.000000     7\n"
                    "     4  Cl-    2.100000   -1.195434   -0.104587    15\n";

std::string tor4Key(const std::string& extra)
{
   return "parameters amoeba09\ncvterm only\ncv-atoms a 1\ncv-atoms b 2\ncv-atoms c 3\ncv-atoms d 4\n" + extra;
}

// the waters of kWater3: a torsion and an angle of set centers, two of them
// across the box edge; the torsion is -90.5 and the angle 148.6 degrees
const char* kW3Geom = "cv-atoms o1 1\ncv-atoms h1 2 3\ncv-atoms w2 -4 6\ncv-atoms w3 -7 9\n"
                      "cv tf torsion h1 o1 w2 w3\ncv tw torsion h1 o1 w2 w3\ncv tm torsion h1 o1 w2 w3\n"
                      "cv af angle o1 w2 w3\ncv am angle o1 w2 w3\n"
                      "cv tx torsion h1 o1 w2 w3\ncv ax angle o1 w2 w3\n";
const int kW3N = 7;
const char* kW3Names[kW3N] = {"tf", "tw", "tm", "af", "am", "tx", "ax"};

// below the lower wall; the arc through 180, switched off, nearer to its
// upper wall; a moving center at 200 to 300 degrees, at 250 for lambda 0.5,
// reached around the circle; above the upper wall; a moving angle; a fixed
// arc through 180, 59.5 degrees past its upper wall; a fixed harmonic angle
const Couple kW3Couples[kW3N] = {degCouple(2.0, -60, -30, 1, true), degCouple(1.0, 120, -120, -1, true),
   degCouple(0.5, 200, 300, 0, true), degCouple(3.0, 100, 140, 1, false), degCouple(2.0, 120, 160, 0, false),
   degCouple(0.3, 150, -150, kFixed, true), degCouple(1.0, 140, 140, kFixed, false)};

std::string w3GeomKey(const std::string& extra)
{
   std::string k = kW3Geom;
   for (int i = 0; i < kW3N; ++i)
      k += geomLine(kW3Names[i], kW3Couples[i]);
   return rmsdKey(k + extra);
}

// the nearest wall of a flat coupling around the circle, to keep a check away
// from the kink of the restraint
double wallGap(const Couple& c, double q, double g = 0.5)
{
   if (c.mode == kCenter)
      return 1;
   if (c.mode == kWindow) {
      const double lo = c.qmin + g * (c.qlo1 - c.qmin), hi = c.qmax + g * (c.qhi1 - c.qmax);
      if (c.periodic)
         return std::fmin(std::fabs(wrapAngle(q - lo)), std::fabs(wrapAngle(q - hi)));
      return std::fmin(std::fabs(q - lo), std::fabs(q - hi));
   }
   if (c.periodic)
      return std::fmin(std::fabs(wrapAngle(q - c.qmin)), std::fabs(wrapAngle(q - c.qmax)));
   return std::fmin(std::fabs(q - c.qmin), std::fabs(q - c.qmax));
}

// the RESTRAIN-CV rows of every restrained CV on the device, six reals each
void requireCoupleRows(const std::vector<double>& expect)
{
   std::vector<real> h(6 * colvar.ncv);
   darray::copyout(g::q0, colvar.ncv, reinterpret_cast<real(*)[6]>(h.data()), colvar.couple);
   waitFor(g::q0);
   REQUIRE(expect.size() == h.size());
   for (size_t k = 0; k < h.size(); ++k) {
      INFO(k);
      REQUIRE(h[k] == Approx(expect[k]).margin(1.0e-6));
   }
}
}

TEST_CASE("Colvar-geom-keys", "[ff][colvar][L1]")
{
   // the refusals of ANGLE and TORSION, and the walls of a torsion through 180
   // degrees wrapped and kept in radians on the device
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fxy("", kXyz, kTor4);
   const char* argv[] = {"dummy", kXyz};
   auto refused = [&](const std::string& extra, const char* message) {
      INFO(extra);
      // the CV lines are read only with a RESTRAIN-CV line
      const std::string on = (extra.find("restrain-cv") == std::string::npos ? "restrain-cv q 1.0 0.0 to 1.0\n" : "");
      TestFile fke("", kKey, tor4Key("lambda 0.5\n" + on + extra));
      TestSession session(2, argv);
      rc_flag = kRcPlain;
      REQUIRE_THROWS_WITH(session.init(), Catch::Matchers::ContainsSubstring(message));
   };
   refused("cv q angle a b\n", "ANGLE CV Q Takes Three Atom Sets");
   refused("cv q torsion a b c\n", "TORSION CV Q Takes Four Atom Sets");
   refused("cv q angle a a c\n", "ANGLE CV Q Needs Different Neighboring Atom Sets");
   refused("cv q angle a b a\n", "ANGLE CV Q Needs Different Atom Sets A and C");
   refused("cv q torsion a b c c\n", "TORSION CV Q Needs Different Neighboring Atom Sets");
   refused("cv q torsion a b c x\n", "Set X of CV Q Is Not Defined by CV-ATOMS");
   refused("cv q angle a b c\nrestrain-cv q 5.0 120.0 100.0 on\n", "The Walls of CV Q Need qlo Not Above qhi");
   // a torsion with A = C or B = D reads 0 everywhere
   refused("cv q torsion a b a d\n", "TORSION CV Q Needs Different Atom Sets A and C");
   refused("cv q torsion a b c b\n", "TORSION CV Q Needs Different Atom Sets B and D");
   refused("cv q torsion a b c a\n", "TORSION CV Q Needs Different Atom Sets A and D");
   // an angle has no value outside 0 to 180 degrees
   const char* range = "The Range of ANGLE CV Q Must Be within 0 and 180 Degrees";
   refused("cv q angle a b c\nrestrain-cv q 5.0 100.0 200.0 on\n", range);
   refused("cv q angle a b c\nrestrain-cv q 5.0 -10.0 30.0 on\n", range);
   refused("cv q angle a b c\nrestrain-cv q 5.0 120.0 to 190.0\n", range);
   // walls a whole turn apart would wrap onto one point
   const char* turn = "Walls of TORSION CV Q Must Be Less Than 360 Degrees Apart";
   refused("cv q torsion a b c d\nrestrain-cv q 5.0 -180.0 180.0 on\n", turn);
   refused("cv q torsion a b c d\nrestrain-cv q 5.0 0.0 360.0 on\n", turn);
   refused("cv q torsion a b c d\nrestrain-cv q 5.0 200.0 -200.0 on\n", turn);
   refused("cv q torsion a b c d\nrestrain-cv q 5.0 1.0e20 30.0 on\n", turn);

   // the couplings on the device, after the walls are wrapped
   auto accepted = [&](const std::string& lines, const std::vector<double>& expect) {
      INFO(lines);
      TestFile fke("", kKey, tor4Key("lambda 0.5\ncv q torsion a b c d\ncv p angle a b c\n" + lines));
      TestSession session(2, argv);
      rc_flag = kRcPlain;
      session.init();
      REQUIRE(colvar.ncv == 2);
      REQUIRE(colvar.nmore == 2);
      requireCoupleRows(expect);
      session.end();
   };
   // q: K, 150 and -150 degrees, FLAT; p: K, 90 degrees and 30 more, moving
   const std::vector<double> e1 = {2.0, 150 * kDeg, -150 * kDeg, 1, 0, 1, 3.0, 90 * kDeg, 30 * kDeg, 0, 0, 0};
   accepted("restrain-cv q 2.0 150.0 210.0 on\nrestrain-cv p 3.0 90.0 to 120.0\n", e1);
   // walls a turn out, and -180, are put in (-180, 180]
   accepted("restrain-cv q 2.0 510.0 570.0 on\nrestrain-cv p 3.0 90.0 to 120.0\n", e1);
   const std::vector<double> e2 = {2.0, 180 * kDeg, -170 * kDeg, -1, 1, -1, 3.0, 90 * kDeg, 30 * kDeg, 0, 0, 0};
   accepted("restrain-cv q 2.0 -180.0 -170.0 off\nrestrain-cv p 3.0 90.0 to 120.0\n", e2);
   // a harmonic torsion, as in a Boresch restraint, and angle walls at 0 and 180
   const std::vector<double> e4 = {2.0, -60 * kDeg, -60 * kDeg, 1, 0, 1, 3.0, 0.0, 180 * kDeg, 1, 0, 1};
   accepted("restrain-cv q 2.0 -60.0 -60.0 on\nrestrain-cv p 3.0 0.0 180.0 on\n", e4);
   // a huge wall wraps in one step (stepping by 360 never ended)
   const double big = std::remainder(1.0e20, 360.0);
   const std::vector<double> e3 = {2.0, big * kDeg, big * kDeg, 1, 0, 1, 3.0, 90 * kDeg, 30 * kDeg, 0, 0, 0};
   accepted("restrain-cv q 2.0 1.0e20 1.0e20 on\nrestrain-cv p 3.0 90.0 to 120.0\n", e3);
}

TEST_CASE("Colvar-geom-restrain", "[ff][colvar][L1]")
{
   // alanine dipeptide in the gas phase: torsions and an angle of single atoms
   // restrained by RESTRAIN-TORSION and RESTRAIN-ANGLE, by RESTRAIN-CV ON at
   // lambda 1, and by fixed RESTRAIN-CV lines with no lambda, with the same
   // force constants and walls, give the same energy, gradient and virial;
   // psi (158.7) is held by an arc through 180, and omega (179.2) is nearer
   // its lower wall around the circle
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_350df099/amber99sb.prm");
   TestFile fxy(TINKER9_DIRSTR "/test/file/ala/ala.xyz", kXyz);
   const char* argv[] = {"dummy", kXyz};
   struct Result
   {
      double e;
      std::vector<double> g;
      double v[9];
   };
   auto run = [&](const std::string& keys) {
      TestFile fke("", kKey, "parameters amber99sb\n" + keys);
      TestSession session(2, argv);
      rc_flag = kRcPlain;
      session.init();
      energy(calc::v1);
      Result r;
      r.e = esum;
      copyGradientFlat(calc::grad, r.g);
      for (int k = 0; k < 9; ++k)
         r.v[k] = vir[k];
      session.end();
      return r;
   };
   const auto a = run("restrainterm only\n"
                      "restrain-torsion 2 7 8 9 2.0 -120.0 -60.0\n"
                      "restrain-torsion 7 8 9 17 1.5 170.0 -120.0\n"
                      "restrain-torsion 8 9 17 18 1.0 -150.0 -100.0\n"
                      "restrain-angle 7 8 9 20.0 95.0 105.0\n");
   const std::string cvs = "cv-atoms a2 2\ncv-atoms a7 7\ncv-atoms a8 8\ncv-atoms a9 9\ncv-atoms a17 17\n"
                           "cv-atoms a18 18\ncv phi torsion a2 a7 a8 a9\ncv psi torsion a7 a8 a9 a17\n"
                           "cv omg torsion a8 a9 a17 a18\ncv nca angle a7 a8 a9\n";
   const auto b = run("cvterm only\nlambda 1.0\n" + cvs +
                      "restrain-cv phi 2.0 -120.0 -60.0 on\nrestrain-cv psi 1.5 170.0 -120.0 on\n"
                      "restrain-cv omg 1.0 -150.0 -100.0 on\nrestrain-cv nca 20.0 95.0 105.0 on\n");
   // the fixed form, with no LAMBDA keyword at all
   const auto c = run("cvterm only\n" + cvs +
                      "restrain-cv phi 2.0 -120.0 -60.0\nrestrain-cv psi 1.5 170.0 -120.0\n"
                      "restrain-cv omg 1.0 -150.0 -100.0\nrestrain-cv nca 20.0 95.0 105.0\n");
   // phi 26.4, psi 11.3, omega 30.8 and the angle 6.1 degrees past a wall
   const double e = 2.0 * std::pow(26.404 * kDeg, 2) + 1.5 * std::pow(11.252 * kDeg, 2) +
      1.0 * std::pow(30.773 * kDeg, 2) + 20.0 * std::pow(6.135 * kDeg, 2);
   REQUIRE(a.e == Approx(e).epsilon(1.0e-3));
   auto same = [](const Result& x, const Result& y) {
      REQUIRE(x.e == Approx(y.e).epsilon(1.0e-5));
      testRequireNear(x.g, y.g, 1.0e-5);
      for (int k = 0; k < 9; ++k) {
         INFO(k);
         REQUIRE(x.v[k] == Approx(y.v[k]).margin(1.0e-5));
      }
   };
   same(b, a);
   same(c, a);

   // harmonic: one value for each, as RESTRAIN-TORSION and RESTRAIN-ANGLE
   // with both walls at it
   const auto h = run("restrainterm only\n"
                      "restrain-torsion 2 7 8 9 2.0 -100.0 -100.0\n"
                      "restrain-torsion 7 8 9 17 1.5 -170.0 -170.0\n"
                      "restrain-angle 7 8 9 20.0 100.0 100.0\n");
   const auto hc = run("cvterm only\n" + cvs +
                       "restrain-cv phi 2.0 -100.0\nrestrain-cv psi 1.5 -170.0\nrestrain-cv nca 20.0 100.0\n");
   REQUIRE(h.e > 0.1);
   same(hc, h);
}

TEST_CASE("Colvar-geom-gradvir", "[ff][colvar][L2]")
{
   // testgrad and testvir at lambda 0.5 for torsions and angles of set centers
   // across the box edge, FLAT and moving, against their analytic values
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fke("", kKey, w3GeomKey(kMap));
   const char* argv[] = {"dummy", kXyz};
   {
      TestSession session(2, argv);
      FdTestOptions opts;
      opts.eps = 5.0e-3;
      rc_flag = testgradFlags(opts);
      session.init();
      const auto r = testgradEvaluate(opts);
      double e = 0;
      std::vector<double> g(3 * n, 0.0);
      for (int k = 0; k < kW3N; ++k) {
         const auto v = evalCv(colvarFind(kW3Names[k]));
         INFO(kW3Names[k] << " q " << v.q / kDeg);
         REQUIRE(wallGap(kW3Couples[k], v.q) > 0.05);
         const auto x = expectCouple(kW3Couples[k], v.q, 0.5);
         REQUIRE(x.e > 1.0e-3);
         e += x.e;
         const auto gk = slotGradient(colvarFind(kW3Names[k]), x.de);
         for (int j = 0; j < 3 * n; ++j)
            g[j] += gk[j];
      }
      REQUIRE(r.energy == Approx(e).margin(1.0e-4));
      testRequireNear(r.ganlyt, g, 1.0e-4);
      // the three torsions nearly cancel in dE/dq, so a wrong torsion gradient
      // shows here only at a tight margin
      testRequireNear(r.gnumer, r.ganlyt, 1.0e-3);
      session.end();
   }
   {
      TestSession session(2, argv);
      rc_flag = testvirFlags();
      session.init();
      const auto r = testvirEvaluate(0.02);
      REQUIRE(r.numer);
      double vir9[9] = {};
      for (int k = 0; k < kW3N; ++k) {
         const auto v = evalCv(colvarFind(kW3Names[k]));
         const auto x = expectCouple(kW3Couples[k], v.q, 0.5);
         for (int j = 0; j < 9; ++j)
            vir9[j] += x.de * v.w[j];
      }
      for (int k = 0; k < 9; ++k) {
         INFO(k);
         REQUIRE(r.vanlyt[k] == Approx(vir9[k]).margin(1.0e-3));
         REQUIRE(r.vnumer[k] == Approx(r.vanlyt[k]).margin(2.0e-2));
      }
      session.end();
   }
}

TEST_CASE("Colvar-geom-degenerate", "[ff][colvar][L1]")
{
   // collinear centers: the angle is 180 degrees with a zero gradient, and the
   // torsion through them stays finite and keeps the gradient of its far side
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fxy("", kXyz,
      "     4  Line\n"
      "     1  Na+   -1.000000    0.000000    0.000000     7\n"
      "     2  Cl-    0.000000    0.000000    0.000000    15\n"
      "     3  Na+    1.500000    0.000000    0.000000     7\n"
      "     4  Cl-    2.000000    1.000000    0.000000    15\n");
   TestFile fke("", kKey,
      tor4Key("lambda 1.0\ncv p angle a b c\ncv q torsion a b c d\nrestrain-cv p 5.0 90.0 120.0 on\n"
              "restrain-cv q 2.0 30.0 60.0 on\n"));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kRcPlain;
   session.init();
   energy(calc::v1);
   const auto p = evalCv(0), q = evalCv(1);
   REQUIRE(p.q == Approx(M_PI).margin(1.0e-6));
   for (double gs : p.grad)
      REQUIRE(gs == 0);
   // A, B and C collinear: the torsion reads 0, A has no gradient, and D,
   // on the other side, still has one
   REQUIRE(q.q == Approx(0).margin(1.0e-6));
   for (double gs : q.grad)
      REQUIRE(std::isfinite(gs));
   for (int j = 0; j < 3; ++j)
      REQUIRE(q.grad[j] == 0);
   REQUIRE(std::fabs(q.grad[9]) + std::fabs(q.grad[10]) + std::fabs(q.grad[11]) > 0.1);
   energy(calc::v1);
   REQUIRE(std::isfinite(esum));
   const double ep = 5.0 * std::pow(60 * kDeg, 2), eq = expectCouple(degCouple(2.0, 30, 60, 1, true), q.q, 1).e;
   REQUIRE(esum == Approx(ep + eq).epsilon(1.0e-5));
   std::vector<double> g;
   copyGradientFlat(calc::grad, g);
   for (double gs : g)
      REQUIRE(std::isfinite(gs));
   session.end();
}

// Lambda derivatives need the CUDA platform (dlmdaData2).
#if TINKER_GPULANG_CUDA
TEST_CASE("Colvar-geom-wrap", "[ff][colvar][L1]")
{
   // a torsion of -175 degrees: a FLAT pair of walls reached around the
   // circle, an arc through 180 switched off, and a moving center from 150
   // to 210 degrees, with a FLAT and a moving angle; the energy, gradient,
   // virial and lambda derivatives at three lambdas against their analytic
   // values
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fxy("", kXyz, kTor4);
   const char* names[5] = {"t1", "t2", "tm", "af", "am"};
   const Couple cp[5] = {degCouple(4.0, 100, 160, 1, true), degCouple(2.0, 170, -178, -1, true),
      degCouple(1.5, 150, 210, 0, true), degCouple(2.5, 125, 135, 1, false), degCouple(3.0, 100, 140, 0, false)};
   std::string k = "lambda 0.3\nlambda-deriv2\ncv t1 torsion a b c d\ncv t2 torsion a b c d\ncv tm torsion a b c d\n"
                   "cv af angle a b c\ncv am angle a b c\n" + kMap;
   for (int i = 0; i < 5; ++i)
      k += geomLine(names[i], cp[i]);
   TestFile fke("", kKey, tor4Key(k));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();
   REQUIRE(colvar.ncv == 5);

   const double eps = 1.0e-4;
   for (double l : {0.3, 0.0, 1.0}) {
      INFO(l);
      lambda = l;
      energy(calc::v1);
      CoupleExpect x = {};
      std::vector<double> ge(3 * n, 0.0), fe(3 * n, 0.0);
      double v9[9] = {}, dv9[9] = {};
      for (int i = 0; i < 5; ++i) {
         ColvarValue v;
         colvarCopyOut(i, v);
         REQUIRE(v.q == Approx(i < 3 ? -175 * kDeg : 116.565 * kDeg).margin(1.0e-4));
         const auto y = expectCouple(cp[i], v.q, l);
         x.e += y.e, x.dedl += y.dedl, x.d2edl2 += y.d2edl2;
         const auto gi = slotGradient(i, y.de), fi = slotGradient(i, y.fdl);
         for (int j = 0; j < 3 * n; ++j)
            ge[j] += gi[j], fe[j] += fi[j];
         for (int j = 0; j < 9; ++j)
            v9[j] += y.de * v.w[j], dv9[j] += y.fdl * v.w[j];
      }
      REQUIRE(x.e > 0.1);
      COMPARE_REALS(esum, x.e, eps);
      COMPARE_REALS(energy_eg, x.e, eps);
      COMPARE_REALS(dedl, x.dedl, eps);
      COMPARE_REALS(decvdl, x.dedl, eps);
      COMPARE_REALS(d2edl2, x.d2edl2, eps);
      std::vector<double> g, f;
      copyGradientFlat(calc::grad, g);
      copyGradientFlat(calc::grad, f, dfdlx, dfdly, dfdlz);
      testRequireNear(g, ge, eps);
      testRequireNear(f, fe, eps);
      for (int j = 0; j < 9; ++j) {
         INFO(j);
         REQUIRE(vir[j] == Approx(v9[j]).margin(eps));
         REQUIRE(dvirdl[j] == Approx(dv9[j]).margin(eps));
      }
   }
   lambda = 0.3;
   session.end();
}

TEST_CASE("Colvar-geom-fd", "[ff][colvar][L2]")
{
   // testlmda for the torsions and angles of kW3Geom against their analytic
   // lambda derivatives
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fke("", kKey, w3GeomKey("lambda-deriv2\n" + kMap));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   FdTestOptions opts;
   opts.eps = 0.05;
   rc_flag = testlmdaFlags(opts);
   session.init();

   const auto r = testlmdaEvaluate(opts);
   double dl = 0, d2l = 0, vdl[9] = {};
   std::vector<double> fe(3 * n, 0.0);
   for (int k = 0; k < kW3N; ++k) {
      const auto v = evalCv(colvarFind(kW3Names[k]));
      const auto x = expectCouple(kW3Couples[k], v.q, 0.5);
      dl += x.dedl, d2l += x.d2edl2;
      const auto fk = slotGradient(colvarFind(kW3Names[k]), x.fdl);
      for (int j = 0; j < 3 * n; ++j)
         fe[j] += fk[j];
      for (int j = 0; j < 9; ++j)
         vdl[j] += x.fdl * v.w[j];
   }
   REQUIRE(std::fabs(dl) > 0.1);
   COMPARE_REALS(r.dedl[0], dl, 1.0e-3);
   COMPARE_REALS(r.ndedl[0], dl, 1.0e-3);
   COMPARE_REALS(r.d2edl2[0], d2l, 1.0e-3);
   COMPARE_REALS(r.nd2edl2[0], d2l, 1.0e-2);
   testRequireNear(r.dfdl, fe, 1.0e-4);
   testRequireNear(r.ndfdl, r.dfdl, 1.0e-2);
   for (int k = 0; k < 9; ++k) {
      INFO(k);
      REQUIRE(r.dvirdl[k] == Approx(vdl[k]).margin(1.0e-3));
      REQUIRE(r.ndvirdl[k] == Approx(r.dvirdl[k]).margin(1.0e-2));
   }
   session.end();
}

TEST_CASE("Colvar-geom-versions", "[ff][colvar][L2]")
{
   // without analysis, a DBC, a distance, and the torsions and angles of
   // kW3Geom add into the shared buffers; every version agrees
   TestLmdaFlagReset lmdaReset;
   const Pos ref = makeRef(kBox, 0.7, 0.15);
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fre("", kRef1, xyzText(ref, kBox));
   const Couple dbc = {3.0, 0.0, 0.05, 1}, d1 = {2.0, 1.0, 6.0};
   TestFile fke("", kKey,
      w3GeomKey("lambda-deriv2\ncv-reference r1 " + std::string(kRef1) +
         "\ncv dbc rmsd w1 r1 fit w23\ncv d1 distance w1 w23\n" + flatLine("dbc", dbc) +
         "restrain-cv d1 2.0 1.0 to 6.0\n" +
         kMap));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kRcPlain;
   session.init();
   testRequireSharedLmdaBuffers();

   std::vector<std::pair<int, Couple>> all;
   for (int k = 0; k < kW3N; ++k)
      all.push_back({colvarFind(kW3Names[k]), kW3Couples[k]});
   all.push_back({colvarFind("dbc"), dbc});
   all.push_back({colvarFind("d1"), d1});
   double e = 0, dl = 0, d2l = 0, vir9[9] = {};
   std::vector<double> ge(3 * n, 0.0), fe(3 * n, 0.0);
   for (const auto& p : all) {
      const auto v = evalCv(p.first);
      const auto x = expectCouple(p.second, v.q, 0.5);
      e += x.e, dl += x.dedl, d2l += x.d2edl2;
      const auto gk = slotGradient(p.first, x.de), fk = slotGradient(p.first, x.fdl);
      for (int j = 0; j < 3 * n; ++j)
         ge[j] += gk[j], fe[j] += fk[j];
      for (int j = 0; j < 9; ++j)
         vir9[j] += x.de * v.w[j];
   }
   const double eps = 1.0e-4;
   for (int vers : {calc::v0, calc::v1, calc::v4, calc::v5, calc::v6}) {
      INFO(vers);
      energy(vers);
      if (vers & calc::energy)
         COMPARE_REALS(esum, e, eps);
      if (vers & calc::grad) {
         std::vector<double> g;
         copyGradientFlat(calc::grad, g);
         testRequireNear(g, ge, eps);
      }
      if (vers & calc::virial)
         for (int k = 0; k < 9; ++k)
            REQUIRE(vir[k] == Approx(vir9[k]).margin(eps));
      if (vers == calc::v1) {
         COMPARE_REALS(dedl, dl, eps);
         COMPARE_REALS(d2edl2, d2l, eps);
         std::vector<double> f;
         copyGradientFlat(calc::grad, f, dfdlx, dfdly, dfdlz);
         testRequireNear(f, fe, eps);
      }
   }
   session.end();
}
#endif

//====================================================================//
// moving flat-bottom restraints (FLAT ... TO)

namespace {
// the waters of kW3Geom and a distance, each held by a window moving at full
// strength; at lambda 0.5 every CV is past a wall (the torsion at -90.5 and the
// angle at 148.6 degrees): tf past the upper wall of a window sliding through
// 180, tw past the lower wall of one sliding through 0, tm below a window
// sliding down, af above a growing window, am below a shrinking one, and d1
// below a window whose lower wall moves in
const char* kMoveNames[6] = {"tf", "tw", "tm", "af", "am", "d1"};
const Couple kMoveCouples[6] = {moveCouple(2.0, 30, 150, 210, 330, true, kDeg),
   moveCouple(1.0, 30, 150, -150, -30, true, kDeg), moveCouple(0.5, 0, 20, -100, -80, true, kDeg),
   moveCouple(3.0, 100, 120, 120, 140, false, kDeg), moveCouple(2.0, 150, 170, 170, 175, false, kDeg),
   moveCouple(4.0, 7.0, 8.0, 6.0, 9.0)};

std::string moveKey(const std::string& extra)
{
   std::string k = std::string(kW3Geom) + "cv d1 distance w1 w23\n";
   for (int i = 0; i < 5; ++i)
      k += geomLine(kMoveNames[i], kMoveCouples[i]);
   k += flatLine(kMoveNames[5], kMoveCouples[5]);
   return rmsdKey(k + extra);
}
}

TEST_CASE("Colvar-move-keys", "[ff][colvar][L1]")
{
   // the refusals of a moving flat bottom (qlo qhi TO qlo1 qhi1), and its rows
   // on the device: the walls kept as written (not wrapped), in radians, with
   // the moves of qlo and qhi
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fxy("", kXyz, kTor4);
   const char* argv[] = {"dummy", kXyz};
   auto refused = [&](const std::string& extra, const char* message) {
      INFO(extra);
      TestFile fke("", kKey, tor4Key("lambda 0.5\ncv q torsion a b c d\ncv p angle a b c\n" + extra));
      TestSession session(2, argv);
      rc_flag = kRcPlain;
      REQUIRE_THROWS_WITH(session.init(), Catch::Matchers::ContainsSubstring(message));
   };
   const char* count = "Give the CV, the Force Constant, and q0, or qlo and qhi, Then ON, OFF, or TO";
   const char* final = "Cannot Read the Final Range of CV Q";
   refused("restrain-cv q 5.0 30.0 150.0 to 210.0\n", final);
   refused("restrain-cv q 5.0 30.0 150.0 to\n", final);
   refused("restrain-cv q 5.0 30.0 150.0 into 210.0 330.0\n", "Cannot Read INTO After the Range of CV Q");
   refused("restrain-cv q 5.0 30.0 150.0 to 210.0 330.0 off\n", count);
   refused("restrain-cv q 5.0 30.0 150.0 off to 210.0 330.0\n", count);
   refused("restrain-cv q 5.0 30.0 150.0 to 210.0 x\n", "Cannot Read the Final Range of CV Q");
   refused("restrain-cv q 5.0 30.0 150.0 to 210.0 inf\n", "Range of CV Q Must Be Finite");
   refused("restrain-cv q 0.0 30.0 150.0 to 210.0 330.0\n", "The Force Constant of CV Q Must Be Positive");
   // walls as written: qlo above qhi is refused at either end, even for a
   // torsion, whose switched form would read it as the arc through 180
   const char* order = "The Walls of CV Q Need qlo Not Above qhi";
   refused("restrain-cv q 5.0 30.0 150.0 to 330.0 210.0\n", order);
   refused("restrain-cv q 5.0 150.0 -150.0 to 210.0 330.0\n", order);
   refused("restrain-cv p 5.0 120.0 100.0 to 120.0 140.0\n", "The Walls of CV P Need qlo Not Above qhi");
   const char* turn = "Walls of TORSION CV Q Must Be Less Than 360 Degrees Apart";
   refused("restrain-cv q 5.0 0.0 360.0 to 10.0 20.0\n", turn);
   refused("restrain-cv q 5.0 0.0 10.0 to -180.0 180.0\n", turn);
   const char* range = "The Range of ANGLE CV P Must Be within 0 and 180 Degrees";
   refused("restrain-cv p 5.0 100.0 120.0 to 170.0 190.0\n", range);
   refused("restrain-cv p 5.0 -5.0 120.0 to 100.0 120.0\n", range);

   auto accepted = [&](const std::string& lines, const std::vector<double>& expect) {
      INFO(lines);
      TestFile fke("", kKey, tor4Key("lambda 0.5\ncv q torsion a b c d\ncv p angle a b c\n" + lines));
      TestSession session(2, argv);
      rc_flag = kRcPlain;
      session.init();
      REQUIRE(colvar.ncv == 2);
      requireCoupleRows(expect);
      session.end();
   };
   // a torsion window sliding through 180, and an angle window growing
   accepted("restrain-cv q 50.0 30.0 150.0 to 210.0 330.0\nrestrain-cv p 3.0 100.0 120.0 to 90.0 150.0\n",
      {50.0, 30 * kDeg, 150 * kDeg, kWindow, 180 * kDeg, 180 * kDeg, //
         3.0, 100 * kDeg, 120 * kDeg, kWindow, -10 * kDeg, 30 * kDeg});
   // torsion walls past a turn move back by whole turns together, keeping the
   // path; the same window at both ends is a fixed flat bottom, with no moves
   accepted("restrain-cv q 2.0 510.0 570.0 to 600.0 660.0\nrestrain-cv p 1.0 30.0 40.0 to 30.0 40.0\n",
      {2.0, 150 * kDeg, 210 * kDeg, kWindow, 90 * kDeg, 90 * kDeg, 1.0, 30 * kDeg, 40 * kDeg, kWindow, 0, 0});
   // huge walls, and a moving center of a torsion, as well
   const double big = std::remainder(1.0e20, 360.0);
   accepted("restrain-cv q 2.0 1.0e20 1.0e20 to 1.0e20 1.0e20\nrestrain-cv p 1.0 30.0 to 40.0\n",
      {2.0, big * kDeg, big * kDeg, kWindow, 0, 0, 1.0, 30 * kDeg, 10 * kDeg, 0, 0, 0});
   accepted("restrain-cv q 2.0 7230.0 to 7290.0\nrestrain-cv p 1.0 30.0 to 40.0\n",
      {2.0, 30 * kDeg, 60 * kDeg, 0, 0, 0, 1.0, 30 * kDeg, 10 * kDeg, 0, 0, 0});
   // walls that meet at both ends: a moving point
   accepted("restrain-cv q 2.0 -60.0 -60.0 to 60.0 60.0\nrestrain-cv p 1.0 30.0 to 40.0\n",
      {2.0, -60 * kDeg, -60 * kDeg, kWindow, 120 * kDeg, 120 * kDeg, 1.0, 30 * kDeg, 10 * kDeg, 0, 0, 0});
}

TEST_CASE("Colvar-move-gradvir", "[ff][colvar][L2]")
{
   // testgrad and testvir at lambda 0.5 for the moving windows of moveKey
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fke("", kKey, moveKey(kMap));
   const char* argv[] = {"dummy", kXyz};
   {
      TestSession session(2, argv);
      FdTestOptions opts;
      opts.eps = 5.0e-3;
      rc_flag = testgradFlags(opts);
      session.init();
      const auto r = testgradEvaluate(opts);
      double e = 0;
      std::vector<double> g(3 * n, 0.0);
      for (int k = 0; k < 6; ++k) {
         const auto v = evalCv(colvarFind(kMoveNames[k]));
         INFO(kMoveNames[k] << " q " << v.q);
         REQUIRE(wallGap(kMoveCouples[k], v.q) > 0.05);
         const auto x = expectCouple(kMoveCouples[k], v.q, 0.5);
         REQUIRE(x.e > 1.0e-3);
         e += x.e;
         const auto gk = slotGradient(colvarFind(kMoveNames[k]), x.de);
         for (int j = 0; j < 3 * n; ++j)
            g[j] += gk[j];
      }
      REQUIRE(r.energy == Approx(e).margin(1.0e-4));
      testRequireNear(r.ganlyt, g, 1.0e-4);
      testRequireNear(r.gnumer, r.ganlyt, 1.0e-3);
      session.end();
   }
   {
      TestSession session(2, argv);
      rc_flag = testvirFlags();
      session.init();
      const auto r = testvirEvaluate(0.02);
      REQUIRE(r.numer);
      double vir9[9] = {};
      for (int k = 0; k < 6; ++k) {
         const auto v = evalCv(colvarFind(kMoveNames[k]));
         const auto x = expectCouple(kMoveCouples[k], v.q, 0.5);
         for (int j = 0; j < 9; ++j)
            vir9[j] += x.de * v.w[j];
      }
      for (int k = 0; k < 9; ++k) {
         INFO(k);
         REQUIRE(r.vanlyt[k] == Approx(vir9[k]).margin(1.0e-3));
         REQUIRE(r.vnumer[k] == Approx(r.vanlyt[k]).margin(2.0e-2));
      }
      session.end();
   }
}

// Lambda derivatives need the CUDA platform (dlmdaData2).
#if TINKER_GPULANG_CUDA
TEST_CASE("Colvar-move-analytic", "[ff][colvar][L1]")
{
   // NaCl at r = 2.2 with three distance CVs: a window sliding down past r
   // (below its lower wall at lambda 0, around r at 0.3, r above its upper
   // wall at 1), a window growing up to r (upper wall only), and a window
   // closing in on r from below; the energy, gradient, virial and lambda
   // derivatives at three lambdas against their analytic values
   TestLmdaFlagReset lmdaReset;
   const Couple cp[3] = {moveCouple(10.0, 2.5, 3.0, 1.0, 1.5), moveCouple(6.0, 0.0, 1.5, 0.0, 2.6),
      moveCouple(4.0, 1.8, 2.6, 2.3, 2.4)};
   // the reference itself at hand-worked points: 0.3 below the sliding window
   // at lambda 0 (its lower wall moving by -1.5), 0.7 above it at 1
   const auto s0 = expectCouple(cp[0], 2.2, 0), s1 = expectCouple(cp[0], 2.2, 1);
   REQUIRE(s0.e == Approx(10.0 * 0.09).epsilon(1.0e-12));
   REQUIRE(s0.dedl == Approx(-2 * 10.0 * (-0.3) * (-1.5)).epsilon(1.0e-12));
   REQUIRE(s0.d2edl2 == Approx(2 * 10.0 * 1.5 * 1.5).epsilon(1.0e-12));
   REQUIRE(s1.e == Approx(10.0 * 0.49).epsilon(1.0e-12));
   REQUIRE(s1.dedl == Approx(-2 * 10.0 * 0.7 * (-1.5)).epsilon(1.0e-12));
   REQUIRE(expectCouple(cp[0], 2.2, 0.3).e == 0);

   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fxy(TINKER9_DIRSTR "/test/file/nacl/nacl1.xyz", kXyz);
   TestFile fke("", kKey,
      naclKey("cv rlo distance na cl\ncv rhi distance na cl\nlambda 0.3\nlambda-deriv2\n" + flatLine("r", cp[0]) +
         flatLine("rlo", cp[1]) + flatLine("rhi", cp[2]) + kMap));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();
   REQUIRE(colvar.ncv == 3);

   const double eps = 1.0e-4;
   for (double l : {0.3, 0.0, 1.0}) {
      INFO(l);
      lambda = l;
      energy(calc::v1);
      CoupleExpect x = {};
      for (const auto& c : cp) {
         const auto y = expectCouple(c, 2.2, l);
         x.e += y.e, x.de += y.de, x.dedl += y.dedl, x.d2edl2 += y.d2edl2, x.fdl += y.fdl;
      }
      REQUIRE(x.e > 0.1);
      COMPARE_REALS(esum, x.e, eps);
      COMPARE_REALS(energy_eg, x.e, eps);
      COMPARE_REALS(dedl, x.dedl, eps);
      COMPARE_REALS(decvdl, x.dedl, eps);
      COMPARE_REALS(d2edl2, x.d2edl2, eps);
      COMPARE_REALS(d2ecvdl2, x.d2edl2, eps);
      std::vector<double> g, f;
      copyGradientFlat(calc::grad, g);
      copyGradientFlat(calc::grad, f, dfdlx, dfdly, dfdlz);
      testRequireNear(g, {-x.de, 0, 0, x.de, 0, 0}, eps);
      testRequireNear(f, {-x.fdl, 0, 0, x.fdl, 0, 0}, eps);
      for (int k = 0; k < 9; ++k) {
         INFO(k);
         REQUIRE(vir[k] == Approx(k == 0 ? x.de * 2.2 : 0.0).margin(eps));
         REQUIRE(dvirdl[k] == Approx(k == 0 ? x.fdl * 2.2 : 0.0).margin(eps));
      }
   }
   lambda = 0.3;
   session.end();
}

TEST_CASE("Colvar-move-harmonic", "[ff][colvar][L1]")
{
   // walls that meet at both ends are the moving center: NaCl from 2.0 to 4.0
   // and the torsion of kTor4 (-175) from 150 to 210 degrees, through 180, each
   // as a moving center and as FLAT ... TO, give the same energy, gradient,
   // virial and lambda derivatives at three lambdas; so do NaCl centers put
   // exactly on the distance at lambda 0, where the window has no side
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   const char* argv[] = {"dummy", kXyz};
   struct Result
   {
      double e, dl, d2l, v[9], dv[9];
      std::vector<double> g, f;
   };
   auto run = [&](const std::string& key) {
      INFO(key);
      TestFile fke("", kKey, key);
      TestSession session(2, argv);
      rc_flag = kUsage;
      session.init();
      std::vector<Result> out;
      for (double l : {0.3, 0.0, 1.0}) {
         lambda = l;
         energy(calc::v1);
         Result r;
         r.e = esum, r.dl = dedl, r.d2l = d2edl2;
         for (int k = 0; k < 9; ++k)
            r.v[k] = vir[k], r.dv[k] = dvirdl[k];
         copyGradientFlat(calc::grad, r.g);
         copyGradientFlat(calc::grad, r.f, dfdlx, dfdly, dfdlz);
         out.push_back(r);
      }
      lambda = 0.3;
      session.end();
      return out;
   };
   auto same = [](const std::vector<Result>& a, const std::vector<Result>& b) {
      const double eps = 1.0e-5;
      for (size_t i = 0; i < a.size(); ++i) {
         INFO(i);
         REQUIRE(std::fabs(a[i].dl) + std::fabs(a[i].d2l) > 0.1);
         COMPARE_REALS(b[i].e, a[i].e, eps);
         COMPARE_REALS(b[i].dl, a[i].dl, eps);
         COMPARE_REALS(b[i].d2l, a[i].d2l, eps);
         testRequireNear(b[i].g, a[i].g, eps);
         testRequireNear(b[i].f, a[i].f, eps);
         for (int k = 0; k < 9; ++k) {
            INFO(k);
            REQUIRE(b[i].v[k] == Approx(a[i].v[k]).margin(eps));
            REQUIRE(b[i].dv[k] == Approx(a[i].dv[k]).margin(eps));
         }
      }
   };
   {
      TestFile fxy(TINKER9_DIRSTR "/test/file/nacl/nacl1.xyz", kXyz);
      const std::string base = "lambda 0.3\nlambda-deriv2\n" + kMap;
      same(run(naclKey(base + "restrain-cv r 10.0 2.0 to 4.0\n")),
         run(naclKey(base + "restrain-cv r 10.0 2.0 2.0 to 4.0 4.0\n")));
   }
   {
      TestFile fxy("", kXyz, kTor4);
      const std::string base = "lambda 0.3\nlambda-deriv2\ncv t torsion a b c d\n" + kMap;
      same(run(tor4Key(base + "restrain-cv t 1.5 150.0 to 210.0\n")),
         run(tor4Key(base + "restrain-cv t 1.5 150.0 150.0 to 210.0 210.0\n")));
   }
   {
      // the distance as read, written back exactly, is the point at lambda 0
      TestFile fxy(TINKER9_DIRSTR "/test/file/nacl/nacl1.xyz", kXyz);
      const std::string base = "lambda 0.3\nlambda-deriv2\n" + kMap;
      double q0;
      {
         TestFile fke("", kKey, naclKey(base + "restrain-cv r 10.0 2.0 to 4.0\n"));
         TestSession session(2, argv);
         rc_flag = kUsage;
         session.init();
         q0 = evalCv(0).q;
         session.end();
      }
      char line[2][160];
      std::snprintf(line[0], sizeof(line[0]), "restrain-cv r 10.0 %.17g to %.17g\n", q0, q0 + 2);
      std::snprintf(line[1], sizeof(line[1]), "restrain-cv r 10.0 %.17g %.17g to %.17g %.17g\n", q0, q0, q0 + 2,
         q0 + 2);
      const auto a = run(naclKey(base + line[0])), b = run(naclKey(base + line[1]));
      // on the point: no dE/dL, but d2E/dL2 = 2K (dq0)^2 and a d(dE/dL)/dq
      REQUIRE(a[1].dl == 0);
      REQUIRE(a[1].d2l == Approx(2 * 10.0 * 2 * 2).epsilon(1.0e-5));
      same(a, b);
   }
}

TEST_CASE("Colvar-move-wrap", "[ff][colvar][L1]")
{
   // the torsion of kTor4 (-175) under windows 120 degrees wide sliding through
   // 180 (as in a host ethyl turned from in to out), through 0, and through
   // 180 written a turn up; and the angle (116.565) under a window moving up;
   // the energy, gradient, virial and lambda derivatives at three lambdas
   // against their analytic values
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fxy("", kXyz, kTor4);
   const char* names[4] = {"ta", "tb", "tc", "am"};
   const Couple cp[4] = {moveCouple(4.0, 30, 150, 210, 330, true, kDeg), moveCouple(2.0, 30, 150, -150, -30, true, kDeg),
      moveCouple(1.5, 390, 510, 570, 690, true, kDeg), moveCouple(3.0, 100, 110, 130, 160, false, kDeg)};
   // the reference itself: at lambda 0 the torsion is 35 degrees past the
   // upper wall of [30, 150]; at 1, 25 below the lower wall of [210, 330]
   const double q = -175 * kDeg;
   REQUIRE(expectCouple(cp[0], q, 0).e == Approx(4.0 * std::pow(35 * kDeg, 2)).epsilon(1.0e-10));
   REQUIRE(expectCouple(cp[0], q, 1).e == Approx(4.0 * std::pow(25 * kDeg, 2)).epsilon(1.0e-10));
   REQUIRE(expectCouple(cp[0], q, 1).dedl == Approx(-2 * 4.0 * (-25 * kDeg) * M_PI).epsilon(1.0e-10));
   REQUIRE(expectCouple(cp[0], q, 0.3).e == 0);
   // through 0: at lambda 0.3 the window is [-24, 96], 89 below -175 around
   // the circle; at 1 it is [-150, -30], 25 below its lower wall
   REQUIRE(expectCouple(cp[1], q, 0.3).e == Approx(2.0 * std::pow(89 * kDeg, 2)).epsilon(1.0e-10));
   REQUIRE(expectCouple(cp[1], q, 1).e == Approx(2.0 * std::pow(25 * kDeg, 2)).epsilon(1.0e-10));

   std::string k = "lambda 0.3\nlambda-deriv2\ncv ta torsion a b c d\ncv tb torsion a b c d\ncv tc torsion a b c d\n"
                   "cv am angle a b c\n" + kMap;
   for (int i = 0; i < 4; ++i)
      k += geomLine(names[i], cp[i]);
   TestFile fke("", kKey, tor4Key(k));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();
   REQUIRE(colvar.ncv == 4);

   const double eps = 1.0e-4;
   for (double l : {0.3, 0.0, 1.0}) {
      INFO(l);
      lambda = l;
      energy(calc::v1);
      CoupleExpect x = {};
      std::vector<double> ge(3 * n, 0.0), fe(3 * n, 0.0);
      double v9[9] = {}, dv9[9] = {};
      for (int i = 0; i < 4; ++i) {
         ColvarValue v;
         colvarCopyOut(i, v);
         REQUIRE(v.q == Approx(i < 3 ? q : 116.565 * kDeg).margin(1.0e-4));
         const auto y = expectCouple(cp[i], v.q, l);
         x.e += y.e, x.dedl += y.dedl, x.d2edl2 += y.d2edl2;
         const auto gi = slotGradient(i, y.de), fi = slotGradient(i, y.fdl);
         for (int j = 0; j < 3 * n; ++j)
            ge[j] += gi[j], fe[j] += fi[j];
         for (int j = 0; j < 9; ++j)
            v9[j] += y.de * v.w[j], dv9[j] += y.fdl * v.w[j];
      }
      REQUIRE(x.e > 0.1);
      COMPARE_REALS(esum, x.e, eps);
      COMPARE_REALS(energy_eg, x.e, eps);
      COMPARE_REALS(dedl, x.dedl, eps);
      COMPARE_REALS(decvdl, x.dedl, eps);
      COMPARE_REALS(d2edl2, x.d2edl2, eps);
      std::vector<double> g, f;
      copyGradientFlat(calc::grad, g);
      copyGradientFlat(calc::grad, f, dfdlx, dfdly, dfdlz);
      testRequireNear(g, ge, eps);
      testRequireNear(f, fe, eps);
      for (int j = 0; j < 9; ++j) {
         INFO(j);
         REQUIRE(vir[j] == Approx(v9[j]).margin(eps));
         REQUIRE(dvirdl[j] == Approx(dv9[j]).margin(eps));
      }
   }
   lambda = 0.3;
   session.end();
}

TEST_CASE("Colvar-move-fd", "[ff][colvar][L2]")
{
   // testlmda for the moving windows of moveKey against their analytic lambda
   // derivatives; the walls pressed on move, so d2E/dL2 is not zero
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fke("", kKey, moveKey("lambda-deriv2\n" + kMap));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   FdTestOptions opts;
   opts.eps = 0.05;
   rc_flag = testlmdaFlags(opts);
   session.init();

   const auto r = testlmdaEvaluate(opts);
   double dl = 0, d2l = 0, vdl[9] = {};
   std::vector<double> fe(3 * n, 0.0);
   for (int k = 0; k < 6; ++k) {
      const auto v = evalCv(colvarFind(kMoveNames[k]));
      INFO(kMoveNames[k] << " q " << v.q);
      // past the same wall over the whole numerical step
      for (double g : {0.5 - opts.eps, 0.5, 0.5 + opts.eps})
         REQUIRE(wallGap(kMoveCouples[k], v.q, g) > 0.02);
      const auto x = expectCouple(kMoveCouples[k], v.q, 0.5);
      REQUIRE(std::fabs(x.dedl) > 1.0e-3);
      dl += x.dedl, d2l += x.d2edl2;
      const auto fk = slotGradient(colvarFind(kMoveNames[k]), x.fdl);
      for (int j = 0; j < 3 * n; ++j)
         fe[j] += fk[j];
      for (int j = 0; j < 9; ++j)
         vdl[j] += x.fdl * v.w[j];
   }
   REQUIRE(std::fabs(dl) > 0.1);
   REQUIRE(std::fabs(d2l) > 0.1);
   COMPARE_REALS(r.dedl[0], dl, 1.0e-3);
   COMPARE_REALS(r.ndedl[0], dl, 1.0e-3);
   COMPARE_REALS(r.d2edl2[0], d2l, 1.0e-3);
   COMPARE_REALS(r.nd2edl2[0], d2l, 1.0e-2);
   testRequireNear(r.dfdl, fe, 1.0e-4);
   testRequireNear(r.ndfdl, r.dfdl, 1.0e-2);
   for (int k = 0; k < 9; ++k) {
      INFO(k);
      REQUIRE(r.dvirdl[k] == Approx(vdl[k]).margin(1.0e-3));
      REQUIRE(r.ndvirdl[k] == Approx(r.dvirdl[k]).margin(1.0e-2));
   }
   session.end();
}

TEST_CASE("Colvar-move-qnt", "[ff][colvar][L2]")
{
   // a QNT window: the chain rule through g' and g'' for two moving windows on
   // the same distance, past their upper walls (one growing, one sliding up)
   TestLmdaFlagReset lmdaReset;
   // the distance (4.98) is 0.34 and 0.50 past the upper walls at g = 0.141;
   // the float walls move E by ~1e-6 at each lambda, which a numerical d2E/dL2
   // divides by the step squared, so the step is 5e-3 (0.3% round-off, 0.07%
   // truncation) rather than 1e-3 (8% round-off)
   const Couple cp[2] = {moveCouple(5.0, 0.0, 4.5, 0.0, 5.5), moveCouple(3.0, 4.0, 4.4, 4.4, 5.0)};
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fke("", kKey,
      water3Key("cv d2 distance pair w3\nlambda 0.37\nlambda-deriv2\ncv-lmda-map qnt\ncv-lmda-range 0.2 0.8\n" +
         flatLine("d1", cp[0]) + flatLine("d2", cp[1])));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   FdTestOptions opts;
   opts.eps = 5.0e-3;
   rc_flag = testlmdaFlags(opts);
   session.init();

   const double w = 0.6, u = (0.37 - 0.2) / w;
   const double g = u * u * u * (10 - 15 * u + 6 * u * u);
   const double g1 = 30 * u * u * (1 - u) * (1 - u) / w;
   const double g2 = 60 * u * (1 - u) * (1 - 2 * u) / (w * w);
   const auto r = testlmdaEvaluate(opts);
   const auto v = evalCv(0);
   CoupleExpect x = {};
   for (int k = 0; k < 2; ++k) {
      REQUIRE(wallGap(cp[k], v.q, g) > 0.1); // past both upper walls
      const auto y = expectCoupleMap(cp[k], v.q, g, g1, g2);
      x.dedl += y.dedl, x.d2edl2 += y.d2edl2, x.fdl += y.fdl;
   }
   INFO("q " << v.q);
   // the g'' term is a sizable part of d2E/dL2 here
   REQUIRE(std::fabs(x.d2edl2 - (expectCoupleMap(cp[0], v.q, g, g1, 0).d2edl2 +
                                  expectCoupleMap(cp[1], v.q, g, g1, 0).d2edl2)) > 0.1 * std::fabs(x.d2edl2));
   REQUIRE(r.dedl[0] == Approx(x.dedl).epsilon(1.0e-4));
   REQUIRE(r.d2edl2[0] == Approx(x.d2edl2).epsilon(1.0e-4));
   REQUIRE(r.ndedl[0] == Approx(x.dedl).epsilon(1.0e-3));
   REQUIRE(r.nd2edl2[0] == Approx(x.d2edl2).epsilon(1.0e-2));
   // both CVs have the same slots, so the sum of their d(dE/dL)/dq
   testRequireNear(r.dfdl, slotGradient(0, x.fdl), 1.0e-3);
   testRequireNear(r.ndfdl, r.dfdl, 5.0e-2);
   for (int k = 0; k < 9; ++k) {
      INFO(k);
      REQUIRE(r.dvirdl[k] == Approx(x.fdl * v.w[k]).margin(1.0e-3));
      REQUIRE(r.ndvirdl[k] == Approx(r.dvirdl[k]).margin(5.0e-2));
   }
   session.end();
}

TEST_CASE("Colvar-move-versions", "[ff][colvar][L2]")
{
   // without analysis, the moving windows of moveKey add into the shared
   // buffers; every version agrees
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   TestFile fke("", kKey, moveKey("lambda-deriv2\n" + kMap));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kRcPlain;
   session.init();
   testRequireSharedLmdaBuffers();

   double e = 0, dl = 0, d2l = 0, vir9[9] = {};
   std::vector<double> ge(3 * n, 0.0), fe(3 * n, 0.0);
   for (int k = 0; k < 6; ++k) {
      const int i = colvarFind(kMoveNames[k]);
      const auto v = evalCv(i);
      const auto x = expectCouple(kMoveCouples[k], v.q, 0.5);
      e += x.e, dl += x.dedl, d2l += x.d2edl2;
      const auto gk = slotGradient(i, x.de), fk = slotGradient(i, x.fdl);
      for (int j = 0; j < 3 * n; ++j)
         ge[j] += gk[j], fe[j] += fk[j];
      for (int j = 0; j < 9; ++j)
         vir9[j] += x.de * v.w[j];
   }
   const double eps = 1.0e-4;
   for (int vers : {calc::v0, calc::v1, calc::v4, calc::v5, calc::v6}) {
      INFO(vers);
      energy(vers);
      if (vers & calc::energy)
         COMPARE_REALS(esum, e, eps);
      if (vers & calc::grad) {
         std::vector<double> g;
         copyGradientFlat(calc::grad, g);
         testRequireNear(g, ge, eps);
      }
      if (vers & calc::virial)
         for (int k = 0; k < 9; ++k)
            REQUIRE(vir[k] == Approx(vir9[k]).margin(eps));
      if (vers == calc::v1) {
         COMPARE_REALS(dedl, dl, eps);
         COMPARE_REALS(d2edl2, d2l, eps);
         std::vector<double> f;
         copyGradientFlat(calc::grad, f, dfdlx, dfdly, dfdlz);
         testRequireNear(f, fe, eps);
      }
   }
   session.end();
}
#endif

//====================================================================//
// RESTRAIN-CV fixed forms and the LAMBDA-CV alias

namespace {
// requires a session on the coordinates the caller has written to refuse
// these keys with this message
void requireKeysRefused(const std::string& keys, const char* message)
{
   INFO(keys);
   TestFile fke("", kKey, keys);
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kRcPlain;
   REQUIRE_THROWS_WITH(session.init(), Catch::Matchers::ContainsSubstring(message));
}

// the standard output of setting up a session on the coordinates the caller
// has written and these keys
std::string setupOutput(const std::string& keys)
{
   const std::string log = "colvar-setup.log";
   {
      TestFile fke("", kKey, keys);
      const char* argv[] = {"dummy", kXyz};
      TestStdoutToFile redirect(log);
      TestSession session(2, argv);
      rc_flag = kRcPlain;
      session.init();
      session.end();
   }
   std::ifstream in(log);
   std::stringstream ss;
   ss << in.rdbuf();
   std::remove(log.c_str());
   return ss.str();
}

const char* kNaclXyz = TINKER9_DIRSTR "/test/file/nacl/nacl1.xyz";
}

TEST_CASE("Colvar-restrain-keys", "[ff][colvar][L1]")
{
   // the grammar of RESTRAIN-CV: the refusals, and the rows of all six forms
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   const char* argv[] = {"dummy", kXyz};
   {
      TestFile fxy(kNaclXyz, kXyz);
      auto refused = [](const std::string& extra, const char* message) {
         requireKeysRefused(naclKey(extra), message);
      };
      const char* usage =
         "RESTRAIN-CV  --  Give the CV, the Force Constant, and q0, or qlo and qhi, Then ON, OFF, or TO";
      refused("restrain-cv r flat 10.0 2.0 4.0\n", "RESTRAIN-CV  --  FLAT Is a Word of LAMBDA-CV Only");
      refused("restrain-cv r 10.0\n", usage);
      refused("restrain-cv r 10.0 2.0 to 4.0 5.0\n", usage);
      refused("restrain-cv r 10.0 2.0 4.0 on off\n", usage);
      refused("restrain-cv r 10.0 2.0 4.0 of\n", "RESTRAIN-CV  --  Cannot Read OF After the Range of CV R");
      refused("restrain-cv r 10.0 2.0 4.0 of 5.0\n", "RESTRAIN-CV  --  Cannot Read OF After the Range of CV R");
      // ON, OFF or TO in its place with the wrong words after it
      refused("restrain-cv r 10.0 2.0 4.0 on 1.0 2.0\n", usage);
      refused("restrain-cv r 10.0 2.0 4.0 off 1.0\n", usage);
      refused("restrain-cv r 10.0 2.0 4.0 to 1.0 2.0 3.0\n", usage);
      refused("restrain-cv r 10.0 2.0 4.0 into 1.0 2.0\n", "RESTRAIN-CV  --  Cannot Read INTO After the Range of CV R");
      refused("restrain-cv r 10.0 2.0 to\n", "RESTRAIN-CV  --  Cannot Read the Final Range of CV R");
      refused("restrain-cv r 10.0 2.0 4.0 to 5.0\n", "RESTRAIN-CV  --  Cannot Read the Final Range of CV R");
      // ON and OFF come after both walls, wherever they are written
      refused("restrain-cv r 10.0 2.0 on\n", "RESTRAIN-CV  --  ON Needs Both Walls, qlo and qhi, of CV R");
      refused("restrain-cv r 10.0 2.0 off 4.0\n", "RESTRAIN-CV  --  OFF Needs Both Walls, qlo and qhi, of CV R");
      refused("restrain-cv q 10.0 2.0\n", "RESTRAIN-CV  --  CV Q Is Not Defined by CV");
      refused("restrain-cv r -1.0 2.0\n", "RESTRAIN-CV  --  The Force Constant of CV R Must Be Positive");
      refused("restrain-cv r 10.0 2.0x\n", "RESTRAIN-CV  --  Cannot Read the Force Constant and Range of CV R");
      refused("restrain-cv r 10.0 4.0 2.0\n", "RESTRAIN-CV  --  The Walls of CV R Need qlo Not Above qhi");
      refused("restrain-cv r 10.0 inf\n", "RESTRAIN-CV  --  The Force Constant and Range of CV R Must Be Finite");
      // a form that follows lambda needs LAMBDA, and only such a form; the
      // message names the keyword of the first such line
      const char* lmda = "Coupling a CV to Lambda Requires the LAMBDA Keyword";
      refused("restrain-cv r 10.0 2.0 4.0 on\n", lmda);
      refused("restrain-cv r 10.0 2.0 to 4.0\n",
         "RESTRAIN-CV  --  Coupling a CV to Lambda Requires the LAMBDA Keyword");
      refused("cv s distance na cl\nrestrain-cv r 10.0 2.0\nlambda-cv s 10.0 2.0 4.0\n", "LAMBDA-CV  --  Coupling");
      // a window that does not move is still a form that follows lambda
      refused("restrain-cv r 10.0 1.0 2.0 to 1.0 2.0\n", lmda);
      // one restraint for each CV, whichever keyword gives it
      refused("lambda 0.5\nrestrain-cv r 10.0 2.0\nlambda-cv r 10.0 2.0 4.0\n", "LAMBDA-CV  --  CV R Is Coupled Twice");
      refused("lambda 0.5\nlambda-cv r 10.0 2.0 4.0\nrestrain-cv r 10.0 2.0\n",
         "RESTRAIN-CV  --  CV R Is Coupled Twice");
   }
   {
      // angles and torsions in degrees, a fixed torsion as a switched one
      TestFile fxy("", kXyz, kTor4);
      auto refused = [](const std::string& extra, const char* message) {
         requireKeysRefused(tor4Key("cv q torsion a b c d\ncv p angle a b c\n" + extra), message);
      };
      const char* turn = "RESTRAIN-CV  --  The Walls of TORSION CV Q Must Be Less Than 360 Degrees Apart";
      refused("restrain-cv q 5.0 0.0 360.0\n", turn);
      refused("restrain-cv q 5.0 200.0 -200.0\n", turn);
      const char* range = "RESTRAIN-CV  --  The Range of ANGLE CV P Must Be within 0 and 180 Degrees";
      refused("restrain-cv p 5.0 190.0\n", range);
      refused("restrain-cv p 5.0 100.0 200.0\n", range);
      refused("restrain-cv p 5.0 -1.0 20.0\n", range);

      // the rows, with no LAMBDA: a fixed torsion arc through 180 put in
      // (-180, 180], a fixed harmonic torsion at -180 put at 180, and a fixed
      // harmonic angle
      auto accepted = [&](const std::string& lines, const std::vector<double>& expect) {
         INFO(lines);
         TestFile fke("", kKey, tor4Key("cv q torsion a b c d\ncv p angle a b c\n" + lines));
         TestSession session(2, argv);
         rc_flag = kRcPlain;
         session.init();
         REQUIRE_FALSE(use_mainlmda);
         REQUIRE(use(Potent::COLVAR));
         REQUIRE(colvar.ncv == 2);
         requireCoupleRows(expect);
         session.end();
      };
      accepted("restrain-cv q 2.0 530.0 190.0\nrestrain-cv p 3.0 90.0\n",
         {2.0, 170 * kDeg, -170 * kDeg, kFixed, 1, 0, 3.0, 90 * kDeg, 90 * kDeg, kFixed, 1, 0});
      accepted("restrain-cv q 2.0 -180.0\nrestrain-cv p 3.0 80.0 100.0\n",
         {2.0, 180 * kDeg, 180 * kDeg, kFixed, 1, 0, 3.0, 80 * kDeg, 100 * kDeg, kFixed, 1, 0});
   }

   // all six forms, the words in any case
   TestFile fxy(kNaclXyz, kXyz);
   TestFile fke("", kKey,
      naclKey("lambda 0.5\ncv r2 distance na cl\ncv r3 distance na cl\ncv r4 distance na cl\n"
              "cv r5 distance na cl\ncv r6 distance na cl\n"
              "restrain-cv r 1.0 2.0\nrestrain-cv r2 2.0 1.0 3.0\nrestrain-cv r3 3.0 1.0 3.0 On\n"
              "restrain-cv r4 4.0 1.0 3.0 oFF\nrestrain-cv r5 5.0 1.0 3.0 To 2.0 5.0\n"
              "RESTRAIN-CV r6 6.0 1.0 TO 3.0\n"));
   TestSession session(2, argv);
   rc_flag = kRcPlain;
   session.init();
   REQUIRE(colvar.ncv == 6);
   requireCoupleRows({1.0, 2.0, 2.0, kFixed, 1, 0, 2.0, 1.0, 3.0, kFixed, 1, 0, 3.0, 1.0, 3.0, 1, 0, 1, //
      4.0, 1.0, 3.0, -1, 1, -1, 5.0, 1.0, 3.0, kWindow, 1.0, 2.0, 6.0, 1.0, 2.0, kCenter, 0, 0});
   session.end();
}

TEST_CASE("Colvar-alias-keys", "[ff][colvar][L1]")
{
   // LAMBDA-CV keeps its own grammar, and its refusals name it
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   {
      TestFile fxy(kNaclXyz, kXyz);
      auto refused = [](const std::string& extra, const char* message) {
         requireKeysRefused(naclKey("lambda 0.5\n" + extra), message);
      };
      refused("lambda-cv r 10.0 2.0\n", "LAMBDA-CV  --  Give the CV, the Force Constant, and qmin and qmax");
      refused("lambda-cv r flat 10.0 2.0\n", "LAMBDA-CV  --  Give the CV, FLAT, the Force Constant, qlo and qhi");
      refused("lambda-cv r flat 10.0 2.0 4.0 on\n", "LAMBDA-CV  --  Cannot Read ON After the Range of CV R");
      refused("lambda-cv r 10.0 2.0 4.0 off\n", "LAMBDA-CV  --  OFF Needs FLAT Before the Force Constant of CV R");
      refused("lambda-cv r 10.0 2.0 2.0\n", "LAMBDA-CV  --  CV R Needs Different qmin and qmax");
      refused("lambda-cv r 0.0 2.0 4.0\n", "LAMBDA-CV  --  The Force Constant of CV R Must Be Positive");
      refused("lambda-cv r flat 10.0 4.0 2.0\n", "LAMBDA-CV  --  The Walls of CV R Need qlo Not Above qhi");
      // a key with no LAMBDA, the old fixed restraint held at CV-LAMBDA among
      // them
      requireKeysRefused(naclKey("cv-lambda 1.0\nlambda-cv r flat 10.0 2.0 4.0\n"),
         "LAMBDA-CV  --  Coupling a CV to Lambda Requires the LAMBDA Keyword");
   }
   TestFile fxy("", kXyz, kTor4);
   auto refused = [](const std::string& extra, const char* message) {
      requireKeysRefused(tor4Key("lambda 0.5\ncv q torsion a b c d\ncv p angle a b c\n" + extra), message);
   };
   const char* count =
      "LAMBDA-CV  --  Give the CV, FLAT, the Force Constant, qlo and qhi, and OFF, or TO and the Final qlo and qhi";
   refused("lambda-cv q flat 5.0 30.0 150.0 to 210.0\n", count);
   refused("lambda-cv q flat 5.0 30.0 150.0 to\n", count);
   refused("lambda-cv q flat 5.0 30.0 150.0 into 210.0 330.0\n",
      "LAMBDA-CV  --  Cannot Read INTO After the Range of CV Q");
   refused("lambda-cv q flat 5.0 30.0 150.0 to 210.0 330.0 off\n", count);
   refused("lambda-cv q flat 5.0 30.0 150.0 off to 210.0 330.0\n", count);
   refused("lambda-cv q flat 5.0 0.0 360.0\n",
      "LAMBDA-CV  --  The Walls of TORSION CV Q Must Be Less Than 360 Degrees Apart");
}

TEST_CASE("Colvar-restrain-notes", "[ff][colvar][L1]")
{
   // a CV-LMDA-MAP that drives no restraint is warned of, as when an old
   // LAMBDA-CV line is renamed with its words kept; the note on LAMBDA-CV
   // prints each RESTRAIN-CV line once in a run
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fxy(kNaclXyz, kXyz);
   const char* warn = "Warning, CV-LMDA-MAP Is Given, but No CV Restraint Follows Lambda";
   REQUIRE_THAT(setupOutput(naclKey("lambda 0.5\nrestrain-cv r 10.0 2.5 8.0\n" + kMap)),
      Catch::Matchers::ContainsSubstring(warn));
   const auto follows = setupOutput(naclKey("lambda 0.5\nrestrain-cv r 10.0 2.5 to 8.0\n" + kMap));
   REQUIRE_THAT(follows, !Catch::Matchers::ContainsSubstring(warn));
   const auto nomap = setupOutput(naclKey("lambda 0.5\nrestrain-cv r 10.0 2.5 8.0\n"));
   REQUIRE_THAT(nomap, !Catch::Matchers::ContainsSubstring(warn));

   // numbers no other case uses, so no earlier session has printed the line
   const char* line1 = "RESTRAIN-CV  r  7.25  2.0  TO  4.0";
   const char* line2 = "RESTRAIN-CV  r  7.5  2.0  4.0  OFF";
   REQUIRE_THAT(setupOutput(naclKey("lambda 0.5\nlambda-cv r 7.25 2.0 4.0\n")),
      Catch::Matchers::ContainsSubstring(line1));
   const auto again = setupOutput(naclKey("lambda 0.5\nlambda-cv r 7.25 2.0 4.0\n"));
   REQUIRE_THAT(again, !Catch::Matchers::ContainsSubstring("Deprecated Keyword"));
   REQUIRE_THAT(setupOutput(naclKey("lambda 0.5\nlambda-cv r flat 7.5 2.0 4.0 off\n")),
      Catch::Matchers::ContainsSubstring(line2));
}

namespace {
// NaCl at r = 2.2 under fixed restraints: a harmonic at 2.0, and flat bottoms
// that put r above, between and below their walls
const Couple kFixHarm = {10.0, 2.0, 2.0, kFixed}, kFixBelow = {4.0, 2.5, 3.0, kFixed},
             kFixInside = {6.0, 2.0, 2.4, kFixed}, kFixAbove = {3.0, 0.0, 1.5, kFixed};
const char* kFixNames[4] = {"r", "rb", "ri", "ra"};
const Couple kFixCouples[4] = {kFixHarm, kFixBelow, kFixInside, kFixAbove};

std::string fixedNaclKey(const std::string& extra)
{
   std::string k = "cv rb distance na cl\ncv ri distance na cl\ncv ra distance na cl\n";
   for (int i = 0; i < 4; ++i)
      k += flatLine(kFixNames[i], kFixCouples[i]);
   return naclKey(k + extra);
}

// the analytic sum of the four restraints at r = 2.2
CoupleExpect fixedNaclExpect()
{
   CoupleExpect x = {};
   for (const auto& c : kFixCouples) {
      const auto y = expectCouple(c, 2.2, 0.5);
      x.e += y.e, x.de += y.de, x.dedl += y.dedl, x.d2edl2 += y.d2edl2, x.fdl += y.fdl;
   }
   return x;
}
}

TEST_CASE("Colvar-restrain-fixed", "[ff][colvar][L1]")
{
   // the fixed restraints with no LAMBDA keyword: energy, gradient and virial
   // against their analytic values for every version, and under analysis
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fxy(TINKER9_DIRSTR "/test/file/nacl/nacl1.xyz", kXyz);
   TestFile fke("", kKey, fixedNaclKey(""));
   const char* argv[] = {"dummy", kXyz};
   const auto x = fixedNaclExpect();
   // 0.2 past the harmonic center, 0.3 below a wall and 0.7 above one
   REQUIRE(x.e == Approx(10.0 * 0.04 + 4.0 * 0.09 + 3.0 * 0.49).margin(1.0e-12));
   REQUIRE(x.dedl == 0.0);
   const double eps = 1.0e-4;
   {
      TestSession session(2, argv);
      rc_flag = kRcPlain;
      session.init();
      REQUIRE_FALSE(use_mainlmda);
      REQUIRE(use(Potent::COLVAR));
      REQUIRE(colvar.ncv == 4);
      for (int vers : {calc::v0, calc::v1, calc::v4, calc::v5, calc::v6}) {
         INFO(vers);
         energy(vers);
         if (vers & calc::energy)
            COMPARE_REALS(esum, x.e, eps);
         if (vers & calc::grad) {
            std::vector<double> g;
            copyGradientFlat(calc::grad, g);
            testRequireNear(g, {-x.de, 0, 0, x.de, 0, 0}, eps);
         }
         if (vers & calc::virial)
            for (int k = 0; k < 9; ++k)
               REQUIRE(vir[k] == Approx(k == 0 ? x.de * 2.2 : 0.0).margin(eps));
      }
      session.end();
   }
   {
      TestSession session(2, argv);
      rc_flag = kUsage | calc::energy | calc::grad | calc::virial;
      session.init();
      energy(calc::v3);
      COMPARE_REALS(energy_eg, x.e, eps);
      REQUIRE(countBondedTerm(Potent::COLVAR) == 4);
      session.end();
   }
}

#if TINKER_GPULANG_CUDA
TEST_CASE("Colvar-restrain-fixed-lambda", "[ff][colvar][L1]")
{
   // with LAMBDA, LAMBDA-DERIV2 and the CV sub-lambda on its map, the fixed
   // restraints keep their energy at every lambda and add exactly nothing to
   // the lambda derivatives; so do they in a relative leg
   TestLmdaFlagReset lmdaReset;
   const char* argv[] = {"dummy", kXyz};
   const auto x = fixedNaclExpect();
   const double eps = 1.0e-4;
   {
      TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
      TestFile fxy(TINKER9_DIRSTR "/test/file/nacl/nacl1.xyz", kXyz);
      TestFile fke("", kKey, fixedNaclKey("lambda 0.3\nlambda-deriv2\n" + kMap));
      TestSession session(2, argv);
      rc_flag = kUsage;
      session.init();
      REQUIRE(use_cvdlmda);
      for (double l : {0.3, 0.0, 1.0}) {
         INFO(l);
         lambda = l;
         energy(calc::v1);
         COMPARE_REALS(energy_eg, x.e, eps);
         REQUIRE(decvdl == 0.0);
         REQUIRE(d2ecvdl2 == 0.0);
         REQUIRE(dedl == 0.0);
         REQUIRE(d2edl2 == 0.0);
         std::vector<double> f;
         copyGradientFlat(calc::grad, f, dfdlx, dfdly, dfdlz);
         for (double v : f)
            REQUIRE(v == 0.0);
         for (int k = 0; k < 9; ++k)
            REQUIRE(dvirdl[k] == 0.0);
      }
      lambda = 0.3;
      session.end();
   }
   {
      TestFile fpr3(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
      TestFile fxy3("", kXyz, kWater3);
      TestFile fke3("", kKey,
         water3Key("lambda 0.5\nlambda-deriv2\nligand1 -1 3\nligand2 -4 6\nrel-stage lig1 0.0 1.0\n"
                   "restrain-cv d1 5.0 1.0\n"));
      TestSession session(2, argv);
      rc_flag = kUsage;
      session.init();
      REQUIRE(colvar.ncv == 1);
      const Couple c = {5.0, 1.0, 1.0, kFixed};
      for (double l : {0.5, 0.2}) {
         INFO(l);
         lambda = l;
         energy(calc::v1);
         ColvarValue v;
         colvarCopyOut(0, v);
         const auto y = expectCouple(c, v.q, l);
         REQUIRE(y.e > 1);
         COMPARE_REALS(energy_eg, y.e, eps);
         REQUIRE(decvdl == 0.0);
         REQUIRE(d2ecvdl2 == 0.0);
         std::vector<double> g;
         copyGradientFlat(calc::grad, g);
         testRequireNear(g, slotGradient(0, y.de), eps);
      }
      lambda = 0.5;
      session.end();
   }
}

TEST_CASE("Colvar-alias-identical", "[ff][colvar][L1]")
{
   // each LAMBDA-CV form and its RESTRAIN-CV line give the same rows and
   // exactly the same energy, gradient, virial and lambda derivatives
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fxy(TINKER9_DIRSTR "/test/file/nacl/nacl1.xyz", kXyz);
   const char* argv[] = {"dummy", kXyz};
   struct Result
   {
      double e, dl, d2l;
      std::vector<double> g, f, rows;
      double v[9], vdl[9];
   };
   const std::string cvs = "cv r2 distance na cl\ncv r3 distance na cl\ncv r4 distance na cl\n"
                           "lambda 0.3\nlambda-deriv2\n";
   auto run = [&](const std::string& lines) {
      TestFile fke("", kKey, naclKey(cvs + lines + kMap));
      TestSession session(2, argv);
      rc_flag = kUsage;
      session.init();
      REQUIRE(colvar.ncv == 4);
      energy(calc::v1);
      Result r;
      r.e = esum, r.dl = decvdl, r.d2l = d2ecvdl2;
      copyGradientFlat(calc::grad, r.g);
      copyGradientFlat(calc::grad, r.f, dfdlx, dfdly, dfdlz);
      for (int k = 0; k < 9; ++k)
         r.v[k] = vir[k], r.vdl[k] = dvirdl[k];
      std::vector<real> h(6 * colvar.ncv);
      darray::copyout(g::q0, colvar.ncv, reinterpret_cast<real(*)[6]>(h.data()), colvar.couple);
      waitFor(g::q0);
      r.rows.assign(h.begin(), h.end());
      session.end();
      return r;
   };
   // r = 2.2: past the moving center, below the switched walls, above the
   // switched-off walls, and above the moving upper wall (1.6 at g = 0.3)
   const auto a = run("lambda-cv r 10.0 2.0 4.0\nlambda-cv r2 flat 4.0 2.5 3.0\n"
                      "lambda-cv r3 flat 6.0 0.0 1.5 off\nlambda-cv r4 flat 3.0 0.0 1.0 to 0.5 3.0\n");
   const auto b = run("restrain-cv r 10.0 2.0 to 4.0\nrestrain-cv r2 4.0 2.5 3.0 on\n"
                      "restrain-cv r3 6.0 0.0 1.5 off\nrestrain-cv r4 3.0 0.0 1.0 to 0.5 3.0\n");
   REQUIRE(a.e > 1);
   REQUIRE(std::fabs(a.dl) > 1);
   REQUIRE(a.rows == b.rows);
   REQUIRE(a.e == b.e);
   REQUIRE(a.dl == b.dl);
   REQUIRE(a.d2l == b.d2l);
   REQUIRE(a.g == b.g);
   REQUIRE(a.f == b.f);
   for (int k = 0; k < 9; ++k) {
      INFO(k);
      REQUIRE(a.v[k] == b.v[k]);
      REQUIRE(a.vdl[k] == b.vdl[k]);
   }
}
#endif

//====================================================================//
// POSITION CVs: the distance from the center of a set to a fixed point, or to
// a plane, and the restrain-* keywords against their CVs

namespace {
// The POSITION CV of a set against point o, over the axes of mask (bit 0 x,
// bit 1 y, bit 2 z): d = center - o with the other axes zeroed, imaged in a
// cubic box of edge a; the gradient of each atom its mass weight times the
// unit vector on the axes of the mask, W = d (x) dq/dx of the center.
Ref refPosition(const std::vector<int>& set, const double o[3], int mask, double a)
{
   const std::vector<double> p[3] = {devicePos(x), devicePos(y), devicePos(z)};
   double c[3], d[3];
   center(set, p, a, c);
   for (int j = 0; j < 3; ++j)
      d[j] = (mask & (1 << j)) ? c[j] - o[j] : 0;
   imageCubic(d, a);
   Ref f;
   f.q = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
   double u[3];
   for (int j = 0; j < 3; ++j)
      u[j] = (mask & (1 << j)) ? d[j] / f.q : 0;
   for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
         f.w[3 * i + j] = d[i] * u[j];
   double m = 0;
   for (int k : set)
      m += atomid::mass[k];
   for (int k : set) {
      f.atom.push_back(k);
      for (int j = 0; j < 3; ++j)
         f.grad.push_back(atomid::mass[k] / m * u[j]);
   }
   return f;
}

// the sets of #water3Key, and points and planes the waters of kWater3 reach
// only through the box: o1 is 12 A in x from (10, 0, -3), the plane x = -1 is
// 0.15 A from water 2 through the box edge, and pair spans two molecules
const char* kPosCvs = "cv-atoms o1 1\ncv-atoms w2 -4 6\n"
                      "cv p1 position o1 10.0 0.0 -3.0\ncv p2 plane w2 y 3.0\ncv p3 plane w2 X -1.0\n"
                      "cv p4 position pair 0.0 0.0 0.0\n";
}

TEST_CASE("Colvar-position-keys", "[ff][colvar][L1]")
{
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fxy(TINKER9_DIRSTR "/test/file/nacl/nacl1.xyz", kXyz);
   const char* argv[] = {"dummy", kXyz};
   const std::string on = "parameters amoeba09\ncvterm only\nrestrain-cv r 1.0 0.0 1.0\ncv-atoms na 1\n";
   auto refused = [&](const std::string& keys, const char* message) {
      INFO(keys);
      TestFile fke("", kKey, on + keys);
      TestSession session(2, argv);
      rc_flag = kUsage;
      REQUIRE_THROWS_WITH(session.init(), Catch::Matchers::ContainsSubstring(message));
   };
   refused("cv r position na 1.0 2.0\n", "POSITION CV R Takes an Atom Set and Three Coordinates");
   refused("cv r position na 1.0 2.0 3.0 4.0\n", "POSITION CV R Takes an Atom Set and Three Coordinates");
   refused("cv r position xx 1.0 2.0 3.0\n", "Set XX of CV R Is Not Defined by CV-ATOMS");
   refused("cv r position na 1.0 y 3.0\n", "Cannot Read the Coordinates of POSITION CV R");
   refused("cv r position na 1.0 inf 3.0\n", "The Coordinates of POSITION CV R Must Be Finite");
   refused("cv r plane na x\n", "PLANE CV R Takes an Atom Set and an Axis X, Y or Z and a Value");
   refused("cv r plane na w 1.0\n", "PLANE CV R Needs the Axis X, Y or Z, Not W");
   refused("cv r plane na xy 1.0\n", "PLANE CV R Needs the Axis X, Y or Z, Not XY");
   refused("cv r plane na z 1.0q\n", "Cannot Read the Value of PLANE CV R");
   refused("cv r plane na z nan\n", "The Value of PLANE CV R Must Be Finite");
}

TEST_CASE("Colvar-position-values", "[ff][colvar][L1]")
{
   // points and planes reached through the box edge, and a set spanning two
   // molecules, against the host
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   std::string k = kPosCvs;
   for (const char* cv : {"p1", "p2", "p3", "p4"})
      k += "restrain-cv " + std::string(cv) + " 1.0 0.0\n";
   TestFile fke("", kKey, water3Key(k));
   const char* argv[] = {"dummy", kXyz};
   TestSession session(2, argv);
   rc_flag = kUsage;
   session.init();
   REQUIRE(colvar.ncv == 4);
   REQUIRE(colvar.nmore == 0);
   energy(calc::v0);

   const double a = 18.643, eps = 1.0e-4;
   const std::vector<int> o1 = {0}, w2 = {3, 4, 5}, pair = {0, 3, 4, 5};
   const double p1[3] = {10, 0, -3}, p2[3] = {0, 3, 0}, p3[3] = {-1, 0, 0}, p4[3] = {0, 0, 0};
   const auto f1 = refPosition(o1, p1, 7, a), f2 = refPosition(w2, p2, 2, a);
   const auto f3 = refPosition(w2, p3, 1, a), f4 = refPosition(pair, p4, 7, a);
   // o1 is read through the box, and p3 is the near copy of the plane
   REQUIRE(f1.q < 9.0);
   REQUIRE(f3.q < 1.0);
   compareCv("p1", f1, eps);
   compareCv("p2", f2, eps);
   compareCv("p3", f3, eps);
   compareCv("p4", f4, eps);
   session.end();
}

TEST_CASE("Colvar-position-fd", "[ff][colvar][L2]")
{
   // flat bottoms about the origin and the plane z = 0, both pressed on, and a
   // harmonic plane y = 0, of sets spanning two molecules: testgrad, and
   // testvir with the point at the origin, which strains of the box leave in
   // place. As for RESTRAIN-PLANE, W of a plane leaves out the axes of its
   // mask, so it is the strain derivative on the diagonal only: a shear
   // y += e z moves the plane y = 0 by e z of the center, which W omits.
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   const std::string tether = "cv t1 position pair 0.0 0.0 0.0\ncv t2 plane w3 Z 0.0\n"
                              "restrain-cv t1 2.0 0.0 0.5\nrestrain-cv t2 3.0 0.0 0.2\n";
   const std::string plane = "cv t3 plane pair y 0.0\nrestrain-cv t3 1.5 0.0\n";
   const char* argv[] = {"dummy", kXyz};
   {
      TestFile fke("", kKey, water3Key(tether + plane));
      TestSession session(2, argv);
      FdTestOptions opts;
      opts.eps = 5.0e-3;
      rc_flag = testgradFlags(opts);
      session.init();
      const auto r = testgradEvaluate(opts);
      REQUIRE(r.energy > 1.0);
      testRequireNear(r.gnumer, r.ganlyt, 1.0e-3);
      session.end();
   }
   {
      // a plane Z 9 A from the center in a monoclinic box: its image along c
      // moves x as well, by c cos(beta), which the value keeps, but x is off
      // the mask, so the center has no gradient along it
      TestFile fke("", kKey,
         "parameters water03\ncvterm only\na-axis 18.643\nbeta 105.0\n"
         "cv-atoms pair 1\ncv-atoms pair 4,-5 6\ncv t4 plane pair Z 9.0\nrestrain-cv t4 0.1 0.0\n");
      TestSession session(2, argv);
      FdTestOptions opts;
      opts.eps = 5.0e-3;
      rc_flag = testgradFlags(opts);
      session.init();
      const auto r = testgradEvaluate(opts);
      ColvarValue v;
      colvarCopyOut(colvarFind("t4"), v);
      REQUIRE(v.q > 8.0);
      testRequireNear(r.gnumer, r.ganlyt, 1.0e-3);
      for (int k = 0; k < n; ++k)
         REQUIRE(r.ganlyt[3 * k] == 0);
      session.end();
   }
   for (bool full : {true, false}) {
      INFO((full ? "tether" : "plane"));
      TestFile fke("", kKey, water3Key(full ? tether : plane));
      TestSession session(2, argv);
      rc_flag = testvirFlags();
      session.init();
      const auto r = testvirEvaluate(0.02);
      REQUIRE(r.numer);
      REQUIRE(r.vanlyt[4] > 0.1);
      for (int k = 0; k < 9; ++k) {
         INFO(k);
         if (full or k % 4 == 0)
            REQUIRE(r.vnumer[k] == Approx(r.vanlyt[k]).margin(2.0e-2));
         else
            REQUIRE(r.vanlyt[k] == 0);
      }
      session.end();
   }
}

namespace {
// The local frame fixture of test/file/geom with Na+ (atom 1) moved by -30 A
// on each axis, next to the other molecules, where no restraint needs an
// image and the restrain-* keywords read right on any path.
std::string wholeLocalFrame()
{
   std::ifstream in(TINKER9_DIRSTR "/test/file/local_frame/local_frame2.xyz");
   std::string text, line;
   int i = 0;
   while (std::getline(in, line)) {
      if (i == 1) {
         std::istringstream ss(line);
         std::vector<std::string> w{std::istream_iterator<std::string>(ss), std::istream_iterator<std::string>()};
         char buf[128];
         std::snprintf(buf, sizeof(buf), "%6s  %-3s%12.6f%12.6f%12.6f%6s", w[0].c_str(), w[1].c_str(),
            std::stod(w[2]) - 30, std::stod(w[3]) - 30, std::stod(w[4]) - 30, w[5].c_str());
         line = buf;
      }
      text += line + "\n";
      ++i;
   }
   return text;
}

// the restraints of test/file/geom/restrain_all.key
const char* kRestrainAll = "restrainterm only\n"
                           "group 1 5\ngroup 2 7,8\ngroup 3 -9,14\ngroup 4 1\n"
                           "restrain-position 1 0.0 0.0 0.0 0.05 2.0\n"
                           "restrain-plane X 6 0.0 5.0 0.2\n"
                           "restrain-distance 1 2 2.0 15.0 16.0\n"
                           "restrain-angle 1 2 3 20.0 70.0 90.0\n"
                           "restrain-angle 3 2 1 20.0 50.0 55.0\n"
                           "restrain-torsion 1 2 3 4 5.0 60.0 80.0\n"
                           "restrain-torsion 6 3 2 1 2.0 -100.0 -90.0\n"
                           "restrain-groups 1 2 2.1 1.3\n"
                           "restrain-groups 2 3 5.3 2.9 3.7\n"
                           "restrain-groups 4 3 1.0 10.0 12.0\n";

// the same restraints as CVs and RESTRAIN-CV lines
const char* kRestrainAllCv = "cvterm only\n"
                             "cv-atoms a1 1\ncv-atoms a2 2\ncv-atoms a3 3\ncv-atoms a4 4\ncv-atoms a6 6\n"
                             "cv-atoms g1 5\ncv-atoms g2 7 8\ncv-atoms g3 -9 14\ncv-atoms g4 1\n"
                             "cv pos position a1 0.0 0.0 0.0\ncv pl plane a6 x 0.0\n"
                             "cv d12 distance a1 a2\ncv a123 angle a1 a2 a3\ncv a321 angle a3 a2 a1\n"
                             "cv t1234 torsion a1 a2 a3 a4\ncv t6321 torsion a6 a3 a2 a1\n"
                             "cv g12 distance g1 g2\ncv g23 distance g2 g3\ncv g43 distance g4 g3\n"
                             "restrain-cv pos 0.05 0.0 2.0\nrestrain-cv pl 5.0 0.0 0.2\n"
                             "restrain-cv d12 2.0 15.0 16.0\n"
                             "restrain-cv a123 20.0 70.0 90.0\nrestrain-cv a321 20.0 50.0 55.0\n"
                             "restrain-cv t1234 5.0 60.0 80.0\nrestrain-cv t6321 2.0 -100.0 -90.0\n"
                             "restrain-cv g12 2.1 1.3\nrestrain-cv g23 5.3 2.9 3.7\n"
                             "restrain-cv g43 1.0 10.0 12.0\n";
}

TEST_CASE("Colvar-restrain-parity", "[ff][colvar][L1]")
{
   // every restrain-* keyword against its CV and RESTRAIN-CV line: one of each
   // kind on the whole local frame fixture in a cube, and position, distance
   // and group restraints in a truncated octahedron; the same energy,
   // gradient, virial and count
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   TestFile fxy("", kXyz, wholeLocalFrame());
   const char* argv[] = {"dummy", kXyz};
   struct Result
   {
      double e;
      std::vector<double> g;
      double v[9];
   };
   auto run = [&](const std::string& keys) {
      TestFile fke("", kKey, "parameters amoeba09\n" + keys);
      TestSession session(2, argv);
      rc_flag = kRcPlain;
      session.init();
      energy(calc::v1);
      Result r;
      r.e = esum;
      copyGradientFlat(calc::grad, r.g);
      for (int k = 0; k < 9; ++k)
         r.v[k] = vir[k];
      session.end();
      return r;
   };
   auto same = [](const Result& x, const Result& y) {
      REQUIRE(x.e == Approx(y.e).margin(1.0e-4));
      testRequireNear(x.g, y.g, 2.0e-4);
      for (int k = 0; k < 9; ++k) {
         INFO(k);
         REQUIRE(x.v[k] == Approx(y.v[k]).margin(1.0e-3));
      }
   };
   {
      const auto a = run("a-axis 30.0\n" + std::string(kRestrainAll));
      const auto b = run("a-axis 30.0\n" + std::string(kRestrainAllCv));
      REQUIRE(a.e == Approx(24.9914).margin(1.0e-3));
      same(b, a);
   }
   {
      // in a 24 A octahedron atom 1 is 10.6 A from the origin, past a
      // hexagonal face, and the ion pair 13.4 A apart, so both are imaged
      const std::string box = "a-axis 24.0\noctahedron\n";
      const auto a = run(box + "restrainterm only\ngroup 1 5\ngroup 2 -9,14\n"
                               "restrain-position 1 3.0 -1.0 2.0 0.4 1.0\nrestrain-position 4 0.0 0.0 0.0 2.0\n"
                               "restrain-distance 1 2 2.0 5.0 6.0\nrestrain-groups 1 2 3.0 2.0 2.5\n");
      const auto b = run(box + "cvterm only\ncv-atoms a1 1\ncv-atoms a2 2\ncv-atoms a4 4\ncv-atoms g1 5\n"
                               "cv-atoms g2 -9 14\ncv p1 position a1 3.0 -1.0 2.0\ncv p4 position a4 0.0 0.0 0.0\n"
                               "cv d12 distance a1 a2\ncv g12 distance g1 g2\nrestrain-cv p1 0.4 0.0 1.0\n"
                               "restrain-cv p4 2.0 0.0 0.0\nrestrain-cv d12 2.0 5.0 6.0\n"
                               "restrain-cv g12 3.0 2.0 2.5\n");
      REQUIRE(a.e > 1.0);
      same(b, a);
   }
}

#if TINKER_GPULANG_CUDA
TEST_CASE("Colvar-respa-lambda", "[ff][colvar][respa][L1]")
{
   // Under RESPA the bias of OST and ABF reads the lambda derivatives that the
   // slow force call leaves, so a CV restraint that follows lambda is a slow
   // term: after a step they are those of the coordinates of the step. With no
   // lambda derivative the restraint is a fast term. Either way one of the two
   // calls has it, from the first forces of the run on.
   TestLmdaFlagReset lmdaReset;
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   TestFile fxy("", kXyz, kWater3);
   const char* argv[] = {"dummy", kXyz};
   const double eps = 1.0e-4;
   for (bool follows : {true, false}) {
      INFO(follows);
      const std::string cv = follows ? "lambda 0.37\nlambda-deriv2\nrestrain-cv d1 5.0 1.0 to 6.0\n" + kMap
                                     : "restrain-cv d1 5.0 1.0\n";
      TestFile fke("", kKey, water3Key("integrator respa\nrespa-inner 4\n" + cv));
      TestSession session(2, argv);
      rc_flag = calc::xyz | calc::vel | calc::mass | calc::energy | calc::grad | calc::md;
      testMdInit();
      session.init();
      REQUIRE(use_cvdlmda == follows);

      // the forces the run starts from, set up before any other energy call
      std::vector<double> f1, f2, g;
      copyGradientFlat(calc::grad, f1, gx1, gy1, gz1);
      copyGradientFlat(calc::grad, f2, gx2, gy2, gz2);
      energy(calc::v4);
      const double e = esum;
      REQUIRE(e > 1.0);
      copyGradientFlat(calc::grad, g);
      testRequireNear(follows ? f2 : f1, g, eps);
      testRequireNear(follows ? f1 : f2, std::vector<double>(3 * n, 0.0), 0.0);

      RespaIntegrator intg(ThermostatEnum::NONE, BarostatEnum::NONE);
      intg.dynamic(1, 0.001);
      const double e1 = esum, dl = dedl, d2l = d2edl2;
      std::vector<double> fl, fl1;
      if (follows)
         copyGradientFlat(calc::grad, fl, dfdlx, dfdly, dfdlz);
      energy(calc::v4);
      COMPARE_REALS(e1, esum, eps);
      COMPARE_REALS(dl, dedl, eps);
      COMPARE_REALS(d2l, d2edl2, eps);
      if (follows) {
         REQUIRE(std::fabs(dedl) > 1.0);
         REQUIRE(std::fabs(d2edl2) > 1.0);
         copyGradientFlat(calc::grad, fl1, dfdlx, dfdly, dfdlz);
         testRequireNear(fl, fl1, eps);
      }
      session.end();
   }
}
#endif
