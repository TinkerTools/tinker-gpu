#include "ff/amoeba/emplar.h"
#include "ff/hippo/emplar.h"
#include "ff/nblist.h"
#include "ff/spatial.h"
#include "tool/error.h"
#include "tool/platform.h"
#include <tinker/detail/atomid.hh>
#include <tinker/detail/atoms.hh>
#include <tinker/detail/bath.hh>
#include <tinker/detail/bitor.hh>
#include <tinker/detail/dlmda.hh>
#include <tinker/detail/inform.hh>
#include <tinker/detail/keys.hh>
#include <tinker/detail/ktrtor.hh>
#include <tinker/detail/mutant.hh>
#include <tinker/detail/tbias.hh>
#include <tinker/detail/tortor.hh>
#include <tinker/routines.h>

#include "test.h"
#include "testrt.h"
#include "tinker9.h"
#include "tool/darray.h"
#include "tool/gpucard.h"
#include "tool/xtesthelper.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <tuple>
#include <unistd.h>

namespace tinker {
TestFile::TestFile(std::string file, std::string dst, std::string extra)
{
   if (dst == "") {
      auto pos = file.find_last_of('/');
      name = file.substr(pos + 1);
      if (name == "")
         return;
   } else {
      name = dst;
   }

   if (file != "") {
      std::ifstream fsrc(file, std::ios::binary);
      std::ofstream fdst(name, std::ios::binary);
      good = fdst.is_open();
      if (good) {
         fdst << fsrc.rdbuf();
         if (extra != "") {
            fdst << extra;
         }
      }
   } else {
      std::ofstream fout(name);
      good = fout.is_open();
      if (good) {
         fout << extra;
      }
   }
}

TestFile::~TestFile()
{
   if (good)
      std::remove(name.c_str());
}

void TestFile::__keep()
{
   good = false;
}

TestRemoveFileOnExit::TestRemoveFileOnExit(std::string name)
   : m_name(name)
{}

TestRemoveFileOnExit::~TestRemoveFileOnExit()
{
   std::remove(m_name.c_str());
   for (int k = 2; std::remove((m_name + "_" + std::to_string(k)).c_str()) == 0; ++k)
      ;
}
}

namespace tinker {
static bool isAtomIndex(const std::string& s)
{
   if (s.empty())
      return false;
   for (char c : s)
      if (!std::isdigit(static_cast<unsigned char>(c)))
         return false;
   return true;
}

// Reads a 3x3 tensor whose first row ends the header line \c l and whose other
// two rows end the next two lines.
static void readTensor(std::istream& fr, std::string& l, double (&m)[3][3])
{
   for (int i = 0; i < 3; ++i) {
      if (i > 0)
         std::getline(fr, l);
      auto vs = Text::split(l);
      m[i][0] = std::stod(vs.end()[-3]);
      m[i][1] = std::stod(vs.end()[-2]);
      m[i][2] = std::stod(vs.end()[-1]);
   }
}

class TestReference::Impl
{
public:
   std::vector<double> gradient;
   std::vector<double> ngradient;
   std::map<std::string, std::tuple<double, int>> engcnt;
   TestLmdaReference lmda;
   double virial[3][3] = {};
   double nvirial[3][3] = {};
   double energy = 0;
   int count = 0;
};

TestReference::~TestReference()
{
   delete pimpl;
}

TestReference::TestReference(std::string fname)
   : pimpl(new TestReference::Impl)
{
   std::ifstream fr(fname);
   if (!fr)
      TINKER_THROW(format("TestReference cannot open file %s", fname));

   std::string l;
   while (fr) {
      std::getline(fr, l);
      Text::upcase(l);
      size_t end = std::string::npos;

      if (l.find("TOTAL POTENTIAL ENERGY :") != end) {
         //  Total Potential Energy :               -863.8791 kcal/mol
         auto vs = Text::split(l);
         pimpl->energy = std::stod(vs.end()[-2]);
      } else if (l.find("ENERGY COMPONENT BREAKDOWN :") != end) {
         std::getline(fr, l);
         auto vs = Text::split(l);
         pimpl->energy = std::stod(vs.end()[-2]);
         pimpl->count = std::stoi(vs.end()[-1]);
      } else if (l.find("INTERNAL VIRIAL TENSOR :") != end || l.find("ANALYTICAL VIRIAL TENSOR :") != end) {
         readTensor(fr, l, pimpl->virial);
      } else if (l.find("NUMERICAL VIRIAL TENSOR :") != end) {
         readTensor(fr, l, pimpl->nvirial);
      } else if (l.find("ANLYT ") != end || l.find("NUMER ") != end) {
         // Skip the "Anlyt  Total Gradient Norm Value ..." summary lines that
         // testgrad-style output appends after the per-atom table; only rows
         // whose second token is an atom index carry a gradient.
         auto vs = Text::split(l);
         if (vs.size() < 5 || !isAtomIndex(vs[1]))
            continue;
         auto& g = (vs[0] == "ANLYT") ? pimpl->gradient : pimpl->ngradient;
         g.push_back(std::stod(vs[2]));
         g.push_back(std::stod(vs[3]));
         g.push_back(std::stod(vs[4]));
      } else if (l.find("ENGCNT ") != end) {
         auto vs = Text::split(l);
         std::string name = vs[1];
         for (size_t i = 2; i + 2 < vs.size(); ++i) {
            name += " ";
            name += vs[i];
         }
         double eng = std::stod(vs.end()[-2]);
         int cnt = std::stoi(vs.end()[-1]);
         pimpl->engcnt[name] = std::make_tuple(eng, cnt);
      }

      // Lambda-derivative blocks, written by testlmda-style output. These are checked
      // separately from the chain above: "Analytical Lambda Derivatives" would
      // otherwise be swallowed by the per-atom "LAMBDA " test below it.
      if (l.find("ANALYTICAL LAMBDA DERIVATIVES") != end) {
         // The four values sit on the line after the column labels.
         std::getline(fr, l);
         auto vs = Text::split(l);
         for (int k = 0; k < 4 && k < (int)vs.size(); ++k)
            pimpl->lmda.dedl[k] = std::stod(vs[k]);
      } else if (l.find("ANALYTICAL 2ND LAMBDA DERIVATIVES") != end) {
         std::getline(fr, l);
         auto vs = Text::split(l);
         for (int k = 0; k < 4 && k < (int)vs.size(); ++k)
            pimpl->lmda.d2edl2[k] = std::stod(vs[k]);
      } else if (l.find("ANALYTICAL DV/DL") != end) {
         // As with the virial tensor, the first row shares the header line.
         readTensor(fr, l, pimpl->lmda.dvdl);
      } else if (l.find("LAMBDA ") != end) {
         // Per-atom dF/dL rows, tagged "Lambda" in column one. Matching on the token
         // rather than the substring keeps the "... LAMBDA DERIVATIVES" headers out.
         auto vs = Text::split(l);
         if (vs.size() < 5 || vs[0] != "LAMBDA" || !isAtomIndex(vs[1]))
            continue;
         int idx = std::stoi(vs[1]);
         if (idx < 1)
            continue;
         if ((int)pimpl->lmda.lgrad.size() < idx)
            pimpl->lmda.lgrad.resize(idx, {0.0, 0.0, 0.0});
         pimpl->lmda.lgrad[idx - 1] = {std::stod(vs[2]), std::stod(vs[3]), std::stod(vs[4])};
      }
   }
}

int TestReference::getCount() const
{
   return pimpl->count;
}

double TestReference::getEnergy() const
{
   return pimpl->energy;
}

void TestReference::getEnergyCountByName(std::string name, double& energy, int& count)
{
   Text::upcase(name);
   auto& it = pimpl->engcnt.at(name);
   energy = std::get<0>(it);
   count = std::get<1>(it);
}

void TestReference::getEnergyCountOrZero(std::string name, double& energy, int& count)
{
   Text::upcase(name);
   auto it = pimpl->engcnt.find(name);
   energy = it == pimpl->engcnt.end() ? 0 : std::get<0>(it->second);
   count = it == pimpl->engcnt.end() ? 0 : std::get<1>(it->second);
}

const double (*TestReference::getVirial() const)[3]
{
   return pimpl->virial;
}

const double (*TestReference::getNumerVirial() const)[3]
{
   return pimpl->nvirial;
}

const double (*TestReference::getGradient() const)[3]
{
   return reinterpret_cast<const double(*)[3]>(pimpl->gradient.data());
}

const double (*TestReference::getNumerGradient() const)[3]
{
   return reinterpret_cast<const double(*)[3]>(pimpl->ngradient.data());
}

int TestReference::getGradientCount() const
{
   return (int)pimpl->gradient.size() / 3;
}

int TestReference::getNumerGradientCount() const
{
   return (int)pimpl->ngradient.size() / 3;
}

const TestLmdaReference& TestReference::getLmda() const
{
   return pimpl->lmda;
}

double testGetEps(double eps_single, double eps_double)
{
#if TINKER_REAL_SIZE == 4
   (void)eps_double;
   return eps_single;
#elif TINKER_REAL_SIZE == 8
   (void)eps_single;
   return eps_double;
#else
   static_assert(false, "");
#endif
}

double testGradientError(const std::vector<double>& g, const std::vector<double>& ref)
{
   REQUIRE(g.size() == ref.size());
   double num = 0, den = 0;
   for (size_t i = 0; i < ref.size(); ++i) {
      num += std::pow(g[i] - ref[i], 2);
      den += std::pow(ref[i], 2);
   }
   return std::sqrt(num / den);
}

double testGetEpsAcc(double eps_single, double eps_acc_single, double eps_double)
{
#if TINKER_REAL_SIZE == 4
   if (pltfm_config & Platform::ACC)
      return eps_acc_single;
#endif
   return testGetEps(eps_single, eps_double);
}

void testBeginWithArgs(int argc, const char** argv)
{
   tinkerFortranRuntimeBegin(argc, const_cast<char**>(argv));

   initial();
   tinker_f_command();
   tinker_f_getxyz();
   tinker_f_mechanic();
   mechanic2();
}

void testEnd()
{
   tinker_f_final();
   // final.f frees the keyword lines but keeps their count, which a case
   // that reads no key file, such as Info (platformData), would walk.
   keys::nkey = 0;
   tinkerFortranRuntimeEnd();
}

void testResetLmdaFlags()
{
   dlmda::use_dlmda = 0;
   dlmda::use_d2lmda = 0;
   use_dlmda = false;
   use_d2lmda = false;
   for (int k = 0; k < nlmdaterm; ++k) {
      *lmdaTerms()[k].fortranUse = 0;
      *lmdaTerms()[k].use = false;
   }
   use_emast = false;
   use_emdt = false;
   use_epast = false;
   // the Fortran method flags too, which a session's mutate setup leaves set
   // for a later case that calls the Fortran routines directly
   dlmda::use_ost = 0;
   dlmda::use_ostdyn = 0;
   dlmda::use_meta = 0;
   dlmda::use_metadyn = 0;
   dlmda::use_abf = 0;
   dlmda::use_abfdyn = 0;
   dlmda::use_ti = 0;
   use_ost = false;
   use_meta = false;
   use_abf = false;
   use_ti = false;
   dlmda::use_lmdamc = 0;
   use_lmdamc = false;
   dlmda::use_lmdahold = 1;
   use_lmdahold = true;
   dlmda::use_lmdalast = 1;
   use_lmdalast = true;
   dlmda::use_fep = 0;
   use_fep = false;
   use_mainlmda = false;
   mutant::use_rel = 0;
   use_rel = false;
   // the OST mean force and bias evaluation take the defaults of the Fortran
   // setup: the sample mean force weighted without the level of each lambda
   // bin, the interpolated bias and the fused kernel updates
   ost::ostsampmean = 1;
   ost::ostoffset = 1;
   ost::ostinterpol = 1;
   ost::fastkernel = 1;
   ostsampmean = true;
   ostoffset = true;
   ostinterpol = true;
   fastkernel = true;
}

TestStdoutToFile::TestStdoutToFile(const std::string& file)
{
   std::fflush(stdout);
   m_saved = dup(fileno(stdout));
   REQUIRE(m_saved != -1);
   REQUIRE(std::freopen(file.c_str(), "w", stdout));
}

TestStdoutToFile::~TestStdoutToFile()
{
   std::fflush(stdout);
   dup2(m_saved, fileno(stdout));
   close(m_saved);
}

std::string testBaseName(const std::string& path)
{
   return path.substr(path.find_last_of('/') + 1);
}

void testRequireNear(const std::vector<double>& a, const std::vector<double>& b, double eps)
{
   REQUIRE(a.size() == b.size());
   for (size_t k = 0; k < a.size(); ++k) {
      INFO(k);
      REQUIRE(a[k] == Approx(b[k]).margin(eps));
   }
}

TestTrpcage::TestTrpcage(const std::string& keys)
   : fx(TINKER9_DIRSTR "/test/file/trpcage/trpcage.xyz", "trpcage.xyz")
   , fk(TINKER9_DIRSTR "/test/file/trpcage/trpcage.key", "trpcage.key", keys)
   , fp(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoebapro13.prm")
{}

const char** testTrpcageArgv()
{
   static const char* argv[] = {"dummy", "trpcage.xyz"};
   return argv;
}

TestVersions testEvalVersions()
{
   TestVersions r;
   for (int k = 0; k < TestVersions::nv; ++k) {
      const int vers = r.vers[k];
      energy(vers);
      copyEnergy(vers, &r.e[k]);
      if (use_dlmda and (vers & calc::energy) and (vers & calc::grad))
         r.dedl[k] = dedl;
      if (vers & calc::grad)
         copyGradientFlat(vers, r.g[k]);
      if (vers & calc::virial)
         for (int iv = 0; iv < 9; ++iv)
            r.v[k][iv] = vir[iv];
   }
   return r;
}

double testTtFn(int kind, double xd, double yd)
{
   if (kind == 0)
      return 0;
   double u = xd, v = yd;
   if (kind == 2)
      u = -xd, v = -yd;
   else if (kind == 3)
      u = yd, v = xd;
   else if (kind == 4)
      u = -yd, v = -xd;
   // wrapped, so the edges of a periodic grid hold equal values
   if (u >= 180)
      u -= 360;
   if (v >= 180)
      v -= 360;
   const double a = u * M_PI / 180, b = v * M_PI / 180;
   return 1.5 * std::cos(a) * std::cos(b) + 0.8 * std::sin(a + b) + 0.4 * std::cos(2 * a - b) + 0.3 * std::sin(a);
}

std::vector<double> testTtNodes(double x0, double dx, int n)
{
   std::vector<double> xs(n);
   for (int i = 0; i < n; ++i)
      xs[i] = x0 + dx * i;
   return xs;
}

std::vector<double> testTtUnevenNodes()
{
   return {-180, -160, -130, -110, -80, -60, -30, 0, 40, 70, 100, 140, 180};
}

std::string testTtGrid(const std::string& head, int kind, const std::vector<double>& xs, const std::vector<double>& ys)
{
   std::string s = head + "\n";
   char line[64];
   for (double y : ys) {
      for (double x : xs) {
         std::snprintf(line, sizeof(line), "%8.1f%8.1f%19.12f\n", x, y, testTtFn(kind, x, y));
         s += line;
      }
   }
   return s;
}

TestEgv testTtRef(bool tortors, bool biases)
{
   TestEgv r;
   r.g.assign(3 * atoms::n, 0);
   auto add = [&r](int(&ia)[5], bool chiral, int nx, int ny, double* gx, double* gy, double* gf, double* gfx,
                 double* gfy, double* gfxy) {
      int chi = chiral, done = 0;
      double e, ded[15], vt[6], angle1, angle2;
      tinker_f_ttbitor(&ia[0], &ia[1], &ia[2], &ia[3], &ia[4], &chi, &nx, &ny, gx, gy, gf, gfx, gfy, gfxy, &e, ded, vt,
         &angle1, &angle2, &done);
      if (not done)
         return;
      r.e += e;
      for (int m = 0; m < 5; ++m)
         for (int j = 0; j < 3; ++j)
            r.g[3 * (ia[m] - 1) + j] += ded[3 * m + j];
      // vt is xx, yx, zx, yy, zy, zz
      const int ivt[9] = {0, 1, 2, 1, 3, 4, 2, 4, 5};
      for (int iv = 0; iv < 9; ++iv)
         r.v[iv] += vt[ivt[iv]];
   };

   using ktrtor::maxtgrd;
   using ktrtor::maxtgrd2;
   for (int k = 0; tortors and k < tortor::ntortor; ++k) {
      const int i = tortor::itt[3 * k] - 1, p = tortor::itt[3 * k + 1] - 1, flag = tortor::itt[3 * k + 2];
      int ia[5];
      for (int m = 0; m < 5; ++m)
         ia[m] = bitor_::ibitor[5 * i + (flag > 0 ? m : 4 - m)];
      add(ia, std::abs(flag) != 2, ktrtor::tnx[p], ktrtor::tny[p], &ktrtor::ttx[maxtgrd * p], &ktrtor::tty[maxtgrd * p],
         &ktrtor::tbf[maxtgrd2 * p], &ktrtor::tbx[maxtgrd2 * p], &ktrtor::tby[maxtgrd2 * p],
         &ktrtor::tbxy[maxtgrd2 * p]);
   }
   for (int k = 0; biases and k < tbias::ntgbias; ++k) {
      const int* it = &tbias::itgbias[7 * k];
      const int g = it[5] - 1;
      int ia[5] = {it[0], it[1], it[2], it[3], it[4]};
      add(ia, it[6] == 1, tbias::tgnx[g], tbias::tgny[g], &tbias::tgx[maxtgrd * g], &tbias::tgy[maxtgrd * g],
         &tbias::tgf[maxtgrd2 * g], &tbias::tgfx[maxtgrd2 * g], &tbias::tgfy[maxtgrd2 * g],
         &tbias::tgfxy[maxtgrd2 * g]);
   }
   return r;
}

void testRequireVersions(const TestVersions& a, const TestEgv& ref, const TestVersions* b)
{
   const double eps_e = testGetEps(2.0e-4, 1.0e-8);
   const double eps_g = testGetEps(5.0e-4, 1.0e-8);
   const double eps_v = testGetEps(2.0e-3, 1.0e-7);
   for (int k = 0; k < TestVersions::nv; ++k) {
      const int vers = a.vers[k];
      CAPTURE(vers);
      if (vers & calc::energy)
         COMPARE_REALS(a.e[k] - (b ? b->e[k] : 0), ref.e, eps_e);
      if (vers & calc::grad) {
         std::vector<double> g = a.g[k];
         for (size_t i = 0; b and i < g.size(); ++i)
            g[i] -= b->g[k][i];
         testRequireNear(g, ref.g, eps_g);
      }
      if (vers & calc::virial)
         for (int iv = 0; iv < 9; ++iv)
            COMPARE_REALS(a.v[k][iv] - (b ? b->v[k][iv] : 0), ref.v[iv], eps_v);
   }
}

std::string TestTtProbe::clsGrid(const std::string& keyword, int kind, bool rev) const
{
   return testTtGrid(keyword + " " + (rev ? rcls : cls) + " 13 13", kind);
}

namespace {
// the chkttor sign of a bitorsion in the order of its atoms, or reversed
double ttProbeSign(const int* b, bool rev)
{
   int ib = b[rev ? 3 : 1], ic = b[2], id = b[rev ? 1 : 3];
   double sign, v1 = 0, v2 = 0;
   tinker_f_chkttor(&ib, &ic, &id, &sign, &v1, &v2);
   return sign;
}

TestTtProbe ttProbe()
{
   TestTrpcage f("tortorterm only\n");
   TestSession session(2, testTrpcageArgv());
   rc_flag = calc::xyz | calc::energy;
   session.init();

   // the first bitorsion whose angles chkttor flips in one order, taken in
   // that order
   TestTtProbe p;
   int cls[5], k0 = -1;
   for (int k = 0; k < bitor_::nbitor and k0 < 0; ++k) {
      const int* b = &bitor_::ibitor[5 * k];
      const double sf = ttProbeSign(b, false), sr = ttProbeSign(b, true);
      if (sf == sr)
         continue;
      k0 = k;
      for (int m = 0; m < 5; ++m)
         p.atoms[m] = b[sf < 0 ? m : 4 - m];
   }
   REQUIRE(k0 >= 0);
   for (int m = 0; m < 5; ++m)
      cls[m] = atomid::class_[p.atoms[m] - 1];
   char s[64];
   std::snprintf(s, sizeof(s), "%5d%5d%5d%5d%5d", cls[0], cls[1], cls[2], cls[3], cls[4]);
   p.cls = s;
   std::snprintf(s, sizeof(s), "%5d%5d%5d%5d%5d", cls[4], cls[3], cls[2], cls[1], cls[0]);
   p.rcls = s;
   // chkttor flips the angles in this order, so the raw grid of the negated
   // angles, and that grid reversed, equal the class line
   p.kind = 2;
   p.rkind = 4;

   // the bitorsions with these classes in either order, on each of which the
   // check flips with the order, and the first bitorsion of other classes
   // without a parameter
   std::vector<bool> has(bitor_::nbitor, false);
   for (int k = 0; k < tortor::ntortor; ++k)
      has[tortor::itt[3 * k] - 1] = true;
   p.nref = 0;
   p.free[0] = 0;
   bool flips = true;
   for (int k = 0; k < bitor_::nbitor; ++k) {
      const int* b = &bitor_::ibitor[5 * k];
      bool fwd = true, rev = true;
      for (int m = 0; m < 5; ++m) {
         fwd = fwd and atomid::class_[b[m] - 1] == cls[m];
         rev = rev and atomid::class_[b[m] - 1] == cls[4 - m];
      }
      if (fwd or rev) {
         ++p.nref;
         flips = flips and ttProbeSign(b, false) != ttProbeSign(b, true);
      } else if (not has[k] and p.free[0] == 0) {
         std::copy(b, b + 5, p.free);
      }
   }
   session.end();
   REQUIRE(flips);
   REQUIRE(p.free[0] != 0);
   return p;
}
}

const TestTtProbe& testTtProbe()
{
   static const TestTtProbe p = ttProbe();
   return p;
}

std::string testTtAtoms(const int (&atoms)[5], bool rev)
{
   std::string s;
   for (int m = 0; m < 5; ++m)
      s += " " + std::to_string(-atoms[rev ? 4 - m : m]);
   return s;
}

TestEgv testTtTrpcage(const std::string& keys, bool tortors, bool biases, bool acc)
{
   TestTrpcage f(keys);
   TestSession session(2, testTrpcageArgv());
   if (acc)
      session.useAccKernels();
   rc_flag = calc::xyz | calc::mass | calc::energy | calc::grad | calc::virial;
   session.init();
   const auto ref = testTtRef(tortors, biases);
   testRequireVersions(testEvalVersions(), ref);
   session.end();
   return ref;
}

void testRequireSharedLmdaBuffers()
{
   auto shared = [](EnergyBuffer term, EnergyBuffer total) { return term == nullptr or term == total; };
   for (int k = 0; k < nlmdaterm; ++k) {
      INFO(k);
      REQUIRE(shared(*lmdaTerms()[k].dl1, dedl_buf));
      REQUIRE(shared(*lmdaTerms()[k].dl2, d2edl2_buf));
   }
}

bool testElecFused()
{
   return useEmplar() or useEmplarChgpen();
}

void testRefusedFixture(
   const char* dir, const char* name, const char* xyz, const char* prm, int flags, const char* what)
{
   TestLmdaFlagReset lmdaReset;

   const std::string files = TINKER9_DIRSTR "/test/file/";
   const std::string xyzname = testBaseName(xyz);
   TestFile fxyz(files + xyz, xyzname);
   std::string keyname = std::string(name) + ".key";
   TestFile fkey(files + dir + "/" + keyname, keyname);
   TestFile fprm(files + prm);

   const char* argv[] = {"dummy", xyzname.c_str(), "-k", keyname.c_str()};
   int argc = 4;
   TestSession session(argc, argv);
   rc_flag = flags;
   REQUIRE_THROWS_WITH(session.init(), Catch::Matchers::ContainsSubstring(what));
}

TestSession::TestSession(int argc, const char** argv)
{
   testBeginWithArgs(argc, argv);
}

void TestSession::useAccKernels()
{
#if !TINKER_GPULANG_CUDA
   pltfm_config = Platform::ACC;
   m_acc = true;
#endif
}

void TestSession::init()
{
   initialize();
   m_init = true;
   if (m_acc)
      REQUIRE(pltfm_config & Platform::ACC);
}

void TestSession::end()
{
   if (m_ended)
      return;
   m_ended = true;
   if (m_init)
      finish();
   else
      // initialize() threw and freed the modules it had set up, platformData
      // among them once it finished; a throw before that, or a platform that
      // useAccKernels() set, would otherwise stick to the sessions after this.
      pltfm_config = Platform::UNKNOWN;
   testEnd();
}

TestSession::~TestSession()
{
   // This runs while a failed check unwinds the case, where a second throw,
   // such as a CUDA error the failure left behind, would terminate the run.
   try {
      end();
   } catch (...) {
   }
}

void testMdInit(double t, double atm)
{
   if (t > 0) {
      bath::kelvin = t;
      bath::isothermal = 1;
   } else {
      bath::kelvin = 0;
      bath::isothermal = 0;
   }

   if (atm > 0) {
      bath::atmsph = atm;
      bath::isobaric = 1;
   } else
      bath::isobaric = 0;

   inform::gpucard = 1;
   double dt = 0.001;
   tinker_f_mdinit(&dt);
}

bool fileExistsAndDelete(const std::string& fname)
{
   std::ifstream f(fname);
   if (f.good()) {
      f.close();
      std::remove(fname.c_str());
      return true;
   }
   return false;
}
}

namespace tinker {

using ModelFrame = std::vector<AtomData>;

std::vector<ModelFrame> readAmoebaCoordinateFile(const std::string& fname)
{
   std::ifstream fin(fname);
   if (!fin)
      TINKER_THROW(format("Cannot open coordinate file %s", fname));

   std::vector<ModelFrame> all_frames;
   std::string line;

   while (std::getline(fin, line)) {
      std::istringstream header_stream(line);
      int natom;
      std::string dummy;
      header_stream >> natom >> dummy; // "9 AMOEBA Water"
      if (!header_stream)
         break;

      std::getline(fin, line); // skip box dimensions

      ModelFrame atoms;
      atoms.reserve(natom);

      for (int i = 0; i < natom; ++i) {
         std::getline(fin, line);
         std::istringstream iss(line);
         int index;
         std::string atom_name;
         double x, y, z;
         int atom_type;

         // Only extract first 4 fields: index, name, x, y, z
         iss >> index >> atom_name >> x >> y >> z >> atom_type;
         AtomData atom{atom_type, x, y, z};
         atoms.push_back(atom);
      }

      all_frames.push_back(std::move(atoms));
   }

   return all_frames;
}

TestLmdaSnapshot testLmdaSnapshot()
{
   TestLmdaSnapshot r;
   energy(calc::v1);
   r.e = esum;
   r.dedl = use_dlmda ? dedl : 0;
   r.d2edl2 = use_d2lmda ? d2edl2 : 0;
   for (int k = 0; k < 9; ++k) {
      r.vir[k] = vir[k];
      r.dvirdl[k] = use_d2lmda ? dvirdl[k] : 0;
   }
   copyGradientFlat(calc::grad, r.g);
   r.dfdl.assign(r.g.size(), 0);
   if (use_d2lmda)
      copyGradientFlat(calc::grad, r.dfdl, dfdlx, dfdly, dfdlz);
   return r;
}

void testLmdaCompare(const TestLmdaSnapshot& a, const TestLmdaSnapshot& b, double eps_e, double eps_g, double eps_v)
{
   COMPARE_REALS(a.e, b.e, eps_e);
   COMPARE_REALS(a.dedl, b.dedl, eps_e);
   COMPARE_REALS(a.d2edl2, b.d2edl2, eps_e);
   for (int k = 0; k < 9; ++k) {
      COMPARE_REALS(a.vir[k], b.vir[k], eps_v);
      COMPARE_REALS(a.dvirdl[k], b.dvirdl[k], eps_v);
   }
   // a snapshot without the gradient would skip the comparison below
   REQUIRE(a.g.size() > 0);
   REQUIRE(a.g.size() == b.g.size());
   REQUIRE(a.dfdl.size() == a.g.size());
   REQUIRE(b.dfdl.size() == b.g.size());
   double dg = 0, ddl = 0;
   for (size_t k = 0; k < a.g.size(); ++k) {
      dg = std::max(dg, std::abs(a.g[k] - b.g[k]));
      ddl = std::max(ddl, std::abs(a.dfdl[k] - b.dfdl[k]));
   }
   CHECK(dg <= eps_g);
   CHECK(ddl <= eps_g);
}

int testCountLocal(const Spatial& st, std::vector<Spatial::Center>& akc)
{
   const int nblock = (st.n + WARP_SIZE - 1) / WARP_SIZE;
   akc.resize(nblock);
   darray::copyout(g::q0, nblock, akc.data(), st.akc);
   waitFor(g::q0);
   int nlocal = 0;
   for (const auto& b : akc)
      nlocal += b.w != 0;
   return nlocal;
}

int testCountLocal(const Spatial& st)
{
   std::vector<Spatial::Center> akc;
   return testCountLocal(st, akc);
}
}
