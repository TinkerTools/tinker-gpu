#include "ff/amoeba/induce.h"
#include "ff/amoeba/mpolestate.h"
#include "ff/atom.h"
#include "ff/box.h"
#include "ff/colvar.h"
#include "ff/dlmda.h"
#include "ff/energy.h"
#include "ff/energybuffer.h"
#include "ff/evdw.h"
#include "ff/hippo/edisp.h"
#include "ff/eost.h"
#include "ff/modamoeba.h"
#include "ff/nblist.h"
#include "ff/ost.h"
#include "ff/pme.h"
#include "ff/potent.h"
#include "ff/watermc.h"
#include "ff/watermchost.h"
#include "md/integrator.h"
#include "md/misc.h"
#include "md/pq.h"
#include "md/rattle.h"
#include "tool/darray.h"
#include "tool/error.h"

#include "test.h"
#include "testrt.h"

#include <tinker/detail/atomid.hh>
#include <tinker/detail/bath.hh>
#include <tinker/detail/chgpot.hh>
#include <tinker/detail/dlmda.hh>
#include <tinker/detail/inform.hh>
#include <tinker/detail/molcul.hh>
#include <tinker/detail/mutant.hh>
#include <tinker/detail/polar.hh>
#include <tinker/detail/polgrp.hh>
#include <tinker/detail/polpot.hh>
#include <tinker/detail/units.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// Tests of the Monte Carlo water hops between a site and a reservoir of water
// (src/watermc.cpp): the symmetry of the cavity biased proposal, the ratio of
// the proposals of a hop and the hop back, the state a rejected hop restores and
// an accepted one leaves, the integrators that carry forces across the hop, and
// the lambda methods under which hops are tried.
//
// The guest of SAMPL8 G3 with 29 waters is the ligand, and the site is a sphere
// around it. The outcome of a hop is forced through waterMcForce, which leaves
// the choice among the candidates.

using namespace tinker;
using namespace tinker::wmchost;

// helpers of the cases on every platform and of those on CUDA
namespace {
struct BathReset
{
   ~BathReset()
   {
      bath::kelvin = 0.;
      bath::atmsph = 0.;
      bath::isothermal = 0;
      bath::isobaric = 0;
   }
};

// Puts the three atoms of water \c w at \c x, \c y, \c z on the device.
void putWater(int w, const double* x, const double* y, const double* z)
{
   const auto& a = hopshell.water(w);
   for (int k = 0; k < 3; ++k) {
      const pos_prec p[3] = {(pos_prec)x[k], (pos_prec)y[k], (pos_prec)z[k]};
      darray::copyin(g::q0, 1, xpos + a[k], &p[0]);
      darray::copyin(g::q0, 1, ypos + a[k], &p[1]);
      darray::copyin(g::q0, 1, zpos + a[k], &p[2]);
   }
   waitFor(g::q0);
   copyPosToXyz();
}

// a rotation by angle t about the unit vector along u
void axisRotation(const double u0[3], double t, double (&m)[3][3])
{
   const double l = std::sqrt(u0[0] * u0[0] + u0[1] * u0[1] + u0[2] * u0[2]);
   const double u[3] = {u0[0] / l, u0[1] / l, u0[2] / l};
   const double c = std::cos(t), s = std::sin(t);
   for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
         m[i][j] = (i == j ? c : 0) + (1 - c) * u[i] * u[j];
   m[0][1] -= s * u[2], m[0][2] += s * u[1];
   m[1][0] += s * u[2], m[1][2] -= s * u[0];
   m[2][0] -= s * u[1], m[2][1] += s * u[0];
}
}

#if TINKER_GPULANG_CUDA

namespace {
const int kRcDyn = calc::xyz | calc::vel | calc::mass | calc::energy | calc::grad | calc::virial;
const int kMd = kRcDyn | calc::md;

const char* kHops = "water-mc-trial 1\nwater-mc-type 401 402\nwater-mc-site 6.0 -1 20\nwater-mc-reservoir 8.0\n"
                    "neighbor-list\nlambda 0.9\n";

// Uniform points and orientations, which the cases turn on one by one from, and
// the cutoff and the cheap energy they are checked with.
const char* kUniform = "water-mc-tries 1 1\nwater-mc-orient 1\nwater-mc-cheap 5.0 1.0\nwater-mc-dpolar off\n";
// the settings of a run that gives none
const char* kDefault = "water-mc-tries 1 64\nwater-mc-orient 16\nwater-mc-cheap 7.0 0.8\nwater-mc-dpolar on\n";

// The box of the fixture, and two that turn on the other branches of the
// minimum image and of the check that the region fits the box.
struct Box
{
   const char* name;
   const char* keys;
   BoxShape shape;
};
const Box kBoxes[] = {
   {"cubic", "", BoxShape::ORTHO},
   {"octahedron", "octahedron\na-axis 40.0\n", BoxShape::OCT},
   {"triclinic", "a-axis 40.0\nb-axis 42.0\nc-axis 44.0\nalpha 75.0\nbeta 80.0\ngamma 100.0\n", BoxShape::TRI},
};

struct ForceReset
{
   ~ForceReset()
   {
      waterMcForce = 0;
   }
};

// The key of the G3 fixture with \c extra appended. Tinker keeps the first
// a-axis it reads, so that of the fixture is left out if \c extra gives one.
std::string fixtureKey(const std::string& extra)
{
   std::ifstream in(TINKER9_DIRSTR "/test/file/mutate/146_g3_ast_ye_l10.key");
   std::string key, line;
   const bool box = extra.find("a-axis") != std::string::npos;
   while (std::getline(in, line))
      if (not box or line.find("a-axis") == std::string::npos)
         key += line + "\n";
   return key + "\n" + extra;
}

// The G3 fixture at a held lambda with the keywords of the hops, and \c extra.
struct Setup
{
   BathReset bathReset;
   ForceReset forceReset;
   TestLmdaFlagReset lmdaReset;
   TestLmdaFlagGuard guard;
   const char* argv[4];
   TestFile fxyz, fkey, fprm;
   TestSession session;

   Setup(int rc, const std::string& extra = "", double atm = 0.)
      : argv{"dummy", "g3.xyz", "-k", "g3.key"}
      , fxyz(TINKER9_DIRSTR "/test/file/g3/g3.xyz", "g3.xyz")
      , fkey("", "g3.key", fixtureKey(std::string(kHops) + kUniform + extra))
      , fprm(TINKER9_DIRSTR "/test/file/g3/g3.prm")
      , session(4, argv)
   {
      testMdInit(298., atm);
      rc_flag = rc;
      session.init();
   }
};

template <class T>
std::vector<T> grab1(const T* dev)
{
   std::vector<T> v(n);
   darray::copyout(g::q0, n, v.data(), dev);
   waitFor(g::q0);
   return v;
}

std::vector<real> grab3(const real (*dev)[3])
{
   std::vector<real> v(3 * n);
   darray::copyout(g::q0, n, reinterpret_cast<real (*)[3]>(v.data()), dev);
   waitFor(g::q0);
   return v;
}

template <class T>
bool sameBits(const std::vector<T>& a, const std::vector<T>& b)
{
   return a.size() == b.size() and 0 == std::memcmp(a.data(), b.data(), a.size() * sizeof(T));
}

// the largest difference of two gradients, in kcal/mol/Angstrom
double gradDiff(const std::vector<grad_prec>& a, const std::vector<grad_prec>& b)
{
   double m = 0;
   for (size_t i = 0; i < a.size(); ++i)
      m = std::max(m, std::fabs(toFloatingPoint<double>(a[i]) - toFloatingPoint<double>(b[i])));
   return m;
}

std::vector<grad_prec> gradient()
{
   auto g = grab1(gx), gyv = grab1(gy), gzv = grab1(gz);
   g.insert(g.end(), gyv.begin(), gyv.end());
   g.insert(g.end(), gzv.begin(), gzv.end());
   return g;
}

// Everything a rejected hop has to put back.
struct State
{
   energy_prec e;
   std::vector<pos_prec> x, y, z;
   std::vector<vel_prec> vx, vy, vz;
   std::vector<grad_prec> gx, gy, gz;
   std::vector<real> uind, uinp;
   energy_prec dl[4];
   int nualt;
   std::vector<virial_prec> vir, hcvir;

   State()
      : e(esum)
      , x(grab1(xpos))
      , y(grab1(ypos))
      , z(grab1(zpos))
      , vx(grab1(tinker::vx))
      , vy(grab1(tinker::vy))
      , vz(grab1(tinker::vz))
      , gx(grab1(tinker::gx))
      , gy(grab1(tinker::gy))
      , gz(grab1(tinker::gz))
      , uind(grab3(tinker::uind))
      , uinp(grab3(tinker::uinp))
      , dl{dedl, demdl, depdl, devdl}
      , nualt(tinker::nualt)
      , vir(tinker::vir, tinker::vir + 9)
      , hcvir(tinker::hc_vir, tinker::hc_vir + 9)
   {}
};

void requireSame(const State& a, const State& b)
{
   REQUIRE(a.e == b.e);
   REQUIRE(sameBits(a.x, b.x));
   REQUIRE(sameBits(a.y, b.y));
   REQUIRE(sameBits(a.z, b.z));
   REQUIRE(sameBits(a.vx, b.vx));
   REQUIRE(sameBits(a.vy, b.vy));
   REQUIRE(sameBits(a.vz, b.vz));
   REQUIRE(sameBits(a.gx, b.gx));
   REQUIRE(sameBits(a.gy, b.gy));
   REQUIRE(sameBits(a.gz, b.gz));
   REQUIRE(sameBits(a.uind, b.uind));
   REQUIRE(sameBits(a.uinp, b.uinp));
   for (int i = 0; i < 4; ++i)
      REQUIRE(a.dl[i] == b.dl[i]);
   REQUIRE(a.nualt == b.nualt);
   REQUIRE(sameBits(a.vir, b.vir));
   REQUIRE(sameBits(a.hcvir, b.hcvir));
}

// Tries hops at step \c istep, forced one way, until one reaches the energy
// test, and returns whether it was accepted.
bool hopOnce(int istep, int force)
{
   waterMcForce = force;
   for (int k = 0; k < 200; ++k) {
      const auto c = waterMcCount;
      waterMonte(istep);
      if (waterMcCount.nacc > c.nacc)
         return true;
      if (waterMcCount.nreject > c.nreject)
         return false;
   }
   FAIL("no hop reached the energy test in 200 tries");
   return false;
}

// The energy of the current structure from a solve of its own, and the
// gradient from another, with the step left as it was. \c st takes the lambda
// derivatives and the bias of the gradient call, which a step finds as well.
double freshEnergy(std::vector<grad_prec>& g, LmdaStepState* st = nullptr)
{
   InducedTrial trial(InducedTrial::History::BYPASS);
   const energy_prec e0 = esum;
   const auto epoch0 = esum_epoch;
   const LmdaStepState step;
   const auto gx0 = grab1(gx), gy0 = grab1(gy), gz0 = grab1(gz);
   nblistRefresh();
   energy(calc::energy);
   const double e = esum;
   energy(calc::v4);
   g = gradient();
   if (st)
      *st = LmdaStepState();
   darray::copyin(g::q0, n, gx, gx0.data());
   darray::copyin(g::q0, n, gy, gy0.data());
   darray::copyin(g::q0, n, gz, gz0.data());
   waitFor(g::q0);
   step.restore();
   esum = e0;
   esum_epoch = epoch0;
   return e;
}

// the atoms whose coordinates differ between two states
std::vector<int> movedAtoms(const State& a, const State& b)
{
   std::vector<int> m;
   for (int i = 0; i < n; ++i)
      if (a.x[i] != b.x[i] or a.y[i] != b.y[i] or a.z[i] != b.z[i])
         m.push_back(i);
   return m;
}

// The energy with water \c w at candidate \c c, found apart from the hop, with
// the water put back.
double candidateEnergy(int w, const WaterMcCandidate& c)
{
   const auto& a = hopshell.water(w);
   const auto px = grab1(xpos), py = grab1(ypos), pz = grab1(zpos);
   double x0[3], y0[3], z0[3];
   for (int k = 0; k < 3; ++k)
      x0[k] = px[a[k]], y0[k] = py[a[k]], z0[k] = pz[a[k]];
   putWater(w, c.x, c.y, c.z);
   std::vector<grad_prec> g;
   const double u = freshEnergy(g);
   putWater(w, x0, y0, z0);
   nblistRefresh();
   return u;
}

// The coordinates on the host, in which a test moves a water and builds the
// shell again.
struct HostXyz
{
   std::vector<double> x, y, z, x0, y0, z0;

   HostXyz()
   {
      auto px = grab1(xpos), py = grab1(ypos), pz = grab1(zpos);
      x.assign(px.begin(), px.end());
      y.assign(py.begin(), py.end());
      z.assign(pz.begin(), pz.end());
      x0 = x, y0 = y, z0 = z;
   }

   // moves the oxygen of water w to the middle of voxel v, the hydrogens with it
   void hop(WaterShell& shell, int w, int v)
   {
      const double f[3] = {0.25, 0.5, 0.75};
      const auto d = shell.hop(w, v, f);
      for (int i : shell.water(w)) {
         x[i] += d[0];
         y[i] += d[1];
         z[i] += d[2];
      }
      shell.build(x.data(), y.data(), z.data());
   }

   void restore(WaterShell& shell)
   {
      x = x0, y = y0, z = z0;
      shell.build(x.data(), y.data(), z.data());
   }
};

double dist(const State& s, int i, int j)
{
   double dx = s.x[i] - s.x[j], dy = s.y[i] - s.y[j], dz = s.z[i] - s.z[j];
   return std::sqrt(dx * dx + dy * dy + dz * dz);
}

// the physical multipoles of every atom, rotated at the current coordinates
std::vector<real> physicalRpole()
{
   mpoleEnsurePhysical();
   std::vector<real> v(n * MPL_TOTAL);
   darray::copyout(g::q0, n, reinterpret_cast<real (*)[MPL_TOTAL]>(v.data()), rpole);
   waitFor(g::q0);
   return v;
}

// the coordinates of water w as the device holds them now
struct WaterNow
{
   double x[3], y[3], z[3];

   explicit WaterNow(int w)
   {
      const auto& a = hopshell.water(w);
      const auto px = grab1(xpos), py = grab1(ypos), pz = grab1(zpos);
      for (int k = 0; k < 3; ++k)
         x[k] = px[a[k]], y[k] = py[a[k]], z[k] = pz[a[k]];
   }
};

// water w of now turned by m about its oxygen
WaterNow turned(const WaterNow& now, const double (&m)[3][3])
{
   WaterNow t = now;
   for (int k = 0; k < 3; ++k) {
      const double r[3] = {now.x[k] - now.x[0], now.y[k] - now.y[0], now.z[k] - now.z[0]};
      t.x[k] = now.x[0] + m[0][0] * r[0] + m[0][1] * r[1] + m[0][2] * r[2];
      t.y[k] = now.y[0] + m[1][0] * r[0] + m[1][1] * r[1] + m[1][2] * r[2];
      t.z[k] = now.z[0] + m[2][0] * r[0] + m[2][1] * r[1] + m[2][2] * r[2];
   }
   return t;
}

// the log of the mean of exp(l) over l, the terms of -inf as zeros
double logMeanExp(const std::vector<double>& l)
{
   double top = -std::numeric_limits<double>::infinity();
   for (double x : l)
      top = std::max(top, x);
   if (not std::isfinite(top))
      return top;
   double sum = 0;
   for (double x : l)
      sum += std::exp(x - top);
   return top + std::log(sum / l.size());
}

// the identity rotation
const double kOne[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};

// The cheap energy of water w as it is, from the multipoles rotated where it
// is.
double cheapInPlace(int w)
{
   const WaterNow now(w);
   const double p[3] = {now.x[0], now.y[0], now.z[0]};
   return waterMcCheapEnergy(w, kOne, p);
}

// the cheap energy of water w with its atoms put at c, from the multipoles
// rotated there, with the water put back
double candidateCheap(int w, const WaterMcCandidate& c)
{
   const WaterNow back(w);
   putWater(w, c.x, c.y, c.z);
   const double u = cheapInPlace(w);
   putWater(w, back.x, back.y, back.z);
   nblistRefresh();
   return u;
}
}

TEST_CASE("WaterMC-Proposal-Symmetric", "[ff][watermc][L4]")
{
   // The void voxels open to a water and their weights are decided by its
   // environment alone, so they are the same before and after it hops, and the
   // water lands in the voxel it was sent to, from which it could hop back.
   for (const auto& box : kBoxes) {
      CAPTURE(box.name);
      Setup s(kRcDyn, std::string(box.keys) + "water-mc-hbond 5\n");
      REQUIRE(box_shape == box.shape);
      if (box.shape != BoxShape::ORTHO)
         REQUIRE(lvec1.x == 40.0f);
      REQUIRE(waterMcOn());
      auto& shell = hopshell;
      REQUIRE(shell.nwater() == 29);

      HostXyz h;
      shell.build(h.x.data(), h.y.data(), h.z.data());
      const auto region = shell.regionWaters();
      REQUIRE(region.size() > 0);

      int nchecked = 0, nweighted = 0;
      for (int w : region) {
         CAPTURE(w);
         if (not shell.fromVoid(w))
            continue;
         std::vector<int> voids[2];
         std::vector<double> weights[2];
         for (int p = 0; p < 2; ++p) {
            voids[p] = shell.voids(w, (WaterPart)p).v;
            for (int v : voids[p]) {
               weights[p].push_back(shell.weight(w, v));
               nweighted += weights[p].back() != 1;
            }
         }
         for (int p = 0; p < 2; ++p) {
            CAPTURE(p);
            if (voids[p].empty())
               continue;
            for (size_t pick : {(size_t)0, voids[p].size() / 2, voids[p].size() - 1}) {
               const int v = voids[p][pick];
               h.hop(shell, w, v);
               REQUIRE(shell.voxelOfWater(w) == v);
               REQUIRE(shell.partOfWater(w) == (WaterPart)p);
               REQUIRE(shell.fromVoid(w));
               for (int q = 0; q < 2; ++q) {
                  REQUIRE(shell.voids(w, (WaterPart)q).v == voids[q]);
                  for (size_t k = 0; k < voids[q].size(); ++k)
                     REQUIRE(shell.weight(w, voids[q][k]) == weights[q][k]);
               }
               h.restore(shell);
               ++nchecked;
            }
         }
      }
      REQUIRE(nchecked > 0);
      REQUIRE(nweighted > 0);
      s.session.end();
   }
}

TEST_CASE("WaterMC-Proposal-Ratio", "[ff][watermc][L4]")
{
   // A hop is accepted on the chance of the hop back over that of the hop,
   // found from the structure before it. Here the chance of the hop back is
   // found from scratch in the structure after the hop, for every kind of hop,
   // with unequal chances of the kinds and weighted voids.
   for (const auto& box : kBoxes) {
      CAPTURE(box.name);
      Setup s(kRcDyn, std::string(box.keys) + "water-mc-hbond 5\nwater-mc-moves 2 1 1\n");
      REQUIRE(box_shape == box.shape);
      auto& shell = hopshell;
      HostXyz h;
      shell.build(h.x.data(), h.y.data(), h.z.data());
      REQUIRE(shell.nwaterIn(WaterPart::SITE) > 0);
      REQUIRE(shell.nwaterIn(WaterPart::RESERVOIR) > 0);
      const auto region = shell.regionWaters();

      int nkind[3] = {0, 0, 0};
      for (int w : region) {
         CAPTURE(w);
         if (not shell.fromVoid(w))
            continue;
         const int vold = shell.voxelOfWater(w);
         for (WaterHop hop : {WaterHop::OUT, WaterHop::WITHIN, WaterHop::IN}) {
            CAPTURE((int)hop);
            const WaterPart src = hop == WaterHop::IN ? WaterPart::RESERVOIR : WaterPart::SITE;
            const WaterPart dst = hop == WaterHop::OUT ? WaterPart::RESERVOIR : WaterPart::SITE;
            const WaterHop back = hop == WaterHop::OUT ? WaterHop::IN : (hop == WaterHop::IN ? WaterHop::OUT : hop);
            const auto voids = shell.voids(w, dst).v;
            if (shell.partOfWater(w) != src) {
               if (voids.size())
                  REQUIRE(waterMcProposal(shell, hop, w, voids[0]) == 0);
               continue;
            }
            for (size_t pick : {(size_t)0, voids.size() / 2, voids.size() - 1}) {
               if (voids.empty())
                  break;
               const int v = voids[pick];
               const double ratio = waterMcProposalRatio(shell, hop, w, v);
               const double fwd = waterMcProposal(shell, hop, w, v);
               REQUIRE(fwd > 0);
               h.hop(shell, w, v);
               const double rev = waterMcProposal(shell, back, w, vold);
               h.restore(shell);
               REQUIRE(rev > 0);
               REQUIRE(std::fabs(ratio - rev / fwd) <= 1.0e-12 * ratio);
               ++nkind[(int)hop];
            }
         }
      }
      for (int k = 0; k < 3; ++k)
         REQUIRE(nkind[k] > 0);
      s.session.end();
   }
}

TEST_CASE("WaterMC-Ligand-Coupling", "[ff][watermc][L4]")
{
   // The ligand keeps a water away, through its clearance and the overlap of a
   // candidate, only as far as its van der Waals interactions are turned on,
   // and ligand 2 of a dual topology as the complement of vlam.
   Setup s(kRcDyn);
   const double vlam0 = vlam;
   const int lig = 0, g0 = mutant::mutg[lig];
   REQUIRE(g0 == 1);
   const int ow = hopshell.water(0)[0];
   for (double vl : {1.0, 0.4, 0.0}) {
      CAPTURE(vl);
      vlam = vl;
      REQUIRE(overlapDistance(hostGroup(ow)) == 1.0);
      REQUIRE(overlapDistance(hostGroup(lig)) == 1.0 * vl);
      // ligand 2 exists only in a relative calculation
      const bool rel0 = use_rel;
      use_rel = true;
      mutant::mutg[lig] = 2;
      REQUIRE(overlapDistance(hostGroup(lig)) == 1.0 * (1 - vl));
      mutant::mutg[lig] = g0;
      use_rel = rel0;
   }
   vlam = vlam0;

   // Every ligand atom of the fixture is of group 1, so the clearance of group 2
   // leaves the voids alone.
   auto& shell = hopshell;
   HostXyz h;
   // the region is empty until the shell is built at some coordinates
   shell.scaleLigandClearance(1, 1);
   shell.build(h.x.data(), h.y.data(), h.z.data());
   const int w = shell.regionWaters().at(0);
   auto nsite = [&](double f1, double f2) {
      shell.scaleLigandClearance(f1, f2);
      shell.build(h.x.data(), h.y.data(), h.z.data());
      return shell.voids(w, WaterPart::SITE).v.size();
   };
   const auto full = nsite(1, 1), none = nsite(0, 0);
   REQUIRE(none > full);
   REQUIRE(nsite(1, 0) == full);
   REQUIRE(nsite(0, 1) == none);
   REQUIRE(nsite(0.4, 1) > full);
   REQUIRE(nsite(0.4, 1) < none);
   s.session.end();
}

TEST_CASE("WaterMC-Place-Finds-Waters", "[ff][watermc][L4]")
{
   // place() alone finds the waters of each part, before the voids are known: a
   // water is in the part of the center of its voxel, which is not always that
   // of its oxygen. fill() leaves them as they are.
   for (const auto& box : kBoxes) {
      CAPTURE(box.name);
      Setup s(kRcDyn, box.keys);
      auto& shell = hopshell;
      HostXyz h;
      shell.place(h.x.data(), h.y.data(), h.z.data());
      const auto region = shell.regionWaters();
      const auto site = shell.regionWaters(WaterPart::SITE), res = shell.regionWaters(WaterPart::RESERVOIR);
      std::vector<int> want[3];
      for (int w = 0; w < shell.nwater(); ++w) {
         const auto r = shell.local(shell.water(w)[0]);
         const int v = shell.voxelOf(r.data());
         int part = 2; // out of the region
         if (v >= 0) {
            const double mid[3] = {0.5, 0.5, 0.5};
            const auto d = shell.hop(w, v, mid);
            const double c[3] = {r[0] + d[0], r[1] + d[1], r[2] + d[2]};
            const double dc = std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
            part = dc <= 6.0 ? (int)WaterPart::SITE : (dc <= 8.0 ? (int)WaterPart::RESERVOIR : 2);
         }
         want[part].push_back(w);
      }
      REQUIRE(site.size() > 0);
      REQUIRE(res.size() > 0);
      REQUIRE(site == want[(int)WaterPart::SITE]);
      REQUIRE(res == want[(int)WaterPart::RESERVOIR]);
      REQUIRE(region.size() == site.size() + res.size());
      REQUIRE(shell.nwaterIn(WaterPart::SITE) == (int)site.size());
      shell.fill();
      REQUIRE(shell.regionWaters() == region);
      REQUIRE(shell.regionWaters(WaterPart::SITE) == site);

      // an oxygen near a corner of its voxel, on the other side of the sphere
      // of the site or of the reservoir than the center of the voxel
      const int w = region[0];
      const auto r = shell.local(shell.water(w)[0]);
      auto distTo = [&](int v, const double (&f)[3]) {
         const auto d = shell.hop(w, v, f);
         return std::sqrt(std::pow(r[0] + d[0], 2) + std::pow(r[1] + d[1], 2) + std::pow(r[2] + d[2], 2));
      };
      int nedge[3] = {0, 0, 0};
      for (WaterPart p : {WaterPart::SITE, WaterPart::RESERVOIR}) {
         for (int v : shell.voids(w, p).v) {
            const double mid[3] = {0.5, 0.5, 0.5}, lo[3] = {0.05, 0.05, 0.05}, hi[3] = {0.95, 0.95, 0.95};
            const double dc = distTo(v, mid);
            for (const auto* f : {&lo, &hi}) {
               const double df = distTo(v, *f);
               const int kind = dc <= 6.0 and df > 6.0 ? 0 : (dc > 6.0 and df <= 6.0 ? 1 : (df > 8.0 ? 2 : -1));
               if (kind < 0 or nedge[kind] >= 3)
                  continue;
               ++nedge[kind];
               HostXyz e;
               const auto d = shell.hop(w, v, *f);
               for (int i : shell.water(w))
                  e.x[i] += d[0], e.y[i] += d[1], e.z[i] += d[2];
               WaterShell moved = shell;
               moved.place(e.x.data(), e.y.data(), e.z.data());
               REQUIRE(moved.voxelOfWater(w) == v);
               REQUIRE(moved.partOfWater(w) == p);
               const auto in = moved.regionWaters(p);
               REQUIRE(std::find(in.begin(), in.end(), w) != in.end());
            }
         }
      }
      for (int k = 0; k < 3; ++k)
         REQUIRE(nedge[k] > 0);
      s.session.end();
   }
}

TEST_CASE("WaterMC-Voids-By-Count", "[ff][watermc][L4]")
{
   // The voids of a water and their weights, as the grid on the device and that
   // on the host find them, against the distances of every voxel to every atom.
   // A fine grid has rows of more than 64 voxels, and the site is that of one
   // sphere or the union of two.
   const struct
   {
      int box;
      const char* keys;
      int nsphere;
   } runs[] = {{0, "", 1}, {1, "", 1}, {2, "", 1}, {0, "water-mc-grid 0.2\n", 1}, {2, "water-mc-site 4.0 1\n", 2}};
   for (const auto& run : runs) {
      const auto& box = kBoxes[run.box];
      CAPTURE(box.name, run.keys);
      Setup s(kRcDyn, std::string(box.keys) + "water-mc-hbond 5 2.8\nwater-mc-clear 2.5 2.0\n" + run.keys);
      auto& shell = hopshell;
      HostXyz h;
      const double clearLig = 2.0 * 0.7;
      shell.scaleLigandClearance(0.7, 1);
      shell.build(h.x.data(), h.y.data(), h.z.data());
      WaterShell host = shell;
      host.fill(true);

      std::vector<std::array<double, 3>> at(n);
      for (int i = 0; i < n; ++i)
         at[i] = shell.local(i);
      // the centers of the spheres: of atoms 1 to 20, and atom 1
      std::vector<std::array<double, 3>> cen(run.nsphere, std::array<double, 3>{{0, 0, 0}});
      for (int i = 0; i < 20; ++i)
         for (int k = 0; k < 3; ++k)
            cen[0][k] += at[i][k] / 20;
      if (run.nsphere > 1)
         cen[1] = at[0];
      const auto region = shell.regionWaters();
      int nvoid = 0, nheavy = 0, nlig = 0;
      for (size_t iw : {(size_t)0, region.size() / 2, region.size() - 1}) {
         const int w = region[iw], ow = shell.water(w)[0];
         CAPTURE(w);
         std::vector<int> want[2];
         std::vector<double> weight[2];
         const double mid[3] = {0.5, 0.5, 0.5};
         for (int v = 0;; ++v) {
            const auto d = shell.hop(w, v, mid);
            const double c[3] = {at[ow][0] + d[0], at[ow][1] + d[1], at[ow][2] + d[2]};
            if (c[0] > shell.radius())
               break;
            bool site = false, in = false;
            for (int k = 0; k < run.nsphere; ++k) {
               const double dc = std::sqrt(
                  std::pow(c[0] - cen[k][0], 2) + std::pow(c[1] - cen[k][1], 2) + std::pow(c[2] - cen[k][2], 2));
               site = site or dc <= (k == 0 ? 6.0 : 4.0);
               in = in or dc <= 8.0;
            }
            if (not in)
               continue;
            bool covered = false, near = false;
            for (int i = 0; i < n; ++i) {
               if (i == ow or atomid::atomic[i] <= 1)
                  continue;
               const double r = std::sqrt(
                  std::pow(at[i][0] - c[0], 2) + std::pow(at[i][1] - c[1], 2) + std::pow(at[i][2] - c[2], 2));
               const bool lig = hostGroup(i) != 0;
               covered = covered or r <= (lig ? clearLig : 2.5);
               near = near or (not lig and r <= 2.8 and (atomid::atomic[i] == 7 or atomid::atomic[i] == 8));
               nheavy += not lig and r <= 2.5;
               nlig += lig and r <= clearLig;
            }
            if (covered)
               continue;
            const int part = (int)(site ? WaterPart::SITE : WaterPart::RESERVOIR);
            want[part].push_back(v);
            weight[part].push_back(near ? 5 : 1);
         }
         for (int part = 0; part < 2; ++part) {
            const auto got = shell.voids(w, (WaterPart)part), hgot = host.voids(w, (WaterPart)part);
            REQUIRE(got.v == want[part]);
            REQUIRE(hgot.v == got.v);
            REQUIRE(hgot.cum == got.cum);
            REQUIRE(got.cum.size() == got.v.size());
            bool same = true;
            double sum = 0;
            for (size_t k = 0; k < got.v.size(); ++k) {
               sum += weight[part][k];
               same = same and got.cum[k] == sum and shell.weight(w, got.v[k]) == weight[part][k];
            }
            REQUIRE(same);
            REQUIRE(got.total() == sum);
            REQUIRE(sum > got.v.size());
            nvoid += got.v.size();
         }
      }
      REQUIRE(nvoid > 0);
      REQUIRE(nheavy > 0);
      REQUIRE(nlig > 0);
      s.session.end();
   }
}

TEST_CASE("WaterMC-Shell-Set-Up-Again", "[ff][watermc][L4]")
{
   // A shell given another radius of the site on the same grid finds the site
   // anew, as a second run in one process needs.
   Setup s(kRcDyn);
   HostXyz h;
   auto nsite = [&](WaterShell& shell, double radius) {
      shell.setup({{hopshell.water(0)}, {}, {}, {}, {}, {{0, 1, 2}}, {radius}, 8.0, 2.5, 2.5, 0.4, 1, 3.3});
      shell.build(h.x.data(), h.y.data(), h.z.data());
      return shell.voids(0, WaterPart::SITE).v.size();
   };
   WaterShell one, two, again;
   const auto n3 = nsite(one, 3.0), n5 = nsite(two, 5.0);
   REQUIRE(n5 > n3);
   REQUIRE(nsite(again, 3.0) == n3);
   REQUIRE(nsite(again, 5.0) == n5);
   s.session.end();
}

TEST_CASE("WaterMC-Atoms-Near", "[ff][watermc][L4]")
{
   // The atoms within a distance of a point, whichever image is the closest,
   // past the sphere that the box holds too. An oblique box may then give more.
   for (const auto& b : kBoxes) {
      CAPTURE(b.name);
      Setup s(kRcDyn, b.keys);
      REQUIRE(box_shape == b.shape);
      hopPositions();
      const auto& a = hopshell.water(0);
      const double rin = boxInscribedRadius();
      // a point where the atoms, in the middle of the larger boxes, wrap, and
      // some are past the sphere: near a corner of the cell around the first atom
      const bool oct = box_shape == BoxShape::OCT;
      const double fx = oct ? 0.02 : 0.45, fy = oct ? 0.27 : 0.3, fz = oct ? 0.48 : 0.4;
      const double from[3] = {xhop[0] + fx * lvec1.x, yhop[0] + fy * lvec1.x, zhop[0] - fz * lvec1.x};
      AtomsAround at;
      at.find(from, n, xhop.data(), yhop.data(), zhop.data());
      std::vector<double> r(n, 1.0e9);
      const int ncen = oct ? 2 : 1;
      for (int i = 0; i < n; ++i)
         for (int ix = -3; ix <= 3; ++ix)
            for (int iy = -3; iy <= 3; ++iy)
               for (int iz = -3; iz <= 3; ++iz)
                  for (int c = 0; c < ncen; ++c) {
                     const double ux = ix + 0.5 * c, uy = iy + 0.5 * c, uz = iz + 0.5 * c;
                     const double x = xhop[i] - from[0] + ux * lvec1.x + uy * lvec1.y + uz * lvec1.z;
                     const double y = yhop[i] - from[1] + ux * lvec2.x + uy * lvec2.y + uz * lvec2.z;
                     const double z = zhop[i] - from[2] + ux * lvec3.x + uy * lvec3.y + uz * lvec3.z;
                     r[i] = std::min(r[i], std::sqrt(x * x + y * y + z * z));
                  }
      size_t ncut = 0;
      for (double f : {0.8, 0.99, 1.05, 1.1, 1.2}) {
         CAPTURE(f);
         std::vector<int> ref;
         for (int i = 0; i < n; ++i)
            if (r[i] < f * rin and i != a[0] and i != a[1] and i != a[2])
               ref.push_back(i);
         const auto near = atomsNear(at, a, f * rin);
         if (b.shape == BoxShape::TRI and f > 1) {
            REQUIRE(std::includes(near.begin(), near.end(), ref.begin(), ref.end()));
         } else {
            REQUIRE(near == ref);
            ncut += f > 1 and ref.size() < (size_t)n - 3 ? 1 : 0;
         }
      }
      if (b.shape != BoxShape::TRI)
         REQUIRE(ncut > 0);
      s.session.end();
   }
}

TEST_CASE("WaterMC-Box-Fit", "[ff][watermc][L4]")
{
   // A region wider than the box would reach one place through two voxels.
   const struct
   {
      const char* name;
      const char* keys;
   } runs[] = {
      {"cubic", "water-mc-reservoir 9.5\n"},
      {"octahedron", "octahedron\na-axis 30.0\n"},
   };
   for (const auto& r : runs) {
      CAPTURE(r.name);
      Setup s(kRcDyn, r.keys);
      HostXyz h;
      REQUIRE_THROWS(hopshell.build(h.x.data(), h.y.data(), h.z.data()));
      s.session.end();
   }
}

TEST_CASE("WaterMC-Acceptance-Ratio", "[ff][watermc][L4]")
{
   // The acceptance ratio of a hop, from energies found apart from it. With one
   // candidate it is exp(-dU/kT) times the ratio of the proposals. With more,
   // it is the ratio of the Rosenbluth weights of the new site and of the old
   // one, the latter with the others of the hop back drawn from the part the
   // water leaves, times the ratio of the proposals of the chosen candidate.
   //
   // With m orientations, the weight of each site is exp(-(U - uc)/kT) times
   // the mean of exp(-u/kT) over its orientations, of which the cheap energy uc
   // of the one kept, and of the old site in place, are found again from the
   // multipoles rotated at the candidate, times the factor s of the cheap
   // energy. With g positions of each try, the mean runs over the g positions,
   // each of which is recorded, the old site first among its own.
   const double eps_u = testGetEps(2.0e-3, 1.0e-6);
   const double eps_c = 1.0e-3;
   const struct
   {
      int k, g, m;
      double s;
      const char* polar;
   } kgm[] = {{1, 1, 1, 1, "off"}, {4, 1, 1, 1, "off"}, {1, 1, 6, 1, "off"}, {4, 1, 6, 1, "2.0"}, {1, 3, 1, 1, "off"},
      {2, 3, 4, 0.7, "on"}};
   for (const auto& p : kgm) {
      const int k = p.k, ng = p.g, m = p.m;
      const double sc = p.s;
      CAPTURE(k, ng, m, sc);
      Setup s(kMd,
         "integrator verlet\nwater-mc-moves 1 1 1\nwater-mc-tries " + std::to_string(k) + " " + std::to_string(ng)
            + "\nwater-mc-orient " + std::to_string(m) + "\nwater-mc-cheap 5.0 " + std::to_string(sc)
            + "\nwater-mc-dpolar " + p.polar + "\n");
      const double kt = units::gasconst * bath::kelvin;
      REQUIRE(kt > 0);
      energy(calc::energy);
      auto& shell = hopshell;
      int nkind[3] = {0, 0, 0};
      // the log likelihood of the positions kept by their cheap weights over
      // that by uniform chances, which is positive for a draw by the weights
      // and negative for a uniform one
      double llr = 0;
      const int nhop = ng > 1 ? 16 : 6;
      for (int hop = 0; hop < nhop; ++hop) {
         CAPTURE(hop);
         REQUIRE_FALSE(hopOnce(1, -1));
         const auto h = waterMcLastHop;
         const int w = h.water;
         const WaterPart src = h.kind == WaterHop::IN ? WaterPart::RESERVOIR : WaterPart::SITE;
         const WaterPart dst = h.kind == WaterHop::OUT ? WaterPart::RESERVOIR : WaterPart::SITE;
         ++nkind[(int)h.kind];

         // the candidates of the hop in the part it reaches, the others of the
         // hop back in the part it leaves
         REQUIRE(shell.partOfWater(w) == src);
         REQUIRE(h.fwd.size() == (size_t)k);
         REQUIRE(h.rev.size() == (size_t)(k - 1));
         const auto vdst = shell.voids(w, dst).v, vsrc = shell.voids(w, src).v;
         for (const auto& c : h.fwd)
            REQUIRE(std::binary_search(vdst.begin(), vdst.end(), c.v));
         for (const auto& c : h.rev)
            REQUIRE(std::binary_search(vsrc.begin(), vsrc.end(), c.v));
         REQUIRE(h.pick >= 0);
         REQUIRE(h.fwd[h.pick].clear);

         // the energies, found again
         std::vector<grad_prec> g;
         const double uold = freshEnergy(g);
         REQUIRE(std::fabs(h.uold - uold) < eps_u);
         for (const auto* set : {&h.fwd, &h.rev})
            for (const auto& c : *set)
               if (c.clear)
                  REQUIRE(std::fabs(c.u - candidateEnergy(w, c)) < eps_u);

         // the cheap terms: none with one orientation and one position; else
         // the cheap energies of the orientations kept and of the old site,
         // each among the m of its position, so the term of the position is
         // at least exp(-uc/kT)/m, and with g positions the term of the try is
         // the mean of those of its positions
         if (m == 1 and ng == 1) {
            REQUIRE(h.ucold == 0);
            REQUIRE(h.lnwold == 0);
            REQUIRE(h.lnwoldpos.empty());
            for (const auto* set : {&h.fwd, &h.rev})
               for (const auto& c : *set)
                  REQUIRE((c.uc == 0 and c.lnw == 0 and c.lnwpos.empty()));
         } else {
            REQUIRE(std::fabs(h.ucold - cheapInPlace(w)) < eps_c);
            const double lnwown = ng == 1 ? h.lnwold : h.lnwoldpos.at(0);
            REQUIRE(lnwown >= -h.ucold / kt - std::log(m) - 1.0e-9);
            if (ng == 1) {
               REQUIRE(h.lnwoldpos.empty());
            } else {
               REQUIRE(h.lnwoldpos.size() == (size_t)ng);
               REQUIRE(std::fabs(h.lnwold - logMeanExp(h.lnwoldpos)) < 1.0e-9);
            }
            for (const auto* set : {&h.fwd, &h.rev})
               for (const auto& c : *set) {
                  if (ng > 1) {
                     REQUIRE(c.lnwpos.size() == (size_t)ng);
                     if (c.clear) {
                        REQUIRE(c.pickpos >= 0);
                        REQUIRE(c.pickpos < ng);
                        REQUIRE(std::isfinite(c.lnwpos[c.pickpos]));
                        int nclear = 0;
                        for (double l : c.lnwpos)
                           nclear += std::isfinite(l) ? 1 : 0;
                        const double lse = logMeanExp(c.lnwpos) + std::log(ng);
                        llr += (c.lnwpos[c.pickpos] - lse) + std::log(nclear);
                     }
                  } else {
                     REQUIRE(c.pickpos == -1);
                  }
                  if (not c.clear)
                     continue;
                  REQUIRE(std::fabs(c.uc - candidateCheap(w, c)) < eps_c);
                  const double floor = -c.uc / kt - std::log(m) - 1.0e-9;
                  if (ng == 1) {
                     REQUIRE(c.lnwpos.empty());
                     REQUIRE(c.lnw >= floor);
                  } else {
                     // the position kept is one of the g
                     REQUIRE(std::fabs(c.lnw - logMeanExp(c.lnwpos)) < 1.0e-9);
                     REQUIRE(c.lnwpos[c.pickpos] >= floor);
                  }
               }
         }

         // the ratio, from the energies of the hop, each relative to that of
         // the old site as the hop takes it
         const double pr = waterMcProposalRatio(shell, h.kind, w, h.fwd[h.pick].v);
         auto lw = [&](double u, double uc, double lnw) { return -((u - h.uold) - uc) / kt + lnw; };
         double lref = lw(h.uold, h.ucold, h.lnwold);
         for (const auto* set : {&h.fwd, &h.rev})
            for (const auto& c : *set)
               if (c.clear)
                  lref = std::max(lref, lw(c.u, c.uc, c.lnw));
         double wnew = 0, wold = std::exp(lw(h.uold, h.ucold, h.lnwold) - lref);
         for (const auto& c : h.fwd)
            wnew += c.clear ? std::exp(lw(c.u, c.uc, c.lnw) - lref) : 0;
         for (const auto& c : h.rev)
            wold += c.clear ? std::exp(lw(c.u, c.uc, c.lnw) - lref) : 0;
         REQUIRE(std::fabs(h.lnratio - std::log(wnew / wold * pr)) < 1.0e-9);

         // with one candidate, from energies found apart from the hop
         if (k == 1 and ng == 1 and m == 1) {
            const double unew = candidateEnergy(w, h.fwd[0]);
            REQUIRE(std::fabs(h.lnratio - (-(unew - uold) / kt + std::log(pr))) < eps_u / kt);
         }
      }
      REQUIRE(nkind[0] + nkind[1] + nkind[2] == nhop);
      if (ng > 1) {
         CAPTURE(llr);
         REQUIRE(llr > 0);
      }
      s.session.end();
   }
}

TEST_CASE("WaterMC-Screen-Ratio", "[ff][watermc][L4]")
{
   // The screen of a hop, found again from its cheap terms, with weighted voids
   // and unequal chances of the kinds. Found in the structure after the hop
   // from the same sites with their parts exchanged, that of the hop back is
   // the inverse, without which the sampling would not be exact.
   const double none = -std::numeric_limits<double>::infinity();
   const double band = 1.5;
   auto lnS = [&](const WaterShell& shell, WaterHop kind, int w, const std::vector<std::pair<int, double>>& to,
                 const std::vector<std::pair<int, double>>& from) {
      // each site by the chance to draw its voxel, in the hop and in the hop
      // back, which is the first of from
      std::vector<double> lnew, lold;
      for (const auto& t : to)
         lnew.push_back(
            std::isfinite(t.second) ? t.second + std::log(waterMcProposalRatio(shell, kind, w, t.first)) : none);
      const double gold = shell.weight(w, from[0].first);
      for (const auto& t : from)
         lold.push_back(std::isfinite(t.second) ? t.second + std::log(gold / shell.weight(w, t.first)) : none);
      return logMeanExp(lnew) - logMeanExp(lold);
   };
   int nkind[3] = {0, 0, 0}, nweighted = 0, ncut = 0;
   for (const char* set : {"water-mc-tries 1 1\nwater-mc-orient 6\n", "water-mc-tries 3 4\nwater-mc-orient 4\n"}) {
      CAPTURE(set);
      Setup s(kMd,
         std::string("integrator verlet\nrandomseed 11\nwater-mc-hbond 5 2.8\nwater-mc-moves 2 1 2\n")
            + "water-mc-screen 1.5\n" + set);
      auto& shell = hopshell;
      energy(calc::energy);
      for (int hop = 0; hop < 12; ++hop) {
         CAPTURE(hop);
         REQUIRE_FALSE(hopOnce(1, -1));
         const auto h = waterMcLastHop;
         const int w = h.water;
         HostXyz xyz;
         shell.build(xyz.x.data(), xyz.y.data(), xyz.z.data());
         const int vold = shell.voxelOfWater(w), vnew = h.fwd[h.pick].v;
         std::vector<std::pair<int, double>> to, from(1, {vold, h.lnwold});
         for (const auto& c : h.fwd)
            to.push_back({c.v, c.clear ? c.lnw : none});
         for (const auto& c : h.rev)
            from.push_back({c.v, c.clear ? c.lnw : none});
         const double l = lnS(shell, h.kind, w, to, from);
         const double want = l > 0 ? std::max(l - band, 0.0) : std::min(l + band, 0.0);
         REQUIRE(std::fabs(h.lnscreen - want) < 1.0e-9 * (1 + std::fabs(l)));
         ++nkind[(int)h.kind];
         for (const auto* set : {&to, &from})
            for (const auto& t : *set)
               nweighted += std::isfinite(t.second) and shell.weight(w, t.first) != shell.weight(w, vold);
         ncut += want != 0;

         xyz.hop(shell, w, vnew);
         REQUIRE(shell.voxelOfWater(w) == vnew);
         const WaterHop back =
            h.kind == WaterHop::OUT ? WaterHop::IN : (h.kind == WaterHop::IN ? WaterHop::OUT : h.kind);
         std::swap(to[h.pick], to[0]);
         REQUIRE(std::fabs(lnS(shell, back, w, from, to) + l) < 1.0e-9 * (1 + std::fabs(l)));
         xyz.restore(shell);
      }
      s.session.end();
   }
   for (int k = 0; k < 3; ++k)
      REQUIRE(nkind[k] > 0);
   REQUIRE(nweighted > 5);
   REQUIRE(ncut > 5);
}

TEST_CASE("WaterMC-Screen-Skips-Energies", "[ff][watermc][L4]")
{
   // A hop screened out finds no full energy and leaves the step alone. The
   // screen is on unless it is turned off, or the hops find no cheap energy.
   const struct
   {
      const char* keys;
      bool on;
   } runs[] = {
      {"water-mc-orient 4\n", true},
      {"water-mc-orient 4\nwater-mc-screen on\n", true},
      {"water-mc-orient 4\nwater-mc-screen 0\n", true},
      {"water-mc-orient 4\nwater-mc-screen off\n", false},
      {"water-mc-screen 0\n", false},
   };
   TestRemoveFileOnExit ferr("g3.err"); // prterr writes the coordinates before a solver throws
   for (const auto& r : runs) {
      CAPTURE(r.keys);
      Setup s(kMd, std::string("integrator verlet\npolar-predict\nrandomseed 7\n") + r.keys);
      for (int i = 0; i < 4; ++i)
         energy(calc::v4);
      const State before;
      waterMcForce = 0;
      // no solve converges, so a hop that finds a full energy counts as failed
      const double eps = polpot::poleps;
      polpot::poleps = 0;
      for (int k = 0; k < 400 and waterMcCount.nscreen == 0 and waterMcCount.nfail < 8; ++k)
         waterMonte(1);
      polpot::poleps = eps;
      REQUIRE(waterMcCount.nscreen == (r.on ? 1 : 0));
      REQUIRE(waterMcCount.nacc + waterMcCount.nreject == 0);
      requireSame(State(), before);

      // no hop is screened when its outcome is forced
      for (int k = 0; k < 4; ++k)
         REQUIRE_FALSE(hopOnce(1, -1));
      REQUIRE(waterMcCount.nscreen == (r.on ? 1 : 0));
      if (not r.on)
         REQUIRE(waterMcLastHop.lnscreen == 0);
      requireSame(State(), before);
      s.session.end();
   }
}

TEST_CASE("WaterMC-Hop-Back-Last", "[ff][watermc][L4]")
{
   // The energies of the others of the hop back are found only if the hop passes
   // without them, which they can only lower the ratio of: it is then the ratio
   // of the candidates to the old site alone. An accepted hop has them all, one
   // the screen favored included.
   for (const char* cheap : {"", "water-mc-orient 4\nwater-mc-screen 0\n"}) {
      CAPTURE(cheap);
      Setup s(kMd,
         std::string("integrator verlet\npolar-predict\nrandomseed 5\nwater-mc-moves 1 1 1\nwater-mc-tries 3 1\n")
            + cheap);
      const double kt = units::gasconst * bath::kelvin;
      for (int i = 0; i < 4; ++i)
         energy(calc::v4);
      auto& shell = hopshell;
      const bool screened = *cheap;
      int nwithout = 0, nwith = 0;
      waterMcForce = 0;
      for (int k = 0; k < 800 and (nwithout < 6 or nwith < 6); ++k) {
         const auto c = waterMcCount;
         HostXyz xyz; // the structure the hop starts from
         waterMonte(1);
         if (waterMcCount.nacc + waterMcCount.nreject == c.nacc + c.nreject)
            continue;
         const auto h = waterMcLastHop;
         int nfound = 0, nclear = 0;
         for (const auto& r : h.rev) {
            nclear += r.clear;
            nfound += r.clear and r.u != 0;
         }
         if (nclear == 0)
            continue;
         if (waterMcCount.nacc > c.nacc or nfound > 0) {
            REQUIRE(nfound == nclear);
            nwith += waterMcCount.nacc > c.nacc and (not screened or h.lnscreen < 0);
            continue;
         }
         shell.build(xyz.x.data(), xyz.y.data(), xyz.z.data());
         std::vector<double> lnew;
         for (const auto& f : h.fwd)
            lnew.push_back(f.clear ? -((f.u - h.uold) - (f.uc - h.ucold)) / kt + f.lnw - h.lnwold
                                   : -std::numeric_limits<double>::infinity());
         const double without = logMeanExp(lnew) + std::log((double)h.fwd.size())
            + std::log(waterMcProposalRatio(shell, h.kind, h.water, h.fwd[h.pick].v));
         REQUIRE(std::fabs(h.lnratio - without) < 1.0e-9 * (1 + std::fabs(without)));
         REQUIRE(h.lnratio < h.lnscreen);
         ++nwithout;
      }
      CAPTURE(nwithout, nwith);
      REQUIRE(nwithout >= 6);
      REQUIRE(nwith >= 1);

      // and all of them when the outcome is forced
      REQUIRE_FALSE(hopOnce(1, -1));
      for (const auto& r : waterMcLastHop.rev)
         REQUIRE((not r.clear or r.u != 0));
      s.session.end();
   }
}

TEST_CASE("WaterMC-Warm-Energies", "[ff][watermc][L4]")
{
   // The energies of a hop, whose solves start from the dipoles of the step,
   // against solves from the direct guess, at the default POLAR-EPS. The change
   // of the energy that decides a hop may not lean to either side by more than
   // that leaves.
   Setup s(kMd, "integrator verlet\npolar-predict\nrandomseed 3\nwater-mc-tries 2 1\n");
   const double eps = polpot::poleps;
   polpot::poleps = 1.0e-6;
   for (int i = 0; i < 4; ++i)
      energy(calc::v4);
   REQUIRE(nualt > 0);
   double sum = 0;
   int num = 0;
   for (int hop = 0; hop < 8; ++hop) {
      REQUIRE_FALSE(hopOnce(1, -1));
      const auto h = waterMcLastHop;
      std::vector<grad_prec> g;
      const double uold = freshEnergy(g);
      for (const auto* set : {&h.fwd, &h.rev}) {
         for (const auto& c : *set) {
            if (not c.clear)
               continue;
            const double d = (c.u - h.uold) - (candidateEnergy(h.water, c) - uold);
            REQUIRE(std::fabs(d) < testGetEps(1.0e-2, 5.0e-3));
            sum += d;
            ++num;
         }
      }
   }
   CAPTURE(num, sum / num);
   REQUIRE(num > 8);
   REQUIRE(std::fabs(sum / num) < 3.0e-3);
   polpot::poleps = eps;
   s.session.end();
}

TEST_CASE("WaterMC-Reject-Restores", "[ff][watermc][L4]")
{
   // A rejected hop puts back the coordinates, the velocities, the energy, the
   // forces, the dipoles and the predictor history, after the energies of all
   // of its candidates.
   for (const char* cheap :
      {"water-mc-tries 4 1\n", "water-mc-tries 4 1\nwater-mc-orient 6\n",
         "water-mc-tries 4 3\nwater-mc-orient 6\nwater-mc-cheap 5.0 0.7\n", kDefault}) {
      CAPTURE(cheap);
      Setup s(kMd, std::string("integrator verlet\npolar-predict\n") + cheap);
      for (int i = 0; i < 4; ++i)
         energy(calc::v4);
      REQUIRE(esum_epoch == xyz_epoch);
      const State before;
      REQUIRE_FALSE(hopOnce(1, -1));
      REQUIRE(esum_epoch == xyz_epoch);
      requireSame(State(), before);
      s.session.end();
   }
   // the hops end with the run, so a later case that steps the lambda windows
   // without a system does not try one
   REQUIRE_FALSE(waterMcOn());
}

TEST_CASE("WaterMC-Failed-Solve", "[ff][watermc][L4]")
{
   // A hop is given up, and the step put back, if the dipoles do not converge,
   // and no atom is wiggled for it. Any other error goes on to stop the run.
   TestRemoveFileOnExit ferr("g3.err"); // prterr writes the coordinates before a solver throws
   for (const char* keys : {"", "induce-wiggle\n"}) {
      CAPTURE(keys);
      Setup s(kMd, std::string("integrator verlet\npolar-predict\nwater-mc-tries 2 1\n") + keys);
      for (int i = 0; i < 4; ++i)
         energy(calc::v4);
      const State before;

      const double eps = polpot::poleps;
      polpot::poleps = 0; // no solve converges
      for (int k = 0; k < 200 and waterMcCount.nfail == 0; ++k)
         waterMonte(1);
      polpot::poleps = eps;
      REQUIRE(waterMcCount.nfail == 1);
      REQUIRE(waterMcCount.nacc == 0);
      REQUIRE(waterMcCount.nreject == 0);
      requireSame(State(), before);
      REQUIRE_FALSE(hopOnce(1, -1));
      requireSame(State(), before);

      // nothing converges from these dipoles of the step, but does without them
      const std::vector<real> bad(3 * n, std::numeric_limits<real>::quiet_NaN());
      for (auto* u : {udalt_00, udalt_01, udalt_02, udalt_03, udalt_04})
         darray::copyin(g::q0, n, u, bad.data());
      waitFor(g::q0);
      REQUIRE_FALSE(hopOnce(1, -1));
      REQUIRE(std::isfinite(waterMcLastHop.uold));
      REQUIRE(waterMcCount.nfail == 1);

      const int bsorder = epme_unit->bsorder;
      epme_unit->bsorder = 3; // no window has so few points
      REQUIRE_THROWS_AS(hopOnce(1, -1), FatalError);
      epme_unit->bsorder = bsorder;
      REQUIRE(waterMcCount.nfail == 1);
      s.session.end();
   }
}

TEST_CASE("WaterMC-Failed-Last-Solve", "[ff][watermc][L4]")
{
   // An accepted hop whose dipoles converge from those of the step, but not
   // from the direct guess its forces and the next steps start from, is given
   // up, and the step put back with the forces the integrator holds. A target
   // that the solves reach only near their limit of 100 iterations tells the
   // two starts apart, which takes double precision.
   if (sizeof(real) < sizeof(double))
      return;
   TestRemoveFileOnExit ferr("g3.err");
   for (const char* keys : {"integrator verlet\n", "integrator respa\nrespa-inner 4\n"}) {
      CAPTURE(keys);
      Setup s(kMd, std::string("polar-predict\nrandomseed 11\n") + keys);
      const bool respa = std::string(keys).find("respa") != std::string::npos;
      const double eps = polpot::poleps;
      int nlast = 0;
      // the target goes down from one where every solve converges
      for (int k = 0; k < 40 and nlast < 2; ++k) {
         CAPTURE(k);
         polpot::poleps = eps;
         mdRefreshForces();
         for (int i = 0; i < 4; ++i)
            energy(calc::v4);
         const State before;
         const auto fast = respa ? grab1(gx1) : grab1(gx), slow = respa ? grab1(gx2) : grab1(gx);

         polpot::poleps = std::pow(10.0, -90.0 - 0.3 * k);
         polpot::politer = 1000;
         waterMcForce = 1;
         waterMcLastHop = WaterMcHop();
         const auto c = waterMcCount;
         for (int i = 0; i < 20 and waterMcCount.nacc == c.nacc and waterMcCount.nfail == c.nfail; ++i)
            waterMonte(1);
         polpot::poleps = eps;
         if (waterMcCount.nfail == c.nfail or waterMcLastHop.pick < 0)
            continue;

         ++nlast;
         State after;
         // found again, from the same coordinates
         for (size_t i = 0; i < before.vir.size(); ++i)
            REQUIRE(std::fabs(toFloatingPoint<double>(after.vir[i]) - toFloatingPoint<double>(before.vir[i])) < 1.0e-4);
         after.vir = before.vir;
         after.hcvir = before.hcvir;
         requireSame(after, before);
         REQUIRE(gradDiff(respa ? grab1(gx1) : grab1(gx), fast) < 1.0e-5);
         REQUIRE(gradDiff(respa ? grab1(gx2) : grab1(gx), slow) < 1.0e-5);
      }
      REQUIRE(nlast == 2);
      s.session.end();
   }
}

TEST_CASE("WaterMC-Reject-Keeps-CV-Flag", "[ff][watermc][L4]")
{
   // A CV set of the waters within 7 A of a water on the rim of the site,
   // placed against that water (its first atom). The candidates of a hop carry
   // a water of the set across the site or the reservoir, many of them past
   // the limit of 8.32 A from it in the 18.643 A cube; a rejected hop leaves
   // the flag of colvarCheckWrap down, since the system never goes there.
   const double a = 18.643;
   std::vector<std::array<double, 3>> p;
   std::vector<int> type;
   {
      std::ifstream in(TINKER9_DIRSTR "/test/file/g3/g3.xyz");
      std::string line;
      std::getline(in, line);
      int na = std::stoi(line);
      for (int k = 0; k < na and std::getline(in, line); ++k) {
         std::istringstream ss(line);
         int idx, t;
         std::string name;
         std::array<double, 3> r;
         ss >> idx >> name >> r[0] >> r[1] >> r[2] >> t;
         p.push_back(r);
         type.push_back(t);
      }
   }
   REQUIRE(p.size() == 107);
   auto dist = [&](const std::array<double, 3>& u, const std::array<double, 3>& v) {
      double d2 = 0;
      for (int i = 0; i < 3; ++i) {
         double d = u[i] - v[i];
         d -= a * std::round(d / a);
         d2 += d * d;
      }
      return std::sqrt(d2);
   };
   // the center of the ligand, atoms 1-20, as the site sphere takes it
   std::array<double, 3> lc = {0, 0, 0};
   for (int k = 0; k < 20; ++k)
      for (int i = 0; i < 3; ++i) {
         double d = p[k][i] - p[0][i];
         lc[i] += (d - a * std::round(d / a)) / 20;
      }
   for (int i = 0; i < 3; ++i)
      lc[i] += p[0][i];
   std::vector<int> oxygen;
   for (size_t k = 0; k < p.size(); ++k)
      if (type[k] == 401)
         oxygen.push_back(k);
   int rim = -1;
   for (int o : oxygen)
      if (dist(p[o], lc) < 6.0 and (rim < 0 or dist(p[o], lc) > dist(p[rim], lc)))
         rim = o;
   REQUIRE(rim >= 0);
   std::string set = "cv-atoms grp " + std::to_string(-(rim + 1)) + " " + std::to_string(rim + 3) + "\n";
   int nset = 1;
   for (int o : oxygen)
      if (o != rim and dist(p[o], p[rim]) < 7.0) {
         set += "cv-atoms grp " + std::to_string(-(o + 1)) + " " + std::to_string(o + 3) + "\n";
         ++nset;
      }
   CAPTURE(rim + 1, dist(p[rim], lc), nset);
   REQUIRE(nset >= 4);

   Setup s(kMd,
      "integrator verlet\nwater-mc-tries 8 1\nrandomseed 11\n" + set
         + "cv-atoms lig -1 20\ncv d distance grp lig\nrestrain-cv d 1.0 0.0 100.0 on\n");
   REQUIRE(colvar.nmc == nset);
   for (int i = 0; i < 4; ++i)
      energy(calc::v4);
   REQUIRE_NOTHROW(colvarCheckWrap());
   for (int i = 1; i <= 20; ++i)
      REQUIRE_FALSE(hopOnce(i, -1));
   REQUIRE_NOTHROW(colvarCheckWrap());
   s.session.end();
}

TEST_CASE("WaterMC-Accept-Consistent", "[ff][watermc][L4]")
{
   // An accepted hop moves one water as a rigid body and turns its velocities
   // with it. The energy is that of the new structure, the forces the
   // integrator holds are found again, and the predictor starts over.
   const double eps = testGetEps(1.0e-5, 1.0e-6);
   const double eps_g = testGetEps(1.0e-4, 1.0e-6);
   for (const char* intg : {"verlet", "respa"}) {
      CAPTURE(intg);
      Setup s(kMd, std::string("integrator ") + intg + "\npolar-predict\nwater-mc-tries 4 1\n");
      for (int i = 0; i < 4; ++i)
         energy(calc::v4);
      REQUIRE(nualt > 0);
      const State before;
      REQUIRE(hopOnce(1, 1));
      const State after;

      // one water, moved as a whole
      const auto moved = movedAtoms(before, after);
      REQUIRE(moved.size() == 3);
      for (int i : moved)
         for (int j : moved)
            REQUIRE(std::fabs(dist(after, i, j) - dist(before, i, j)) < 1.0e-9);

      // its center of mass velocity and kinetic energy kept
      double pb[3] = {0, 0, 0}, pa[3] = {0, 0, 0}, kb = 0, ka = 0;
      for (int i : moved) {
         const double m = atomid::mass[i];
         pb[0] += m * before.vx[i], pb[1] += m * before.vy[i], pb[2] += m * before.vz[i];
         pa[0] += m * after.vx[i], pa[1] += m * after.vy[i], pa[2] += m * after.vz[i];
         kb += m * (before.vx[i] * before.vx[i] + before.vy[i] * before.vy[i] + before.vz[i] * before.vz[i]);
         ka += m * (after.vx[i] * after.vx[i] + after.vy[i] * after.vy[i] + after.vz[i] * after.vz[i]);
      }
      for (int k = 0; k < 3; ++k)
         REQUIRE(std::fabs(pa[k] - pb[k]) < 1.0e-9);
      REQUIRE(std::fabs(ka - kb) < 1.0e-9 * kb);

      // the energy of the new structure, which is current
      REQUIRE(esum_epoch == xyz_epoch);
      const double eacc = esum;
      const LmdaStepState lacc;
      std::vector<grad_prec> gref;
      LmdaStepState lref;
      COMPARE_REALS(eacc, freshEnergy(gref, &lref), eps);
      // the lambda derivatives a step would leave, which an energy call alone
      // does not find
      REQUIRE(use_dlmda);
      REQUIRE(lref.e1 != 0);
      COMPARE_REALS(lacc.e1, lref.e1, eps);
      COMPARE_REALS(lacc.e2, lref.e2, eps);
      for (int i = 0; i < nlmdaterm; ++i) {
         COMPARE_REALS(lacc.t1[i], lref.t1[i], eps);
         COMPARE_REALS(lacc.t2[i], lref.t2[i], eps);
      }

      // the predictor starts over at the new structure
      REQUIRE(nualt == 0);

      if (std::string(intg) == "verlet") {
         REQUIRE(gradDiff(gradient(), gref) < eps_g);
      } else {
         // the fast and slow forces RESPA starts the next step from
         auto f1 = grab1(gx1), f2 = grab1(gx2);
         {
            InducedTrial trial(InducedTrial::History::BYPASS);
            RespaIntegrator::KickOff();
         }
         REQUIRE(gradDiff(grab1(gx1), f1) < eps_g);
         REQUIRE(gradDiff(grab1(gx2), f2) < eps_g);
      }
      s.session.end();
   }
}

TEST_CASE("WaterMC-Integrators", "[ff][watermc][L4]")
{
   // Every supported integrator carries on from a hop accepted after each step.
   struct Run
   {
      const char* name;
      const char* keys;
      double atm;
      std::function<BasicIntegrator*()> make;
   };
   const ThermostatEnum bussi = ThermostatEnum::BUSSI;
   const Run runs[] = {
      {"verlet", "integrator verlet\n", 0.,
         [=] { return (BasicIntegrator*)new VerletIntegrator(bussi, BarostatEnum::NONE); }},
      {"respa", "integrator respa\nrespa-inner 4\n", 0.,
         [=] { return (BasicIntegrator*)new RespaIntegrator(bussi, BarostatEnum::NONE); }},
      // the barostat is left out of the keys, since the session's own
      // integrator and this one would both own the Monte Carlo buffers
      {"respa montecarlo", "integrator respa\nrespa-inner 4\n", 1.,
         [=] { return (BasicIntegrator*)new RespaIntegrator(bussi, BarostatEnum::MONTECARLO); }},
      // a box move every step, then a hop by the cheap energy, which reads the
      // box and the multipoles the move left
      {"verlet montecarlo cheap", "integrator verlet\nvolume-trial 1\nwater-mc-orient 4\nwater-mc-cheap 5.0 0.7\n", 1.,
         [=] { return (BasicIntegrator*)new VerletIntegrator(bussi, BarostatEnum::MONTECARLO); }},
      {"stochastic", "integrator stochastic\n", 0., [] { return (BasicIntegrator*)new StochasticIntegrator; }},
      {"lp2022", "integrator verlet\nbarostat langevin\n", 1., [] { return (BasicIntegrator*)new LP22Integrator(1); }},
      {"nhc2006", "integrator verlet\nbarostat nhc06\n", 1., [] { return (BasicIntegrator*)new Nhc06Integrator(1); }},
   };

   for (const auto& r : runs) {
      CAPTURE(r.name);
      Setup s(kMd, std::string(r.keys) + "water-mc-tries 3 1\n", r.atm);
      {
         std::unique_ptr<BasicIntegrator> intg(r.make());
         for (int istep = 1; istep <= 3; ++istep) {
            CAPTURE(istep);
            intg->dynamic(istep, 0.001);
            REQUIRE(hopOnce(istep, 1));
            REQUIRE(std::isfinite(esum));
         }
         intg->dynamic(4, 0.001);
         energy(calc::energy);
         REQUIRE(std::isfinite(esum));
      }
      s.session.end();
   }
}

TEST_CASE("WaterMC-Lambda-Phases", "[ff][watermc][L4]")
{
   // Under OST, ABF and metadynamics the hops are tried in every phase of the
   // sample interval, the one in which lambda moves as well as those in which
   // it is held.
   for (const char* mode : {"ost", "abf", "meta"}) {
      CAPTURE(mode);
      Setup s(kMd,
         std::string("integrator verlet\nlambda-sample held\nlambda-interval 40\nlambda-eqratio 0.25 0.25\n"
                     "lambda-mode ")
            + mode + "\n");
      REQUIRE((use_ost or use_abf or use_meta));
      REQUIRE(lmdaintv == 40);
      REQUIRE(lmdanpa == 10);
      REQUIRE(lmdanpb == 10);
      energy(calc::v4);
      waterMcForce = -1;

      auto tries = [](int first, int last) {
         const int n0 = waterMcCount.ntry;
         for (int istep = first; istep <= last; ++istep)
            waterMonte(istep);
         return waterMcCount.ntry - n0;
      };
      REQUIRE(tries(1, 10) == 10);
      REQUIRE(tries(11, 20) == 10);
      REQUIRE(tries(21, 40) == 20);
      REQUIRE(tries(41, 50) == 10);
      s.session.end();
   }
}

TEST_CASE("WaterMC-Lambda-Methods", "[ff][watermc][L4]")
{
   // An accepted hop leaves what a step leaves for the next one, under every
   // way the lambda is sampled, with the predictor of the induced dipoles on:
   // the energy, the forces, the lambda derivatives and the bias, and the
   // induced dipoles of the new structure, from a gradient call of the step's
   // version, and a predictor that starts over.
   //
   // The bias force of OST is the gradient of dU/dlambda times about -8 here,
   // so two solves of the induced dipoles give forces up to 0.006 apart, where
   // leaving the bias force out is 114 off; the noise of dU/dlambda carries
   // into the bias as well.
   const double eps = testGetEps(1.0e-5, 1.0e-6);
   const double eps_l = testGetEps(1.0e-3, 1.0e-6);
   const double eps_u = testGetEps(1.0e-3, 1.0e-6);
   const struct
   {
      const char* name;
      const char* keys;
      double eps_g;
   } runs[] = {
      {"fixed", "", 1.0e-4},
      {"ti", "lambda-mode ti\nlambda-window 0.9\n", 1.0e-4},
      {"fep", "lambda-mode fep\nlambda-window 0.9\nlambda-window 0.8\n", 1.0e-4},
      {"abf", "lambda-mode abf\nlambda-sample held\nlambda-interval 40\nlambda-eqratio 0.25 0.25\n", 1.0e-4},
      {"ost", "lambda-mode ost\nlambda-sample held\nlambda-interval 40\nlambda-eqratio 0.25 0.25\n", 2.0e-2},
      {"meta", "lambda-mode meta\nlambda-sample held\nlambda-interval 40\nlambda-eqratio 0.25 0.25\n", 1.0e-4},
   };
   for (const auto& r : runs) {
      CAPTURE(r.name);
      Setup s(kMd, std::string("integrator verlet\npolar-predict\nwater-mc-tries 3 1\n") + r.keys);
      REQUIRE(use_dlmda);
      REQUIRE(polpred != UPred::NONE);
      const std::string name = r.name;
      REQUIRE(use_ti == (name == "ti"));
      REQUIRE(use_fep == (name == "fep"));
      REQUIRE(use_abf == (name == "abf"));
      REQUIRE(use_ost == (name == "ost"));
      REQUIRE(use_meta == (name == "meta"));

      // a bias that is not zero, as in a run that has deposited some
      energy(calc::v4);
      if (use_abf) {
         // data in every bin, so no bin needs to be filled
         for (int i = 1; i <= nlmda; ++i)
            testSetLmdaBin(i, 30.0 * (double)(i - 1) * wlmda);
      } else if (use_ost) {
         hbias = 2.0;
         lmdaavg = lambda;
         dedlavg = dedl;
         ostDeposit(1);
      } else if (use_meta) {
         hbias = 2.0;
         // two widths off, inside the cutoff, so the bias has a slope here
         lmdaavg = lambda - 2.0 * wlhist;
         metaDeposit(1);
      }
      for (int i = 0; i < 4; ++i)
         energy(calc::v1);
      if (use_abf)
         REQUIRE(bostlmda != 0);
      if (use_ost or use_meta)
         REQUIRE(bgbias != 0);
      if (use_meta)
         REQUIRE(bdgdl != 0);
      REQUIRE(nualt > 0);

      // a step in the phase of the sample interval in which OST, ABF and
      // metadynamics move lambda
      const State before;
      REQUIRE(hopOnce(1, 1));
      const State after;
      REQUIRE(movedAtoms(before, after).size() == 3);
      REQUIRE(esum_epoch == xyz_epoch);
      REQUIRE(nualt == 0);
      const double eacc = esum;
      const auto gacc = gradient();
      const LmdaStepState lacc;

      double eref;
      std::vector<grad_prec> gref;
      std::vector<real> uref;
      LmdaStepState lref;
      {
         InducedTrial trial(InducedTrial::History::BYPASS);
         nblistRefresh();
         energy(calc::v1);
         eref = esum;
         gref = gradient();
         uref = grab3(uind);
         lref = LmdaStepState();
         darray::copyin(g::q0, n, gx, after.gx.data());
         darray::copyin(g::q0, n, gy, after.gy.data());
         darray::copyin(g::q0, n, gz, after.gz.data());
         waitFor(g::q0);
         lacc.restore();
         esum = eacc;
      }
      COMPARE_REALS(eacc, eref, eps);
      REQUIRE(gradDiff(gacc, gref) < r.eps_g);
      REQUIRE(lref.e1 != 0);
      REQUIRE(lref.e2 != 0);
      COMPARE_REALS(lacc.e1, lref.e1, eps_l);
      COMPARE_REALS(lacc.e2, lref.e2, eps_l);
      for (int i = 0; i < nlmdaterm; ++i) {
         COMPARE_REALS(lacc.t1[i], lref.t1[i], eps_l);
         COMPARE_REALS(lacc.t2[i], lref.t2[i], eps_l);
      }
      for (int i = 0; i < 5; ++i)
         COMPARE_REALS(lacc.bias[i], lref.bias[i], eps_l);
      double du = 0;
      for (size_t i = 0; i < uref.size(); ++i)
         du = std::max(du, (double)std::fabs(after.uind[i] - uref[i]));
      REQUIRE(du < eps_u);
      s.session.end();
   }
}

TEST_CASE("WaterMC-Lambda-Dynamics", "[ff][watermc][L4]")
{
   // Dynamics with the induced dipoles predicted runs on through a hop
   // accepted at every step, under a fixed lambda, ABF, OST and metadynamics,
   // which move lambda between the hops, in every phase of the sample interval.
   // The hop after the run leaves the energy, the forces, and the lambda
   // derivatives and the bias of the new structure, as in Lambda-Methods.
   const double eps = testGetEps(1.0e-5, 1.0e-6);
   const double eps_l = testGetEps(1.0e-3, 1.0e-6);
   const double eps_g = testGetEps(2.0e-2, 1.0e-6);
   const struct
   {
      const char* name;
      const char* keys;
   } runs[] = {
      {"fixed", ""},
      {"abf", "lambda-mode abf\nlambda-sample held\nlambda-interval 4\n"},
      {"ost", "lambda-mode ost\nlambda-sample held\nlambda-interval 4\n"},
      {"meta", "lambda-mode meta\nlambda-sample held\nlambda-interval 4\n"},
   };
   for (const auto& r : runs) {
      CAPTURE(r.name);
      Setup s(kMd,
         std::string("integrator verlet\npolar-predict\nwater-mc-tries 2 1\nrandomseed 123456789\n") + r.keys);
      REQUIRE(use_dlmda);
      REQUIRE(polpred != UPred::NONE);
      energy(calc::v4);

      {
         // mdPropagate() saves the restart file of the run as it returns
         TestRemoveFileOnExit fdyn("g3.dyn");
         const int oldiwrite = inform::iwrite;
         inform::iwrite = 1000;
         waterMcForce = 1;
         const int nacc = waterMcCount.nacc;
         mdPropagate(8, 0.001);
         inform::iwrite = oldiwrite;
         REQUIRE(waterMcCount.nacc > nacc);
         REQUIRE(std::isfinite(esum));
      }

      // a hop at the first step of a sample interval, in which lambda moves
      REQUIRE(hopOnce(1, 1));
      REQUIRE(nualt == 0);
      REQUIRE(esum_epoch == xyz_epoch);
      const double eacc = esum;
      const auto gacc = gradient();
      const LmdaStepState lacc;
      std::vector<grad_prec> gref;
      LmdaStepState lref;
      const double eref = freshEnergy(gref, &lref);
      // under OST the energy of a hop is that of the gradient call, with the
      // bias, which Lambda-Methods compares
      if (not use_ost)
         COMPARE_REALS(eacc, eref, eps);
      REQUIRE(gradDiff(gacc, gref) < eps_g);
      REQUIRE(lref.e1 != 0);
      COMPARE_REALS(lacc.e1, lref.e1, eps_l);
      COMPARE_REALS(lacc.e2, lref.e2, eps_l);
      for (int i = 0; i < nlmdaterm; ++i) {
         COMPARE_REALS(lacc.t1[i], lref.t1[i], eps_l);
         COMPARE_REALS(lacc.t2[i], lref.t2[i], eps_l);
      }
      for (int i = 0; i < 5; ++i)
         COMPARE_REALS(lacc.bias[i], lref.bias[i], eps_l);
      s.session.end();
   }
}

TEST_CASE("WaterMC-Orient-Multipoles", "[ff][watermc][L4]")
{
   // The cheap energy turns the multipoles of the hopping water with it. That
   // holds because each local frame of a water is defined by its own atoms, so
   // the multipoles rotated at the turned water are those at the old one
   // turned: the charges kept, the dipoles turned by R, and the quadrupoles by
   // R Q R^T. The cheap energy from the multipoles turned on the host then
   // equals that from the multipoles rotated at the turned water.
   Setup s(kRcDyn, "water-mc-orient 8\n");
   auto& shell = hopshell;
   const double axes[][3] = {{1, 2, 3}, {-2, 0.5, 1}, {0, 0, 1}};
   const double angles[] = {1.1, 2.7, -0.6};
   for (int w : {0, 7, 18}) {
      CAPTURE(w);
      const auto& a = shell.water(w);
      const WaterNow now(w);
      const double o[3] = {now.x[0], now.y[0], now.z[0]};
      const auto rp0 = physicalRpole();
      for (int t = 0; t < 3; ++t) {
         CAPTURE(t);
         double m[3][3];
         axisRotation(axes[t], angles[t], m);
         const WaterNow host = turned(now, m);
         const double uhost = waterMcCheapEnergy(w, m, o);
         REQUIRE(std::isfinite(uhost));

         putWater(w, host.x, host.y, host.z);
         const auto rp1 = physicalRpole();
         for (int k = 0; k < 3; ++k) {
            const real* p0 = &rp0[a[k] * MPL_TOTAL];
            const real* p1 = &rp1[a[k] * MPL_TOTAL];
            REQUIRE(std::fabs(p1[MPL_PME_0] - p0[MPL_PME_0]) < 1.0e-6);
            for (int i = 0; i < 3; ++i) {
               double d = 0;
               for (int j = 0; j < 3; ++j)
                  d += m[i][j] * p0[MPL_PME_X + j];
               REQUIRE(std::fabs(p1[MPL_PME_X + i] - d) < 1.0e-5);
            }
            const int qi[3][3] = {{MPL_PME_XX, MPL_PME_XY, MPL_PME_XZ}, {MPL_PME_XY, MPL_PME_YY, MPL_PME_YZ},
               {MPL_PME_XZ, MPL_PME_YZ, MPL_PME_ZZ}};
            for (int i = 0; i < 3; ++i)
               for (int j = 0; j < 3; ++j) {
                  double q = 0;
                  for (int u = 0; u < 3; ++u)
                     for (int v = 0; v < 3; ++v)
                        q += m[i][u] * p0[qi[u][v]] * m[j][v];
                  REQUIRE(std::fabs(p1[qi[i][j]] - q) < 1.0e-5);
               }
         }
         REQUIRE(std::fabs(cheapInPlace(w) - uhost) < 1.0e-3);

         putWater(w, now.x, now.y, now.z);
      }
   }
   s.session.end();
}

TEST_CASE("WaterMC-Orient-Tracks-Energy", "[ff][watermc][L4]")
{
   // The cheap energy follows the full energy over the orientations of a water
   // in place, which is what makes it worth drawing them by. A multipole term
   // of the wrong sign leaves the two unrelated.
   Setup s(kRcDyn, "water-mc-orient 8\n");
   std::mt19937 rng(20261119);
   std::normal_distribution<double> gauss;
   for (int w : {0, 7, 18}) {
      CAPTURE(w);
      const WaterNow now(w);
      const double o[3] = {now.x[0], now.y[0], now.z[0]};
      std::vector<double> uc, uf;
      for (int t = 0; t < 16; ++t) {
         const double axis[3] = {gauss(rng), gauss(rng), gauss(rng)};
         double m[3][3];
         axisRotation(axis, 3.14159 * std::fabs(gauss(rng)), m);
         const WaterNow host = turned(now, m);
         const double u = waterMcCheapEnergy(w, m, o);
         if (not std::isfinite(u))
            continue;
         WaterMcCandidate c;
         for (int k = 0; k < 3; ++k)
            c.x[k] = host.x[k], c.y[k] = host.y[k], c.z[k] = host.z[k];
         uc.push_back(u);
         uf.push_back(candidateEnergy(w, c));
      }
      REQUIRE(uc.size() >= 12);
      const int nn = uc.size();
      double mc = 0, mf = 0;
      for (int i = 0; i < nn; ++i)
         mc += uc[i] / nn, mf += uf[i] / nn;
      double scc = 0, sff = 0, scf = 0;
      for (int i = 0; i < nn; ++i) {
         scc += (uc[i] - mc) * (uc[i] - mc);
         sff += (uf[i] - mf) * (uf[i] - mf);
         scf += (uc[i] - mc) * (uf[i] - mf);
      }
      const double r = scf / std::sqrt(scc * sff);
      CAPTURE(r);
      REQUIRE(r > 0.5);
   }
   s.session.end();
}

TEST_CASE("WaterMC-Orient-Softcore", "[ff][watermc][L4]")
{
   // The cheap energy takes the soft core of the ligand from VDW-SOFTCORE, as
   // the full energy does. Between a soft and a nearly hard core, with a water
   // put by a partly coupled ligand, the cheap energy changes as the full one
   // does, less the same change with the water where it is, which takes away
   // every pair but those of the water and the ligand. A soft core
   // fixed in the cheap energy leaves it the same under both keywords.
   const char* cores[] = {"vdw-softcore 0.7 5.0\n", "vdw-softcore 0.0001 5.0\n"};
   std::vector<WaterMcCandidate> put;
   int wfar = -1;
   std::vector<double> dfull[2], dcheap[2];
   for (int ic = 0; ic < 2; ++ic) {
      CAPTURE(cores[ic]);
      Setup s(kRcDyn, std::string("lambda 0.7\nwater-mc-orient 8\n") + cores[ic]);
      auto& shell = hopshell;
      const auto px = grab1(xpos), py = grab1(ypos), pz = grab1(zpos);
      // the ligand atoms -1 20 of the fixture, its heavy atoms and its center
      double cen[3] = {0, 0, 0};
      std::vector<int> heavy;
      for (int i = 0; i < 20; ++i) {
         cen[0] += px[i] / 20, cen[1] += py[i] / 20, cen[2] += pz[i] / 20;
         if (atomid::atomic[i] > 1)
            heavy.push_back(i);
      }
      if (ic == 0) {
         // the water farthest from the ligand, by the nearest image in the
         // cubic box of the fixture, put 2.6 Angstroms out from each of the
         // first heavy atoms of the ligand, away from its center, where it may
         // overlap an atom and have no cheap energy
         REQUIRE(box_shape == BoxShape::ORTHO);
         const double side = lvec1.x;
         double best = 0;
         for (int w = 0; w < shell.nwater(); ++w) {
            const int o = shell.water(w)[0];
            double dmin = 1.0e9;
            for (int i = 0; i < 20; ++i) {
               double d[3] = {px[o] - px[i], py[o] - py[i], pz[o] - pz[i]};
               for (auto& x : d)
                  x -= side * std::round(x / side);
               dmin = std::min(dmin, std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]));
            }
            if (dmin > best)
               best = dmin, wfar = w;
         }
         // Within the cutoff of the cheap energy, which then counts the whole
         // ligand as the full energy does; farther, the soft core would hardly
         // change either. Either way the change there drops out.
         REQUIRE(best > 3.0);
         const auto& a = shell.water(wfar);
         for (size_t t = 0; t < 8 and t < heavy.size(); ++t) {
            const int j = heavy[t];
            double u[3] = {px[j] - cen[0], py[j] - cen[1], pz[j] - cen[2]};
            const double l = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
            WaterMcCandidate c = {};
            for (int k = 0; k < 3; ++k) {
               c.x[k] = px[j] + 2.6 * u[0] / l + (px[a[k]] - px[a[0]]);
               c.y[k] = py[j] + 2.6 * u[1] / l + (py[a[k]] - py[a[0]]);
               c.z[k] = pz[j] + 2.6 * u[2] / l + (pz[a[k]] - pz[a[0]]);
            }
            put.push_back(c);
         }
      }
      // the full and the cheap energies with the water far, then put by the
      // ligand
      std::vector<grad_prec> g;
      const double ffar = freshEnergy(g);
      const double cfar = cheapInPlace(wfar);
      REQUIRE(std::isfinite(cfar));
      for (const auto& c : put) {
         dfull[ic].push_back(candidateEnergy(wfar, c) - ffar);
         dcheap[ic].push_back(candidateCheap(wfar, c) - cfar);
      }
      s.session.end();
   }
   double most = 0;
   int ncmp = 0;
   for (size_t t = 0; t < put.size(); ++t) {
      CAPTURE(t);
      if (not std::isfinite(dcheap[0][t]) or not std::isfinite(dcheap[1][t]))
         continue;
      const double ddf = dfull[1][t] - dfull[0][t];
      const double ddc = dcheap[1][t] - dcheap[0][t];
      CAPTURE(ddf, ddc);
      // the same pairs by the same formula at the same reduced sites, so
      // only round-off apart; a soft core fixed in the cheap energy would
      // leave all of ddf, and sites not reduced 3 to 45 percent of it
      REQUIRE(std::fabs(ddc - ddf) < 1.0e-3 * std::fabs(ddf) + 2.0e-3);
      most = std::max(most, std::fabs(ddf));
      ++ncmp;
   }
   REQUIRE(ncmp >= 2);
   REQUIRE(most > 0.3);
}

TEST_CASE("WaterMC-Visit-Shares", "[ff][watermc][L4]")
{
   // The hops of a visit share the voids and the energy of the step until one
   // is accepted. They must end as the same hops tried in visits of their own,
   // which find both again, those after an accepted one included.
   struct Run
   {
      WaterMcCount count;
      State state;
      double uold, lnratio;
   };
   const int nhop = 60;
   auto run = [&](int visit) {
      Setup s(kMd,
         std::string("integrator verlet\npolar-predict\nrandomseed 5\nwater-mc-moves 0 1 0\n") + kDefault
            + "water-mc-trial 1 " + std::to_string(visit) + "\n");
      for (int i = 0; i < 4; ++i)
         energy(calc::v4);
      for (int k = 0; k < nhop / visit; ++k)
         waterMonte(1);
      const Run r = {waterMcCount, State(), waterMcLastHop.uold, waterMcLastHop.lnratio};
      s.session.end();
      return r;
   };
   const Run one = run(1), all = run(nhop);
   REQUIRE(one.count.ntry == nhop);
   REQUIRE(all.count.ntry == nhop);
   CAPTURE(one.count.nacc, one.count.nreject, one.count.nscreen);
   // some before and some after an accepted hop
   REQUIRE(one.count.nacc > 0);
   REQUIRE(one.count.nreject > 2);
   REQUIRE(all.count.nacc == one.count.nacc);
   REQUIRE(all.count.nreject == one.count.nreject);
   REQUIRE(all.count.nscreen == one.count.nscreen);
   REQUIRE(all.count.noverlap == one.count.noverlap);
   const double eps_u = testGetEps(2.0e-3, 1.0e-6);
   REQUIRE(std::fabs(all.uold - one.uold) < eps_u);
   REQUIRE(std::fabs(all.lnratio - one.lnratio) < 4 * eps_u);
   REQUIRE(all.state.x.size() == one.state.x.size());
   for (size_t i = 0; i < one.state.x.size(); ++i)
      REQUIRE(std::fabs(all.state.x[i] - one.state.x[i]) < 1.0e-5);
}

TEST_CASE("WaterMC-Keywords", "[ff][watermc][L4]")
{
   // The keywords that would break the hops, or that are misspelled, are
   // refused when the run is set up.
   const struct
   {
      const char* name;
      const char* keys;
   } bad[] = {
      {"site radius", "water-mc-site 8.0 1 2\n"},
      {"site water", "water-mc-site 3.0 -1 22\n"},
      {"site atom", "water-mc-site 3.0 0\n"},
      {"grid zero", "water-mc-grid 0\n"},
      {"grid negative", "water-mc-grid -0.4\n"},
      {"grid word", "water-mc-grid fine\n"},
      {"grid extra", "water-mc-grid 0.4 0.4\n"},
      {"reservoir zero", "water-mc-reservoir 0\n"},
      {"reservoir word", "water-mc-reservoir all\n"},
      {"reservoir infinite", "water-mc-reservoir inf\n"},
      {"type word", "water-mc-type water\n"},
      {"clear negative", "water-mc-clear -2.5\n"},
      {"clear ligand negative", "water-mc-clear 2.5 -1\n"},
      {"clear extra", "water-mc-clear 2.5 2.5 2.5\n"},
      {"moves", "water-mc-moves 1 1 0\n"},
      {"hbond", "water-mc-hbond 0\n"},
      {"hbond radius", "water-mc-hbond 2 -3.3\n"},
      {"hbond extra", "water-mc-hbond 2 3.3 1\n"},
      {"orient zero", "water-mc-orient 0\n"},
      {"orient fraction", "water-mc-orient 2.5\n"},
      {"orient cutoff", "water-mc-orient 8 5.0\n"},
      {"trial visit zero", "water-mc-trial 1 0\n"},
      {"trial word", "water-mc-trial off\n"},
      {"trial fraction", "water-mc-trial 1.5\n"},
      {"trial negative", "water-mc-trial -1\n"},
      {"trial visit fraction", "water-mc-trial 1 2.5\n"},
      {"trial extra", "water-mc-trial 1 2 3\n"},
      {"dpolar negative", "water-mc-dpolar -1\n"},
      {"dpolar word", "water-mc-dpolar direct\n"},
      {"cheap cutoff", "water-mc-cheap 2.0\n"},
      {"cheap factor", "water-mc-cheap 5.0 0\n"},
      {"cheap factor infinite", "water-mc-cheap 5.0 inf\n"},
      {"cheap extra", "water-mc-cheap 5.0 1.0 2.0\n"},
      {"screen negative", "water-mc-screen -1\n"},
      {"screen infinite", "water-mc-screen inf\n"},
      {"screen word", "water-mc-screen 8kT\n"},
      {"tries zero", "water-mc-tries 0\n"},
      {"tries huge", "water-mc-tries 1e12\n"},
      {"tries positions", "water-mc-tries 101 100\n"},
      {"tries group zero", "water-mc-tries 4 0\n"},
      {"tries group fraction", "water-mc-tries 4 1.5\n"},
   };
   for (const auto& b : bad) {
      CAPTURE(b.name);
      REQUIRE_THROWS_AS(Setup(kRcDyn, b.keys), FatalError);
   }

   // the exponents of Fortran
   {
      Setup s(kRcDyn, "water-mc-screen 5.0d-1\nwater-mc-dpolar 1.5D0\nwater-mc-cheap 0.6d1\nwater-mc-tries 100 100\n");
      REQUIRE(hopkey.screen == 0.5);
      REQUIRE(hopkey.polscale == 1.5);
      REQUIRE(hopkey.cheapcut == 6.0);
      REQUIRE(hopkey.tries * hopkey.group == 10000);
      s.session.end();
   }

   // A cheap cutoff that the box cannot hold is refused at a hop, which sees
   // the box a barostat has left; the dynamics refuses it at the start.
   {
      Setup s(kRcDyn, "water-mc-orient 2\nwater-mc-cheap 19.0\n");
      REQUIRE_THROWS(hopOnce(1, -1));
      REQUIRE_THROWS(waterMcCheck());
      s.session.end();
   }
   {
      // before the box is set up on the device, as the dynamics checks it
      const char* argv[] = {"dummy", "g3.xyz", "-k", "g3.key"};
      TestFile fxyz(TINKER9_DIRSTR "/test/file/g3/g3.xyz", "g3.xyz");
      TestFile fkey("", "g3.key", fixtureKey(std::string(kHops) + "water-mc-cheap 19.0\n"));
      TestFile fprm(TINKER9_DIRSTR "/test/file/g3/g3.prm");
      TestSession session(4, argv);
      BathReset bathReset;
      testMdInit(298., 0.);
      REQUIRE_THROWS(waterMcCheck());
   }

   // repeated lines and ranges add spheres
   Setup s(kRcDyn, "water-mc-site 3.0 -1 5 7\n");
   s.session.end();
}

namespace {
// the nodes and weights of n-point Gauss-Legendre quadrature on [-1, 1]
void gaussLegendre(int n, std::vector<double>& x, std::vector<double>& w)
{
   const double pi = std::acos(-1.0);
   x.resize(n), w.resize(n);
   for (int i = 0; i < n; ++i) {
      double t = std::cos(pi * (i + 0.75) / (n + 0.5)), dp = 1;
      for (int it = 0; it < 100; ++it) {
         double p0 = 1, p1 = t;
         for (int k = 2; k <= n; ++k) {
            const double p2 = ((2 * k - 1) * t * p1 - (k - 1) * p0) / k;
            p0 = p1, p1 = p2;
         }
         dp = n * (t * p1 - p0) / (t * t - 1);
         const double dt = p1 / dp;
         t -= dt;
         if (std::fabs(dt) < 1e-15)
            break;
      }
      x[i] = t, w[i] = 2 / ((1 - t * t) * dp * dp);
   }
}

// Puts atom \c i at \c x, \c y, \c z on the device.
void putAtom(int i, double x, double y, double z)
{
   const pos_prec p[3] = {(pos_prec)x, (pos_prec)y, (pos_prec)z};
   darray::copyin(g::q0, 1, xpos + i, &p[0]);
   darray::copyin(g::q0, 1, ypos + i, &p[1]);
   darray::copyin(g::q0, 1, zpos + i, &p[2]);
   waitFor(g::q0);
   copyPosToXyz();
}
}

namespace {
// The run of hops of WaterMC-Samples-Boltzmann with \c keys added, and with the
// water and the ion polarizable or not.
void sampleBoltzmann(const std::string& keys, bool polar)
{
   TestLmdaFlagReset lmdaReset;
   TestLmdaFlagGuard guard;
   ForceReset forceReset;
   const char* argv[] = {"dummy", "boltz.xyz", "-k", "boltz.key"};
   TestFile fxyz(TINKER9_DIRSTR "/test/file/testlmda/ionwat.xyz", "boltz.xyz");
   TestFile fkey("", "boltz.key",
      std::string("parameters amoeba09\nintegrator verlet\nrandomseed 1234\nligand 1\nvdw-lambda 1.0\n"
                  "water-mc-type 39 40\nwater-mc-site 3.0 1\nwater-mc-reservoir 7.0\n"
                  "water-mc-tries 3 4\nwater-mc-orient 6\nwater-mc-cheap 5.0 0.7\nwater-mc-screen 0\n")
         + keys);
   TestFile fprm(TINKER9_DIRSTR "/test/file/commit_ebe3611e/amoeba09.prm");
   BathReset bathReset;
   TestSession session(4, argv);
   testMdInit(298., 0.);
   rc_flag = kMd;
   session.init();
   REQUIRE(box_shape == BoxShape::UNBOUND);
   REQUIRE(use(Potent::POLAR) == polar);
   REQUIRE((hopkey.polscale > 0) == polar);
   const double kt = units::gasconst * bath::kelvin;
   REQUIRE(kt > 0);
   const double clear = 2.5, reservoir = 7.0, h = 0.4; // the clearance, reservoir and voxel spacing

   const auto px = grab1(xpos), py = grab1(ypos), pz = grab1(zpos);
   for (int i : {1, 2})
      putAtom(i, px[i] + 1000, py[i], pz[i]);
   nblistRefresh();
   const double na[3] = {px[0], py[0], pz[0]};
   auto& shell = hopshell;
   const auto& a = shell.water(0);
   const double o[3] = {px[a[0]], py[a[0]], pz[a[0]]};
   // the shell, centered on the ion
   HostXyz host;
   shell.build(host.x.data(), host.y.data(), host.z.data());
   const auto c = shell.local(0);
   REQUIRE(c[0] == 0);
   REQUIRE(c[1] == 0);
   REQUIRE(c[2] == 0);

   // ln F(d) on a grid of d covering every point of the region
   const double pi = std::acos(-1.0);
   const int nth = 6, nph = 12;
   const double dd = 0.1, d0 = clear - h * std::sqrt(3.0) / 2 - dd;
   const int nd = (int)std::ceil((reservoir + h * std::sqrt(3.0) / 2 + dd - d0) / dd) + 3;
   std::vector<double> ct, wt, lnf(nd);
   gaussLegendre(nth, ct, wt);
   double eref = 0;
   for (int k = nd - 1; k >= 0; --k) {
      const double d = d0 + (k - 1) * dd;
      double sum = 0;
      for (int i = 0; i < nth; ++i) {
         const double st = std::sqrt(1 - ct[i] * ct[i]);
         for (int j = 0; j < nph; ++j) {
            const double ph = 2 * pi * (j + 0.5) / nph;
            putAtom(0, o[0] + d * st * std::cos(ph), o[1] + d * st * std::sin(ph), o[2] + d * ct[i]);
            nblistRefresh();
            energy(calc::energy);
            if (k == nd - 1 and i == 0 and j == 0)
               eref = esum;
            sum += 0.5 * wt[i] / nph * std::exp(-(esum - eref) / kt);
         }
      }
      lnf[k] = std::log(sum);
   }
   putAtom(0, na[0], na[1], na[2]);
   nblistRefresh();
   // cubic interpolation of ln F
   auto lnF = [&](double d) {
      const double u = (d - d0) / dd + 1;
      const int k = std::min(std::max((int)std::floor(u) - 1, 0), nd - 4);
      const double s = u - k;
      double r = 0;
      for (int p = 0; p < 4; ++p) {
         double l = 1;
         for (int q = 0; q < 4; ++q)
            if (q != p)
               l *= (s - q) / (p - q);
         r += l * lnf[k + p];
      }
      return r;
   };

   // F summed over each void voxel of each part, by 4 points on each edge
   std::vector<double> gx, gw;
   gaussLegendre(4, gx, gw);
   double z[2] = {0, 0}, zd = 0, dmin = 1e9, dmax = 0;
   for (auto part : {WaterPart::RESERVOIR, WaterPart::SITE})
      for (int v : shell.voids(0, part).v)
         for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
               for (int k = 0; k < 4; ++k) {
                  const double f[3] = {0.5 + 0.5 * gx[i], 0.5 + 0.5 * gx[j], 0.5 + 0.5 * gx[k]};
                  const auto t = shell.hop(0, v, f);
                  const double r[3] = {o[0] + t[0] - na[0], o[1] + t[1] - na[1], o[2] + t[2] - na[2]};
                  const double d = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
                  dmin = std::min(dmin, d), dmax = std::max(dmax, d);
                  const double wq = gw[i] * gw[j] * gw[k] * std::exp(lnF(d));
                  z[(int)part] += wq;
                  zd += wq * d;
               }
   REQUIRE(dmin > d0 + dd);
   REQUIRE(dmax < d0 + (nd - 3) * dd);
   const double pexact = z[(int)WaterPart::SITE] / (z[0] + z[1]);
   const double dexact = zd / (z[0] + z[1]);
   REQUIRE(pexact > 0.3);
   REQUIRE(pexact < 0.7);

   // the run of hops, in 40 blocks
   const int nb = 40, len = 50;
   std::vector<double> bs(nb, 0), bd(nb, 0);
   const auto c0 = waterMcCount;
   for (int t = 0; t < nb * len; ++t) {
      waterMonte(t + 1);
      pos_prec q[3];
      darray::copyout(g::q0, 1, &q[0], xpos + a[0]);
      darray::copyout(g::q0, 1, &q[1], ypos + a[0]);
      darray::copyout(g::q0, 1, &q[2], zpos + a[0]);
      waitFor(g::q0);
      const double r[3] = {q[0] - na[0], q[1] - na[1], q[2] - na[2]};
      const int v = shell.voxelOf(r);
      REQUIRE(v >= 0);
      bs[t / len] += (shell.partOf(v) == WaterPart::SITE ? 1.0 : 0.0) / len;
      bd[t / len] += std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]) / len;
   }
   auto meanErr = [&](const std::vector<double>& b) {
      double m = 0, v = 0;
      for (double x : b)
         m += x / nb;
      for (double x : b)
         v += (x - m) * (x - m) / (nb - 1);
      return std::make_pair(m, std::sqrt(v / nb));
   };
   const auto ps = meanErr(bs), pd = meanErr(bd);
   const int nacc = waterMcCount.nacc - c0.nacc;
   CAPTURE(pexact, ps.first, ps.second, dexact, pd.first, pd.second, nacc);
   REQUIRE(nacc > 300);
   REQUIRE(ps.second < 0.04);
   REQUIRE(std::fabs(ps.first - pexact) < 4 * ps.second);
   REQUIRE(std::fabs(pd.first - dexact) < 4 * pd.second);
   session.end();
}
}

TEST_CASE("WaterMC-Samples-Boltzmann", "[ff][watermc][L4]")
{
   // Hops alone, with no dynamics, must sample a water by exp(-U/kT) over the
   // void voxels of the region and its orientations. One rigid water hops
   // about a sodium ion, with its charge at an electrostatic lambda of 0.3; the
   // site is the first shell, from the 2.5 Angstroms the ion keeps clear to
   // 3.0, where the water spends about half its time, and the reservoir reaches
   // 7. The other two ions are moved 1000 Angstroms away. Since the ion is a
   // sphere, the weight of a point at a distance d from it is F(d), the mean of
   // exp(-U/kT) over the directions of the ion seen from the water, which the
   // full energy finds by Gauss-Legendre quadrature with the ion moved about
   // the water (1e-4 from its limit). Summing F over the points of the void
   // voxels of each part, from the shell of the run, gives the exact chance
   // that the water is in the site and its mean distance from the ion, which
   // the run must find within 4 of its standard errors, from 40 block means.
   //
   // The run takes every setting at once: tries, positions of each try, and
   // orientations, with a cheap energy scaled by 0.7 that reaches 5 of the 7
   // Angstroms, so that it differs from the full one, and a screen without a
   // band, which rejects an eighth of the hops. The seed fixes the run, which
   // with the correct hops stays within 2.2 errors over 9 seeds; 6 runs of
   // 40000 hops found the chance to 0.003. It catches the ratio of the screen
   // left out of the acceptance (7.9 errors off). Without the screen, it caught
   // the old site's group of positions drawn from the part the water enters (12
   // errors off), which no single hop shows, and slips the single hops of
   // WaterMC-Acceptance-Ratio also catch: the proposal ratio left out (50), the
   // reverse tries drawn from the part the water enters (25), the cheap energy
   // left out of the weight of a site (34), and the old site not keeping its
   // own orientation (8.5). Slips that move the sampling less, such as the old
   // site weighed by its own position alone (3.9), are left to
   // WaterMC-Acceptance-Ratio.
   //
   // The second run does the same with the water and the ion polarizable, the
   // direct dipoles in the cheap energy, and visits of 5 hops. Over 9 seeds it
   // stays within 1.8 errors, and runs 10 times as long find the chance to
   // 0.006. It catches a visit that keeps the energy and the voids of the step
   // after an accepted hop (15 errors off).
   sampleBoltzmann("polarizeterm none\nele-lambda 0.3\nwater-mc-trial 1\n", false);
   sampleBoltzmann("ele-lambda 0.2\npol-lambda 0.5\nwater-mc-trial 1 5\n", true);
}

#endif

// The cheap energy against the full energy, on every platform.
namespace {
struct CheapCase
{
   const char* name;
   const char* xyz;
   const char* prm;
   const char* keys;
   std::vector<Potent> terms; // the terms the case must have on
};
}

TEST_CASE("WaterMC-Cheap-Matches-Full", "[ff][watermc][L2]")
{
   // With polarization off, no box and every cutoff beyond the cluster, a
   // rigid move of a water changes the full energy only by the pairs of the
   // water with the other atoms, which are those of the cheap energy once its
   // own cutoff takes in every molecule: the bonded terms and the pairs within
   // the water move with it. The two then change alike, the ligand at its
   // lambda included: its scaled multipoles, its soft cores and the group
   // weight of its charge transfer. This checks every term and its wiring
   // against the kernels of the full energy: AMOEBA multipoles and buffered
   // 14-7 with a sodium ion as the ligand; AMOEBA+ charge penetration, flux,
   // buffered 14-7 and charge transfer with ethanol as the ligand; HIPPO
   // charge penetration by a sodium ion (its parameters from fep/expol.key),
   // and repulsion, dispersion and charge transfer (the parameters of
   // water21.prm, which expol.prm leaves out) with another water as the
   // ligand; and partial charges and Lennard-Jones (Amber99SB TIP3P) with a
   // sodium ion as the ligand. The linear lambda maps put the van der Waals
   // and electrostatic lambdas at 0.6.
   const char* common = "polarizeterm none\ncutoff 50\nwater-mc-trial 1\nwater-mc-orient 4\nwater-mc-cheap 40\n"
                        "vdw-lmda-map exp\nvdw-lmda-exp 1\nele-lmda-map exp\nele-lmda-exp 1\nlambda 0.6\n";
   const CheapCase cases[] = {
      {"amoeba", "testlmda/ionwat.xyz", "commit_ebe3611e/amoeba09.prm",
         "water-mc-type 39 40\nwater-mc-site 3.0 1\nligand 1\n", {Potent::MPOLE, Potent::VDW, Potent::MUTATE}},
      {"amoeba+", "testlmda/apgas.xyz", "commit_152ecec0/AMOEBAplus_Org.prm",
         "water-mc-type 1 2\nwater-mc-site 3.0 4\nligand -4 12\n",
         {Potent::MPOLE, Potent::VDW, Potent::CHGTRN, Potent::CHGFLX, Potent::MUTATE}},
      {"hippo", "testlmda/expnaclus.xyz", "commit_dd1761ac/expol.prm",
         "water-mc-type 1 2\nwater-mc-site 3.0 13\nligand -4 6\n"
         "chgpen 7 4.090412102728663 5.346221041987701\n"
         "chgtrn 1 3.63984 0.00000\nchgtrn 2 0.00000 3.27760\n",
         {Potent::MPOLE, Potent::REPULS, Potent::DISP, Potent::CHGTRN, Potent::MUTATE}},
      {"lj", "testlmda/tip3naclus.xyz", "commit_350df099/amber99sb.prm",
         "water-mc-type 2001 2002\nwater-mc-site 3.0 13\nligand 13\n", {Potent::CHARGE, Potent::VDW, Potent::MUTATE}},
   };
   for (const auto& c : cases) {
      CAPTURE(c.name);
      std::string prm = c.prm;
      const std::string pname = prm.substr(prm.rfind('/') + 1, prm.rfind('.') - prm.rfind('/') - 1);
      TestLmdaFlagReset lmdaReset;
      TestLmdaFlagGuard guard;
      const char* argv[] = {"dummy", "cheap.xyz", "-k", "cheap.key"};
      TestFile fxyz(std::string(TINKER9_DIRSTR "/test/file/") + c.xyz, "cheap.xyz");
      TestFile fkey("", "cheap.key", "parameters " + pname + "\n" + common + c.keys);
      TestFile fprm(std::string(TINKER9_DIRSTR "/test/file/") + c.prm);
      BathReset bathReset;
      TestSession session(4, argv);
      testMdInit(298., 0.);
      rc_flag = calc::xyz | calc::vel | calc::mass | calc::energy | calc::grad;
      session.init();

      for (Potent t : c.terms) {
         CAPTURE((int)t);
         REQUIRE(use(t));
      }
      REQUIRE_FALSE(use(Potent::POLAR));

      const auto& a = hopshell.water(0);
      std::vector<pos_prec> px(n), py(n), pz(n);
      darray::copyout(g::q0, n, px.data(), xpos);
      darray::copyout(g::q0, n, py.data(), ypos);
      darray::copyout(g::q0, n, pz.data(), zpos);
      waitFor(g::q0);
      double x0[3], y0[3], z0[3];
      for (int k = 0; k < 3; ++k)
         x0[k] = px[a[k]], y0[k] = py[a[k]], z0[k] = pz[a[k]];
      const double o[3] = {x0[0], y0[0], z0[0]};

      // out by 1.5 Angstroms from the center of the other atoms, turned
      double cen[3] = {0, 0, 0};
      int nother = 0;
      for (int i = 0; i < n; ++i) {
         if (i == a[0] or i == a[1] or i == a[2])
            continue;
         cen[0] += px[i], cen[1] += py[i], cen[2] += pz[i];
         ++nother;
      }
      double out[3];
      for (int k = 0; k < 3; ++k)
         out[k] = o[k] - cen[k] / nother;
      const double lo = std::sqrt(out[0] * out[0] + out[1] * out[1] + out[2] * out[2]);
      const double p[3] = {o[0] + 1.5 * out[0] / lo, o[1] + 1.5 * out[1] / lo, o[2] + 1.5 * out[2] / lo};
      const double axis[3] = {1, -2, 0.5};
      double m[3][3];
      axisRotation(axis, 1.0, m);
      double x1[3], y1[3], z1[3];
      for (int k = 0; k < 3; ++k) {
         const double r[3] = {x0[k] - o[0], y0[k] - o[1], z0[k] - o[2]};
         x1[k] = p[0] + m[0][0] * r[0] + m[0][1] * r[1] + m[0][2] * r[2];
         y1[k] = p[1] + m[1][0] * r[0] + m[1][1] * r[1] + m[1][2] * r[2];
         z1[k] = p[2] + m[2][0] * r[0] + m[2][1] * r[1] + m[2][2] * r[2];
      }

      const double one[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
      const double c0 = waterMcCheapEnergy(0, one, o);
      const double c1 = waterMcCheapEnergy(0, m, p);
      energy(calc::energy);
      const double e0 = esum;
      putWater(0, x1, y1, z1);
      nblistRefresh();
      energy(calc::energy);
      const double e1 = esum;
      putWater(0, x0, y0, z0);
      nblistRefresh();
      energy(calc::energy);
      REQUIRE(esum == e0);

      CAPTURE(c0, c1, e0, e1);
      REQUIRE(std::isfinite(c0));
      REQUIRE(std::isfinite(c1));
      REQUIRE(std::fabs(e1 - e0) > 0.3);
      // mixed precision leaves at most 1e-5 here, and a term of HIPPO charge
      // transfer left out would leave 3e-3
      REQUIRE(std::fabs((c1 - c0) - (e1 - e0)) < 1.0e-5 * std::fabs(e1 - e0) + 5.0e-5);
      session.end();
   }
}

TEST_CASE("WaterMC-Cheap-Cutoff", "[ff][watermc][L2]")
{
   // The cheap energy changes with its cutoff only where the cutoff passes an
   // atom. The three ions lie 4.2, 6.7 and 6.8 Angstroms from the oxygen.
   auto cheap = [](const char* cut) {
      TestLmdaFlagReset lmdaReset;
      TestLmdaFlagGuard guard;
      const char* argv[] = {"dummy", "cut.xyz", "-k", "cut.key"};
      TestFile fxyz(TINKER9_DIRSTR "/test/file/testlmda/ionwat.xyz", "cut.xyz");
      TestFile fkey("", "cut.key",
         std::string("parameters amoeba09\npolarizeterm none\nwater-mc-trial 1\nwater-mc-orient 4\n"
                     "water-mc-type 39 40\nligand 1\nvdw-lmda-map exp\nvdw-lmda-exp 1\nlambda 0.6\nwater-mc-cheap ")
            + cut + "\n");
      TestFile fprm(TINKER9_DIRSTR "/test/file/commit_ebe3611e/amoeba09.prm");
      BathReset bathReset;
      TestSession session(4, argv);
      testMdInit(298., 0.);
      rc_flag = calc::xyz | calc::vel | calc::mass | calc::energy | calc::grad;
      session.init();
      const int ow = hopshell.water(0)[0];
      std::vector<pos_prec> px(n), py(n), pz(n);
      darray::copyout(g::q0, n, px.data(), xpos);
      darray::copyout(g::q0, n, py.data(), ypos);
      darray::copyout(g::q0, n, pz.data(), zpos);
      waitFor(g::q0);
      const double o[3] = {px[ow], py[ow], pz[ow]};
      const double one[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
      const double e = waterMcCheapEnergy(0, one, o);
      session.end();
      return e;
   };
   const double first = cheap("4.25"), two = cheap("6.77"), all = cheap("6.90");
   REQUIRE(cheap("4.10") == 0);
   REQUIRE(std::fabs(first) > 0.5);
   REQUIRE(cheap("6.60") == first);
   REQUIRE(std::fabs(two - first) > 0.5);
   REQUIRE(std::fabs(all - two) > 0.5);
   REQUIRE(cheap("40.0") == all);
}

TEST_CASE("WaterMC-Cheap-Dhal", "[ff][watermc][L2]")
{
   // A buffered 14-7 vdW with Ewald dispersion in a box hands the dispersion
   // only its tail past the vdW switch (use_dhal). The 14-7 of the cheap
   // energy, with no cutoff, already holds that tail, so the cheap energy
   // must be the one of the same run with no dispersion at all.
   const std::string common = "parameters water03\na-axis 18.643\nvdw-cutoff 7.0\nvdw-taper 0.5\newald\n"
                              "ewald-cutoff 7.0\ndewald\npolarizeterm none\nwater-mc-trial 1\nwater-mc-type 1 2\n"
                              "water-mc-orient 4\n";
   double c[2];
   for (int k = 0; k < 2; ++k) {
      CAPTURE(k);
      TestLmdaFlagReset lmdaReset;
      TestLmdaFlagGuard guard;
      const char* argv[] = {"dummy", "dhal.xyz", "-k", "dhal.key"};
      TestFile fxyz(TINKER9_DIRSTR "/test/file/testlmda/water2.xyz", "dhal.xyz");
      TestFile fkey("", "dhal.key", common + (k ? "dispersionterm none\n" : ""));
      TestFile fprm(TINKER9_DIRSTR "/test/file/commit_6bd0b6fd/water03.prm");
      BathReset bathReset;
      TestSession session(4, argv);
      testMdInit(298., 0.);
      rc_flag = calc::xyz | calc::vel | calc::mass | calc::energy | calc::grad;
      session.init();
      REQUIRE(use(Potent::VDW));
      REQUIRE(use(Potent::DISP) == (k == 0));
      if (k == 0)
         REQUIRE(useDHal());

      const auto& a = hopshell.water(0);
      pos_prec o[3];
      darray::copyout(g::q0, 1, &o[0], xpos + a[0]);
      darray::copyout(g::q0, 1, &o[1], ypos + a[0]);
      darray::copyout(g::q0, 1, &o[2], zpos + a[0]);
      waitFor(g::q0);
      const double one[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
      const double p[3] = {o[0], o[1], o[2]};
      c[k] = waterMcCheapEnergy(0, one, p);
      session.end();
   }
   CAPTURE(c[0], c[1]);
   REQUIRE(std::isfinite(c[0]));
   REQUIRE(std::fabs(c[0] - c[1]) < 1.0e-6);
}

TEST_CASE("WaterMC-Cheap-Overlap-Edge", "[ff][watermc][L2]")
{
   // Whether a cheap orientation overlaps an atom must be the test a hop
   // starts from, in double precision, however close the atom lies to its
   // overlap distance: else a structure could be left that no hop enters. A
   // water whose oxygen sits a hair inside or outside the overlap distance
   // of an atom comes out so, which single precision alone cannot tell.
   TestLmdaFlagReset lmdaReset;
   TestLmdaFlagGuard guard;
   const char* argv[] = {"dummy", "edge.xyz", "-k", "edge.key"};
   TestFile fxyz(TINKER9_DIRSTR "/test/file/testlmda/ionwat.xyz", "edge.xyz");
   TestFile fkey("", "edge.key",
      "parameters amoeba09\npolarizeterm none\nwater-mc-trial 1\nwater-mc-orient 4\n"
      "water-mc-type 39 40\nligand 1\nvdw-lmda-map exp\nvdw-lmda-exp 1\nlambda 0.6\n");
   TestFile fprm(TINKER9_DIRSTR "/test/file/commit_ebe3611e/amoeba09.prm");
   BathReset bathReset;
   TestSession session(4, argv);
   testMdInit(298., 0.);
   rc_flag = calc::xyz | calc::vel | calc::mass | calc::energy | calc::grad;
   session.init();
   REQUIRE(box_shape == BoxShape::UNBOUND);

   const auto& a = hopshell.water(0);
   std::vector<pos_prec> px(n), py(n), pz(n);
   darray::copyout(g::q0, n, px.data(), xpos);
   darray::copyout(g::q0, n, py.data(), ypos);
   darray::copyout(g::q0, n, pz.data(), zpos);
   waitFor(g::q0);
   auto inWater = [&](int i) { return i == a[0] or i == a[1] or i == a[2]; };

   // each atom of the water relative to its oxygen
   double r[3][3];
   for (int k = 0; k < 3; ++k)
      r[k][0] = px[a[k]] - px[a[0]], r[k][1] = py[a[k]] - py[a[0]], r[k][2] = pz[a[k]] - pz[a[0]];

   for (int j = 0; j < n; ++j) {
      if (inWater(j))
         continue;
      CAPTURE(j);
      const double ov = overlapDistance(hostGroup(j));
      REQUIRE(ov > 0.5);
      // outward from the center of the other atoms
      double cen[3] = {0, 0, 0};
      int nc = 0;
      for (int i = 0; i < n; ++i)
         if (not inWater(i) and i != j)
            cen[0] += px[i], cen[1] += py[i], cen[2] += pz[i], ++nc;
      double u[3] = {px[j] - cen[0] / nc, py[j] - cen[1] / nc, pz[j] - cen[2] / nc};
      const double lu = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
      for (double& c : u)
         c /= lu;

      // a turn that keeps every other pair clear by 0.3 Angstroms
      double m[3][3];
      bool found = false;
      for (int t = 0; t < 200 and not found; ++t) {
         const double axis[3] = {std::sin(1.0 * t), std::cos(1.3 * t), 0.7};
         axisRotation(axis, 0.37 * t, m);
         const double p[3] = {px[j] + ov * u[0], py[j] + ov * u[1], pz[j] + ov * u[2]};
         found = true;
         for (int k = 0; k < 3 and found; ++k) {
            const double w[3] = {p[0] + m[0][0] * r[k][0] + m[0][1] * r[k][1] + m[0][2] * r[k][2],
               p[1] + m[1][0] * r[k][0] + m[1][1] * r[k][1] + m[1][2] * r[k][2],
               p[2] + m[2][0] * r[k][0] + m[2][1] * r[k][1] + m[2][2] * r[k][2]};
            for (int i = 0; i < n and found; ++i) {
               if (inWater(i) or (k == 0 and i == j))
                  continue;
               const double d[3] = {w[0] - px[i], w[1] - py[i], w[2] - pz[i]};
               const double dist = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
               found = dist > overlapDistance(hostGroup(i)) + 0.3;
            }
         }
      }
      REQUIRE(found);

      // a hair: far below single precision, unless the coordinates are single
      const double eps = sizeof(pos_prec) == sizeof(double) ? 1.0e-9 : 1.0e-4;
      for (double dr : {eps, -eps, 100 * eps, -100 * eps}) {
         CAPTURE(dr);
         const double p[3] = {px[j] + (ov + dr) * u[0], py[j] + (ov + dr) * u[1], pz[j] + (ov + dr) * u[2]};
         const double e = waterMcCheapEnergy(0, m, p);
         if (dr > 0)
            REQUIRE(std::isfinite(e));
         else
            REQUIRE(std::isinf(e));
      }
   }
   session.end();
}

namespace {
// G3 in water with polarization, its ligand coupled by 0.7, and no keyword that
// sets how a hop is drawn.
struct PolarSetup
{
   TestLmdaFlagReset lmdaReset;
   TestLmdaFlagGuard guard;
   const char* argv[4];
   TestFile fxyz, fkey, fprm;
   BathReset bathReset;
   TestSession session;

   explicit PolarSetup(const std::string& extra)
      : argv{"dummy", "polar.xyz", "-k", "polar.key"}
      , fxyz(TINKER9_DIRSTR "/test/file/g3/g3.xyz", "polar.xyz")
      , fkey("", "polar.key",
           "parameters g3\nvdw-cutoff 7.0\newald\newald-cutoff 7.0\npolarization mutual\nvalenceterm none\n"
           "ligand -1 20\nvdw-lmda-map exp\nvdw-lmda-exp 1\nele-lmda-map exp\nele-lmda-exp 1\npol-lmda-map exp\n"
           "pol-lmda-exp 1\nlambda 0.7\nwater-mc-trial 1\nwater-mc-type 401 402\nwater-mc-site 6.0 -1 20\n"
           "water-mc-reservoir 8.0\n"
              + extra)
      , fprm(TINKER9_DIRSTR "/test/file/g3/g3.prm")
      , session(4, argv)
   {
      testMdInit(298., 0.);
      rc_flag = calc::xyz | calc::vel | calc::mass | calc::energy | calc::grad;
      session.init();
   }
};

// Adds to f the field at (xr,yr,zr) from a multipole m in the order of rpole,
// damped by erfc(0.4 r) and by the Thole factor of the exponent pga (r/pd)^3, and
// cut at 7 Angstroms.
void refField(const real* m, const double* d, double pd, double pga, double* f)
{
   const double al = 0.4, r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2], r = std::sqrt(r2);
   if (r > 7)
      return;
   // the radial factors are -1/r d/dr of each other, from erfc(al r)/r - v(r)
   const double pi = std::acos(-1.0), g = 2 * al / std::sqrt(pi) * std::exp(-al * al * r2);
   double b[4];
   b[0] = std::erfc(al * r) / r;
   for (int k = 1; k < 4; ++k)
      b[k] = ((2 * k - 1) * b[k - 1] + std::pow(2 * al * al, k - 1) * g) / r2;
   const double a = pga * std::pow(r / pd, 3), x = std::exp(-a);
   b[1] -= x / std::pow(r, 3);
   b[2] -= 3 * x * (1 + a) / std::pow(r, 5);
   b[3] -= 15 * x * (1 + a + 0.6 * a * a) / std::pow(r, 7);
   const double mu[3] = {m[MPL_PME_X], m[MPL_PME_Y], m[MPL_PME_Z]};
   const double q[3][3] = {{m[MPL_PME_XX], m[MPL_PME_XY], m[MPL_PME_XZ]}, {m[MPL_PME_XY], m[MPL_PME_YY], m[MPL_PME_YZ]},
      {m[MPL_PME_XZ], m[MPL_PME_YZ], m[MPL_PME_ZZ]}};
   double qd[3], md = 0, qdd = 0;
   for (int i = 0; i < 3; ++i) {
      qd[i] = q[i][0] * d[0] + q[i][1] * d[1] + q[i][2] * d[2];
      md += mu[i] * d[i];
      qdd += qd[i] * d[i];
   }
   for (int i = 0; i < 3; ++i)
      f[i] += d[i] * (b[1] * m[MPL_PME_0] + b[2] * md + b[3] * qdd) - b[1] * mu[i] - 2 * b[2] * qd[i];
}

// The energy of the direct dipoles that water 0 adds where it is, over its atoms
// and those of the molecules with an atom within rc of its oxygen.
double refPolar(double rc)
{
   mpoleEnsurePhysical();
   std::vector<real> rp(n * MPL_TOTAL);
   std::vector<pos_prec> px(n), py(n), pz(n);
   darray::copyout(g::q0, n, reinterpret_cast<real (*)[MPL_TOTAL]>(rp.data()), rpole);
   darray::copyout(g::q0, n, px.data(), xpos);
   darray::copyout(g::q0, n, py.data(), ypos);
   darray::copyout(g::q0, n, pz.data(), zpos);
   waitFor(g::q0);
   auto sep = [&](int i, int k, double* d) {
      d[0] = px[k] - px[i], d[1] = py[k] - py[i], d[2] = pz[k] - pz[i];
      minimumImage(d[0], d[1], d[2]);
      return d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
   };
   const auto& a = hopshell.water(0);
   auto inWater = [&](int i) { return i == a[0] or i == a[1] or i == a[2]; };
   std::vector<char> counts(n, 0);
   for (int m = 0; m < molcul::nmol; ++m) {
      const int lo = molcul::imol[2 * m] - 1, hi = molcul::imol[2 * m + 1];
      bool in = false;
      double d[3];
      for (int j = lo; j < hi; ++j)
         in = in or sep(a[0], molcul::kmol[j] - 1, d) < rc * rc;
      for (int j = lo; j < hi; ++j)
         counts[molcul::kmol[j] - 1] = in;
   }
   double sum = 0;
   for (int k = 0; k < n; ++k) {
      if (not counts[k])
         continue;
      double with[3] = {0, 0, 0}, without[3] = {0, 0, 0};
      for (int i = 0; i < n; ++i) {
         bool skip = inWater(k) and not counts[i];
         for (int j = 0; j < polgrp::np11[k]; ++j)
            skip = skip or polgrp::ip11[k * polgrp::maxp11 + j] == i + 1;
         if (skip)
            continue;
         double d[3];
         sep(i, k, d);
         const double pga = polar::thlval[(polar::jpolar[i] - 1) + njpolar * (polar::jpolar[k] - 1)];
         double* f = inWater(i) ? with : without;
         refField(&rp[i * MPL_TOTAL], d, polar::pdamp[i] * polar::pdamp[k], pga, f);
      }
      // the ligand, atoms 1 to 20, has 0.7 of its polarizability
      const double al = k < 20 ? 0.7 * dlmda::polarityorig[k] : polar::polarity[k];
      for (int q = 0; q < 3; ++q) {
         const double w = with[q] + without[q], wo = inWater(k) ? 0 : without[q];
         sum += al * (w * w - wo * wo);
      }
   }
   return -0.5 * chgpot::electric / chgpot::dielec * sum;
}
}

namespace {
// Moves each molecule by f times the distance of its first atom from atom 0.
void spreadMolecules(double f)
{
   std::vector<pos_prec> px(n), py(n), pz(n);
   darray::copyout(g::q0, n, px.data(), xpos);
   darray::copyout(g::q0, n, py.data(), ypos);
   darray::copyout(g::q0, n, pz.data(), zpos);
   waitFor(g::q0);
   const double o[3] = {px[0], py[0], pz[0]};
   for (int m = 0; m < molcul::nmol; ++m) {
      const int lo = molcul::imol[2 * m] - 1, hi = molcul::imol[2 * m + 1], i = molcul::kmol[lo] - 1;
      const double d[3] = {f * (px[i] - o[0]), f * (py[i] - o[1]), f * (pz[i] - o[2])};
      for (int j = lo; j < hi; ++j) {
         const int k = molcul::kmol[j] - 1;
         px[k] += d[0], py[k] += d[1], pz[k] += d[2];
      }
   }
   darray::copyin(g::q0, n, xpos, px.data());
   darray::copyin(g::q0, n, ypos, py.data());
   darray::copyin(g::q0, n, zpos, pz.data());
   waitFor(g::q0);
   copyPosToXyz();
   nblistRefresh();
}
}

TEST_CASE("WaterMC-Cheap-Batch", "[ff][watermc][L2]")
{
   // A batch of several positions of several rotations gives each the cheap
   // energy it has alone, found with the atoms as seen from its own point. In
   // the wide box, with the molecules drawn apart, both leave out the far
   // atoms, each about its own point.
   struct Case
   {
      const char* keys;
      double spread;
   };
   for (const Case& c : {Case{"a-axis 18.643\n", 0}, Case{"a-axis 80.0\n", 0.3}}) {
      CAPTURE(c.keys);
      PolarSetup s(std::string(c.keys) + "water-mc-cheap 6.0\n");
      if (c.spread > 0)
         spreadMolecules(c.spread);
      hopPositions();
      const auto& a = hopshell.water(0);
      const double o[3] = {xhop[a[0]], yhop[a[0]], zhop[a[0]]};
      // seen from a point 8 Angstroms off the water
      const double rmax = 8.5, from[3] = {o[0] + 8, o[1], o[2]};
      AtomsAround at;
      at.find(from, n, xhop.data(), yhop.data(), zhop.data());
      const auto near = atomsNear(at, a, rmax + hopkey.cheapcut + 0.01);
      if (c.spread > 0)
         REQUIRE(atomsNear(at, a, 2 * 7.0 + 1.0).size() < (size_t)n - 3);

      const double w0[3] = {at.x[a[0]], at.y[a[0]], at.z[a[0]]};
      const double d[3][3] = {{0, 0, 0}, {3.1, 1.2, -0.9}, {6.2, -2.0, 1.4}};
      const int npos = 3, nrot = 4;
      CheapBatch bt;
      for (int i = 0; i < npos; ++i) {
         for (int k = 0; k < 3; ++k)
            bt.pos.push_back(w0[k] + d[i][k]);
         for (int j = 0; j < nrot; ++j) {
            const double axis[3] = {1.0 + i, -2.0 + j, 0.5};
            double m[3][3];
            axisRotation(axis, 0.4 * j + 0.9 * i, m);
            bt.rot.insert(bt.rot.end(), &m[0][0], &m[0][0] + 9);
         }
      }
      cheapSetup(at, a, near, rmax);
      cheapEvaluate(bt);
      int nclear = 0;
      for (int t = 0; t < npos * nrot; ++t) {
         CAPTURE(t);
         double m[3][3];
         for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
               m[i][j] = bt.rot[9 * t + 3 * i + j];
         const double p[3] = {o[0] + d[t / nrot][0], o[1] + d[t / nrot][1], o[2] + d[t / nrot][2]};
         const double u = waterMcCheapEnergy(0, m, p);
         if (not std::isfinite(u)) {
            REQUIRE(bt.hit[t] != WMC_CLEAR);
            continue;
         }
         ++nclear;
         REQUIRE(std::fabs(bt.u[t] - u) < testGetEps(2.0e-4, 1.0e-8) + 1.0e-6 * std::fabs(u));
      }
      REQUIRE(nclear > nrot);
      s.session.end();
   }
}

TEST_CASE("WaterMC-Polar-Direct", "[ff][watermc][L2]")
{
   // WATER-MC-DPOLAR adds the energy of the direct dipoles, as the host finds
   // it in double precision from its definition. The ligand has the
   // polarizability of its lambda with dual topology polarization too, whose
   // passes turn it on and off. The cutoff of the neighbors is not that of the
   // fields in the second box, and in the third, with the molecules drawn apart,
   // the far atoms are left out.
   struct Case
   {
      const char* keys;
      double rc, spread;
   };
   const Case boxes[] = {
      {"a-axis 18.643\n", 7, 0},
      {"a-axis 20.0\nb-axis 21.0\nc-axis 22.0\nalpha 80.0\nbeta 85.0\ngamma 95.0\nwater-mc-cheap 5.0\n", 5, 0},
      {"a-axis 80.0\n", 7, 0.25},
   };
   std::vector<std::string> modes = {""};
#if TINKER_GPULANG_CUDA
   modes.push_back("pol-dualtopo\n");
#endif
   const double axis[3] = {1, -2, 0.5};
   double turn[3][3];
   axisRotation(axis, 0.4, turn);
   const double one[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
   for (const auto& box : boxes) {
      CAPTURE(box.keys);
      std::vector<double> first;
      for (const auto& mode : modes) {
         CAPTURE(mode);
         PolarSetup s(box.keys + mode);
         if (box.spread > 0)
            spreadMolecules(box.spread);
         REQUIRE(use_epdt == (mode != ""));
         energy(calc::energy);
         std::vector<double> ref;
         const auto& a = hopshell.water(0);
         for (int t = 0; t < 3; ++t) {
            CAPTURE(t);
            // in place, turned, and moved to where another turn is clear
            pos_prec x[3], y[3], z[3];
            for (int k = 0; k < 3; ++k) {
               darray::copyout(g::q0, 1, x + k, xpos + a[k]);
               darray::copyout(g::q0, 1, y + k, ypos + a[k]);
               darray::copyout(g::q0, 1, z + k, zpos + a[k]);
            }
            waitFor(g::q0);
            const double p[3] = {x[0] + 0.2 * (t == 2), y[0] - 0.1 * (t == 2), z[0]};
            auto cheap = [&](double polar) {
               hopkey.polscale = polar;
               return t == 0 ? waterMcCheapEnergy(0, one, p) : waterMcCheapEnergy(0, turn, p);
            };
            const double u0 = cheap(0), u1 = cheap(1), u2 = cheap(2.2);
            REQUIRE(std::isfinite(u0));

            // the water put there
            double xn[3], yn[3], zn[3];
            for (int k = 0; k < 3; ++k) {
               const double r[3] = {(double)x[k] - x[0], (double)y[k] - y[0], (double)z[k] - z[0]};
               const auto& m = t == 0 ? one : turn;
               xn[k] = p[0] + m[0][0] * r[0] + m[0][1] * r[1] + m[0][2] * r[2];
               yn[k] = p[1] + m[1][0] * r[0] + m[1][1] * r[1] + m[1][2] * r[2];
               zn[k] = p[2] + m[2][0] * r[0] + m[2][1] * r[1] + m[2][2] * r[2];
            }
            putWater(0, xn, yn, zn);
            ref.push_back(refPolar(box.rc));
            CAPTURE(u0, u1, u2, ref[t]);
            REQUIRE(std::fabs(ref[t]) > 0.05);
            const double eps = testGetEps(1.0e-4, 1.0e-6);
            REQUIRE(std::fabs((u1 - u0) - ref[t]) < eps);
            REQUIRE(std::fabs((u2 - u0) - 2.2 * ref[t]) < 2.2 * eps);
         }
         if (first.empty())
            first = ref;
         for (int t = 0; t < 3; ++t)
            REQUIRE(std::fabs(ref[t] - first[t]) < 1.0e-5);
         s.session.end();
      }
   }
}

TEST_CASE("WaterMC-Defaults", "[ff][watermc][L2]")
{
   // A run that only turns the hops on draws them by the cheap energy, with
   // the direct dipoles for AMOEBA polarization alone, and the factor of the rest
   // follows whether they are on. A count left out of a keyword is its default.
   struct Want
   {
      const char* keys;
      int visit, tries, group, orient;
      double cut, scale, polar, screen;
   };
   const Want amoeba[] = {
      {"", 1, 1, 64, 16, 7.0, 0.8, 2.2, 6.0},
      {"water-mc-trial 1 5\nwater-mc-tries 2\nwater-mc-cheap 6.0\nwater-mc-screen 4\n", 5, 2, 64, 16, 6.0, 0.8, 2.2,
         4.0},
      {"water-mc-dpolar off\nwater-mc-screen off\n", 1, 1, 64, 16, 7.0, 1.0, 0.0, -1.0},
      {"water-mc-dpolar 1.5\nwater-mc-cheap 7.0 0.9\n", 1, 1, 64, 16, 7.0, 0.9, 1.5, 6.0},
      {"polarizeterm none\n", 1, 1, 64, 16, 7.0, 1.0, 0.0, 6.0},
   };
   auto check = [](const Want& w) {
      REQUIRE(hopkey.trial == 1);
      REQUIRE(hopkey.visit == w.visit);
      REQUIRE(hopkey.tries == w.tries);
      REQUIRE(hopkey.group == w.group);
      REQUIRE(hopkey.orient == w.orient);
      REQUIRE(hopkey.cheapcut == w.cut);
      REQUIRE(hopkey.cheapscale == w.scale);
      REQUIRE(hopkey.polscale == w.polar);
      REQUIRE(hopkey.screen == w.screen);
      REQUIRE(cheapOn());
   };
   for (const auto& w : amoeba) {
      CAPTURE(w.keys);
      PolarSetup s(std::string("a-axis 18.643\n") + w.keys);
      check(w);
      s.session.end();
   }

   // HIPPO polarization, which damps its fields otherwise
   TestLmdaFlagReset lmdaReset;
   TestLmdaFlagGuard guard;
   const char* argv[] = {"dummy", "def.xyz", "-k", "def.key"};
   TestFile fxyz(TINKER9_DIRSTR "/test/file/testlmda/expnaclus.xyz", "def.xyz");
   TestFile fkey("", "def.key",
      "parameters expol\ncutoff 50\nwater-mc-trial 1\nwater-mc-type 1 2\nwater-mc-site 3.0 13\n"
      "chgpen 7 4.090412102728663 5.346221041987701\nchgtrn 1 3.63984 0.00000\nchgtrn 2 0.00000 3.27760\n");
   TestFile fprm(TINKER9_DIRSTR "/test/file/commit_dd1761ac/expol.prm");
   BathReset bathReset;
   TestSession session(4, argv);
   testMdInit(298., 0.);
   rc_flag = calc::xyz | calc::vel | calc::mass | calc::energy | calc::grad;
   session.init();
   REQUIRE(use(Potent::POLAR));
   check({"", 1, 1, 64, 16, 7.0, 1.0, 0.0, 6.0});
   const int o = hopshell.water(0)[0];
   pos_prec q[3];
   darray::copyout(g::q0, 1, &q[0], xpos + o);
   darray::copyout(g::q0, 1, &q[1], ypos + o);
   darray::copyout(g::q0, 1, &q[2], zpos + o);
   waitFor(g::q0);
   const double one[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
   const double p[3] = {q[0], q[1], q[2]};
   REQUIRE(std::isfinite(waterMcCheapEnergy(0, one, p)));
   session.end();
}
