#include "ff/watermc.h"
#include "ff/amoeba/induce.h"
#include "ff/atom.h"
#include "ff/box.h"
#include "ff/colvar.h"
#include "ff/dlmda.h"
#include "ff/egvop.h"
#include "ff/energy.h"
#include "ff/nblist.h"
#include "ff/watermchost.h"
#include "math/random.h"
#include "md/misc.h"
#include "md/pq.h"
#include "tool/darray.h"
#include "tool/error.h"
#include "tool/iofortstr.h"
#include "tool/ioprint.h"
#include <tinker/detail/atomid.hh>
#include <tinker/detail/bath.hh>
#include <tinker/detail/files.hh>
#include <tinker/detail/units.hh>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <utility>

namespace tinker {
namespace wmchost {
WaterMcCount waterMcCount;
WaterMcHop waterMcLastHop;
int waterMcForce = 0;
std::vector<double> xhop, yhop, zhop;

// closer than this to any other atom, a candidate has no weight
static constexpr double kOverlap = 1.0;
static constexpr double kNone = -std::numeric_limits<double>::infinity();

static FILE* s_log;

// What the hops of one visit share, until one is accepted: the region laid out
// from the coordinates of now, and their energy.
struct Visit
{
   bool placed = false;
   bool haveold = false;
   double uold;
};
static Visit s_visit;

static grad_prec *s_gx, *s_gy, *s_gz; // the gradient of the step

// A hop draws thousands of numbers, which would soon use up the period of
// random().
static std::mt19937_64 s_generator;

static double uniform()
{
   return std::uniform_real_distribution<double>(0, 1)(s_generator);
}

//====================================================================//
// geometry

void hopPositions()
{
   static std::vector<pos_prec> buf;
   buf.resize(3 * n);
   darray::copyout(g::q0, n, &buf[0], xpos);
   darray::copyout(g::q0, n, &buf[n], ypos);
   darray::copyout(g::q0, n, &buf[2 * n], zpos);
   waitFor(g::q0);
   xhop.assign(buf.begin(), buf.begin() + n);
   yhop.assign(buf.begin() + n, buf.begin() + 2 * n);
   zhop.assign(buf.begin() + 2 * n, buf.end());
}

// how far the van der Waals interactions of ligand group g are turned on: ligand
// 2 of a dual topology couples as the complement of vlam
static double ligandCoupling(int g)
{
   return vdwGroupLmda(g).f;
}

double overlapDistance(int g)
{
   return g == 0 ? kOverlap : kOverlap * ligandCoupling(g);
}

// where the water was when the hop began
static void oldSite(const std::array<int, 3>& a, pos_prec* x, pos_prec* y, pos_prec* z)
{
   for (int k = 0; k < 3; ++k) {
      x[k] = xhop[a[k]];
      y[k] = yhop[a[k]];
      z[k] = zhop[a[k]];
   }
}

// how far from the oxygen the water reaches
double waterReach(const std::array<int, 3>& a)
{
   double far = 0;
   for (int k = 1; k < 3; ++k) {
      double xr = xhop[a[k]] - xhop[a[0]];
      double yr = yhop[a[k]] - yhop[a[0]];
      double zr = zhop[a[k]] - zhop[a[0]];
      far = std::max(far, std::sqrt(xr * xr + yr * yr + zr * zr));
   }
   return far;
}

std::vector<int> atomsNear(const AtomsAround& at, const std::array<int, 3>& a, double lim)
{
   // past this the image taken of an atom of an oblique box may not be its closest
   const bool closest = box_shape == BoxShape::UNBOUND or box_shape == BoxShape::ORTHO or box_shape == BoxShape::OCT;
   if (not closest and lim > boxInscribedRadius())
      lim = std::numeric_limits<double>::infinity();
   std::vector<int> near;
   for (int j = 0; j < n; ++j)
      if (at.r2[j] < lim * lim and j != a[0] and j != a[1] and j != a[2])
         near.push_back(j);
   return near;
}

bool overlaps(const std::array<int, 3>& a, const pos_prec* x, const pos_prec* y, const pos_prec* z,
   const std::vector<int>& near)
{
   double reach = kOverlap + waterReach(a) + 1.0e-3;
   for (int j : near) {
      for (int k = 0; k < 3; ++k) {
         double xr = x[k] - xhop[j];
         double yr = y[k] - yhop[j];
         double zr = z[k] - zhop[j];
         minimumImage(xr, yr, zr);
         double r2 = xr * xr + yr * yr + zr * zr;
         // no atom of the water comes close to one this far from its oxygen
         if (k == 0 and r2 > reach * reach)
            break;
         if (r2 >= kOverlap * kOverlap)
            continue;
         double r = overlapDistance(hostGroup(j));
         if (r2 < r * r)
            return true;
      }
   }
   return false;
}

void placeWater(const std::array<int, 3>& a, const double d[3], const double (&m)[3][3], pos_prec* x, pos_prec* y,
   pos_prec* z)
{
   const double o[3] = {xhop[a[0]], yhop[a[0]], zhop[a[0]]};
   for (int k = 0; k < 3; ++k) {
      const double r[3] = {xhop[a[k]] - o[0], yhop[a[k]] - o[1], zhop[a[k]] - o[2]};
      x[k] = o[0] + d[0] + m[0][0] * r[0] + m[0][1] * r[1] + m[0][2] * r[2];
      y[k] = o[1] + d[1] + m[1][0] * r[0] + m[1][1] * r[1] + m[1][2] * r[2];
      z[k] = o[2] + d[2] + m[2][0] * r[0] + m[2][1] * r[1] + m[2][2] * r[2];
   }
}

//====================================================================//
// weights and proposals

// The log of the sum of exp(lnw) over the terms lnw, of which those of -inf
// count as zeros.
static double logSumExp(const std::vector<double>& lnw)
{
   double top = *std::max_element(lnw.begin(), lnw.end());
   if (not std::isfinite(top))
      return kNone;
   double sum = 0;
   for (double l : lnw)
      sum += std::exp(l - top);
   return top + std::log(sum);
}

// and that of their mean
static double logMeanExp(const std::vector<double>& lnw)
{
   return logSumExp(lnw) - std::log(lnw.size());
}

// an index drawn by the weights whose running sums are cum, of which the last
// is positive
static int drawIndex(const std::vector<double>& cum)
{
   int k = std::upper_bound(cum.begin(), cum.end(), uniform() * cum.back()) - cum.begin();
   return std::min(k, (int)cum.size() - 1);
}

// an index drawn by exp(lnw - lnmax), of which one at least is not -inf
static int drawIndexLog(const std::vector<double>& lnw, double lnmax)
{
   std::vector<double> cum;
   double sum = 0;
   for (double l : lnw)
      cum.push_back(sum += std::exp(l - lnmax));
   return drawIndex(cum);
}

// the parts a hop of each kind leaves and reaches, and the kind of the hop back
static WaterPart sourceOf(WaterHop h)
{
   return h == WaterHop::IN ? WaterPart::RESERVOIR : WaterPart::SITE;
}

static WaterPart targetOf(WaterHop h)
{
   return h == WaterHop::OUT ? WaterPart::RESERVOIR : WaterPart::SITE;
}

static WaterHop reverseOf(WaterHop h)
{
   return h == WaterHop::OUT ? WaterHop::IN : (h == WaterHop::IN ? WaterHop::OUT : WaterHop::WITHIN);
}

// The chance of the hop back over that of the hop of water w to voxel v, given
// the total weights of the voids of the parts the hop leaves and reaches. After
// the hop the water is one more of those of the target, and the void voxels
// and their weights are as they are now.
static double proposalRatio(const WaterShell& shell, WaterHop hop, int w, int v, double gsrc, double gdst)
{
   WaterPart src = sourceOf(hop), dst = targetOf(hop);
   int nsrc = shell.nwaterIn(src);
   int nback = src == dst ? nsrc : shell.nwaterIn(dst) + 1;
   double fwd = hopkey.pmove[(int)hop] / nsrc * shell.weight(w, v) / gdst;
   double back = hopkey.pmove[(int)reverseOf(hop)] / nback * shell.weight(w, shell.voxelOfWater(w)) / gsrc;
   return back / fwd;
}

static double lnProposalRatio(const WaterMcHop& h, int v)
{
   return std::log(proposalRatio(hopshell, h.kind, h.water, v, h.vsrc.total(), h.vdst.total()));
}

double waterMcProposal(const WaterShell& shell, WaterHop hop, int w, int v)
{
   int vw = shell.voxelOfWater(w);
   if (vw < 0 or shell.partOf(vw) != sourceOf(hop))
      return 0;
   const auto voids = shell.voids(w, targetOf(hop));
   if (not std::binary_search(voids.v.begin(), voids.v.end(), v))
      return 0;
   return hopkey.pmove[(int)hop] / shell.nwaterIn(sourceOf(hop)) * shell.weight(w, v) / voids.total();
}

double waterMcProposalRatio(const WaterShell& shell, WaterHop hop, int w, int v)
{
   WaterPart src = sourceOf(hop), dst = targetOf(hop);
   double gsrc = shell.voids(w, src).total();
   double gdst = src == dst ? gsrc : shell.voids(w, dst).total();
   return proposalRatio(shell, hop, w, v, gsrc, gdst);
}

//====================================================================//
// candidates

struct Rotation
{
   double m[3][3];
};

// A position of a hop and the orientations tried there.
struct Position
{
   int v;       // its voxel
   double d[3]; // the translation of the oxygen there
   bool own;    // whether it is the old site, whose first orientation is the water's own
   std::vector<Rotation> rot;
   int irot = 0;       // the first of its orientations in the batch
   int pick = 0;       // the orientation it keeps
   bool clear = false; // whether that is clear of the other atoms
   double uc = 0;      // its cheap energy, 0 without it
   double lnw = 0;     // the log of the mean of exp(-uc/kT) over the orientations
};

// the g positions of which a candidate is one
using Try = std::vector<Position>;

// a uniform point of the unit disk, of which the square of the radius is returned
static double diskPoint(double& x, double& y)
{
   double s;
   do {
      x = 2 * uniform() - 1;
      y = 2 * uniform() - 1;
      s = x * x + y * y;
   } while (s >= 1 or s == 0);
   return s;
}

// a rotation matrix uniform over the rotations, from a uniform unit quaternion
// (Marsaglia, Ann. Math. Stat. 43, 645, 1972)
static void randomRotation(double (&m)[3][3])
{
   double a, b, c, d;
   const double s1 = diskPoint(a, b), s2 = diskPoint(c, d);
   const double s = std::sqrt((1 - s1) / s2);
   c *= s, d *= s;
   m[0][0] = a * a + b * b - c * c - d * d;
   m[0][1] = 2 * (b * c - a * d);
   m[0][2] = 2 * (b * d + a * c);
   m[1][0] = 2 * (b * c + a * d);
   m[1][1] = a * a - b * b + c * c - d * d;
   m[1][2] = 2 * (c * d - a * b);
   m[2][0] = 2 * (b * d - a * c);
   m[2][1] = 2 * (c * d + a * b);
   m[2][2] = a * a - b * b - c * c + d * d;
}

// Draws a uniform point of one of the voids by its weight, and its
// orientations: one, or with the cheap energy WATER-MC-ORIENT of them.
static Position drawPosition(int w, const WaterVoids& voids)
{
   Position ps;
   ps.v = voids.v[drawIndex(voids.cum)];
   const double f[3] = {uniform(), uniform(), uniform()};
   const auto d = hopshell.hop(w, ps.v, f);
   for (int k = 0; k < 3; ++k)
      ps.d[k] = d[k];
   ps.own = false;
   ps.rot.resize(cheapOn() ? hopkey.orient : 1);
   for (auto& r : ps.rot)
      randomRotation(r.m);
   return ps;
}

// The old site of water w, its own orientation first and the others drawn.
static Position ownPosition(int w)
{
   Position ps;
   ps.v = hopshell.voxelOfWater(w);
   ps.d[0] = ps.d[1] = ps.d[2] = 0;
   ps.own = true;
   ps.rot.resize(hopkey.orient);
   ps.rot[0] = {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
   for (size_t i = 1; i < ps.rot.size(); ++i)
      randomRotation(ps.rot[i].m);
   return ps;
}

// The g positions of a try, drawn from the voids, the first one being the old
// site if own.
static Try drawTry(int w, const WaterVoids& voids, bool own)
{
   Try t;
   for (int j = 0; j < hopkey.group; ++j)
      t.push_back(own and j == 0 ? ownPosition(w) : drawPosition(w, voids));
   return t;
}

// The tries of the hop: those of the k candidates; those of the k - 1 others of
// the hop back, which draws from the part the water leaves as this hop draws
// from the one it reaches; and last, with the cheap energy, that of the old site.
static std::vector<Try> drawTries(const WaterMcHop& h)
{
   const int nk = hopkey.tries;
   std::vector<Try> tries;
   for (int k = 0; k < nk; ++k)
      tries.push_back(drawTry(h.water, h.vdst, false));
   for (int k = 1; k < nk; ++k)
      tries.push_back(drawTry(h.water, h.vsrc, false));
   if (cheapOn())
      tries.push_back(drawTry(h.water, h.vsrc, true));
   return tries;
}

// Finds the cheap energies of all orientations of the positions at once.
static void cheapTries(CheapBatch& batch, std::vector<Try>& tries, const WaterMcHop& h)
{
   const auto& a = hopshell.water(h.water);
   cheapSetup(hopshell.atoms(), a, h.near, hopshell.radius());
   const auto o = hopshell.local(a[0]);
   for (auto& t : tries) {
      for (auto& ps : t) {
         ps.irot = batch.rot.size() / 9;
         for (int k = 0; k < 3; ++k)
            batch.pos.push_back(o[k] + ps.d[k]);
         for (const auto& r : ps.rot)
            batch.rot.insert(batch.rot.end(), &r.m[0][0], &r.m[0][0] + 9);
      }
   }
   cheapEvaluate(batch);
}

// Keeps an orientation of a position, drawn by exp(-u/kT) among its m, the old
// site keeping its own. lnw is -inf if all overlap. An orientation that
// overlaps an atom has no weight, so the one kept is clear; the own one of the
// old site was found clear when the hop began, by the same test.
static void pickOrientation(Position& ps, const CheapBatch& batch, const WaterMcHop& h)
{
   double kt = units::gasconst * bath::kelvin;
   std::vector<double> lnu(ps.rot.size());
   for (size_t i = 0; i < lnu.size(); ++i) {
      bool own = ps.own and i == 0;
      bool hit = not own and cheapOverlaps(batch, ps.irot + i, hopshell.water(h.water), ps.d, ps.rot[i].m, h.near);
      lnu[i] = hit ? kNone : -batch.u[ps.irot + i] / kt;
   }
   ps.lnw = logMeanExp(lnu);
   ps.clear = std::isfinite(ps.lnw);
   ps.pick = ps.own or not ps.clear ? 0 : drawIndexLog(lnu, ps.lnw);
   ps.uc = batch.u[ps.irot + ps.pick];
}

// the lnw of each position of a try, -inf for one that is not clear
static std::vector<double> lnWeights(const Try& t)
{
   std::vector<double> lnw;
   for (const auto& ps : t)
      lnw.push_back(ps.clear ? ps.lnw : kNone);
   return lnw;
}

// The candidate of a try, one of its g positions: the one kept by exp(lnw), its
// cheap weight over its orientations, and none that is not clear. The lnw of
// the try is then the log of the mean of those of its positions (Frenkel and
// Smit, Section 13.2, one level up).
static WaterMcCandidate candidateOf(const Try& t, const WaterMcHop& h)
{
   WaterMcCandidate s;
   int pick = 0;
   s.clear = t[0].clear;
   s.lnw = t[0].lnw;
   if (t.size() > 1) {
      s.lnwpos = lnWeights(t);
      double top = *std::max_element(s.lnwpos.begin(), s.lnwpos.end());
      pick = std::isfinite(top) ? drawIndexLog(s.lnwpos, top) : 0;
      s.pickpos = pick;
      s.lnw = logMeanExp(s.lnwpos);
      s.clear = std::isfinite(s.lnw) and t[pick].clear;
   }
   const auto& ps = t[pick];
   s.v = ps.v;
   s.u = 0;
   s.uc = ps.uc;
   for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k)
         s.rot[j][k] = ps.rot[ps.pick].m[j][k];
   const auto& a = hopshell.water(h.water);
   placeWater(a, ps.d, s.rot, s.x, s.y, s.z);
   if (not cheapOn())
      s.clear = not overlaps(a, s.x, s.y, s.z, h.near);
   return s;
}

//====================================================================//
// the energy test

// Writes the coordinates of the three atoms of a water to the device and
// brings the lists up to them.
static void setWater(const std::array<int, 3>& a, const pos_prec* px, const pos_prec* py, const pos_prec* pz)
{
   for (int k = 0; k < 3; ++k) {
      darray::copyin(g::q0, 1, xpos + a[k], px + k);
      darray::copyin(g::q0, 1, ypos + a[k], py + k);
      darray::copyin(g::q0, 1, zpos + a[k], pz + k);
   }
   waitFor(g::q0);
   copyPosToXyz();
   nblistRefresh();
}

// Turns the velocities of the water about its center of mass with it, which
// keeps them Maxwell-Boltzmann and its constraints satisfied.
static void rotateVelocities(const std::array<int, 3>& a, const double (&m)[3][3])
{
   if (not vx)
      return;
   vel_prec v[3][3];
   for (int k = 0; k < 3; ++k) {
      darray::copyout(g::q0, 1, &v[k][0], vx + a[k]);
      darray::copyout(g::q0, 1, &v[k][1], vy + a[k]);
      darray::copyout(g::q0, 1, &v[k][2], vz + a[k]);
   }
   waitFor(g::q0);
   double vc[3] = {0, 0, 0}, mt = 0;
   for (int k = 0; k < 3; ++k) {
      double mk = atomid::mass[a[k]];
      mt += mk;
      for (int j = 0; j < 3; ++j)
         vc[j] += mk * v[k][j];
   }
   for (int j = 0; j < 3; ++j)
      vc[j] /= mt;
   for (int k = 0; k < 3; ++k) {
      const double r[3] = {v[k][0] - vc[0], v[k][1] - vc[1], v[k][2] - vc[2]};
      for (int j = 0; j < 3; ++j)
         v[k][j] = vc[j] + m[j][0] * r[0] + m[j][1] * r[1] + m[j][2] * r[2];
   }
   for (int k = 0; k < 3; ++k) {
      darray::copyin(g::q0, 1, vx + a[k], &v[k][0]);
      darray::copyin(g::q0, 1, vy + a[k], &v[k][1]);
      darray::copyin(g::q0, 1, vz + a[k], &v[k][2]);
   }
   waitFor(g::q0);
}

// What the step left, which a rejected hop puts back. The coordinates of the
// water are those of the hop.
struct StepState
{
   bool current = esum_epoch == xyz_epoch; // whether esum is that of the coordinates
   energy_prec e = esum;
   decltype(esum_epoch) epoch = esum_epoch;
   LmdaStepState lmda;

   StepState()
   {
      copyGradient(s_gx, s_gy, s_gz, gx, gy, gz);
   }

   void restore(const std::array<int, 3>& a) const
   {
      pos_prec x[3], y[3], z[3];
      oldSite(a, x, y, z);
      setWater(a, x, y, z);
      copyGradient(gx, gy, gz, s_gx, s_gy, s_gz);
      lmda.restore();
      esum = e;
      esum_epoch = current ? xyz_epoch : epoch;
   }
};

// Calls find, which finds energies or forces at the coordinates of now, and
// returns whether the induced dipoles converged. A solve starts from the dipoles
// of the step, and if that fails from the direct ones, as it would at any time:
// only then is there no solution.
template <class F>
static bool converges(InducedTrial& trial, F&& find)
{
   for (bool direct : {false, true}) {
      trial.bypass(direct);
      try {
         find();
         return true;
      } catch (const InduceNotConverged&) {
         if (not trial.failedFromHistory())
            return false;
      }
   }
   return false;
}

// Finds the energy of the coordinates of now, unless it returns false. Every
// energy of a hop is found with one kernel version, the old one included, which
// under OST is the gradient version that finds the bias.
static bool hopEnergy(InducedTrial& trial)
{
   return converges(trial, [] { energy(use_ost ? calc::v4 : calc::energy); });
}

// Finds the energies of the candidates, and the log of the Rosenbluth weight of
// each relative to that of the old site. One where the induced dipoles do not
// converge has no weight. With WATER-MC-ORIENT the weight of a site is
// exp(-(U - uc)/kT) times the mean of exp(-u/kT) over its orientations.
static void addWeights(std::vector<double>& lnw, std::vector<WaterMcCandidate>& site, const WaterMcHop& h,
   InducedTrial& trial)
{
   double kt = units::gasconst * bath::kelvin;
   for (auto& s : site) {
      if (s.clear) {
         setWater(hopshell.water(h.water), s.x, s.y, s.z);
         s.clear = hopEnergy(trial);
      }
      if (s.clear) {
         s.u = esum;
         s.state = LmdaStepState();
      }
      lnw.push_back(s.clear ? -((s.u - h.uold) - (s.uc - h.ucold)) / kt + (s.lnw - h.lnwold) : kNone);
   }
}

// Chooses a candidate by its weight, finds the log of the acceptance ratio, and
// returns whether the hop is accepted with the uniform random number exp(lnu).
// The screen passed the hop with the chance min(1, S), which the ratio makes up
// for.
static bool acceptHop(WaterMcHop& h, InducedTrial& trial, double lnu)
{
   std::vector<double> lnfwd;
   addWeights(lnfwd, h.fwd, h, trial);
   double lnnew = logSumExp(lnfwd);
   if (not std::isfinite(lnnew))
      return false;
   h.pick = drawIndexLog(lnfwd, lnnew);

   // The proposals of the candidates differ only in the weight of the voxel
   // drawn, so the ratio of the proposals of the chosen one and of the hop back
   // carries over to the Rosenbluth weights.
   h.lnratio = lnnew + lnProposalRatio(h, h.fwd[h.pick].v);
   // The others of the hop back only lower the ratio, so a hop that fails
   // without them is rejected without their energies.
   if (waterMcForce == 0 and lnu >= h.lnratio - h.lnscreen)
      return false;
   std::vector<double> lnrev(1, 0); // the old site
   addWeights(lnrev, h.rev, h, trial);
   h.lnratio -= logSumExp(lnrev);
   return waterMcForce != 0 ? waterMcForce > 0 : lnu < h.lnratio - h.lnscreen;
}

// Finds the forces from which the integrator starts its next step, for the
// water at the candidate chosen, and returns whether the induced dipoles
// converged from the direct guess, as the next steps, which have no history of
// the new structure, need. If not, the forces are again those of the water where
// it was.
static bool refreshForces(const WaterMcHop& h)
{
   const auto& a = hopshell.water(h.water);
   const auto& s = h.fwd[h.pick];
   setWater(a, s.x, s.y, s.z);
   try {
      InducedTrial trial(InducedTrial::History::BYPASS);
      mdRefreshForces();
      trial.accept();
      return true;
   } catch (const InduceNotConverged&) {
   }
   pos_prec x[3], y[3], z[3];
   oldSite(a, x, y, z);
   setWater(a, x, y, z);
   InducedTrial trial(InducedTrial::History::START);
   if (not converges(trial, mdRefreshForces))
      TINKER_THROW("WATER-MC  --  Cannot Find the Forces of the Step Again");
   return false;
}

// Leaves the system as a step does, with the water at the candidate chosen, of
// which the forces are found.
static void takeHop(const WaterMcHop& h)
{
   const auto& s = h.fwd[h.pick];
   rotateVelocities(hopshell.water(h.water), s.rot);
   // it predicts the dipoles of the water where it was
   induceForgetHistory();
   // Under lambda dynamics the forces are found with the energy, which leaves
   // the lambda derivatives and the bias of the new structure as a step leaves
   // them. An energy call alone finds no lambda derivatives.
   if (not use_dlmda)
      s.state.restore();
   esum = s.u;
   esum_epoch = xyz_epoch;
}

//====================================================================//
// the stages of a hop; each returns how the hop ended, or 0 to go on

// Draws the kind of hop, by its fixed chance, and a water it may take, and finds
// the voids the water may go to.
static char drawWater(WaterMcHop& h)
{
   // The ligand keeps water away as far as its van der Waals interactions are
   // turned on. The lambda is held through the hop, and so is the clearance.
   if (not s_visit.placed) {
      hopPositions();
      hopshell.scaleLigandClearance(ligandCoupling(1), ligandCoupling(2));
      hopshell.place(xhop.data(), yhop.data(), zhop.data());
      s_visit.placed = true;
   }

   double u = uniform();
   if (u < hopkey.pmove[0])
      h.kind = WaterHop::OUT;
   else if (u < hopkey.pmove[0] + hopkey.pmove[1])
      h.kind = WaterHop::WITHIN;
   else
      h.kind = WaterHop::IN;
   WaterPart src = sourceOf(h.kind), dst = targetOf(h.kind);
   const auto sources = hopshell.regionWaters(src);
   h.nsrc = sources.size();
   // a dry site has none for most hops, so the voids are found only after
   if (h.nsrc == 0)
      return 'N';
   if (not hopshell.filled())
      hopshell.fill();
   h.water = sources[std::min((int)(uniform() * h.nsrc), h.nsrc - 1)];

   // Every atom that an atom of the water could overlap, or that counts in its
   // cheap energy, at any point of the region. The cutoff of that energy is at
   // least 3 Angstroms, so its neighbors hold all that could overlap.
   const auto& a = hopshell.water(h.water);
   double reach = kOverlap + waterReach(a);
   assert(not cheapOn() or hopkey.cheapcut >= reach);
   if (cheapOn())
      reach = std::max(reach, hopkey.cheapcut);
   h.near = atomsNear(hopshell.atoms(), a, hopshell.radius() + reach + 0.01);

   // The reverse hop must be able to put the oxygen back where it is, and
   // would give no weight to the water where it is if it overlapped there.
   pos_prec x[3], y[3], z[3];
   oldSite(a, x, y, z);
   if (not hopshell.fromVoid(h.water) or overlaps(a, x, y, z, h.near))
      return 'V';
   h.vdst = hopshell.voids(h.water, dst);
   h.vsrc = src == dst ? h.vdst : hopshell.voids(h.water, src);
   return h.vdst.v.empty() ? 'N' : 0;
}

// Draws the candidates of the hop and the others of the hop back.
static char drawCandidates(WaterMcHop& h)
{
   const int nk = hopkey.tries;
   auto tries = drawTries(h);
   if (cheapOn()) {
      CheapBatch batch;
      cheapTries(batch, tries, h);
      for (auto& t : tries)
         for (auto& ps : t)
            pickOrientation(ps, batch, h);
   }
   bool clear = false;
   for (int k = 0; k < nk; ++k) {
      h.fwd.push_back(candidateOf(tries[k], h));
      clear = clear or h.fwd[k].clear;
   }
   for (int k = nk; k < 2 * nk - 1; ++k)
      h.rev.push_back(candidateOf(tries[k], h));
   if (not clear)
      return 'O';

   if (cheapOn()) {
      const auto& old = tries.back();
      h.ucold = old[0].uc;
      h.lnwold = old[0].lnw;
      if (old.size() > 1) {
         h.lnwoldpos = lnWeights(old);
         h.lnwold = logMeanExp(h.lnwoldpos);
      }
   }
   return 0;
}

// Tests the hop on the cheap energy alone (WATER-MC-SCREEN), by the ratio of the
// Rosenbluth weights it gives, times that of the proposals, moved toward 0 by
// the band. The candidate is not chosen yet, so the weight by which the voxel of
// each site was drawn divides its own term. With one candidate this is the
// acceptance ratio if the cheap energy were the full one, and with any number,
// the hop back finds the inverse.
static char screenHop(WaterMcHop& h)
{
   if (not cheapOn() or hopkey.screen < 0)
      return 0;
   double gold = hopshell.weight(h.water, hopshell.voxelOfWater(h.water));
   std::vector<double> lnew, lold(1, h.lnwold);
   for (const auto& s : h.fwd)
      lnew.push_back(s.clear ? s.lnw + lnProposalRatio(h, s.v) : kNone);
   for (const auto& s : h.rev)
      lold.push_back(s.clear ? s.lnw + std::log(gold / hopshell.weight(h.water, s.v)) : kNone);
   // as many of one as of the other
   double l = logMeanExp(lnew) - logMeanExp(lold);
   h.lnscreen = l > 0 ? std::max(l - hopkey.screen, 0.0) : std::min(l + hopkey.screen, 0.0);
   if (waterMcForce == 0 and h.lnscreen < 0 and uniform() >= std::exp(h.lnscreen))
      return 'S';
   return 0;
}

// Tests the hop on the full energy, and takes it or puts the step back.
static char testHop(WaterMcHop& h)
{
   const auto& a = hopshell.water(h.water);
   const StepState step;
   double lnu = std::log(uniform());
   bool failed, accept = false;
   // A CV set placed past its limit by a candidate counts only if the water
   // goes there: the flag is put back after the candidates, and an accepted
   // hop raises it again in the energy of its new structure.
   colvarWrapKeep();
   {
      InducedTrial trial(InducedTrial::History::START);
      const NblistFreeAtoms lists(a); // for the water wherever it goes
      // The old energy is found again, since the lambda particle or a bias
      // deposit may have moved on from the energy of the step.
      if (not s_visit.haveold) {
         s_visit.haveold = hopEnergy(trial);
         s_visit.uold = esum;
      }
      failed = not s_visit.haveold;
      h.uold = s_visit.uold;
      if (not failed)
         accept = acceptHop(h, trial, lnu);
   }
   colvarWrapRestore();

   if (accept and not refreshForces(h)) {
      accept = false;
      failed = true;
      colvarWrapRestore();
   }
   if (accept)
      takeHop(h);
   else
      step.restore(a);
   return failed ? 'F' : (accept ? 'A' : 'R');
}

// Counts the hop and writes its line of the log.
static void logHop(const WaterMcHop& h, char outcome)
{
   auto& c = waterMcCount;
   ++c.ntry;
   switch (outcome) {
   case 'A':
      ++c.nacc;
      break;
   case 'R':
      ++c.nreject;
      break;
   case 'S':
      ++c.nscreen;
      break;
   case 'V':
      ++c.nvoid;
      break;
   case 'O':
      ++c.noverlap;
      break;
   case 'N':
      ++c.nnone;
      break;
   case 'F':
      ++c.nfail;
      break;
   }
   if (not s_log)
      return;

   int o = -1;
   double de = 0, from[3] = {0, 0, 0}, to[3] = {0, 0, 0};
   if (h.water >= 0) {
      o = hopshell.water(h.water)[0];
      from[0] = to[0] = xhop[o];
      from[1] = to[1] = yhop[o];
      from[2] = to[2] = zhop[o];
   }
   if (h.pick >= 0) {
      const auto& s = h.fwd[h.pick];
      de = s.u - h.uold;
      to[0] = s.x[0];
      to[1] = s.y[0];
      to[2] = s.z[0];
   }
   std::fprintf(s_log, "%10d %8d %c %14.6f %c %6d %8d %11.4f %11.4f %11.4f %11.4f %11.4f %11.4f %10.3f\n", h.istep,
      o + 1, outcome, de, "owi"[(int)h.kind], h.nsrc, (int)h.vdst.v.size(), from[0], from[1], from[2], to[0], to[1],
      to[2], h.lnratio);
}

static char tryHop(int istep)
{
   WaterMcHop h;
   h.istep = istep;
   char outcome = drawWater(h);
   if (not outcome)
      outcome = drawCandidates(h);
   if (not outcome)
      outcome = screenHop(h);
   if (not outcome)
      outcome = testHop(h);
   logHop(h, outcome);
   if (outcome == 'A')
      s_visit = Visit();
   if (h.pick >= 0)
      waterMcLastHop = std::move(h);
   return outcome;
}
}

using namespace wmchost;

bool waterMcOn()
{
   return hopkey.trial > 0;
}

void waterMcData(RcOp op)
{
   if (op & RcOp::DEALLOC) {
      if (s_gx)
         darray::deallocate(s_gx, s_gy, s_gz);
      s_gx = nullptr;
      s_gy = nullptr;
      s_gz = nullptr;
      shellDeallocate();
      cheapDeallocate();
      // waterMcMech turns the hops back on for the next run that asks for them
      hopkey.trial = 0;
   }

   if (op & RcOp::ALLOC) {
      if (waterMcOn())
         darray::allocate(n, &s_gx, &s_gy, &s_gz);
   }

   if (op & RcOp::INIT)
      s_generator.seed(randomSeed());
}

void waterMcCheck()
{
   if (not waterMcOn())
      return;
   if (not bath::isothermal)
      TINKER_THROW("DYNAMIC  --  Monte Carlo Water Moves Require a Constant Temperature Ensemble");
   if (hopshell.nsite() == 0)
      TINKER_THROW("DYNAMIC  --  Monte Carlo Water Moves Require WATER-MC-SITE");
   if (hopshell.nwater() == 0)
      TINKER_THROW("DYNAMIC  --  No Water Matches the WATER-MC-TYPE Atom Types");
   // Checked again at each hop, after a barostat may have shrunk the box. The
   // device has none yet.
   if (cheapOn())
      cheapCheckBox(boxInscribedRadiusTinker());

   std::string name = FstrView(files::filename)(1, files::leng).trim() + ".wmc";
   s_log = std::fopen(name.c_str(), "w");
   if (not s_log)
      TINKER_THROW(format("DYNAMIC  --  Cannot Open the Water Move Log %s", name.c_str()));
   std::fprintf(s_log, "#     step   oxygen o       dE(kcal) d source    voids"
                       "      old x       old y       old z       new x       new y       new z   ln(acc)\n");
}

void waterMonte(int istep)
{
   if (not waterMcOn() or istep % hopkey.trial != 0)
      return;

   s_visit = Visit();
   for (int k = 0; k < hopkey.visit; ++k) {
      // every other hop would also fail to find the energy of the step
      if (tryHop(istep) == 'F' and not s_visit.haveold)
         break;
   }
}

void waterMcFinal()
{
   if (not waterMcOn())
      return;
   const auto& c = waterMcCount;
   double pct = c.ntry ? 100.0 * c.nacc / c.ntry : 0;
   print(stdout,
      "\n Water MC Accept%8d of%8d Trials%8.1f Percent\n"
      " Water MC Rejected: %d on Energy, %d Screened, %d Not Void, %d Overlap, %d No Water or Void, "
      "%d Failed Solves\n",
      c.nacc, c.ntry, pct, c.nreject, c.nscreen, c.nvoid, c.noverlap, c.nnone, c.nfail);
   if (s_log) {
      std::fclose(s_log);
      s_log = nullptr;
   }
}
}
