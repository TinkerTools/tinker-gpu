#include "ff/box.h"
#include "ff/watermchost.h"
#include "tool/error.h"
#include "tool/externfunc.h"
#include <tinker/detail/atoms.hh>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <utility>

namespace tinker {
// Sets the bits of the voxels of the grid within reach of the atoms, each its
// position and its reach of at most rmax: once for one atom or more, and twice
// for two or more.
TINKER_FVOID2(acc0, cu1, waterMcCover, int natom, double rmax, const WaterMcGrid&, const double (*atom)[4],
   unsigned long long* once, unsigned long long* twice);

namespace wmchost {
WaterShell hopshell;

// std::floor() for the cells of a box, without the call
static inline double floorCell(double f)
{
   const double t = (int)f;
   return t > f ? t - 1 : t;
}

// The minimum image in the boxes other than the octahedron: the triclinic form,
// of which the orthogonal and monoclinic boxes are special cases with zeros off
// the diagonal.
struct Lattice
{
   double ax = lvec1.x, ay = lvec1.y, az = lvec1.z, by = lvec2.y, bz = lvec2.z, cz = lvec3.z;
   double rax = recipa.x, ray = recipa.y, raz = recipa.z, rby = recipb.y, rbz = recipb.z, rcz = recipc.z;

   void image(double& xr, double& yr, double& zr) const
   {
      const double fx = floorCell(0.5 + zr * raz + yr * ray + xr * rax);
      const double fy = floorCell(0.5 + zr * rbz + yr * rby);
      const double fz = floorCell(0.5 + zr * rcz);
      xr -= fz * az + fy * ay + fx * ax;
      yr -= fz * bz + fy * by;
      zr -= fz * cz;
   }
};

void minimumImage(double& xr, double& yr, double& zr)
{
   if (box_shape == BoxShape::UNBOUND) {
      return;
   } else if (box_shape == BoxShape::OCT) {
      const double ra = recipa.x;
      double fx = xr * ra, fy = yr * ra, fz = zr * ra;
      fx -= floorCell(0.5 + fx);
      fy -= floorCell(0.5 + fy);
      fz -= floorCell(0.5 + fz);
      if (std::abs(fx) + std::abs(fy) + std::abs(fz) > 0.75) {
         fx -= std::copysign(0.5, fx);
         fy -= std::copysign(0.5, fy);
         fz -= std::copysign(0.5, fz);
      }
      const double a = lvec1.x;
      xr = fx * a;
      yr = fy * a;
      zr = fz * a;
   } else {
      Lattice().image(xr, yr, zr);
   }
}

void AtomsAround::find(const double center[3], int num, const double* restrict x0, const double* restrict y0,
   const double* restrict z0)
{
   x.resize(num);
   y.resize(num);
   z.resize(num);
   r2.resize(num);
   const double cx = center[0], cy = center[1], cz = center[2];
   double *restrict xl = x.data(), *restrict yl = y.data(), *restrict zl = z.data(), *restrict d2 = r2.data();
   if (box_shape == BoxShape::UNBOUND or box_shape == BoxShape::OCT) {
      for (int i = 0; i < num; ++i) {
         double xr = x0[i] - cx, yr = y0[i] - cy, zr = z0[i] - cz;
         minimumImage(xr, yr, zr);
         xl[i] = xr;
         yl[i] = yr;
         zl[i] = zr;
         d2[i] = xr * xr + yr * yr + zr * zr;
      }
   } else {
      const Lattice l; // apart, for a loop the compiler can vectorize
      for (int i = 0; i < num; ++i) {
         double xr = x0[i] - cx, yr = y0[i] - cy, zr = z0[i] - cz;
         l.image(xr, yr, zr);
         xl[i] = xr;
         yl[i] = yr;
         zl[i] = zr;
         d2[i] = xr * xr + yr * yr + zr * zr;
      }
   }
}

void WaterShell::setup(WaterShellInput in)
{
   m_in = std::move(in);
   m_h = m_in.spacing;
   scaleLigandClearance(1, 1);
   m_partN = 0;
}

void WaterShell::scaleLigandClearance(double f1, double f2)
{
   m_clearLig[0] = m_in.clearLig * f1;
   m_clearLig[1] = m_in.clearLig * f2;
}

std::array<double, 3> WaterShell::local(int i) const
{
   return {m_atoms.x[i], m_atoms.y[i], m_atoms.z[i]};
}

int WaterShell::voxelOf(const double r[3]) const
{
   int idx = 0;
   for (int k = 0; k < 3; ++k) {
      int i = (int)std::floor((r[k] + m_half) / m_h);
      if (i < 0 or i >= m_n)
         return -1;
      idx = idx * m_n + i;
   }
   return idx;
}

// Calls f with each row of voxels along z that has centers within radius of r:
// its number, and the first and last of these centers, by the test of within().
template <class F>
void WaterShell::forEachRow(const double r[3], double radius, F&& f) const
{
   int lo[3], hi[3];
   for (int k = 0; k < 3; ++k) {
      lo[k] = std::max(0, (int)std::floor((r[k] - radius + m_half) / m_h));
      hi[k] = std::min(m_n - 1, (int)std::floor((r[k] + radius + m_half) / m_h));
      if (lo[k] > hi[k])
         return;
   }
   const double r2 = radius * radius;
   auto sq = [&](int iz) {
      const double dz = -m_half + (iz + 0.5) * m_h - r[2];
      return dz * dz;
   };
   // The square root gives the ends of a row up to rounding, and the test
   // decides the voxels there. u is the height of r in voxels from the first
   // center, moved up by big for the casts to round down.
   const int big = 1 << 20;
   const double u = (r[2] + m_half) / m_h - 0.5 + big, hinv = 1 / m_h;
   for (int ix = lo[0]; ix <= hi[0]; ++ix) {
      const double dx = -m_half + (ix + 0.5) * m_h - r[0];
      for (int iy = lo[1]; iy <= hi[1]; ++iy) {
         const double dy = -m_half + (iy + 0.5) * m_h - r[1];
         const double d2 = dx * dx + dy * dy;
         if (d2 > r2)
            continue;
         const double s = std::sqrt(r2 - d2) * hinv;
         int a = std::max((int)(u - s) - big, lo[2]);
         int b = std::min((int)(u + s) - big + 1, hi[2]);
         while (a <= b and d2 + sq(a) > r2)
            ++a;
         while (a <= b and d2 + sq(b) > r2)
            --b;
         if (a <= b)
            f(ix * m_n + iy, a, b);
      }
   }
}

// the bits of word k of a row from voxel a to voxel b, both included
static inline unsigned long long rowMask(int k, int a, int b)
{
   const int lo = std::max(a - 64 * k, 0), hi = std::min(b - 64 * k, 63);
   return lo > hi ? 0 : (~(unsigned long long)0 >> (63 - hi)) & (~(unsigned long long)0 << lo);
}

static inline bool testBit(const std::vector<unsigned long long>& b, int n, int nw, int v)
{
   return b[(size_t)(v / n) * nw + (v % n) / 64] >> ((v % n) % 64) & 1;
}

void WaterShell::setBits(Bits& b, const double r[3], double radius) const
{
   forEachRow(r, radius, [&](int row, int first, int last) {
      for (int k = first / 64; k <= last / 64; ++k)
         b[(size_t)row * m_nw + k] |= rowMask(k, first, last);
   });
}

void WaterShell::addCover(Cover& c, const double r[3], double radius) const
{
   forEachRow(r, radius, [&](int row, int first, int last) {
      for (int k = first / 64; k <= last / 64; ++k) {
         const size_t i = (size_t)row * m_nw + k;
         const unsigned long long m = rowMask(k, first, last);
         c.twice[i] |= c.once[i] & m;
         c.once[i] |= m;
      }
   });
}

// Finds the voxels of the parts, unless they are those of the last grid, as
// they are for a site of one sphere.
void WaterShell::findParts()
{
   if (m_partN == m_n and m_partSpheres == m_spheres)
      return;
   m_partN = m_n;
   m_partSpheres = m_spheres;
   auto& res = m_part[(int)WaterPart::RESERVOIR];
   auto& site = m_part[(int)WaterPart::SITE];
   res.assign((size_t)m_n * m_n * m_nw, 0);
   site.assign((size_t)m_n * m_n * m_nw, 0);
   for (size_t s = 0; s < m_spheres.size(); ++s) {
      setBits(res, m_spheres[s].data(), m_in.reservoir);
      setBits(site, m_spheres[s].data(), m_in.radii[s]);
   }
   for (size_t i = 0; i < res.size(); ++i)
      res[i] &= ~site[i];
}

// whether the center of voxel v is within radius of r
bool WaterShell::within(int v, const double r[3], double radius) const
{
   int iz = v % m_n, iy = (v / m_n) % m_n, ix = v / (m_n * m_n);
   double dx = -m_half + (ix + 0.5) * m_h - r[0];
   double dy = -m_half + (iy + 0.5) * m_h - r[1];
   double dz = -m_half + (iz + 0.5) * m_h - r[2];
   return dx * dx + dy * dy + dz * dz <= radius * radius;
}

// the part of voxel v by the spheres of the site: 0 out, 1 reservoir, 2 site
int WaterShell::regionOf(int v) const
{
   int part = 0;
   for (size_t s = 0; s < m_spheres.size(); ++s) {
      if (within(v, m_spheres[s].data(), m_in.radii[s]))
         return 2;
      if (within(v, m_spheres[s].data(), m_in.reservoir))
         part = 1;
   }
   return part;
}

void WaterShell::build(const double* x, const double* y, const double* z)
{
   place(x, y, z);
   fill();
}

// Whether a region that spans less than span[k] along axis k, centered on the
// grid, fits in the box. No two points of the region may be periodic images of
// each other, or one place would be drawn through two voxels, and the minimum
// image of each must be the point itself, or a water there would not be found in
// its voxel. Atoms are stamped at their minimum images only, so where the region
// reaches past half the box less the clearance, an image across the face is
// missed: a voxel is taken as void that is not, which costs candidates and leaves
// the proposal symmetric.
static bool regionFits(const double span[3])
{
   if (box_shape == BoxShape::UNBOUND)
      return true;
   if (box_shape == BoxShape::OCT) {
      // within the truncated octahedron around the center, |x|, |y|, |z| < a/2
      // and |x| + |y| + |z| < 3a/4, where the minimum image is the point itself
      const double ra = recipa.x;
      return *std::max_element(span, span + 3) * ra < 1 and (span[0] + span[1] + span[2]) * ra < 1.5;
   }
   // the fractional extent of the region along each lattice vector
   for (const auto& rk : {recipa, recipb, recipc})
      if (span[0] * std::abs(rk.x) + span[1] * std::abs(rk.y) + span[2] * std::abs(rk.z) >= 1)
         return false;
   return true;
}

// The center of each sphere of the site, imaged around its first atom.
static std::vector<std::array<double, 3>> sphereCenters(const std::vector<std::vector<int>>& sites, const double* x,
   const double* y, const double* z)
{
   std::vector<std::array<double, 3>> c;
   for (const auto& site : sites) {
      const int i0 = site[0];
      double sum[3] = {0, 0, 0};
      for (int i : site) {
         double r[3] = {x[i] - x[i0], y[i] - y[i0], z[i] - z[i0]};
         minimumImage(r[0], r[1], r[2]);
         for (int k = 0; k < 3; ++k)
            sum[k] += r[k];
      }
      const double na = site.size();
      c.push_back({x[i0] + sum[0] / na, y[i0] + sum[1] / na, z[i0] + sum[2] / na});
   }
   return c;
}

void WaterShell::place(const double* x, const double* y, const double* z)
{
   m_filled = false;
   m_spheres.clear();
   m_inshell.clear();
   m_nin[0] = m_nin[1] = 0;
   const int nsite = m_in.sites.size();
   if (nsite == 0)
      return;

   // the center of the grid, imaged around the first sphere
   auto c = sphereCenters(m_in.sites, x, y, z);
   double sum[3] = {0, 0, 0};
   for (int s = 0; s < nsite; ++s) {
      double r[3] = {c[s][0] - c[0][0], c[s][1] - c[0][1], c[s][2] - c[0][2]};
      minimumImage(r[0], r[1], r[2]);
      for (int k = 0; k < 3; ++k)
         sum[k] += r[k];
   }
   for (int k = 0; k < 3; ++k)
      m_center[k] = c[0][k] + sum[k] / nsite;

   // a cubic grid holding the reservoir around every sphere of the site
   double reach = 0, axis[3] = {0, 0, 0};
   for (auto& cs : c) {
      double r[3] = {cs[0] - m_center[0], cs[1] - m_center[1], cs[2] - m_center[2]};
      minimumImage(r[0], r[1], r[2]);
      for (int k = 0; k < 3; ++k) {
         cs[k] = r[k];
         axis[k] = std::max(axis[k], std::abs(r[k]));
      }
   }
   for (int k = 0; k < 3; ++k)
      reach = std::max(reach, axis[k]);
   m_n = (int)std::ceil(2 * (reach + m_in.reservoir + m_h) / m_h);
   m_half = 0.5 * m_n * m_h;

   double span[3];
   for (int k = 0; k < 3; ++k)
      span[k] = 2 * (axis[k] + m_in.reservoir + m_h);
   if (not regionFits(span))
      TINKER_THROW("DYNAMIC  --  The Water Move Reservoir Does Not Fit in the Periodic Box");
   m_spheres = std::move(c);
   m_radius = 0;
   for (const auto& s : m_spheres)
      m_radius = std::max(m_radius, std::sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]));
   m_radius += m_in.reservoir + std::sqrt(3.0) * m_h;
   m_atoms.find(m_center, atoms::n, x, y, z);

   for (int w = 0; w < (int)m_in.waters.size(); ++w) {
      int v = voxelOfWater(w);
      if (v >= 0) {
         m_inshell.push_back(w);
         ++m_nin[(int)partOf(v)];
      }
   }
}

// the device copies of the atoms and of the bits of a cover
static DeviceBuffer<double[4]> s_atoms;
static DeviceBuffer<unsigned long long> s_bits;

void shellDeallocate()
{
   s_atoms.clear();
   s_bits.clear();
}

void WaterShell::findCover(const std::vector<std::array<double, 4>>& atoms, Cover& c, bool host) const
{
   const size_t nword = (size_t)m_n * m_n * m_nw;
   if (host or not(pltfm_config & Platform::CUDA) or atoms.empty()) {
      c.once.assign(nword, 0);
      c.twice.assign(nword, 0);
      for (const auto& a : atoms)
         addCover(c, a.data(), a[3]);
      return;
   }

   const WaterMcGrid grid = {m_n, m_nw, m_half, m_h};
   double(*at)[4] = s_atoms.grow(atoms.size());
   unsigned long long* once = s_bits.grow(2 * nword);
   unsigned long long* twice = once + nword;
   darray::copyin(g::q0, atoms.size(), at, atoms[0].data());
   darray::zero(g::q0, 2 * nword, once);
   double rmax = 0;
   for (const auto& a : atoms)
      rmax = std::max(rmax, a[3]);
   TINKER_FCALL2(acc0, cu1, waterMcCover, atoms.size(), rmax, grid, at, once, twice);
   c.once.resize(nword);
   c.twice.resize(nword);
   darray::copyout(g::q0, nword, c.once.data(), once);
   darray::copyout(g::q0, nword, c.twice.data(), twice);
   waitFor(g::q0);
}

// Adds atom i to the list, with its reach, if it reaches a voxel of the region.
void WaterShell::addReaching(std::vector<std::array<double, 4>>& list, int i, double reach) const
{
   const auto r = local(i);
   const double lim = m_in.reservoir + reach + m_h;
   for (const auto& c : m_spheres) {
      const double dx = r[0] - c[0], dy = r[1] - c[1], dz = r[2] - c[2];
      if (dx * dx + dy * dy + dz * dz <= lim * lim) {
         list.push_back({r[0], r[1], r[2], reach});
         return;
      }
   }
}

void WaterShell::fill(bool host)
{
   m_filled = true;
   if (m_spheres.empty())
      return;
   m_nw = (m_n + 63) / 64;
   findParts();

   static std::vector<std::array<double, 4>> list;
   list.clear();
   for (size_t k = 0; k < m_in.ligand.size(); ++k)
      addReaching(list, m_in.ligand[k], m_clearLig[m_in.ligandGroup[k] - 1]);
   for (int i : m_in.heavy)
      addReaching(list, i, m_in.clearEnv);
   findCover(list, m_cover, host);
   if (m_in.hbondWeight != 1) {
      list.clear();
      for (int i : m_in.anchors)
         addReaching(list, i, m_in.hbondRadius);
      findCover(list, m_anchor, host);
   }
}

bool WaterShell::filled() const
{
   return m_filled;
}

int WaterShell::nwater() const
{
   return m_in.waters.size();
}

int WaterShell::nsite() const
{
   return m_in.sites.size();
}

const AtomsAround& WaterShell::atoms() const
{
   return m_atoms;
}

double WaterShell::radius() const
{
   return m_radius;
}

const std::vector<int>& WaterShell::regionWaters() const
{
   return m_inshell;
}

std::vector<int> WaterShell::regionWaters(WaterPart p) const
{
   std::vector<int> in;
   for (int w : m_inshell)
      if (partOfWater(w) == p)
         in.push_back(w);
   return in;
}

const std::array<int, 3>& WaterShell::water(int w) const
{
   return m_in.waters[w];
}

WaterPart WaterShell::partOf(int v) const
{
   return regionOf(v) == 2 ? WaterPart::SITE : WaterPart::RESERVOIR;
}

WaterPart WaterShell::partOfWater(int w) const
{
   return partOf(voxelOfWater(w));
}

int WaterShell::nwaterIn(WaterPart p) const
{
   return m_nin[(int)p];
}

int WaterShell::voxelOfWater(int w) const
{
   if (m_atoms.r2[m_in.waters[w][0]] > m_radius * m_radius)
      return -1;
   auto r = local(m_in.waters[w][0]);
   int v = voxelOf(r.data());
   return (v >= 0 and regionOf(v)) ? v : -1;
}

WaterVoids WaterShell::voids(int w, WaterPart p) const
{
   assert(m_filled);
   const Bits& part = m_part[(int)p];
   // the voxels the oxygen of the water covers, which are void without it
   // unless another atom covers them, and those it is an anchor near
   static Bits own, ownAnchor;
   own.assign(part.size(), 0);
   const auto r = local(m_in.waters[w][0]);
   setBits(own, r.data(), m_in.clearEnv);
   const bool weighted = m_in.hbondWeight != 1;
   if (weighted) {
      ownAnchor.assign(part.size(), 0);
      setBits(ownAnchor, r.data(), m_in.hbondRadius);
   }
   WaterVoids out;
   double sum = 0;
   for (size_t i = 0; i < part.size(); ++i) {
      unsigned long long b = part[i] & ~(m_cover.once[i] & ~(own[i] & ~m_cover.twice[i]));
      if (b == 0)
         continue;
      const unsigned long long near = weighted ? m_anchor.once[i] & ~(ownAnchor[i] & ~m_anchor.twice[i]) : 0;
      const int v0 = (i / m_nw) * m_n + 64 * (i % m_nw);
      for (; b; b &= b - 1) {
         const int k = __builtin_ctzll(b);
         out.v.push_back(v0 + k);
         out.cum.push_back(sum += (near >> k & 1) ? m_in.hbondWeight : 1);
      }
   }
   return out;
}

double WaterShell::weight(int w, int v) const
{
   assert(m_filled);
   if (m_in.hbondWeight == 1)
      return 1;
   // the oxygen of the water is one of the anchors
   auto r = local(m_in.waters[w][0]);
   const auto& near = within(v, r.data(), m_in.hbondRadius) ? m_anchor.twice : m_anchor.once;
   return testBit(near, m_n, m_nw, v) ? m_in.hbondWeight : 1;
}

bool WaterShell::fromVoid(int w) const
{
   assert(m_filled);
   int v = voxelOfWater(w);
   if (v < 0)
      return false;
   // whether an atom other than the oxygen itself covers its voxel
   auto r = local(m_in.waters[w][0]);
   return not testBit(within(v, r.data(), m_in.clearEnv) ? m_cover.twice : m_cover.once, m_n, m_nw, v);
}

std::array<double, 3> WaterShell::hop(int w, int v, const double f[3]) const
{
   int iz = v % m_n, iy = (v / m_n) % m_n, ix = v / (m_n * m_n);
   double to[3] = {-m_half + (ix + f[0]) * m_h, -m_half + (iy + f[1]) * m_h, -m_half + (iz + f[2]) * m_h};
   auto from = local(m_in.waters[w][0]);
   return {to[0] - from[0], to[1] - from[1], to[2] - from[2]};
}
}
}
