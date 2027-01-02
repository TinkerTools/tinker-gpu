#pragma once
#include "ff/energy.h"
#include "ff/eost.h"
#include "ff/precision.h"
#include "ff/watermccheap.h"
#include "tool/darray.h"
#include <array>
#include <limits>
#include <vector>

// The water hops of #waterMonte on the host; used only by src/watermckey.cpp,
// which reads the keys, src/watermcshell.cpp, which finds the voids,
// src/watermccheap.cpp, which finds the cheap energy, src/watermc.cpp, which
// hops, and the tests.

namespace tinker {
namespace wmchost {
//====================================================================//
// src/watermckey.cpp

/// The keywords of the hops that are not of the region (#WaterShellInput).
struct HopKeys
{
   int trial = 0;     ///< WATER-MC-TRIAL n, 0 if off
   int visit;         ///< WATER-MC-TRIAL m: hops of each visit
   double pmove[3];   ///< WATER-MC-MOVES: the chances of the hops out, within and in
   int tries;         ///< WATER-MC-TRIES k
   int group;         ///< WATER-MC-TRIES g: positions of each try, of which the cheap energy keeps one
   int orient;        ///< WATER-MC-ORIENT: orientations of each position, 1 for uniform ones
   double cheapcut;   ///< WATER-MC-CHEAP rc
   double cheapscale; ///< WATER-MC-CHEAP s
   double polscale;   ///< WATER-MC-DPOLAR, 0 if off
   double screen;     ///< WATER-MC-SCREEN in kT, negative if off
};
extern HopKeys hopkey;

/// Whether the hops draw by the cheap energy.
bool cheapOn();

//====================================================================//
// src/watermcshell.cpp

/// The minimum image of a displacement, in double precision so that a point
/// placed relative to the shell center falls back into the same voxel.
void minimumImage(double& xr, double& yr, double& zr);

/// An array on the device that grows as needed and keeps nothing when it does.
template <class T>
struct DeviceBuffer
{
   T* p = nullptr;
   size_t cap = 0;

   T* grow(size_t need)
   {
      if (need > cap) {
         clear();
         cap = need + need / 2;
         darray::allocate(cap, &p);
      }
      return p;
   }

   void clear()
   {
      if (p)
         darray::deallocate(p);
      p = nullptr;
      cap = 0;
   }
};

/// A part of the region of the hops.
enum class WaterPart
{
   RESERVOIR = 0,
   SITE = 1
};

/// A kind of hop: out of the site, within it, or into it.
enum class WaterHop
{
   OUT = 0,
   WITHIN = 1,
   IN = 2
};

/// Every atom as seen from a point: its minimum image relative to the point, and
/// the square of its distance.
struct AtomsAround
{
   std::vector<double> x, y, z, r2;
   void find(const double center[3], int num, const double* x0, const double* y0, const double* z0);
};

/// Void voxels, in order, and the running sums of the weights they are drawn by.
struct WaterVoids
{
   std::vector<int> v;
   std::vector<double> cum;

   double total() const
   {
      return cum.empty() ? 0 : cum.back();
   }
};

/// What a WaterShell is laid out for. The atoms are 0-based.
struct WaterShellInput
{
   std::vector<std::array<int, 3>> waters; ///< the oxygen and the two hydrogens of each water
   std::vector<int> ligand;                ///< the ligand heavy atoms
   std::vector<int> ligandGroup;           ///< the alchemical group, 1 or 2, of each
   std::vector<int> heavy;                 ///< every other heavy atom
   std::vector<int> anchors;               ///< the nitrogens and oxygens not of the ligand
   std::vector<std::vector<int>> sites;    ///< the atoms of each sphere of the site
   std::vector<double> radii;              ///< the radius of each
   double reservoir;                       ///< WATER-MC-RESERVOIR
   double clearEnv, clearLig;              ///< WATER-MC-CLEAR
   double spacing;                         ///< WATER-MC-GRID
   double hbondWeight, hbondRadius;        ///< WATER-MC-HBOND
};

/// The voxel grid of the site and the reservoir, laid out from the coordinates
/// on the host and the current box. place() centers the grid and finds the
/// waters of the region; fill() then finds the voids, which voids(), weight()
/// and fromVoid() need, from the same coordinates; build() does both.
class WaterShell
{
public:
   void setup(WaterShellInput in);
   /// Sets the clearance of ligand group 1 and 2 to \c f1 and \c f2 times
   /// that given to setup().
   void scaleLigandClearance(double f1, double f2);
   void place(const double* x, const double* y, const double* z);
   /// \c host: on the host alone, for testing
   void fill(bool host = false);
   void build(const double* x, const double* y, const double* z);
   /// whether the voids are those of the coordinates of place()
   bool filled() const;

   int nwater() const;
   int nsite() const; ///< the number of spheres of the site
   /// the waters whose oxygen voxel is in the site or the reservoir
   const std::vector<int>& regionWaters() const;
   /// those of them in part \c p
   std::vector<int> regionWaters(WaterPart p) const;
   const std::array<int, 3>& water(int w) const;
   /// the part of voxel \c v of the region
   WaterPart partOf(int v) const;
   /// the part holding the oxygen of water \c w, which must be a region water
   WaterPart partOfWater(int w) const;
   /// the number of waters whose oxygen is in part \c p
   int nwaterIn(WaterPart p) const;

   /// every atom as seen from the grid center
   const AtomsAround& atoms() const;
   /// the distance from the grid center that holds every voxel of the region
   double radius() const;

   /// The void voxels without water \c w in part \c p, and the weights by
   /// which a hop of the water draws them, which are those of weight().
   WaterVoids voids(int w, WaterPart p) const;
   /// The weight by which a hop of water \c w draws void voxel \c v.
   double weight(int w, int v) const;
   /// Whether the oxygen voxel of water \c w is void without the water, which
   /// the reverse of any hop of the water needs.
   bool fromVoid(int w) const;
   /// the voxel of the region holding the oxygen of water \c w, or -1
   int voxelOfWater(int w) const;
   /// The translation that takes the oxygen of water \c w to the point of
   /// voxel \c v at fractions \c f of its edges.
   std::array<double, 3> hop(int w, int v, const double f[3]) const;
   /// the voxel holding a point given relative to the grid center, or -1
   int voxelOf(const double r[3]) const;
   /// the position of atom \c i relative to the grid center
   std::array<double, 3> local(int i) const;

private:
   WaterShellInput m_in;
   double m_clearLig[2]; // the clearance of the ligand groups now
   double m_h;

   AtomsAround m_atoms;
   double m_radius;
   double m_center[3];
   double m_half; // the grid spans [-m_half, m_half) on each axis
   int m_n;       // voxels on each axis
   std::vector<std::array<double, 3>> m_spheres; // the centers of the spheres of the site, relative to m_center
   bool m_filled = false;
   std::vector<int> m_inshell;
   int m_nin[2];

   // One bit for each voxel. The voxels of a row along z are in order in m_nw
   // words, so that a sphere sets the bits of a row at once.
   typedef std::vector<unsigned long long> Bits;
   // The voxels within reach of one atom or more, and of two or more: all that
   // tells whether a voxel is free of every atom, or of every other atom.
   struct Cover
   {
      Bits once, twice;
   };
   int m_nw;       // words of a row
   Bits m_part[2]; // the voxels of each part of the region
   // the grid and the spheres m_part was found for
   int m_partN = 0;
   std::vector<std::array<double, 3>> m_partSpheres;
   Cover m_cover, m_anchor; // by the clearance of the heavy atoms, and by the reach of the anchors

   template <class F>
   void forEachRow(const double r[3], double radius, F&& f) const;
   void setBits(Bits& b, const double r[3], double radius) const;
   void addCover(Cover& c, const double r[3], double radius) const;
   void findParts();
   void addReaching(std::vector<std::array<double, 4>>& list, int i, double reach) const;
   void findCover(const std::vector<std::array<double, 4>>& atoms, Cover& c, bool host) const;
   bool within(int v, const double r[3], double radius) const;
   int regionOf(int v) const;
};

/// The shell of the run.
extern WaterShell hopshell;
/// Frees the device buffers of the shells.
void shellDeallocate();

//====================================================================//
// src/watermc.cpp

/// The coordinates of the hop.
extern std::vector<double> xhop, yhop, zhop;
/// Takes the coordinates of now.
void hopPositions();

/// The distance from an atom of alchemical group \c g within which no atom of a
/// candidate may come: 1 Angstrom, times the coupling of the ligand, which a
/// water can come as close to as that lets it.
double overlapDistance(int g);
/// The distance of the farther hydrogen of water \c a from its oxygen.
double waterReach(const std::array<int, 3>& a);
/// The atoms other than those of water \c a within \c lim of the point the atoms
/// are seen from: every atom that comes within \c lim, less the distance from
/// that point, of a place the water goes.
std::vector<int> atomsNear(const AtomsAround& at, const std::array<int, 3>& a, double lim);
/// Whether an atom of water \c a at \c x, \c y, \c z comes too close to one of the
/// atoms \c near.
bool overlaps(const std::array<int, 3>& a, const pos_prec* x, const pos_prec* y, const pos_prec* z,
   const std::vector<int>& near);
/// The coordinates of water \c a turned by \c m about its oxygen and moved by
/// \c d, as a hop would write them.
void placeWater(const std::array<int, 3>& a, const double d[3], const double (&m)[3][3], pos_prec* x, pos_prec* y,
   pos_prec* z);

/// The hops tried, and how they ended.
struct WaterMcCount
{
   int ntry;     ///< hops tried
   int nacc;     ///< accepted
   int nreject;  ///< rejected on the energy
   int nscreen;  ///< rejected on the cheap energy alone (WATER-MC-SCREEN)
   int nvoid;    ///< rejected unseen: the oxygen voxel is not void, or the water overlaps an atom
   int noverlap; ///< rejected unseen: no candidate clear of the other atoms
   int nnone;    ///< no water to hop or no void to hop to
   int nfail;    ///< rejected: the induced dipoles of the old site, or from the direct guess those the hop would
                 ///< leave, did not converge
};
extern WaterMcCount waterMcCount;

/// A candidate site of a hop.
struct WaterMcCandidate
{
   int v;                      ///< its voxel
   bool clear;                 ///< whether it is clear of the other atoms
   double u;                   ///< its energy if it is; 0 if the hop was rejected without it
   pos_prec x[3], y[3], z[3];  ///< the oxygen and the two hydrogens there
   double rot[3][3];           ///< the rotation that takes the water there
   double uc = 0;              ///< the cheap energy of the orientation kept, 0 without it
   double lnw = 0;             ///< the log of the mean of exp(-u/kT) over the orientations of its positions
   std::vector<double> lnwpos; ///< with g above 1, that of each position, -inf for one that is not clear
   int pickpos = -1;           ///< and the position kept
   EnergyState energy;         ///< u and its parts
   LmdaStepState state;        ///< the lambda derivatives and the bias there
};

/// A hop, from the draw of its water to its outcome.
struct WaterMcHop
{
   int istep;
   WaterHop kind;
   int water = -1;                    ///< -1 if there was none to take
   int nsrc = 0;                      ///< the waters it was drawn from
   std::vector<int> near;             ///< the atoms that count anywhere the water goes
   WaterVoids vsrc, vdst;             ///< the voids of the parts it leaves and reaches
   double uold = 0;                   ///< the energy of the old site
   double ucold = 0, lnwold = 0;      ///< and its cheap terms
   std::vector<double> lnwoldpos;     ///< with g above 1, those of each position of its try, its own first
   std::vector<WaterMcCandidate> fwd; ///< the candidates
   std::vector<WaterMcCandidate> rev; ///< the others of the hop back
   int pick = -1;                     ///< the candidate chosen
   double lnscreen = 0;               ///< the log of the ratio S of WATER-MC-SCREEN
   /// The log of the acceptance ratio, a bound above it if the hop was rejected
   /// without the others of the hop back, and -inf if before it was found.
   double lnratio = -std::numeric_limits<double>::infinity();
};
/// The last hop that reached the energy test, for testing.
extern WaterMcHop waterMcLastHop;
/// 1 accepts and -1 rejects every hop that reaches the energy test, which still
/// chooses among the candidates, and no hop is screened; 0 leaves it to chance.
/// WATER-MC-PROBE sets -1, and the tests either.
extern int waterMcForce;

/// The chance that a hop of kind \c hop, drawn by the run, takes water \c w of
/// \c shell to voxel \c v, before the choice of the point in the voxel and the
/// orientation, which are uniform; for testing.
double waterMcProposal(const WaterShell& shell, WaterHop hop, int w, int v);
/// The chance of the hop back over that of the hop of kind \c hop that takes
/// water \c w of \c shell to voxel \c v, found before the hop; for testing.
double waterMcProposalRatio(const WaterShell& shell, WaterHop hop, int w, int v);

//====================================================================//
// src/watermccheap.cpp

/// Positions and rotations of the water, and what the device finds for each
/// rotation: the cheap energy, its factors in it, and whether it overlaps.
struct CheapBatch
{
   std::vector<real> pos, rot;
   std::vector<double> u;
   std::vector<int> hit;
};

/// Forgets the molecules, by which the cheap energy gathers the atoms near a
/// point.
void cheapForget();
/// Frees the device buffers of the cheap energy.
void cheapDeallocate();
/// Refuses a cutoff that a box of inscribed radius \c rbox is too small for.
void cheapCheckBox(double rbox);
/// Sets up the cheap energy of water \c a at the coordinates of the hop, with the
/// atoms \c near, which are all that come within the cutoff of a position, and the
/// rest of their molecules. The positions are within \c rmax of the point the atoms
/// are seen from.
void cheapSetup(const AtomsAround& at, const std::array<int, 3>& a, const std::vector<int>& near, double rmax);
/// Finds the cheap energies of a batch.
void cheapEvaluate(CheapBatch& batch);
/// Whether rotation \c o of the batch, water \c a turned by \c m and moved by \c d,
/// overlaps an atom: the verdict of the device, or where it cannot tell, that of
/// the host. Either way it is the test a hop starts from, in double precision on
/// the coordinates the hop would write.
bool cheapOverlaps(const CheapBatch& batch, int o, const std::array<int, 3>& a, const double d[3],
   const double (&m)[3][3], const std::vector<int>& near);
/// The cheap energy of water \c w turned by \c rot about its oxygen and put with its
/// oxygen at \c p, against the other atoms where they are now; +inf if it comes too
/// close to one; for testing.
double waterMcCheapEnergy(int w, const double (&rot)[3][3], const double p[3]);
}
}
