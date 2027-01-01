#include "ff/box.h"
#include "ff/colvarhost.h"
#include "tool/error.h"
#include "tool/ioprint.h"
#include <tinker/detail/atomid.hh>
#include <tinker/detail/atoms.hh>
#include <tinker/detail/bound.hh>
#include <tinker/detail/boxes.hh>
#include <tinker/detail/couple.hh>
#include <tinker/detail/molcul.hh>
#include <tinker/routines.h>

#include <array>
#include <cmath>

namespace tinker {
namespace cvhost {
int molOf(int k)
{
   return molcul::molcule[k] - 1;
}

std::vector<int> molAtoms(int m)
{
   std::vector<int> a;
   for (int i = molcul::imol[2 * m] - 1; i < molcul::imol[2 * m + 1]; ++i)
      a.push_back(molcul::kmol[i] - 1);
   return a;
}

double massOf(const std::vector<int>& atoms)
{
   double m = 0;
   for (int k : atoms)
      m += atomid::mass[k];
   return m;
}

std::vector<double> setWeights(int s, bool mass)
{
   const auto& a = host.set[s].atom;
   std::vector<double> w(a.size(), 1.0 / a.size());
   if (mass) {
      const double m = massOf(a);
      for (size_t j = 0; j < a.size(); ++j)
         w[j] = atomid::mass[a[j]] / m;
   }
   return w;
}

RmsdMolecules rmsdMolecules(int sa, int sf)
{
   RmsdMolecules r;
   if (sf == kFitNone)
      return r;
   r.fit = host.set[sf >= 0 ? sf : sa].mol;
   r.anchor = r.fit[0];
   for (int m : host.set[sa].mol)
      if (not contains(r.fit, m))
         r.out.push_back(m);
   return r;
}

namespace {
// the mass-weighted center of molecule m from positions c, three per atom; a
// molecule is whole, so its atoms are not imaged; one with no mass is placed by
// its first atom, as the devices do (#Colvar::mcminv)
void molCenter(double xm[3], const std::vector<double>& c, int m)
{
   const auto a = molAtoms(m);
   const double mt = massOf(a);
   for (int b = 0; b < 3; ++b) {
      xm[b] = 0;
      for (int k : a)
         xm[b] += atomid::mass[k] * c[3 * k + b];
      xm[b] = (mt > 0 ? xm[b] / mt : c[3 * a[0] + b]);
   }
}

// the center of positions y, three per atom, with weights w
void weightedCenter(double yc[3], const std::vector<double>& y, const std::vector<double>& w)
{
   yc[0] = yc[1] = yc[2] = 0;
   for (size_t j = 0; j < w.size(); ++j)
      for (int b = 0; b < 3; ++b)
         yc[b] += w[j] * y[3 * j + b];
}

// the shifts, lattice vectors by molecule, that place molecules whole
using Shifts = std::map<int, std::array<double, 3>>;

// Adds the shift of molecule m to sh: its center to the copy nearest the
// point o, in the box the Tinker modules hold. A center farther than rlim
// from o is refused (#colvarPlaceLimit): near half the box its nearest copy
// is not certain.
void addShift(Shifts& sh, const std::vector<double>& c, int m, const double o[3], double rlim, int s,
   const std::string& where)
{
   double xm[3], d[3], di[3];
   molCenter(xm, c, m);
   for (int b = 0; b < 3; ++b)
      di[b] = d[b] = xm[b] - o[b];
   tinker_f_image(&di[0], &di[1], &di[2]);
   const double r = std::sqrt(di[0] * di[0] + di[1] * di[1] + di[2] * di[2]);
   if (r > rlim)
      TINKER_THROW(format("CV  --  The Molecule of Atom %d in Set %s Is %.2f Angstroms from Where It Is Placed ",
                      molAtoms(m)[0] + 1, host.set[s].name, r)
         + where + format(", More Than Half the Box Less 1 Angstrom (%.2f)", rlim));
   sh[m] = {di[0] - d[0], di[1] - d[1], di[2] - d[2]};
}

// The shifts of the molecules of set s: each at the copy whose center is
// nearest that of the anchor molecule, the molecule of the first atom of the
// set, which is not moved. Without a periodic box none moves.
Shifts setShifts(const std::vector<double>& c, int s, double rlim, const std::string& where)
{
   Shifts sh;
   const auto& ms = host.set[s].mol;
   for (int m : ms)
      sh[m] = {0, 0, 0};
   if (bound::use_bounds and ms.size() > 1) {
      double x0[3];
      molCenter(x0, c, ms[0]);
      for (size_t i = 1; i < ms.size(); ++i)
         addShift(sh, c, ms[i], x0, rlim, s, where);
   }
   return sh;
}

// the positions of the atoms of set s, three per atom, from c moved by sh
std::vector<double> shifted(const std::vector<double>& c, int s, const Shifts& sh)
{
   const auto& a = host.set[s].atom;
   std::vector<double> out(3 * a.size());
   for (size_t j = 0; j < a.size(); ++j) {
      const auto& v = sh.at(molOf(a[j]));
      for (int b = 0; b < 3; ++b)
         out[3 * j + b] = c[3 * a[j] + b] + v[b];
   }
   return out;
}

// The positions of the atoms of set s from c as the CVs place them: each
// molecule of the set whole, at the copy whose center is nearest that of the
// molecule of the first atom (#colvarPlace).
std::vector<double> placeSet(const std::vector<double>& c, int s, double rlim, const std::string& where)
{
   return shifted(c, s, setShifts(c, s, rlim, where));
}

// The positions of the atoms of set sa of an RMSD CV fitted on set sf (weights
// wf) from c: an atom in a molecule of sf as sf places it, and the others with
// their molecules whole, at the copy whose center is nearest the weighted
// center of sf.
std::vector<double> placeAgainst(const std::vector<double>& c, int sa, int sf, const std::vector<double>& wf,
   double rlim, const std::string& where)
{
   Shifts sh = setShifts(c, sf, rlim, where);
   const auto out = rmsdMolecules(sa, sf).out;
   if (bound::use_bounds) {
      double fc[3];
      weightedCenter(fc, shifted(c, sf, sh), wf);
      for (int m : out)
         addShift(sh, c, m, fc, rlim, sa, where);
   } else {
      for (int m : out)
         sh[m] = {0, 0, 0}; // no box: as read
   }
   return shifted(c, sa, sh);
}

// The box of the box line of reference r in place of that of the system while
// it lives, when the system has a periodic box and the file a box line.
class RefBox
{
   double keep[6];
   bool swap;

   static void set(const double* b)
   {
      boxes::xbox = b[0], boxes::ybox = b[1], boxes::zbox = b[2];
      boxes::alpha = b[3], boxes::beta = b[4], boxes::gamma = b[5];
      tinker_f_lattice();
   }

public:
   explicit RefBox(const HostRef& ref)
      : keep{boxes::xbox, boxes::ybox, boxes::zbox, boxes::alpha, boxes::beta, boxes::gamma}
      , swap(bound::use_bounds and ref.hasbox)
   {
      if (swap)
         set(ref.box);
   }
   ~RefBox()
   {
      if (swap)
         set(keep);
   }
   RefBox(const RefBox&) = delete;
   RefBox& operator=(const RefBox&) = delete;
};

// The molecules whose centers place the atoms of RMSD set sa fitted on set
// sf (sf < 0: on itself), as #placeSet and #placeAgainst take them: every
// molecule of a fit set that spans molecules, and with a fit set the
// molecules of sa outside it.
std::vector<int> centerMolecules(int sa, int sf)
{
   const auto rm = rmsdMolecules(sa, sf);
   std::vector<int> center;
   if (rm.fit.size() > 1)
      center = rm.fit;
   center.insert(center.end(), rm.out.begin(), rm.out.end());
   return center;
}

// Refuses positions c, three per atom, in which a bond of molecule m between
// two atoms that c holds is longer than rin: the molecule is not whole, and
// offsets within a molecule are not imaged.
void checkBonds(const std::vector<double>& c, int m, double rin, const std::string& where)
{
   const int natom = c.size() / 3;
   for (int i : molAtoms(m)) {
      if (i >= natom)
         continue;
      for (int jj = 0; jj < couple::n12[i]; ++jj) {
         const int k = couple::i12[i][jj] - 1;
         if (k >= natom)
            continue;
         double d2 = 0;
         for (int b = 0; b < 3; ++b)
            d2 += (c[3 * i + b] - c[3 * k + b]) * (c[3 * i + b] - c[3 * k + b]);
         if (d2 > rin * rin)
            TINKER_THROW(format("CV  --  Bond %d-%d Spans %.2f Angstroms %s: Its Molecules Must Be Whole", i + 1, k + 1,
               std::sqrt(d2), where));
      }
   }
}

// Refuses reference r unless the molecules of set s are whole in it, as a
// Tinker file stores them: no bond between two atoms in the file longer than
// the inscribed radius of its box. The center of a molecule in \c center is
// taken (#molCenter), so the file must hold every atom of it; of the others
// it needs only the atoms of the set. Without a periodic box nothing is
// placed, so nothing is checked.
void checkWhole(int r, int s, const std::vector<int>& center)
{
   if (not bound::use_bounds)
      return;
   const auto& ref = host.ref[r];
   const auto& p = ref.xyz;
   const int natom = p.size() / 3;
   RefBox box(ref);
   const double rin = boxInscribedRadiusTinker();
   for (int m : host.set[s].mol) {
      if (contains(center, m))
         for (int i : molAtoms(m))
            if (i >= natom)
               TINKER_THROW(format("CV  --  Reference %s Has %d Atoms, Too Few for Atom %d in a Molecule of Set %s",
                  ref.name, natom, i + 1, host.set[s].name));
      checkBonds(p, m, rin, "in Reference " + ref.name);
   }
}

// Refuses a fit set that leaves the rotation about a line undetermined. At
// the reference, C = sum of w y y^T with eigenvalues s1 >= s2 >= s3, and the
// eigenvalues of N(C) are s1+s2+s3 and s1-s2-s3 next, so the gap that every
// derivative of the fit divides by is 2 (s2 + s3), relative to the trace.
void checkFitSet(int s, int r, bool mass, const std::string& cv)
{
   const auto p = refPlaceSet(r, s);
   const auto w = setWeights(s, mass);
   double yc[3];
   weightedCenter(yc, p, w);
   double c[3][3] = {};
   for (size_t j = 0; j < w.size(); ++j)
      for (int u = 0; u < 3; ++u)
         for (int v = 0; v < 3; ++v)
            c[u][v] += w[j] * (p[3 * j + u] - yc[u]) * (p[3 * j + v] - yc[v]);
   // the largest eigenvalue of the symmetric 3x3 C, in closed form
   const double tr = c[0][0] + c[1][1] + c[2][2];
   const double q = tr / 3;
   const double p1 = c[0][1] * c[0][1] + c[0][2] * c[0][2] + c[1][2] * c[1][2];
   const double p2 = (c[0][0] - q) * (c[0][0] - q) + (c[1][1] - q) * (c[1][1] - q)
      + (c[2][2] - q) * (c[2][2] - q) + 2 * p1;
   double s1 = q;
   if (p2 > 0) {
      const double pp = std::sqrt(p2 / 6);
      double b[3][3];
      for (int u = 0; u < 3; ++u)
         for (int v = 0; v < 3; ++v)
            b[u][v] = (c[u][v] - (u == v ? q : 0)) / pp;
      const double det = b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[2][1]) -
         b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0]) + b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0]);
      const double rr = std::max(-1.0, std::min(1.0, det / 2));
      s1 = q + 2 * pp * std::cos(std::acos(rr) / 3);
   }
   if (not(tr > 0) or 2 * (tr - s1) < 1.0e-3 * tr)
      TINKER_THROW(format("CV  --  Fit Set %s of CV %s Is Too Close to a Line to Fix a Rotation", host.set[s].name,
         cv));
}

// the fit record of an RMSD CV: its fit set, reference and MASS flag
std::tuple<int, int, bool> fitKey(const HostCv& v)
{
   return std::make_tuple(v.fit() >= 0 ? v.fit() : v.set[0], v.ref, v.mass);
}

// Whether the sums place set s molecule by molecule from the molecule of its
// first atom (#colvarSetPlace): it spans molecules in a periodic box, and its
// center (a set of a DISTANCE, ANGLE, TORSION or POSITION) or the sums of its
// fit record are read. Set A of an RMSD CV fitted on another set reads neither:
// its slots are placed as #rmsdMolecules says.
bool placedSet(int s)
{
   if (not bound::use_bounds or host.set[s].mol.size() < 2)
      return false;
   for (const auto& h : host.fit)
      if (h.set == s)
         return true;
   for (const auto& v : host.cv)
      if (v.type != ColvarType::RMSD and std::find(v.set, v.set + 4, s) != v.set + 4)
         return true;
   return false;
}
}

std::vector<double> refPlaceSet(int r, int s)
{
   const auto& ref = host.ref[r];
   RefBox box(ref);
   return placeSet(ref.xyz, s, colvarPlaceLimit(boxInscribedRadiusTinker()), "in Reference " + ref.name);
}

std::vector<double> refPlaceAgainst(int r, int sa, int sf, bool mass)
{
   const auto& ref = host.ref[r];
   RefBox box(ref);
   return placeAgainst(ref.xyz, sa, sf, setWeights(sf, mass), colvarPlaceLimit(boxInscribedRadiusTinker()),
      "in Reference " + ref.name);
}

void checkReference(const HostCv& v)
{
   const int sa = v.set[0], sf = v.fit();
   // the molecules are placed whole by their centers, so the reference must
   // hold them whole
   const auto center = centerMolecules(sa, sf);
   checkWhole(v.ref, sa, center);
   if (sf >= 0)
      checkWhole(v.ref, sf, center);
   checkFitSet(sf >= 0 ? sf : sa, v.ref, v.mass, v.name);
   if (sf >= 0)
      refPlaceAgainst(v.ref, sa, sf, v.mass);
}

void makeFits()
{
   for (const auto& v : host.cv)
      if (v.type == ColvarType::RMSD and v.fit() != kFitNone)
         host.fitkey.emplace(fitKey(v), 0);
   // the map orders the records by set first
   for (auto& kv : host.fitkey) {
      HostFit h = {};
      std::tie(h.set, h.ref, h.mass) = kv.first;
      h.w = setWeights(h.set, h.mass);
      h.y = refPlaceSet(h.ref, h.set);
      weightedCenter(h.yc, h.y, h.w);
      kv.second = host.fit.size();
      host.fit.push_back(h);
   }
}

int fitOf(const HostCv& v)
{
   if (v.fit() == kFitNone)
      return -1;
   const auto it = host.fitkey.find(fitKey(v));
   if (it == host.fitkey.end())
      TINKER_THROW(format("CV  --  No Fit Record for RMSD CV %s", v.name));
   return it->second;
}

void makeRows()
{
   host.rows = HostRows{};
   host.rows.placed.assign(host.set.size(), 0);
   if (not bound::use_bounds)
      return;
   for (size_t s = 0; s < host.set.size(); ++s)
      host.rows.placed[s] = placedSet(s);
   auto add = [](int m) {
      if (host.rows.row.count(m) == 0) {
         host.rows.row[m] = host.rows.mol.size();
         host.rows.mol.push_back(m);
      }
   };
   for (size_t s = 0; s < host.set.size(); ++s)
      if (host.rows.placed[s])
         for (int m : host.set[s].mol)
            add(m);
   host.rows.npre = host.rows.mol.size();
   for (const auto& v : host.cv)
      if (v.type == ColvarType::RMSD)
         for (int m : rmsdMolecules(v.set[0], v.fit()).out)
            add(m);
}

void checkStart()
{
   if (not bound::use_bounds)
      return;
   std::vector<double> c(3 * atoms::n);
   for (int k = 0; k < atoms::n; ++k) {
      c[3 * k] = atoms::x[k];
      c[3 * k + 1] = atoms::y[k];
      c[3 * k + 2] = atoms::z[k];
   }
   const double rin = boxInscribedRadiusTinker();
   std::vector<char> whole(host.set.size());
   for (size_t s = 0; s < host.set.size(); ++s)
      whole[s] = (host.set[s].atom.size() > 1);
   for (const auto& v : host.cv)
      if (v.type != ColvarType::POSITION)
         for (int s : v.set)
            if (s >= 0)
               whole[s] = 1;
   std::vector<char> seen(molcul::nmol, 0);
   for (size_t s = 0; s < host.set.size(); ++s)
      if (whole[s])
         for (int m : host.set[s].mol)
            if (not seen[m]) {
               seen[m] = 1;
               checkBonds(c, m, rin, "at the Start");
            }
   const double rlim = colvarPlaceLimit(rin);
   for (size_t s = 0; s < host.set.size(); ++s)
      if (host.rows.placed[s])
         setShifts(c, s, rlim, "at the Start");
   for (const auto& v : host.cv)
      if (v.type == ColvarType::RMSD and v.fit() >= 0)
         placeAgainst(c, v.set[0], v.fit(), setWeights(v.fit(), v.mass), rlim, "at the Start");
}
}
}
