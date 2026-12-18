#include "ff/colvar.h"
#include "ff/atom.h"
#include "ff/box.h"
#include "ff/dlmda.h"
#include "ff/energy.h"
#include "ff/potent.h"
#include "math/zero.h"
#include "md/misc.h"
#include "tool/accasync.h"
#include "tool/darray.h"
#include "tool/error.h"
#include "tool/externfunc.h"
#include "tool/iofortstr.h"
#include "tool/ioprint.h"
#include "tool/iotext.h"
#include <tinker/detail/atomid.hh>
#include <tinker/detail/atoms.hh>
#include <tinker/detail/bound.hh>
#include <tinker/detail/boxes.hh>
#include <tinker/detail/couple.hh>
#include <tinker/detail/keys.hh>
#include <tinker/detail/molcul.hh>
#include <tinker/detail/mutant.hh>
#include <tinker/routines.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>

namespace tinker {
namespace {
// a CV-PERMUTE group, one list of atoms per labelling, 0-based: [0] the
// atoms of the group (the identity), and [l] the atoms whose reference
// positions they take under labelling l
using HostPerm = std::vector<std::vector<int>>;

struct HostSet
{
   std::string name;
   std::vector<int> atom;      // 0-based, in the order given
   std::vector<int> mol;       // its molecules, in the order they first appear (#setMolecules)
   std::vector<HostPerm> perm; // its CV-PERMUTE groups, read by the RMSD CVs of the set
};

// iarg on the host: DISTANCE, sets A and B; RMSD, set A, the fit set or
// kFitSelf or kFitNone, the reference and the MASS flag; ANGLE, sets A, B and
// C; TORSION, sets A, B, C and D. The device iarg of an RMSD CV differs
// (#Colvar::iarg).
struct HostCv
{
   std::string name;
   ColvarType type;
   int iarg[4];
   int slot0, slot1;
};

// the number of atom sets a CV of a geometric type takes, the centers it is a
// function of; zero for RMSD
int geomSets(ColvarType t)
{
   return (t == ColvarType::DISTANCE ? 2 : (t == ColvarType::ANGLE ? 3 : (t == ColvarType::TORSION ? 4 : 0)));
}

// angles in radians on the device and in degrees in the keys
bool angular(ColvarType t)
{
   return t == ColvarType::ANGLE or t == ColvarType::TORSION;
}
const int kFitSelf = -1; // fitted on set A itself
const int kFitNone = -2; // FIT NONE: the fixed frame

// a RESTRAIN-CV (or LAMBDA-CV) line, its mode a ColvarCouple: CENTER moves the
// center from qmin to qmax; FIXED holds a flat-bottom restraint whose walls are
// qmin and qmax, and ON and OFF switch it; WINDOW moves the walls of a full
// flat bottom from qmin and qmax to qlo1 and qhi1, which are 0 otherwise
struct HostCouple
{
   int cv;
   double k, qmin, qmax, qlo1, qhi1;
   int mode;
};

// a reference structure of CV-REFERENCE: the positions of its atoms, 0-based
struct HostRef
{
   std::string name;
   std::vector<double> xyz; // three per atom
   bool hasbox;             // the file has a box line
   double box[6];           // its a, b, c, alpha, beta and gamma
};

// a fit record: the fit set of RMSD CVs with one reference and weighting
struct HostFit
{
   int set, ref, mass;
   int off;          // first entry in fwt and fyref
   double yc[3];     // weighted center of the placed reference positions of the set
   std::vector<double> w; // weight of each atom of the set
   std::vector<double> y; // placed reference positions of the set (refPlaceSet)
};

std::vector<HostSet> s_set;
std::vector<HostCv> s_cv;
std::vector<HostCouple> s_couple;
std::vector<HostRef> s_ref;
std::vector<HostFit> s_fit;
std::map<std::tuple<int, int, int>, int> s_fitkey; // fit set, reference, MASS -> index in s_fit

std::string upcased(std::string s)
{
   Text::upcase(s);
   return s;
}

bool goodName(const std::string& s)
{
   return s.size() and std::isalpha(static_cast<unsigned char>(s[0]));
}

int findSet(const std::string& name)
{
   for (size_t i = 0; i < s_set.size(); ++i)
      if (s_set[i].name == name)
         return i;
   return -1;
}

int findRef(const std::string& name)
{
   for (size_t i = 0; i < s_ref.size(); ++i)
      if (s_ref[i].name == name)
         return i;
   return -1;
}

// the whole word as a number; a word with anything after the number, as in
// "10-12", cannot be read (std::invalid_argument)
int wholeInt(const std::string& w)
{
   size_t len;
   const int v = std::stoi(w, &len);
   if (len != w.size())
      throw std::invalid_argument(w);
   return v;
}

double wholeReal(const std::string& w)
{
   size_t len;
   const double v = std::stod(w, &len);
   if (len != w.size())
      throw std::invalid_argument(w);
   return v;
}

// the words of key line i, commas taken as blanks; with slash, a slash is a
// word of its own, even when it touches a number
std::vector<std::string> keyWords(int i, bool slash = false)
{
   FstrView record = keys::keyline[i];
   std::string line = record.trim();
   std::replace(line.begin(), line.end(), ',', ' ');
   if (slash) {
      std::string spaced;
      for (char ch : line)
         if (ch == '/')
            spaced += " / ";
         else
            spaced += ch;
      line = spaced;
   }
   return Text::split(line);
}

// appends the atoms from word j0 on, where "-i j" is the range i to j; kw,
// the keyword of the line, starts the messages
void readAtoms(const std::vector<std::string>& vs, size_t j0, const std::string& set, std::vector<int>& list,
   const char* kw = "CV-ATOMS")
{
   try {
      for (size_t j = j0; j < vs.size(); ++j) {
         const int first = wholeInt(vs[j]);
         const int last = (first < 0 and j + 1 < vs.size()) ? wholeInt(vs[++j]) : std::abs(first);
         if (last < std::abs(first))
            TINKER_THROW(format("%s  --  Atom Range %d to %d of Set %s Is Empty", kw, std::abs(first), last, set));
         for (int k = std::abs(first); k <= last; ++k) {
            if (k < 1 or k > atoms::n)
               TINKER_THROW(format("%s  --  Atom %d of Set %s Is Out of Range", kw, k, set));
            list.push_back(k - 1);
         }
      }
   } catch (const std::logic_error&) {
      TINKER_THROW(format("%s  --  Cannot Read the Atoms of Set %s", kw, set));
   }
}

// the molecule of atom k, 0-based
int molOf(int k)
{
   return molcul::molcule[k] - 1;
}

// the atoms of molecule m, 0-based, the first of them first
std::vector<int> molAtoms(int m)
{
   std::vector<int> a;
   for (int i = molcul::imol[2 * m] - 1; i < molcul::imol[2 * m + 1]; ++i)
      a.push_back(molcul::kmol[i] - 1);
   return a;
}

bool hasAtom(const std::vector<int>& as, int k)
{
   return std::find(as.begin(), as.end(), k) != as.end();
}

void parseSets()
{
   for (int i = 0; i < keys::nkey; ++i) {
      auto vs = keyWords(i);
      if (vs.size() == 0 or upcased(vs[0]) != "CV-ATOMS")
         continue;
      if (vs.size() < 3)
         TINKER_THROW("CV-ATOMS  --  Give the Name and the Atoms of the Set");
      const std::string name = upcased(vs[1]);
      if (not goodName(name))
         TINKER_THROW(format("CV-ATOMS  --  Set Name %s Must Start with a Letter", name));
      int is = findSet(name);
      if (is < 0) {
         is = s_set.size();
         s_set.push_back({name, {}});
      }
      readAtoms(vs, 2, name, s_set[is].atom);
   }

   for (const auto& s : s_set) {
      auto sorted = s.atom;
      std::sort(sorted.begin(), sorted.end());
      auto dup = std::adjacent_find(sorted.begin(), sorted.end());
      if (dup != sorted.end())
         TINKER_THROW(format("CV-ATOMS  --  Atom %d Is Listed Twice in Set %s", *dup + 1, s.name));
      double m = 0;
      for (int k : s.atom)
         m += atomid::mass[k];
      if (m <= 0)
         TINKER_THROW(format("CV-ATOMS  --  Set %s Has No Mass", s.name));
   }
   // the molecules of each set, in the order they first appear
   std::vector<char> seen(molcul::nmol, 0);
   for (auto& s : s_set) {
      for (int k : s.atom)
         if (not seen[molOf(k)]) {
            seen[molOf(k)] = 1;
            s.mol.push_back(molOf(k));
         }
      for (int m : s.mol)
         seen[m] = 0;
   }
}

// CV-PERMUTE  set  a1 ... an  /  b1 ... bn  [/ ...]: one group of the set,
// its atoms and the other labellings, atom a_k taking the reference position
// of b_k; read after the sets
void parsePermutes()
{
   for (int i = 0; i < keys::nkey; ++i) {
      const auto first = keyWords(i);
      if (first.size() == 0 or upcased(first[0]) != "CV-PERMUTE")
         continue;
      const auto vs = keyWords(i, true);
      if (vs.size() < 2)
         TINKER_THROW("CV-PERMUTE  --  Give the Atom Set, Its Atoms and the Other Labellings");
      const std::string name = upcased(vs[1]);
      const int is = findSet(name);
      if (is < 0)
         TINKER_THROW(format("CV-PERMUTE  --  Atom Set %s Is Not Defined by CV-ATOMS", name));
      // the lists between the slashes
      std::vector<std::vector<std::string>> lists(1);
      for (size_t j = 2; j < vs.size(); ++j) {
         if (vs[j] == "/")
            lists.emplace_back();
         else
            lists.back().push_back(vs[j]);
      }
      const bool empty = std::any_of(lists.begin(), lists.end(), [](const auto& l) { return l.empty(); });
      if (lists.size() < 2 or empty)
         TINKER_THROW(format("CV-PERMUTE  --  Give the Atoms of a Group of Set %s, Then Each Other Labelling After /",
            name));
      HostPerm h;
      for (const auto& l : lists) {
         h.emplace_back();
         readAtoms(l, 0, name, h.back(), "CV-PERMUTE");
      }
      const auto& a = h[0];
      const int na = a.size();
      if (na < 2)
         TINKER_THROW(format("CV-PERMUTE  --  A Group of Set %s Needs at Least Two Atoms", name));
      auto sorted = a;
      std::sort(sorted.begin(), sorted.end());
      const auto dup = std::adjacent_find(sorted.begin(), sorted.end());
      if (dup != sorted.end())
         TINKER_THROW(format("CV-PERMUTE  --  Atom %d Is Listed Twice in a Group of Set %s", *dup + 1, name));
      for (int k : a) {
         if (not hasAtom(s_set[is].atom, k))
            TINKER_THROW(format("CV-PERMUTE  --  Atom %d Is Not in Set %s", k + 1, name));
         for (const auto& other : s_set[is].perm)
            if (hasAtom(other[0], k))
               TINKER_THROW(format("CV-PERMUTE  --  Atom %d Is in Two Groups of Set %s", k + 1, name));
      }
      for (size_t l = 1; l < h.size(); ++l) {
         const auto& b = h[l];
         if ((int)b.size() != na)
            TINKER_THROW(format("CV-PERMUTE  --  Labelling %d of a Group of Set %s Lists %d Atom(s) Where the Group "
                                "Has %d",
               (int)l + 1, name, (int)b.size(), na));
         auto sb = b;
         std::sort(sb.begin(), sb.end());
         if (sb != sorted)
            TINKER_THROW(format("CV-PERMUTE  --  Labelling %d of a Group of Set %s Is Not a Reordering of Its Atoms",
               (int)l + 1, name));
         for (size_t m = 0; m < l; ++m)
            if (h[m] == b)
               TINKER_THROW(format("CV-PERMUTE  --  Labelling %d of a Group of Set %s Repeats Labelling %d", (int)l + 1,
                  name, (int)m + 1));
         // only atoms of one type, so of one mass, may take each other's place
         for (int k = 0; k < na; ++k)
            if (atoms::type[a[k]] != atoms::type[b[k]] or atomid::mass[a[k]] != atomid::mass[b[k]])
               TINKER_THROW(format("CV-PERMUTE  --  Atoms %d and %d of Set %s Differ in Atom Type or Mass", a[k] + 1,
                  b[k] + 1, name));
      }
      s_set[is].perm.push_back(h);
   }
}

bool isReal(const std::string& w)
{
   try {
      wholeReal(w);
      return true;
   } catch (const std::logic_error&) {
      return false;
   }
}

// the atom positions of a Tinker xyz file: the count on the first line, an
// optional box line, then one line per atom with x, y and z in words 3 to 5
HostRef readXyz(const std::string& file, const std::string& name)
{
   HostRef ref = {};
   ref.name = name;
   std::ifstream in(file);
   if (not in)
      TINKER_THROW(format("CV-REFERENCE  --  Cannot Open File %s of Reference %s", file, name));
   std::string line;
   int n = 0;
   try {
      std::getline(in, line);
      auto vs = Text::split(line);
      n = (vs.size() ? std::stoi(vs[0]) : 0);
   } catch (const std::logic_error&) {
      n = 0;
   }
   if (n <= 0)
      TINKER_THROW(format("CV-REFERENCE  --  Cannot Read the Number of Atoms of File %s", file));
   std::vector<double>& xyz = ref.xyz;
   bool first = true;
   while ((int)xyz.size() < 3 * n) {
      if (not std::getline(in, line))
         TINKER_THROW(format("CV-REFERENCE  --  File %s Ends Before Atom %d", file, (int)xyz.size() / 3 + 1));
      auto vs = Text::split(line);
      if (vs.size() == 0)
         continue;
      // a box line has a number where an atom line has its name: the axes,
      // then the angles, 90 degrees if left out
      if (first and vs.size() >= 2 and isReal(vs[1])) {
         first = false;
         try {
            if (vs.size() < 3)
               throw std::invalid_argument(line);
            for (int j = 0; j < 6; ++j)
               ref.box[j] = (j < (int)vs.size() ? wholeReal(vs[j]) : 90.0);
         } catch (const std::logic_error&) {
            TINKER_THROW(format("CV-REFERENCE  --  Cannot Read the Box Line of File %s", file));
         }
         ref.hasbox = true;
         continue;
      }
      first = false;
      const int k = xyz.size() / 3 + 1;
      try {
         if (vs.size() < 5)
            throw std::invalid_argument(line);
         for (int j = 2; j < 5; ++j)
            xyz.push_back(wholeReal(vs[j]));
      } catch (const std::logic_error&) {
         TINKER_THROW(format("CV-REFERENCE  --  Cannot Read Atom %d of File %s", k, file));
      }
   }
   return ref;
}

// CV-REFERENCE  name  file
void parseReferences()
{
   for (int i = 0; i < keys::nkey; ++i) {
      // split at blanks only, not at commas, so the file name stays whole
      FstrView record = keys::keyline[i];
      const auto vs = Text::split(record.trim());
      if (vs.size() == 0 or upcased(vs[0]) != "CV-REFERENCE")
         continue;
      if (vs.size() != 3)
         TINKER_THROW("CV-REFERENCE  --  Give the Name and the File of the Reference");
      const std::string name = upcased(vs[1]);
      if (not goodName(name))
         TINKER_THROW(format("CV-REFERENCE  --  Reference Name %s Must Start with a Letter", name));
      if (findRef(name) >= 0)
         TINKER_THROW(format("CV-REFERENCE  --  Reference %s Is Defined Twice", name));
      s_ref.push_back(readXyz(vs[2], name)); // as given, not upcased
   }
}

// the weights of the atoms of set s: 1/n, or m/M with MASS
std::vector<double> setWeights(int s, int mass)
{
   const auto& a = s_set[s].atom;
   std::vector<double> w(a.size(), 1.0 / a.size());
   if (mass) {
      double m = 0;
      for (int k : a)
         m += atomid::mass[k];
      for (size_t j = 0; j < a.size(); ++j)
         w[j] = atomid::mass[a[j]] / m;
   }
   return w;
}

// the molecules of the atoms of set s, in the order they first appear
const std::vector<int>& setMolecules(int s)
{
   return s_set[s].mol;
}

bool hasMolecule(const std::vector<int>& ms, int m)
{
   return std::find(ms.begin(), ms.end(), m) != ms.end();
}

// How an RMSD CV of set A sa and fit set sf (kFitSelf: A itself, kFitNone:
// none) places the atoms of A, the one rule for the references
// (#placeAgainst, #centerMolecules), the start (#checkStart), the molecule
// rows (#makeRows) and the device (#Colvar::gplace). fit: the molecules of
// the fit set, placed as that set is (#placeSet) from anchor, the molecule
// of its first atom; out: the molecules of A outside them, each placed
// against the fit center. With FIT NONE nothing is placed and anchor is -1.
struct RmsdMolecules
{
   int anchor = -1;
   std::vector<int> fit, out;
};

RmsdMolecules rmsdMolecules(int sa, int sf)
{
   RmsdMolecules r;
   if (sf == kFitNone)
      return r;
   r.fit = setMolecules(sf >= 0 ? sf : sa);
   r.anchor = r.fit[0];
   for (int m : setMolecules(sa))
      if (not hasMolecule(r.fit, m))
         r.out.push_back(m);
   return r;
}

// the mass-weighted center of molecule m from positions c, three per atom; a
// molecule is whole, so its atoms are not imaged
void molCenter(double xm[3], const std::vector<double>& c, int m)
{
   xm[0] = xm[1] = xm[2] = 0;
   double mt = 0;
   for (int k : molAtoms(m)) {
      const double wk = atomid::mass[k];
      for (int b = 0; b < 3; ++b)
         xm[b] += wk * c[3 * k + b];
      mt += wk;
   }
   for (int b = 0; b < 3; ++b)
      xm[b] /= mt;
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
                      molAtoms(m)[0] + 1, s_set[s].name, r)
         + where + format(", More Than Half the Box Less 1 Angstrom (%.2f)", rlim));
   sh[m] = {di[0] - d[0], di[1] - d[1], di[2] - d[2]};
}

// The shifts of the molecules of set s: each at the copy whose center is
// nearest that of the anchor molecule, the molecule of the first atom of the
// set, which is not moved. Without a periodic box none moves.
Shifts setShifts(const std::vector<double>& c, int s, double rlim, const std::string& where)
{
   Shifts sh;
   const auto ms = setMolecules(s);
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
   const auto& a = s_set[s].atom;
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
      const auto pf = shifted(c, sf, sh);
      double fc[3] = {0, 0, 0};
      for (size_t j = 0; j < wf.size(); ++j)
         for (int b = 0; b < 3; ++b)
            fc[b] += wf[j] * pf[3 * j + b];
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
   const auto& ref = s_ref[r];
   const auto& p = ref.xyz;
   const int natom = p.size() / 3;
   RefBox box(ref);
   const double rin = boxInscribedRadiusTinker();
   for (int m : setMolecules(s)) {
      if (hasMolecule(center, m))
         for (int i : molAtoms(m))
            if (i >= natom)
               TINKER_THROW(format("CV  --  Reference %s Has %d Atoms, Too Few for Atom %d in a Molecule of Set %s",
                  ref.name, natom, i + 1, s_set[s].name));
      checkBonds(p, m, rin, "in Reference " + ref.name);
   }
}

// The reference positions of the atoms of set s, three per atom, placed as
// the CVs place the atoms (#placeSet), in the box of the box line of the
// reference or in the box of the system without one.
std::vector<double> refPlaceSet(int r, int s)
{
   const auto& ref = s_ref[r];
   RefBox box(ref);
   return placeSet(ref.xyz, s, colvarPlaceLimit(boxInscribedRadiusTinker()), "in Reference " + ref.name);
}

// The reference positions of set sa of an RMSD CV fitted on set sf with the
// MASS flag mass, placed as the CVs place them (#placeAgainst).
std::vector<double> refPlaceAgainst(int r, int sa, int sf, int mass)
{
   const auto& ref = s_ref[r];
   RefBox box(ref);
   return placeAgainst(ref.xyz, sa, sf, setWeights(sf, mass), colvarPlaceLimit(boxInscribedRadiusTinker()),
      "in Reference " + ref.name);
}

// the weighted center of placed reference positions
void refCenter(double yc[3], const std::vector<double>& y, const std::vector<double>& w)
{
   yc[0] = yc[1] = yc[2] = 0;
   for (size_t j = 0; j < w.size(); ++j)
      for (int b = 0; b < 3; ++b)
         yc[b] += w[j] * y[3 * j + b];
}

// Refuses a fit set that leaves the rotation about a line undetermined. At
// the reference, C = sum of w y y^T with eigenvalues s1 >= s2 >= s3, and the
// eigenvalues of N(C) are s1+s2+s3 and s1-s2-s3 next, so the gap that every
// derivative of the fit divides by is 2 (s2 + s3), relative to the trace.
void checkFitSet(int s, int r, int mass, const std::string& cv)
{
   const auto p = refPlaceSet(r, s);
   const auto w = setWeights(s, mass);
   double yc[3];
   refCenter(yc, p, w);
   double c[3][3] = {};
   for (size_t j = 0; j < w.size(); ++j)
      for (int u = 0; u < 3; ++u)
         for (int v = 0; v < 3; ++v)
            c[u][v] += w[j] * (p[3 * j + u] - yc[u]) * (p[3 * j + v] - yc[v]);
   // the largest eigenvalue of the symmetric 3x3 C, in closed form
   const double tr = c[0][0] + c[1][1] + c[2][2];
   const double q = tr / 3;
   const double p1 = c[0][1] * c[0][1] + c[0][2] * c[0][2] + c[1][2] * c[1][2];
   const double p2 = (c[0][0] - q) * (c[0][0] - q) + (c[1][1] - q) * (c[1][1] - q) + (c[2][2] - q) * (c[2][2] - q) + 2 * p1;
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
      TINKER_THROW(format("CV  --  Fit Set %s of CV %s Is Too Close to a Line to Fix a Rotation", s_set[s].name, cv));
}

int needSet(const std::string& word, const std::string& cv)
{
   const int is = findSet(upcased(word));
   if (is < 0)
      TINKER_THROW(format("CV  --  Atom Set %s of CV %s Is Not Defined by CV-ATOMS", upcased(word), cv));
   return is;
}

void parseCvs()
{
   int nslot = 0;
   for (int i = 0; i < keys::nkey; ++i) {
      auto vs = keyWords(i);
      if (vs.size() == 0 or upcased(vs[0]) != "CV")
         continue;
      if (vs.size() < 3)
         TINKER_THROW("CV  --  Give the Name and the Type of the CV");
      HostCv c = {};
      c.name = upcased(vs[1]);
      if (not goodName(c.name))
         TINKER_THROW(format("CV  --  CV Name %s Must Start with a Letter", c.name));
      if (colvarFind(c.name) >= 0)
         TINKER_THROW(format("CV  --  CV %s Is Defined Twice", c.name));
      const std::string type = upcased(vs[2]);
      if (type == "DISTANCE") {
         if (vs.size() != 5)
            TINKER_THROW(format("CV  --  DISTANCE CV %s Takes Two Atom Sets", c.name));
         const int sa = needSet(vs[3], c.name);
         const int sb = needSet(vs[4], c.name);
         if (sa == sb)
            TINKER_THROW(format("CV  --  DISTANCE CV %s Needs Two Different Atom Sets", c.name));
         c.type = ColvarType::DISTANCE;
         c.iarg[0] = sa;
         c.iarg[1] = sb;
         c.slot0 = nslot;
         nslot += s_set[sa].atom.size() + s_set[sb].atom.size();
         c.slot1 = nslot;
      } else if (type == "ANGLE" or type == "TORSION") {
         // CV  name  ANGLE  A B C;  CV  name  TORSION  A B C D
         const bool tor = (type == "TORSION");
         const int ns = (tor ? 4 : 3);
         if ((int)vs.size() != 3 + ns)
            TINKER_THROW(format("CV  --  %s CV %s Takes %s Atom Sets", type, c.name, tor ? "Four" : "Three"));
         for (int k = 0; k < ns; ++k)
            c.iarg[k] = needSet(vs[3 + k], c.name);
         for (int k = 0; k + 1 < ns; ++k)
            if (c.iarg[k] == c.iarg[k + 1])
               TINKER_THROW(format("CV  --  %s CV %s Needs Different Neighboring Atom Sets", type, c.name));
         // a torsion with A = C, B = D or A = D reads 0 everywhere
         if (c.iarg[0] == c.iarg[2])
            TINKER_THROW(format("CV  --  %s CV %s Needs Different Atom Sets A and C", type, c.name));
         if (tor and c.iarg[1] == c.iarg[3])
            TINKER_THROW(format("CV  --  TORSION CV %s Needs Different Atom Sets B and D", c.name));
         if (tor and c.iarg[0] == c.iarg[3])
            TINKER_THROW(format("CV  --  TORSION CV %s Needs Different Atom Sets A and D", c.name));
         c.type = (tor ? ColvarType::TORSION : ColvarType::ANGLE);
         c.slot0 = nslot;
         for (int k = 0; k < ns; ++k)
            nslot += s_set[c.iarg[k]].atom.size();
         c.slot1 = nslot;
      } else if (type == "RMSD") {
         // CV  name  RMSD  set  ref  [FIT set|NONE]  [MASS]
         if (vs.size() < 5)
            TINKER_THROW(format("CV  --  RMSD CV %s Takes an Atom Set and a Reference", c.name));
         const int sa = needSet(vs[3], c.name);
         const int r = findRef(upcased(vs[4]));
         if (r < 0)
            TINKER_THROW(format("CV  --  Reference %s of CV %s Is Not Defined by CV-REFERENCE", upcased(vs[4]), c.name));
         int sf = kFitSelf, mass = 0;
         bool gotfit = false;
         for (size_t j = 5; j < vs.size(); ++j) {
            const std::string w = upcased(vs[j]);
            if (w == "FIT" and not gotfit and j + 1 < vs.size()) {
               gotfit = true;
               const std::string f = upcased(vs[++j]);
               sf = (f == "NONE" ? kFitNone : needSet(f, c.name));
            } else if (w == "MASS" and not mass) {
               mass = 1;
            } else {
               TINKER_THROW(format("CV  --  Cannot Read the Options of RMSD CV %s", c.name));
            }
         }
         if (sf == sa)
            sf = kFitSelf;
         // a labelling of A may not move the fit, so a set with CV-PERMUTE
         // groups is fitted on another set, or on none
         if (s_set[sa].perm.size() and sf == kFitSelf)
            TINKER_THROW(format("CV  --  RMSD CV %s Fits Set %s on Itself, Which Has CV-PERMUTE Groups: Fit It on "
                                "Another Set or NONE",
               c.name, s_set[sa].name));
         if (sf >= 0) {
            if (s_set[sf].perm.size())
               TINKER_THROW(format("CV  --  Fit Set %s of RMSD CV %s Has CV-PERMUTE Groups, Which a Fit Set Cannot Have",
                  s_set[sf].name, c.name));
            for (const auto& h : s_set[sa].perm)
               for (int k : h[0])
                  if (hasAtom(s_set[sf].atom, k))
                     TINKER_THROW(format("CV  --  Atom %d of a CV-PERMUTE Group of Set %s Is in Fit Set %s of RMSD CV %s",
                        k + 1, s_set[sa].name, s_set[sf].name, c.name));
         }
         const int natom = s_ref[r].xyz.size() / 3;
         for (int s : {sa, sf})
            if (s >= 0)
               for (int k : s_set[s].atom)
                  if (k >= natom)
                     TINKER_THROW(format("CV  --  Reference %s Has %d Atoms, Too Few for Atom %d of Set %s", s_ref[r].name,
                        natom, k + 1, s_set[s].name));
         if (sf == kFitNone) {
            if (bound::use_bounds)
               TINKER_THROW(format("CV  --  RMSD CV %s Cannot Use FIT NONE in a Periodic Box", c.name));
         } else {
            const int fs = (sf >= 0 ? sf : sa);
            if (s_set[fs].atom.size() < 3)
               TINKER_THROW(format("CV  --  Fit Set %s of CV %s Needs at Least Three Atoms", s_set[fs].name, c.name));
            // the molecules are placed whole by their centers, so the
            // reference must hold them whole
            const auto center = centerMolecules(sa, sf);
            checkWhole(r, sa, center);
            if (sf >= 0)
               checkWhole(r, sf, center);
            checkFitSet(fs, r, mass, c.name);
            if (sf >= 0)
               refPlaceAgainst(r, sa, sf, mass);
         }
         c.type = ColvarType::RMSD;
         c.iarg[0] = sa;
         c.iarg[1] = sf;
         c.iarg[2] = r;
         c.iarg[3] = mass;
         c.slot0 = nslot;
         nslot += s_set[sa].atom.size() + (sf >= 0 ? s_set[sf].atom.size() : 0);
         c.slot1 = nslot;
      } else {
         TINKER_THROW(format("CV  --  Unknown Type %s of CV %s", type, c.name));
      }
      s_cv.push_back(c);
   }
}

// the words of one restraint line: whether it is of the deprecated alias
// LAMBDA-CV, its form (a ColvarCouple), and where K, qmin and qmax are in the
// line, and the final walls of a window (0 for the other forms)
struct CoupleWords
{
   bool alias;
   int mode;
   size_t k, lo, hi, lo1, hi1;

   // the keyword as written, to start the messages
   const char* kw() const
   {
      return alias ? "LAMBDA-CV" : "RESTRAIN-CV";
   }
};

// RESTRAIN-CV  cv  K  q0                         (fixed harmonic)
// RESTRAIN-CV  cv  K  qlo  qhi                   (fixed flat bottom)
// RESTRAIN-CV  cv  K  qlo  qhi  ON|OFF           (switched flat bottom)
// RESTRAIN-CV  cv  K  qlo  qhi  TO  qlo1  qhi1   (moving flat bottom)
// RESTRAIN-CV  cv  K  q0  TO  q1                 (moving center)
// six words are either of the last two forms, told apart by the words
CoupleWords readRestrainCv(const std::vector<std::string>& vs)
{
   const bool alias = false;
   const size_t n = vs.size();
   auto up = [&](size_t j) { return (j < n ? upcased(vs[j]) : std::string()); };
   const std::string cv = up(1);
   if (up(2) == "FLAT")
      TINKER_THROW(format("RESTRAIN-CV  --  FLAT Is a Word of LAMBDA-CV Only; Give the Force Constant, qlo and "
                          "qhi of CV %s, Then ON, OFF, or TO and the Final qlo and qhi, if Wanted",
         cv));
   // TO after q0 starts a moving center, TO after qhi a moving flat bottom
   const bool to4 = (up(4) == "TO"), to5 = (up(5) == "TO");
   if (n == 4)
      return {alias, (int)ColvarCouple::FIXED, 2, 3, 3, 0, 0};
   if (up(4) == "ON" or up(4) == "OFF")
      TINKER_THROW(format("RESTRAIN-CV  --  %s Needs Both Walls, qlo and qhi, of CV %s", up(4), cv));
   if ((to4 and n < 6) or (to5 and n < 8))
      TINKER_THROW(format("RESTRAIN-CV  --  Cannot Read the Final Range of CV %s", cv));
   if (n == 5)
      return {alias, (int)ColvarCouple::FIXED, 2, 3, 4, 0, 0};
   if (n == 6 and to4)
      return {alias, (int)ColvarCouple::CENTER, 2, 3, 5, 0, 0};
   if (n == 6 and up(5) == "ON")
      return {alias, (int)ColvarCouple::ON, 2, 3, 4, 0, 0};
   if (n == 6 and up(5) == "OFF")
      return {alias, (int)ColvarCouple::OFF, 2, 3, 4, 0, 0};
   if (n == 8 and to5)
      return {alias, (int)ColvarCouple::WINDOW, 2, 3, 4, 6, 7};
   // a word after the range that is none of ON, OFF and TO, whatever follows
   const std::string after = up(5);
   if (n >= 6 and not to4 and after != "ON" and after != "OFF" and after != "TO")
      TINKER_THROW(format("RESTRAIN-CV  --  Cannot Read %s After the Range of CV %s", after, cv));
   TINKER_THROW("RESTRAIN-CV  --  Give the CV, the Force Constant, and q0, or qlo and qhi, Then ON, OFF, or TO and "
                "the Final q0, or qlo and qhi, if Wanted");
}

// the deprecated alias, with its own grammar:
// LAMBDA-CV  cv  K  qmin  qmax                          (moving center)
// LAMBDA-CV  cv  FLAT  K  qlo  qhi  [OFF]               (switched flat bottom)
// LAMBDA-CV  cv  FLAT  K  qlo  qhi  TO  qlo1  qhi1      (moving flat bottom)
CoupleWords readLambdaCv(const std::vector<std::string>& vs)
{
   const bool alias = true;
   const size_t n = vs.size();
   auto up = [&](size_t j) { return (j < n ? upcased(vs[j]) : std::string()); };
   if (up(2) == "FLAT") {
      // the form from the words after the range: none, OFF, or TO and the
      // final walls
      const std::string after = up(6);
      if (n == 6)
         return {alias, (int)ColvarCouple::ON, 3, 4, 5, 0, 0};
      if (n == 7 and after == "OFF")
         return {alias, (int)ColvarCouple::OFF, 3, 4, 5, 0, 0};
      if (n == 9 and after == "TO")
         return {alias, (int)ColvarCouple::WINDOW, 3, 4, 5, 7, 8};
      if ((n == 7 or n == 9) and after != "OFF" and after != "TO")
         TINKER_THROW(format("LAMBDA-CV  --  Cannot Read %s After the Range of CV %s", after, up(1)));
      TINKER_THROW("LAMBDA-CV  --  Give the CV, FLAT, the Force Constant, qlo and qhi, and OFF, or TO and the "
                   "Final qlo and qhi, if wanted");
   }
   if (n == 6 and up(5) == "OFF")
      TINKER_THROW(format("LAMBDA-CV  --  OFF Needs FLAT Before the Force Constant of CV %s", up(1)));
   if (n != 5)
      TINKER_THROW("LAMBDA-CV  --  Give the CV, the Force Constant, and qmin and qmax");
   return {alias, (int)ColvarCouple::CENTER, 2, 3, 4, 0, 0};
}

// the RESTRAIN-CV line of the same restraint as a LAMBDA-CV line, from the
// words as written
std::string restrainCvLine(const std::vector<std::string>& vs, const CoupleWords& w)
{
   std::string line = "RESTRAIN-CV  " + vs[1] + "  " + vs[w.k] + "  " + vs[w.lo];
   if (w.mode == (int)ColvarCouple::CENTER)
      return line + "  TO  " + vs[w.hi];
   line += "  " + vs[w.hi];
   if (w.mode == (int)ColvarCouple::WINDOW)
      return line + "  TO  " + vs[w.lo1] + "  " + vs[w.hi1];
   return line + (w.mode == (int)ColvarCouple::OFF ? "  OFF" : "  ON");
}

// the RESTRAIN-CV lines the note on LAMBDA-CV has printed, each once in a run
std::set<std::string> s_aliasNoted;

// a RESTRAIN-CV line, or a line of its deprecated alias LAMBDA-CV, for each
// restrained CV; LAMBDA is needed, and a relative leg refused, only when a
// restraint follows lambda
void parseCouples()
{
   std::vector<HostCouple> couples;
   std::vector<char> coupled(s_cv.size(), 0);
   std::vector<std::string> aliases; // the RESTRAIN-CV lines of the LAMBDA-CV lines
   const char* lmdakw = nullptr;     // the keyword of the first line that follows lambda
   bool cvmap = false;               // CV-LMDA-MAP is in the key
   for (int i = 0; i < keys::nkey; ++i) {
      auto vs = keyWords(i);
      if (vs.size() == 0)
         continue;
      const std::string key = upcased(vs[0]);
      if (key == "CV-LMDA-MAP")
         cvmap = true;
      if (key != "RESTRAIN-CV" and key != "LAMBDA-CV")
         continue;
      const CoupleWords w = (key == "RESTRAIN-CV" ? readRestrainCv(vs) : readLambdaCv(vs));
      const char* kw = w.kw();
      const int mode = w.mode;
      const bool window = (mode == (int)ColvarCouple::WINDOW);
      // fixed or switched walls, kept in place
      const bool walls = (mode == (int)ColvarCouple::ON or mode == (int)ColvarCouple::OFF
         or mode == (int)ColvarCouple::FIXED);
      HostCouple c = {};
      c.mode = mode;
      const std::string name = upcased(vs[1]);
      c.cv = colvarFind(name);
      if (c.cv < 0)
         TINKER_THROW(format("%s  --  CV %s Is Not Defined by CV", kw, name));
      try {
         c.k = wholeReal(vs[w.k]);
         c.qmin = wholeReal(vs[w.lo]);
         c.qmax = wholeReal(vs[w.hi]);
      } catch (const std::logic_error&) {
         TINKER_THROW(format("%s  --  Cannot Read the Force Constant and Range of CV %s", kw, name));
      }
      if (window) {
         try {
            c.qlo1 = wholeReal(vs[w.lo1]);
            c.qhi1 = wholeReal(vs[w.hi1]);
         } catch (const std::logic_error&) {
            TINKER_THROW(format("%s  --  Cannot Read the Final Range of CV %s", kw, name));
         }
      }
      // qlo1 and qhi1 are 0 for the other forms
      if (not(std::isfinite(c.k) and std::isfinite(c.qmin) and std::isfinite(c.qmax) and std::isfinite(c.qlo1) and
             std::isfinite(c.qhi1)))
         TINKER_THROW(format("%s  --  The Force Constant and Range of CV %s Must Be Finite", kw, name));
      if (not(c.k > 0))
         TINKER_THROW(format("%s  --  The Force Constant of CV %s Must Be Positive", kw, name));
      const bool tor = (s_cv[c.cv].type == ColvarType::TORSION);
      if (s_cv[c.cv].type == ColvarType::ANGLE) {
         bool in = true;
         for (double q : {c.qmin, c.qmax})
            in = in and q >= 0 and q <= 180;
         if (window)
            for (double q : {c.qlo1, c.qhi1})
               in = in and q >= 0 and q <= 180;
         if (not in)
            TINKER_THROW(format("%s  --  The Range of ANGLE CV %s Must Be within 0 and 180 Degrees", kw, name));
      }
      if (window) {
         // walls kept as written (up to whole turns, below), so a torsion
         // window follows the path given (30 150 TO 210 330 goes through 180
         // degrees); a torsion window a whole turn wide would cover every angle
         if (c.qmin > c.qmax or c.qlo1 > c.qhi1)
            TINKER_THROW(format("%s  --  The Walls of CV %s Need qlo Not Above qhi", kw, name));
         if (tor and not(c.qmax - c.qmin < 360 and c.qhi1 - c.qlo1 < 360))
            TINKER_THROW(format("%s  --  The Walls of TORSION CV %s Must Be Less Than 360 Degrees Apart", kw, name));
      } else if (walls and tor) {
         // walls in (-180, 180] as the torsion restraint; qlo > qhi is the arc
         // through 180 degrees; walls a whole turn apart would wrap onto one
         // point and hold the torsion there
         if (not(std::fabs(c.qmax - c.qmin) < 360))
            TINKER_THROW(format("%s  --  The Walls of TORSION CV %s Must Be Less Than 360 Degrees Apart", kw, name));
         for (double* q : {&c.qmin, &c.qmax}) {
            *q = std::remainder(*q, 360.0);
            if (*q <= -180)
               *q += 360;
         }
      } else if (walls) {
         if (c.qmin > c.qmax)
            TINKER_THROW(format("%s  --  The Walls of CV %s Need qlo Not Above qhi", kw, name));
      } else if (c.qmin == c.qmax) {
         // the moving center
         TINKER_THROW(format("%s  --  CV %s Needs Different %s", kw, name, w.alias ? "qmin and qmax" : "q0 and q1"));
      }
      if (tor and (mode == (int)ColvarCouple::CENTER or window)) {
         // a moving torsion keeps its path as written, moved by whole turns
         // together so that qmin is in [-180, 180]: walls and centers far
         // from 0 would lose their precision in the float rows on the device
         const double r = std::remainder(c.qmin, 360.0);
         c.qmax = r + (c.qmax - c.qmin);
         if (window) {
            c.qlo1 = r + (c.qlo1 - c.qmin);
            c.qhi1 = r + (c.qhi1 - c.qmin);
         }
         c.qmin = r;
      }
      if (coupled[c.cv])
         TINKER_THROW(format("%s  --  CV %s Is Coupled Twice", kw, name));
      coupled[c.cv] = 1;
      if (mode != (int)ColvarCouple::FIXED and not lmdakw)
         lmdakw = kw;
      if (w.alias)
         aliases.push_back(restrainCvLine(vs, w));
      couples.push_back(c);
   }

   if (lmdakw) {
      if (not use_mainlmda)
         TINKER_THROW(format("%s  --  Coupling a CV to Lambda Requires the LAMBDA Keyword", lmdakw));
      // mutated atoms share the main lambda through the sub-lambda maps; a
      // relative leg (REL-STAGE) is not set up for a CV restraint yet
      if (use_rel)
         TINKER_THROW(format("%s  --  A Relative Leg (REL-STAGE) and a CV Restraint That Follows Lambda Cannot "
                             "Share the Main Lambda",
            lmdakw));
   }
   // a key that names the map of the CV sub-lambda for no restraint that
   // follows it, such as an old LAMBDA-CV line renamed with its words kept
   if (cvmap and couples.size() and not lmdakw)
      print(stdout,
         "\n RESTRAIN-CV  --  Warning, CV-LMDA-MAP Is Given, but No CV Restraint Follows Lambda;"
         "\n                  Only Lines with ON, OFF or TO Follow It\n");
   std::vector<std::string> fresh;
   for (const auto& line : aliases)
      if (s_aliasNoted.insert(line).second)
         fresh.push_back(line);
   if (fresh.size()) {
      print(stdout, "\n LAMBDA-CV  --  Deprecated Keyword; the Same Restraints Are\n\n");
      for (const auto& line : fresh)
         print(stdout, " %s\n", line);
   }
   s_couple = couples;
}

// keeps only the coupled CVs, in the order defined, and the atom sets they
// use, in the order first used, with their sets and gradient slots renumbered;
// a CV no RESTRAIN-CV line restrains is checked but not set up
void keepCoupled()
{
   std::vector<char> coupled(s_cv.size(), 0);
   for (const auto& p : s_couple)
      coupled[p.cv] = 1;
   std::vector<int> newcv(s_cv.size(), -1), newset(s_set.size(), -1);
   std::vector<HostCv> cvs;
   std::vector<HostSet> sets;
   int nslot = 0;
   for (size_t i = 0; i < s_cv.size(); ++i) {
      if (not coupled[i])
         continue;
      HostCv v = s_cv[i];
      // the sets in iarg: DISTANCE A and B; ANGLE A, B and C; TORSION A to D;
      // RMSD A, and the fit set unless kFitSelf or kFitNone
      const int nj = (v.type == ColvarType::RMSD ? 2 : geomSets(v.type));
      for (int j = 0; j < nj; ++j) {
         int& is = v.iarg[j];
         if (v.type == ColvarType::RMSD and is < 0)
            continue;
         if (newset[is] < 0) {
            newset[is] = sets.size();
            sets.push_back(s_set[is]);
         }
         is = newset[is];
      }
      const int ns = v.slot1 - v.slot0;
      v.slot0 = nslot;
      nslot += ns;
      v.slot1 = nslot;
      newcv[i] = cvs.size();
      cvs.push_back(v);
   }
   for (auto& p : s_couple)
      p.cv = newcv[p.cv];
   s_cv = cvs;
   s_set = sets;
}

// one fit record for every distinct fit set, reference and weighting of the
// RMSD CVs, grouped by set; with no fit (FIT NONE) a CV has none
// the fit record of an RMSD CV: its fit set, reference and MASS flag
std::tuple<int, int, int> fitKey(const HostCv& v)
{
   const int fs = (v.iarg[1] >= 0 ? v.iarg[1] : v.iarg[0]);
   return std::make_tuple(fs, v.iarg[2], v.iarg[3]);
}

void makeFits()
{
   for (const auto& v : s_cv)
      if (v.type == ColvarType::RMSD and v.iarg[1] != kFitNone)
         s_fitkey.emplace(fitKey(v), 0);
   // the map orders the records by set first
   int off = 0;
   for (auto& kv : s_fitkey) {
      HostFit h = {};
      std::tie(h.set, h.ref, h.mass) = kv.first;
      h.off = off;
      h.w = setWeights(h.set, h.mass);
      h.y = refPlaceSet(h.ref, h.set);
      refCenter(h.yc, h.y, h.w);
      off += s_set[h.set].atom.size();
      kv.second = s_fit.size();
      s_fit.push_back(h);
   }
}

// the fit record of RMSD CV v, or -1 with FIT NONE
int fitOf(const HostCv& v)
{
   if (v.iarg[1] == kFitNone)
      return -1;
   const auto it = s_fitkey.find(fitKey(v));
   if (it == s_fitkey.end())
      TINKER_THROW(format("CV  --  No Fit Record for RMSD CV %s", v.name));
   return it->second;
}

// The molecule rows (#Colvar::mcatom): every molecule of a set that the sums
// place (#placedSet), then the molecules of set A of an RMSD CV fitted on
// another set that hold no atom of the fit set, placed against the fit center
// (#rmsdMolecules). None without a periodic box, where nothing is placed.
struct HostRows
{
   std::vector<int> mol;      // the molecule of each row
   int npre = 0;              // rows of the sets the sums place, first
   std::map<int, int> row;    // the row of each molecule
   std::vector<char> placed;  // whether the sums place each set (#placedSet)
};
HostRows s_rows;

// Whether the sums place set s molecule by molecule from the molecule of its
// first atom (#colvarSetPlace): it spans molecules in a periodic box, and its
// center (a set of a DISTANCE, ANGLE or TORSION) or the sums of its fit
// record are read. Set A of an RMSD CV fitted on another set reads neither:
// its slots are placed as #rmsdMolecules says.
bool placedSet(int s)
{
   if (not bound::use_bounds or setMolecules(s).size() < 2)
      return false;
   for (const auto& h : s_fit)
      if (h.set == s)
         return true;
   for (const auto& v : s_cv)
      for (int j = 0; j < geomSets(v.type); ++j)
         if (v.iarg[j] == s)
            return true;
   return false;
}

void makeRows()
{
   s_rows = HostRows{};
   s_rows.placed.assign(s_set.size(), 0);
   if (not bound::use_bounds)
      return;
   for (size_t s = 0; s < s_set.size(); ++s)
      s_rows.placed[s] = placedSet(s);
   auto add = [](int m) {
      if (s_rows.row.count(m) == 0) {
         s_rows.row[m] = s_rows.mol.size();
         s_rows.mol.push_back(m);
      }
   };
   for (size_t s = 0; s < s_set.size(); ++s)
      if (s_rows.placed[s])
         for (int m : setMolecules(s))
            add(m);
   s_rows.npre = s_rows.mol.size();
   for (const auto& v : s_cv)
      if (v.type == ColvarType::RMSD)
         for (int m : rmsdMolecules(v.iarg[0], v.iarg[1]).out)
            add(m);
}

// Refuses a start in which a molecule of a set is not whole, or is already
// placed farther than #colvarPlaceLimit from where it is placed against; the
// run checks the same limit on the device (#colvarCheckWrap), and moves
// molecules whole, so neither breaks later. The sets are those the coupled
// CVs use (#keepCoupled).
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
   std::vector<char> seen(molcul::nmol, 0);
   for (size_t s = 0; s < s_set.size(); ++s)
      for (int m : setMolecules(s))
         if (not seen[m]) {
            seen[m] = 1;
            checkBonds(c, m, rin, "at the Start");
         }
   const double rlim = colvarPlaceLimit(rin);
   for (size_t s = 0; s < s_set.size(); ++s)
      if (s_rows.placed[s])
         setShifts(c, s, rlim, "at the Start");
   for (const auto& v : s_cv)
      if (v.type == ColvarType::RMSD and v.iarg[1] >= 0)
         placeAgainst(c, v.iarg[0], v.iarg[1], setWeights(v.iarg[1], v.iarg[3]), rlim, "at the Start");
}

// the CV-PERMUTE records of the coupled RMSD CVs, one per group of set A of
// each, and the length of #Colvar::pmap
void permCounts(int& nrec, int& nmap)
{
   nrec = 0, nmap = 0;
   for (const auto& v : s_cv)
      if (v.type == ColvarType::RMSD)
         for (const auto& h : s_set[v.iarg[0]].perm) {
            ++nrec;
            nmap += h.size() * h[0].size();
         }
}

void clearHost()
{
   s_rows = HostRows{};
   s_set.clear();
   s_cv.clear();
   s_couple.clear();
   s_ref.clear();
   s_fit.clear();
   s_fitkey.clear();
}
}

int colvarCount()
{
   return s_cv.size();
}

int colvarFind(std::string name)
{
   name = upcased(name);
   for (size_t i = 0; i < s_cv.size(); ++i)
      if (s_cv[i].name == name)
         return i;
   return -1;
}

std::string colvarName(int i)
{
   return s_cv.at(i).name;
}

void colvarData(RcOp op)
{
   if (not use(Potent::COLVAR))
      return;

   auto& c = colvar;
   auto rc_a = rc_flag & calc::analyz;

   if (op & RcOp::DEALLOC) {
      darray::deallocate(c.type, c.iarg, c.slot, c.couple, c.val, c.w);
      darray::deallocate(c.srange, c.sminv, c.scratch);
      darray::deallocate(c.satom, c.sown);
      darray::deallocate(c.gatom, c.gcv, c.grad);
      darray::deallocate(c.sfit, c.foff, c.fwt, c.fyref, c.frot, c.fcen, c.feval, c.fevec);
      darray::deallocate(c.sref, c.gwt, c.gplace, c.gref, c.gperm);
      darray::deallocate(c.prow, c.pmap, c.prp);
      darray::deallocate(c.sctr, c.sanc, c.wrapflag);
      darray::deallocate(c.mcatom, c.mcown, c.mcref, c.mcminv);
      c = Colvar{};
      clearHost();

      if (rc_a)
         bufferDeallocate(rc_flag, ecv, vir_ecv, decvx, decvy, decvz);
      ecv = nullptr;
      vir_ecv = nullptr;
      decvx = nullptr;
      decvy = nullptr;
      decvz = nullptr;
   }

   if (op & RcOp::ALLOC) {
      // a refused setup leaves nothing behind for the next one
      c = Colvar{};
      clearHost();
      try {
         parseSets();
         parsePermutes();
         parseReferences();
         parseCvs();
         parseCouples();
         keepCoupled();
         makeFits();
         makeRows();
         // the term is on only with a RESTRAIN-CV or LAMBDA-CV line (mutate.f)
         if (s_cv.empty())
            TINKER_THROW("RESTRAIN-CV  --  The CV Restraint Is On with No RESTRAIN-CV or LAMBDA-CV Line");
         // the centers of the sets weigh the atoms by their masses on the device
         if (not(rc_flag & calc::mass))
            TINKER_THROW("CV  --  This Program Does Not Set Up the Atomic Masses the CVs Need");
      } catch (...) {
         clearHost();
         throw;
      }

      c.ncv = s_cv.size();
      c.nset = s_set.size();
      c.nsat = 0;
      for (const auto& st : s_set)
         c.nsat += st.atom.size();
      c.nslot = s_cv.back().slot1;
      darray::allocate(c.ncv, &c.type, &c.iarg, &c.slot, &c.couple, &c.val, &c.w);
      darray::allocate(c.nset, &c.srange, &c.sminv);
      darray::allocate(c.nsat, &c.satom, &c.sown);
      darray::allocate(c.nslot, &c.gatom, &c.gcv, &c.grad);
      c.nrmsd = 0;
      c.nmore = 0;
      for (const auto& v : s_cv) {
         if (v.type == ColvarType::RMSD)
            ++c.nrmsd;
         if (v.type != ColvarType::DISTANCE)
            ++c.nmore;
      }
      c.nfit = s_fit.size();
      c.nfent = 0;
      for (const auto& h : s_fit)
         c.nfent += s_set[h.set].atom.size();
      if (c.nfit > 0) {
         darray::allocate(c.nset, &c.sfit);
         darray::allocate(c.nfit, &c.foff, &c.frot, &c.fcen, &c.feval, &c.fevec);
         darray::allocate(c.nfent, &c.fwt, &c.fyref);
      }
      if (c.nrmsd > 0)
         darray::allocate(c.nslot, &c.sref, &c.gwt, &c.gplace);
      // the CV-PERMUTE arrays only with a group, so that the passes skip
      // them by a null pointer otherwise
      int npmap;
      permCounts(c.nperm, npmap);
      if (c.nperm > 0) {
         darray::allocate(c.nslot, &c.gref, &c.gperm, &c.prp);
         darray::allocate(c.nperm, &c.prow);
         darray::allocate(npmap, &c.pmap);
      }
      // the molecule rows, and the flag with them; sctr and sanc in every run
      c.nmc = s_rows.mol.size();
      c.nmcat = 0;
      c.nmcpre = 0;
      for (int r = 0; r < c.nmc; ++r) {
         const int na = molAtoms(s_rows.mol[r]).size();
         c.nmcat += na;
         if (r < s_rows.npre)
            c.nmcpre += na;
      }
      darray::allocate(c.nsat, &c.sctr);
      darray::allocate(c.nset, &c.sanc);
      if (c.nmc > 0) {
         darray::allocate(c.nmcat, &c.mcatom, &c.mcown);
         darray::allocate(c.nmc, &c.mcref, &c.mcminv);
         darray::allocate(2, &c.wrapflag);
      }
      // the fixed-point sums in one allocation, zeroed at once: ssum, then
      // fsum and csum when there are fit records and RMSD CVs, and mcsum with
      // molecule rows
      const int nfs = 12 * c.nfit, ncs = (c.nrmsd > 0 ? 13 * c.ncv : 0), nms = 3 * c.nmc;
      c.nscratch = 3 * c.nset + nfs + ncs + nms;
      darray::allocate(c.nscratch, &c.scratch);
      c.ssum = reinterpret_cast<grad_prec(*)[3]>(c.scratch);
      c.fsum = (nfs > 0 ? reinterpret_cast<grad_prec(*)[12]>(c.scratch + 3 * c.nset) : nullptr);
      c.csum = (ncs > 0 ? reinterpret_cast<grad_prec(*)[13]>(c.scratch + 3 * c.nset + nfs) : nullptr);
      c.mcsum = (nms > 0 ? reinterpret_cast<grad_prec(*)[3]>(c.scratch + 3 * c.nset + nfs + ncs) : nullptr);

      // the term's own buffers under analysis, the shared ones otherwise
      ecv = eng_buf;
      vir_ecv = vir_buf;
      decvx = gx;
      decvy = gy;
      decvz = gz;
      if (rc_a)
         bufferAllocate(rc_flag, &ecv, &vir_ecv, &decvx, &decvy, &decvz);
   }

   if (op & RcOp::INIT) {
      // the atom sets: their atoms, and one over their masses
      std::vector<int> srange, satom, sown, gcv;
      std::vector<double> sminv;
      for (const auto& st : s_set) {
         sown.insert(sown.end(), st.atom.size(), (int)sminv.size());
         double m = 0;
         for (int k : st.atom)
            m += atomid::mass[k];
         sminv.push_back(1 / m);
         srange.push_back(satom.size());
         satom.insert(satom.end(), st.atom.begin(), st.atom.end());
         srange.push_back(satom.size());
      }

      // the molecule rows, and where each entry of a set spanning molecules
      // is placed from: the row of its molecule, -1 in the anchor molecule
      checkStart();
      std::vector<int> sctr(c.nsat, -1), sanc(c.nset, -1), mcatom, mcown, mcref;
      std::vector<double> mcminv;
      for (int r = 0; r < c.nmc; ++r) {
         const auto a = molAtoms(s_rows.mol[r]);
         double m = 0;
         for (int k : a)
            m += atomid::mass[k];
         mcatom.insert(mcatom.end(), a.begin(), a.end());
         mcown.insert(mcown.end(), a.size(), r);
         mcref.push_back(a[0]);
         mcminv.push_back(1 / m);
      }
      for (int is = 0; is < c.nset; ++is) {
         if (not s_rows.placed[is])
            continue;
         const auto& a = s_set[is].atom;
         const int m0 = molOf(a[0]);
         sanc[is] = s_rows.row.at(m0);
         for (size_t j = 0; j < a.size(); ++j)
            if (molOf(a[j]) != m0)
               sctr[srange[2 * is] + j] = s_rows.row.at(molOf(a[j]));
      }

      // the CVs, their restraints, and the atoms of their gradient slots
      std::vector<int> type, iarg, slot, gatom, gplace, prow, pmap, gperm(2 * c.nslot, -1);
      // every slot its own reference until a CV-PERMUTE labelling is chosen;
      // lives to waitFor below, as the copyin is asynchronous
      std::vector<int> gref(c.nslot);
      std::iota(gref.begin(), gref.end(), 0);
      std::vector<double> couple(6 * c.ncv), sref, gwt;
      for (const auto& v : s_cv) {
         type.push_back(static_cast<int>(v.type));
         slot.push_back(v.slot0);
         slot.push_back(v.slot1);
         gcv.insert(gcv.end(), v.slot1 - v.slot0, (int)type.size() - 1);
         if (geomSets(v.type) > 0) {
            // DISTANCE, ANGLE and TORSION: the atoms of each set in turn
            iarg.insert(iarg.end(), v.iarg, v.iarg + 4);
            for (int j = 0; j < geomSets(v.type); ++j)
               for (int k : s_set[v.iarg[j]].atom) {
                  gatom.push_back(k);
                  sref.insert(sref.end(), 3, 0.0);
                  gwt.push_back(0);
                  gplace.insert(gplace.end(), 2, -1);
               }
         } else if (v.type == ColvarType::RMSD) {
            // set A, fit record, anchor set, self-fit; the slots of A, then
            // those of a fit set other than A, with their weights and
            // references in the fit frame (absolute with no fit)
            const int sa = v.iarg[0], sf = v.iarg[1], f = fitOf(v);
            const int anchor = (sf == kFitNone ? -1 : (sf >= 0 ? sf : sa));
            iarg.insert(iarg.end(), {sa, f, anchor, sf == kFitSelf ? 1 : 0});
            const double zero[3] = {0, 0, 0};
            const double* yc = (f >= 0 ? s_fit[f].yc : zero);
            // where an atom of A outside the molecule of the anchor atom is
            // placed against: the anchor molecule when the fit set has atoms
            // in its molecule, the fit center otherwise
            const auto rm = rmsdMolecules(sa, sf);
            for (int s : {sa, sf}) {
               if (s < 0)
                  continue;
               const auto w = setWeights(s, v.iarg[3]);
               const auto p = (s == sa and sf >= 0 ? refPlaceAgainst(v.iarg[2], sa, sf, v.iarg[3])
                                                   : refPlaceSet(v.iarg[2], s));
               const auto& a = s_set[s].atom;
               for (size_t j = 0; j < a.size(); ++j) {
                  gatom.push_back(a[j]);
                  gwt.push_back(w[j]);
                  for (int b = 0; b < 3; ++b)
                     sref.push_back(p[3 * j + b] - yc[b]);
                  int pl[2] = {-1, -1};
                  const int m = molOf(a[j]);
                  if (s == sa and bound::use_bounds and rm.anchor >= 0 and m != rm.anchor) {
                     pl[0] = s_rows.row.at(m);
                     pl[1] = (hasMolecule(rm.fit, m) ? s_rows.row.at(rm.anchor) : -2);
                  }
                  gplace.insert(gplace.end(), pl, pl + 2);
               }
            }
            // a record per CV-PERMUTE group of A: the slot of b_k for atom
            // a_k under each labelling, the slots of A coming first
            std::map<int, int> local;
            if (s_set[sa].perm.size())
               for (size_t j = 0; j < s_set[sa].atom.size(); ++j)
                  local[s_set[sa].atom[j]] = j;
            for (const auto& h : s_set[sa].perm) {
               const int na = h[0].size(), r = prow.size() / 3;
               prow.insert(prow.end(), {(int)pmap.size(), na, (int)h.size()});
               for (const auto& b : h)
                  for (int k : b)
                     pmap.push_back(v.slot0 + local.at(k));
               for (int k = 0; k < na; ++k) {
                  const int g = v.slot0 + local.at(h[0][k]);
                  gperm[2 * g] = r;
                  gperm[2 * g + 1] = k;
               }
            }
         }
      }
      // moving center: K, qmin, qmax - qmin, 0, 0, 0; moving flat bottom: K,
      // qlo, qhi, 2, and the moves of qlo and qhi; switched and fixed flat
      // bottoms: K, qlo, qhi, the form, and s0 and ds of the strength
      // s = s0 + ds g: 0, 1 (ON), 1, -1 (OFF) or 1, 0 (FIXED);
      // ANGLE and TORSION in radians, K per radian squared as given
      for (const auto& p : s_couple) {
         const double f = (angular(s_cv[p.cv].type) ? M_PI / 180 : 1);
         double* r = &couple[6 * p.cv];
         r[0] = p.k;
         r[1] = f * p.qmin;
         r[2] = f * (p.mode == (int)ColvarCouple::CENTER ? p.qmax - p.qmin : p.qmax);
         r[3] = p.mode;
         // every form named, so that a new one cannot go unpacked (-Wswitch)
         switch (static_cast<ColvarCouple>(p.mode)) {
         case ColvarCouple::CENTER:
            r[4] = 0, r[5] = 0;
            break;
         case ColvarCouple::WINDOW:
            r[4] = f * (p.qlo1 - p.qmin), r[5] = f * (p.qhi1 - p.qmax);
            break;
         case ColvarCouple::ON:
            r[4] = 0, r[5] = 1;
            break;
         case ColvarCouple::OFF:
            r[4] = 1, r[5] = -1;
            break;
         case ColvarCouple::FIXED:
            r[4] = 1, r[5] = 0;
            break;
         }
      }

      darray::copyin(g::q0, c.nset, c.srange, srange.data());
      darray::copyin(g::q0, c.nset, c.sminv, sminv.data());
      darray::copyin(g::q0, c.nsat, c.satom, satom.data());
      darray::copyin(g::q0, c.nsat, c.sown, sown.data());
      darray::copyin(g::q0, c.ncv, c.type, type.data());
      darray::copyin(g::q0, c.ncv, c.iarg, iarg.data());
      darray::copyin(g::q0, c.ncv, c.slot, slot.data());
      darray::copyin(g::q0, c.ncv, c.couple, couple.data());
      darray::copyin(g::q0, c.nslot, c.gatom, gatom.data());
      darray::copyin(g::q0, c.nslot, c.gcv, gcv.data());
      darray::zero(g::q0, c.ncv, c.val, c.w);
      darray::zero(g::q0, c.nslot, c.grad);

      // the fit records: the sets' ranges of records, and the weights and the
      // centered reference positions of their entries
      if (c.nfit > 0) {
         std::vector<int> sfit(2 * c.nset, 0), foff;
         std::vector<double> fwt, fyref;
         for (size_t f = 0; f < s_fit.size(); ++f) {
            const auto& h = s_fit[f];
            int* r = &sfit[2 * h.set];
            if (r[1] == 0)
               r[0] = f;
            r[1] = f + 1;
            foff.push_back(h.off);
            for (size_t j = 0; j < h.w.size(); ++j) {
               fwt.push_back(h.w[j]);
               for (int b = 0; b < 3; ++b)
                  fyref.push_back(h.y[3 * j + b] - h.yc[b]);
            }
         }
         darray::copyin(g::q0, c.nset, c.sfit, sfit.data());
         darray::copyin(g::q0, c.nfit, c.foff, foff.data());
         darray::copyin(g::q0, c.nfent, c.fwt, fwt.data());
         darray::copyin(g::q0, c.nfent, c.fyref, fyref.data());
         darray::zero(g::q0, c.nfit, c.frot, c.fcen, c.feval, c.fevec);
      }
      if (c.nrmsd > 0) {
         darray::copyin(g::q0, c.nslot, c.sref, sref.data());
         darray::copyin(g::q0, c.nslot, c.gwt, gwt.data());
         darray::copyin(g::q0, c.nslot, c.gplace, gplace.data());
      }
      // the records as packed must fill what ALLOC counted (#permCounts)
      int nrec, nmap;
      permCounts(nrec, nmap);
      if (nrec != c.nperm or (int)prow.size() != 3 * nrec or (int)pmap.size() != nmap)
         TINKER_THROW("CV-PERMUTE  --  The Packed Groups Do Not Match Their Count");
      if (c.nperm > 0) {
         darray::copyin(g::q0, c.nslot, c.gperm, gperm.data());
         darray::copyin(g::q0, c.nslot, c.gref, gref.data());
         darray::copyin(g::q0, c.nperm, c.prow, prow.data());
         darray::copyin(g::q0, pmap.size(), c.pmap, pmap.data());
      }
      darray::copyin(g::q0, c.nsat, c.sctr, sctr.data());
      darray::copyin(g::q0, c.nset, c.sanc, sanc.data());
      if (c.wrapflag)
         darray::zero(g::q0, 2, c.wrapflag);
      if (c.nmc > 0) {
         darray::copyin(g::q0, c.nmcat, c.mcatom, mcatom.data());
         darray::copyin(g::q0, c.nmcat, c.mcown, mcown.data());
         darray::copyin(g::q0, c.nmc, c.mcref, mcref.data());
         darray::copyin(g::q0, c.nmc, c.mcminv, mcminv.data());
      }
      waitFor(g::q0);
   }
}

TINKER_FVOID2(acc1, cu1, ecolvar, int);
void ecolvar(int vers)
{
   auto rc_a = rc_flag & calc::analyz;
   auto do_e = vers & calc::energy;
   auto do_v = vers & calc::virial;
   auto do_g = vers & calc::grad;

   if (rc_a) {
      zeroOnHost(energy_ecv, virial_ecv);
      auto bsize = bufferSize();
      if (do_e)
         darray::zero(g::q0, bsize, ecv);
      if (do_v)
         darray::zero(g::q0, bsize, vir_ecv);
      if (do_g)
         darray::zero(g::q0, n, decvx, decvy, decvz);
   }
   lmdaChannel(LmdaTerm::COLVAR).zero(vers);

   const int dvers = lmdaDerivVers(vers, cvdlmdaActive());
   TINKER_FCALL2(acc1, cu1, ecolvar, dvers);

   if (rc_a) {
      if (do_e) {
         energy_ecv = energyReduce(ecv);
         energy_valence += energy_ecv;
      }
      if (do_v) {
         virialReduce(virial_ecv, vir_ecv);
         for (int iv = 0; iv < 9; ++iv)
            virial_valence[iv] += virial_ecv[iv];
      }
      if (do_g)
         sumGradient(gx, gy, gz, decvx, decvy, decvz);
   }
   lmdaChannel(LmdaTerm::COLVAR).flush(vers);
}

void colvarCheckWrap()
{
   // the flag can rise only where molecules are placed
   if (not use(Potent::COLVAR) or colvar.nmc == 0)
      return;
   int k = 0;
   darray::copyout(g::q0, 1, &k, colvar.wrapflag);
   waitFor(g::q0);
   if (k == 0)
      return;
   // no frame may be in writing when the program stops
   mdsaveSynchronize();
   TINKER_THROW(format("CV  --  The Molecule of Atom %d Was Placed More Than Half the Box Less 1 Angstrom from "
                       "Where It Is Placed Against: Its Nearest Copy Is No Longer Certain, So the CVs Would Jump",
      k));
}

void colvarWrapKeep()
{
   if (use(Potent::COLVAR) and colvar.nmc > 0)
      darray::copy(g::q0, 1, colvar.wrapflag + 1, colvar.wrapflag);
}

void colvarWrapRestore()
{
   if (use(Potent::COLVAR) and colvar.nmc > 0)
      darray::copy(g::q0, 1, colvar.wrapflag, colvar.wrapflag + 1);
}

void colvarCopyOut(int i, ColvarValue& v)
{
   const auto& c = colvar;
   if (i < 0 or i >= c.ncv)
      TINKER_THROW(format("colvarCopyOut  --  CV %d Is Out of Range", i));
   const auto& h = s_cv[i];
   const int ns = h.slot1 - h.slot0;
   v.atom.resize(ns);
   v.grad.resize(3 * ns);
   darray::copyout(g::q0, 1, &v.q, c.val + i);
   darray::copyout(g::q0, 1, v.w, c.w + i);
   if (ns > 0) {
      darray::copyout(g::q0, ns, v.atom.data(), c.gatom + h.slot0);
      darray::copyout(g::q0, ns, v.grad.data(), c.grad + h.slot0);
   }
   waitFor(g::q0);
}
}
