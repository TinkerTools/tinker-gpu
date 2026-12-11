#include "ff/colvar.h"
#include "ff/atom.h"
#include "ff/dlmda.h"
#include "ff/energy.h"
#include "ff/potent.h"
#include "math/zero.h"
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
#include <tinker/detail/keys.hh>
#include <tinker/detail/molcul.hh>
#include <tinker/detail/mutant.hh>
#include <tinker/routines.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <stdexcept>
#include <tuple>

namespace tinker {
namespace {
struct HostSet
{
   std::string name;
   std::vector<int> atom; // 0-based, in the order given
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

// a LAMBDA-CV line, its mode a ColvarCouple: CENTER moves the center from
// qmin to qmax; ON and OFF (FLAT, FLAT ... OFF) switch a flat-bottom restraint
// whose walls are qmin and qmax; WINDOW (FLAT ... TO) moves the walls of a
// full flat bottom from qmin and qmax to qlo1 and qhi1, which are 0 otherwise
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
   std::vector<double> y; // placed reference positions of the set (refPlaced)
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

// the words of key line i, commas taken as blanks
std::vector<std::string> keyWords(int i)
{
   FstrView record = keys::keyline[i];
   std::string line = record.trim();
   std::replace(line.begin(), line.end(), ',', ' ');
   return Text::split(line);
}

// appends the atoms from word j0 on, where "-i j" is the range i to j
void readAtoms(const std::vector<std::string>& vs, size_t j0, const std::string& set, std::vector<int>& list)
{
   try {
      for (size_t j = j0; j < vs.size(); ++j) {
         const int first = wholeInt(vs[j]);
         const int last = (first < 0 and j + 1 < vs.size()) ? wholeInt(vs[++j]) : std::abs(first);
         if (last < std::abs(first))
            TINKER_THROW(format("CV-ATOMS  --  Atom Range %d to %d of Set %s Is Empty", std::abs(first), last, set));
         for (int k = std::abs(first); k <= last; ++k) {
            if (k < 1 or k > atoms::n)
               TINKER_THROW(format("CV-ATOMS  --  Atom %d of Set %s Is Out of Range", k, set));
            list.push_back(k - 1);
         }
      }
   } catch (const std::logic_error&) {
      TINKER_THROW(format("CV-ATOMS  --  Cannot Read the Atoms of Set %s", set));
   }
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

// The reference positions of the atoms of set s, three per atom, placed as
// the CVs place the atoms (#geomGroupOffset): relative to the anchor atom k0,
// imaged when the two are in different molecules, in the box of the box line
// of the reference or in the box of the system without one. With k0 < 0, or
// with no periodic box, as read.
std::vector<double> refPlaced(int r, int s, int k0)
{
   const auto& ref = s_ref[r];
   const auto& a = s_set[s].atom;
   const auto& p = ref.xyz;
   std::vector<double> out(3 * a.size());
   const bool img = (k0 >= 0 and bound::use_bounds);
   // the box of the reference in place of that of the system, for a while
   double keep[6] = {boxes::xbox, boxes::ybox, boxes::zbox, boxes::alpha, boxes::beta, boxes::gamma};
   const bool swap = (img and ref.hasbox);
   auto setBox = [](const double* b) {
      boxes::xbox = b[0], boxes::ybox = b[1], boxes::zbox = b[2];
      boxes::alpha = b[3], boxes::beta = b[4], boxes::gamma = b[5];
      tinker_f_lattice();
   };
   if (swap)
      setBox(ref.box);
   for (size_t j = 0; j < a.size(); ++j) {
      const int k = a[j];
      if (img and molcul::molcule[k] != molcul::molcule[k0]) {
         double d[3] = {p[3 * k] - p[3 * k0], p[3 * k + 1] - p[3 * k0 + 1], p[3 * k + 2] - p[3 * k0 + 2]};
         tinker_f_image(&d[0], &d[1], &d[2]);
         for (int b = 0; b < 3; ++b)
            out[3 * j + b] = p[3 * k0 + b] + d[b];
      } else {
         for (int b = 0; b < 3; ++b)
            out[3 * j + b] = p[3 * k + b];
      }
   }
   if (swap)
      setBox(keep);
   return out;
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
   const auto p = refPlaced(r, s, s_set[s].atom[0]);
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
            checkFitSet(fs, r, mass, c.name);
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

// LAMBDA-CV  cv  K  qmin  qmax (moving center),
// LAMBDA-CV  cv  FLAT  K  qlo  qhi  [OFF] (switched flat bottom) or
// LAMBDA-CV  cv  FLAT  K  qlo  qhi  TO  qlo1  qhi1 (moving flat bottom), one
// line for each coupled CV
void parseCouples()
{
   std::vector<HostCouple> couples;
   std::vector<char> coupled(s_cv.size(), 0);
   for (int i = 0; i < keys::nkey; ++i) {
      auto vs = keyWords(i);
      if (vs.size() == 0 or upcased(vs[0]) != "LAMBDA-CV")
         continue;
      // LAMBDA-CV  cv  K  qmin  qmax
      // LAMBDA-CV  cv  FLAT  K  qlo  qhi  [OFF]
      // LAMBDA-CV  cv  FLAT  K  qlo  qhi  TO  qlo1  qhi1
      const bool flat = (vs.size() >= 3 and upcased(vs[2]) == "FLAT");
      int mode = (int)ColvarCouple::CENTER;
      if (flat) {
         // the form from the words after the range: none, OFF, or TO and the
         // final walls
         const std::string after = (vs.size() > 6 ? upcased(vs[6]) : "");
         if (vs.size() == 6)
            mode = (int)ColvarCouple::ON;
         else if (vs.size() == 7 and after == "OFF")
            mode = (int)ColvarCouple::OFF;
         else if (vs.size() == 9 and after == "TO")
            mode = (int)ColvarCouple::WINDOW;
         else if ((vs.size() == 7 or vs.size() == 9) and after != "OFF" and after != "TO")
            TINKER_THROW(format("LAMBDA-CV  --  Cannot Read %s After the Range of CV %s", after, upcased(vs[1])));
         else
            TINKER_THROW("LAMBDA-CV  --  Give the CV, FLAT, the Force Constant, qlo and qhi, and OFF, or TO and the "
                         "Final qlo and qhi, if wanted");
      } else if (vs.size() == 6 and upcased(vs[5]) == "OFF") {
         TINKER_THROW(format("LAMBDA-CV  --  OFF Needs FLAT Before the Force Constant of CV %s", upcased(vs[1])));
      } else if (vs.size() != 5) {
         TINKER_THROW("LAMBDA-CV  --  Give the CV, the Force Constant, and qmin and qmax");
      }
      const bool window = (mode == (int)ColvarCouple::WINDOW);
      HostCouple c = {};
      c.mode = mode;
      const std::string name = upcased(vs[1]);
      c.cv = colvarFind(name);
      if (c.cv < 0)
         TINKER_THROW(format("LAMBDA-CV  --  CV %s Is Not Defined by CV", name));
      const size_t j0 = (flat ? 3 : 2);
      try {
         c.k = wholeReal(vs[j0]);
         c.qmin = wholeReal(vs[j0 + 1]);
         c.qmax = wholeReal(vs[j0 + 2]);
      } catch (const std::logic_error&) {
         TINKER_THROW(format("LAMBDA-CV  --  Cannot Read the Force Constant and Range of CV %s", name));
      }
      if (window) {
         try {
            c.qlo1 = wholeReal(vs[7]);
            c.qhi1 = wholeReal(vs[8]);
         } catch (const std::logic_error&) {
            TINKER_THROW(format("LAMBDA-CV  --  Cannot Read the Final Range of CV %s", name));
         }
      }
      // qlo1 and qhi1 are 0 for the other forms
      if (not(std::isfinite(c.k) and std::isfinite(c.qmin) and std::isfinite(c.qmax) and std::isfinite(c.qlo1) and
             std::isfinite(c.qhi1)))
         TINKER_THROW(format("LAMBDA-CV  --  The Force Constant and Range of CV %s Must Be Finite", name));
      if (not(c.k > 0))
         TINKER_THROW(format("LAMBDA-CV  --  The Force Constant of CV %s Must Be Positive", name));
      const bool tor = (s_cv[c.cv].type == ColvarType::TORSION);
      if (s_cv[c.cv].type == ColvarType::ANGLE) {
         bool in = true;
         for (double q : {c.qmin, c.qmax})
            in = in and q >= 0 and q <= 180;
         if (window)
            for (double q : {c.qlo1, c.qhi1})
               in = in and q >= 0 and q <= 180;
         if (not in)
            TINKER_THROW(format("LAMBDA-CV  --  The Range of ANGLE CV %s Must Be within 0 and 180 Degrees", name));
      }
      if (window) {
         // walls kept as written (up to whole turns, below), so a torsion
         // window follows the path given (30 150 TO 210 330 goes through 180
         // degrees); a torsion window a whole turn wide would cover every angle
         if (c.qmin > c.qmax or c.qlo1 > c.qhi1)
            TINKER_THROW(format("LAMBDA-CV  --  The Walls of CV %s Need qlo Not Above qhi", name));
         if (tor and not(c.qmax - c.qmin < 360 and c.qhi1 - c.qlo1 < 360))
            TINKER_THROW(format("LAMBDA-CV  --  The Walls of TORSION CV %s Must Be Less Than 360 Degrees Apart", name));
      } else if (flat and tor) {
         // walls in (-180, 180] as the torsion restraint; qlo > qhi is the arc
         // through 180 degrees; walls a whole turn apart would wrap onto one
         // point and hold the torsion there
         if (not(std::fabs(c.qmax - c.qmin) < 360))
            TINKER_THROW(format("LAMBDA-CV  --  The Walls of TORSION CV %s Must Be Less Than 360 Degrees Apart", name));
         for (double* q : {&c.qmin, &c.qmax}) {
            *q = std::remainder(*q, 360.0);
            if (*q <= -180)
               *q += 360;
         }
      } else if (flat) {
         if (c.qmin > c.qmax)
            TINKER_THROW(format("LAMBDA-CV  --  The Walls of CV %s Need qlo Not Above qhi", name));
      } else if (c.qmin == c.qmax) {
         // the moving center
         TINKER_THROW(format("LAMBDA-CV  --  CV %s Needs Different qmin and qmax", name));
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
         TINKER_THROW(format("LAMBDA-CV  --  CV %s Is Coupled Twice", name));
      coupled[c.cv] = 1;
      couples.push_back(c);
   }

   if (not use_mainlmda)
      TINKER_THROW("LAMBDA-CV  --  Coupling a CV to Lambda Requires the LAMBDA Keyword");
   // mutated atoms share the main lambda through the sub-lambda maps; a
   // relative leg (REL-STAGE) is not set up for a CV restraint yet
   if (use_rel)
      TINKER_THROW("LAMBDA-CV  --  A Relative Leg (REL-STAGE) and LAMBDA-CV Cannot Share the Main Lambda");
   s_couple = couples;
}

// keeps only the coupled CVs, in the order defined, and the atom sets they
// use, in the order first used, with their sets and gradient slots renumbered;
// a CV no LAMBDA-CV line couples is checked but not set up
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
      h.y = refPlaced(h.ref, h.set, s_set[h.set].atom[0]);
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

void clearHost()
{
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
      darray::deallocate(c.sref, c.gwt);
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
         parseReferences();
         parseCvs();
         parseCouples();
         keepCoupled();
         makeFits();
         // the term is on only with a LAMBDA-CV line (mutate.f)
         if (s_cv.empty())
            TINKER_THROW("LAMBDA-CV  --  The CV Restraint Is On with No LAMBDA-CV Line");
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
         darray::allocate(c.nslot, &c.sref, &c.gwt);
      // the fixed-point sums in one allocation, zeroed at once: ssum, then
      // fsum and csum when there are fit records and RMSD CVs
      const int nfs = 12 * c.nfit, ncs = (c.nrmsd > 0 ? 13 * c.ncv : 0);
      c.nscratch = 3 * c.nset + nfs + ncs;
      darray::allocate(c.nscratch, &c.scratch);
      c.ssum = reinterpret_cast<grad_prec(*)[3]>(c.scratch);
      c.fsum = (nfs > 0 ? reinterpret_cast<grad_prec(*)[12]>(c.scratch + 3 * c.nset) : nullptr);
      c.csum = (ncs > 0 ? reinterpret_cast<grad_prec(*)[13]>(c.scratch + 3 * c.nset + nfs) : nullptr);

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

      // the CVs, their restraints, and the atoms of their gradient slots
      std::vector<int> type, iarg, slot, gatom;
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
            const int k0 = (anchor >= 0 ? s_set[anchor].atom[0] : -1);
            for (int s : {sa, sf}) {
               if (s < 0)
                  continue;
               const auto w = setWeights(s, v.iarg[3]);
               const auto p = refPlaced(v.iarg[2], s, k0);
               const auto& a = s_set[s].atom;
               for (size_t j = 0; j < a.size(); ++j) {
                  gatom.push_back(a[j]);
                  gwt.push_back(w[j]);
                  for (int b = 0; b < 3; ++b)
                     sref.push_back(p[3 * j + b] - yc[b]);
               }
            }
         }
      }
      // moving center: K, qmin, qmax - qmin, 0; switched: K, qlo, qhi, +-1;
      // moving flat bottom: K, qlo, qhi, 2, and the moves of qlo and qhi;
      // ANGLE and TORSION in radians, K per radian squared as given
      for (const auto& p : s_couple) {
         const double f = (angular(s_cv[p.cv].type) ? M_PI / 180 : 1);
         double* r = &couple[6 * p.cv];
         r[0] = p.k;
         r[1] = f * p.qmin;
         const bool window = (p.mode == (int)ColvarCouple::WINDOW);
         r[2] = f * (p.mode == (int)ColvarCouple::CENTER ? p.qmax - p.qmin : p.qmax);
         r[3] = p.mode;
         r[4] = (window ? f * (p.qlo1 - p.qmin) : 0);
         r[5] = (window ? f * (p.qhi1 - p.qmax) : 0);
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
