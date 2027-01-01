#include "ff/colvarhost.h"
#include "ff/dlmda.h"
#include "tool/error.h"
#include "tool/iofortstr.h"
#include "tool/ioprint.h"
#include "tool/iotext.h"
#include <tinker/detail/atomid.hh>
#include <tinker/detail/atoms.hh>
#include <tinker/detail/bound.hh>
#include <tinker/detail/group.hh>
#include <tinker/detail/keys.hh>
#include <tinker/detail/restrn.hh>

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <set>
#include <stdexcept>

namespace tinker {
namespace cvhost {
namespace {
using Words = std::vector<std::string>;

std::string upcased(std::string s)
{
   Text::upcase(s);
   return s;
}

bool goodName(const std::string& s)
{
   return s.size() and std::isalpha(static_cast<unsigned char>(s[0]));
}

// the index of the set or reference with this name, or -1
template <class T>
int findNamed(const std::vector<T>& list, const std::string& name)
{
   for (size_t i = 0; i < list.size(); ++i)
      if (list[i].name == name)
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
Words keyWords(int i, bool slash = false)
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

// whether the words are those of a line with this keyword
bool isKey(const Words& vs, const char* key)
{
   return vs.size() and upcased(vs[0]) == key;
}

// appends the atoms from word j0 on, where "-i j" is the range i to j; kw,
// the keyword of the line, starts the messages
void readAtoms(const Words& vs, size_t j0, const std::string& set, std::vector<int>& list,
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

// the atoms in order, refusing one listed twice; kw and where, the keyword and
// the list, make the message
std::vector<int> sortedOnce(std::vector<int> atoms, const char* kw, const std::string& where)
{
   std::sort(atoms.begin(), atoms.end());
   const auto dup = std::adjacent_find(atoms.begin(), atoms.end());
   if (dup != atoms.end())
      TINKER_THROW(format("%s  --  Atom %d Is Listed Twice in %s", kw, *dup + 1, where));
   return atoms;
}

// Finds the molecules of set s from its atoms, and refuses a set with no mass,
// which its center needs; kw and what, the keyword and the set, start the
// message.
void finishSet(HostSet& s, const char* kw, const std::string& what)
{
   if (not(massOf(s.atom) > 0))
      TINKER_THROW(format("%s  --  %s Has No Mass", kw, what));
   std::set<int> seen;
   for (int k : s.atom)
      if (seen.insert(molOf(k)).second)
         s.mol.push_back(molOf(k));
}

void parseSets()
{
   for (int i = 0; i < keys::nkey; ++i) {
      auto vs = keyWords(i);
      if (not isKey(vs, "CV-ATOMS"))
         continue;
      if (vs.size() < 3)
         TINKER_THROW("CV-ATOMS  --  Give the Name and the Atoms of the Set");
      const std::string name = upcased(vs[1]);
      if (not goodName(name))
         TINKER_THROW(format("CV-ATOMS  --  Set Name %s Must Start with a Letter", name));
      int is = findNamed(host.set, name);
      if (is < 0) {
         is = host.set.size();
         host.set.push_back({name, {}});
      }
      readAtoms(vs, 2, name, host.set[is].atom);
   }

   for (auto& s : host.set) {
      sortedOnce(s.atom, "CV-ATOMS", "Set " + s.name);
      finishSet(s, "CV-ATOMS", "Set " + s.name);
   }
}

// CV-PERMUTE  set  a1 ... an  /  b1 ... bn  [/ ...]: one group of the set,
// its atoms and the other labellings, atom a_k taking the reference position
// of b_k; read after the sets
void parsePermutes()
{
   for (int i = 0; i < keys::nkey; ++i) {
      if (not isKey(keyWords(i), "CV-PERMUTE"))
         continue;
      const auto vs = keyWords(i, true);
      if (vs.size() < 2)
         TINKER_THROW("CV-PERMUTE  --  Give the Atom Set, Its Atoms and the Other Labellings");
      const std::string name = upcased(vs[1]);
      const int is = findNamed(host.set, name);
      if (is < 0)
         TINKER_THROW(format("CV-PERMUTE  --  Atom Set %s Is Not Defined by CV-ATOMS", name));
      // the lists between the slashes
      std::vector<Words> lists(1);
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
      const auto sorted = sortedOnce(a, "CV-PERMUTE", "a Group of Set " + name);
      for (int k : a) {
         if (not contains(host.set[is].atom, k))
            TINKER_THROW(format("CV-PERMUTE  --  Atom %d Is Not in Set %s", k + 1, name));
         for (const auto& other : host.set[is].perm)
            if (contains(other[0], k))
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
      host.set[is].perm.push_back(h);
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
      if (not isKey(vs, "CV-REFERENCE"))
         continue;
      if (vs.size() != 3)
         TINKER_THROW("CV-REFERENCE  --  Give the Name and the File of the Reference");
      const std::string name = upcased(vs[1]);
      if (not goodName(name))
         TINKER_THROW(format("CV-REFERENCE  --  Reference Name %s Must Start with a Letter", name));
      if (findNamed(host.ref, name) >= 0)
         TINKER_THROW(format("CV-REFERENCE  --  Reference %s Is Defined Twice", name));
      host.ref.push_back(readXyz(vs[2], name)); // as given, not upcased
   }
}

int needSet(const std::string& word, const std::string& cv)
{
   const int is = findNamed(host.set, upcased(word));
   if (is < 0)
      TINKER_THROW(format("CV  --  Atom Set %s of CV %s Is Not Defined by CV-ATOMS", upcased(word), cv));
   return is;
}

// CV  name  DISTANCE  A B
void parseDistance(HostCv& c, const Words& vs)
{
   if (vs.size() != 5)
      TINKER_THROW(format("CV  --  DISTANCE CV %s Takes Two Atom Sets", c.name));
   const int sa = needSet(vs[3], c.name);
   const int sb = needSet(vs[4], c.name);
   if (sa == sb)
      TINKER_THROW(format("CV  --  DISTANCE CV %s Needs Two Different Atom Sets", c.name));
   c.type = ColvarType::DISTANCE;
   c.set[0] = sa;
   c.set[1] = sb;
}

// CV  name  ANGLE  A B C
// CV  name  TORSION  A B C D
void parseAngle(HostCv& c, const Words& vs, const std::string& type)
{
   const bool tor = (type == "TORSION");
   const int ns = (tor ? 4 : 3);
   if ((int)vs.size() != 3 + ns)
      TINKER_THROW(format("CV  --  %s CV %s Takes %s Atom Sets", type, c.name, tor ? "Four" : "Three"));
   for (int k = 0; k < ns; ++k)
      c.set[k] = needSet(vs[3 + k], c.name);
   for (int k = 0; k + 1 < ns; ++k)
      if (c.set[k] == c.set[k + 1])
         TINKER_THROW(format("CV  --  %s CV %s Needs Different Neighboring Atom Sets", type, c.name));
   // a torsion with A = C, B = D or A = D reads 0 everywhere
   if (c.set[0] == c.set[2])
      TINKER_THROW(format("CV  --  %s CV %s Needs Different Atom Sets A and C", type, c.name));
   if (tor and c.set[1] == c.set[3])
      TINKER_THROW(format("CV  --  TORSION CV %s Needs Different Atom Sets B and D", c.name));
   if (tor and c.set[0] == c.set[3])
      TINKER_THROW(format("CV  --  TORSION CV %s Needs Different Atom Sets A and D", c.name));
   c.type = (tor ? ColvarType::TORSION : ColvarType::ANGLE);
}

// CV  name  POSITION  A  x0 y0 z0
// CV  name  PLANE  A  X|Y|Z  v
void parsePosition(HostCv& c, const Words& vs, const std::string& type)
{
   const bool plane = (type == "PLANE");
   if ((int)vs.size() != (plane ? 6 : 7))
      TINKER_THROW(format("CV  --  %s CV %s Takes an Atom Set and %s", type, c.name,
         plane ? "an Axis X, Y or Z and a Value" : "Three Coordinates"));
   c.set[0] = needSet(vs[3], c.name);
   int mask = 7;
   double p[3] = {0, 0, 0};
   try {
      if (plane) {
         const std::string ax = upcased(vs[4]);
         const int a = (ax == "X" ? 0 : (ax == "Y" ? 1 : (ax == "Z" ? 2 : -1)));
         if (a < 0)
            TINKER_THROW(format("CV  --  PLANE CV %s Needs the Axis X, Y or Z, Not %s", c.name, ax));
         mask = 1 << a;
         p[a] = wholeReal(vs[5]);
      } else {
         for (int k = 0; k < 3; ++k)
            p[k] = wholeReal(vs[4 + k]);
      }
   } catch (const std::logic_error&) {
      TINKER_THROW(format("CV  --  Cannot Read the %s of %s CV %s", plane ? "Value" : "Coordinates", type, c.name));
   }
   for (int k = 0; k < 3; ++k)
      if (not std::isfinite(p[k]))
         TINKER_THROW(format("CV  --  The %s of %s CV %s Must Be Finite", plane ? "Value" : "Coordinates", type,
            c.name));
   c.type = ColvarType::POSITION;
   c.mask = mask;
   for (int k = 0; k < 3; ++k)
      c.point[k] = p[k];
}

// A labelling of set A may not move the fit, so a set with CV-PERMUTE groups
// is fitted on another set, or on none, and no atom of a group is in the fit
// set.
void checkPermuteFit(const HostCv& c)
{
   const int sa = c.set[0], sf = c.fit();
   if (host.set[sa].perm.size() and sf == kFitSelf)
      TINKER_THROW(format("CV  --  RMSD CV %s Fits Set %s on Itself, Which Has CV-PERMUTE Groups: Fit It on "
                          "Another Set or NONE",
         c.name, host.set[sa].name));
   if (sf >= 0) {
      if (host.set[sf].perm.size())
         TINKER_THROW(format("CV  --  Fit Set %s of RMSD CV %s Has CV-PERMUTE Groups, Which a Fit Set Cannot Have",
            host.set[sf].name, c.name));
      for (const auto& h : host.set[sa].perm)
         for (int k : h[0])
            if (contains(host.set[sf].atom, k))
               TINKER_THROW(format("CV  --  Atom %d of a CV-PERMUTE Group of Set %s Is in Fit Set %s of RMSD CV %s",
                  k + 1, host.set[sa].name, host.set[sf].name, c.name));
   }
}

// CV  name  RMSD  set  ref  [FIT set|NONE]  [MASS]
void parseRmsd(HostCv& c, const Words& vs)
{
   if (vs.size() < 5)
      TINKER_THROW(format("CV  --  RMSD CV %s Takes an Atom Set and a Reference", c.name));
   const int sa = needSet(vs[3], c.name);
   const int r = findNamed(host.ref, upcased(vs[4]));
   if (r < 0)
      TINKER_THROW(format("CV  --  Reference %s of CV %s Is Not Defined by CV-REFERENCE", upcased(vs[4]), c.name));
   int sf = kFitSelf;
   bool mass = false, gotfit = false;
   for (size_t j = 5; j < vs.size(); ++j) {
      const std::string w = upcased(vs[j]);
      if (w == "FIT" and not gotfit and j + 1 < vs.size()) {
         gotfit = true;
         const std::string f = upcased(vs[++j]);
         sf = (f == "NONE" ? kFitNone : needSet(f, c.name));
      } else if (w == "MASS" and not mass) {
         mass = true;
      } else {
         TINKER_THROW(format("CV  --  Cannot Read the Options of RMSD CV %s", c.name));
      }
   }
   if (sf == sa)
      sf = kFitSelf;
   c.type = ColvarType::RMSD;
   c.set[0] = sa;
   c.set[1] = sf;
   c.ref = r;
   c.mass = mass;
   checkPermuteFit(c);
   const int natom = host.ref[r].xyz.size() / 3;
   for (int s : {sa, sf})
      if (s >= 0)
         for (int k : host.set[s].atom)
            if (k >= natom)
               TINKER_THROW(format("CV  --  Reference %s Has %d Atoms, Too Few for Atom %d of Set %s", host.ref[r].name,
                  natom, k + 1, host.set[s].name));
   if (sf == kFitNone) {
      if (bound::use_bounds)
         TINKER_THROW(format("CV  --  RMSD CV %s Cannot Use FIT NONE in a Periodic Box", c.name));
   } else {
      const int fs = (sf >= 0 ? sf : sa);
      if (host.set[fs].atom.size() < 3)
         TINKER_THROW(format("CV  --  Fit Set %s of CV %s Needs at Least Three Atoms", host.set[fs].name, c.name));
      checkReference(c);
   }
}

void parseCvs()
{
   for (int i = 0; i < keys::nkey; ++i) {
      const auto vs = keyWords(i);
      if (not isKey(vs, "CV"))
         continue;
      if (vs.size() < 3)
         TINKER_THROW("CV  --  Give the Name and the Type of the CV");
      HostCv c;
      c.name = upcased(vs[1]);
      if (not goodName(c.name))
         TINKER_THROW(format("CV  --  CV Name %s Must Start with a Letter", c.name));
      if (colvarFind(c.name) >= 0)
         TINKER_THROW(format("CV  --  CV %s Is Defined Twice", c.name));
      const std::string type = upcased(vs[2]);
      if (type == "DISTANCE")
         parseDistance(c, vs);
      else if (type == "ANGLE" or type == "TORSION")
         parseAngle(c, vs, type);
      else if (type == "POSITION" or type == "PLANE")
         parsePosition(c, vs, type);
      else if (type == "RMSD")
         parseRmsd(c, vs);
      else
         TINKER_THROW(format("CV  --  Unknown Type %s of CV %s", type, c.name));
      host.cv.push_back(c);
   }
}

// The walls of a fixed or switched torsion restraint, in degrees, put in
// (-180, 180]; qlo > qhi is then the arc through 180 degrees.
void torsionWalls(double& lo, double& hi)
{
   for (double* q : {&lo, &hi}) {
      *q = std::remainder(*q, 360.0);
      if (*q <= -180)
         *q += 360;
   }
}

// the words of one restraint line: whether it is of the deprecated alias
// LAMBDA-CV, its form (a ColvarCouple), and where K, qmin and qmax are in the
// line, and the final walls of a window (0 for the other forms)
struct CoupleWords
{
   bool alias;
   ColvarCouple mode;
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
CoupleWords readRestrainCv(const Words& vs)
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
      return {alias, ColvarCouple::FIXED, 2, 3, 3, 0, 0};
   if (up(4) == "ON" or up(4) == "OFF")
      TINKER_THROW(format("RESTRAIN-CV  --  %s Needs Both Walls, qlo and qhi, of CV %s", up(4), cv));
   if ((to4 and n < 6) or (to5 and n < 8))
      TINKER_THROW(format("RESTRAIN-CV  --  Cannot Read the Final Range of CV %s", cv));
   if (n == 5)
      return {alias, ColvarCouple::FIXED, 2, 3, 4, 0, 0};
   if (n == 6 and to4)
      return {alias, ColvarCouple::CENTER, 2, 3, 5, 0, 0};
   if (n == 6 and up(5) == "ON")
      return {alias, ColvarCouple::ON, 2, 3, 4, 0, 0};
   if (n == 6 and up(5) == "OFF")
      return {alias, ColvarCouple::OFF, 2, 3, 4, 0, 0};
   if (n == 8 and to5)
      return {alias, ColvarCouple::WINDOW, 2, 3, 4, 6, 7};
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
CoupleWords readLambdaCv(const Words& vs)
{
   const bool alias = true;
   const size_t n = vs.size();
   auto up = [&](size_t j) { return (j < n ? upcased(vs[j]) : std::string()); };
   if (up(2) == "FLAT") {
      // the form from the words after the range: none, OFF, or TO and the
      // final walls
      const std::string after = up(6);
      if (n == 6)
         return {alias, ColvarCouple::ON, 3, 4, 5, 0, 0};
      if (n == 7 and after == "OFF")
         return {alias, ColvarCouple::OFF, 3, 4, 5, 0, 0};
      if (n == 9 and after == "TO")
         return {alias, ColvarCouple::WINDOW, 3, 4, 5, 7, 8};
      if ((n == 7 or n == 9) and after != "OFF" and after != "TO")
         TINKER_THROW(format("LAMBDA-CV  --  Cannot Read %s After the Range of CV %s", after, up(1)));
      TINKER_THROW("LAMBDA-CV  --  Give the CV, FLAT, the Force Constant, qlo and qhi, and OFF, or TO and the "
                   "Final qlo and qhi, if wanted");
   }
   if (n == 6 and up(5) == "OFF")
      TINKER_THROW(format("LAMBDA-CV  --  OFF Needs FLAT Before the Force Constant of CV %s", up(1)));
   if (n != 5)
      TINKER_THROW("LAMBDA-CV  --  Give the CV, the Force Constant, and qmin and qmax");
   return {alias, ColvarCouple::CENTER, 2, 3, 4, 0, 0};
}

// the RESTRAIN-CV line of the same restraint as a LAMBDA-CV line, from the
// words as written
std::string restrainCvLine(const Words& vs, const CoupleWords& w)
{
   std::string line = "RESTRAIN-CV  " + vs[1] + "  " + vs[w.k] + "  " + vs[w.lo];
   if (w.mode == ColvarCouple::CENTER)
      return line + "  TO  " + vs[w.hi];
   line += "  " + vs[w.hi];
   if (w.mode == ColvarCouple::WINDOW)
      return line + "  TO  " + vs[w.lo1] + "  " + vs[w.hi1];
   return line + (w.mode == ColvarCouple::OFF ? "  OFF" : "  ON");
}

// Checks the walls or centers of a restraint against the type of its CV, and
// puts those of a torsion where the device takes them.
void settleRange(HostCouple& c, const CoupleWords& w)
{
   const char* kw = w.kw();
   const std::string& name = host.cv[c.cv].name;
   const ColvarCouple mode = c.mode;
   const bool window = (mode == ColvarCouple::WINDOW);
   // fixed or switched walls, kept in place
   const bool walls = (mode == ColvarCouple::ON or mode == ColvarCouple::OFF or mode == ColvarCouple::FIXED);
   const bool tor = (host.cv[c.cv].type == ColvarType::TORSION);
   if (host.cv[c.cv].type == ColvarType::ANGLE) {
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
      // walls in (-180, 180] (#torsionWalls); qlo > qhi is the arc through 180
      // degrees; walls a whole turn apart would wrap onto one point and hold
      // the torsion there
      if (not(std::fabs(c.qmax - c.qmin) < 360))
         TINKER_THROW(format("%s  --  The Walls of TORSION CV %s Must Be Less Than 360 Degrees Apart", kw, name));
      torsionWalls(c.qmin, c.qmax);
   } else if (walls) {
      if (c.qmin > c.qmax)
         TINKER_THROW(format("%s  --  The Walls of CV %s Need qlo Not Above qhi", kw, name));
   } else if (c.qmin == c.qmax) {
      // the moving center
      TINKER_THROW(format("%s  --  CV %s Needs Different %s", kw, name, w.alias ? "qmin and qmax" : "q0 and q1"));
   }
   if (tor and (mode == ColvarCouple::CENTER or window)) {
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
}

// the restraint of a RESTRAIN-CV or LAMBDA-CV line, its words found in w
HostCouple readCouple(const Words& vs, const CoupleWords& w)
{
   const char* kw = w.kw();
   HostCouple c = {};
   c.mode = w.mode;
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
   if (c.mode == ColvarCouple::WINDOW) {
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
   settleRange(c, w);
   return c;
}

// Prints the RESTRAIN-CV lines of the LAMBDA-CV lines of a key, each once in a
// run.
void noteAliases(const std::vector<std::string>& aliases)
{
   static std::set<std::string> noted;
   std::vector<std::string> fresh;
   for (const auto& line : aliases)
      if (noted.insert(line).second)
         fresh.push_back(line);
   if (fresh.size()) {
      print(stdout, "\n LAMBDA-CV  --  Deprecated Keyword; the Same Restraints Are\n\n");
      for (const auto& line : fresh)
         print(stdout, " %s\n", line);
   }
}

// a RESTRAIN-CV line, or a line of its deprecated alias LAMBDA-CV, for each
// restrained CV; LAMBDA is needed, and a relative leg refused, only when a
// restraint follows lambda
void parseCouples()
{
   std::vector<HostCouple> couples;
   std::vector<char> coupled(host.cv.size(), 0);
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
      const HostCouple c = readCouple(vs, w);
      if (coupled[c.cv])
         TINKER_THROW(format("%s  --  CV %s Is Coupled Twice", w.kw(), host.cv[c.cv].name));
      coupled[c.cv] = 1;
      if (c.mode != ColvarCouple::FIXED and not lmdakw)
         lmdakw = w.kw();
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
   noteAliases(aliases);
   host.couple = couples;
}

// keeps only the coupled CVs, in the order defined, and the atom sets they
// use, in the order first used, with their sets renumbered; a CV no
// RESTRAIN-CV line restrains is checked but not set up
void keepCoupled()
{
   std::vector<char> coupled(host.cv.size(), 0);
   for (const auto& p : host.couple)
      coupled[p.cv] = 1;
   std::vector<int> newcv(host.cv.size(), -1), newset(host.set.size(), -1);
   std::vector<HostCv> cvs;
   std::vector<HostSet> sets;
   for (size_t i = 0; i < host.cv.size(); ++i) {
      if (not coupled[i])
         continue;
      HostCv v = host.cv[i];
      for (int& is : v.set) {
         if (is < 0)
            continue;
         if (newset[is] < 0) {
            newset[is] = sets.size();
            sets.push_back(host.set[is]);
         }
         is = newset[is];
      }
      newcv[i] = cvs.size();
      cvs.push_back(v);
   }
   for (auto& p : host.couple)
      p.cv = newcv[p.cv];
   host.cv = cvs;
   host.set = sets;
}
}

void readColvarKeys()
{
   parseSets();
   parsePermutes();
   parseReferences();
   parseCvs();
   parseCouples();
   keepCoupled();
}

// The restrain-* restraints of Tinker (kgeom.f) as CVs with fixed RESTRAIN-CV
// restraints, appended after those of the key (#keepCoupled): one set per
// atom and one per group, shared by the restraints that use it; see "The
// restrain-* keywords" in the doc of the CVs. Chirality, basin and wall
// restraints are refused, since nothing evaluates them.
void mapRestraints()
{
   if (restrn::nchir > 0)
      TINKER_THROW("ENFORCE-CHIRALITY  --  Chirality Restraints Are Not Evaluated by This Program");
   if (restrn::use_basin)
      TINKER_THROW("BASIN  --  The Gaussian Basin Restraint Is Not Evaluated by This Program");
   if (restrn::use_wall)
      TINKER_THROW("WALL  --  The Spherical Droplet Boundary Is Not Evaluated by This Program");

   std::map<std::vector<int>, int> known; // the atoms of a set -> the set
   auto setOf = [&](const std::vector<int>& atoms, const std::string& name, const char* kw) {
      // kgeom.f checks the atoms of RESTRAIN-POSITION only
      for (int k : atoms)
         if (k < 0 or k >= atoms::n)
            TINKER_THROW(format("%s  --  Atom %d Is Out of Range", kw, k + 1));
      auto it = known.find(atoms);
      if (it != known.end())
         return it->second;
      HostSet st;
      st.name = name;
      st.atom = atoms;
      finishSet(st, kw, name);
      const int is = host.set.size();
      host.set.push_back(st);
      known[atoms] = is;
      return is;
   };
   auto atomSet = [&](int k1, const char* kw) {
      return setOf({k1 - 1}, format("Atom %d", k1), kw);
   };
   auto addCv = [&](const std::string& name, ColvarType type, const int (&sets)[4], double k, double lo, double hi) {
      HostCv v;
      v.name = name;
      v.type = type;
      v.mapped = true;
      for (int j = 0; j < 4; ++j)
         v.set[j] = sets[j];
      HostCouple c = {};
      c.cv = host.cv.size();
      c.k = k;
      c.qmin = lo;
      c.qmax = hi;
      c.mode = ColvarCouple::FIXED;
      host.cv.push_back(v);
      host.couple.push_back(c);
      return &host.cv.back();
   };

   int npos = 0, nplane = 0;
   for (int i = 0; i < restrn::npfix; ++i) {
      const int* kp = &restrn::kpfix[3 * i];
      const int mask = (kp[0] ? 1 : 0) | (kp[1] ? 2 : 0) | (kp[2] ? 4 : 0);
      const bool plane = (mask != 7);
      const char* kw = (plane ? "RESTRAIN-PLANE" : "RESTRAIN-POSITION");
      const int sa = atomSet(restrn::ipfix[i], kw);
      auto* v = addCv(format("%s %d", kw, plane ? ++nplane : ++npos), ColvarType::POSITION, {sa, -1, -1, -1},
         restrn::pfix[2 * i], 0, restrn::pfix[2 * i + 1]);
      const double p[3] = {restrn::xpfix[i], restrn::ypfix[i], restrn::zpfix[i]};
      v->mask = mask;
      for (int b = 0; b < 3; ++b)
         v->point[b] = (mask & (1 << b)) ? p[b] : 0;
   }
   for (int i = 0; i < restrn::ndfix; ++i) {
      const char* kw = "RESTRAIN-DISTANCE";
      const int* ia = &restrn::idfix[2 * i];
      const double* r = &restrn::dfix[3 * i];
      addCv(format("RESTRAIN-DISTANCE %d", i + 1), ColvarType::DISTANCE,
         {atomSet(ia[0], kw), atomSet(ia[1], kw), -1, -1}, r[0], r[1], r[2]);
   }
   for (int i = 0; i < restrn::nafix; ++i) {
      const char* kw = "RESTRAIN-ANGLE";
      const int* ia = &restrn::iafix[3 * i];
      const double* r = &restrn::afix[3 * i];
      addCv(format("RESTRAIN-ANGLE %d", i + 1), ColvarType::ANGLE,
         {atomSet(ia[0], kw), atomSet(ia[1], kw), atomSet(ia[2], kw), -1}, r[0], r[1], r[2]);
   }
   for (int i = 0; i < restrn::ntfix; ++i) {
      const char* kw = "RESTRAIN-TORSION";
      const int* ia = &restrn::itfix[4 * i];
      const double* r = &restrn::tfix[3 * i];
      double lo = r[1], hi = r[2], k = r[0];
      // walls of -180 and 180 are a whole turn apart and hold nothing, as in
      // Tinker, where they would meet at 180 here; 180 and -180 do meet there
      if (hi - lo >= 360)
         k = 0;
      torsionWalls(lo, hi);
      addCv(format("RESTRAIN-TORSION %d", i + 1), ColvarType::TORSION,
         {atomSet(ia[0], kw), atomSet(ia[1], kw), atomSet(ia[2], kw), atomSet(ia[3], kw)}, k, lo, hi);
   }
   for (int i = 0; i < restrn::ngfix; ++i) {
      const char* kw = "RESTRAIN-GROUPS";
      int sets[4] = {-1, -1, -1, -1};
      for (int j = 0; j < 2; ++j) {
         const int ig = restrn::igfix[2 * i + j];
         std::vector<int> atoms;
         for (int jj = group::igrp[2 * ig] - 1; jj < group::igrp[2 * ig + 1]; ++jj)
            atoms.push_back(group::kgrp[jj] - 1);
         if (atoms.empty())
            TINKER_THROW(format("RESTRAIN-GROUPS  --  Restrained Group %d Has No Atoms", ig));
         sets[j] = setOf(atoms, format("Group %d", ig), kw);
      }
      const double* r = &restrn::gfix[3 * i];
      addCv(format("RESTRAIN-GROUPS %d", i + 1), ColvarType::DISTANCE, sets, r[0], r[1], r[2]);
   }
}
}
}
