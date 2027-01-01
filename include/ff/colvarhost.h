#pragma once
#include "ff/colvar.h"
#include <algorithm>
#include <map>
#include <string>
#include <tuple>
#include <vector>

// The CVs on the host, between the keys and the device arrays of #Colvar; used
// only by the setup of the CVs: src/colvarkey.cpp reads the keys,
// src/colvarplace.cpp places the molecules and the references, and
// src/colvar.cpp packs the device arrays.

namespace tinker {
namespace cvhost {
// a CV-PERMUTE group, one list of atoms per labelling, 0-based: [0] the
// atoms of the group (the identity), and [l] the atoms whose reference
// positions they take under labelling l
using HostPerm = std::vector<std::vector<int>>;

struct HostSet
{
   std::string name;
   std::vector<int> atom;      // 0-based, in the order given
   std::vector<int> mol;       // its molecules, in the order they first appear
   std::vector<HostPerm> perm; // its CV-PERMUTE groups, read by the RMSD CVs of the set
};

const int kFitSelf = -1; // the fit set of an RMSD CV fitted on set A itself
const int kFitNone = -2; // FIT NONE: the fixed frame

struct HostCv
{
   std::string name;
   ColvarType type = ColvarType::DISTANCE;
   // the sets A, B, C and D the type takes, and -1 past them; RMSD: set A,
   // then the fit set, kFitSelf or kFitNone (#fit)
   int set[4] = {-1, -1, -1, -1};
   int ref = -1;                 // RMSD: the reference
   bool mass = false;            // RMSD: MASS, weights by mass
   int mask = 0;                 // POSITION: the axes it reads, bits 1, 2 and 4
   double point[3] = {0, 0, 0};  // POSITION: the fixed point, zero on the axes left out
   bool mapped = false;          // a restraint of a restrain-* keyword (#mapRestraints)
   int slot0 = 0, slot1 = 0;     // its gradient slots, one past the last in slot1

   // RMSD: the fit set, or kFitSelf or kFitNone
   int fit() const
   {
      return set[1];
   }
};

// a RESTRAIN-CV (or LAMBDA-CV) line: CENTER moves the center from qmin to
// qmax; FIXED holds a flat-bottom restraint whose walls are qmin and qmax, and
// ON and OFF switch it; WINDOW moves the walls of a full flat bottom from qmin
// and qmax to qlo1 and qhi1, which are 0 otherwise
struct HostCouple
{
   int cv;
   double k, qmin, qmax, qlo1, qhi1;
   ColvarCouple mode;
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
   int set, ref;
   bool mass;
   double yc[3];          // weighted center of the placed reference positions of the set
   std::vector<double> w; // weight of each atom of the set
   std::vector<double> y; // placed reference positions of the set (#refPlaceSet)
};

// The molecule rows (#Colvar::mcatom): every molecule of a set that the sums
// place, then the molecules of set A of an RMSD CV fitted on another set that
// hold no atom of the fit set, placed against the fit center
// (#rmsdMolecules). None without a periodic box, where nothing is placed.
struct HostRows
{
   std::vector<int> mol;     // the molecule of each row
   int npre = 0;             // rows of the sets the sums place, first
   std::map<int, int> row;   // the row of each molecule
   std::vector<char> placed; // whether the sums place each set
};

struct HostData
{
   std::vector<HostSet> set;
   std::vector<HostCv> cv;
   std::vector<HostCouple> couple;
   std::vector<HostRef> ref;
   std::vector<HostFit> fit;
   std::map<std::tuple<int, int, bool>, int> fitkey; // fit set, reference, MASS -> index in fit
   HostRows rows;
};
extern HostData host;

template <class T>
bool contains(const std::vector<T>& v, const T& x)
{
   return std::find(v.begin(), v.end(), x) != v.end();
}

//====================================================================//
// src/colvarkey.cpp

// Reads the CV-ATOMS, CV-PERMUTE, CV-REFERENCE, CV, RESTRAIN-CV and LAMBDA-CV
// lines, and keeps the restrained CVs and the sets they use.
void readColvarKeys();
// Appends the restrain-* restraints of Tinker (kgeom.f) as CVs with fixed
// restraints, after those of the key.
void mapRestraints();

//====================================================================//
// src/colvarplace.cpp

// the molecule of atom k, 0-based
int molOf(int k);
// the atoms of molecule m, 0-based, the first of them first
std::vector<int> molAtoms(int m);
double massOf(const std::vector<int>& atoms);
// the weights of the atoms of set s: 1/n, or m/M with mass
std::vector<double> setWeights(int s, bool mass);

// How an RMSD CV of set A sa and fit set sf (kFitSelf: A itself, kFitNone:
// none) places the atoms of A, the one rule for the references
// (#refPlaceAgainst, #checkReference), the start (#checkStart), the molecule
// rows (#makeRows) and the device (#Colvar::gplace). fit: the molecules of the
// fit set, placed as that set is (#refPlaceSet) from anchor, the molecule of
// its first atom; out: the molecules of A outside them, each placed against
// the fit center. With FIT NONE nothing is placed and anchor is -1.
struct RmsdMolecules
{
   int anchor = -1;
   std::vector<int> fit, out;
};
RmsdMolecules rmsdMolecules(int sa, int sf);

// The reference positions of the atoms of set s, three per atom, placed as
// the CVs place the atoms, in the box of the box line of the reference or in
// the box of the system without one.
std::vector<double> refPlaceSet(int r, int s);
// The reference positions of set sa of an RMSD CV fitted on set sf with or
// without mass weights, placed as the CVs place them.
std::vector<double> refPlaceAgainst(int r, int sa, int sf, bool mass);
// Refuses the reference of RMSD CV v, fitted on a set, unless it holds whole
// the molecules that are placed, close enough to place them, and its fit set
// fixes a rotation.
void checkReference(const HostCv& v);

// One fit record for every distinct fit set, reference and weighting of the
// RMSD CVs, grouped by set; with no fit (FIT NONE) a CV has none.
void makeFits();
// the fit record of RMSD CV v, or -1 with FIT NONE
int fitOf(const HostCv& v);
// the molecule rows (#HostRows)
void makeRows();
// Refuses a start in which a molecule of a set is not whole, or is already
// placed farther than #colvarPlaceLimit from where it is placed against; the
// run checks the same limit on the device (#colvarCheckWrap), and moves
// molecules whole, so neither breaks later. The sets are those the restrained
// CVs use. A set of one atom that only POSITION CVs use reads nothing of its
// molecule, which then may be split.
void checkStart();
}
}
