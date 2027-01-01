#include "ff/dlmda.h"
#include "ff/potent.h"
#include "ff/watermc.h"
#include "ff/watermchost.h"
#include "tool/argkey.h"
#include "tool/error.h"
#include "tool/iofortstr.h"
#include "tool/iotext.h"
#include <tinker/detail/atomid.hh>
#include <tinker/detail/atoms.hh>
#include <tinker/detail/keys.hh>
#include <tinker/detail/molcul.hh>
#include <tinker/detail/mplpot.hh>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace tinker {
namespace wmchost {
HopKeys hopkey;

bool cheapOn()
{
   return hopkey.orient > 1 or hopkey.group > 1;
}

// whether v is a whole number from 1 to 10000, checked before it is cast
static bool isCount(double v)
{
   return v >= 1 and v <= 10000 and v == std::floor(v);
}

// the numbers of a keyword, none if it is not given
template <class T = double>
static std::vector<T> readNumbers(const char* key)
{
   std::vector<T> v;
   try {
      getKV(key, v);
   } catch (const std::logic_error&) {
      TINKER_THROW(format("%s  --  Cannot Read the Numbers", key));
   }
   return v;
}

static bool isAtLeast0(double v)
{
   return v >= 0 and std::isfinite(v);
}

// The value of a keyword that takes a number above 0.
static double readPositive(const char* key, double def)
{
   const std::vector<double> v = readNumbers(key);
   if (v.size() == 0)
      return def;
   if (v.size() > 1 or v[0] == 0 or not isAtLeast0(v[0]))
      TINKER_THROW(format("%s  --  Give One Number of Angstroms, Above 0", key));
   return v[0];
}

// The value of a keyword that takes a number of at least 0, ON or OFF.
static double readSwitch(const char* key, double on, double off, const char* what)
{
   std::string val;
   getKV(key, val, "ON");
   if (val == "OFF" or val == "NONE" or val == "NO" or val == "FALSE")
      return off;
   if (val == "ON")
      return on;
   // the exponents of Fortran, as in 1.0D-8
   std::replace(val.begin(), val.end(), 'D', 'E');
   double v = -1;
   size_t end = 0;
   try {
      v = std::stod(val, &end);
   } catch (const std::logic_error&) {
      end = 0;
   }
   if (end == 0 or end != val.size() or not isAtLeast0(v))
      TINKER_THROW(format("%s  --  Give %s, at Least 0, or OFF", key, what));
   return v;
}

static void readTrial()
{
   const std::vector<double> trial = readNumbers("WATER-MC-TRIAL");
   const double steps = trial.size() > 0 ? trial[0] : 0;
   if (not(steps >= 0 and steps <= std::numeric_limits<int>::max() and steps == std::floor(steps)))
      TINKER_THROW("WATER-MC-TRIAL  --  Give a Whole Number of Steps Between Visits, or 0 for None");
   if (trial.size() > 2 or (trial.size() > 1 and not isCount(trial[1])))
      TINKER_THROW("WATER-MC-TRIAL  --  Give a Whole Number of Hops of Each Visit, at Least 1");
   hopkey.trial = (int)steps;
   hopkey.visit = trial.size() > 1 ? (int)trial[1] : 1;
}

static void readMoves()
{
   std::vector<double> moves = readNumbers("WATER-MC-MOVES");
   if (moves.size() == 0)
      moves = {1, 1, 1};
   if (moves.size() != 3 or moves[0] < 0 or moves[1] < 0 or moves[2] < 0 or moves[0] + moves[1] + moves[2] <= 0)
      TINKER_THROW("WATER-MC-MOVES  --  Give Three Chances, Not Negative and Not All Zero");
   if ((moves[0] > 0) != (moves[2] > 0))
      TINKER_THROW("WATER-MC-MOVES  --  The Hops Out and In Undo Each Other, So Both or Neither Must Be Zero");
   for (int k = 0; k < 3; ++k)
      hopkey.pmove[k] = moves[k] / (moves[0] + moves[1] + moves[2]);
}

static void readTries()
{
   const std::vector<double> tries = readNumbers("WATER-MC-TRIES");
   if (tries.size() > 2 or (tries.size() > 0 and not isCount(tries[0])))
      TINKER_THROW("WATER-MC-TRIES  --  Give a Whole Number of Candidates, at Least 1");
   if (tries.size() > 1 and not isCount(tries[1]))
      TINKER_THROW("WATER-MC-TRIES  --  Give a Whole Number of Positions of Each Try, at Least 1");
   hopkey.tries = tries.size() > 0 ? (int)tries[0] : 1;
   hopkey.group = tries.size() > 1 ? (int)tries[1] : 64;
   // the pairs of the positions and their neighbors are counted in 32 bits
   if (hopkey.tries * hopkey.group > 10000)
      TINKER_THROW("WATER-MC-TRIES  --  The Candidates Times the Positions of Each Must Be at Most 10000");
   const std::vector<double> orient = readNumbers("WATER-MC-ORIENT");
   if (orient.size() > 1)
      TINKER_THROW("WATER-MC-ORIENT  --  Give Only the Number of Orientations; WATER-MC-CHEAP Sets the Cutoff and the "
                   "Factor");
   if (orient.size() > 0 and not isCount(orient[0]))
      TINKER_THROW("WATER-MC-ORIENT  --  Give a Whole Number of Orientations, at Least 1");
   hopkey.orient = orient.size() > 0 ? (int)orient[0] : 16;
}

static void readCheap()
{
   const std::vector<double> cheap = readNumbers("WATER-MC-CHEAP");
   if (cheap.size() > 2)
      TINKER_THROW("WATER-MC-CHEAP  --  Give the Cutoff and the Factor of the Cheap Energy");
   // The direct fields of AMOEBA; HIPPO and AMOEBA+ damp theirs otherwise. The
   // factors of the two energies were fit together.
   const double pol = readSwitch("WATER-MC-DPOLAR", 2.2, 0, "the Factor of the Energy of the Direct Dipoles");
   hopkey.polscale = use(Potent::POLAR) and not mplpot::use_chgpen ? pol : 0;
   hopkey.cheapcut = cheap.size() > 0 ? cheap[0] : 7.0;
   hopkey.cheapscale = cheap.size() > 1 ? cheap[1] : (hopkey.polscale > 0 ? 0.8 : 1.0);
   if (not(hopkey.cheapcut >= 3))
      TINKER_THROW("WATER-MC-CHEAP  --  The Cutoff Must Be at Least 3 Angstroms");
   if (not(hopkey.cheapscale > 0 and std::isfinite(hopkey.cheapscale)))
      TINKER_THROW("WATER-MC-CHEAP  --  The Factor of the Cheap Energy Must Be Positive");
   hopkey.screen = readSwitch("WATER-MC-SCREEN", 6.0, -1, "the Band of the Screen in kT");
}

static void readShell(WaterShellInput& in)
{
   in.reservoir = readPositive("WATER-MC-RESERVOIR", 10.0);
   in.spacing = readPositive("WATER-MC-GRID", 0.4);
   const std::vector<double> clear = readNumbers("WATER-MC-CLEAR");
   in.clearEnv = clear.size() > 0 ? clear[0] : 2.5;
   in.clearLig = clear.size() > 1 ? clear[1] : in.clearEnv;
   if (clear.size() > 2 or not isAtLeast0(in.clearEnv) or not isAtLeast0(in.clearLig))
      TINKER_THROW("WATER-MC-CLEAR  --  Give One or Two Distances, Not Negative");
   const std::vector<double> hbond = readNumbers("WATER-MC-HBOND");
   in.hbondWeight = hbond.size() > 0 ? hbond[0] : 1.0;
   in.hbondRadius = hbond.size() > 1 ? hbond[1] : 3.3;
   if (hbond.size() > 2 or in.hbondWeight == 0 or not isAtLeast0(in.hbondWeight) or not isAtLeast0(in.hbondRadius))
      TINKER_THROW("WATER-MC-HBOND  --  Give a Positive Weight, and a Distance That Is Not Negative");
}

// the waters: molecules of three atoms of the WATER-MC-TYPE types
static void findWaters(WaterShellInput& in)
{
   const std::vector<int> types = readNumbers<int>("WATER-MC-TYPE");
   for (int m = 0; m < molcul::nmol; ++m) {
      int start = molcul::imol[2 * m] - 1, stop = molcul::imol[2 * m + 1];
      if (stop - start != 3)
         continue;
      std::array<int, 3> a;
      int no = 0, nh = 1;
      bool ok = true;
      for (int j = start; j < stop; ++j) {
         int i = molcul::kmol[j] - 1;
         ok = ok and std::find(types.begin(), types.end(), atoms::type[i]) != types.end();
         if (atomid::atomic[i] == 8 and no == 0)
            a[no++] = i;
         else if (atomid::atomic[i] == 1 and nh < 3)
            a[nh++] = i;
         else
            ok = false;
      }
      if (ok and no == 1 and nh == 3)
         in.waters.push_back(a);
   }
}

// the spheres of the site, from every WATER-MC-SITE line
static void readSites(WaterShellInput& in)
{
   std::vector<char> inwater(atoms::n, 0);
   for (const auto& a : in.waters)
      for (int i : a)
         inwater[i] = 1;
   for (int i = 0; i < keys::nkey; ++i) {
      FstrView record = keys::keyline[i];
      auto vs = Text::split(record.trim());
      if (vs.size() == 0)
         continue;
      std::string keyword = vs.at(0);
      Text::upcase(keyword);
      if (keyword != "WATER-MC-SITE")
         continue;
      if (vs.size() < 3)
         TINKER_THROW("WATER-MC-SITE  --  Give the Radius and the Atoms of the Sphere");
      double r = 0;
      std::vector<int> list;
      try {
         r = std::stod(vs[1]);
         for (size_t j = 2; j < vs.size(); ++j) {
            const int first = std::stoi(vs[j]);
            const int last = (first < 0 and j + 1 < vs.size()) ? std::stoi(vs[++j]) : std::abs(first);
            for (int k = std::abs(first); k <= last; ++k) {
               if (k < 1 or k > atoms::n)
                  TINKER_THROW(format("WATER-MC-SITE  --  Atom %d Is Out of Range", k));
               list.push_back(k - 1);
            }
         }
      } catch (const std::logic_error&) {
         TINKER_THROW("WATER-MC-SITE  --  Cannot Read the Radius and the Atoms of the Sphere");
      }
      if (r <= 0 or list.empty())
         TINKER_THROW("WATER-MC-SITE  --  Give the Radius and the Atoms of the Sphere");
      // the reservoir lies out of the site, around each of its spheres
      if (r >= in.reservoir)
         TINKER_THROW("WATER-MC-SITE  --  The Radius Must Be Less Than That of WATER-MC-RESERVOIR");
      // a hop would move the sphere with the water, and the hop back would not
      // see the same voids
      for (int i : list)
         if (inwater[i])
            TINKER_THROW(format("WATER-MC-SITE  --  Atom %d Belongs to a Water That Hops", i + 1));
      in.sites.push_back(std::move(list));
      in.radii.push_back(r);
   }
}

static void findHeavyAtoms(WaterShellInput& in)
{
   // the device count of atoms is not set up yet
   for (int i = 0; i < atoms::n; ++i) {
      if (atomid::atomic[i] <= 1)
         continue;
      const int g = hostGroup(i);
      if (g != 0) {
         in.ligand.push_back(i);
         in.ligandGroup.push_back(g);
      } else {
         in.heavy.push_back(i);
         if (atomid::atomic[i] == 7 or atomid::atomic[i] == 8)
            in.anchors.push_back(i);
      }
   }
}
}

using namespace wmchost;

void waterMcMech()
{
   readTrial();
   waterMcCount = WaterMcCount{};
   waterMcForce = 0;
   if (not waterMcOn())
      return;

   WaterShellInput in;
   readShell(in);
   readMoves();
   readTries();
   readCheap();
   bool probe;
   getKV("WATER-MC-PROBE", probe, false);
   if (probe)
      waterMcForce = -1;

   findWaters(in);
   readSites(in);
   findHeavyAtoms(in);
   hopshell.setup(std::move(in));
   cheapForget();
}
}
