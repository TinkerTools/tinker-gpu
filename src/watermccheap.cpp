#include "ff/amoeba/mpolestate.h"
#include "ff/atom.h"
#include "ff/box.h"
#include "ff/dlmda.h"
#include "ff/echarge.h"
#include "ff/evdw.h"
#include "ff/hippo/chgpen.h"
#include "ff/hippo/edisp.h"
#include "ff/hippo/erepel.h"
#include "ff/modamoeba.h"
#include "ff/modhippo.h"
#include "ff/potent.h"
#include "ff/watermchost.h"
#include "tool/error.h"
#include "tool/externfunc.h"
#include <tinker/detail/atoms.hh>
#include <tinker/detail/chgpot.hh>
#include <tinker/detail/dlmda.hh>
#include <tinker/detail/molcul.hh>
#include <tinker/detail/mplpot.hh>
#include <tinker/detail/polar.hh>
#include <tinker/detail/polgrp.hh>
#include <tinker/detail/vdw.hh>

#include <algorithm>
#include <limits>

namespace tinker {
TINKER_FVOID2(acc1, cu1, waterMcCheap, const WaterMcCheapTerms&, const WaterMcCheapDev&, const WaterMcCheapBatch&);
TINKER_FVOID2(acc1, cu1, waterMcPolar, const WaterMcCheapTerms&, const WaterMcCheapDev&, const WaterMcCheapBatch&);

namespace wmchost {
// The cheap energy (WATER-MC-ORIENT, WATER-MC-TRIES k g) of the hopping water
// with the atoms near its oxygen, by the pair functions of the full energy
// (seq/watermccheap.h). It reads the physical multipoles rotated at the
// coordinates of the hop: at the electrostatic lambda, with the charge flux if
// it is on. A rotation of the water turns its own multipoles with it, the
// dipoles by R and the quadrupoles by R Q R^T, since each of its local frames
// is defined by its own atoms; the multipoles of the other atoms do not
// depend on where the water is, so the energy is a function of the structure
// alone, as the hop and the hop back need. So are the dipoles of WATER-MC-DPOLAR,
// each the polarizability times the direct field: the field that the other
// atoms put on an atom near the water is found without the water.

static std::vector<int> s_molOf;                 // the molecule of each atom
static std::vector<std::vector<int>> s_molAtoms; // the atoms of each molecule
static std::vector<int> s_polGroup;              // the first atom of the polarization group of each atom
static constexpr size_t kWholeMolecule = 500;    // larger molecules count by atom
static constexpr double kCheapCap = 100;         // cap of a van der Waals or repulsion pair
// Within this of an overlap distance the device leaves the verdict to the
// host, far above the error of its single precision.
static constexpr double kOverlapEdge = 1.0e-3;
// The damping of the direct fields in 1/Angstrom, and their cutoff, where it
// leaves 0.1% of the field of a charge and 3% of that of a quadrupole. The
// damping stands for the screening that the dipoles give each other.
static constexpr double kPolarDamp = 0.4, kPolarCut = 7.0;

// what the energy of the hop at hand needs
struct Cheap
{
   WaterMcCheapTerms terms;
   WaterMcCheapDev dev;
   WaterMcCheapBody body;
   std::vector<int> nbi; // the neighbors, as WaterMcCheapBatch lays them out
   std::vector<real> nbr;
   std::vector<int> srci; // the atoms whose field on the neighbors counts
   std::vector<real> srcx;
   int nunit;
};
static Cheap s_cheap;

// the device copies of a batch; s_real holds its positions and rotations, then
// the neighbors
static DeviceBuffer<int> s_nbi, s_near, s_list, s_nlist, s_hit, s_srci;
static DeviceBuffer<real> s_real, s_site, s_srcx, s_env;
static DeviceBuffer<double> s_u;

void cheapForget()
{
   s_molOf.clear();
   s_molAtoms.clear();
   s_polGroup.clear();
}

void cheapDeallocate()
{
   for (auto* b : {&s_nbi, &s_near, &s_list, &s_nlist, &s_hit, &s_srci})
      b->clear();
   for (auto* b : {&s_real, &s_site, &s_srcx, &s_env})
      b->clear();
   s_u.clear();
}

static void findMolecules()
{
   s_molOf.assign(atoms::n, 0);
   s_molAtoms.assign(molcul::nmol, {});
   for (int m = 0; m < molcul::nmol; ++m) {
      for (int j = molcul::imol[2 * m] - 1; j < molcul::imol[2 * m + 1]; ++j) {
         const int i = molcul::kmol[j] - 1;
         s_molOf[i] = m;
         s_molAtoms[m].push_back(i);
      }
   }
}

static void findPolarGroups()
{
   s_polGroup.resize(atoms::n);
   for (int i = 0; i < atoms::n; ++i) {
      const int* g = polgrp::ip11 + i * polgrp::maxp11;
      s_polGroup[i] = *std::min_element(g, g + polgrp::np11[i]) - 1;
   }
}

// The polarizability of atom i at the polarization lambda of now, which that of
// the device may lag.
static double polarizability(int i)
{
   const int g = hostGroup(i);
   if (g != 0 and (use_prst or use_epdt))
      return grpScale(plam).s[g] * dlmda::polarityorig[i];
   return polar::polarity[i];
}

void cheapCheckBox(double rbox)
{
   // the displacements of the neighbors are the minimum images from the
   // oxygen, which those from the hydrogens must stay
   if (hopkey.cheapcut + 1.5 > rbox)
      TINKER_THROW("WATER-MC-CHEAP  --  The Cutoff, 7.0 Angstroms Unless Given, Plus 1.5 Must Be Less Than Half "
                   "the Box");
}

// the terms of the energy in use, at the lambda of now
static void setupTerms(const std::array<int, 3>& a)
{
   auto& t = s_cheap.terms;
   t = WaterMcCheapTerms{};
   for (int k = 0; k < 3; ++k)
      t.a[k] = a[k];
   t.s = hopkey.cheapscale;
   t.f = chgpot::electric / chgpot::dielec;
   t.cap = kCheapCap;
   t.big = 1.0e6;
   t.edge = kOverlapEdge;
   if (use(Potent::MPOLE) or hopkey.polscale != 0)
      mpoleEnsurePhysical();
   if (use(Potent::MPOLE)) {
      t.elec = not mplpot::use_chgpen ? 2 : (pentyp == Chgpen::GORDON2 ? 4 : 3);
   } else if (use(Potent::CHARGE)) {
      pchgEnsureElec();
      t.elec = 1;
   }
   if (hopkey.polscale != 0) {
      t.spol = hopkey.polscale;
      t.aew = kPolarDamp;
      t.rpol = kPolarCut;
      for (int k = 0; k < 3; ++k)
         t.al[k] = polarizability(a[k]);
   }
   if (use(Potent::VDW) and (vdwtyp == Vdw::HAL or vdwtyp == Vdw::LJ)) {
      t.vdw = vdwtyp == Vdw::HAL ? 1 : 2;
      t.ghal = ghal;
      t.dhal = dhal;
      grpSoftCores(t.vdw == 1 ? halSoft : ljSoft, false, t.vs1, t.vs2);
   }
   if (use(Potent::REPULS)) {
      repoleInit(0);
      t.repel = 1;
      grpSoftCores(repelSoft, false, t.rs1, t.rs2);
   }
   // A buffered 14-7 vdW with Ewald dispersion hands the dispersion only its
   // tail past the vdW switch (useDHal), which the 14-7 here, with no cutoff,
   // already holds.
   if (use(Potent::DISP) and not useDHal()) {
      t.disp = 1;
      t.ds1 = dispGroupSoft(1);
      t.ds2 = use_rel ? dispGroupSoft(2) : t.ds1;
   }
   if (use(Potent::CHGTRN))
      t.ct = ctrntyp == Chgtrn::COMBINED ? 2 : 1;
   s_cheap.dev = {rpole, rrepole, pchg, jvdw, radmin, epsilon, njvdw, pcore, pval, palpha, sizpr, dmppr, elepr, csix,
      adisp, chgct, dmpct, pdamp, thlval, jpolar, njpolar};
}

// the water: its body and its van der Waals sites
static void setupWater(const std::array<int, 3>& a)
{
   auto& w = s_cheap.body;
   for (int k = 0; k < 3; ++k) {
      w.b[k][0] = xhop[a[k]] - xhop[a[0]];
      w.b[k][1] = yhop[a[k]] - yhop[a[0]];
      w.b[k][2] = zhop[a[k]] - zhop[a[0]];
      w.vpar[k] = k;
      w.vred[k] = 1;
      if (s_cheap.terms.vdw) {
         const int par = vdw::ired[a[k]] - 1;
         const int kp = par == a[0] ? 0 : (par == a[1] ? 1 : (par == a[2] ? 2 : k));
         if (kp != k) {
            w.vpar[k] = kp;
            w.vred[k] = vdw::kred[a[k]];
         }
      }
   }
}

// what the group of a neighbor sets: its pair class, the distance a water atom
// keeps from it, and the weight of its charge transfer
struct CheapGroup
{
   int mc;
   double overlap, ct;
};

// how each group of neighbors sees water a
static void setupGroups(CheapGroup (&grp)[3], const std::array<int, 3>& a)
{
   const int mutcls = vdwMutclsTable(), wgrp = hostGroup(a[0]);
   const GrpPairScale ctsc = s_cheap.terms.ct ? ctScale() : GrpPairScale();
   for (int g = 0; g < 3; ++g) {
      const int ik = 3 * wgrp + g;
      grp[g].mc = use(Potent::MUTATE) ? ((mutcls >> (2 * ik)) & 3) - 1 : 0;
      grp[g].ct = (s_cheap.terms.ct and (ctsc.live >> ik & 1)) ? ctsc.sc[wgrp][g] : 0;
      grp[g].overlap = overlapDistance(g);
   }
}

static void addNeighbor(const AtomsAround& at, int j, const CheapGroup (&grp)[3])
{
   auto& c = s_cheap;
   // the van der Waals site of the atom, on the way to its neighbor
   double vd[3] = {0, 0, 0};
   const int par = vdw::ired[j] - 1;
   if (c.terms.vdw and par >= 0 and par != j) {
      double r[3] = {at.x[j] - at.x[par], at.y[j] - at.y[par], at.z[j] - at.z[par]};
      minimumImage(r[0], r[1], r[2]);
      for (int k = 0; k < 3; ++k)
         vd[k] = (vdw::kred[j] - 1) * r[k];
   }
   const int g = hostGroup(j);
   const bool pol = c.terms.spol != 0;
   const int ni[WMC_NNBI] = {j, grp[g].mc, c.nunit, pol ? s_polGroup[j] : 0};
   const real nb[WMC_NNB] = {(real)at.x[j], (real)at.y[j], (real)at.z[j], (real)vd[0], (real)vd[1], (real)vd[2],
      (real)grp[g].overlap, (real)grp[g].ct, (real)(pol ? polarizability(j) : 0)};
   c.nbi.insert(c.nbi.end(), ni, ni + WMC_NNBI);
   c.nbr.insert(c.nbr.end(), nb, nb + WMC_NNB);
}

// The atoms other than those of water a whose field on a neighbor can count: on
// one within the cutoff of an atom of the water, its oxygen within rmax of the
// point the atoms are seen from.
static void findSources(const AtomsAround& at, const std::array<int, 3>& a, double rmax)
{
   auto& c = s_cheap;
   if (c.terms.spol == 0) {
      c.srci.clear();
      c.srcx.clear();
      return;
   }
   const double lim = rmax + waterReach(a) + 2 * kPolarCut + 0.01;
   const auto src = atomsNear(at, a, lim);
   c.srci.resize(2 * src.size());
   c.srcx.resize(3 * src.size());
   for (size_t k = 0; k < src.size(); ++k) {
      const int j = src[k];
      c.srci[2 * k] = j;
      c.srci[2 * k + 1] = s_polGroup[j];
      c.srcx[3 * k] = at.x[j];
      c.srcx[3 * k + 1] = at.y[j];
      c.srcx[3 * k + 2] = at.z[j];
   }
}

void cheapSetup(const AtomsAround& at, const std::array<int, 3>& a, const std::vector<int>& near, double rmax)
{
   if (s_molAtoms.empty())
      findMolecules();
   if (hopkey.polscale != 0 and s_polGroup.empty())
      findPolarGroups();
   cheapCheckBox(boxInscribedRadius());
   setupTerms(a);
   setupWater(a);
   CheapGroup grp[3];
   setupGroups(grp, a);

   // the neighbors, in units that count whole
   auto& c = s_cheap;
   c.nbi.clear();
   c.nbr.clear();
   c.nunit = 0;
   static std::vector<char> mark;
   mark.assign(s_molAtoms.size(), 0);
   mark[s_molOf[a[0]]] = 1;
   for (int j : near) {
      const int m = s_molOf[j];
      if (s_molAtoms[m].size() > kWholeMolecule) {
         addNeighbor(at, j, grp);
      } else if (not mark[m]) {
         mark[m] = 1;
         for (int i : s_molAtoms[m])
            addNeighbor(at, i, grp);
      } else {
         continue;
      }
      ++c.nunit;
   }
   findSources(at, a, rmax);
}

// Copies an array to the device buffer of it.
template <class T>
static const T* upload(DeviceBuffer<T>& b, const std::vector<T>& v)
{
   T* p = b.grow(v.size());
   if (v.size() > 0)
      darray::copyin(g::q0, v.size(), p, v.data());
   return p;
}

void cheapEvaluate(CheapBatch& bt)
{
   const auto& c = s_cheap;
   const int npos = bt.pos.size() / 3, nori = bt.rot.size() / 9, nnb = c.nbi.size() / WMC_NNBI;
   bt.u.assign(nori, 0);
   bt.hit.assign(nori, 0);
   if (nori == 0)
      return;
   WaterMcCheapBatch db;
   db.npos = npos;
   db.nrot = nori / npos;
   db.nnb = nnb;
   db.nunit = c.nunit;
   db.rc = hopkey.cheapcut;
   db.body = c.body;
   const size_t np = bt.pos.size(), nr = bt.rot.size(), nn = c.nbr.size(), nnear = std::max(npos * c.nunit, 1);
   real* rb = s_real.grow(np + nr + nn);
   int* near = s_near.grow(nnear);
   db.pos = rb;
   db.rot = rb + np;
   db.nbr = rb + np + nr;
   db.nbi = upload(s_nbi, c.nbi);
   db.near = near;
   db.list = s_list.grow((size_t)npos * nnb);
   db.nlist = s_nlist.grow(npos);
   db.nsrc = c.srci.size() / 2;
   db.srci = upload(s_srci, c.srci);
   db.srcx = upload(s_srcx, c.srcx);
   db.env = s_env.grow(3 * nnb);
   db.site = s_site.grow((size_t)nori * 3 * WMC_NSITE);
   db.u = s_u.grow(nori);
   db.hit = s_hit.grow(nori);
   static std::vector<real> buf;
   buf.assign(bt.pos.begin(), bt.pos.end());
   buf.insert(buf.end(), bt.rot.begin(), bt.rot.end());
   buf.insert(buf.end(), c.nbr.begin(), c.nbr.end());
   darray::copyin(g::q0, buf.size(), rb, buf.data());
   darray::zero(g::q0, nnear, near);
   TINKER_FCALL2(acc1, cu1, waterMcCheap, c.terms, c.dev, db);
   if (c.terms.spol != 0)
      TINKER_FCALL2(acc1, cu1, waterMcPolar, c.terms, c.dev, db);
   darray::copyout(g::q0, nori, bt.u.data(), db.u);
   darray::copyout(g::q0, nori, bt.hit.data(), db.hit);
   waitFor(g::q0);
}

bool cheapOverlaps(const CheapBatch& bt, int o, const std::array<int, 3>& a, const double d[3],
   const double (&m)[3][3], const std::vector<int>& near)
{
   if (bt.hit[o] != WMC_EDGE)
      return bt.hit[o] == WMC_HIT;
   pos_prec x[3], y[3], z[3];
   placeWater(a, d, m, x, y, z);
   return overlaps(a, x, y, z, near);
}

double waterMcCheapEnergy(int w, const double (&rot)[3][3], const double p[3])
{
   hopPositions();
   const auto& a = hopshell.water(w);
   AtomsAround at;
   at.find(p, n, xhop.data(), yhop.data(), zhop.data());
   const auto near = atomsNear(at, a, hopkey.cheapcut + 0.01);
   cheapSetup(at, a, near, 0);
   CheapBatch bt;
   bt.pos.assign(3, 0);
   bt.rot.assign(&rot[0][0], &rot[0][0] + 9);
   cheapEvaluate(bt);
   const double d[3] = {p[0] - xhop[a[0]], p[1] - yhop[a[0]], p[2] - zhop[a[0]]};
   return cheapOverlaps(bt, 0, a, d, rot, near) ? std::numeric_limits<double>::infinity() : bt.u[0];
}
}
}
