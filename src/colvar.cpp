#include "ff/colvar.h"
#include "ff/atom.h"
#include "ff/colvarhost.h"
#include "ff/dlmda.h"
#include "ff/energy.h"
#include "ff/potent.h"
#include "math/zero.h"
#include "md/misc.h"
#include "tool/accasync.h"
#include "tool/darray.h"
#include "tool/error.h"
#include "tool/externfunc.h"
#include "tool/gpucard.h"
#include "tool/ioprint.h"
#include "tool/iotext.h"
#include <tinker/detail/bound.hh>

#include <cassert>
#include <cmath>
#include <numeric>

namespace tinker {
namespace cvhost {
HostData host;
}
using namespace cvhost;

namespace {
// The input arrays of #Colvar, by the same names and packed in full before any
// device array is allocated; an array left empty here is a null pointer there.
struct HostPack
{
   std::vector<int> satom, srange, sown, sctr, sanc;                   // atom sets
   std::vector<int> type, iarg, slot;                                  // CVs
   std::vector<int> gatom, gcv, gplace, gref, gperm;                   // gradient slots
   std::vector<int> sfit, foff;                                        // fit records
   std::vector<int> prow, pmap;                                        // CV-PERMUTE records
   std::vector<int> mcatom, mcown, mcref;                              // molecule rows
   std::vector<double> sminv, cpoint, couple, sref, gwt, fwt, fyref, mcminv;
   int nmcpre = 0;
};
HostPack s_pack;

// Calls f(device pointer, host array) for every input array; a new one goes
// here and in #HostPack, and is then allocated, copied in and deallocated.
template <class F>
void eachInput(Colvar& c, const HostPack& p, F f)
{
   f(c.satom, p.satom);
   f(c.srange, p.srange);
   f(c.sown, p.sown);
   f(c.sminv, p.sminv);
   f(c.sctr, p.sctr);
   f(c.sanc, p.sanc);
   f(c.type, p.type);
   f(c.iarg, p.iarg);
   f(c.cpoint, p.cpoint);
   f(c.slot, p.slot);
   f(c.couple, p.couple);
   f(c.gatom, p.gatom);
   f(c.gcv, p.gcv);
   f(c.sref, p.sref);
   f(c.gwt, p.gwt);
   f(c.gplace, p.gplace);
   f(c.gref, p.gref);
   f(c.gperm, p.gperm);
   f(c.sfit, p.sfit);
   f(c.foff, p.foff);
   f(c.fwt, p.fwt);
   f(c.fyref, p.fyref);
   f(c.prow, p.prow);
   f(c.pmap, p.pmap);
   f(c.mcatom, p.mcatom);
   f(c.mcown, p.mcown);
   f(c.mcref, p.mcref);
   f(c.mcminv, p.mcminv);
}

// the number of elements the device array at ptr takes from v: entries of
// int[2] or real[3], say, are one element
template <class PTR, class T>
size_t elements(PTR, const std::vector<T>& v)
{
   assert(v.size() % PtrTrait<PTR>::n == 0 && "a packed array must hold whole elements");
   return v.size() / PtrTrait<PTR>::n;
}

template <class T>
void append(std::vector<T>& to, const std::vector<T>& from)
{
   to.insert(to.end(), from.begin(), from.end());
}

// the molecule rows: their atoms, first atoms, and one over their masses; a
// molecule with no mass gets 0, which places it by its first atom, as its atoms
// add nothing to a mass-weighted center
void packRows(HostPack& p)
{
   const auto& mol = host.rows.mol;
   for (int r = 0; r < (int)mol.size(); ++r) {
      const auto a = molAtoms(mol[r]);
      append(p.mcatom, a);
      p.mcown.insert(p.mcown.end(), a.size(), r);
      p.mcref.push_back(a[0]);
      const double m = massOf(a);
      p.mcminv.push_back(m > 0 ? 1 / m : 0);
      if (r < host.rows.npre)
         p.nmcpre = p.mcatom.size();
   }
}

// the atom sets: their atoms, one over their masses, and where each entry of
// a set the sums place is placed from: the row of its molecule, -1 in the
// anchor molecule
void packSets(HostPack& p)
{
   const auto& row = host.rows.row;
   for (int is = 0; is < (int)host.set.size(); ++is) {
      const auto& a = host.set[is].atom;
      p.srange.push_back(p.satom.size());
      append(p.satom, a);
      p.srange.push_back(p.satom.size());
      p.sown.insert(p.sown.end(), a.size(), is);
      p.sminv.push_back(1 / massOf(a));
      const bool placed = host.rows.placed[is];
      const int m0 = molOf(a[0]);
      p.sanc.push_back(placed ? row.at(m0) : -1);
      for (int k : a)
         p.sctr.push_back(placed and molOf(k) != m0 ? row.at(molOf(k)) : -1);
   }
}

// the fit records: the sets' ranges of records, and the weights and the
// centered reference positions of their entries
void packFits(HostPack& p)
{
   if (host.fit.empty())
      return;
   p.sfit.assign(2 * host.set.size(), 0);
   for (size_t f = 0; f < host.fit.size(); ++f) {
      const auto& h = host.fit[f];
      int* r = &p.sfit[2 * h.set];
      if (r[1] == 0)
         r[0] = f;
      r[1] = f + 1;
      p.foff.push_back(p.fwt.size());
      append(p.fwt, h.w);
      for (size_t j = 0; j < h.y.size(); ++j)
         p.fyref.push_back(h.y[j] - h.yc[j % 3]);
   }
}

// RMSD CV v: set A, fit record, anchor set, self-fit; the slots of A, then
// those of a fit set other than A, with their weights and references in the
// fit frame (absolute with no fit)
void packRmsd(HostPack& p, const HostCv& v)
{
   const int sa = v.set[0], sf = v.fit(), f = fitOf(v);
   const int anchor = (sf == kFitNone ? -1 : (sf >= 0 ? sf : sa));
   append(p.iarg, {sa, f, anchor, sf == kFitSelf ? 1 : 0});
   const double zero[3] = {0, 0, 0};
   const double* yc = (f >= 0 ? host.fit[f].yc : zero);
   // where an atom of A outside the molecule of the anchor atom is placed
   // against: the anchor molecule when the fit set has atoms in its molecule,
   // the fit center otherwise
   const auto rm = rmsdMolecules(sa, sf);
   for (int s : {sa, sf}) {
      if (s < 0)
         continue;
      const auto& a = host.set[s].atom;
      append(p.gatom, a);
      append(p.gwt, setWeights(s, v.mass));
      const auto y = (s == sa and sf >= 0 ? refPlaceAgainst(v.ref, sa, sf, v.mass) : refPlaceSet(v.ref, s));
      for (size_t j = 0; j < y.size(); ++j)
         p.sref.push_back(y[j] - yc[j % 3]);
      for (int k : a) {
         int pl[2] = {-1, -1};
         const int m = molOf(k);
         if (s == sa and bound::use_bounds and rm.anchor >= 0 and m != rm.anchor) {
            pl[0] = host.rows.row.at(m);
            pl[1] = (contains(rm.fit, m) ? host.rows.row.at(rm.anchor) : -2);
         }
         p.gplace.insert(p.gplace.end(), pl, pl + 2);
      }
   }
}

// the CVs and the atoms of their gradient slots, numbered here
void packSlots(HostPack& p)
{
   const bool rmsd = std::any_of(
      host.cv.begin(), host.cv.end(), [](const HostCv& v) { return v.type == ColvarType::RMSD; });
   for (auto& v : host.cv) {
      const int i = p.type.size();
      p.type.push_back(static_cast<int>(v.type));
      v.slot0 = p.gatom.size();
      if (v.type == ColvarType::RMSD) {
         packRmsd(p, v);
      } else {
         // the sets, with the axis mask of a POSITION, and the atoms of each
         // set in turn
         append(p.iarg, {v.set[0], v.type == ColvarType::POSITION ? v.mask : v.set[1], v.set[2], v.set[3]});
         for (int s : v.set)
            if (s >= 0)
               append(p.gatom, host.set[s].atom);
      }
      v.slot1 = p.gatom.size();
      append(p.slot, {v.slot0, v.slot1});
      p.gcv.resize(v.slot1, i);
      if (rmsd) {
         // the slots of the other types have rows, unread
         p.sref.resize(3 * v.slot1, 0);
         p.gwt.resize(v.slot1, 0);
         p.gplace.resize(2 * v.slot1, -1);
      }
      if (v.type == ColvarType::POSITION) {
         // the fixed points, zero in the rows of the other types
         p.cpoint.resize(3 * host.cv.size(), 0);
         std::copy(v.point, v.point + 3, &p.cpoint[3 * i]);
      }
   }
}

// a record per CV-PERMUTE group of set A of each RMSD CV: the slot of b_k for
// atom a_k under each labelling, the slots of A coming first in those of the
// CV; nothing without a group, so that the passes skip them
void packPerms(HostPack& p)
{
   for (const auto& v : host.cv) {
      if (v.type != ColvarType::RMSD or host.set[v.set[0]].perm.empty())
         continue;
      const auto& set = host.set[v.set[0]];
      std::map<int, int> at; // the slot of each atom of A
      for (size_t j = 0; j < set.atom.size(); ++j)
         at[set.atom[j]] = v.slot0 + j;
      p.gperm.resize(2 * p.gatom.size(), -1);
      for (const auto& h : set.perm) {
         const int na = h[0].size(), r = p.prow.size() / 3;
         append(p.prow, {(int)p.pmap.size(), na, (int)h.size()});
         for (const auto& b : h)
            for (int k : b)
               p.pmap.push_back(at.at(k));
         for (int k = 0; k < na; ++k) {
            const int g = at.at(h[0][k]);
            p.gperm[2 * g] = r;
            p.gperm[2 * g + 1] = k;
         }
      }
   }
   // every slot its own reference until a labelling is chosen
   if (p.prow.size()) {
      p.gref.resize(p.gatom.size());
      std::iota(p.gref.begin(), p.gref.end(), 0);
   }
}

// moving center: K, qmin, qmax - qmin, 0, 0, 0; moving flat bottom: K,
// qlo, qhi, 2, and the moves of qlo and qhi; switched and fixed flat
// bottoms: K, qlo, qhi, the form, and s0 and ds of the strength
// s = s0 + ds g: 0, 1 (ON), 1, -1 (OFF) or 1, 0 (FIXED);
// ANGLE and TORSION in radians, K per radian squared as given
void packCouples(HostPack& p)
{
   p.couple.assign(6 * host.cv.size(), 0);
   for (const auto& h : host.couple) {
      const ColvarType type = host.cv[h.cv].type;
      const double f = (type == ColvarType::ANGLE or type == ColvarType::TORSION ? M_PI / 180 : 1);
      double* r = &p.couple[6 * h.cv];
      r[0] = h.k;
      r[1] = f * h.qmin;
      r[2] = f * (h.mode == ColvarCouple::CENTER ? h.qmax - h.qmin : h.qmax);
      r[3] = static_cast<int>(h.mode);
      // every form named, so that a new one cannot go unpacked (-Wswitch)
      switch (h.mode) {
      case ColvarCouple::CENTER:
         r[4] = 0, r[5] = 0;
         break;
      case ColvarCouple::WINDOW:
         r[4] = f * (h.qlo1 - h.qmin), r[5] = f * (h.qhi1 - h.qmax);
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
}

// The CVs from the keys to #HostPack; every refusal of a setup is here, before
// the device arrays.
void readColvars()
{
   // the centers of the sets weigh the atoms by their masses on the device
   if (not(rc_flag & calc::mass))
      TINKER_THROW("CV  --  This Program Does Not Set Up the Atomic Masses the CVs Need");
   if (use(Potent::COLVAR)) {
      readColvarKeys();
      // the term is on only with a RESTRAIN-CV or LAMBDA-CV line (mutate.f)
      if (host.cv.empty())
         TINKER_THROW("RESTRAIN-CV  --  The CV Restraint Is On with No RESTRAIN-CV or LAMBDA-CV Line");
   }
   // the restrain-* restraints after those of the key; Tinker turns the term
   // off with none (kgeom.f)
   if (use(Potent::GEOM))
      mapRestraints();
   if (host.cv.empty())
      TINKER_THROW("RESTRAINTERM  --  The Geometric Restraints Are On with No Restraint");
   makeFits();
   makeRows();
   checkStart();

   packRows(s_pack);
   packSets(s_pack);
   packFits(s_pack);
   packSlots(s_pack);
   packPerms(s_pack);
   packCouples(s_pack);
}

void clearHost()
{
   host = HostData{};
   s_pack = HostPack{};
}

// Whether one thread block runs all the passes (#Colvar::oneblock): at most two
// entries per thread in every pass, and a warp for each CV-PERMUTE record. On an
// RTX 4070 SUPER one block took 10 us for 68 entries, 14.5 us for 306 and 30 us
// for 1056, and the kernels of one pass each 13.5 us together for any of them,
// plus 3 more launches: the speed of a run is the same near 300 entries.
bool fitsOneBlock(const Colvar& c)
{
   const int block = BLOCK_DIM, warp = WARP_SIZE;
   return std::max({c.nsat, c.nslot, c.nmcat}) <= 2 * block and c.nperm <= block / warp;
}

// the counts of the device arrays, from the packed ones
void countColvars(Colvar& c, const HostPack& p)
{
   c.ncv = host.cv.size();
   c.nset = host.set.size();
   c.nsat = p.satom.size();
   c.nslot = p.gatom.size();
   c.nfit = host.fit.size();
   c.nfent = p.fwt.size();
   c.nperm = p.prow.size() / 3;
   c.nmc = p.mcref.size();
   c.nmcat = p.mcatom.size();
   c.nmcpre = p.nmcpre;
   for (const auto& v : host.cv) {
      if (v.type == ColvarType::RMSD)
         ++c.nrmsd;
      if (v.type != ColvarType::DISTANCE and v.type != ColvarType::POSITION)
         ++c.nmore;
   }
   c.oneblock = fitsOneBlock(c);
}

// the results and the scratch arrays, which take nothing from the host
void allocateOutputs(Colvar& c)
{
   darray::allocate(c.ncv, &c.val, &c.w);
   darray::allocate(c.nslot, &c.grad);
   if (c.nfit > 0)
      darray::allocate(c.nfit, &c.frot, &c.fcen, &c.feval, &c.fevec);
   if (c.nperm > 0)
      darray::allocate(c.nslot, &c.prp);
   if (c.nmc > 0)
      darray::allocate(2, &c.wrapflag);
   // the fixed-point sums in one allocation, zeroed at once: ssum, then fsum
   // and csum when there are fit records and RMSD CVs, and mcsum with
   // molecule rows
   const int nfs = 12 * c.nfit, ncs = (c.nrmsd > 0 ? 13 * c.ncv : 0), nms = 3 * c.nmc;
   c.nscratch = 3 * c.nset + nfs + ncs + nms;
   darray::allocate(c.nscratch, &c.scratch);
   c.ssum = reinterpret_cast<grad_prec(*)[3]>(c.scratch);
   c.fsum = (nfs > 0 ? reinterpret_cast<grad_prec(*)[12]>(c.scratch + 3 * c.nset) : nullptr);
   c.csum = (ncs > 0 ? reinterpret_cast<grad_prec(*)[13]>(c.scratch + 3 * c.nset + nfs) : nullptr);
   c.mcsum = (nms > 0 ? reinterpret_cast<grad_prec(*)[3]>(c.scratch + 3 * c.nset + nfs + ncs) : nullptr);
}
}

int colvarCount()
{
   return host.cv.size();
}

int colvarUserCount()
{
   return std::count_if(host.cv.begin(), host.cv.end(), [](const HostCv& v) { return not v.mapped; });
}

int colvarFind(std::string name)
{
   Text::upcase(name);
   for (size_t i = 0; i < host.cv.size(); ++i)
      if (host.cv[i].name == name and not host.cv[i].mapped)
         return i;
   return -1;
}

std::string colvarName(int i)
{
   return host.cv.at(i).name;
}

void colvarData(RcOp op)
{
   if (not colvarActive())
      return;

   auto& c = colvar;
   auto rc_a = rc_flag & calc::analyz;

   if (op & RcOp::DEALLOC) {
      eachInput(c, s_pack, [](auto& ptr, const auto&) { darray::deallocate(ptr); });
      darray::deallocate(c.val, c.w, c.grad, c.frot, c.fcen, c.feval, c.fevec, c.prp, c.wrapflag, c.scratch);
      c = Colvar{};
      clearHost();

      if (rc_a)
         bufferDeallocate(rc_flag, eg, vir_eg, degx, degy, degz);
      eg = nullptr;
      vir_eg = nullptr;
      degx = nullptr;
      degy = nullptr;
      degz = nullptr;
   }

   if (op & RcOp::ALLOC) {
      c = Colvar{};
      clearHost();
      try {
         readColvars();
      } catch (...) {
         // a refused setup leaves nothing behind for the next one
         clearHost();
         throw;
      }

      countColvars(c, s_pack);
      eachInput(c, s_pack, [](auto& ptr, const auto& v) {
         if (v.size())
            darray::allocate(elements(ptr, v), &ptr);
      });
      allocateOutputs(c);

      // the Geometric Restraints term: its own buffers under analysis, the
      // shared ones otherwise
      eg = eng_buf;
      vir_eg = vir_buf;
      degx = gx;
      degy = gy;
      degz = gz;
      if (rc_a)
         bufferAllocate(rc_flag, &eg, &vir_eg, &degx, &degy, &degz);
   }

   if (op & RcOp::INIT) {
      eachInput(c, s_pack, [](auto& ptr, const auto& v) {
         if (v.size())
            darray::copyin(g::q0, elements(ptr, v), ptr, v.data());
      });
      darray::zero(g::q0, c.ncv, c.val, c.w);
      darray::zero(g::q0, c.nslot, c.grad);
      if (c.nfit > 0)
         darray::zero(g::q0, c.nfit, c.frot, c.fcen, c.feval, c.fevec);
      if (c.wrapflag)
         darray::zero(g::q0, 2, c.wrapflag);
      // the copies are asynchronous, and read the packed arrays until here
      waitFor(g::q0);
      s_pack = HostPack{};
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
      zeroOnHost(energy_eg, virial_eg);
      auto bsize = bufferSize();
      if (do_e)
         darray::zero(g::q0, bsize, eg);
      if (do_v)
         darray::zero(g::q0, bsize, vir_eg);
      if (do_g)
         darray::zero(g::q0, n, degx, degy, degz);
   }
   lmdaChannel(LmdaTerm::COLVAR).zero(vers);

   const int dvers = lmdaDerivVers(vers, cvdlmdaActive());
   TINKER_FCALL2(acc1, cu1, ecolvar, dvers);

   if (rc_a) {
      if (do_e) {
         energy_eg = energyReduce(eg);
         energy_valence += energy_eg;
      }
      if (do_v) {
         virialReduce(virial_eg, vir_eg);
         for (int iv = 0; iv < 9; ++iv)
            virial_valence[iv] += virial_eg[iv];
      }
      if (do_g)
         sumGradient(gx, gy, gz, degx, degy, degz);
   }
   lmdaChannel(LmdaTerm::COLVAR).flush(vers);
}

void colvarCheckWrap()
{
   // the flag can rise only where molecules are placed
   if (not colvarActive() or colvar.nmc == 0)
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
   if (colvarActive() and colvar.nmc > 0)
      darray::copy(g::q0, 1, colvar.wrapflag + 1, colvar.wrapflag);
}

void colvarWrapRestore()
{
   if (colvarActive() and colvar.nmc > 0)
      darray::copy(g::q0, 1, colvar.wrapflag, colvar.wrapflag + 1);
}

void colvarCopyOut(int i, ColvarValue& v)
{
   const auto& c = colvar;
   if (i < 0 or i >= c.ncv)
      TINKER_THROW(format("colvarCopyOut  --  CV %d Is Out of Range", i));
   const auto& h = host.cv[i];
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
