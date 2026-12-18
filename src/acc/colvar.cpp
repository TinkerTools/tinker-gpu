#include "ff/atom.h"
#include "ff/box.h"
#include "ff/colvar.h"
#include "ff/dlmda.h"
#include "ff/energy.h"
#include "ff/image.h"
#include "ff/molecule.h"
#include "seq/colvar.h"
#include "tool/darray.h"

namespace tinker {
template <class Ver>
static void ecolvar_acc2()
{
   const int nsat = colvar.nsat;
   const int nslot = colvar.nslot;
   const auto* gcv = colvar.gcv;
   const auto* type = colvar.type;
   auto* val = colvar.val;
   auto* w = colvar.w;
   auto* grad = colvar.grad;
   auto* ssum = colvar.ssum;
   const auto* sown = colvar.sown;
   const auto* iarg = colvar.iarg;
   const auto* slot = colvar.slot;
   const auto* srange = colvar.srange;
   const auto* satom = colvar.satom;
   const auto* sminv = colvar.sminv;
   const auto* gatom = colvar.gatom;
   const auto* couple = colvar.couple;
   const int nfit = colvar.nfit;
   const int nrmsd = colvar.nrmsd;
   const auto* sfit = colvar.sfit;
   const auto* foff = colvar.foff;
   const auto* fwt = colvar.fwt;
   const auto* fyref = colvar.fyref;
   auto* fsum = colvar.fsum;
   auto* frot = colvar.frot;
   auto* fcen = colvar.fcen;
   auto* feval = colvar.feval;
   auto* fevec = colvar.fevec;
   auto* csum = colvar.csum;
   const auto* sref = colvar.sref;
   const auto* gwt = colvar.gwt;
   const auto* molec = molecule.molecule;
   const int nmc = colvar.nmc;
   const int nmcat = colvar.nmcat;
   const auto* mcatom = colvar.mcatom;
   const auto* mcown = colvar.mcown;
   const auto* mcref = colvar.mcref;
   const auto* mcminv = colvar.mcminv;
   auto* mcsum = colvar.mcsum;
   const auto* sctr = colvar.sctr;
   const auto* sanc = colvar.sanc;
   const auto* gplace = colvar.gplace;
   auto* wrapflag = colvar.wrapflag;
   const auto* gperm = colvar.gperm;
   const auto* prow = colvar.prow;
   const auto* pmap = colvar.pmap;
   auto* gref = colvar.gref;
   const auto* cpoint = colvar.cpoint;
   // the farthest a placed molecule center may be from where it is placed
   const real rlim = (nmc > 0 ? colvarPlaceLimit(boxInscribedRadius()) : 0);
   auto* dl1 = decvdl_buf;
   auto* dl2 = d2ecvdl2_buf;
   const size_t bufsize = bufferSize();
   // the collective variable sub-lambda and its first two derivatives
   const real lg = cvlam, lg1 = dcvldlmda, lg2 = d2cvldlmda2;

   // the fixed-point center sums of the sets and the sums of their fit
   // records, from one offset per entry; then the centers and rotations
   darray::zero(g::q0, colvar.nscratch, colvar.scratch);
   // the centers of the molecules that place others or are placed; all of
   // them before the sets, since one loop is one kernel here
   if (nmc > 0) {
      #pragma acc parallel loop independent async\
                  deviceptr(mcsum,mcatom,mcown,mcref,mcminv,x,y,z,mass)
      for (int e = 0; e < nmcat; ++e) {
         int r;
         real v[3];
         colvarMolTerm(r, v, e, mcatom, mcown, mcref, mcminv, x, y, z, mass);
         atomic_add(v[0], mcsum[r], 0);
         atomic_add(v[1], mcsum[r], 1);
         atomic_add(v[2], mcsum[r], 2);
      }
   }
   #pragma acc parallel loop independent async\
               present(lvec1,lvec2,lvec3,recipa,recipb,recipc)\
               deviceptr(ssum,sown,srange,satom,sminv,x,y,z,mass,molec,fsum,sfit,foff,fwt,fyref,\
               sctr,sanc,mcref,mcsum,wrapflag)
   for (int j = 0; j < nsat; ++j) {
      int s;
      real p[3], wm;
      colvarSetTerm(s, p, wm, j, sown, srange, satom, sminv, x, y, z, mass, molec, TINKER_IMAGE_ARGS);
      colvarSetPlace(p, j, s, srange, satom, sctr, sanc, mcref, mcsum, rlim, wrapflag, x, y, z, TINKER_IMAGE_ARGS);
      atomic_add(wm * p[0], ssum[s], 0);
      atomic_add(wm * p[1], ssum[s], 1);
      atomic_add(wm * p[2], ssum[s], 2);
      if (nfit > 0) {
         const int local = j - srange[s][0];
         for (int f = sfit[s][0]; f < sfit[s][1]; ++f) {
            real v[12];
            colvarFitTerm(v, foff[f] + local, p, fwt, fyref);
            for (int k = 0; k < 12; ++k)
               atomic_add(v[k], fsum[f], k);
         }
      }
   }
   if (nfit > 0) {
      #pragma acc parallel loop independent async deviceptr(fsum,frot,fcen,feval,fevec)
      for (int f = 0; f < nfit; ++f)
         colvarFitSolve(f, fsum, frot, fcen, feval, fevec);
   }
   // the residual sums of the RMSD CVs, and the reference each slot of A takes
   if (nrmsd > 0) {
      #pragma acc parallel loop independent async\
                  present(lvec1,lvec2,lvec3,recipa,recipb,recipc)\
                  deviceptr(csum,gcv,type,iarg,slot,srange,satom,gatom,frot,fcen,sref,gwt,x,y,z,molec,\
                  gplace,mcref,mcsum,wrapflag,gperm,prow,pmap,gref)
      for (int g = 0; g < nslot; ++g) {
         int i;
         real v[13];
         colvarResidTerm(i, v, g, gcv, type, iarg, slot, srange, satom, gatom, frot, fcen, sref, gwt, x, y, z, molec,
            TINKER_IMAGE_ARGS, gplace, mcref, mcsum, rlim, wrapflag, gperm, prow, pmap, gref);
         if (i >= 0)
            for (int k = 0; k < 13; ++k)
               atomic_add(v[k], csum[i], k);
      }
   }
   #pragma acc parallel loop independent async\
               present(lvec1,lvec2,lvec3,recipa,recipb,recipc)\
               deviceptr(gcv,type,val,w,grad,ssum,iarg,slot,srange,satom,sminv,x,y,z,mass,molec,\
               gatom,couple,eg,vir_eg,degx,degy,degz,dl1,dl2,dvirdl_buf,dfdlx,dfdly,dfdlz,\
               fsum,frot,fcen,feval,fevec,csum,sref,gwt,gplace,mcref,mcsum,wrapflag,gref,cpoint)
   // one loop is one kernel, so a version with DISTANCE and POSITION only,
   // chosen at run time, would save no registers, unlike the two CUDA kernels;
   // the other types are always compiled in and taken by type
   for (int g = 0; g < nslot; ++g) {
      real q, gsx, gsy, gsz;
      colvarSlot1<true>(q, gsx, gsy, gsz, g, gcv, type, val, w, grad, ssum, iarg, slot, srange, satom, sminv, x, y, z,
         mass, molec, TINKER_IMAGE_ARGS, gatom, fsum, frot, fcen, feval, fevec, csum, sref, gwt, gplace, mcref, mcsum,
         rlim, wrapflag, gref, cpoint);
      colvarCouple<Ver, true>(g, g & (bufsize - 1), q, gsx, gsy, gsz, gcv, type, slot, gatom, couple, w, lg, lg1, lg2, eg, vir_eg,
         degx, degy, degz, dl1, dl2, dvirdl_buf, dfdlx, dfdly, dfdlz);
   }
}

void ecolvar_acc(int vers)
{
   if (vers == calc::v0)
      ecolvar_acc2<calc::V0>();
   else if (vers == calc::v1)
      ecolvar_acc2<calc::V1>();
   else if (vers == calc::v3)
      ecolvar_acc2<calc::V3>();
   else if (vers == calc::v4)
      ecolvar_acc2<calc::V4>();
   else if (vers == calc::v5)
      ecolvar_acc2<calc::V5>();
   else if (vers == calc::v6)
      ecolvar_acc2<calc::V6>();
   else if (vers == calc::v7)
      ecolvar_acc2<calc::V7>();
   else if (vers == calc::v8)
      ecolvar_acc2<calc::V8>();
   else if (vers == calc::v9)
      ecolvar_acc2<calc::V9>();
   else if (vers == calc::v10)
      ecolvar_acc2<calc::V10>();
}
}
