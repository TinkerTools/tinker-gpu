#include "ff/atom.h"
#include "ff/image.h"
#include "ff/nblist.h"
#include "tool/gpucard.h"

namespace tinker {
// double loop
static void nblistBuildDoubleLoop_acc(NBListUnit nu)
{
   auto* lst = nu.deviceptr();
   #pragma acc parallel loop independent async deviceptr(lst)
   for (int i = 0; i < n; ++i) {
      lst->nlst[i] = n - i - 1;
      lst->lst[i] = i + 1;
   }
}

// version 1
// see also nblist.f
static void nblistBuild_acc1(NBListUnit nu)
{
   auto& st = *nu;
   const int maxnlst = st.maxnlst;
   const real buf2 = (st.cutoff + st.buffer) * (st.cutoff + st.buffer);

   const auto* restrict lx = st.x;
   const auto* restrict ly = st.y;
   const auto* restrict lz = st.z;
   auto* restrict xo = st.xold;
   auto* restrict yo = st.yold;
   auto* restrict zo = st.zold;
   auto* restrict nlst = st.nlst;
   auto* restrict lst = st.lst;

   MAYBE_UNUSED int GRID_DIM = gpuGridSize(BLOCK_DIM);
   #pragma acc parallel async num_gangs(GRID_DIM) vector_length(BLOCK_DIM)\
               present(lvec1,lvec2,lvec3,recipa,recipb,recipc)\
               deviceptr(lx,ly,lz,xo,yo,zo,nlst,lst)
   #pragma acc loop gang independent
   for (int i = 0; i < n; ++i) {
      real xi = lx[i];
      real yi = ly[i];
      real zi = lz[i];
      xo[i] = xi;
      yo[i] = yi;
      zo[i] = zi;

      int ilst = 0;
      #pragma acc loop vector independent
      for (int k = i + 1; k < n; ++k) {
         real xr = xi - lx[k];
         real yr = yi - ly[k];
         real zr = zi - lz[k];
         real r2 = imagen2(xr, yr, zr);
         if (r2 <= buf2) {
            int j;
            #pragma acc atomic capture
            {
               j = ilst;
               ilst += 1;
            }
            lst[i * maxnlst + j] = k;
         }
      }
      nlst[i] = ilst;
   }
}
}

namespace tinker {
void nblistBuild_acc(NBListUnit nu)
{
   if (nu->maxnlst == 1) {
      nblistBuildDoubleLoop_acc(nu);
   } else {
      nblistBuild_acc1(nu);
   }
}

void spatialCheck_acc(int& result, int n, real lbuf, int* restrict update, const real* restrict x,
   const real* restrict y, const real* restrict z, real* restrict xold, real* restrict yold, real* restrict zold)
{
   if (lbuf == 0) {
      result = 1;
      return;
   }

   // 0: do not rebuild; 1: rebuild
   const real lbuf2 = (0.5f * lbuf) * (0.5f * lbuf);
   #pragma acc parallel loop independent async\
               present(lvec1,lvec2,lvec3,recipa,recipb,recipc)\
               deviceptr(update,x,y,z,xold,yold,zold)
   for (int i = 0; i < n; ++i) {
      real xr = x[i] - xold[i];
      real yr = y[i] - yold[i];
      real zr = z[i] - zold[i];
      real r2 = imagen2(xr, yr, zr);
      update[i] = (r2 >= lbuf2 ? 1 : 0);
   }
   #pragma acc parallel loop independent async deviceptr(update)
   for (int i = 0; i < n; ++i) {
      auto rebuild = update[i];
      if (rebuild)
         update[0] = 1;
   }
   int ans;
   darray::copyout(g::q0, 1, &ans, &update[0]);
   waitFor(g::q0);
   result = ans;
}

void nblistUpdate_acc(NBListUnit nu)
{
   // the double loop holds every pair
   if (nu->maxnlst == 1)
      return;

   // The whole list is built anew once an atom has moved by half the buffer.
   // To update only the atoms that did takes a serial loop over them, as an
   // atom is in the lists of those before it.
   auto& st = *nu;
   int rebuild;
   spatialCheck_acc(rebuild, n, st.buffer, st.update, st.x, st.y, st.z, st.xold, st.yold, st.zold);
   if (rebuild)
      nblistBuild_acc1(nu);
}
}
