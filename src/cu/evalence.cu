#include "ff/atom.h"
#include "ff/evalence.h"
#include "ff/image.h"
#include "ff/molecule.h"
#include "ff/potent.h"
#include "ff/spatial.h"
#include "math/const.h"
#include "math/zero.h"
#include "nn/nn.h"
#include "nn/nndk.h"
#include "seq/angle.h"
#include "seq/angtor.h"
#include "seq/bond.h"
#include "seq/geom.h"
#include "seq/improp.h"
#include "seq/imptor.h"
#include "seq/launch.h"
#include "seq/opbend.h"
#include "seq/pitors.h"
#include "seq/strbnd.h"
#include "seq/strtor.h"
#include "seq/torsion.h"
#include "seq/tortor.h"
#include "seq/triangle.h"
#include "seq/urey.h"
#include <algorithm>
#include <cassert>
#include <cuda_runtime.h>

namespace tinker {
template <class Ver, bool rc_a>
__global__
void evalence_cu1(
   // ebond
   EnergyBuffer restrict eb, VirialBuffer restrict vir_eb, grad_prec* restrict debx, grad_prec* restrict deby,
   grad_prec* restrict debz,

   Bond bndtyp, real bndunit, int nbond, const int (*restrict ibnd)[2], const real* restrict bl,
   const real* restrict bk, real cbnd, real qbnd,

   // eangle
   EnergyBuffer restrict ea, VirialBuffer restrict vir_ea, grad_prec* restrict deax, grad_prec* restrict deay,
   grad_prec* restrict deaz,

   const Angle* restrict angtyp, real angunit, int nangle, const int (*restrict iang)[4], const real* restrict anat,
   const real* restrict ak, const real* restrict afld,

   real cang, real qang, real pang, real sang,

   // estrbnd
   EnergyBuffer restrict eba, VirialBuffer restrict vir_eba, grad_prec* restrict debax, grad_prec* restrict debay,
   grad_prec* restrict debaz,

   real stbnunit, int nstrbnd, const int (*restrict isb)[3], const real (*restrict sbk)[2],

   // eurey
   EnergyBuffer restrict eub, VirialBuffer restrict vir_eub, grad_prec* restrict deubx, grad_prec* restrict deuby,
   grad_prec* restrict deubz,

   real ureyunit, int nurey, const int (*restrict iury)[3], const real* restrict uk, const real* restrict ul, real cury,
   real qury,

   // eopbend
   EnergyBuffer restrict eopb, VirialBuffer restrict vir_eopb, grad_prec* restrict deopbx, grad_prec* restrict deopby,
   grad_prec* restrict deopbz,

   OPBend opbtyp, real opbunit, int nopbend, const int* restrict iopb, const real* restrict opbk, real copb, real qopb,
   real popb, real sopb,

   // eimprop
   EnergyBuffer restrict eid, VirialBuffer restrict vir_eid, grad_prec* restrict deidx, grad_prec* restrict deidy,
   grad_prec* restrict deidz,

   real idihunit, int niprop, const int (*restrict iiprop)[4], const real* restrict kprop, const real* restrict vprop,

   // eimptor
   EnergyBuffer restrict eit, VirialBuffer restrict vir_eit, grad_prec* restrict deitx, grad_prec* restrict deity,
   grad_prec* restrict deitz,

   real itorunit, int nitors, const int (*restrict iitors)[4], const real (*restrict itors1)[4],
   const real (*restrict itors2)[4], const real (*restrict itors3)[4],

   // etors
   EnergyBuffer restrict et, VirialBuffer restrict vir_et, grad_prec* restrict detx, grad_prec* restrict dety,
   grad_prec* restrict detz,

   real torsunit, int ntors, const int (*restrict itors)[4], const real (*restrict tors1)[4],
   const real (*restrict tors2)[4], const real (*restrict tors3)[4], const real (*restrict tors4)[4],
   const real (*restrict tors5)[4], const real (*restrict tors6)[4],

   // epitors
   EnergyBuffer restrict ept, VirialBuffer restrict vir_ept, grad_prec* restrict deptx, grad_prec* restrict depty,
   grad_prec* restrict deptz,

   real ptorunit, int npitors, const int (*restrict ipit)[6], const real* restrict kpit,

   // estrtor
   EnergyBuffer restrict ebt, VirialBuffer restrict vir_ebt, grad_prec* restrict debtx, grad_prec* restrict debty,
   grad_prec* restrict debtz,

   real storunit, int nstrtor, const int (*restrict ist)[4], const real (*restrict kst)[9],

   // eangtor
   EnergyBuffer restrict eat, VirialBuffer restrict vir_eat, grad_prec* restrict deatx, grad_prec* restrict deaty,
   grad_prec* restrict deatz,

   real atorunit, int nangtor, const int (*restrict iat)[3], const real (*restrict kant)[6],

   // etortor
   EnergyBuffer restrict ett, VirialBuffer restrict vir_ett, grad_prec* restrict dettx, grad_prec* restrict detty,
   grad_prec* restrict dettz,

   real ttorunit, int ntortor, const int (*restrict itt)[3], const int (*restrict ibitor)[5],
   const int* restrict chkttor_ia_,

   const int* restrict tnx, const int* restrict tny, const real (*restrict ttx)[ktrtor::maxtgrd],
   const real (*restrict tty)[ktrtor::maxtgrd], const real (*restrict tbf)[ktrtor::maxtgrd2],
   const real (*restrict tbx)[ktrtor::maxtgrd2], const real (*restrict tby)[ktrtor::maxtgrd2],
   const real (*restrict tbxy)[ktrtor::maxtgrd2],

   // egeom
   EnergyBuffer restrict eg, VirialBuffer restrict vir_eg, grad_prec* restrict degx, grad_prec* restrict degy,
   grad_prec* restrict degz,

   int npfix, const int* restrict ipfix, const int (*restrict kpfix)[3], const real* restrict xpfix,
   const real* restrict ypfix, const real* restrict zpfix, const real (*restrict pfix)[2],

   int ngfix, const int (*restrict igfix)[2], const real (*restrict gfix)[3],

   int ndfix, const int (*restrict idfix)[2], const real (*restrict dfix)[3],

   int nafix, const int (*restrict iafix)[3], const real (*restrict afix)[3],

   int ntfix, const int (*restrict itfix)[4], const real (*restrict tfix)[3],

   // total
   EnergyBuffer restrict ebuf, VirialBuffer restrict vbuf,

   // other
   const real* restrict x, const real* restrict y, const real* restrict z, const double* restrict mass,
   const int* restrict molec, const int (*restrict igrp)[2], const int* restrict kgrp, const double* restrict grpmass,
   const int* restrict grplist, bool use_nnval, int ngrps_nnvalence, const int* restrict grps_nnvalence,
   TINKER_IMAGE_PARAMS)
{
   constexpr bool do_e = Ver::e;
   constexpr bool do_v = Ver::v;
   const int ithread = threadIdx.x + blockIdx.x * blockDim.x;
   const int stride = blockDim.x * gridDim.x;

   // the sums of the current term and the running totals
   using ebuf_prec = EnergyBufferTraits::type;
   using vbuf_prec = VirialBufferTraits::type;
   ebuf_prec e0, etl;
   vbuf_prec v0xx, v0yx, v0zx, v0yy, v0zy, v0zz;
   vbuf_prec vtlxx, vtlyx, vtlzx, vtlyy, vtlzy, vtlzz;
   if CONSTEXPR (do_e) {
      e0 = 0;
      etl = 0;
   }
   if CONSTEXPR (do_v) {
      v0xx = 0, v0yx = 0, v0zx = 0, v0yy = 0, v0zy = 0, v0zz = 0;
      vtlxx = 0, vtlyx = 0, vtlzx = 0, vtlyy = 0, vtlzy = 0, vtlzz = 0;
   }

   // adds one interaction to the sums of the current term
   auto addTerm = [&](const real& e, const real& vxx, const real& vyx, const real& vzx, const real& vyy,
                     const real& vzy, const real& vzz) {
      if CONSTEXPR (do_e) {
         e0 += floatTo<ebuf_prec>(e);
      }
      if CONSTEXPR (do_v) {
         v0xx += floatTo<vbuf_prec>(vxx);
         v0yx += floatTo<vbuf_prec>(vyx);
         v0zx += floatTo<vbuf_prec>(vzx);
         v0yy += floatTo<vbuf_prec>(vyy);
         v0zy += floatTo<vbuf_prec>(vzy);
         v0zz += floatTo<vbuf_prec>(vzz);
      }
   };

   // moves the sums of the current term to its own buffers in analysis
   // mode, or to the running totals otherwise, and zeroes them; done as
   // soon as the loops of a term end, so only one term's sums are live
   auto flushTerm = [&](bool has_term, EnergyBuffer eterm, VirialBuffer vterm) {
      if CONSTEXPR (rc_a) {
         if (has_term) {
            if CONSTEXPR (do_e)
               atomic_add(e0, eterm, ithread);
            if CONSTEXPR (do_v)
               atomic_add(v0xx, v0yx, v0zx, v0yy, v0zy, v0zz, vterm, ithread);
         }
      } else {
         if CONSTEXPR (do_e)
            etl += e0;
         if CONSTEXPR (do_v) {
            vtlxx += v0xx, vtlyx += v0yx, vtlzx += v0zx;
            vtlyy += v0yy, vtlzy += v0zy, vtlzz += v0zz;
         }
      }
      if CONSTEXPR (do_e)
         e0 = 0;
      if CONSTEXPR (do_v)
         v0xx = 0, v0yx = 0, v0zx = 0, v0yy = 0, v0zy = 0, v0zz = 0;
   };

   // ebond
   for (int i = ithread; i < nbond; i += stride) {
      // skip the bonds whose energy is calculated with NN valence
      if (use_nnval && atom_use_nn<2>(i, ibnd, ngrps_nnvalence, grps_nnvalence, grplist))
         continue;
      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      dk_bond<Ver>(e, vxx, vyx, vzx, vyy, vzy, vzz,

         debx, deby, debz,

         bndtyp, bndunit, i, ibnd, bl, bk, cbnd, qbnd,

         x, y, z);
      addTerm(e, vxx, vyx, vzx, vyy, vzy, vzz);
   }
   flushTerm(nbond > 0, eb, vir_eb);

   // eangle
   for (int i = ithread; i < nangle; i += stride) {
      // skip the angles whose energy is calculated with NN valence
      if (use_nnval && atom_use_nn<4>(i, iang, ngrps_nnvalence, grps_nnvalence, grplist))
         continue;
      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      dk_angle<Ver>(e, vxx, vyx, vzx, vyy, vzy, vzz,

         deax, deay, deaz,

         angtyp, angunit, i, iang, anat, ak, afld,

         cang, qang, pang, sang,

         x, y, z);
      addTerm(e, vxx, vyx, vzx, vyy, vzy, vzz);
   }
   flushTerm(nangle > 0, ea, vir_ea);

   // estrbnd
   for (int i = ithread; i < nstrbnd; i += stride) {
      // skip the strbnd whose energy is calculated with NN valence
      if (use_nnval && atom_use_nn<4>(isb[i][0], iang, ngrps_nnvalence, grps_nnvalence, grplist))
         continue;
      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      dk_strbnd<Ver>(e, vxx, vyx, vzx, vyy, vzy, vzz,

         debax, debay, debaz,

         stbnunit, i, isb, sbk, bl, iang, anat,

         x, y, z);
      addTerm(e, vxx, vyx, vzx, vyy, vzy, vzz);
   }
   flushTerm(nstrbnd > 0, eba, vir_eba);

   // eurey
   for (int i = ithread; i < nurey; i += stride) {
      // skip the urey whose energy is calculated with NN valence
      if (use_nnval && atom_use_nn<3>(i, iury, ngrps_nnvalence, grps_nnvalence, grplist))
         continue;
      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      dk_urey<Ver>(e, vxx, vyx, vzx, vyy, vzy, vzz,

         deubx, deuby, deubz,

         ureyunit, i, iury, uk, ul, cury, qury,

         x, y, z);
      addTerm(e, vxx, vyx, vzx, vyy, vzy, vzz);
   }
   flushTerm(nurey > 0, eub, vir_eub);

   // eopbend
   for (int i = ithread; i < nopbend; i += stride) {
      // skip the opbend whose energy is calculated with NN valence
      if (use_nnval && atom_use_nn<4>(iopb[i], iang, ngrps_nnvalence, grps_nnvalence, grplist))
         continue;
      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      dk_opbend<Ver>(e, vxx, vyx, vzx, vyy, vzy, vzz,

         deopbx, deopby, deopbz,

         opbtyp, opbunit, i, iopb, opbk, iang, copb, qopb, popb, sopb,

         x, y, z);
      addTerm(e, vxx, vyx, vzx, vyy, vzy, vzz);
   }
   flushTerm(nopbend > 0, eopb, vir_eopb);

   // eimprop
   for (int i = ithread; i < niprop; i += stride) {
      // skip the improp whose energy is calculated with NN valence
      if (use_nnval && atom_use_nn<4>(i, iiprop, ngrps_nnvalence, grps_nnvalence, grplist))
         continue;
      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      dk_improp<Ver>(e, vxx, vyx, vzx, vyy, vzy, vzz,

         deidx, deidy, deidz,

         idihunit, i, iiprop, kprop, vprop,

         x, y, z);
      addTerm(e, vxx, vyx, vzx, vyy, vzy, vzz);
   }
   flushTerm(niprop > 0, eid, vir_eid);

   // eimptor
   for (int i = ithread; i < nitors; i += stride) {
      // skip the imptor whose energy is calculated with NN valence
      if (use_nnval && atom_use_nn<4>(i, iitors, ngrps_nnvalence, grps_nnvalence, grplist))
         continue;
      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      dk_imptor<Ver>(e, vxx, vyx, vzx, vyy, vzy, vzz,

         deitx, deity, deitz,

         itorunit, i, iitors, itors1, itors2, itors3,

         x, y, z);
      addTerm(e, vxx, vyx, vzx, vyy, vzy, vzz);
   }
   flushTerm(nitors > 0, eit, vir_eit);

   // etors
   for (int i = ithread; i < ntors; i += stride) {
      // skip the torsion whose energy is calculated with NN valence
      if (use_nnval && atom_use_nn<4>(i, itors, ngrps_nnvalence, grps_nnvalence, grplist))
         continue;
      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      dk_tors<Ver>(e, vxx, vyx, vzx, vyy, vzy, vzz,

         detx, dety, detz,

         torsunit, i, itors,

         tors1, tors2, tors3, tors4, tors5, tors6, x, y, z);
      addTerm(e, vxx, vyx, vzx, vyy, vzy, vzz);
   }
   flushTerm(ntors > 0, et, vir_et);

   // epitors
   for (int i = ithread; i < npitors; i += stride) {
      // skip the pitors whose energy is calculated with NN valence
      if (use_nnval && atom_use_nn<6>(i, ipit, ngrps_nnvalence, grps_nnvalence, grplist))
         continue;
      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      dk_pitors<Ver>(e, vxx, vyx, vzx, vyy, vzy, vzz,

         deptx, depty, deptz,

         ptorunit, i, ipit, kpit, x, y, z);
      addTerm(e, vxx, vyx, vzx, vyy, vzy, vzz);
   }
   flushTerm(npitors > 0, ept, vir_ept);

   // estrtor
   for (int i = ithread; i < nstrtor; i += stride) {
      // skip the strtor whose energy is calculated with NN valence
      if (use_nnval && atom_use_nn<4>(ist[i][0], itors, ngrps_nnvalence, grps_nnvalence, grplist))
         continue;
      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      dk_strtor<Ver>(e, vxx, vyx, vzx, vyy, vzy, vzz, debtx, debty, debtz,

         storunit, i, ist, kst,

         bl, itors, tors1, tors2, tors3,

         x, y, z);
      addTerm(e, vxx, vyx, vzx, vyy, vzy, vzz);
   }
   flushTerm(nstrtor > 0, ebt, vir_ebt);

   // eangtor
   for (int i = ithread; i < nangtor; i += stride) {
      // skip the angtor whose energy is calculated with NN valence
      if (use_nnval && atom_use_nn<4>(iat[i][0], itors, ngrps_nnvalence, grps_nnvalence, grplist))
         continue;
      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      dk_angtor<Ver>(e, vxx, vyx, vzx, vyy, vzy, vzz, deatx, deaty, deatz,

         atorunit, i, iat, kant,

         anat, itors, tors1, tors2, tors3,

         x, y, z);
      addTerm(e, vxx, vyx, vzx, vyy, vzy, vzz);
   }
   flushTerm(nangtor > 0, eat, vir_eat);

   // etortor
   for (int i = ithread; i < ntortor; i += stride) {
      // skip the tortor whose energy is calculated with NN valence
      if (use_nnval && atom_use_nn<5>(itt[i][0], ibitor, ngrps_nnvalence, grps_nnvalence, grplist))
         continue;
      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      dk_tortor<Ver>(e, vxx, vyx, vzx, vyy, vzy, vzz,

         dettx, detty, dettz,

         ttorunit, i, itt, ibitor, chkttor_ia_,

         tnx, tny, ttx, tty, tbf, tbx, tby, tbxy,

         x, y, z);
      addTerm(e, vxx, vyx, vzx, vyy, vzy, vzz);
   }
   flushTerm(ntortor > 0, ett, vir_ett);

   // egeom position
   for (int i = ithread; i < npfix; i += stride) {
      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      dk_geom_position<Ver>(e, vxx, vyx, vzx, vyy, vzy, vzz,

         degx, degy, degz,

         i, ipfix, kpfix, xpfix, ypfix, zpfix, pfix,

         x, y, z, TINKER_IMAGE_ARGS);
      addTerm(e, vxx, vyx, vzx, vyy, vzy, vzz);
   }
   // egeom group
   for (int i = ithread; i < ngfix; i += stride) {
      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      dk_geom_group<Ver>(e, vxx, vyx, vzx, vyy, vzy, vzz,

         degx, degy, degz,

         i, igfix, gfix,

         x, y, z, mass, molec, igrp, kgrp, grpmass, TINKER_IMAGE_ARGS);
      addTerm(e, vxx, vyx, vzx, vyy, vzy, vzz);
   }
   // egeom distance
   for (int i = ithread; i < ndfix; i += stride) {
      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      dk_geom_distance<Ver>(e, vxx, vyx, vzx, vyy, vzy, vzz,

         degx, degy, degz,

         i, idfix, dfix,

         x, y, z, molec, TINKER_IMAGE_ARGS);
      addTerm(e, vxx, vyx, vzx, vyy, vzy, vzz);
   }
   // egeom angle
   for (int i = ithread; i < nafix; i += stride) {
      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      dk_geom_angle<Ver>(e, vxx, vyx, vzx, vyy, vzy, vzz,

         degx, degy, degz,

         i, iafix, afix, x, y, z);
      addTerm(e, vxx, vyx, vzx, vyy, vzy, vzz);
   }
   // egeom torsion
   for (int i = ithread; i < ntfix; i += stride) {
      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      dk_geom_torsion<Ver>(e, vxx, vyx, vzx, vyy, vzy, vzz,

         degx, degy, degz,

         i, itfix, tfix, x, y, z);
      addTerm(e, vxx, vyx, vzx, vyy, vzy, vzz);
   }
   flushTerm(npfix + ngfix + ndfix + nafix + ntfix > 0, eg, vir_eg);

   // total energy and virial
   if CONSTEXPR (do_e and not rc_a) {
      atomic_add(etl, ebuf, ithread);
   }
   if CONSTEXPR (do_v and not rc_a) {
      atomic_add(vtlxx, vtlyx, vtlzx, vtlyy, vtlzy, vtlzz, vbuf, ithread);
   }
}

// clang-format off
#define EVALENCE_ARGS                                                          \
   /* ebond */ eb, vir_eb, debx, deby, debz, bndtyp, bndunit,                  \
   flag_bond ? nbond : 0, ibnd, bl, bk, cbnd, qbnd,                            \
   /* eangle */ ea, vir_ea, deax, deay, deaz, angtyp, angunit,                 \
   flag_angle ? nangle : 0, iang, anat, ak, afld, cang, qang, pang, sang,      \
   /* estrbnd */ eba, vir_eba, debax, debay, debaz, stbnunit,                  \
   flag_strbnd ? nstrbnd : 0, isb, sbk,                                        \
   /* eurey */ eub, vir_eub, deubx, deuby, deubz, ureyunit,                    \
   flag_urey ? nurey : 0, iury, uk, ul, cury, qury,                            \
   /* eopbend */ eopb, vir_eopb, deopbx, deopby, deopbz, opbtyp, opbunit,      \
   flag_opb ? nopbend : 0, iopb, opbk, copb, qopb, popb, sopb,                 \
   /* eimprop */ eid, vir_eid, deidx, deidy, deidz, idihunit,                  \
   flag_improp ? niprop : 0, iiprop, kprop, vprop,                             \
   /* eimptor */ eit, vir_eit, deitx, deity, deitz, itorunit,                  \
   flag_imptor ? nitors : 0, iitors, itors1, itors2, itors3,                   \
   /* etors */ et, vir_et, detx, dety, detz, torsunit,                         \
   flag_tors ? ntors : 0, itors, tors1, tors2, tors3, tors4, tors5, tors6,     \
   /* epitors */ ept, vir_ept, deptx, depty, deptz, ptorunit,                  \
   flag_pitors ? npitors : 0, ipit, kpit,                                      \
   /* estrtor */ ebt, vir_ebt, debtx, debty, debtz, storunit,                  \
   flag_strtor ? nstrtor : 0, ist, kst,                                        \
   /* eangtor */ eat, vir_eat, deatx, deaty, deatz, atorunit,                  \
   flag_angtor ? nangtor : 0, iat, kant,                                       \
   /* etortor */ ett, vir_ett, dettx, detty, dettz, ttorunit,                  \
   flag_tortor ? ntortor : 0, itt, ibitor, chkttor_ia_,                        \
   tnx, tny, ttx, tty, tbf, tbx, tby, tbxy,                                    \
   /* egeom */ eg, vir_eg, degx, degy, degz,                                   \
   flag_geom ? npfix : 0, ipfix, kpfix, xpfix, ypfix, zpfix, pfix,             \
   flag_geom ? ngfix : 0, igfix, gfix,                                         \
   flag_geom ? ndfix : 0, idfix, dfix,                                         \
   flag_geom ? nafix : 0, iafix, afix,                                         \
   flag_geom ? ntfix : 0, itfix, tfix,                                         \
   /* total */ eng_buf, vir_buf,                                               \
   /* other */ x, y, z, mass, molecule.molecule,                               \
   grp.igrp, grp.kgrp, grp.grpmass, grp.grplist,                               \
   /* nn val */ flag_nnval, ngrps_nnvalence, grps_nnvalence,                   \
   TINKER_IMAGE_ARGS

// clang-format on
void evalence_cu2(int vers, bool flag_bond, bool flag_angle, bool flag_strbnd, bool flag_urey, bool flag_opb,
   bool flag_improp, bool flag_imptor, bool flag_tors, bool flag_pitors, bool flag_strtor, bool flag_angtor,
   bool flag_tortor, bool flag_geom, bool flag_nnval)
{
   // one thread per interaction of the largest term, as launch_k1b sizes
   // other buffered kernels; a thread with no interaction would still add
   // its zero sums to the energy and virial buffers
   int np = std::max({flag_bond ? nbond : 0, flag_angle ? nangle : 0, flag_strbnd ? nstrbnd : 0, flag_urey ? nurey : 0,
      flag_opb ? nopbend : 0, flag_improp ? niprop : 0, flag_imptor ? nitors : 0, flag_tors ? ntors : 0,
      flag_pitors ? npitors : 0, flag_strtor ? nstrtor : 0, flag_angtor ? nangtor : 0, flag_tortor ? ntortor : 0,
      flag_geom ? npfix : 0, flag_geom ? ngfix : 0, flag_geom ? ndfix : 0, flag_geom ? nafix : 0,
      flag_geom ? ntfix : 0});
   if (np == 0)
      return;

   if (rc_flag & calc::analyz) {
      if (vers == calc::v0 or vers == calc::v3)
         launch_k1b(g::s0, np, evalence_cu1<calc::V0, true>, EVALENCE_ARGS);
      else if (vers == calc::v1)
         launch_k1b(g::s0, np, evalence_cu1<calc::V1, true>, EVALENCE_ARGS);
      else if (vers == calc::v4)
         launch_k1b(g::s0, np, evalence_cu1<calc::V4, true>, EVALENCE_ARGS);
      else if (vers == calc::v5)
         launch_k1b(g::s0, np, evalence_cu1<calc::V5, true>, EVALENCE_ARGS);
      else if (vers == calc::v6)
         launch_k1b(g::s0, np, evalence_cu1<calc::V6, true>, EVALENCE_ARGS);
   } else {
      if (vers == calc::v0)
         launch_k1b(g::s0, np, evalence_cu1<calc::V0, false>, EVALENCE_ARGS);
      else if (vers == calc::v1)
         launch_k1b(g::s0, np, evalence_cu1<calc::V1, false>, EVALENCE_ARGS);
      else if (vers == calc::v3)
         assert(false);
      else if (vers == calc::v4)
         launch_k1b(g::s0, np, evalence_cu1<calc::V4, false>, EVALENCE_ARGS);
      else if (vers == calc::v5)
         launch_k1b(g::s0, np, evalence_cu1<calc::V5, false>, EVALENCE_ARGS);
      else if (vers == calc::v6)
         launch_k1b(g::s0, np, evalence_cu1<calc::V6, false>, EVALENCE_ARGS);
   }
}

void ennvalence_cu2(int vers)
{
   // the valence term sees only bonded neighbors and does not depend on
   // lambda, so it takes the plain pass
   for (auto& nnp : nnps)
      if (nnp.type == "valence")
         nnp.evaluate(vers, ngrps_nnvalence, grps_nnvalence, ennval, dennval_x, dennval_y, dennval_z, vir_ennval,
            NNPass());
}

#undef EVALENCE_ARGS

void evalence_cu(int vers)
{
   auto rc_a = rc_flag & calc::analyz;
   auto do_e = vers & calc::energy;
   auto do_v = vers & calc::virial;
   auto do_g = vers & calc::grad;

   bool flag_nnval = use(Potent::NNVAL);
   bool flag_bond = use(Potent::BOND);
   bool flag_angle = use(Potent::ANGLE);
   bool flag_strbnd = use(Potent::STRBND);
   bool flag_urey = use(Potent::UREY);
   bool flag_opb = use(Potent::OPBEND);
   bool flag_improp = use(Potent::IMPROP);
   bool flag_imptor = use(Potent::IMPTORS);
   bool flag_tors = use(Potent::TORSION);
   bool flag_pitors = use(Potent::PITORS);
   bool flag_strtor = use(Potent::STRTOR);
   bool flag_angtor = use(Potent::ANGTOR);
   bool flag_tortor = use(Potent::TORTOR);
   bool flag_geom = use(Potent::GEOM);

   size_t bsize = bufferSize();
   if (rc_a and flag_nnval) {
      // if (flag_nnval) {
      zeroOnHost(energy_ennval, virial_ennval);
      // if (do_e)
      darray::zero(g::q0, bsize, ennval);
      if (do_v)
         darray::zero(g::q0, bsize, vir_ennval);
      if (do_g) {
         darray::zero(g::q0, n, dennval_x, dennval_y, dennval_z);
      }
   }
   if (rc_a and flag_bond) {
      zeroOnHost(energy_eb, virial_eb);
      if (do_e)
         darray::zero(g::q0, bsize, eb);
      if (do_v)
         darray::zero(g::q0, bsize, vir_eb);
      if (do_g)
         darray::zero(g::q0, n, debx, deby, debz);
   }
   if (rc_a and flag_angle) {
      zeroOnHost(energy_ea, virial_ea);
      if (do_e)
         darray::zero(g::q0, bsize, ea);
      if (do_v)
         darray::zero(g::q0, bsize, vir_ea);
      if (do_g)
         darray::zero(g::q0, n, deax, deay, deaz);
   }
   if (rc_a and flag_strbnd) {
      zeroOnHost(energy_eba, virial_eba);
      if (do_e)
         darray::zero(g::q0, bsize, eba);
      if (do_v)
         darray::zero(g::q0, bsize, vir_eba);
      if (do_g)
         darray::zero(g::q0, n, debax, debay, debaz);
   }
   if (rc_a and flag_urey) {
      zeroOnHost(energy_eub, virial_eub);
      if (do_e)
         darray::zero(g::q0, bsize, eub);
      if (do_v)
         darray::zero(g::q0, bsize, vir_eub);
      if (do_g)
         darray::zero(g::q0, n, deubx, deuby, deubz);
   }
   if (rc_a and flag_opb) {
      zeroOnHost(energy_eopb, virial_eopb);
      if (do_e)
         darray::zero(g::q0, bsize, eopb);
      if (do_v)
         darray::zero(g::q0, bsize, vir_eopb);
      if (do_g)
         darray::zero(g::q0, n, deopbx, deopby, deopbz);
   }
   if (rc_a and flag_improp) {
      if (do_e)
         darray::zero(g::q0, bsize, eid);
      if (do_v)
         darray::zero(g::q0, bsize, vir_eid);
      if (do_g)
         darray::zero(g::q0, n, deidx, deidy, deidz);
   }
   if (rc_a and flag_imptor) {
      if (do_e)
         darray::zero(g::q0, bsize, eit);
      if (do_v)
         darray::zero(g::q0, bsize, vir_eit);
      if (do_g)
         darray::zero(g::q0, n, deitx, deity, deitz);
   }
   if (rc_a and flag_tors) {
      zeroOnHost(energy_et, virial_et);
      if (do_e)
         darray::zero(g::q0, bsize, et);
      if (do_v)
         darray::zero(g::q0, bsize, vir_et);
      if (do_g)
         darray::zero(g::q0, n, detx, dety, detz);
   }
   if (rc_a and flag_pitors) {
      zeroOnHost(energy_ept, virial_ept);
      if (do_e)
         darray::zero(g::q0, bsize, ept);
      if (do_v)
         darray::zero(g::q0, bsize, vir_ept);
      if (do_g)
         darray::zero(g::q0, n, deptx, depty, deptz);
   }
   if (rc_a and flag_strtor) {
      zeroOnHost(energy_ebt, virial_ebt);
      if (do_e)
         darray::zero(g::q0, bsize, ebt);
      if (do_v)
         darray::zero(g::q0, bsize, vir_ebt);
      if (do_g)
         darray::zero(g::q0, n, debtx, debty, debtz);
   }
   if (rc_a and flag_angtor) {
      zeroOnHost(energy_eat, virial_eat);
      if (do_e)
         darray::zero(g::q0, bsize, eat);
      if (do_v)
         darray::zero(g::q0, bsize, vir_eat);
      if (do_g)
         darray::zero(g::q0, n, deatx, deaty, deatz);
   }
   if (rc_a and flag_tortor) {
      zeroOnHost(energy_ett, virial_ett);
      if (do_e)
         darray::zero(g::q0, bsize, ett);
      if (do_v)
         darray::zero(g::q0, bsize, vir_ett);
      if (do_g)
         darray::zero(g::q0, n, dettx, detty, dettz);
   }
   if (rc_a and flag_geom) {
      zeroOnHost(energy_eg, virial_eg);
      if (do_e)
         darray::zero(g::q0, bsize, eg);
      if (do_v)
         darray::zero(g::q0, bsize, vir_eg);
      if (do_g)
         darray::zero(g::q0, n, degx, degy, degz);
   }

   if (flag_bond or flag_angle or flag_strbnd or flag_urey or flag_opb or flag_improp or flag_imptor or flag_tors
      or flag_pitors or flag_strtor or flag_angtor or flag_tortor or flag_geom or flag_nnval) {
      evalence_cu2(vers, flag_bond, flag_angle, flag_strbnd, flag_urey, flag_opb, flag_improp, flag_imptor, flag_tors,
         flag_pitors, flag_strtor, flag_angtor, flag_tortor, flag_geom, flag_nnval);
      if (flag_nnval) {
         ennvalence_cu2(vers);
      }
   }

   if (rc_a and flag_nnval) {
      // if (flag_nnval) {
      if (do_e) {
         energy_ennval = energyReduce(ennval);
         energy_valence += energy_ennval;
      }
      if (do_v) {
         virialReduce(virial_ennval, vir_ennval);
         for (int iv = 0; iv < 9; ++iv)
            virial_valence[iv] += virial_ennval[iv];
      }
      if (do_g)
         sumGradient(gx, gy, gz, dennval_x, dennval_y, dennval_z);
   }
   if (rc_a and flag_bond) {
      if (do_e) {
         energy_eb = energyReduce(eb);
         energy_valence += energy_eb;
      }
      if (do_v) {
         virialReduce(virial_eb, vir_eb);
         for (int iv = 0; iv < 9; ++iv)
            virial_valence[iv] += virial_eb[iv];
      }
      if (do_g)
         sumGradient(gx, gy, gz, debx, deby, debz);
   }
   if (rc_a and flag_angle) {
      if (do_e) {
         energy_ea = energyReduce(ea);
         energy_valence += energy_ea;
      }
      if (do_v) {
         virialReduce(virial_ea, vir_ea);
         for (int iv = 0; iv < 9; ++iv)
            virial_valence[iv] += virial_ea[iv];
      }
      if (do_g)
         sumGradient(gx, gy, gz, deax, deay, deaz);
   }
   if (rc_a and flag_strbnd) {
      if (do_e) {
         energy_eba = energyReduce(eba);
         energy_valence += energy_eba;
      }
      if (do_v) {
         virialReduce(virial_eba, vir_eba);
         for (int iv = 0; iv < 9; ++iv)
            virial_valence[iv] += virial_eba[iv];
      }
      if (do_g)
         sumGradient(gx, gy, gz, debax, debay, debaz);
   }
   if (rc_a and flag_urey) {
      if (do_e) {
         energy_eub = energyReduce(eub);
         energy_valence += energy_eub;
      }
      if (do_v) {
         virialReduce(virial_eub, vir_eub);
         for (int iv = 0; iv < 9; ++iv)
            virial_valence[iv] += virial_eub[iv];
      }
      if (do_g)
         sumGradient(gx, gy, gz, deubx, deuby, deubz);
   }
   if (rc_a and flag_opb) {
      if (do_e) {
         energy_eopb = energyReduce(eopb);
         energy_valence += energy_eopb;
      }
      if (do_v) {
         virialReduce(virial_eopb, vir_eopb);
         for (int iv = 0; iv < 9; ++iv)
            virial_valence[iv] += virial_eopb[iv];
      }
      if (do_g)
         sumGradient(gx, gy, gz, deopbx, deopby, deopbz);
   }
   if (rc_a and flag_improp) {
      if (do_e) {
         energy_eid = energyReduce(eid);
         energy_valence += energy_eid;
      }
      if (do_v) {
         virialReduce(virial_eid, vir_eid);
         for (int iv = 0; iv < 9; ++iv)
            virial_valence[iv] += virial_eid[iv];
      }
      if (do_g)
         sumGradient(gx, gy, gz, deidx, deidy, deidz);
   }
   if (rc_a and flag_imptor) {
      if (do_e) {
         energy_eit = energyReduce(eit);
         energy_valence += energy_eit;
      }
      if (do_v) {
         virialReduce(virial_eit, vir_eit);
         for (int iv = 0; iv < 9; ++iv)
            virial_valence[iv] += virial_eit[iv];
      }
      if (do_g)
         sumGradient(gx, gy, gz, deitx, deity, deitz);
   }
   if (rc_a and flag_tors) {
      if (do_e) {
         energy_et = energyReduce(et);
         energy_valence += energy_et;
      }
      if (do_v) {
         virialReduce(virial_et, vir_et);
         for (int iv = 0; iv < 9; ++iv)
            virial_valence[iv] += virial_et[iv];
      }
      if (do_g)
         sumGradient(gx, gy, gz, detx, dety, detz);
   }
   if (rc_a and flag_pitors) {
      if (do_e) {
         energy_ept = energyReduce(ept);
         energy_valence += energy_ept;
      }
      if (do_v) {
         virialReduce(virial_ept, vir_ept);
         for (int iv = 0; iv < 9; ++iv)
            virial_valence[iv] += virial_ept[iv];
      }
      if (do_g)
         sumGradient(gx, gy, gz, deptx, depty, deptz);
   }
   if (rc_a and flag_strtor) {
      if (do_e) {
         energy_ebt = energyReduce(ebt);
         energy_valence += energy_ebt;
      }
      if (do_v) {
         virialReduce(virial_ebt, vir_ebt);
         for (int iv = 0; iv < 9; ++iv)
            virial_valence[iv] += virial_ebt[iv];
      }
      if (do_g)
         sumGradient(gx, gy, gz, debtx, debty, debtz);
   }
   if (rc_a and flag_angtor) {
      if (do_e) {
         energy_eat = energyReduce(eat);
         energy_valence += energy_eat;
      }
      if (do_v) {
         virialReduce(virial_eat, vir_eat);
         for (int iv = 0; iv < 9; ++iv)
            virial_valence[iv] += virial_eat[iv];
      }
      if (do_g)
         sumGradient(gx, gy, gz, deatx, deaty, deatz);
   }
   if (rc_a and flag_tortor) {
      if (do_e) {
         energy_ett = energyReduce(ett);
         energy_valence += energy_ett;
      }
      if (do_v) {
         virialReduce(virial_ett, vir_ett);
         for (int iv = 0; iv < 9; ++iv)
            virial_valence[iv] += virial_ett[iv];
      }
      if (do_g)
         sumGradient(gx, gy, gz, dettx, detty, dettz);
   }
   if (rc_a and flag_geom) {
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
}
}
