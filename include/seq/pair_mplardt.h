#pragma once
#include "seq/pair_mplar.h"

namespace tinker {
/// What the results of a pair count for with dual topology, E = wa0 E0 + wa1 E1 for the end states without the ligand
/// (0) and with it (1), and likewise with wb for the first and wc for the second lambda derivative. A pair with an atom
/// of the ligand is in state 1 alone. In any other pair the multipoles are the same in both states, and their part has
/// the weight one and no derivative; the induced dipoles differ.
struct MplarDtWeights
{
   real a[2], b[2];
   real pa, pb, pc; ///< Of the permanent multipoles, a0+a1, b0+b1, and c0+c1.
};

/// The force on site i, and the torques on both sites.
struct MplarForce
{
   real3 frc, trqi, trqk;
};

__device__
inline real3 mplarMix(real a, real3 u, real b, real3 v)
{
   return a * u + b * v;
}

__device__
inline MplarDipoles mplarMix(real a, const MplarDipoles& u, real b, const MplarDipoles& v)
{
   return {mplarMix(a, u.uid, b, v.uid), mplarMix(a, u.uip, b, v.uip), mplarMix(a, u.ukd, b, v.ukd),
      mplarMix(a, u.ukp, b, v.ukp)};
}

__device__
inline MplarMutual mplarMix(real a, const MplarMutual& u, real b, const MplarMutual& v)
{
   return {a * u.x + b * v.x, a * u.y + b * v.y, a * u.z + b * v.z, a * u.zz + b * v.zz};
}

/// \brief pairMplar() for both end states of dual topology at once.
///
/// The force of a pair has a part of the permanent multipoles, a part linear in the induced dipoles, and a product of
/// those of both sites. So the weighted sum over the states takes the first part once and the second once, from the
/// weighted dipoles, and only the products of the dipoles are needed for either state.
///
/// \param u0,u1  The induced dipoles of the states, in the global frame.
/// \param out    Adds the weighted force and torques, and with \c g_dlmda of the version their lambda derivative.
/// \return       The permanent energy, without a weight.
template <class Ver, class ETYP>
__device__
inline real pairMplarDt(real r2, real3 dR, real mscale, real dscale, real pscale, real uscale,    //
   real ci, real3 Id, real Iqxx, real Iqxy, real Iqxz, real Iqyy, real Iqyz, real Iqzz, real pdi, //
   real ck, real3 Kd, real Kqxx, real Kqxy, real Kqxz, real Kqyy, real Kqyz, real Kqzz, real pdk, //
   real pga, const MplarDipoles& u0, const MplarDipoles& u1, real f, real aewald, const MplarDtWeights& w,
   MplarForce (&restrict out)[2])
{
   mplarScales<ETYP>(mscale, dscale, pscale, uscale);
   MplarFrame fr;
   mplarFrame<Ver, ETYP>(r2, dR, mscale, pdi, pdk, pga, aewald, fr);
   const MplarSite mi = mplarSite(fr, ci, Id, Iqxx, Iqxy, Iqxz, Iqyy, Iqyz, Iqzz);
   const MplarSite mk = mplarSite(fr, ck, Kd, Kqxx, Kqxy, Kqxz, Kqyy, Kqyz, Kqzz);
   MplarPhi perm;
   mplarPermanent(fr, mi, mk, perm);

   const MplarDipoles v0 = mplarDipoles(fr, u0.uid, u0.uip, u0.ukd, u0.ukp);
   const MplarDipoles v1 = mplarDipoles(fr, u1.uid, u1.uip, u1.ukd, u1.ukp);
   const MplarMutual m0 = mplarMutual(v0), m1 = mplarMutual(v1);
   #pragma unroll
   for (int j = 0; j < (Ver::g_dlmda ? 2 : 1); ++j) {
      const real p = j ? w.pb : w.pa;
      const real w0 = j ? w.b[0] : w.a[0], w1 = j ? w.b[1] : w.a[1];
      MplarPhi phi;
      #pragma unroll
      for (int c = 0; c < 10; ++c) {
         phi.phi1[c] = p * perm.phi1[c];
         phi.phi2[c] = p * perm.phi2[c];
         phi.phi1z[c] = p * perm.phi1z[c];
      }
      real3 frc, trqi, trqk;
      mplarInduced<Ver>(fr, dscale, pscale, mi, mk, mplarMix(w0, v0, w1, v1), phi, frc, trqi, trqk);
      mplarMutualForce(fr, uscale, mplarMix(w0, m0, w1, m1), frc);

      real3 g;
      rotQI2GVector(fr.rot, frc, g);
      out[j].frc += f * g;
      rotQI2GVector(fr.rot, trqi, g);
      out[j].trqi += f * g;
      rotQI2GVector(fr.rot, trqk, g);
      out[j].trqk += f * g;
   }
   return f * mplarEnergy(mi, perm);
}
}
