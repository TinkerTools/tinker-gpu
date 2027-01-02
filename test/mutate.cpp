#include "ff/amoeba/emplar.h"
#include "ff/amoeba/empole.h"
#include "ff/amoeba/epolar.h"
#include "ff/amoeba/mpole.h"
#include "ff/atom.h"
#include "ff/dlmda.h"
#include "ff/echarge.h"
#include "ff/echglj.h"
#include "ff/efep.h"
#include "ff/egvop.h"
#include "ff/elec.h"
#include "ff/energy.h"
#include "ff/ethrmint.h"
#include "ff/evdw.h"
#include "ff/hippo/edisp.h"
#include "ff/hippo/emplar.h"
#include "ff/hippo/empole.h"
#include "ff/hippo/epolar.h"
#include "ff/hippo/erepel.h"
#include "ff/modamoeba.h"
#include "ff/modhippo.h"
#include "ff/ost.h"
#include "ff/potent.h"

#include "test.h"
#include "testrt.h"
#include "tinker9.h"
#include "tool/platform.h"

#include <tinker/detail/atoms.hh>
#include <tinker/detail/dlmda.hh>
#include <tinker/detail/fep.hh>
#include <tinker/detail/mplpot.hh>
#include <tinker/detail/mpole.hh>
#include <tinker/detail/mutant.hh>
#include <tinker/detail/thrmint.hh>
#include <tinker/routines.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace tinker;

// The fixtures that need neither lambda derivatives nor dual topology (001-029,
// most of 089-103, 180, 182, 209, 212, 236 and 238) run on the OpenACC build's own kernels too;
// the rest of this file is CUDA only.
#if TINKER_GPULANG_CUDA || TINKER_GPULANG_OPENACC

namespace {
/// Tolerances a fixture overrides. Each check left unset keeps the default in
/// runFixture; one that is set takes the given single/mixed and double
/// precision values instead. Rows set them by name, e.g. Tols().virial(...).
struct Tols
{
   struct Tol
   {
      double mixed = 0, dbl = 0;
   };
   Tol e, g, v, l, l2;

   Tols energy(double mixed, double dbl) const { return with(&Tols::e, mixed, dbl); }
   Tols grad(double mixed, double dbl) const { return with(&Tols::g, mixed, dbl); }
   Tols virial(double mixed, double dbl) const { return with(&Tols::v, mixed, dbl); }
   Tols lmda(double mixed, double dbl) const { return with(&Tols::l, mixed, dbl); }
   Tols lmda2(double mixed, double dbl) const { return with(&Tols::l2, mixed, dbl); }

   /// The tolerance of a check: the override if set, otherwise the default.
   static double pick(const Tol& t, double mixed, double dbl)
   {
      return (t.mixed or t.dbl) ? testGetEps(t.mixed, t.dbl) : testGetEps(mixed, dbl);
   }

private:
   Tols with(Tol Tols::*m, double mixed, double dbl) const
   {
      Tols t = *this;
      t.*m = {mixed, dbl};
      return t;
   }
};

struct Fixture
{
   const char* name;
   const char* base;
   bool checkm, checkp, checkv, dolmda;
   const char* ref = nullptr; ///< Reference borrowed from another fixture, if any.
   Tols tol = {};             ///< Tolerances that differ from the defaults.
   /// Slope of this fixture's lambda against the borrowed reference's: the
   /// reference's first lambda derivatives are scaled by it and the second by
   /// its square, as are their tolerances.
   double dlscale = 1;
   /// Parameter file under test/file, for a fixture whose force field is not
   /// the one its coordinates usually load; see copyParams.
   const char* prm = nullptr;
};

// The fixed charge boxes in mixed precision, which a double precision build
// takes to the references: the box of rigid TIP4P water leaves its gradient up
// to 4e-3 and its virial 9e-3 off them, and the TIP3P box with its two ligand
// waters at one site 7e-3 and 1.6e-2, whatever the lambda; where the staged map
// squares its slope into d2E/dL2, that is 3e-3 off.
const Tols kTip4Tol = Tols().grad(5.0e-3, 1.0e-4).virial(1.5e-2, 1.0e-3).lmda2(5.0e-3, 1.0e-4);
const Tols kTip3ovlTol = Tols().grad(1.0e-2, 1.0e-4).virial(2.5e-2, 1.0e-3).lmda2(5.0e-3, 1.0e-4);

const Fixture kFixtures[] = {
   {"001_water_ye_m10", "water", true, true, false, false},
   {"002_water_ne_m10", "water", true, true, false, false},
   {"003_water_ye_m05", "water", true, true, false, false},
   {"004_water_ne_m05", "water", true, true, false, false},
   {"005_water_ye_m00", "water", true, true, false, false},
   {"006_water_ne_m00", "water", true, true, false, false},
   {"007_water_v10", "water", false, false, true, false},
   {"008_water_v05", "water", false, false, true, false},
   {"009_water_v00", "water", false, false, true, false},
   {"010_water_ye_m10", "water", true, false, false, false},
   {"011_water_ne_m10", "water", true, false, false, false},
   {"012_water_ye_m05", "water", true, false, false, false},
   {"013_water_ne_m05", "water", true, false, false, false},
   {"014_water_ye_m00", "water", true, false, false, false},
   {"015_water_ne_m00", "water", true, false, false, false},
   {"016_water_ye_p10", "water", false, true, false, false},
   {"017_water_ne_p10", "water", false, true, false, false},
   {"018_water_ye_p05", "water", false, true, false, false},
   {"019_water_ne_p05", "water", false, true, false, false},
   {"020_water_ye_p00", "water", false, true, false, false},
   {"021_water_ne_p00", "water", false, true, false, false},
   {"022_water_ye_m10p05", "water", true, true, false, false},
   {"023_water_ne_m10p05", "water", true, true, false, false},
   {"024_water_ye_m05p10", "water", true, true, false, false},
   {"025_water_ne_m05p10", "water", true, true, false, false},
   {"026_water_ye_m05p00", "water", true, true, false, false},
   {"027_water_ne_m05p00", "water", true, true, false, false},
   {"028_water_ye_m00p05", "water", true, true, false, false},
   {"029_water_ne_m00p05", "water", true, true, false, false},
   {"030_water_ast_ye_m10", "water2", true, false, false, true},
   {"031_water_ast_ne_m10", "water2", true, false, false, true},
   {"032_water_ast_ye_m05", "water2", true, false, false, true},
   {"033_water_ast_ne_m05", "water2", true, false, false, true},
   {"034_water_ast_ye_m00", "water2", true, false, false, true},
   {"035_water_ast_ne_m00", "water2", true, false, false, true},
   {"036_water_ast_v10", "water2", false, false, true, true},
   {"037_water_ast_v05", "water2", false, false, true, true},
   {"038_water_ast_v00", "water2", false, false, true, true},
   {"039_water_ast_ye_mp05", "water2", true, true, false, true},
   {"040_water_ast_ne_mp05", "water2", true, true, false, true},
   {"041_water_adt_ye_p10", "water2", false, true, false, true},
   {"042_water_adt_ne_p10", "water2", false, true, false, true},
   {"043_water_adt_ye_p05", "water2", false, true, false, true},
   {"044_water_adt_ne_p05", "water2", false, true, false, true},
   {"045_water_adt_ye_p00", "water2", false, true, false, true},
   {"046_water_adt_ne_p00", "water2", false, true, false, true},
   {"047_water_adt_ye_mp05", "water2", true, true, false, true},
   {"048_water_adt_ne_mp05", "water2", true, true, false, true},
   {"049_water_qnt_ast_l10", "water2", true, true, true, true},
   {"050_water_qnt_ast_l05", "water2", true, true, true, true},
   {"051_water_qnt_ast_l00", "water2", true, true, true, true},
   {"052_water_qnt_adt_l10", "water2", true, true, false, true},
   {"053_water_qnt_adt_l05", "water2", true, true, false, true},
   {"054_water_qnt_adt_l00", "water2", true, true, false, true},
   {"055_water_exp_ast_l10", "water2", true, true, true, true},
   {"056_water_exp_ast_l05", "water2", true, true, true, true},
   {"057_water_exp_ast_l00", "water2", true, true, true, true},
   {"058_water_exp_adt_l10", "water2", true, true, false, true},
   {"059_water_exp_adt_l05", "water2", true, true, false, true},
   {"060_water_exp_adt_l00", "water2", true, true, false, true},
   {"061_water_inv_ast_l10", "water2", true, true, true, true},
   {"062_water_inv_ast_l05", "water2", true, true, true, true},
   {"063_water_inv_ast_l00", "water2", true, true, true, true},
   {"064_water_inv_adt_l10", "water2", true, true, false, true},
   {"065_water_inv_adt_l05", "water2", true, true, false, true},
   {"066_water_inv_adt_l00", "water2", true, true, false, true},
   {"067_water_exf_ast_m10", "water2", true, false, false, true},
   {"068_water_exf_ast_m05", "water2", true, false, false, true},
   {"069_water_exf_ast_m00", "water2", true, false, false, true},
   {"070_water_exf_adt_p10", "water2", false, true, false, true},
   {"071_water_exf_adt_p05", "water2", false, true, false, true},
   {"072_water_exf_adt_p00", "water2", false, true, false, true},
   {"073_water_exf_adt_mp05", "water2", true, true, false, true},
   {"074_water_adt_ye_l10", "water2", true, true, false, true},
   {"075_water_adt_ne_l10", "water2", true, true, false, true},
   {"076_water_adt_ye_l05", "water2", true, true, false, true},
   {"077_water_adt_ne_l05", "water2", true, true, false, true},
   {"078_water_adt_ye_l00", "water2", true, true, false, true},
   {"079_water_adt_ne_l00", "water2", true, true, false, true},
   {"080_water_qnt_adt_l10", "water2", true, true, false, true},
   {"081_water_qnt_adt_l00", "water2", true, true, false, true},
   {"082_water_rels_ye_l100", "water2", true, true, true, true},
   {"083_water_rels_ye_l085", "water2", true, true, true, true},
   {"084_water_rels_ye_l070", "water2", true, true, true, true},
   {"085_water_rels_ye_l050", "water2", true, true, true, true},
   {"086_water_rels_ye_l030", "water2", true, true, true, true},
   {"087_water_rels_ye_l015", "water2", true, true, true, true, nullptr, Tols().grad(1.0e-3, 5.0e-4)},
   {"088_water_rels_ye_l000", "water2", true, true, true, true},
   {"089_water_lmda_ast_l05", "water2", true, true, true, false},
   {"090_water_lmda_ast_e05", "water2", true, true, true, false},
   {"091_water_lmda_ast_l10", "water2", true, true, true, false},
   {"092_water_lmda_ast_none", "water2", true, true, true, false},
   {"093_water_lmda_qnt_l05", "water2", true, true, true, false},
   {"094_water_lmda_vexp_l05", "water2", true, true, true, false},
   {"095_water_lmda_mp05", "water2", true, true, true, false},
   {"096_water_lmda_mp05_expl", "water2", true, true, true, false},
   {"097_water_lmda_e_l06", "water2", true, true, true, false},
   {"098_water_lmda_p_l06", "water2", true, true, true, false},
   {"099_water_lmda_v_l06", "water2", true, true, true, false},
   {"100_water_lmda_ep_l06", "water2", true, true, true, false},
   {"101_water_lmda_ev_l06", "water2", true, true, true, false},
   {"102_water_lmda_pv_l06", "water2", true, true, true, false},
   {"103_water_lmda_epv_l06", "water2", true, true, true, false},
   {"104_water_dlmda_e_l06", "water2", true, true, true, true},
   {"105_water_dlmda_p_l06", "water2", true, true, true, true},
   {"106_water_dlmda_v_l06", "water2", true, true, true, true},
   {"107_water_dlmda_ep_l06", "water2", true, true, true, true},
   {"108_water_dlmda_ev_l06", "water2", true, true, true, true},
   {"109_water_dlmda_pv_l06", "water2", true, true, true, true},
   {"110_water_dlmda_epv_l06", "water2", true, true, true, true},
   {"111_water_rels_ye_vdwm_l030", "water2", true, true, true, true},
   {"112_water_rels_ye_lig1_l070", "water2", true, true, true, true},
   {"113_water_lmda_ast_epin_l05", "water2", true, true, true, true},
   {"114_water_lmda_ast_vpin_l05", "water2", true, true, true, true},
   {"115_water_lmda_adt_vpin_l06", "water2", true, true, true, true},
   {"116_water_rels_ye_vdwm_exp_l050", "water2", true, true, true, true},
   {"117_water_rels_ye_lig2_exp_l030", "water2", true, true, true, true},
   {"118_water_rels_ye_lig1_inv_l070", "water2", true, true, true, true},
   {"119_water_rels_ye_vdwm_vx3_l050", "water2", true, true, true, true},
   {"120_water_rels_ye_lig1_ex3_l085", "water2", true, true, true, true},
   {"121_water_rels_ye_lig2_ix2_l015", "water2", true, true, true, true},
   {"122_water_ast_v05_annihilate", "water2", true, true, true, true},
   {"123_water_exf_adt_l10", "water2", true, true, true, true},
   {"124_water_exf_adt_l05", "water2", true, true, true, true},
   {"125_water_exf_adt_l00", "water2", true, true, true, true},
   {"126_water_ast_ye_l10", "water2", true, true, true, true},
   {"127_water_ast_ne_l10", "water2", true, true, true, true},
   {"128_water_ast_ye_l05", "water2", true, true, true, true},
   {"129_water_ast_ne_l05", "water2", true, true, true, true},
   {"130_water_ast_ye_l00", "water2", true, true, true, true},
   {"131_water_ast_ne_l00", "water2", true, true, true, true},
   {"132_water_exf_ast_l10", "water2", true, true, true, true},
   {"133_water_exf_ast_l05", "water2", true, true, true, true},
   {"134_water_exf_ast_l00", "water2", true, true, true, true},
   {"135_water_apm_ast_vpin_l05", "water2", true, true, true, true},
   {"136_water_apm_ast_epin_l00", "water2", true, true, true, true},
   {"137_water_apm_ast_epin_l05", "water2", true, true, true, true},
   {"138_water_apm_ast_epin_l10", "water2", true, true, true, true},
   {"139_water_vsoft_l10", "water2", true, true, true, true},
   {"140_water_vsoft_l05", "water2", true, true, true, true},
   {"141_water_vsoft_l00", "water2", true, true, true, true},
   {"142_water_rels_st_l085", "water2", true, true, true, true},
   {"143_water_rels_st_lig2_exp_l030", "water2", true, true, true, true},
   {"144_water_rels_nolmda", "water2", true, true, true, true, "082_water_rels_ye_l100"},
   {"145_trpcage_chiral_m05", "trpcage", false, false, false, false},
   {"146_g3_ast_ye_l10", "g3", true, true, true, true},
   {"147_g3_ast_ye_l05", "g3", true, true, true, true},
   {"148_g3_ast_annih_l05", "g3", true, true, true, true},
   {"149_g3_ast_nobox_l05", "g3", true, true, true, true},
   {"150_water_ast_vcorr_annih_l05", "water2", true, true, true, true, nullptr, Tols().virial(1.0e-2, 1.0e-2)},
   {"151_water_ast_mono_l05", "water2", true, true, true, true},
   {"152_water_ast_tric_l05", "water2", true, true, true, true},
   {"153_water_rels_ye_vdwm_lig2t_l040", "water2", true, true, true, true},
   {"154_water_ast_ne_mcut_l05", "water2", true, true, true, true},
   {"155_g3_rels_lig1_l085", "g3", true, true, true, true, nullptr, Tols().grad(2.0e-3, 5.0e-4)},
   {"156_g3_rels_lig2_l015", "g3", true, true, true, true, nullptr, Tols().lmda2(2.0e-3, 1.0e-4)},
   {"157_water_rels_ne_lig2_l015", "water2", true, true, true, true},
   {"158_frames_ast_ye_l05", "frames", true, true, true, true},
   {"159_frames_ast_nobox_l05", "frames", true, true, true, true},
   {"160_chig_ast_nobox_l05", "chig", true, true, true, true, nullptr, Tols().grad(1.0e-3, 5.0e-4)},
   {"161_chigm_ast_nobox_l05", "chigm", true, true, true, true, nullptr, Tols().grad(1.0e-3, 5.0e-4)},
   {"162_chig_ast_ye_l05", "chig", true, true, true, true, nullptr, Tols().grad(1.0e-3, 5.0e-4)},
   {"163_chigm_ast_ye_l05", "chigm", true, true, true, true, nullptr, Tols().grad(1.0e-3, 5.0e-4)},
   {"164_water_ast_ne_mcut_d1_l05", "water2", true, true, true, true},
   {"165_g3_ast_d1_l05", "g3", true, true, true, true},
   {"166_g3_ast_d1_l00", "g3", true, true, true, true},
   {"167_g3_rels_lig1_d1_l085", "g3", true, true, true, true},
   {"168_g3_rels_lig2_d1_l015", "g3", true, true, true, true},
   {"169_water_adt_d1_x2_l06", "water2", false, true, false, true},
   {"170_water_ast_vcorr_annih_d1_l05", "water2", true, true, true, true},
   {"171_water_rels_ye_vdwm_d1_l040", "water2", true, true, true, true},
   {"172_water_vsoft_n1_d1_l00", "water2", true, true, true, true},
   {"173_water_vsoft_n1_d1_l005", "water2", true, true, true, true},
   {"174_water_rels_vdwm_n1_d1_l10", "water2", true, true, true, true},
   {"175_water_vsoft_n15_ti_l00", "water2", true, true, true, true, "172_water_vsoft_n1_d1_l00"},
   {"176_water_rels_st_ne_l085", "water2", true, true, true, true},
   {"177_water_rels_ne_l085", "water2", true, true, true, true},
   {"178_water_adt_d1_ne_l06", "water2", false, true, false, true},
   {"179_ionwat_ast_l05", "ionwat", true, true, true, true},
   {"180_wat2ovl_m00v00", "wat2ovl", false, false, false, false},
   {"181_wat2ovl_m00_d1_l00", "wat2ovl", false, false, false, true},
   {"182_wat2near_m00v00", "wat2near", false, false, false, false},
   {"183_wat2near_m00_d1_l00", "wat2near", false, false, false, true},
   {"184_wat2ovl_ye_m00_d1_l00", "wat2ovl", true, true, false, true},
   {"185_water2ovl_rels_ye_lig1_ex3_l085", "water2ovl", true, true, true, true},
   {"186_water2ovl_rels_ne_lig2_l015", "water2ovl", true, true, true, true},
   {"187_water2ovl_rels_ye_vdwm_exp_l050", "water2ovl", true, true, true, true},
   {"188_water2near_rels_ye_vdwm_exp_l050", "water2near", true, true, true, true},
   {"236_wat2ovl_hip_m00p00", "wat2ovl", false, false, false, false, nullptr, {}, 1, "commit_aad9340c/water21.prm"},
   {"237_wat2ovl_hip_m00_d2_l00", "wat2ovl", false, false, false, true, nullptr, {}, 1, "commit_aad9340c/water21.prm"},
   {"238_water2ovl_ap_m00p00", "water2ovl", true, true, false, false, nullptr, {}, 1,
      "commit_152ecec0/AMOEBAplus_Org.prm"},
   {"239_water2ovl_hip_rels_lig1_ex3_l085", "water2ovl", true, true, false, true, nullptr, {}, 1,
      "commit_aad9340c/water21.prm"},
   {"240_water2_hip_rep_rels_vdwm_l040", "water2", false, false, false, true, nullptr, {}, 1, "commit_aad9340c/water21.prm"},
   {"241_water2_hip_rep_rels_vdwm_annih_l030", "water2", false, false, false, true, nullptr, {}, 1, "commit_aad9340c/water21.prm"},
   {"242_water2ovl_hip_rep_rels_lig1_ex3_l085", "water2ovl", true, true, false, true, nullptr, {}, 1, "commit_aad9340c/water21.prm"},
   {"243_water2_hip_rep_rels3_l050", "water2", true, true, false, true, nullptr, {}, 1, "commit_aad9340c/water21.prm"},
   {"244_water2_hip_rep_rels_vdwm_l000", "water2", false, false, false, true, nullptr, {}, 1, "commit_aad9340c/water21.prm"},
   {"245_water2_hip_rep_rels_vdwm_l100", "water2", false, false, false, true, nullptr, {}, 1, "commit_aad9340c/water21.prm"},
   {"246_water2ovl_hip_rep_rels_vdwm_l030", "water2ovl", false, false, false, true, nullptr, {}, 1, "commit_aad9340c/water21.prm"},
   {"278_water2ovl_hip_dsp_rels_vdwm_l030", "water2ovl", false, false, false, true, nullptr, {}, 1, "commit_aad9340c/water21.prm"},
   {"281_water2_hip_dsp_ewald_annih_all_l00", "water2", false, false, false, true, nullptr, {}, 1, "commit_aad9340c/water21.prm"},
   {"247_water2_hip_dsp_ewald_rels_vdwm_l040", "water2", false, false, false, true, nullptr, {}, 1, "commit_aad9340c/water21.prm"},
   {"248_water2_hip_dsp_ewald_rels_vdwm_annih_l040", "water2", false, false, false, true, nullptr, {}, 1,
      "commit_aad9340c/water21.prm"},
   {"249_water2_hip_dsp_ewald_rels_vdwm_l000", "water2", false, false, false, true, nullptr, {}, 1, "commit_aad9340c/water21.prm"},
   {"250_water2_hip_dsp_ewald_rels_vdwm_l100", "water2", false, false, false, true, nullptr, {}, 1, "commit_aad9340c/water21.prm"},
   {"251_water2_hip_full_rels3_l050", "water2", true, true, false, true, nullptr, {}, 1, "commit_aad9340c/water21.prm"},
   {"252_tip3ovl_amber_rels_lig1_l050", "tip3ovl", false, false, true, true, nullptr, kTip3ovlTol, 1,
      "commit_350df099/amber99sb.prm"},
   {"253_tip3ovl_amber_rels_vdwm_l040", "tip3ovl", false, false, true, true, nullptr, kTip3ovlTol, 1,
      "commit_350df099/amber99sb.prm"},
   {"254_tip3ovl_amber_rels_lig1_l000", "tip3ovl", false, false, true, true, nullptr, kTip3ovlTol, 1,
      "commit_350df099/amber99sb.prm"},
   {"255_tip3ovl_amber_rels_vdwm_l100", "tip3ovl", false, false, true, true, nullptr, kTip3ovlTol, 1,
      "commit_350df099/amber99sb.prm"},
   {"256_trp_charmm_both_l000", "trp_charmm", false, false, true, true, nullptr, {}, 1, "commit_11e84c69/charmm19.prm"},
   {"257_trp_charmm_both_l100", "trp_charmm", false, false, true, true, nullptr, {}, 1, "commit_11e84c69/charmm19.prm"},
   {"258_tip4_ew_both_l050", "tip4box", false, false, true, true, nullptr, kTip4Tol, 1, "water4/tip4p.prm"},
   {"259_tip4_ew_both_annih_l030", "tip4box", false, false, true, true, nullptr, kTip4Tol, 1, "water4/tip4p.prm"},
   {"260_tip4_ew_chg_l040", "tip4box", false, false, false, true, nullptr, kTip4Tol, 1, "water4/tip4p.prm"},
   {"261_tip4_ew_lj_l060", "tip4box", false, false, true, true, nullptr, kTip4Tol, 1, "water4/tip4p.prm"},
   {"262_tip4_ew_both_l000", "tip4box", false, false, true, true, nullptr, kTip4Tol, 1, "water4/tip4p.prm"},
   {"263_tip4_ew_both_l100", "tip4box", false, false, true, true, nullptr, kTip4Tol, 1, "water4/tip4p.prm"},
   {"264_tip4_cut_both_l050", "tip4box", false, false, true, true, nullptr, kTip4Tol, 1, "water4/tip4p.prm"},
   {"265_tip4_cut_both_annih_l030", "tip4box", false, false, true, true, nullptr, kTip4Tol, 1, "water4/tip4p.prm"},
   {"266_tip4_cut_chg_l040", "tip4box", false, false, false, true, nullptr, kTip4Tol, 1, "water4/tip4p.prm"},
   {"267_tip4_cut_lj_soft_l060", "tip4box", false, false, true, true, nullptr, kTip4Tol, 1, "water4/tip4p.prm"},
   {"268_tip4_cut_both_l000", "tip4box", false, false, true, true, nullptr, kTip4Tol, 1, "water4/tip4p.prm"},
   {"269_tip4_cut_both_l100", "tip4box", false, false, true, true, nullptr, kTip4Tol, 1, "water4/tip4p.prm"},
   {"270_tip4_ew_rels_lig1_l050", "tip4box", false, false, true, true, nullptr, kTip4Tol, 1, "water4/tip4p.prm"},
   {"271_tip4_ew_rels_lig2_l040", "tip4box", false, false, true, true, nullptr, kTip4Tol, 1, "water4/tip4p.prm"},
   {"272_tip4_ew_rels_vdwm_l040", "tip4box", false, false, true, true, nullptr, kTip4Tol, 1, "water4/tip4p.prm"},
   {"273_tip4_ew_rels3_l015", "tip4box", false, false, true, true, nullptr, kTip4Tol, 1, "water4/tip4p.prm"},
   {"274_tip4_cut_rels3_l085", "tip4box", false, false, true, true, nullptr, kTip4Tol, 1, "water4/tip4p.prm"},
   {"275_tip4_cut_rels_vdwm_l060", "tip4box", false, false, true, true, nullptr, kTip4Tol, 1, "water4/tip4p.prm"},
   {"276_tip4ovl_ew_rels_lig1_l050", "tip4ovl", false, false, true, true, nullptr, kTip4Tol, 1, "water4/tip4p.prm"},
   {"277_tip4ovl_cut_rels_vdwm_l100", "tip4ovl", false, false, true, true, nullptr, kTip4Tol, 1, "water4/tip4p.prm"},
   {"279_tip3ovl_amber_m00v05", "tip3ovl", false, false, true, false, nullptr, kTip3ovlTol, 1,
      "commit_350df099/amber99sb.prm"},
   {"280_tip3ovl_amber_m00p05_d1_l050", "tip3ovl", false, false, true, true, nullptr, kTip3ovlTol, 1,
      "commit_350df099/amber99sb.prm"},
   {"284_water_rels_vdwm_n1_d2_l10", "water2", true, true, true, true},
   {"285_water_vsoft_m05_d2_l00", "water2", true, true, true, true},
   {"286_hipwat_rsoft_m02_d2_l00", "hipwat", false, false, false, true},
   {"287_tip3_lj_m05_d2_l00", "tip3box", false, false, true, true, nullptr, kTip3ovlTol, 1,
      "commit_350df099/amber99sb.prm"},
   {"189_water_rels3_l100", "water2", true, true, true, true, "082_water_rels_ye_l100"},
   {"190_water_rels3_l085", "water2", true, true, true, true, "083_water_rels_ye_l085"},
   {"191_water_rels3_l070", "water2", true, true, true, true, "084_water_rels_ye_l070"},
   {"192_water_rels3_l050", "water2", true, true, true, true, "085_water_rels_ye_l050"},
   {"193_water_rels3_l030", "water2", true, true, true, true, "086_water_rels_ye_l030"},
   {"194_water_rels3_l015", "water2", true, true, true, true, "087_water_rels_ye_l015", Tols().grad(1.0e-3, 5.0e-4)},
   {"195_water_rels3_l000", "water2", true, true, true, true, "088_water_rels_ye_l000"},
   {"196_water_rels3_st_l085", "water2", true, true, true, true, "142_water_rels_st_l085"},
   {"197_water_rels2_l085", "water2", true, true, true, true, "083_water_rels_ye_l085"},
   {"198_water_rels2_l015", "water2", true, true, true, true, "111_water_rels_ye_vdwm_l030"},
   {"199_water_rels3_gap_l025", "water2", true, true, true, true, "086_water_rels_ye_l030"},
   {"200_water_rels1_flip_l050", "water2", true, true, true, true, "085_water_rels_ye_l050"},
   {"201_water_rels1_lig2_exp_l015", "water2", true, true, true, true, "117_water_rels_ye_lig2_exp_l030", {}, 2.0},
   {"202_hipwat_flux_ewald_l04", "hipwat", true, false, false, true},
   {"203_apgas_cross_ewald_l04", "apgas", true, false, false, true},
   {"204_aptetra_flux_l04", "aptetra", true, false, false, true},
   {"205_hipwat_pol_ewald_st_l04", "hipwat", true, true, false, true},
   {"206_hipwat_pol_ewald_dt_l04", "hipwat", true, true, false, true},
   {"207_aptetra_pol_st_l04", "aptetra", true, true, false, true},
   {"208_apgas_pol_ewald_dt_l04", "apgas", true, true, false, true},
   // d2E/dL2 is 1.5e-3 off in mixed precision; a double build reproduces it
   {"210_hipwat_rel_lig1_ewald_l085", "hipwat", true, true, false, true, nullptr, Tols().lmda2(3.0e-3, 1.0e-4)},
   // the 0.3 wide stage carries polar-eps convergence into dF/dL at about 4e-4
   {"211_aptetra_rel_lig2_l015", "aptetra", true, true, false, true, nullptr, Tols().grad(1.0e-3, 6.0e-4)},
   {"209_apgas_cross_ewald_nold_l04", "apgas", true, false, false, false},
   {"212_hipwat_pol_split_nold_l04", "hipwat", true, true, false, false},
   {"213_hipwat_pol_ct_split_nold_l04", "hipwat", true, true, false, false},
   {"214_hipwat_ct_dtexp_l04", "hipwat", false, false, false, true},
   {"218_aptetra_ct_st_l00", "aptetra", false, false, false, false},
   {"219_aptetra_ct_dt_l00", "aptetra", false, false, false, false, "218_aptetra_ct_st_l00"},
   {"220_aptetra_ct_st_l10", "aptetra", false, false, false, false},
   {"221_aptetra_ct_dt_l10", "aptetra", false, false, false, false, "220_aptetra_ct_st_l10"},
   {"222_aptetra_ct_rel_lig1_dt_l085", "aptetra", false, false, false, true},
   {"223_aptetra_ct_rel_l100", "aptetra", false, false, false, false, "224_aptetra_ct_abs2_l00"},
   {"224_aptetra_ct_abs2_l00", "aptetra", false, false, false, false},
   {"225_aptetra_ct_rel_l000", "aptetra", false, false, false, false, "226_aptetra_ct_abs1_l00"},
   {"226_aptetra_ct_abs1_l00", "aptetra", false, false, false, false},
   {"227_aptetra_ct_rel_l050", "aptetra", false, false, false, false, "228_aptetra_ct_abs12_l00"},
   {"228_aptetra_ct_abs12_l00", "aptetra", false, false, false, false},
   {"229_aptetra_ct_rel_lig2_l030", "aptetra", false, false, false, false, "228_aptetra_ct_abs12_l00"},
   {"230_aptetra_ct_rel_vdwm_l030", "aptetra", false, false, false, false, "228_aptetra_ct_abs12_l00"},
   {"231_aptetra_ct_rel_vdwm_l070", "aptetra", false, false, false, false, "228_aptetra_ct_abs12_l00"},
   {"232_aptetra_ct_rel_lig1_l070", "aptetra", false, false, false, false, "228_aptetra_ct_abs12_l00"},
   // energy only, held to one another rather than to a reference
   {"215_apgas_ct_all_st_p10", "apgas", false, false, false, false},
   {"216_apgas_ct_all_st_p05", "apgas", false, false, false, false},
   {"217_apgas_ct_all_dt_p05", "apgas", false, false, false, false},
   {"233_aptetra_ct_rel_lig1_st_l085", "aptetra", false, false, false, false},
   {"234_aptno2_ct_abs1_st", "aptno2", false, false, false, false},
   {"235_aptno2_ct_abs1_dt", "aptno2", false, false, false, false},
};

// The fixture of a given name. Cases look their fixture up by name so that
// retiring a fixture does not shift every case after it.
const Fixture& fx(const char* name)
{
   for (const auto& f : kFixtures)
      if (std::string(f.name) == name)
         return f;
   FAIL("no mutate fixture named " << name);
   return kFixtures[0];
}

// The directory holding a base system's coordinates: the SAMPL8 guest 3 and
// trp-cage have directories of their own, the TIP3P box is that of testlmda, and
// the other systems sit with the mutation fixtures.
std::string systemDir(const std::string& base)
{
   if (base == "g3")
      return TINKER9_DIRSTR "/test/file/g3/";
   if (base == "trpcage" or base == "trp_charmm")
      return TINKER9_DIRSTR "/test/file/trpcage/";
   if (base == "tip3box")
      return TINKER9_DIRSTR "/test/file/testlmda/";
   return TINKER9_DIRSTR "/test/file/mutate/";
}

// Copies the parameter files a base system loads into the working directory.
// The water fixtures share water03; the SAMPL8 guest 3 carries its own force
// field, plus the artificial vdw14 values fixture 148 loads as a second file.
// The frames dimer and the ion cluster load amoeba09, chignolin and its mirror
// amoebabio09, trp-cage amoebapro13, the AMOEBA+ water dimer, the alcohol
// tetramer and the tetramer without its ethanol AMOEBAplus_Org, and the HIPPO
// water dimer water21. A fixture that names its own parameter file loads that
// one instead.
std::vector<std::unique_ptr<TestFile>> copyParams(const std::string& base, const char* prm)
{
   std::vector<std::unique_ptr<TestFile>> files;
   if (prm) {
      files.emplace_back(new TestFile(TINKER9_DIRSTR "/test/file/" + std::string(prm)));
   } else if (base == "g3") {
      std::string dir = systemDir(base);
      files.emplace_back(new TestFile(dir + "g3.prm"));
      files.emplace_back(new TestFile(dir + "g3_vdw14.prm"));
   } else if (base == "frames" or base == "ionwat") {
      files.emplace_back(new TestFile(TINKER9_DIRSTR "/test/file/commit_ebe3611e/amoeba09.prm"));
   } else if (base == "chig" or base == "chigm") {
      files.emplace_back(new TestFile(TINKER9_DIRSTR "/test/file/commit_ebe3611e/amoebabio09.prm"));
   } else if (base == "trpcage") {
      files.emplace_back(new TestFile(TINKER9_DIRSTR "/test/file/commit_291a85c1/amoebapro13.prm"));
   } else if (base == "apgas" or base == "aptetra" or base == "aptno2") {
      files.emplace_back(new TestFile(TINKER9_DIRSTR "/test/file/commit_152ecec0/AMOEBAplus_Org.prm"));
   } else if (base == "hipwat") {
      files.emplace_back(new TestFile(TINKER9_DIRSTR "/test/file/commit_aad9340c/water21.prm"));
   } else {
      files.emplace_back(new TestFile(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm"));
   }
   return files;
}

// Copies a fixture's coordinates, its key file with \c keyextra appended, and
// its parameters into the working directory, and begins a session on them with
// \c rc as rc_flag. The session is declared after the files, so it ends before
// they are removed, and the lambda flags are reset after it ends. With \c init
// false the caller runs session.init() itself, after adjusting the Fortran side.
// The OpenACC build runs the fixtures on its own kernels.
struct Setup
{
   TestLmdaFlagReset lmdaReset;
   std::string xyz, key;
   const char* argv[4];
   TestFile fxyz, fkey;
   std::vector<std::unique_ptr<TestFile>> fprm;
   TestSession session;

   Setup(const Fixture& fx, int rc, const char* keyextra = "", bool init = true)
      : xyz(std::string(fx.base) + ".xyz")
      , key(std::string(fx.name) + ".key")
      , argv{"dummy", xyz.c_str(), "-k", key.c_str()}
      , fxyz(systemDir(fx.base) + xyz, xyz)
      , fkey(TINKER9_DIRSTR "/test/file/mutate/" + key, key, keyextra)
      , fprm(copyParams(fx.base, fx.prm))
      , session(4, argv)
   {
      session.useAccKernels();
      rc_flag = rc;
      if (init)
         session.init();
   }
};

// How a run should treat the fused multipole/polarization kernel. emplar cannot
// report interaction counts, so any evaluation that asks for them routes around
// it -- which is why an ordinary run never exercises it at all.
//
// Dropping counts also drops analysis, which is how dynamics runs: the terms then
// keep no lambda derivative buffers of their own and add straight into the
// shared dedl_buf and d2edl2_buf (LmdaBuffer).
enum class Fuse
{
   Off,     ///< Ordinary run: counts are requested, so emplar is out of reach.
   Require, ///< Drop counts, and require that emplar took over.
   Forbid,  ///< Drop counts, and require that it still did not.
   Auto     ///< Drop counts, as dynamics does, and take whichever kernel is chosen.
};

enum class LmdaMode
{
   Default,
   /// Appends LAMBDA-MODE TI to the key file. The fixture keeps LAMBDA-DERIV, so
   /// the lambda-driven kernels still receive v9 for v1 and v10 for v4.
   ThermIntg,
};

void runFixture(const Fixture& fx, Fuse fuse = Fuse::Off, LmdaMode lmdaMode = LmdaMode::Default)
{
   std::string refpath = std::string(TINKER9_DIRSTR "/test/ref/mutate/") + (fx.ref ? fx.ref : fx.name) + ".txt";

   const double eps_e = Tols::pick(fx.tol.e, 1.0e-3, 1.0e-4);
   const double eps_g = Tols::pick(fx.tol.g, 1.0e-3, 1.0e-4);
   const double eps_v = Tols::pick(fx.tol.v, 2.0e-3, 1.0e-3);
   // dV/dL is a difference of two endpoint virials of comparable size, so it
   // loses the leading digits the plain virial keeps, and the references print
   // it to three decimals. testlmda.cpp uses the same allowance.
   const double eps_dv = fx.dlscale * std::max(eps_v, testGetEps(1.0e-2, 2.0e-3));
   const double eps_l = fx.dlscale * Tols::pick(fx.tol.l, 1.0e-3, 1.0e-4);
   const double eps_l2 = fx.dlscale * fx.dlscale * Tols::pick(fx.tol.l2, 1.0e-3, 1.0e-4);
   const double eps_lg = fx.dlscale * eps_g;

   int rc = calc::xyz | calc::mass | calc::vmask;
   if (fuse != Fuse::Off)
      rc &= ~calc::analyz;

   // TI owns the main lambda and starts at the first schedule window. The TI
   // fixtures all reference lambda 0.5, so keep that operating point instead of
   // accepting TI's default first window at lambda 1.
   // The references are Tinker's, which has no dual topology electrostatics.
   const char* keyextra = lmdaMode == LmdaMode::ThermIntg ? "\nele-singletopo\nlambda-mode ti\nlambda-window 0.5\n"
                                                          : "\nele-singletopo\n";
   // These key files enable the lambda-derivative machinery through the
   // "lambda-deriv" keyword, so the Fortran-side use_dlmda needs no nudging here.
   Setup s(fx, rc, keyextra);

   // The fixtures carry LAMBDA-DERIV, which asks for every derivative channel
   // whatever the sampling mode; without it TI, META and ABF would ask for the
   // first energy derivative alone (mutate.f: use_d2lmda). Single topology
   // polarization collapses the dispatch the same way: past dE/dL the chain rule
   // has no single-topology form, so d2E/dL2, dF/dL and dV/dL stay at zero and
   // the kernels are never asked for them. Verify the dispatch contract here as
   // well as checking the resulting quantities below.
   const bool tiMode = lmdaMode == LmdaMode::ThermIntg;
   const bool reducedLmda = not use_d2lmda;
   if (use_dlmda) {
      REQUIRE(lmdaDerivVers(calc::v1, use_dlmda) == (reducedLmda ? calc::v7 : calc::v9));
      REQUIRE(lmdaDerivVers(calc::v4, use_dlmda) == (reducedLmda ? calc::v8 : calc::v10));
   }
   if (tiMode) {
      REQUIRE(use_dlmda);
      REQUIRE(use_ti);
      REQUIRE(use_mainlmda);
      // The absolute dual topology fixture runs without van der Waals.
      REQUIRE(use_vdlmda == fx.checkv);
      COMPARE_REALS(lambda, 0.5, eps_l);
      // the one explicit window is adopted from the key file parser
      REQUIRE(nlmdawin == 1);
      REQUIRE((int)lmdawinlist.size() == 1);
      COMPARE_REALS(lmdawinlist[0], 0.5, eps_l);
   }

   if (fuse == Fuse::Require)
      REQUIRE(testElecFused());
   else if (fuse == Fuse::Forbid)
      REQUIRE_FALSE(testElecFused());
   // the fused charge-LJ kernel is what dynamics of these fixtures runs, so
   // one that fell back to the separate kernels would not test it
   if (fuse == Fuse::Auto and TINKER_GPULANG_CUDA and use(Potent::CHARGE) and use(Potent::VDW)
      and vdwtyp == Vdw::LJ)
      REQUIRE(echgljAvailable());

   // Without analysis every term must add into the shared lambda derivative
   // buffers rather than keep its own, or the checks below would not be testing
   // the dynamics layout at all.
   if (fuse != Fuse::Off) {
      REQUIRE_FALSE(rc_flag & calc::analyz);
      testRequireSharedLmdaBuffers();
      if (fx.dolmda)
         REQUIRE(dedl_buf != nullptr);
   }

   TestReference ref(refpath);
   double ref_e = ref.getEnergy();
   auto ref_v = ref.getVirial();
   auto ref_g = ref.getGradient();

   // The lambda-derivative sections are absent from the non-dolmda references,
   // in which case every field reads back as zero and goes unused.
   TestLmdaReference lr = ref.getLmda();
   if (fx.dolmda)
      REQUIRE((int)lr.lgrad.size() >= n);
   for (int k = 0; k < 4; ++k) {
      lr.dedl[k] *= fx.dlscale;
      lr.d2edl2[k] *= fx.dlscale * fx.dlscale;
   }
   for (auto& g : lr.lgrad)
      for (double& c : g)
         c *= fx.dlscale;
   for (auto& row : lr.dvdl)
      for (double& c : row)
         c *= fx.dlscale;

   // The scalar lambda derivatives vs reference. The per-term split is an
   // analysis feature: only there does a term keep an energy derivative buffer
   // of its own, and everywhere else the terms add into the shared one, which is
   // reduced straight into the total. So the breakdown is checked under analysis
   // and the total is checked always. Polarization is the exception either way:
   // its derivative arrives in sub-lambda units, so it stays private whenever it
   // is driven, and it is folded into the total already scaled.
   const bool splitTerms = rc_flag & calc::analyz;
   auto checkLmdaFirstScalars = [&]() {
      COMPARE_REALS(dedl, lr.dedl[0], eps_l);
      if (not splitTerms)
         return;
      COMPARE_REALS(devdl, lr.dedl[1], eps_l);
      if (fuse == Fuse::Require) {
         COMPARE_REALS(demdl + depdl, lr.dedl[2] + lr.dedl[3], eps_l);
      } else {
         COMPARE_REALS(demdl, lr.dedl[2], eps_l);
         COMPARE_REALS(depdl, lr.dedl[3], eps_l);
      }
   };

   auto checkLmdaSecondScalars = [&]() {
      COMPARE_REALS(d2edl2, lr.d2edl2[0], eps_l2);
      if (not splitTerms)
         return;
      COMPARE_REALS(d2evdl2, lr.d2edl2[1], eps_l2);
      if (fuse == Fuse::Require) {
         COMPARE_REALS(d2emdl2 + d2epdl2, lr.d2edl2[2] + lr.d2edl2[3], eps_l2);
      } else {
         COMPARE_REALS(d2emdl2, lr.d2edl2[2], eps_l2);
         COMPARE_REALS(d2epdl2, lr.d2edl2[3], eps_l2);
      }
   };

   // Per-atom lambda gradient (dfdl*) vs reference. Valid whenever calc::grad
   // is requested, since the terms accumulate dfdl* whenever they build a gradient.
   auto checkLmdaGrad = [&]() {
      std::vector<double> lx(n), ly(n), lz(n);
      copyGradient(calc::grad, lx.data(), ly.data(), lz.data(), dfdlx, dfdly, dfdlz);
      for (int i = 0; i < n; ++i) {
         COMPARE_REALS(lx[i], lr.lgrad[i][0], eps_lg);
         COMPARE_REALS(ly[i], lr.lgrad[i][1], eps_lg);
         COMPARE_REALS(lz[i], lr.lgrad[i][2], eps_lg);
      }
   };

   // v0
   energy(calc::v0);
   COMPARE_REALS(esum, ref_e, eps_e);

   // v1
   energy(calc::v1);
   COMPARE_REALS(esum, ref_e, eps_e);
   COMPARE_GRADIENT(ref_g, eps_g);
   COMPARE_VIR9(vir, ref_v, eps_v);

   if (fx.dolmda) {
      checkLmdaFirstScalars();
      if (not reducedLmda) {
         checkLmdaSecondScalars();
         checkLmdaGrad();
         COMPARE_VIR9(dvirdl, lr.dvdl, eps_dv);
      }
   }

   // v3 -- the count buffers are allocated only under calc::analyz.
   if (fuse == Fuse::Off) {
      energy(calc::v3);
      COMPARE_REALS(esum, ref_e, eps_e);
      double eng;
      int cnt;
      if (fx.checkm) {
         ref.getEnergyCountByName("Atomic Multipoles", eng, cnt);
         COMPARE_COUNT(nem, cnt);
         COMPARE_ENERGY(em, eng, eps_e);
      }
      if (fx.checkp) {
         ref.getEnergyCountByName("Polarization", eng, cnt);
         COMPARE_COUNT(nep, cnt);
         COMPARE_ENERGY(ep, eng, eps_e);
      }
      if (fx.checkv) {
         ref.getEnergyCountByName("Van der Waals", eng, cnt);
         COMPARE_COUNT(nev, cnt);
         COMPARE_ENERGY(ev, eng, eps_e);
      }
      if (use(Potent::CHARGE)) {
         ref.getEnergyCountByName("Charge-Charge", eng, cnt);
         COMPARE_COUNT(nec, cnt);
         COMPARE_ENERGY(ec, eng, eps_e);
      }
      // the HIPPO terms, which count the pairs of the relative legs apart
      if (use(Potent::REPULS)) {
         ref.getEnergyCountOrZero("Repulsion", eng, cnt);
         COMPARE_COUNT(nrep, cnt);
         COMPARE_ENERGY(er, eng, eps_e);
      }
      if (use(Potent::DISP)) {
         ref.getEnergyCountOrZero("Dispersion", eng, cnt);
         COMPARE_COUNT(ndisp, cnt);
         COMPARE_ENERGY(edsp, eng, eps_e);
      }
      if (use(Potent::CHGTRN)) {
         ref.getEnergyCountOrZero("Charge Transfer", eng, cnt);
         COMPARE_COUNT(nct, cnt);
         COMPARE_ENERGY(ect, eng, eps_e);
      }
   }

   // v4
   energy(calc::v4);
   COMPARE_REALS(esum, ref_e, eps_e);
   COMPARE_GRADIENT(ref_g, eps_g);
   if (fx.dolmda) {
      checkLmdaFirstScalars();
      if (not reducedLmda) {
         checkLmdaSecondScalars();
         checkLmdaGrad();
      }
   }

   // level 5 -- gradient only (no energy, no virial)
   energy(calc::v5);
   COMPARE_GRADIENT(ref_g, eps_g);

   // level 6 -- gradient + virial (no energy)
   energy(calc::v6);
   COMPARE_GRADIENT(ref_g, eps_g);
   COMPARE_VIR9(vir, ref_v, eps_v);

   s.session.end();
}

#if TINKER_GPULANG_CUDA
// The topology flags the fixture's key sets, read in a session of their own,
// since a finished run clears them.
void requireSingleTopology(const Fixture& fx, bool epast)
{
   Setup s(fx, calc::xyz | calc::mass | calc::energy, "\nele-singletopo\n");
   REQUIRE(use_emast);
   REQUIRE(use_epast == epast);
   s.session.end();
}

// Single topology electrostatics without single topology polarization, which the
// fused kernel has to decline: one lambda scales both of its terms. Dropping the
// counts is what makes this check meaningful: with them, emplar is refused for
// every fixture and the assertion would pass for the wrong reason.
void runNoEmplarFixture(const Fixture& fx)
{
   requireSingleTopology(fx, false);
   runFixture(fx);
   runFixture(fx, Fuse::Forbid);
}

// Single topology on both terms, run twice: once asking for interaction counts,
// which routes around emplar to the separate empole and epolar kernels, and once
// without them, where emplar fuses the two. Both are checked against the same
// reference, so the fused path has to agree with the split one and with Tinker.
// use_epast also reduces the derivative dispatch to dE/dL alone, so the
// references carry zeros for d2E/dL2, dF/dL and dV/dL.
void runEmplarAstFixture(const Fixture& fx)
{
   requireSingleTopology(fx, true);
   runFixture(fx);
   runFixture(fx, Fuse::Require);
}

// Checks which dual topology endpoints the run had to build. dtPasses() decides
// this from the interpolation weight and the chain rule (dtNeed), so it is
// asserted against the sub-lambda state the fixture left behind.
void runLegSkipFixture(const Fixture& fx, bool expect0, bool expect1)
{
   runFixture(fx);

   DtPass pass[2];
   dtPasses(pass);
   REQUIRE(pass[0].need == expect0);
   REQUIRE(pass[1].need == expect1);
}

// Sum of |dF/dL| over every atom, zero if the force lambda derivative has no
// storage.
double sumAbsDfdl()
{
   if (not dfdlx)
      return 0;
   std::vector<double> lx(n), ly(n), lz(n);
   copyGradient(calc::grad, lx.data(), ly.data(), lz.data(), dfdlx, dfdly, dfdlz);
   double s = 0;
   for (int i = 0; i < n; ++i)
      s += std::fabs(lx[i]) + std::fabs(ly[i]) + std::fabs(lz[i]);
   return s;
}

// Sum of |dV/dL| over the nine tensor components.
double sumAbsDvirdl()
{
   double s = 0;
   for (int i = 0; i < 9; ++i)
      s += std::fabs(dvirdl[i]);
   return s;
}

// Runs a fixture whose multipole second lambda derivative is nonzero with and
// without the second, force and virial lambda derivatives (test_mutate_gate).
// Turning them off must leave the energy, the gradient, the virial and the
// first lambda derivatives unchanged, and clear the second, force and virial
// lambda derivatives that the full run left behind.
void runGateFixture(const Fixture& fx)
{
   const double eps = testGetEps(1.0e-4, 1.0e-8);

   // the multipoles of dual topology have no second derivative at an exponent of one
   Setup s(fx, calc::xyz | calc::mass | calc::vmask, "\nele-singletopo\n");

   // Full lambda derivatives, as the LAMBDA-DERIV keyword requests.
   REQUIRE(use_d2lmda);
   energy(calc::v1);
   const double e1 = esum, dedl1 = dedl, demdl1 = demdl;
   std::vector<double> gx1(n), gy1(n), gz1(n);
   copyGradient(calc::grad, gx1.data(), gy1.data(), gz1.data());
   double vir1[9];
   for (int i = 0; i < 9; ++i)
      vir1[i] = vir[i];
   REQUIRE(d2emdl2 != 0);
   REQUIRE(dfdlx);
   REQUIRE(sumAbsDfdl() != 0);
   REQUIRE(sumAbsDvirdl() != 0);

   // Only the first lambda derivative, as TI, META and ABF request.
   use_d2lmda = false;
   REQUIRE(lmdaDerivVers(calc::v1, true) == calc::v7);
   energy(calc::v1);
   COMPARE_REALS(esum, e1, eps);
   COMPARE_REALS(dedl, dedl1, eps);
   COMPARE_REALS(demdl, demdl1, eps);
   std::vector<double> gx(n), gy(n), gz(n);
   copyGradient(calc::grad, gx.data(), gy.data(), gz.data());
   for (int i = 0; i < n; ++i) {
      COMPARE_REALS(gx[i], gx1[i], eps);
      COMPARE_REALS(gy[i], gy1[i], eps);
      COMPARE_REALS(gz[i], gz1[i], eps);
   }
   for (int i = 0; i < 9; ++i)
      COMPARE_REALS(vir[i], vir1[i], eps);
   REQUIRE(d2emdl2 == 0);
   REQUIRE(d2edl2 == 0);
   REQUIRE(sumAbsDfdl() == 0);
   REQUIRE(sumAbsDvirdl() == 0);

   s.session.end();
}

// Runs a soft core exponent below two under TI at lambda 0, the endpoint where
// the second lambda derivative factor v^(n-2) diverges (test_mutate_scexp).
// TI asks for dE/dL alone, so the run must stay finite. At a van der Waals
// lambda of zero the coupled terms vanish whatever the exponent, so the energy,
// gradient and virial are those of the borrowed n = 1 reference, while dE/dL,
// which carries a factor of lambda^(n-1), drops to zero.
void runScexpTiFixture(const Fixture& fx)
{
   const double eps_e = testGetEps(1.0e-3, 1.0e-4);
   const double eps_g = testGetEps(1.0e-3, 1.0e-4);
   const double eps_v = testGetEps(2.0e-3, 1.0e-3);

   // TI would start at its default first window, lambda 1.
   Setup s(fx, calc::xyz | calc::mass | calc::vmask, "\nlambda-window 0.0\n");
   REQUIRE(use_ti);
   REQUIRE_FALSE(use_d2lmda);
   REQUIRE(lambda == 0);

   energy(calc::v1);
   REQUIRE(std::isfinite(esum));
   REQUIRE(std::isfinite(dedl));
   std::vector<double> gx(n), gy(n), gz(n);
   copyGradient(calc::grad, gx.data(), gy.data(), gz.data());
   for (int i = 0; i < n; ++i)
      REQUIRE((std::isfinite(gx[i]) and std::isfinite(gy[i]) and std::isfinite(gz[i])));
   for (int i = 0; i < 9; ++i)
      REQUIRE(std::isfinite(vir[i]));

   TestReference ref(std::string(TINKER9_DIRSTR "/test/ref/mutate/") + fx.ref + ".txt");
   auto ref_g = ref.getGradient();
   auto ref_v = ref.getVirial();
   COMPARE_REALS(esum, ref.getEnergy(), eps_e);
   COMPARE_GRADIENT(ref_g, eps_g);
   COMPARE_VIR9(vir, ref_v, eps_v);

   REQUIRE(std::fabs(dedl) <= 1.0e-8);
   REQUIRE(d2edl2 == 0);
   REQUIRE(sumAbsDfdl() == 0);
   REQUIRE(sumAbsDvirdl() == 0);

   s.session.end();
}

// A soft core Pauli repulsion parameter outside its allowed range is reset to
// its default (mutate.f), n and m together if n is not above m/2, so each of
// these keys must run, lambda derivatives included (test_mutate_repsc). The
// last case turns on every HIPPO term, damped dispersion included.
struct RepscCase
{
   const char* key;
   double alpha, n, m, p;
   const char* refkey = nullptr; ///< Key that must give the same energy, if any.
};

static double repscEnergy(const char* key, const RepscCase& c)
{
   INFO(key);
   Fixture fx = {key, "hipwat", false, false, false, true};
   Setup s(fx, calc::xyz | calc::mass | calc::vmask);
   REQUIRE(use(Potent::REPULS));
   REQUIRE(use_vdlmda);
   REQUIRE(mutant::scalphar == c.alpha);
   REQUIRE(mutant::scexpr == c.n);
   REQUIRE(mutant::scexprm == c.m);
   REQUIRE(mutant::scexprp == c.p);
   REQUIRE(scalphar == c.alpha);
   REQUIRE(scexpr == c.n);
   REQUIRE(scexprm == c.m);
   REQUIRE(scexprp == c.p);

   energy(calc::v1);
   const double e = esum;
   REQUIRE(std::isfinite(e));
   REQUIRE(std::isfinite(dedl));
   REQUIRE(std::isfinite(d2edl2));
   REQUIRE(dedl != 0);
   REQUIRE(devdl == dedl);

   s.session.end();
   return e;
}

void runRepscCase(const RepscCase& c)
{
   const double e = repscEnergy(c.key, c);
   if (c.refkey) {
      const double eref = repscEnergy(c.refkey, c);
      COMPARE_REALS(e, eref, testGetEps(1.0e-5, 1.0e-8));
   }
}

// A soft core damped dispersion parameter outside its allowed range is reset
// to its default (mutate.f): a switch radius that is negative or reaches the
// dispersion cutoff, or the start of its taper with the long range correction,
// an exponent below one, a nonpositive added exponent, and with "lambda-deriv2"
// an exponent between one and two or an exponent sum below two. Each key must
// then give the energy of a key that holds the reset values (test_mutate_dspsc).
// Lambda derivatives with the long range correction run and leave the energy
// of the same key without them.
struct DspscCase
{
   const char* key;
   const char* refkey;
   double rs, n, q;
   const char* refextra = ""; ///< Added to the key of refkey.
};

static double dspscEnergy(const char* key, const DspscCase& c, bool deriv, const char* keyextra = "")
{
   INFO(key);
   Fixture fx = {key, "hipwat", false, false, false, true};
   Setup s(fx, calc::xyz | calc::mass | calc::vmask, keyextra);
   REQUIRE(use(Potent::DISP));
   REQUIRE(mutant::scrdsp == c.rs);
   REQUIRE(mutant::scexpd == c.n);
   REQUIRE(mutant::scexpdq == c.q);
   REQUIRE(scrdsp == c.rs);
   REQUIRE(scexpd == c.n);
   REQUIRE(scexpdq == c.q);

   energy(calc::v1);
   const double e = esum;
   REQUIRE(std::isfinite(e));
   if (deriv) {
      REQUIRE(use_vdlmda);
      REQUIRE(std::isfinite(dedl));
      REQUIRE(std::isfinite(d2edl2));
      REQUIRE(dedl != 0);
      REQUIRE(devdl == dedl);
   }
   s.session.end();
   return e;
}

void runDspscCase(const DspscCase& c, bool deriv)
{
   const double e = dspscEnergy(c.key, c, deriv);
   // Equal to the last bit only from the same kernel, so refextra asks for the same derivatives.
   const double eref = dspscEnergy(c.refkey, c, deriv, c.refextra);
   REQUIRE(e == eref);
}

// A soft core buffered 14-7 parameter outside its allowed range is reset to
// its default (mutate.f): a negative alpha or m, an exponent below one, a one
// minus lambda exponent below one, and with "lambda-deriv2" or OST either
// exponent between one and two, or an m between zero and one when the exponent
// is one. Each key must then give the energy of a key that holds the reset
// values (test_mutate_scexp).
struct VsoftCase
{
   const char* key;
   const char* refkey;
   double alpha, n, m, p;
};

static double vsoftEnergy(const char* key, const VsoftCase& c)
{
   INFO(key);
   Fixture fx = {key, "water2", false, false, false, true};
   Setup s(fx, calc::xyz | calc::mass | calc::vmask);
   REQUIRE(mutant::scalphav == c.alpha);
   REQUIRE(mutant::scexp == c.n);
   REQUIRE(mutant::scexpm == c.m);
   REQUIRE(mutant::scexpp == c.p);
   REQUIRE(scalphav == c.alpha);
   REQUIRE(scexp == c.n);
   REQUIRE(scexpm == c.m);
   REQUIRE(scexpp == c.p);

   energy(calc::v1);
   const double e = esum;
   REQUIRE(std::isfinite(e));
   if (use_vdlmda) {
      REQUIRE(std::isfinite(dedl));
      REQUIRE(std::isfinite(d2edl2));
   }
   s.session.end();
   return e;
}

void runVsoftCase(const VsoftCase& c)
{
   // The induced dipoles of two runs are not bitwise equal on the GPU.
   const double e = vsoftEnergy(c.key, c);
   const double eref = vsoftEnergy(c.refkey, c);
   COMPARE_REALS(e, eref, testGetEps(1.0e-5, 1.0e-8));
}

// The Lennard-Jones and partial charge terms of the Trp-cage with lambda
// derivatives must leave the energy of the key without them, a soft core
// Lennard-Jones parameter outside its range is reset to its default, and lambda
// derivatives without a ligand change nothing (test_mutate_unsup). Without
// analysis and by neighbor list, the fused charge and Lennard-Jones kernel
// takes the energy.
static double ljchgEnergy(const char* key, double scexp0, bool analyz)
{
   INFO(key << (analyz ? "" : ", fused"));
   Fixture fx = {key, "trp_charmm", false, false, false, true, nullptr, {}, 1, "commit_11e84c69/charmm19.prm"};
   int rc = calc::xyz | calc::mass | calc::vmask;
   if (not analyz)
      rc &= ~calc::analyz;
   Setup s(fx, rc, analyz ? "" : "\nneighbor-list\n");
   if (not analyz)
      REQUIRE(echgljAvailable());
   // every key here leaves, or resets to, the default soft core (mutate.f), but
   // for the exponent of some; ljSoft reads these, so an ignored keyword cannot
   // pass for a reset one
   REQUIRE(mutant::scalphalj == 0.5);
   REQUIRE(mutant::scexplj == scexp0);
   REQUIRE(mutant::scexpljm == 0);
   REQUIRE(mutant::scexpljp == 1);

   energy(calc::v1);
   const double e = esum;
   REQUIRE(std::isfinite(e));
   s.session.end();
   return e;
}

// One multipole or polarization result of runFlatFixture.
struct FlatTerm
{
   double e;
   std::array<double, 9> v;
   std::vector<double> gx, gy, gz;
};

FlatTerm flatTerm(double e, const virial_prec* v, const grad_prec* gx, const grad_prec* gy, const grad_prec* gz)
{
   FlatTerm t;
   t.e = e;
   for (int i = 0; i < 9; ++i)
      t.v[i] = v[i];
   t.gx.resize(n);
   t.gy.resize(n);
   t.gz.resize(n);
   copyGradient(calc::grad, t.gx.data(), t.gy.data(), t.gz.data(), gx, gy, gz);
   return t;
}

void compareFlatTerm(const FlatTerm& got, const FlatTerm& ref, double eps)
{
   COMPARE_REALS(got.e, ref.e, eps * std::max(1.0, std::fabs(ref.e)));
   for (int i = 0; i < 9; ++i)
      COMPARE_REALS(got.v[i], ref.v[i], eps * std::max(1.0, std::fabs(ref.v[i])));
   for (int i = 0; i < n; ++i) {
      COMPARE_REALS(got.gx[i], ref.gx[i], eps);
      COMPARE_REALS(got.gy[i], ref.gy[i], eps);
      COMPARE_REALS(got.gz[i], ref.gz[i], eps);
   }
}

// Moves a staged ligand 1 charging leg below its 0.7 to 1.0 electrostatic
// window, where the quintic map is flat and energy() takes the plain versions
// (test_mutate_flat). The lambda derivatives must be exact zeros there, giving
// the flat maps a slope must leave the energy, gradient and virial alone, and
// moving back inside the window must restore the multipole lambda derivative.
// Analysis runs empole and epolar apart, so each is compared on its own; fused
// runs one kernel, compared through the electrostatic accumulators it adds into.
void runFlatFixture(const Fixture& fx, bool fused, const char* keyextra = "")
{
   // Grid spreading adds floats atomically, so a rebuild is not bit identical.
   const double eps = testGetEps(1.0e-4, 1.0e-6);

   int rc = calc::xyz | calc::mass | calc::vmask;
   if (fused)
      rc &= ~calc::analyz;
   Setup s(fx, rc, keyextra);

   REQUIRE(use_mainlmda);
   REQUIRE(use_edlmda);
   REQUIRE(use_pdlmda);
   REQUIRE(testElecFused() == fused);

   // Below the window the chain rule is flat and every lambda derivative is an
   // exact zero.
   lambda = 0.5;
   energy(calc::v1);
   REQUIRE_FALSE(edlmdaActive());
   REQUIRE_FALSE(pdlmdaActive());
   REQUIRE(deldlmda == 0);
   REQUIRE(dpldlmda == 0);
   REQUIRE(dedl == 0);
   REQUIRE(d2edl2 == 0);
   if (not fused) {
      REQUIRE(demdl == 0);
      REQUIRE(depdl == 0);
   }
   REQUIRE(sumAbsDfdl() == 0);
   REQUIRE(sumAbsDvirdl() == 0);

   // A slope only scales the lambda derivative channels, so it must leave the
   // energy, gradient and virial as the plain versions left them, which is what
   // lets energy() skip the lambda derivative ones on a flat map. Polarization
   // may reuse the reciprocal multipole potential and cmp the multipole call
   // just before it left, so each polarization call follows one, and the mixed
   // pairs cover maps whose windows differ.
   auto flatPair = [&](int vers, bool me, bool pe, FlatTerm& em_out, FlatTerm& ep_out) {
      deldlmda = me ? 1 : 0;
      dpldlmda = pe ? 1 : 0;
      REQUIRE(edlmdaActive() == me);
      REQUIRE(pdlmdaActive() == pe);
      zeroEGV(vers);
      // Without calc::virial nothing clears the virial, so compare zeros instead.
      const bool do_v = vers & calc::virial;
      const virial_prec zero9[9] = {0};
      if (fused) {
         if (useEmplar())
            emplar(vers);
         else
            emplarChgpen(vers);
         virial_prec v[9] = {0};
         if (do_v) {
            virialReduce(v, vir_buf_elec);
            for (int i = 0; i < 9; ++i)
               v[i] += virial_elec[i];
         }
         em_out = flatTerm(energyReduce(eng_buf_elec), v, gx_elec, gy_elec, gz_elec);
      } else {
         if (mplpot::use_chgpen) {
            empoleChgpen(vers);
            epolarChgpen(vers);
         } else {
            empole(vers);
            if (use_epdt)
               epolar_dt(vers);
            else
               epolar(vers);
         }
         em_out = flatTerm(energy_em, do_v ? virial_em : zero9, demx, demy, demz);
         ep_out = flatTerm(energy_ep, do_v ? virial_ep : zero9, depx, depy, depz);
      }
   };

   // Both the energy-gradient-virial and the energy-gradient versions, each of
   // which has a plain kernel version of its own.
   for (int vers : {calc::v1, calc::v4}) {
      CAPTURE(vers);
      FlatTerm em0, ep0, em1, ep1;
      flatPair(vers, false, false, em0, ep0);
      for (auto mp : {std::make_pair(true, true), std::make_pair(true, false), std::make_pair(false, true)}) {
         CAPTURE(mp.first, mp.second);
         flatPair(vers, mp.first, mp.second, em1, ep1);
         compareFlatTerm(em1, em0, eps);
         if (not fused) {
            compareFlatTerm(ep1, ep0, eps);
            // the slope did send each term down its lambda derivative version
            REQUIRE((demdl != 0) == mp.first);
            REQUIRE((depdl != 0) == mp.second);
         }
      }
   }
   deldlmda = 0;
   dpldlmda = 0;

   // Back inside the window the multipole lambda derivative returns.
   lambda = 0.85;
   energy(calc::v1);
   REQUIRE(edlmdaActive());
   REQUIRE(dedl != 0);
   if (not fused)
      REQUIRE(demdl != 0);

   s.session.end();
}

// Loads a fixture, with an optional keyword appended to its key file, and
// checks how the derivative keywords choose the polarization topology: the
// first derivative alone keeps single topology, while LAMBDA-DERIV2 needs the
// second derivatives and with them dual topology (test_mutate.f).
void runFlagsFixture(const Fixture& fx, const char* keyextra, bool d2, bool epdt, bool rel)
{
   Setup s(fx, calc::xyz | calc::mass | calc::vmask, keyextra);

   REQUIRE(use_dlmda);
   REQUIRE(use_d2lmda == d2);
   REQUIRE(use_epdt == epdt);
   REQUIRE((dlmda::use_prst != 0) == not epdt);
   REQUIRE(use_rel == rel);

   s.session.end();
}

// Mutates the first residues of trp-cage, whose alpha carbons carry chiral
// multipole frames, with the multipole term alone at a fixed electrostatic
// lambda (test_mutate.f:test_mutate_chiral). The shipped alpha carbon
// multipoles have no y components, so a y dipole is seeded at every chiral site
// to make the inversion visible. Mirroring the coordinates inverts every chiral
// frame; chkpole must flip poleorig along with pole, so that a later rescale of
// pole from poleorig keeps the inversion.
//
// Tinker allocates poleorig for any mutation, while tinker9 keeps it on the
// device only for a lambda derivative, so one is asked for here. A derivative
// needs a main lambda, and a main lambda needs a map; it drives van der Waals
// alone, which this fixture leaves off, so elambda stays pinned by its keyword.
void runChiralFixture(const Fixture& fx)
{
   const double eps_e = testGetEps(1.0e-3, 1.0e-8);
   const double eps_p = testGetEps(1.0e-6, 1.0e-12);

   Setup s(fx, calc::xyz | calc::mass | calc::energy, "\nlambda-deriv\nlambda 0.5\nvdw-lmda-map exp\n", false);

   // tinker9 sets n in initialize(); the Fortran side is already set up.
   std::vector<int> chiral;
   for (int i = 0; i < atoms::n; ++i) {
      if (std::strncmp(mpole::polaxe[i], "Z-then-X", 8) == 0 and mpole::yaxis[i] != 0) {
         dlmda::poleorig[mpole::maxpole * i + 2] = 0.1;
         chiral.push_back(i);
      }
   }
   REQUIRE(chiral.size() > 0);
   tinker_f_altelec();

   s.session.init();
   REQUIRE(poleorig != nullptr);
   REQUIRE_FALSE(use_emast);

   auto readY = [&](real (*arr)[MPL_TOTAL]) {
      std::vector<std::array<real, MPL_TOTAL>> buf(n);
      darray::copyout(g::q0, n, reinterpret_cast<real(*)[MPL_TOTAL]>(buf.data()), arr);
      waitFor(g::q0);
      std::vector<double> y;
      for (int i : chiral)
         y.push_back(buf[i][MPL_PME_Y]);
      return y;
   };

   energy(calc::v0);
   const double e0 = esum;
   const auto pole0 = readY(pole);
   const auto orig0 = readY(poleorig);

   // Mirror the structure, which inverts every chiral frame.
   std::vector<pos_prec> xbuf(n);
   darray::copyout(g::q0, n, xbuf.data(), xpos);
   waitFor(g::q0);
   for (auto& v : xbuf)
      v = -v;
   darray::copyin(g::q0, n, xpos, xbuf.data());
   waitFor(g::q0);
   copyPosToXyz(true);

   energy(calc::v0);
   COMPARE_REALS(esum, e0, eps_e);

   // pole and poleorig flipped together, so pole is still the scaled poleorig
   // and a rescale from poleorig reproduces it.
   const auto pole1 = readY(pole);
   const auto orig1 = readY(poleorig);
   for (size_t k = 0; k < chiral.size(); ++k) {
      const int i = chiral[k];
      const double sc = mutant::mutg[i] != 0 ? elam : 1.0;
      COMPARE_REALS(pole1[k], -pole0[k], eps_p);
      COMPARE_REALS(orig1[k], -orig0[k], eps_p);
      COMPARE_REALS(pole1[k], sc * orig1[k], eps_p);
   }

   s.session.end();
}
#endif
} // namespace

TEST_CASE("MUTATE-001_water_ye_m10", "[ff][mutate][mv][L2]") { runFixture(fx("001_water_ye_m10")); }
TEST_CASE("MUTATE-002_water_ne_m10", "[ff][mutate][mv][L2]") { runFixture(fx("002_water_ne_m10")); }
TEST_CASE("MUTATE-003_water_ye_m05", "[ff][mutate][mv][L2]") { runFixture(fx("003_water_ye_m05")); }
TEST_CASE("MUTATE-004_water_ne_m05", "[ff][mutate][mv][L2]") { runFixture(fx("004_water_ne_m05")); }
TEST_CASE("MUTATE-005_water_ye_m00", "[ff][mutate][mv][L2]") { runFixture(fx("005_water_ye_m00")); }
TEST_CASE("MUTATE-006_water_ne_m00", "[ff][mutate][mv][L2]") { runFixture(fx("006_water_ne_m00")); }
TEST_CASE("MUTATE-007_water_v10", "[ff][mutate][mv][L2]") { runFixture(fx("007_water_v10")); }
TEST_CASE("MUTATE-008_water_v05", "[ff][mutate][mv][L2]") { runFixture(fx("008_water_v05")); }
TEST_CASE("MUTATE-009_water_v00", "[ff][mutate][mv][L2]") { runFixture(fx("009_water_v00")); }
TEST_CASE("MUTATE-010_water_ye_m10", "[ff][mutate][mp][L2]") { runFixture(fx("010_water_ye_m10")); }
TEST_CASE("MUTATE-011_water_ne_m10", "[ff][mutate][mp][L2]") { runFixture(fx("011_water_ne_m10")); }
TEST_CASE("MUTATE-012_water_ye_m05", "[ff][mutate][mp][L2]") { runFixture(fx("012_water_ye_m05")); }
TEST_CASE("MUTATE-013_water_ne_m05", "[ff][mutate][mp][L2]") { runFixture(fx("013_water_ne_m05")); }
TEST_CASE("MUTATE-014_water_ye_m00", "[ff][mutate][mp][L2]") { runFixture(fx("014_water_ye_m00")); }
TEST_CASE("MUTATE-015_water_ne_m00", "[ff][mutate][mp][L2]") { runFixture(fx("015_water_ne_m00")); }
TEST_CASE("MUTATE-016_water_ye_p10", "[ff][mutate][mp][L2]") { runFixture(fx("016_water_ye_p10")); }
TEST_CASE("MUTATE-017_water_ne_p10", "[ff][mutate][mp][L2]") { runFixture(fx("017_water_ne_p10")); }
TEST_CASE("MUTATE-018_water_ye_p05", "[ff][mutate][mp][L2]") { runFixture(fx("018_water_ye_p05")); }
TEST_CASE("MUTATE-019_water_ne_p05", "[ff][mutate][mp][L2]") { runFixture(fx("019_water_ne_p05")); }
TEST_CASE("MUTATE-020_water_ye_p00", "[ff][mutate][mp][L2]") { runFixture(fx("020_water_ye_p00")); }
TEST_CASE("MUTATE-021_water_ne_p00", "[ff][mutate][mp][L2]") { runFixture(fx("021_water_ne_p00")); }
TEST_CASE("MUTATE-022_water_ye_m10p05", "[ff][mutate][mp][L2]") { runFixture(fx("022_water_ye_m10p05")); }
TEST_CASE("MUTATE-023_water_ne_m10p05", "[ff][mutate][mp][L2]") { runFixture(fx("023_water_ne_m10p05")); }
TEST_CASE("MUTATE-024_water_ye_m05p10", "[ff][mutate][mp][L2]") { runFixture(fx("024_water_ye_m05p10")); }
TEST_CASE("MUTATE-025_water_ne_m05p10", "[ff][mutate][mp][L2]") { runFixture(fx("025_water_ne_m05p10")); }
TEST_CASE("MUTATE-026_water_ye_m05p00", "[ff][mutate][mp][L2]") { runFixture(fx("026_water_ye_m05p00")); }
TEST_CASE("MUTATE-027_water_ne_m05p00", "[ff][mutate][mp][L2]") { runFixture(fx("027_water_ne_m05p00")); }
TEST_CASE("MUTATE-028_water_ye_m00p05", "[ff][mutate][mp][L2]") { runFixture(fx("028_water_ye_m00p05")); }
TEST_CASE("MUTATE-029_water_ne_m00p05", "[ff][mutate][mp][L2]") { runFixture(fx("029_water_ne_m00p05")); }

TEST_CASE("MUTATE-089_water_lmda_ast_l05", "[ff][mutate][lmda][L2]") { runFixture(fx("089_water_lmda_ast_l05")); }
TEST_CASE("MUTATE-090_water_lmda_ast_e05", "[ff][mutate][lmda][L2]") { runFixture(fx("090_water_lmda_ast_e05")); }
TEST_CASE("MUTATE-091_water_lmda_ast_l10", "[ff][mutate][lmda][L2]") { runFixture(fx("091_water_lmda_ast_l10")); }
TEST_CASE("MUTATE-092_water_lmda_ast_none", "[ff][mutate][lmda][L2]") { runFixture(fx("092_water_lmda_ast_none")); }
TEST_CASE("MUTATE-093_water_lmda_qnt_l05", "[ff][mutate][lmda][L2]") { runFixture(fx("093_water_lmda_qnt_l05")); }
TEST_CASE("MUTATE-094_water_lmda_vexp_l05", "[ff][mutate][lmda][L2]") { runFixture(fx("094_water_lmda_vexp_l05")); }
TEST_CASE("MUTATE-095_water_lmda_mp05", "[ff][mutate][lmda][L2]") { runFixture(fx("095_water_lmda_mp05")); }

// The sub-lambdas and chain factors energy() maps from each key's main lambda
// (test_mutate.f:test_mutate_lmda): a main lambda with no map keyword drives all
// three sub-lambdas, a map keyword drives only its own term, and a term with no
// map stays where its keyword or the default holds it, out of the chain rule.
TEST_CASE("MUTATE-lmda-maps", "[ff][mutate][lmda][L2]")
{
   const int rc = calc::xyz | calc::mass | calc::v0;
   // the sub-lambdas are reals, the chain factors doubles
   const double eps = testGetEps(1.0e-6, 1.0e-12);
   auto check = [&](double e, double p, double v, double de, double dp, double dv) {
      COMPARE_REALS(elam, e, eps);
      COMPARE_REALS(plam, p, eps);
      COMPARE_REALS(vlam, v, eps);
      COMPARE_REALS(deldlmda, de, 1.0e-12);
      COMPARE_REALS(dpldlmda, dp, 1.0e-12);
      COMPARE_REALS(dvldlmda, dv, 1.0e-12);
   };

   {
      Setup s(fx("089_water_lmda_ast_l05"), rc);
      energy(calc::v0);
      REQUIRE(use_mainlmda);
      REQUIRE(elmdamap.on);
      REQUIRE(plmdamap.on);
      REQUIRE(vlmdamap.on);
      check(0.5, 0.5, 0.5, 1, 1, 1);
      s.session.end();
   }
   {
      Setup s(fx("091_water_lmda_ast_l10"), rc);
      energy(calc::v0);
      check(1, 1, 1, 1, 1, 1);
      REQUIRE(scalphav == 0);
      REQUIRE(scexp == 2);
      s.session.end();
   }
   {
      Setup s(fx("093_water_lmda_qnt_l05"), rc);
      energy(calc::v0);
      REQUIRE(elmdamap.on);
      REQUIRE_FALSE(plmdamap.on);
      REQUIRE_FALSE(vlmdamap.on);
      check(0.5, 1, 1, 1.875, 0, 0);
      s.session.end();
   }
   {
      // The polarization window starts at the main lambda, on the flat side
      // of its taper.
      Setup s(fx("094_water_lmda_vexp_l05"), rc);
      energy(calc::v0);
      REQUIRE(vlmdamap.type == Lmdamap::EXP);
      check(0.31744, 0, 0.125, 3.456, 0, 0.75);
      s.session.end();
   }
   {
      Setup s(fx("095_water_lmda_mp05"), rc);
      energy(calc::v0);
      REQUIRE(elmdamap.on);
      REQUIRE(plmdamap.on);
      REQUIRE_FALSE(vlmdamap.on);
      check(0.5, 0.5, 1, 1, 1, 0);
      s.session.end();
   }
   {
      Setup s(fx("096_water_lmda_mp05_expl"), rc);
      energy(calc::v0);
      COMPARE_REALS(vlam, 1, eps);
      s.session.end();
   }
}
TEST_CASE("MUTATE-096_water_lmda_mp05_expl", "[ff][mutate][lmda][L2]") { runFixture(fx("096_water_lmda_mp05_expl")); }
TEST_CASE("MUTATE-097_water_lmda_e_l06", "[ff][mutate][lmdadrv][L2]") { runFixture(fx("097_water_lmda_e_l06")); }
TEST_CASE("MUTATE-099_water_lmda_v_l06", "[ff][mutate][lmdadrv][L2]") { runFixture(fx("099_water_lmda_v_l06")); }
TEST_CASE("MUTATE-101_water_lmda_ev_l06", "[ff][mutate][lmdadrv][L2]") { runFixture(fx("101_water_lmda_ev_l06")); }

// An annihilated ligand sitting exactly on other atoms, or 1.0e-6 Ang off them
// (test_mutate.f: test_mutate_overlap). Every pair that touches the ligand has
// to be skipped rather than evaluated as 0 * (1/r^n).
TEST_CASE("MUTATE-180_wat2ovl_m00v00", "[ff][mutate][overlap][L2]") { runFixture(fx("180_wat2ovl_m00v00")); }
TEST_CASE("MUTATE-182_wat2near_m00v00", "[ff][mutate][overlap][L2]") { runFixture(fx("182_wat2near_m00v00")); }
// The same ghost under HIPPO and AMOEBA+, whose charge penetration, field,
// preconditioner and charge transfer pairs skip a dead group too.
TEST_CASE("MUTATE-236_wat2ovl_hip_m00p00", "[ff][mutate][overlap][hippo][L2]") { runFixture(fx("236_wat2ovl_hip_m00p00")); }
TEST_CASE("MUTATE-238_water2ovl_ap_m00p00", "[ff][mutate][overlap][aplus][L2]") { runFixture(fx("238_water2ovl_ap_m00p00")); }

// A single AMOEBA+ water hydrogen whose charge flux bond reaches into the
// environment (test_mutate.f: test_mutate_cflux). Only its own flux change is
// scaled, so the net charge, and with it the Ewald background term, follows the
// geometry.
TEST_CASE("MUTATE-209_apgas_cross_ewald_nold_l04", "[ff][mutate][cflux][L2]") { runFixture(fx("209_apgas_cross_ewald_nold_l04")); }
// HIPPO water at different electrostatic and polarization lambdas with no
// lambda derivative (test_mutate.f: test_mutate_cpol): polarization rescales
// the multipoles, charge penetration and flux scale to the polarization lambda.
TEST_CASE("MUTATE-212_hipwat_pol_split_nold_l04", "[ff][mutate][cflux][L2]") { runFixture(fx("212_hipwat_pol_split_nold_l04")); }
// The same with charge transfer, which follows the polarization lambda.
TEST_CASE("MUTATE-213_hipwat_pol_ct_split_nold_l04", "[ff][mutate][cflux][ct][L2]") { runFixture(fx("213_hipwat_pol_ct_split_nold_l04")); }

// Charge transfer takes the scale of each group pair (test_mutate.f:
// test_mutate_ctrel): annihilating the ethanol, the methanol or both of an
// AMOEBA+ alcohol tetramer, whose environment keeps its own charge transfer.
TEST_CASE("MUTATE-224_aptetra_ct_abs2_l00", "[ff][mutate][ct][L2]") { runFixture(fx("224_aptetra_ct_abs2_l00")); }
TEST_CASE("MUTATE-226_aptetra_ct_abs1_l00", "[ff][mutate][ct][L2]") { runFixture(fx("226_aptetra_ct_abs1_l00")); }
TEST_CASE("MUTATE-228_aptetra_ct_abs12_l00", "[ff][mutate][ct][L2]") { runFixture(fx("228_aptetra_ct_abs12_l00")); }

namespace {
// The charge transfer energy of a fixture, at its own polarization lambda or,
// when \c plmda is given, at that one. \c used takes the one it ran at.
double ctEnergy(const char* name, double plmda = -1, double* used = nullptr)
{
   Setup s(fx(name), calc::xyz | calc::mass | calc::vmask);
   if (plmda >= 0)
      plam = plmda;
   energy(calc::v0);
   if (plmda >= 0)
      REQUIRE(plam == plmda);
   if (used)
      *used = plam;
   double e = energy_ect;
   s.session.end();
   return e;
}
}

// The whole AMOEBA+ water and ethanol dimer is the ligand, so every pair lies
// within it, and at half the polarization lambda single topology gives a quarter
// of the coupled charge transfer energy (test_mutate.f: test_mutate_ctscale).
TEST_CASE("MUTATE-215-216-ctscale", "[ff][mutate][ct][L2]")
{
   const double e1 = ctEnergy("215_apgas_ct_all_st_p10");
   const double e05 = ctEnergy("216_apgas_ct_all_st_p05");
   REQUIRE(e1 != 0);
   REQUIRE(std::fabs(e05 - 0.25 * e1) < testGetEps(1.0e-5, 1.0e-10));
}
// An uncharged ghost on a water without lambda derivatives, which OpenACC runs
// too: its soft core Lennard-Jones and the count of its charge, taken to zero.
TEST_CASE("MUTATE-279_tip3ovl_amber_m00v05", "[ff][mutate][overlap][charge][lj][L2]") { runFixture(fx("279_tip3ovl_amber_m00v05")); }

#if TINKER_GPULANG_CUDA
TEST_CASE("MUTATE-030_water_ast_ye_m10", "[ff][mutate][ast][L2]") { runFixture(fx("030_water_ast_ye_m10")); }
TEST_CASE("MUTATE-031_water_ast_ne_m10", "[ff][mutate][ast][L2]") { runFixture(fx("031_water_ast_ne_m10")); }
TEST_CASE("MUTATE-032_water_ast_ye_m05", "[ff][mutate][ast][L2]") { runFixture(fx("032_water_ast_ye_m05")); }
TEST_CASE("MUTATE-033_water_ast_ne_m05", "[ff][mutate][ast][L2]") { runFixture(fx("033_water_ast_ne_m05")); }
TEST_CASE("MUTATE-034_water_ast_ye_m00", "[ff][mutate][ast][L2]") { runFixture(fx("034_water_ast_ye_m00")); }
TEST_CASE("MUTATE-035_water_ast_ne_m00", "[ff][mutate][ast][L2]") { runFixture(fx("035_water_ast_ne_m00")); }
TEST_CASE("MUTATE-036_water_ast_v10", "[ff][mutate][ast][L2]") { runFixture(fx("036_water_ast_v10")); }
TEST_CASE("MUTATE-037_water_ast_v05", "[ff][mutate][ast][L2]") { runFixture(fx("037_water_ast_v05")); }
TEST_CASE("MUTATE-038_water_ast_v00", "[ff][mutate][ast][L2]") { runFixture(fx("038_water_ast_v00")); }
TEST_CASE("MUTATE-039_water_ast_ye_mp05", "[ff][mutate][ast][L2]") { runNoEmplarFixture(fx("039_water_ast_ye_mp05")); }
TEST_CASE("MUTATE-040_water_ast_ne_mp05", "[ff][mutate][ast][L2]") { runFixture(fx("040_water_ast_ne_mp05")); }
TEST_CASE("MUTATE-041_water_adt_ye_p10", "[ff][mutate][adt][L2]") { runFixture(fx("041_water_adt_ye_p10")); }
TEST_CASE("MUTATE-042_water_adt_ne_p10", "[ff][mutate][adt][L2]") { runFixture(fx("042_water_adt_ne_p10")); }
TEST_CASE("MUTATE-043_water_adt_ye_p05", "[ff][mutate][adt][L2]") { runFixture(fx("043_water_adt_ye_p05")); }
TEST_CASE("MUTATE-044_water_adt_ne_p05", "[ff][mutate][adt][L2]") { runFixture(fx("044_water_adt_ne_p05")); }
TEST_CASE("MUTATE-045_water_adt_ye_p00", "[ff][mutate][adt][L2]") { runFixture(fx("045_water_adt_ye_p00")); }
TEST_CASE("MUTATE-046_water_adt_ne_p00", "[ff][mutate][adt][L2]") { runFixture(fx("046_water_adt_ne_p00")); }
TEST_CASE("MUTATE-047_water_adt_ye_mp05", "[ff][mutate][adt][L2]") { runFixture(fx("047_water_adt_ye_mp05")); }
TEST_CASE("MUTATE-048_water_adt_ne_mp05", "[ff][mutate][adt][L2]") { runFixture(fx("048_water_adt_ne_mp05")); }
TEST_CASE("MUTATE-049_water_qnt_ast_l10", "[ff][mutate][qnt][L2]") { runFixture(fx("049_water_qnt_ast_l10")); }
TEST_CASE("MUTATE-050_water_qnt_ast_l05", "[ff][mutate][qnt][L2]") { runFixture(fx("050_water_qnt_ast_l05")); }
TEST_CASE("MUTATE-051_water_qnt_ast_l00", "[ff][mutate][qnt][L2]") { runFixture(fx("051_water_qnt_ast_l00")); }
TEST_CASE("MUTATE-052_water_qnt_adt_l10", "[ff][mutate][qnt][L2]") { runFixture(fx("052_water_qnt_adt_l10")); }
TEST_CASE("MUTATE-053_water_qnt_adt_l05", "[ff][mutate][qnt][L2]") { runFixture(fx("053_water_qnt_adt_l05")); }
TEST_CASE("MUTATE-054_water_qnt_adt_l00", "[ff][mutate][qnt][L2]") { runFixture(fx("054_water_qnt_adt_l00")); }
TEST_CASE("MUTATE-055_water_exp_ast_l10", "[ff][mutate][exp][L2]") { runFixture(fx("055_water_exp_ast_l10")); }
TEST_CASE("MUTATE-056_water_exp_ast_l05", "[ff][mutate][exp][L2]") { runFixture(fx("056_water_exp_ast_l05")); }
TEST_CASE("MUTATE-057_water_exp_ast_l00", "[ff][mutate][exp][L2]") { runFixture(fx("057_water_exp_ast_l00")); }
TEST_CASE("MUTATE-058_water_exp_adt_l10", "[ff][mutate][exp][L2]") { runFixture(fx("058_water_exp_adt_l10")); }
TEST_CASE("MUTATE-059_water_exp_adt_l05", "[ff][mutate][exp][L2]") { runFixture(fx("059_water_exp_adt_l05")); }
TEST_CASE("MUTATE-060_water_exp_adt_l00", "[ff][mutate][exp][L2]") { runFixture(fx("060_water_exp_adt_l00")); }
TEST_CASE("MUTATE-061_water_inv_ast_l10", "[ff][mutate][inv][L2]") { runFixture(fx("061_water_inv_ast_l10")); }
TEST_CASE("MUTATE-062_water_inv_ast_l05", "[ff][mutate][inv][L2]") { runFixture(fx("062_water_inv_ast_l05")); }
TEST_CASE("MUTATE-063_water_inv_ast_l00", "[ff][mutate][inv][L2]") { runFixture(fx("063_water_inv_ast_l00")); }
TEST_CASE("MUTATE-064_water_inv_adt_l10", "[ff][mutate][inv][L2]") { runFixture(fx("064_water_inv_adt_l10")); }
TEST_CASE("MUTATE-065_water_inv_adt_l05", "[ff][mutate][inv][L2]") { runFixture(fx("065_water_inv_adt_l05")); }
TEST_CASE("MUTATE-066_water_inv_adt_l00", "[ff][mutate][inv][L2]") { runFixture(fx("066_water_inv_adt_l00")); }
TEST_CASE("MUTATE-067_water_exf_ast_m10", "[ff][mutate][exf][L2]") { runFixture(fx("067_water_exf_ast_m10")); }
TEST_CASE("MUTATE-068_water_exf_ast_m05", "[ff][mutate][exf][L2]") { runFixture(fx("068_water_exf_ast_m05")); }
TEST_CASE("MUTATE-069_water_exf_ast_m00", "[ff][mutate][exf][L2]") { runFixture(fx("069_water_exf_ast_m00")); }
TEST_CASE("MUTATE-070_water_exf_adt_p10", "[ff][mutate][exf][L2]") { runFixture(fx("070_water_exf_adt_p10")); }
TEST_CASE("MUTATE-071_water_exf_adt_p05", "[ff][mutate][exf][L2]") { runFixture(fx("071_water_exf_adt_p05")); }
TEST_CASE("MUTATE-072_water_exf_adt_p00", "[ff][mutate][exf][L2]") { runFixture(fx("072_water_exf_adt_p00")); }
TEST_CASE("MUTATE-073_water_exf_adt_mp05", "[ff][mutate][exf][L2]") { runFixture(fx("073_water_exf_adt_mp05")); }
TEST_CASE("MUTATE-074_water_adt_ye_l10", "[ff][mutate][adt][L2]") { runFixture(fx("074_water_adt_ye_l10")); }
TEST_CASE("MUTATE-075_water_adt_ne_l10", "[ff][mutate][adt][L2]") { runFixture(fx("075_water_adt_ne_l10")); }
TEST_CASE("MUTATE-076_water_adt_ye_l05", "[ff][mutate][adt][L2]") { runFixture(fx("076_water_adt_ye_l05")); }
TEST_CASE("MUTATE-077_water_adt_ne_l05", "[ff][mutate][adt][L2]") { runFixture(fx("077_water_adt_ne_l05")); }
TEST_CASE("MUTATE-078_water_adt_ye_l00", "[ff][mutate][adt][L2]") { runFixture(fx("078_water_adt_ye_l00")); }
TEST_CASE("MUTATE-079_water_adt_ne_l00", "[ff][mutate][adt][L2]") { runFixture(fx("079_water_adt_ne_l00")); }
TEST_CASE("MUTATE-080_water_qnt_adt_l10", "[ff][mutate][legskip][L2]") { runLegSkipFixture(fx("080_water_qnt_adt_l10"), false, true); }
TEST_CASE("MUTATE-081_water_qnt_adt_l00", "[ff][mutate][legskip][L2]") { runLegSkipFixture(fx("081_water_qnt_adt_l00"), true, false); }
TEST_CASE("MUTATE-082_water_rels_ye_l100", "[ff][mutate][rels][L2]") { runFixture(fx("082_water_rels_ye_l100")); }
TEST_CASE("MUTATE-083_water_rels_ye_l085", "[ff][mutate][rels][L2]") { runFixture(fx("083_water_rels_ye_l085")); }
TEST_CASE("MUTATE-084_water_rels_ye_l070", "[ff][mutate][rels][L2]") { runFixture(fx("084_water_rels_ye_l070")); }
TEST_CASE("MUTATE-085_water_rels_ye_l050", "[ff][mutate][rels][L2]") { runFixture(fx("085_water_rels_ye_l050")); }
TEST_CASE("MUTATE-086_water_rels_ye_l030", "[ff][mutate][rels][L2]") { runFixture(fx("086_water_rels_ye_l030")); }
TEST_CASE("MUTATE-087_water_rels_ye_l015", "[ff][mutate][rels][L2]") { runFixture(fx("087_water_rels_ye_l015")); }
TEST_CASE("MUTATE-088_water_rels_ye_l000", "[ff][mutate][rels][L2]") { runFixture(fx("088_water_rels_ye_l000")); }
TEST_CASE("MUTATE-098_water_lmda_p_l06", "[ff][mutate][lmdadrv][L2]") { runFixture(fx("098_water_lmda_p_l06")); }
TEST_CASE("MUTATE-100_water_lmda_ep_l06", "[ff][mutate][lmdadrv][L2]") { runFixture(fx("100_water_lmda_ep_l06")); }
TEST_CASE("MUTATE-102_water_lmda_pv_l06", "[ff][mutate][lmdadrv][L2]") { runFixture(fx("102_water_lmda_pv_l06")); }
TEST_CASE("MUTATE-103_water_lmda_epv_l06", "[ff][mutate][lmdadrv][L2]") { runFixture(fx("103_water_lmda_epv_l06")); }
TEST_CASE("MUTATE-104_water_dlmda_e_l06", "[ff][mutate][lmdadrv][L2]") { runFixture(fx("104_water_dlmda_e_l06")); }
TEST_CASE("MUTATE-105_water_dlmda_p_l06", "[ff][mutate][lmdadrv][L2]") { runFixture(fx("105_water_dlmda_p_l06")); }
TEST_CASE("MUTATE-106_water_dlmda_v_l06", "[ff][mutate][lmdadrv][L2]") { runFixture(fx("106_water_dlmda_v_l06")); }
TEST_CASE("MUTATE-107_water_dlmda_ep_l06", "[ff][mutate][lmdadrv][L2]") { runFixture(fx("107_water_dlmda_ep_l06")); }
TEST_CASE("MUTATE-108_water_dlmda_ev_l06", "[ff][mutate][lmdadrv][L2]") { runFixture(fx("108_water_dlmda_ev_l06")); }
TEST_CASE("MUTATE-109_water_dlmda_pv_l06", "[ff][mutate][lmdadrv][L2]") { runFixture(fx("109_water_dlmda_pv_l06")); }
TEST_CASE("MUTATE-110_water_dlmda_epv_l06", "[ff][mutate][lmdadrv][L2]") { runFixture(fx("110_water_dlmda_epv_l06")); }
TEST_CASE("MUTATE-111_water_rels_ye_vdwm_l030", "[ff][mutate][rels][L2]") { runFixture(fx("111_water_rels_ye_vdwm_l030")); }
TEST_CASE("MUTATE-112_water_rels_ye_lig1_l070", "[ff][mutate][rels][L2]") { runFixture(fx("112_water_rels_ye_lig1_l070")); }
TEST_CASE("MUTATE-113_water_lmda_ast_epin_l05", "[ff][mutate][pin][L2]") { runFixture(fx("113_water_lmda_ast_epin_l05")); }
TEST_CASE("MUTATE-114_water_lmda_ast_vpin_l05", "[ff][mutate][pin][L2]") { runFixture(fx("114_water_lmda_ast_vpin_l05")); }
TEST_CASE("MUTATE-115_water_lmda_adt_vpin_l06", "[ff][mutate][pin][L2]") { runFixture(fx("115_water_lmda_adt_vpin_l06")); }
TEST_CASE("MUTATE-116_water_rels_ye_vdwm_exp_l050", "[ff][mutate][rels][L2]") { runFixture(fx("116_water_rels_ye_vdwm_exp_l050")); }
TEST_CASE("MUTATE-117_water_rels_ye_lig2_exp_l030", "[ff][mutate][rels][L2]") { runFixture(fx("117_water_rels_ye_lig2_exp_l030")); }
TEST_CASE("MUTATE-118_water_rels_ye_lig1_inv_l070", "[ff][mutate][rels][L2]") { runFixture(fx("118_water_rels_ye_lig1_inv_l070")); }
TEST_CASE("MUTATE-119_water_rels_ye_vdwm_vx3_l050", "[ff][mutate][rels][L2]") { runFixture(fx("119_water_rels_ye_vdwm_vx3_l050")); }
TEST_CASE("MUTATE-120_water_rels_ye_lig1_ex3_l085", "[ff][mutate][rels][L2]") { runFixture(fx("120_water_rels_ye_lig1_ex3_l085")); }
TEST_CASE("MUTATE-121_water_rels_ye_lig2_ix2_l015", "[ff][mutate][rels][L2]") { runFixture(fx("121_water_rels_ye_lig2_ix2_l015")); }
TEST_CASE("MUTATE-122_water_ast_v05_annihilate", "[ff][mutate][ast][L2]") { runFixture(fx("122_water_ast_v05_annihilate")); }
TEST_CASE("MUTATE-123_water_exf_adt_l10", "[ff][mutate][exf][L2]") { runFixture(fx("123_water_exf_adt_l10")); }
TEST_CASE("MUTATE-124_water_exf_adt_l05", "[ff][mutate][exf][L2]") { runFixture(fx("124_water_exf_adt_l05")); }
TEST_CASE("MUTATE-125_water_exf_adt_l00", "[ff][mutate][exf][L2]") { runFixture(fx("125_water_exf_adt_l00")); }
TEST_CASE("MUTATE-126_water_ast_ye_l10", "[ff][mutate][ast][astpol][emplar][L2]") { runEmplarAstFixture(fx("126_water_ast_ye_l10")); }
TEST_CASE("MUTATE-127_water_ast_ne_l10", "[ff][mutate][ast][astpol][emplar][L2]") { runEmplarAstFixture(fx("127_water_ast_ne_l10")); }
TEST_CASE("MUTATE-128_water_ast_ye_l05", "[ff][mutate][ast][astpol][emplar][L2]") { runEmplarAstFixture(fx("128_water_ast_ye_l05")); }
TEST_CASE("MUTATE-129_water_ast_ne_l05", "[ff][mutate][ast][astpol][emplar][L2]") { runEmplarAstFixture(fx("129_water_ast_ne_l05")); }
TEST_CASE("MUTATE-130_water_ast_ye_l00", "[ff][mutate][ast][astpol][emplar][L2]") { runEmplarAstFixture(fx("130_water_ast_ye_l00")); }
TEST_CASE("MUTATE-131_water_ast_ne_l00", "[ff][mutate][ast][astpol][emplar][L2]") { runEmplarAstFixture(fx("131_water_ast_ne_l00")); }
TEST_CASE("MUTATE-132_water_exf_ast_l10", "[ff][mutate][exf][ast][astpol][emplar][L2]") { runEmplarAstFixture(fx("132_water_exf_ast_l10")); }
TEST_CASE("MUTATE-133_water_exf_ast_l05", "[ff][mutate][exf][ast][astpol][emplar][L2]") { runEmplarAstFixture(fx("133_water_exf_ast_l05")); }
TEST_CASE("MUTATE-134_water_exf_ast_l00", "[ff][mutate][exf][ast][astpol][emplar][L2]") { runEmplarAstFixture(fx("134_water_exf_ast_l00")); }
TEST_CASE("MUTATE-135_water_apm_ast_vpin_l05", "[ff][mutate][apm][pin][L2]") { runFixture(fx("135_water_apm_ast_vpin_l05")); }
TEST_CASE("MUTATE-136_water_apm_ast_epin_l00", "[ff][mutate][apm][pin][L2]") { runFixture(fx("136_water_apm_ast_epin_l00")); }
TEST_CASE("MUTATE-137_water_apm_ast_epin_l05", "[ff][mutate][apm][pin][L2]") { runFixture(fx("137_water_apm_ast_epin_l05")); }
TEST_CASE("MUTATE-138_water_apm_ast_epin_l10", "[ff][mutate][apm][pin][L2]") { runFixture(fx("138_water_apm_ast_epin_l10")); }
TEST_CASE("MUTATE-139_water_vsoft_l10", "[ff][mutate][vsoft][L2]") { runFixture(fx("139_water_vsoft_l10")); }
TEST_CASE("MUTATE-140_water_vsoft_l05", "[ff][mutate][vsoft][L2]") { runFixture(fx("140_water_vsoft_l05")); }
TEST_CASE("MUTATE-141_water_vsoft_l00", "[ff][mutate][vsoft][L2]") { runFixture(fx("141_water_vsoft_l00")); }
TEST_CASE("MUTATE-142_water_rels_st_l085", "[ff][mutate][rels][astpol][emplar][L2]") { runEmplarAstFixture(fx("142_water_rels_st_l085")); }
TEST_CASE("MUTATE-143_water_rels_st_lig2_exp_l030", "[ff][mutate][rels][astpol][emplar][L2]") { runEmplarAstFixture(fx("143_water_rels_st_lig2_exp_l030")); }
TEST_CASE("MUTATE-144_water_rels_nolmda", "[ff][mutate][rels][L2]") { runFixture(fx("144_water_rels_nolmda")); }
TEST_CASE("MUTATE-145_trpcage_chiral_m05", "[ff][mutate][chiral][L2]") { runChiralFixture(fx("145_trpcage_chiral_m05")); }
TEST_CASE("MUTATE-146_g3_ast_ye_l10", "[ff][mutate][g3][L2]") { runFixture(fx("146_g3_ast_ye_l10")); }
TEST_CASE("MUTATE-147_g3_ast_ye_l05", "[ff][mutate][g3][L2]") { runFixture(fx("147_g3_ast_ye_l05")); }
TEST_CASE("MUTATE-148_g3_ast_annih_l05", "[ff][mutate][g3][L2]") { runFixture(fx("148_g3_ast_annih_l05")); }
TEST_CASE("MUTATE-149_g3_ast_nobox_l05", "[ff][mutate][g3][L2]") { runFixture(fx("149_g3_ast_nobox_l05")); }
TEST_CASE("MUTATE-150_water_ast_vcorr_annih_l05", "[ff][mutate][hal][L2]") { runFixture(fx("150_water_ast_vcorr_annih_l05")); }
TEST_CASE("MUTATE-151_water_ast_mono_l05", "[ff][mutate][hal][L2]") { runFixture(fx("151_water_ast_mono_l05")); }
TEST_CASE("MUTATE-152_water_ast_tric_l05", "[ff][mutate][hal][L2]") { runFixture(fx("152_water_ast_tric_l05")); }
TEST_CASE("MUTATE-153_water_rels_ye_vdwm_lig2t_l040", "[ff][mutate][hal][L2]") { runFixture(fx("153_water_rels_ye_vdwm_lig2t_l040")); }
TEST_CASE("MUTATE-154_water_ast_ne_mcut_l05", "[ff][mutate][mpole4][L2]") { runFixture(fx("154_water_ast_ne_mcut_l05")); }
TEST_CASE("MUTATE-155_g3_rels_lig1_l085", "[ff][mutate][mpole4][L2]") { runFixture(fx("155_g3_rels_lig1_l085")); }
TEST_CASE("MUTATE-156_g3_rels_lig2_l015", "[ff][mutate][mpole4][L2]") { runFixture(fx("156_g3_rels_lig2_l015")); }
TEST_CASE("MUTATE-157_water_rels_ne_lig2_l015", "[ff][mutate][mpole4][L2]") { runFixture(fx("157_water_rels_ne_lig2_l015")); }
TEST_CASE("MUTATE-158_frames_ast_ye_l05", "[ff][mutate][frames][L2]") { runFixture(fx("158_frames_ast_ye_l05")); }
TEST_CASE("MUTATE-159_frames_ast_nobox_l05", "[ff][mutate][frames][L2]") { runFixture(fx("159_frames_ast_nobox_l05")); }
TEST_CASE("MUTATE-160_chig_ast_nobox_l05", "[ff][mutate][mirror][L2]") { runFixture(fx("160_chig_ast_nobox_l05")); }
TEST_CASE("MUTATE-161_chigm_ast_nobox_l05", "[ff][mutate][mirror][L2]") { runFixture(fx("161_chigm_ast_nobox_l05")); }
TEST_CASE("MUTATE-162_chig_ast_ye_l05", "[ff][mutate][mirror][L2]") { runFixture(fx("162_chig_ast_ye_l05")); }
TEST_CASE("MUTATE-163_chigm_ast_ye_l05", "[ff][mutate][mirror][L2]") { runFixture(fx("163_chigm_ast_ye_l05")); }
TEST_CASE("MUTATE-164_water_ast_ne_mcut_d1_l05", "[ff][mutate][polst][astpol][emplar][L2]") { runEmplarAstFixture(fx("164_water_ast_ne_mcut_d1_l05")); }
TEST_CASE("MUTATE-165_g3_ast_d1_l05", "[ff][mutate][polst][astpol][emplar][L2]") { runEmplarAstFixture(fx("165_g3_ast_d1_l05")); }
TEST_CASE("MUTATE-166_g3_ast_d1_l00", "[ff][mutate][polst][astpol][emplar][L2]") { runEmplarAstFixture(fx("166_g3_ast_d1_l00")); }
TEST_CASE("MUTATE-167_g3_rels_lig1_d1_l085", "[ff][mutate][polst][astpol][emplar][L2]") { runEmplarAstFixture(fx("167_g3_rels_lig1_d1_l085")); }
TEST_CASE("MUTATE-168_g3_rels_lig2_d1_l015", "[ff][mutate][polst][astpol][emplar][L2]") { runEmplarAstFixture(fx("168_g3_rels_lig2_d1_l015")); }
TEST_CASE("MUTATE-169_water_adt_d1_x2_l06", "[ff][mutate][deriv1][L2]") { runFixture(fx("169_water_adt_d1_x2_l06")); }
TEST_CASE("MUTATE-170_water_ast_vcorr_annih_d1_l05", "[ff][mutate][deriv1][L2]") { runFixture(fx("170_water_ast_vcorr_annih_d1_l05")); }
TEST_CASE("MUTATE-171_water_rels_ye_vdwm_d1_l040", "[ff][mutate][deriv1][L2]") { runFixture(fx("171_water_rels_ye_vdwm_d1_l040")); }
TEST_CASE("MUTATE-172_water_vsoft_n1_d1_l00", "[ff][mutate][deriv1][L2]") { runFixture(fx("172_water_vsoft_n1_d1_l00")); }
TEST_CASE("MUTATE-173_water_vsoft_n1_d1_l005", "[ff][mutate][deriv1][L2]") { runFixture(fx("173_water_vsoft_n1_d1_l005")); }
TEST_CASE("MUTATE-174_water_rels_vdwm_n1_d1_l10", "[ff][mutate][deriv1][L2]") { runFixture(fx("174_water_rels_vdwm_n1_d1_l10")); }
TEST_CASE("MUTATE-175_water_vsoft_n15_ti_l00", "[ff][mutate][scexp][L2]") { runScexpTiFixture(fx("175_water_vsoft_n15_ti_l00")); }
TEST_CASE("MUTATE-176_water_rels_st_ne_l085", "[ff][mutate][noewald][astpol][emplar][L2]") { runEmplarAstFixture(fx("176_water_rels_st_ne_l085")); }
TEST_CASE("MUTATE-177_water_rels_ne_l085", "[ff][mutate][noewald][L2]") { runFixture(fx("177_water_rels_ne_l085")); }
TEST_CASE("MUTATE-178_water_adt_d1_ne_l06", "[ff][mutate][noewald][L2]") { runFixture(fx("178_water_adt_d1_ne_l06")); }
TEST_CASE("MUTATE-179_ionwat_ast_l05", "[ff][mutate][ion][astpol][emplar][L2]") { runEmplarAstFixture(fx("179_ionwat_ast_l05")); }
TEST_CASE("MUTATE-181_wat2ovl_m00_d1_l00", "[ff][mutate][overlap][L2]") { runFixture(fx("181_wat2ovl_m00_d1_l00")); }
TEST_CASE("MUTATE-183_wat2near_m00_d1_l00", "[ff][mutate][overlap][L2]") { runFixture(fx("183_wat2near_m00_d1_l00")); }
TEST_CASE("MUTATE-184_wat2ovl_ye_m00_d1_l00", "[ff][mutate][overlap][L2]") { runFixture(fx("184_wat2ovl_ye_m00_d1_l00")); }
TEST_CASE("MUTATE-185_water2ovl_rels_ye_lig1_ex3_l085", "[ff][mutate][overlap][rels][L2]") { runFixture(fx("185_water2ovl_rels_ye_lig1_ex3_l085")); }
TEST_CASE("MUTATE-186_water2ovl_rels_ne_lig2_l015", "[ff][mutate][overlap][rels][noewald][L2]") { runFixture(fx("186_water2ovl_rels_ne_lig2_l015")); }
TEST_CASE("MUTATE-187_water2ovl_rels_ye_vdwm_exp_l050", "[ff][mutate][overlap][rels][L2]") { runFixture(fx("187_water2ovl_rels_ye_vdwm_exp_l050")); }
TEST_CASE("MUTATE-188_water2near_rels_ye_vdwm_exp_l050", "[ff][mutate][overlap][rels][L2]") { runFixture(fx("188_water2near_rels_ye_vdwm_exp_l050")); }
TEST_CASE("MUTATE-237_wat2ovl_hip_m00_d2_l00", "[ff][mutate][overlap][hippo][L2]") { runFixture(fx("237_wat2ovl_hip_m00_d2_l00")); }
TEST_CASE("MUTATE-239_water2ovl_hip_rels_lig1_ex3_l085", "[ff][mutate][overlap][rels][hippo][L2]") { runFixture(fx("239_water2ovl_hip_rels_lig1_ex3_l085")); }

// The fused kernel takes the explicit lambda derivative of the polarization from
// the potential of the induced dipoles, analysis from the field of the ligand
// (epolarAstDeriv), and both have to be the slope of the energy, which both
// take from the same dot product. At zero the fused kernel takes the field too.
TEST_CASE("MUTATE-polar-ast-fused", "[ff][mutate][ast][astpol][emplar][L3]")
{
   struct Case
   {
      const char* name;
      std::vector<double> at;
      std::string extra;
   };
   const std::string tight = "\npolar-eps 0.0000001\n";
   const std::vector<Case> cases = {
      // one-sided differences do at the ends, where the energy is a polynomial
      {"128_water_ast_ye_l05", {0, 1.0e-4, 0.01, 0.3, 0.7, 0.99, 1}, tight},
      {"129_water_ast_ne_l05", {0, 0.01, 0.5, 1}, tight},
      {"133_water_exf_ast_l05", {0, 0.01, 0.5, 1}, tight},
      {"128_water_ast_ye_l05", {0.4, 0.8}, tight + "ele-lmda-map qnt\npol-lmda-map qnt\n"},
   };
   for (const Case& c : cases) {
      INFO(c.name << c.extra);
      std::vector<double> ref;
      {
         Setup s(fx(c.name), calc::xyz | calc::mass | calc::vmask, c.extra.c_str());
         REQUIRE_FALSE(testElecFused());
         for (double x : c.at) {
            lambda = x;
            energy(calc::v1);
            ref.push_back(demdl + depdl);
         }
         s.session.end();
      }
      Setup s(fx(c.name), calc::xyz | calc::mass | (calc::vmask & ~calc::analyz), c.extra.c_str());
      REQUIRE(testElecFused());
      auto elec = [](double x) {
         lambda = x;
         energy(calc::v0);
         return energyReduce(eng_buf_elec);
      };
      // the van der Waals slope is in the shared buffer as well
      auto slope = [](double x, int vers) {
         lambda = x;
         energy(vers);
         const double total = dedl;
         zeroEGV(vers);
         evdw(vers);
         return total - energyReduce(dedl_buf);
      };
      for (size_t k = 0; k < c.at.size(); ++k) {
         const double x = c.at[k];
         INFO("lambda " << x);
         const double eps = testGetEps(1.0e-3, 1.0e-6) * std::max(1.0, std::fabs(ref[k]) * 1.0e-2);
         const double d1 = slope(x, calc::v1), d4 = slope(x, calc::v4);
         COMPARE_REALS(d1, ref[k], eps);
         COMPARE_REALS(d4, ref[k], eps);
         const double h = 1.0e-2;
         const double xc = std::min(std::max(x, h), 1 - h);
         // a parabola through three points
         const double em = elec(xc - h), e0 = elec(xc), ep = elec(xc + h);
         const double fd = (ep - em) / (2 * h) + (x - xc) * (ep - 2 * e0 + em) / (h * h);
         COMPARE_REALS(d1, fd, 3.0e-2 * std::max(1.0, std::fabs(fd)));
      }
      s.session.end();
   }
}
// HIPPO Pauli repulsion on the staged relative legs, where ligand 2 couples as
// one minus the van der Waals lambda and the two ligands never interact, on two
// ligands apart and at the same site (test_mutate.f:test_mutate_reprel).
TEST_CASE("MUTATE-240_water2_hip_rep_rels_vdwm_l040", "[ff][mutate][rels][hippo][repel][L2]") { runFixture(fx("240_water2_hip_rep_rels_vdwm_l040")); }
TEST_CASE("MUTATE-241_water2_hip_rep_rels_vdwm_annih_l030", "[ff][mutate][rels][hippo][repel][L2]") { runFixture(fx("241_water2_hip_rep_rels_vdwm_annih_l030")); }
TEST_CASE("MUTATE-242_water2ovl_hip_rep_rels_lig1_ex3_l085", "[ff][mutate][rels][hippo][repel][L2]") { runFixture(fx("242_water2ovl_hip_rep_rels_lig1_ex3_l085")); }
TEST_CASE("MUTATE-243_water2_hip_rep_rels3_l050", "[ff][mutate][rels][hippo][repel][L2]") { runFixture(fx("243_water2_hip_rep_rels3_l050")); }
TEST_CASE("MUTATE-244_water2_hip_rep_rels_vdwm_l000", "[ff][mutate][rels][hippo][repel][L2]") { runFixture(fx("244_water2_hip_rep_rels_vdwm_l000")); }
TEST_CASE("MUTATE-245_water2_hip_rep_rels_vdwm_l100", "[ff][mutate][rels][hippo][repel][L2]") { runFixture(fx("245_water2_hip_rep_rels_vdwm_l100")); }
TEST_CASE("MUTATE-246_water2ovl_hip_rep_rels_vdwm_l030", "[ff][mutate][rels][hippo][repel][L2]") { runFixture(fx("246_water2ovl_hip_rep_rels_vdwm_l030")); }
// HIPPO Ewald dispersion on the staged relative legs, whose reciprocal space
// carries the environment and the two ligands as separate densities: the van
// der Waals leg, under annihilation, at both of its ends, and every HIPPO term
// on the three leg schedule (test_mutate.f:test_mutate_dsprel).
TEST_CASE("MUTATE-247_water2_hip_dsp_ewald_rels_vdwm_l040", "[ff][mutate][rels][hippo][disp][L2]") { runFixture(fx("247_water2_hip_dsp_ewald_rels_vdwm_l040")); }
TEST_CASE("MUTATE-248_water2_hip_dsp_ewald_rels_vdwm_annih_l040", "[ff][mutate][rels][hippo][disp][L2]") { runFixture(fx("248_water2_hip_dsp_ewald_rels_vdwm_annih_l040")); }
TEST_CASE("MUTATE-249_water2_hip_dsp_ewald_rels_vdwm_l000", "[ff][mutate][rels][hippo][disp][L2]") { runFixture(fx("249_water2_hip_dsp_ewald_rels_vdwm_l000")); }
TEST_CASE("MUTATE-250_water2_hip_dsp_ewald_rels_vdwm_l100", "[ff][mutate][rels][hippo][disp][L2]") { runFixture(fx("250_water2_hip_dsp_ewald_rels_vdwm_l100")); }
TEST_CASE("MUTATE-251_water2_hip_full_rels3_l050", "[ff][mutate][rels][hippo][disp][L2]") { runFixture(fx("251_water2_hip_full_rels3_l050")); }
// HIPPO damped dispersion without Ewald summation on the van der Waals leg with
// the two ligands at the same site, whose pairs must never interact
// (test_mutate.f:test_mutate_dsprelne).
TEST_CASE("MUTATE-278_water2ovl_hip_dsp_rels_vdwm_l030", "[ff][mutate][rels][hippo][disp][L2]") { runFixture(fx("278_water2ovl_hip_dsp_rels_vdwm_l030")); }
TEST_CASE("MUTATE-281_water2_hip_dsp_ewald_annih_all_l00", "[ff][mutate][hippo][disp][L2]") { runFixture(fx("281_water2_hip_dsp_ewald_annih_all_l00")); }
// The soft core Lennard-Jones and partial charges of the fixed charge force
// fields with their lambda derivatives: a TIP3P box under AMBER whose two
// ligand waters sit at the same site, on the charge and van der Waals legs and
// at their ends, where a dead ligand must be skipped and not give zero times an
// infinite distance; the Trp-cage under CHARMM19 at both ends of an absolute
// decoupling; and a box of rigid TIP4P water, under Ewald and with cutoffs,
// absolute and relative (test_mutate.f:test_mutate_fixchg, test_mutate_tip4).
TEST_CASE("MUTATE-252_tip3ovl_amber_rels_lig1_l050", "[ff][mutate][overlap][rels][charge][lj][L2]") { runFixture(fx("252_tip3ovl_amber_rels_lig1_l050")); }
TEST_CASE("MUTATE-253_tip3ovl_amber_rels_vdwm_l040", "[ff][mutate][overlap][rels][charge][lj][L2]") { runFixture(fx("253_tip3ovl_amber_rels_vdwm_l040")); }
TEST_CASE("MUTATE-254_tip3ovl_amber_rels_lig1_l000", "[ff][mutate][overlap][rels][charge][lj][L2]") { runFixture(fx("254_tip3ovl_amber_rels_lig1_l000")); }
TEST_CASE("MUTATE-255_tip3ovl_amber_rels_vdwm_l100", "[ff][mutate][overlap][rels][charge][lj][L2]") { runFixture(fx("255_tip3ovl_amber_rels_vdwm_l100")); }
TEST_CASE("MUTATE-256_trp_charmm_both_l000", "[ff][mutate][charge][lj][L2]") { runFixture(fx("256_trp_charmm_both_l000")); }
TEST_CASE("MUTATE-257_trp_charmm_both_l100", "[ff][mutate][charge][lj][L2]") { runFixture(fx("257_trp_charmm_both_l100")); }
TEST_CASE("MUTATE-258_tip4_ew_both_l050", "[ff][mutate][charge][lj][L2]") { runFixture(fx("258_tip4_ew_both_l050")); }
TEST_CASE("MUTATE-259_tip4_ew_both_annih_l030", "[ff][mutate][charge][lj][L2]") { runFixture(fx("259_tip4_ew_both_annih_l030")); }
TEST_CASE("MUTATE-260_tip4_ew_chg_l040", "[ff][mutate][charge][L2]") { runFixture(fx("260_tip4_ew_chg_l040")); }
TEST_CASE("MUTATE-261_tip4_ew_lj_l060", "[ff][mutate][lj][L2]") { runFixture(fx("261_tip4_ew_lj_l060")); }
TEST_CASE("MUTATE-262_tip4_ew_both_l000", "[ff][mutate][charge][lj][L2]") { runFixture(fx("262_tip4_ew_both_l000")); }
TEST_CASE("MUTATE-263_tip4_ew_both_l100", "[ff][mutate][charge][lj][L2]") { runFixture(fx("263_tip4_ew_both_l100")); }
TEST_CASE("MUTATE-264_tip4_cut_both_l050", "[ff][mutate][charge][lj][L2]") { runFixture(fx("264_tip4_cut_both_l050")); }
TEST_CASE("MUTATE-265_tip4_cut_both_annih_l030", "[ff][mutate][charge][lj][L2]") { runFixture(fx("265_tip4_cut_both_annih_l030")); }
TEST_CASE("MUTATE-266_tip4_cut_chg_l040", "[ff][mutate][charge][L2]") { runFixture(fx("266_tip4_cut_chg_l040")); }
TEST_CASE("MUTATE-267_tip4_cut_lj_soft_l060", "[ff][mutate][lj][L2]") { runFixture(fx("267_tip4_cut_lj_soft_l060")); }
TEST_CASE("MUTATE-268_tip4_cut_both_l000", "[ff][mutate][charge][lj][L2]") { runFixture(fx("268_tip4_cut_both_l000")); }
TEST_CASE("MUTATE-269_tip4_cut_both_l100", "[ff][mutate][charge][lj][L2]") { runFixture(fx("269_tip4_cut_both_l100")); }
TEST_CASE("MUTATE-270_tip4_ew_rels_lig1_l050", "[ff][mutate][rels][charge][lj][L2]") { runFixture(fx("270_tip4_ew_rels_lig1_l050")); }
TEST_CASE("MUTATE-271_tip4_ew_rels_lig2_l040", "[ff][mutate][rels][charge][lj][L2]") { runFixture(fx("271_tip4_ew_rels_lig2_l040")); }
TEST_CASE("MUTATE-272_tip4_ew_rels_vdwm_l040", "[ff][mutate][rels][charge][lj][L2]") { runFixture(fx("272_tip4_ew_rels_vdwm_l040")); }
TEST_CASE("MUTATE-273_tip4_ew_rels3_l015", "[ff][mutate][rels][charge][lj][L2]") { runFixture(fx("273_tip4_ew_rels3_l015")); }
TEST_CASE("MUTATE-274_tip4_cut_rels3_l085", "[ff][mutate][rels][charge][lj][L2]") { runFixture(fx("274_tip4_cut_rels3_l085")); }
TEST_CASE("MUTATE-275_tip4_cut_rels_vdwm_l060", "[ff][mutate][rels][charge][lj][L2]") { runFixture(fx("275_tip4_cut_rels_vdwm_l060")); }
TEST_CASE("MUTATE-276_tip4ovl_ew_rels_lig1_l050", "[ff][mutate][overlap][rels][charge][lj][L2]") { runFixture(fx("276_tip4ovl_ew_rels_lig1_l050")); }
TEST_CASE("MUTATE-277_tip4ovl_cut_rels_vdwm_l100", "[ff][mutate][overlap][rels][charge][lj][L2]") { runFixture(fx("277_tip4ovl_cut_rels_vdwm_l100")); }
TEST_CASE("MUTATE-280_tip3ovl_amber_m00p05_d1_l050", "[ff][mutate][overlap][charge][lj][L2]") { runFixture(fx("280_tip3ovl_amber_m00p05_d1_l050")); }
// The relative leg of 174 with second lambda derivatives, where a linear lambda
// power leaves ligand 2 finite and nonzero ones at its decoupled endpoint
// (test_mutate_vsoft1).
TEST_CASE("MUTATE-284_water_rels_vdwm_n1_d2_l10", "[ff][mutate][rels][L2]") { runFixture(fx("284_water_rels_vdwm_n1_d2_l10")); }
// A soft core with a shift exponent m between zero and one at zero lambda, where
// the derivatives of the shift diverge but every lambda derivative of the energy
// is zero (test_mutate_scend).
TEST_CASE("MUTATE-285_water_vsoft_m05_d2_l00", "[ff][mutate][scexp][L2]") { runFixture(fx("285_water_vsoft_m05_d2_l00")); }
TEST_CASE("MUTATE-286_hipwat_rsoft_m02_d2_l00", "[ff][mutate][repsc][L2]") { runFixture(fx("286_hipwat_rsoft_m02_d2_l00")); }
TEST_CASE("MUTATE-287_tip3_lj_m05_d2_l00", "[ff][mutate][charge][lj][L2]") { runFixture(fx("287_tip3_lj_m05_d2_l00")); }
TEST_CASE("MUTATE-189_water_rels3_l100", "[ff][mutate][rels][relstg][L2]") { runFixture(fx("189_water_rels3_l100")); }
TEST_CASE("MUTATE-190_water_rels3_l085", "[ff][mutate][rels][relstg][L2]") { runFixture(fx("190_water_rels3_l085")); }
TEST_CASE("MUTATE-191_water_rels3_l070", "[ff][mutate][rels][relstg][L2]") { runFixture(fx("191_water_rels3_l070")); }
TEST_CASE("MUTATE-192_water_rels3_l050", "[ff][mutate][rels][relstg][L2]") { runFixture(fx("192_water_rels3_l050")); }
TEST_CASE("MUTATE-193_water_rels3_l030", "[ff][mutate][rels][relstg][L2]") { runFixture(fx("193_water_rels3_l030")); }
TEST_CASE("MUTATE-194_water_rels3_l015", "[ff][mutate][rels][relstg][L2]") { runFixture(fx("194_water_rels3_l015")); }
TEST_CASE("MUTATE-195_water_rels3_l000", "[ff][mutate][rels][relstg][L2]") { runFixture(fx("195_water_rels3_l000")); }
TEST_CASE("MUTATE-196_water_rels3_st_l085", "[ff][mutate][rels][relstg][astpol][emplar][L2]") { runEmplarAstFixture(fx("196_water_rels3_st_l085")); }
TEST_CASE("MUTATE-197_water_rels2_l085", "[ff][mutate][rels][relstg][L2]") { runFixture(fx("197_water_rels2_l085")); }
TEST_CASE("MUTATE-198_water_rels2_l015", "[ff][mutate][rels][relstg][L2]") { runFixture(fx("198_water_rels2_l015")); }
TEST_CASE("MUTATE-199_water_rels3_gap_l025", "[ff][mutate][rels][relstg][L2]") { runFixture(fx("199_water_rels3_gap_l025")); }
TEST_CASE("MUTATE-200_water_rels1_flip_l050", "[ff][mutate][rels][relstg][L2]") { runFixture(fx("200_water_rels1_flip_l050")); }
TEST_CASE("MUTATE-201_water_rels1_lig2_exp_l015", "[ff][mutate][rels][relstg][L2]") { runFixture(fx("201_water_rels1_lig2_exp_l015")); }

// Multipole lambda derivatives with charge penetration and charge flux
// (test_mutate.f: test_mutate_cflux): a HIPPO water pair under Ewald, a single
// AMOEBA+ water hydrogen whose flux bond reaches into the environment, and an
// AMOEBA+ ethanol in an alcohol tetramer without a cutoff.
TEST_CASE("MUTATE-202_hipwat_flux_ewald_l04", "[ff][mutate][cflux][L2]") { runFixture(fx("202_hipwat_flux_ewald_l04")); }
TEST_CASE("MUTATE-203_apgas_cross_ewald_l04", "[ff][mutate][cflux][L2]") { runFixture(fx("203_apgas_cross_ewald_l04")); }
TEST_CASE("MUTATE-204_aptetra_flux_l04", "[ff][mutate][cflux][L2]") { runFixture(fx("204_aptetra_flux_l04")); }
// Single topology polarization lambda derivatives with charge penetration and
// charge flux (test_mutate.f: test_mutate_cpol): a HIPPO water pair under Ewald
// and an AMOEBA+ ethanol in an alcohol tetramer.
TEST_CASE("MUTATE-205_hipwat_pol_ewald_st_l04", "[ff][mutate][cflux][astpol][emplar][L2]") { runEmplarAstFixture(fx("205_hipwat_pol_ewald_st_l04")); }
TEST_CASE("MUTATE-207_aptetra_pol_st_l04", "[ff][mutate][cflux][astpol][emplar][L2]") { runEmplarAstFixture(fx("207_aptetra_pol_st_l04")); }
// The fused kernels scale both terms with one lambda, so they refuse to run once
// the electrostatic and polarization values differ.
TEST_CASE("MUTATE-EMPLAR-lambda-drift", "[ff][mutate][ast][astpol][emplar][L2]")
{
   for (const char* name : {"128_water_ast_ye_l05", "205_hipwat_pol_ewald_st_l04"}) {
      CAPTURE(name);
      Setup s(fx(name), calc::xyz | calc::mass | (calc::vmask & ~calc::analyz));
      REQUIRE((useEmplar() or useEmplarChgpen()));
      auto fused = [] { useEmplar() ? emplar(calc::v4) : emplarChgpen(calc::v4); };
      zeroEGV(calc::v4);
      REQUIRE_NOTHROW(fused());
      plam = elam + 0.01;
      REQUIRE_THROWS_WITH(fused(), Catch::Matchers::ContainsSubstring("drifted apart"));
      s.session.end();
   }
}
// The same in dual topology: the HIPPO water pair, and a single AMOEBA+ water
// hydrogen whose flux bond reaches into the environment.
TEST_CASE("MUTATE-206_hipwat_pol_ewald_dt_l04", "[ff][mutate][cflux][adtpol][L2]") { runFixture(fx("206_hipwat_pol_ewald_dt_l04")); }
TEST_CASE("MUTATE-208_apgas_pol_ewald_dt_l04", "[ff][mutate][cflux][adtpol][L2]") { runFixture(fx("208_apgas_pol_ewald_dt_l04")); }
// Relative legs with charge penetration and charge flux (test_mutate.f:
// test_mutate_crel): HIPPO water 1 charging into water 2 under Ewald on the
// first ligand stage, and an AMOEBA+ methanol into ethanol on the second.
TEST_CASE("MUTATE-210_hipwat_rel_lig1_ewald_l085", "[ff][mutate][cflux][rels][L2]") { runFixture(fx("210_hipwat_rel_lig1_ewald_l085")); }
TEST_CASE("MUTATE-211_aptetra_rel_lig2_l015", "[ff][mutate][cflux][rels][L2]") { runFixture(fx("211_aptetra_rel_lig2_l015")); }

// Charge transfer alone under OST, with a squared dual topology weight that
// charge transfer ignores.
TEST_CASE("MUTATE-214_hipwat_ct_dtexp_l04", "[ff][mutate][ct][L2]") { runFixture(fx("214_hipwat_ct_dtexp_l04")); }
// Dual topology polarization leaves charge transfer in single topology, so a
// pair within the ligand gets the same energy as without it (test_mutate.f:
// test_mutate_ctscale).
TEST_CASE("MUTATE-216-217-ctscale-dt", "[ff][mutate][ct][L2]")
{
   const double est = ctEnergy("216_apgas_ct_all_st_p05");
   const double edt = ctEnergy("217_apgas_ct_all_dt_p05");
   REQUIRE(est != 0);
   REQUIRE(std::fabs(edt - est) < testGetEps(1.0e-5, 1.0e-10));
}
// The keys with second lambda derivatives, which turn on dual topology
// polarization, keep both end states of the annihilated ethanol.
TEST_CASE("MUTATE-218_aptetra_ct_st_l00", "[ff][mutate][ct][L2]") { runFixture(fx("218_aptetra_ct_st_l00")); }
TEST_CASE("MUTATE-219_aptetra_ct_dt_l00", "[ff][mutate][ct][L2]") { runFixture(fx("219_aptetra_ct_dt_l00")); }
TEST_CASE("MUTATE-220_aptetra_ct_st_l10", "[ff][mutate][ct][L2]") { runFixture(fx("220_aptetra_ct_st_l10")); }
TEST_CASE("MUTATE-221_aptetra_ct_dt_l10", "[ff][mutate][ct][L2]") { runFixture(fx("221_aptetra_ct_dt_l10")); }
// The staged relative schedule of the tetramer with charge transfer alone: the
// ligand 1 leg with its lambda derivatives, and each end state of the schedule
// held to the absolute fixture of the same physics (test_mutate.f:
// test_mutate_ctrel).
TEST_CASE("MUTATE-222_aptetra_ct_rel_lig1_dt_l085", "[ff][mutate][ct][rels][L2]") { runFixture(fx("222_aptetra_ct_rel_lig1_dt_l085")); }
TEST_CASE("MUTATE-223_aptetra_ct_rel_l100", "[ff][mutate][ct][rels][L2]") { runFixture(fx("223_aptetra_ct_rel_l100")); }
TEST_CASE("MUTATE-225_aptetra_ct_rel_l000", "[ff][mutate][ct][rels][L2]") { runFixture(fx("225_aptetra_ct_rel_l000")); }
TEST_CASE("MUTATE-227_aptetra_ct_rel_l050", "[ff][mutate][ct][rels][L2]") { runFixture(fx("227_aptetra_ct_rel_l050")); }
TEST_CASE("MUTATE-229_aptetra_ct_rel_lig2_l030", "[ff][mutate][ct][rels][L2]") { runFixture(fx("229_aptetra_ct_rel_lig2_l030")); }
TEST_CASE("MUTATE-230_aptetra_ct_rel_vdwm_l030", "[ff][mutate][ct][rels][L2]") { runFixture(fx("230_aptetra_ct_rel_vdwm_l030")); }
TEST_CASE("MUTATE-231_aptetra_ct_rel_vdwm_l070", "[ff][mutate][ct][rels][L2]") { runFixture(fx("231_aptetra_ct_rel_vdwm_l070")); }
TEST_CASE("MUTATE-232_aptetra_ct_rel_lig1_l070", "[ff][mutate][ct][rels][L2]") { runFixture(fx("232_aptetra_ct_rel_lig1_l070")); }
// Inside the ligand 1 leg ligand 2 contributes nothing, so the tetramer matches
// the one with its ethanol deleted at the same polarization lambda, under
// single and dual topology polarization.
TEST_CASE("MUTATE-233-234-222-235-ctrel", "[ff][mutate][ct][rels][L2]")
{
   double plmda;
   const double est = ctEnergy("233_aptetra_ct_rel_lig1_st_l085", -1, &plmda);
   REQUIRE(est != 0);
   REQUIRE(std::fabs(ctEnergy("234_aptno2_ct_abs1_st", plmda) - est) < testGetEps(1.0e-5, 1.0e-10));
   const double edt = ctEnergy("222_aptetra_ct_rel_lig1_dt_l085", -1, &plmda);
   REQUIRE(edt != 0);
   REQUIRE(std::fabs(ctEnergy("235_aptno2_ct_abs1_dt", plmda) - edt) < testGetEps(1.0e-5, 1.0e-10));
}

// One state through both multipole paths: 203 scales the multipoles on the fly
// for its lambda derivatives, 209 takes the ones scaled at setup. The flux of
// the hydrogen's bond into the environment moves the net charge of each lambda
// group, and with it the background term, by about 1e-4 kcal/mol here, which
// is below what the references resolve; the two paths are held to each other.
TEST_CASE("MUTATE-203-209-paths", "[ff][mutate][cflux][L2]")
{
   struct Out
   {
      double e, v[9];
      std::vector<double> g;
   };
   auto run = [](const char* name) {
      Setup s(fx(name), calc::xyz | calc::mass | calc::vmask);
      energy(calc::v1);
      Out o;
      o.e = esum;
      for (int k = 0; k < 9; ++k)
         o.v[k] = vir[k];
      o.g.resize(3 * n);
      copyGradient(calc::grad, o.g.data(), o.g.data() + n, o.g.data() + 2 * n);
      s.session.end();
      return o;
   };
   const Out a = run("203_apgas_cross_ewald_l04");
   const Out b = run("209_apgas_cross_ewald_nold_l04");
   double dg = 0, dv = 0;
   for (size_t i = 0; i < a.g.size(); ++i)
      dg = std::max(dg, std::fabs(a.g[i] - b.g[i]));
   for (int k = 0; k < 9; ++k)
      dv = std::max(dv, std::fabs(a.v[k] - b.v[k]));
   REQUIRE(std::fabs(a.e - b.e) < testGetEps(2.0e-5, 1.0e-9));
   REQUIRE(dg < testGetEps(1.0e-4, 1.0e-8));
   REQUIRE(dv < testGetEps(1.0e-4, 1.0e-8));
}

// The fused kernel on its own. The ordinary case of each fixture asks for
// interaction counts and so goes through the separate empole and epolar
// kernels; these drop the counts, where emplar fuses the two. Both are checked
// against the same reference, so the fused kernel has to agree with the split
// one and with Tinker. The fixtures have no lambda derivative and one lambda
// value for electrostatics and polarization, so plain emplar takes over.
TEST_CASE("MUTATE-EMPLAR-001_water_ye_m10", "[ff][mutate][emplar][L2]") { runFixture(fx("001_water_ye_m10"), Fuse::Require); }
TEST_CASE("MUTATE-EMPLAR-003_water_ye_m05", "[ff][mutate][emplar][L2]") { runFixture(fx("003_water_ye_m05"), Fuse::Require); }
TEST_CASE("MUTATE-EMPLAR-090_water_lmda_ast_e05", "[ff][mutate][emplar][L2]") { runFixture(fx("090_water_lmda_ast_e05"), Fuse::Require); }
// The same for HIPPO and AMOEBA+, whose kernel also takes the charge transfer: a water without its multipoles on top of
// another. Two lambda values take the terms apart.
TEST_CASE("MUTATE-EMPLAR-236_wat2ovl_hip_m00p00", "[ff][mutate][emplar][overlap][hippo][L2]") { runFixture(fx("236_wat2ovl_hip_m00p00"), Fuse::Require); }
TEST_CASE("MUTATE-EMPLAR-238_water2ovl_ap_m00p00", "[ff][mutate][emplar][overlap][aplus][L2]") { runFixture(fx("238_water2ovl_ap_m00p00"), Fuse::Require); }
TEST_CASE("MUTATE-EMPLAR-212_hipwat_pol_split_nold_l04", "[ff][mutate][emplar][cflux][hippo][L2]") { runFixture(fx("212_hipwat_pol_split_nold_l04"), Fuse::Forbid); }
TEST_CASE("MUTATE-EMPLAR-213_hipwat_pol_ct_split_nold_l04", "[ff][mutate][emplar][cflux][ct][hippo][L2]") { runFixture(fx("213_hipwat_pol_ct_split_nold_l04"), Fuse::Forbid); }

TEST_CASE("MUTATE-TI-050_water_qnt_ast_l05", "[ff][mutate][ti][ast][L2]") { runFixture(fx("050_water_qnt_ast_l05"), Fuse::Off, LmdaMode::ThermIntg); }
TEST_CASE("MUTATE-TI-053_water_qnt_adt_l05", "[ff][mutate][ti][adt][L2]") { runFixture(fx("053_water_qnt_adt_l05"), Fuse::Off, LmdaMode::ThermIntg); }
TEST_CASE("MUTATE-TI-116_water_rels_ye_vdwm_exp_l050", "[ff][mutate][ti][rels][L2]") { runFixture(fx("116_water_rels_ye_vdwm_exp_l050"), Fuse::Off, LmdaMode::ThermIntg); }

// Every lambda derivative fixture once more without analysis, as dynamics runs
// it: the terms add into the shared lambda derivative buffers, and only the
// totals are there to compare. The fixtures run fused above already run this way.
TEST_CASE("MUTATE-DYN-030_water_ast_ye_m10", "[ff][mutate][dyn][ast][L2]") { runFixture(fx("030_water_ast_ye_m10"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-031_water_ast_ne_m10", "[ff][mutate][dyn][ast][L2]") { runFixture(fx("031_water_ast_ne_m10"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-032_water_ast_ye_m05", "[ff][mutate][dyn][ast][L2]") { runFixture(fx("032_water_ast_ye_m05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-033_water_ast_ne_m05", "[ff][mutate][dyn][ast][L2]") { runFixture(fx("033_water_ast_ne_m05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-034_water_ast_ye_m00", "[ff][mutate][dyn][ast][L2]") { runFixture(fx("034_water_ast_ye_m00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-035_water_ast_ne_m00", "[ff][mutate][dyn][ast][L2]") { runFixture(fx("035_water_ast_ne_m00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-036_water_ast_v10", "[ff][mutate][dyn][ast][L2]") { runFixture(fx("036_water_ast_v10"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-037_water_ast_v05", "[ff][mutate][dyn][ast][L2]") { runFixture(fx("037_water_ast_v05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-038_water_ast_v00", "[ff][mutate][dyn][ast][L2]") { runFixture(fx("038_water_ast_v00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-040_water_ast_ne_mp05", "[ff][mutate][dyn][ast][L2]") { runFixture(fx("040_water_ast_ne_mp05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-041_water_adt_ye_p10", "[ff][mutate][dyn][adt][L2]") { runFixture(fx("041_water_adt_ye_p10"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-042_water_adt_ne_p10", "[ff][mutate][dyn][adt][L2]") { runFixture(fx("042_water_adt_ne_p10"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-043_water_adt_ye_p05", "[ff][mutate][dyn][adt][L2]") { runFixture(fx("043_water_adt_ye_p05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-044_water_adt_ne_p05", "[ff][mutate][dyn][adt][L2]") { runFixture(fx("044_water_adt_ne_p05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-045_water_adt_ye_p00", "[ff][mutate][dyn][adt][L2]") { runFixture(fx("045_water_adt_ye_p00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-046_water_adt_ne_p00", "[ff][mutate][dyn][adt][L2]") { runFixture(fx("046_water_adt_ne_p00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-047_water_adt_ye_mp05", "[ff][mutate][dyn][adt][L2]") { runFixture(fx("047_water_adt_ye_mp05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-048_water_adt_ne_mp05", "[ff][mutate][dyn][adt][L2]") { runFixture(fx("048_water_adt_ne_mp05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-049_water_qnt_ast_l10", "[ff][mutate][dyn][qnt][L2]") { runFixture(fx("049_water_qnt_ast_l10"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-050_water_qnt_ast_l05", "[ff][mutate][dyn][qnt][L2]") { runFixture(fx("050_water_qnt_ast_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-051_water_qnt_ast_l00", "[ff][mutate][dyn][qnt][L2]") { runFixture(fx("051_water_qnt_ast_l00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-052_water_qnt_adt_l10", "[ff][mutate][dyn][qnt][L2]") { runFixture(fx("052_water_qnt_adt_l10"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-053_water_qnt_adt_l05", "[ff][mutate][dyn][qnt][L2]") { runFixture(fx("053_water_qnt_adt_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-054_water_qnt_adt_l00", "[ff][mutate][dyn][qnt][L2]") { runFixture(fx("054_water_qnt_adt_l00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-055_water_exp_ast_l10", "[ff][mutate][dyn][exp][L2]") { runFixture(fx("055_water_exp_ast_l10"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-056_water_exp_ast_l05", "[ff][mutate][dyn][exp][L2]") { runFixture(fx("056_water_exp_ast_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-057_water_exp_ast_l00", "[ff][mutate][dyn][exp][L2]") { runFixture(fx("057_water_exp_ast_l00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-058_water_exp_adt_l10", "[ff][mutate][dyn][exp][L2]") { runFixture(fx("058_water_exp_adt_l10"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-059_water_exp_adt_l05", "[ff][mutate][dyn][exp][L2]") { runFixture(fx("059_water_exp_adt_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-060_water_exp_adt_l00", "[ff][mutate][dyn][exp][L2]") { runFixture(fx("060_water_exp_adt_l00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-061_water_inv_ast_l10", "[ff][mutate][dyn][inv][L2]") { runFixture(fx("061_water_inv_ast_l10"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-062_water_inv_ast_l05", "[ff][mutate][dyn][inv][L2]") { runFixture(fx("062_water_inv_ast_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-063_water_inv_ast_l00", "[ff][mutate][dyn][inv][L2]") { runFixture(fx("063_water_inv_ast_l00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-064_water_inv_adt_l10", "[ff][mutate][dyn][inv][L2]") { runFixture(fx("064_water_inv_adt_l10"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-065_water_inv_adt_l05", "[ff][mutate][dyn][inv][L2]") { runFixture(fx("065_water_inv_adt_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-066_water_inv_adt_l00", "[ff][mutate][dyn][inv][L2]") { runFixture(fx("066_water_inv_adt_l00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-067_water_exf_ast_m10", "[ff][mutate][dyn][exf][L2]") { runFixture(fx("067_water_exf_ast_m10"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-068_water_exf_ast_m05", "[ff][mutate][dyn][exf][L2]") { runFixture(fx("068_water_exf_ast_m05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-069_water_exf_ast_m00", "[ff][mutate][dyn][exf][L2]") { runFixture(fx("069_water_exf_ast_m00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-070_water_exf_adt_p10", "[ff][mutate][dyn][exf][L2]") { runFixture(fx("070_water_exf_adt_p10"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-071_water_exf_adt_p05", "[ff][mutate][dyn][exf][L2]") { runFixture(fx("071_water_exf_adt_p05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-072_water_exf_adt_p00", "[ff][mutate][dyn][exf][L2]") { runFixture(fx("072_water_exf_adt_p00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-073_water_exf_adt_mp05", "[ff][mutate][dyn][exf][L2]") { runFixture(fx("073_water_exf_adt_mp05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-074_water_adt_ye_l10", "[ff][mutate][dyn][adt][L2]") { runFixture(fx("074_water_adt_ye_l10"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-075_water_adt_ne_l10", "[ff][mutate][dyn][adt][L2]") { runFixture(fx("075_water_adt_ne_l10"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-076_water_adt_ye_l05", "[ff][mutate][dyn][adt][L2]") { runFixture(fx("076_water_adt_ye_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-077_water_adt_ne_l05", "[ff][mutate][dyn][adt][L2]") { runFixture(fx("077_water_adt_ne_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-078_water_adt_ye_l00", "[ff][mutate][dyn][adt][L2]") { runFixture(fx("078_water_adt_ye_l00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-079_water_adt_ne_l00", "[ff][mutate][dyn][adt][L2]") { runFixture(fx("079_water_adt_ne_l00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-080_water_qnt_adt_l10", "[ff][mutate][dyn][legskip][L2]") { runFixture(fx("080_water_qnt_adt_l10"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-081_water_qnt_adt_l00", "[ff][mutate][dyn][legskip][L2]") { runFixture(fx("081_water_qnt_adt_l00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-082_water_rels_ye_l100", "[ff][mutate][dyn][rels][L2]") { runFixture(fx("082_water_rels_ye_l100"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-083_water_rels_ye_l085", "[ff][mutate][dyn][rels][L2]") { runFixture(fx("083_water_rels_ye_l085"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-084_water_rels_ye_l070", "[ff][mutate][dyn][rels][L2]") { runFixture(fx("084_water_rels_ye_l070"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-085_water_rels_ye_l050", "[ff][mutate][dyn][rels][L2]") { runFixture(fx("085_water_rels_ye_l050"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-086_water_rels_ye_l030", "[ff][mutate][dyn][rels][L2]") { runFixture(fx("086_water_rels_ye_l030"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-087_water_rels_ye_l015", "[ff][mutate][dyn][rels][L2]") { runFixture(fx("087_water_rels_ye_l015"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-088_water_rels_ye_l000", "[ff][mutate][dyn][rels][L2]") { runFixture(fx("088_water_rels_ye_l000"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-104_water_dlmda_e_l06", "[ff][mutate][dyn][lmdadrv][L2]") { runFixture(fx("104_water_dlmda_e_l06"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-105_water_dlmda_p_l06", "[ff][mutate][dyn][lmdadrv][L2]") { runFixture(fx("105_water_dlmda_p_l06"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-106_water_dlmda_v_l06", "[ff][mutate][dyn][lmdadrv][L2]") { runFixture(fx("106_water_dlmda_v_l06"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-107_water_dlmda_ep_l06", "[ff][mutate][dyn][lmdadrv][L2]") { runFixture(fx("107_water_dlmda_ep_l06"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-108_water_dlmda_ev_l06", "[ff][mutate][dyn][lmdadrv][L2]") { runFixture(fx("108_water_dlmda_ev_l06"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-109_water_dlmda_pv_l06", "[ff][mutate][dyn][lmdadrv][L2]") { runFixture(fx("109_water_dlmda_pv_l06"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-110_water_dlmda_epv_l06", "[ff][mutate][dyn][lmdadrv][L2]") { runFixture(fx("110_water_dlmda_epv_l06"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-111_water_rels_ye_vdwm_l030", "[ff][mutate][dyn][rels][L2]") { runFixture(fx("111_water_rels_ye_vdwm_l030"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-112_water_rels_ye_lig1_l070", "[ff][mutate][dyn][rels][L2]") { runFixture(fx("112_water_rels_ye_lig1_l070"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-113_water_lmda_ast_epin_l05", "[ff][mutate][dyn][pin][L2]") { runFixture(fx("113_water_lmda_ast_epin_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-114_water_lmda_ast_vpin_l05", "[ff][mutate][dyn][pin][L2]") { runFixture(fx("114_water_lmda_ast_vpin_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-115_water_lmda_adt_vpin_l06", "[ff][mutate][dyn][pin][L2]") { runFixture(fx("115_water_lmda_adt_vpin_l06"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-116_water_rels_ye_vdwm_exp_l050", "[ff][mutate][dyn][rels][L2]") { runFixture(fx("116_water_rels_ye_vdwm_exp_l050"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-117_water_rels_ye_lig2_exp_l030", "[ff][mutate][dyn][rels][L2]") { runFixture(fx("117_water_rels_ye_lig2_exp_l030"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-118_water_rels_ye_lig1_inv_l070", "[ff][mutate][dyn][rels][L2]") { runFixture(fx("118_water_rels_ye_lig1_inv_l070"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-119_water_rels_ye_vdwm_vx3_l050", "[ff][mutate][dyn][rels][L2]") { runFixture(fx("119_water_rels_ye_vdwm_vx3_l050"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-120_water_rels_ye_lig1_ex3_l085", "[ff][mutate][dyn][rels][L2]") { runFixture(fx("120_water_rels_ye_lig1_ex3_l085"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-121_water_rels_ye_lig2_ix2_l015", "[ff][mutate][dyn][rels][L2]") { runFixture(fx("121_water_rels_ye_lig2_ix2_l015"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-122_water_ast_v05_annihilate", "[ff][mutate][dyn][ast][L2]") { runFixture(fx("122_water_ast_v05_annihilate"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-123_water_exf_adt_l10", "[ff][mutate][dyn][exf][L2]") { runFixture(fx("123_water_exf_adt_l10"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-124_water_exf_adt_l05", "[ff][mutate][dyn][exf][L2]") { runFixture(fx("124_water_exf_adt_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-125_water_exf_adt_l00", "[ff][mutate][dyn][exf][L2]") { runFixture(fx("125_water_exf_adt_l00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-135_water_apm_ast_vpin_l05", "[ff][mutate][dyn][apm][pin][L2]") { runFixture(fx("135_water_apm_ast_vpin_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-136_water_apm_ast_epin_l00", "[ff][mutate][dyn][apm][pin][L2]") { runFixture(fx("136_water_apm_ast_epin_l00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-137_water_apm_ast_epin_l05", "[ff][mutate][dyn][apm][pin][L2]") { runFixture(fx("137_water_apm_ast_epin_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-138_water_apm_ast_epin_l10", "[ff][mutate][dyn][apm][pin][L2]") { runFixture(fx("138_water_apm_ast_epin_l10"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-139_water_vsoft_l10", "[ff][mutate][dyn][vsoft][L2]") { runFixture(fx("139_water_vsoft_l10"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-140_water_vsoft_l05", "[ff][mutate][dyn][vsoft][L2]") { runFixture(fx("140_water_vsoft_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-141_water_vsoft_l00", "[ff][mutate][dyn][vsoft][L2]") { runFixture(fx("141_water_vsoft_l00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-144_water_rels_nolmda", "[ff][mutate][dyn][rels][L2]") { runFixture(fx("144_water_rels_nolmda"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-146_g3_ast_ye_l10", "[ff][mutate][dyn][g3][L2]") { runFixture(fx("146_g3_ast_ye_l10"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-147_g3_ast_ye_l05", "[ff][mutate][dyn][g3][L2]") { runFixture(fx("147_g3_ast_ye_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-148_g3_ast_annih_l05", "[ff][mutate][dyn][g3][L2]") { runFixture(fx("148_g3_ast_annih_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-149_g3_ast_nobox_l05", "[ff][mutate][dyn][g3][L2]") { runFixture(fx("149_g3_ast_nobox_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-150_water_ast_vcorr_annih_l05", "[ff][mutate][dyn][hal][L2]") { runFixture(fx("150_water_ast_vcorr_annih_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-151_water_ast_mono_l05", "[ff][mutate][dyn][hal][L2]") { runFixture(fx("151_water_ast_mono_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-152_water_ast_tric_l05", "[ff][mutate][dyn][hal][L2]") { runFixture(fx("152_water_ast_tric_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-153_water_rels_ye_vdwm_lig2t_l040", "[ff][mutate][dyn][hal][L2]") { runFixture(fx("153_water_rels_ye_vdwm_lig2t_l040"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-154_water_ast_ne_mcut_l05", "[ff][mutate][dyn][mpole4][L2]") { runFixture(fx("154_water_ast_ne_mcut_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-155_g3_rels_lig1_l085", "[ff][mutate][dyn][mpole4][L2]") { runFixture(fx("155_g3_rels_lig1_l085"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-156_g3_rels_lig2_l015", "[ff][mutate][dyn][mpole4][L2]") { runFixture(fx("156_g3_rels_lig2_l015"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-157_water_rels_ne_lig2_l015", "[ff][mutate][dyn][mpole4][L2]") { runFixture(fx("157_water_rels_ne_lig2_l015"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-158_frames_ast_ye_l05", "[ff][mutate][dyn][frames][L2]") { runFixture(fx("158_frames_ast_ye_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-159_frames_ast_nobox_l05", "[ff][mutate][dyn][frames][L2]") { runFixture(fx("159_frames_ast_nobox_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-160_chig_ast_nobox_l05", "[ff][mutate][dyn][mirror][L2]") { runFixture(fx("160_chig_ast_nobox_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-161_chigm_ast_nobox_l05", "[ff][mutate][dyn][mirror][L2]") { runFixture(fx("161_chigm_ast_nobox_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-162_chig_ast_ye_l05", "[ff][mutate][dyn][mirror][L2]") { runFixture(fx("162_chig_ast_ye_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-163_chigm_ast_ye_l05", "[ff][mutate][dyn][mirror][L2]") { runFixture(fx("163_chigm_ast_ye_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-169_water_adt_d1_x2_l06", "[ff][mutate][dyn][deriv1][L2]") { runFixture(fx("169_water_adt_d1_x2_l06"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-170_water_ast_vcorr_annih_d1_l05", "[ff][mutate][dyn][deriv1][L2]") { runFixture(fx("170_water_ast_vcorr_annih_d1_l05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-171_water_rels_ye_vdwm_d1_l040", "[ff][mutate][dyn][deriv1][L2]") { runFixture(fx("171_water_rels_ye_vdwm_d1_l040"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-172_water_vsoft_n1_d1_l00", "[ff][mutate][dyn][deriv1][L2]") { runFixture(fx("172_water_vsoft_n1_d1_l00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-173_water_vsoft_n1_d1_l005", "[ff][mutate][dyn][deriv1][L2]") { runFixture(fx("173_water_vsoft_n1_d1_l005"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-174_water_rels_vdwm_n1_d1_l10", "[ff][mutate][dyn][deriv1][L2]") { runFixture(fx("174_water_rels_vdwm_n1_d1_l10"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-177_water_rels_ne_l085", "[ff][mutate][dyn][noewald][L2]") { runFixture(fx("177_water_rels_ne_l085"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-178_water_adt_d1_ne_l06", "[ff][mutate][dyn][noewald][L2]") { runFixture(fx("178_water_adt_d1_ne_l06"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-180_wat2ovl_m00v00", "[ff][mutate][dyn][overlap][L2]") { runFixture(fx("180_wat2ovl_m00v00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-181_wat2ovl_m00_d1_l00", "[ff][mutate][dyn][overlap][L2]") { runFixture(fx("181_wat2ovl_m00_d1_l00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-182_wat2near_m00v00", "[ff][mutate][dyn][overlap][L2]") { runFixture(fx("182_wat2near_m00v00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-183_wat2near_m00_d1_l00", "[ff][mutate][dyn][overlap][L2]") { runFixture(fx("183_wat2near_m00_d1_l00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-184_wat2ovl_ye_m00_d1_l00", "[ff][mutate][dyn][overlap][L2]") { runFixture(fx("184_wat2ovl_ye_m00_d1_l00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-185_water2ovl_rels_ye_lig1_ex3_l085", "[ff][mutate][dyn][overlap][rels][L2]") { runFixture(fx("185_water2ovl_rels_ye_lig1_ex3_l085"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-186_water2ovl_rels_ne_lig2_l015", "[ff][mutate][dyn][overlap][rels][noewald][L2]") { runFixture(fx("186_water2ovl_rels_ne_lig2_l015"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-187_water2ovl_rels_ye_vdwm_exp_l050", "[ff][mutate][dyn][overlap][rels][L2]") { runFixture(fx("187_water2ovl_rels_ye_vdwm_exp_l050"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-188_water2near_rels_ye_vdwm_exp_l050", "[ff][mutate][dyn][overlap][rels][L2]") { runFixture(fx("188_water2near_rels_ye_vdwm_exp_l050"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-237_wat2ovl_hip_m00_d2_l00", "[ff][mutate][dyn][overlap][hippo][L2]") { runFixture(fx("237_wat2ovl_hip_m00_d2_l00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-239_water2ovl_hip_rels_lig1_ex3_l085", "[ff][mutate][dyn][overlap][rels][hippo][L2]") { runFixture(fx("239_water2ovl_hip_rels_lig1_ex3_l085"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-240_water2_hip_rep_rels_vdwm_l040", "[ff][mutate][dyn][rels][hippo][repel][L2]") { runFixture(fx("240_water2_hip_rep_rels_vdwm_l040"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-241_water2_hip_rep_rels_vdwm_annih_l030", "[ff][mutate][dyn][rels][hippo][repel][L2]") { runFixture(fx("241_water2_hip_rep_rels_vdwm_annih_l030"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-242_water2ovl_hip_rep_rels_lig1_ex3_l085", "[ff][mutate][dyn][rels][hippo][repel][L2]") { runFixture(fx("242_water2ovl_hip_rep_rels_lig1_ex3_l085"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-243_water2_hip_rep_rels3_l050", "[ff][mutate][dyn][rels][hippo][repel][L2]") { runFixture(fx("243_water2_hip_rep_rels3_l050"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-244_water2_hip_rep_rels_vdwm_l000", "[ff][mutate][dyn][rels][hippo][repel][L2]") { runFixture(fx("244_water2_hip_rep_rels_vdwm_l000"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-245_water2_hip_rep_rels_vdwm_l100", "[ff][mutate][dyn][rels][hippo][repel][L2]") { runFixture(fx("245_water2_hip_rep_rels_vdwm_l100"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-246_water2ovl_hip_rep_rels_vdwm_l030", "[ff][mutate][dyn][rels][hippo][repel][L2]") { runFixture(fx("246_water2ovl_hip_rep_rels_vdwm_l030"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-247_water2_hip_dsp_ewald_rels_vdwm_l040", "[ff][mutate][dyn][rels][hippo][disp][L2]") { runFixture(fx("247_water2_hip_dsp_ewald_rels_vdwm_l040"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-248_water2_hip_dsp_ewald_rels_vdwm_annih_l040", "[ff][mutate][dyn][rels][hippo][disp][L2]") { runFixture(fx("248_water2_hip_dsp_ewald_rels_vdwm_annih_l040"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-249_water2_hip_dsp_ewald_rels_vdwm_l000", "[ff][mutate][dyn][rels][hippo][disp][L2]") { runFixture(fx("249_water2_hip_dsp_ewald_rels_vdwm_l000"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-250_water2_hip_dsp_ewald_rels_vdwm_l100", "[ff][mutate][dyn][rels][hippo][disp][L2]") { runFixture(fx("250_water2_hip_dsp_ewald_rels_vdwm_l100"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-251_water2_hip_full_rels3_l050", "[ff][mutate][dyn][rels][hippo][disp][L2]") { runFixture(fx("251_water2_hip_full_rels3_l050"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-278_water2ovl_hip_dsp_rels_vdwm_l030", "[ff][mutate][dyn][rels][hippo][disp][L2]") { runFixture(fx("278_water2ovl_hip_dsp_rels_vdwm_l030"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-281_water2_hip_dsp_ewald_annih_all_l00", "[ff][mutate][dyn][hippo][disp][L2]") { runFixture(fx("281_water2_hip_dsp_ewald_annih_all_l00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-252_tip3ovl_amber_rels_lig1_l050", "[ff][mutate][dyn][overlap][rels][charge][lj][L2]") { runFixture(fx("252_tip3ovl_amber_rels_lig1_l050"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-253_tip3ovl_amber_rels_vdwm_l040", "[ff][mutate][dyn][overlap][rels][charge][lj][L2]") { runFixture(fx("253_tip3ovl_amber_rels_vdwm_l040"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-254_tip3ovl_amber_rels_lig1_l000", "[ff][mutate][dyn][overlap][rels][charge][lj][L2]") { runFixture(fx("254_tip3ovl_amber_rels_lig1_l000"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-255_tip3ovl_amber_rels_vdwm_l100", "[ff][mutate][dyn][overlap][rels][charge][lj][L2]") { runFixture(fx("255_tip3ovl_amber_rels_vdwm_l100"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-256_trp_charmm_both_l000", "[ff][mutate][dyn][charge][lj][L2]") { runFixture(fx("256_trp_charmm_both_l000"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-257_trp_charmm_both_l100", "[ff][mutate][dyn][charge][lj][L2]") { runFixture(fx("257_trp_charmm_both_l100"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-258_tip4_ew_both_l050", "[ff][mutate][dyn][charge][lj][L2]") { runFixture(fx("258_tip4_ew_both_l050"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-259_tip4_ew_both_annih_l030", "[ff][mutate][dyn][charge][lj][L2]") { runFixture(fx("259_tip4_ew_both_annih_l030"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-260_tip4_ew_chg_l040", "[ff][mutate][dyn][charge][L2]") { runFixture(fx("260_tip4_ew_chg_l040"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-261_tip4_ew_lj_l060", "[ff][mutate][dyn][lj][L2]") { runFixture(fx("261_tip4_ew_lj_l060"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-262_tip4_ew_both_l000", "[ff][mutate][dyn][charge][lj][L2]") { runFixture(fx("262_tip4_ew_both_l000"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-263_tip4_ew_both_l100", "[ff][mutate][dyn][charge][lj][L2]") { runFixture(fx("263_tip4_ew_both_l100"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-264_tip4_cut_both_l050", "[ff][mutate][dyn][charge][lj][L2]") { runFixture(fx("264_tip4_cut_both_l050"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-265_tip4_cut_both_annih_l030", "[ff][mutate][dyn][charge][lj][L2]") { runFixture(fx("265_tip4_cut_both_annih_l030"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-266_tip4_cut_chg_l040", "[ff][mutate][dyn][charge][L2]") { runFixture(fx("266_tip4_cut_chg_l040"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-267_tip4_cut_lj_soft_l060", "[ff][mutate][dyn][lj][L2]") { runFixture(fx("267_tip4_cut_lj_soft_l060"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-268_tip4_cut_both_l000", "[ff][mutate][dyn][charge][lj][L2]") { runFixture(fx("268_tip4_cut_both_l000"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-269_tip4_cut_both_l100", "[ff][mutate][dyn][charge][lj][L2]") { runFixture(fx("269_tip4_cut_both_l100"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-270_tip4_ew_rels_lig1_l050", "[ff][mutate][dyn][rels][charge][lj][L2]") { runFixture(fx("270_tip4_ew_rels_lig1_l050"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-271_tip4_ew_rels_lig2_l040", "[ff][mutate][dyn][rels][charge][lj][L2]") { runFixture(fx("271_tip4_ew_rels_lig2_l040"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-272_tip4_ew_rels_vdwm_l040", "[ff][mutate][dyn][rels][charge][lj][L2]") { runFixture(fx("272_tip4_ew_rels_vdwm_l040"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-273_tip4_ew_rels3_l015", "[ff][mutate][dyn][rels][charge][lj][L2]") { runFixture(fx("273_tip4_ew_rels3_l015"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-274_tip4_cut_rels3_l085", "[ff][mutate][dyn][rels][charge][lj][L2]") { runFixture(fx("274_tip4_cut_rels3_l085"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-275_tip4_cut_rels_vdwm_l060", "[ff][mutate][dyn][rels][charge][lj][L2]") { runFixture(fx("275_tip4_cut_rels_vdwm_l060"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-276_tip4ovl_ew_rels_lig1_l050", "[ff][mutate][dyn][overlap][rels][charge][lj][L2]") { runFixture(fx("276_tip4ovl_ew_rels_lig1_l050"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-277_tip4ovl_cut_rels_vdwm_l100", "[ff][mutate][dyn][overlap][rels][charge][lj][L2]") { runFixture(fx("277_tip4ovl_cut_rels_vdwm_l100"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-279_tip3ovl_amber_m00v05", "[ff][mutate][dyn][overlap][charge][lj][L2]") { runFixture(fx("279_tip3ovl_amber_m00v05"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-280_tip3ovl_amber_m00p05_d1_l050", "[ff][mutate][dyn][overlap][charge][lj][L2]") { runFixture(fx("280_tip3ovl_amber_m00p05_d1_l050"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-284_water_rels_vdwm_n1_d2_l10", "[ff][mutate][dyn][rels][L2]") { runFixture(fx("284_water_rels_vdwm_n1_d2_l10"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-285_water_vsoft_m05_d2_l00", "[ff][mutate][dyn][scexp][L2]") { runFixture(fx("285_water_vsoft_m05_d2_l00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-286_hipwat_rsoft_m02_d2_l00", "[ff][mutate][dyn][repsc][L2]") { runFixture(fx("286_hipwat_rsoft_m02_d2_l00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-287_tip3_lj_m05_d2_l00", "[ff][mutate][dyn][charge][lj][L2]") { runFixture(fx("287_tip3_lj_m05_d2_l00"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-189_water_rels3_l100", "[ff][mutate][dyn][relstg][rels][L2]") { runFixture(fx("189_water_rels3_l100"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-190_water_rels3_l085", "[ff][mutate][dyn][relstg][rels][L2]") { runFixture(fx("190_water_rels3_l085"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-191_water_rels3_l070", "[ff][mutate][dyn][relstg][rels][L2]") { runFixture(fx("191_water_rels3_l070"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-192_water_rels3_l050", "[ff][mutate][dyn][relstg][rels][L2]") { runFixture(fx("192_water_rels3_l050"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-193_water_rels3_l030", "[ff][mutate][dyn][relstg][rels][L2]") { runFixture(fx("193_water_rels3_l030"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-194_water_rels3_l015", "[ff][mutate][dyn][relstg][rels][L2]") { runFixture(fx("194_water_rels3_l015"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-195_water_rels3_l000", "[ff][mutate][dyn][relstg][rels][L2]") { runFixture(fx("195_water_rels3_l000"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-197_water_rels2_l085", "[ff][mutate][dyn][relstg][rels][L2]") { runFixture(fx("197_water_rels2_l085"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-198_water_rels2_l015", "[ff][mutate][dyn][relstg][rels][L2]") { runFixture(fx("198_water_rels2_l015"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-199_water_rels3_gap_l025", "[ff][mutate][dyn][relstg][rels][L2]") { runFixture(fx("199_water_rels3_gap_l025"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-200_water_rels1_flip_l050", "[ff][mutate][dyn][relstg][rels][L2]") { runFixture(fx("200_water_rels1_flip_l050"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-201_water_rels1_lig2_exp_l015", "[ff][mutate][dyn][relstg][rels][L2]") { runFixture(fx("201_water_rels1_lig2_exp_l015"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-TI-050_water_qnt_ast_l05", "[ff][mutate][dyn][ti][ast][L2]") { runFixture(fx("050_water_qnt_ast_l05"), Fuse::Auto, LmdaMode::ThermIntg); }
TEST_CASE("MUTATE-DYN-TI-053_water_qnt_adt_l05", "[ff][mutate][dyn][ti][adt][L2]") { runFixture(fx("053_water_qnt_adt_l05"), Fuse::Auto, LmdaMode::ThermIntg); }
TEST_CASE("MUTATE-DYN-TI-116_water_rels_ye_vdwm_exp_l050", "[ff][mutate][dyn][ti][rels][L2]") { runFixture(fx("116_water_rels_ye_vdwm_exp_l050"), Fuse::Auto, LmdaMode::ThermIntg); }
TEST_CASE("MUTATE-DYN-202_hipwat_flux_ewald_l04", "[ff][mutate][dyn][cflux][L2]") { runFixture(fx("202_hipwat_flux_ewald_l04"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-203_apgas_cross_ewald_l04", "[ff][mutate][dyn][cflux][L2]") { runFixture(fx("203_apgas_cross_ewald_l04"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-204_aptetra_flux_l04", "[ff][mutate][dyn][cflux][L2]") { runFixture(fx("204_aptetra_flux_l04"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-206_hipwat_pol_ewald_dt_l04", "[ff][mutate][dyn][cflux][adtpol][L2]") { runFixture(fx("206_hipwat_pol_ewald_dt_l04"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-208_apgas_pol_ewald_dt_l04", "[ff][mutate][dyn][cflux][adtpol][L2]") { runFixture(fx("208_apgas_pol_ewald_dt_l04"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-210_hipwat_rel_lig1_ewald_l085", "[ff][mutate][dyn][cflux][rels][L2]") { runFixture(fx("210_hipwat_rel_lig1_ewald_l085"), Fuse::Auto); }
TEST_CASE("MUTATE-DYN-211_aptetra_rel_lig2_l015", "[ff][mutate][dyn][cflux][rels][L2]") { runFixture(fx("211_aptetra_rel_lig2_l015"), Fuse::Auto); }

TEST_CASE("MUTATE-gate", "[ff][mutate][gate][L2]") { runGateFixture(fx("083_water_rels_ye_l085")); }

TEST_CASE("MUTATE-repsc", "[ff][mutate][repsc][L2]")
{
   const RepscCase cases[] = {
      {"rsoft_a_neg_d1", 1, 5, 3, 1},
      {"rsoft_n05_d1", 1, 5, 0, 2},
      {"rsoft_n15_m3_d1", 1, 5, 3, 1},
      {"rsoft_m_neg_d1", 1, 5, 3, 1},
      {"rsoft_p05_d1", 1, 5, 3, 1},
      {"rsoft_n18_d2", 1, 5, 0, 2},
      {"rsoft_p15_d2", 1, 5, 3, 1},
      {"rsoft_n18_d1", 1, 1.8, 0, 2},
      {"rsoft_p15_d1", 1, 5, 3, 1.5},
      {"rsoft_default_d2", 1, 5, 3, 1},
      {"rsoft_disp_d2", 1, 5, 3, 1},
      {"rsoft_n1_d1", 1, 1, 0, 1},
      {"rsoft_n1_d2", 1, 1, 0, 1, "rsoft_n1_d1"},
      {"rsoft_n1_ost", 1, 1, 0, 1, "rsoft_n1_d1"},
   };
   for (const auto& c : cases)
      runRepscCase(c);
}

TEST_CASE("MUTATE-unsup-ljchg", "[ff][mutate][charge][lj][L2]")
{
   struct
   {
      const char* key;
      const char* refkey;
      double n = 1; ///< Soft core exponent of both keys.
   } const pairs[] = {
      {"mut_lj_deriv", "mut_lj_noderiv"},
      {"mut_chg_deriv", "mut_chg_noderiv"},
      {"mut_ljsoft_bad", "mut_lj_noderiv"},
      {"mut_ljsoft_d2", "mut_lj_noderiv"},
      {"mut_ljsoft_pw", "mut_lj_noderiv"},
      {"mut_ljsoft_n1_m04", "mut_lj_noderiv"},
      {"mut_ljsoft_m05_d2", "mut_ljsoft_n2", 2},
      {"mut_nolig_deriv", "mut_nolig_noderiv"},
   };
   // the lambda and plain kernel versions, up to 5e-5 apart in mixed
   // precision on the Trp-cage energy of 700 kcal/mol, and equal in double
   const double eps = testGetEps(2.0e-4, 1.0e-8);
   for (bool analyz : {true, false}) {
      for (const auto& p : pairs) {
         const double e = ljchgEnergy(p.key, p.n, analyz);
         const double eref = ljchgEnergy(p.refkey, p.n, analyz);
         CAPTURE(e, eref);
         REQUIRE(std::fabs(e - eref) < eps);
      }
   }
}

// LAMBDA-MODE turns on the sampling method it names along with the lambda
// derivative and the main lambda, an unknown mode none, and the derivative
// order picks the polarization path; tinker9 adopts each flag from the key
// parser (test_mutate.f:test_mutate_lmdamode).
TEST_CASE("MUTATE-lmdamode", "[ff][mutate][L2]")
{
   auto setup = [](const char* key, const char* extra) {
      INFO(key << " + " << extra);
      Fixture fx = {key, "water2", false, false, false, true};
      return std::make_unique<Setup>(fx, calc::xyz | calc::energy, extra);
   };
   {
      auto s = setup("093_water_lmda_qnt_l05", "\nLAMBDA-MODE abf\n");
      REQUIRE(use_abf);
      REQUIRE_FALSE(use_ost);
      REQUIRE_FALSE(use_meta);
      REQUIRE_FALSE(use_ti);
      REQUIRE(use_dlmda);
      REQUIRE(use_mainlmda);
   }
   {
      auto s = setup("093_water_lmda_qnt_l05", "\nLAMBDA-MODE meta\n");
      REQUIRE(use_meta);
      REQUIRE_FALSE(use_ost);
   }
   {
      auto s = setup("093_water_lmda_qnt_l05", "\nLAMBDA-MODE bogus\n");
      REQUIRE_FALSE(use_abf);
      REQUIRE_FALSE(use_ost);
      REQUIRE_FALSE(use_meta);
      REQUIRE_FALSE(use_ti);
      REQUIRE_FALSE(use_dlmda);
      REQUIRE_FALSE(use_lmdacv);
   }
   // pinned polarization stays on one state; mapped polarization takes the
   // dual topology under OST and the second derivatives
   {
      auto s = setup("113_water_lmda_ast_epin_l05", "\nLAMBDA-MODE ost\n");
      REQUIRE(use_ost);
      REQUIRE_FALSE(use_pdlmda);
      REQUIRE_FALSE(use_epdt);
      REQUIRE(use_prst);
   }
   {
      auto s = setup("095_water_lmda_mp05", "\nLAMBDA-MODE ost\n");
      REQUIRE(use_pdlmda);
      REQUIRE(use_epdt);
      REQUIRE_FALSE(use_prst);
   }
   {
      auto s = setup("095_water_lmda_mp05", "\nLAMBDA-DERIV\n");
      REQUIRE(use_dlmda);
      REQUIRE_FALSE(use_d2lmda);
      REQUIRE_FALSE(use_epdt);
      REQUIRE(use_prst);
   }
   {
      auto s = setup("095_water_lmda_mp05", "\nLAMBDA-DERIV2\n");
      REQUIRE(use_dlmda);
      REQUIRE(use_d2lmda);
      REQUIRE(use_epdt);
      REQUIRE_FALSE(use_prst);
   }
   // the convergence gate reads the deviation then the ratio, and a bare
   // keyword keeps the default tolerances
   {
      auto s = setup("093_water_lmda_qnt_l05", "\nLAMBDA-CONVCRI 5.0 0.2\n");
      REQUIRE(use_lmdacv);
      REQUIRE(lmdacvstd == 5.0);
      REQUIRE(lmdacvrat == 0.2);
   }
   {
      auto s = setup("093_water_lmda_qnt_l05", "\nLAMBDA-CONVCRI\n");
      REQUIRE(use_lmdacv);
      REQUIRE(lmdacvstd == 50.0);
      REQUIRE(lmdacvrat == 0.5);
   }
}

TEST_CASE("MUTATE-vsoft", "[ff][mutate][scexp][L2]")
{
   const VsoftCase cases[] = {
      {"vsoft_n05_d1", "vsoft_default_d1", 0.2, 5, 0, 2},
      {"vsoft_n15_d2", "vsoft_default_d2", 0.2, 5, 0, 2},
      {"vsoft_n15_ost", "vsoft_default_ost", 0.2, 5, 0, 2},
      {"vsoft_a_neg_d1", "vsoft_a07_d1", 0.7, 5, 0, 2},
      {"vsoft_m_neg_d1", "vsoft_default_d1", 0.2, 5, 0, 2},
      {"vsoft_p05_d1", "vsoft_default_d1", 0.2, 5, 0, 2},
      {"vsoft_p15_d2", "vsoft_default_d2", 0.2, 5, 0, 2},
      {"vsoft_n1_d2", "vsoft_n1_d1", 0.24, 1, 0, 1},
      {"vsoft_n1_ost", "vsoft_n1_d1", 0.24, 1, 0, 1},
      {"vsoft_n1_m05_d2", "vsoft_n1_d1", 0.24, 1, 0, 1},
   };
   for (const auto& c : cases)
      runVsoftCase(c);
}

// Lambda keywords given without a value are skipped, a negative sublambda is
// taken as zero and one above one as one, and OST sample settings that leave no
// samples are reset to their defaults, each leaving the energy of the key
// without them (test_mutate_unsup).
TEST_CASE("MUTATE-unsup-reset", "[ff][mutate][scexp][L2]")
{
   runVsoftCase({"mut_bare_kw", "vsoft_default_d1", 0.2, 5, 0, 2});
   runVsoftCase({"mut_elam_neg", "vsoft_default_d1", 0.2, 5, 0, 2});
   runVsoftCase({"mut_lam_big", "mut_lam_one", 0.7, 5, 0, 1.5});
   runVsoftCase({"mut_ost_reset", "vsoft_default_ost", 0.2, 5, 0, 2});
}

// A TI block, window equilibration ratio and FEP interval below their limits,
// and held OST ratios that leave no samples with an interval too short for its
// three phases, are each reset to their defaults (mutate.f), in the
// Fortran setup and in the copies tinker9 takes (test_mutate_sampreset).
TEST_CASE("MUTATE-sampreset", "[ff][mutate][L2]")
{
   {
      Fixture fx = {"mut_ti_reset", "water2", false, false, false, false};
      Setup s(fx, calc::xyz | calc::mass | calc::vmask);
      REQUIRE(use_ti);
      REQUIRE(thrmint::tinstepavg == 10);
      REQUIRE(tinstepavg == 10);
      REQUIRE(dlmda::lmdawinratio == 0.5);
      REQUIRE(fep::fepintv == 10);
      s.session.end();
   }
   {
      Fixture fx = {"mut_ost_reset", "water2", false, false, false, false};
      Setup s(fx, calc::xyz | calc::mass | calc::vmask);
      REQUIRE(use_ost);
      REQUIRE(dlmda::lmdaintv == 100);
      REQUIRE(dlmda::lmdaparatio == 0.3);
      REQUIRE(dlmda::lmdapbratio == 0.3);
      REQUIRE(lmdaintv == 100);
      REQUIRE(lmdaparatio == 0.3);
      REQUIRE(lmdapbratio == 0.3);
      REQUIRE(lmdanpa + lmdanpb + lmdanpc == 100);
      REQUIRE(lmdanpa == dlmda::lmdanpa);
      REQUIRE(lmdanpb == dlmda::lmdanpb);
      REQUIRE(lmdanpc == dlmda::lmdanpc);
      s.session.end();
   }
}

// The lambda sampling defaults of the Fortran setup reach the copies tinker9
// takes: OST, ABF and metadynamics share one lambda particle, interval and
// gaussian, OST and ABF move lambda at every step where metadynamics splits the
// interval, a held lambda gets a longer interval unless the key names one, and
// TI and FEP sample often (test_mutate.f:test_mutate_biasdef).
TEST_CASE("MUTATE-biasdef", "[ff][mutate][L2]")
{
   TestLmdaFlagGuard guard;
   const int rc = calc::xyz | calc::mass | calc::vmask;
   auto setup = [&](const char* key, const std::string& extra) {
      // other values first, so a setup that never sets them fails
      lmdaintv = 0;
      lmdamass = 0;
      lmdafric = 0;
      lmdadt = 0;
      hbias = 0;
      wlhist = 0;
      wfhist = 0;
      tinstepavg = 0;
      fepintv = 0;
      Fixture fx = {key, "water2", false, false, false, true};
      return std::make_unique<Setup>(fx, rc, extra.c_str());
   };
   const char* key = "093_water_lmda_qnt_l05";
   for (const char* mode : {"ost", "abf", "meta"}) {
      CAPTURE(mode);
      auto s = setup(key, std::string("\nlambda-mode ") + mode + "\n");
      REQUIRE((use_ost or use_abf or use_meta));
      REQUIRE_FALSE(use_lmdahold);
      REQUIRE(use_lmdalast);
      REQUIRE(lmdaintv == 10);
      REQUIRE(lmdanpa == (use_meta ? 3 : 10));
      REQUIRE(lmdanpb == (use_meta ? 3 : 0));
      REQUIRE(lmdanpc == (use_meta ? 4 : 10));
      REQUIRE(lmdamass == 0.06);
      REQUIRE(lmdafric == 1000.0);
      REQUIRE(lmdadt == 0.002);
      if (not use_abf) {
         REQUIRE(hbias == 0.00025);
         REQUIRE(wlhist == 0.01);
      }
      if (use_ost)
         REQUIRE(wfhist == 5.0);
      s->session.end();
   }
   {
      auto s = setup(key, "\nlambda-mode abf\nlambda-sample held\n");
      REQUIRE(use_lmdahold);
      REQUIRE(lmdaintv == 100);
      REQUIRE(lmdanpa == 30);
      REQUIRE(lmdanpb == 30);
      REQUIRE(lmdanpc == 40);
      s->session.end();
   }
   {
      auto s = setup(key, "\nlambda-mode abf\nlambda-interval 20\nlambda-sample held\n");
      REQUIRE(use_lmdahold);
      REQUIRE(lmdaintv == 20);
      s->session.end();
   }
   {
      auto s = setup("mut_fep_up", "");
      REQUIRE(use_fep);
      REQUIRE(fepintv == 10);
      s->session.end();
   }
   {
      auto s = setup("mut_fep_up", "\nlambda-mode ti\n");
      REQUIRE(use_ti);
      REQUIRE(tinstepavg == 10);
      s->session.end();
   }
}

// A LAMBDA of zero turns the evenly spaced TI and FEP windows around to climb
// from zero over the same lambda values as the default descending schedule, a
// LAMBDA of one keeps the descending schedule (mutate.f:mutate_window), and
// tinker9 adopts the schedule and the starting lambda as built
// (test_mutate_lmdastart).
TEST_CASE("MUTATE-lmdastart", "[ff][mutate][L2]")
{
   const int rc = calc::xyz | calc::mass | calc::vmask;
   {
      // a zero LAMBDA climbs over the default number of windows
      Fixture fx = {"mut_ti_reset", "water2", false, false, false, false};
      Setup s(fx, rc);
      REQUIRE(use_ti);
      REQUIRE(nlmdawin == 101);
      REQUIRE(mutant::lambda == 0.0);
      REQUIRE(lambda == 0.0);
      std::vector<double> up(dlmda::lmdawinlist, dlmda::lmdawinlist + 101);
      REQUIRE(lmdawinlist == up);
      REQUIRE(up[0] == 0.0);
      REQUIRE(up[100] == 1.0);
      for (int i = 1; i < 101; ++i)
         REQUIRE(up[i] > up[i - 1]);

      // the climbing windows mirror the descending ones exactly
      int nwin = 0, nwinset = 0;
      tinker_f_setlmdasched(&nwin, &nwinset);
      for (int i = 0; i < 101; ++i)
         REQUIRE(up[i] == dlmda::lmdawinlist[100 - i]);
      s.session.end();
   }
   {
      // a LAMBDA of one keeps the descending schedule
      Fixture fx = {"mut_ti_reset", "water2", false, false, false, false};
      Setup s(fx, rc, "\nlambda 1.0\n");
      REQUIRE(nlmdawin == 101);
      REQUIRE(mutant::lambda == 1.0);
      REQUIRE(lambda == 1.0);
      REQUIRE(lmdawinlist.size() == 101);
      REQUIRE(lmdawinlist[0] == 1.0);
      REQUIRE(lmdawinlist[100] == 0.0);
      s.session.end();
   }
   {
      // free energy perturbation climbs the same way
      Fixture fx = {"mut_fep_up", "water2", false, false, false, false};
      Setup s(fx, rc);
      REQUIRE(use_fep);
      REQUIRE(nlmdawin == 3);
      REQUIRE(lambda == 0.0);
      REQUIRE(lmdawinlist.size() == 3);
      REQUIRE(lmdawinlist[0] == 0.0);
      COMPARE_REALS(lmdawinlist[1], 0.5, 1.0e-12);
      REQUIRE(lmdawinlist[2] == 1.0);
      s.session.end();
   }
}

TEST_CASE("MUTATE-dspsc", "[ff][mutate][dspsc][disp][L2]")
{
   const DspscCase deriv[] = {
      {"dsoft_rs_neg_d1", "dsoft_default_d1", 2, 4, 1},
      {"dsoft_n05_d1", "dsoft_default_d1", 2, 4, 1},
      {"dsoft_q0_d1", "dsoft_default_d1", 2, 4, 1},
      {"dsoft_n15_d2", "dsoft_default_d1", 2, 4, 1, "\nLAMBDA-DERIV2\n"},
      {"dsoft_n1_q05_d2", "dsoft_n1_d1", 2, 1, 1, "\nLAMBDA-DERIV2\n"},
      {"dsoft_rs_big_d1", "dsoft_box_d1", 2, 4, 1},
   };
   for (const auto& c : deriv)
      runDspscCase(c, true);
   runDspscCase({"dsoft_rs_taper_d0", "dsoft_box_dcorr_d0", 2, 4, 1}, false);

   // The long range correction with lambda derivatives, against the same key
   // without them.
   const DspscCase corr = {"dsoft_dcorr_d1", "dsoft_dcorr_d0", 2, 4, 1};
   const double e = dspscEnergy(corr.key, corr, true);
   const double eref = dspscEnergy(corr.refkey, corr, false);
   COMPARE_REALS(e, eref, testGetEps(1.0e-4, 1.0e-8));
}

TEST_CASE("MUTATE-flags", "[ff][mutate][flags][L2]")
{
   runFlagsFixture(fx("095_water_lmda_mp05"), "\nLAMBDA-DERIV\n", false, false, false);
   runFlagsFixture(fx("095_water_lmda_mp05"), "\nLAMBDA-DERIV2\n", true, true, false);
   runFlagsFixture(fx("142_water_rels_st_l085"), "", false, false, true);
   runFlagsFixture(fx("083_water_rels_ye_l085"), "", true, true, true);
}

TEST_CASE("MUTATE-flat-single", "[ff][mutate][rels][flat][L2]") { runFlatFixture(fx("142_water_rels_st_l085"), false); }
TEST_CASE("MUTATE-flat-single-fused", "[ff][mutate][rels][flat][emplar][L2]") { runFlatFixture(fx("142_water_rels_st_l085"), true); }
// a slope of one term alone, which dual topology electrostatics does not have
TEST_CASE("MUTATE-flat-dual", "[ff][mutate][rels][flat][L2]") { runFlatFixture(fx("083_water_rels_ye_l085"), false, "\nele-singletopo\n"); }
TEST_CASE("MUTATE-flat-single-ne", "[ff][mutate][rels][flat][noewald][L2]") { runFlatFixture(fx("176_water_rels_st_ne_l085"), false); }
TEST_CASE("MUTATE-flat-single-ne-fused", "[ff][mutate][rels][flat][noewald][emplar][L2]") { runFlatFixture(fx("176_water_rels_st_ne_l085"), true); }
TEST_CASE("MUTATE-flat-dual-ne", "[ff][mutate][rels][flat][noewald][L2]") { runFlatFixture(fx("177_water_rels_ne_l085"), false, "\nele-singletopo\n"); }
// HIPPO and AMOEBA+, with the window of the relative legs above.
TEST_CASE("MUTATE-flat-single-chgpen", "[ff][mutate][flat][cflux][astpol][emplar][L2]")
{
   const char* window = "\nele-lmda-range 0.7 1.0\npol-lmda-range 0.7 1.0\n";
   for (const char* name : {"205_hipwat_pol_ewald_st_l04", "207_aptetra_pol_st_l04"}) {
      INFO(name);
      runFlatFixture(fx(name), false, window);
      runFlatFixture(fx(name), true, window);
   }
}
#endif

#endif
