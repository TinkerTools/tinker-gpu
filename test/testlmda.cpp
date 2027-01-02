#include "ff/atom.h"
#include "ff/dlmda.h"
#include "ff/energy.h"
#include "ff/evdw.h"
#include "ff/potent.h"
#include "tool/xtesthelper.h"

#include "test.h"
#include "testrt.h"
#include "tinker9.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <tinker/detail/boxes.hh>
#include <tinker/detail/mplpot.hh>
#include <tinker/detail/mutant.hh>
#include <tinker/routines.h>

using namespace tinker;

#if TINKER_GPULANG_CUDA

namespace {
struct Fixture
{
   const char* name;
   double eps = 1.0e-2;  ///< Finite difference stepsize, in lambda.
   double ntol = 1.0;    ///< Scale on the tolerances of the numerical derivatives.
   double dtol = 1.0e-4; ///< Tolerance of the analytical derivatives in double precision.
   const char* xyz = "testlmda/water2.xyz";         ///< Coordinates, under test/file.
   const char* prm = "commit_6fe8e913/water03.prm"; ///< Parameters, under test/file.
   /// Tolerance of the analytical second derivative in mixed precision. A
   /// steep staged map squares its slope into d2E/dL2, and large terms that
   /// cancel leave it 1e-3 to 2e-3 off there; a double build reproduces it.
   double d2tol = 1.0e-3;
   /// Finite difference stepsize of the numerical second derivative, when it
   /// differs from \c eps: a staged map whose dE/dL needs a small step can
   /// leave d2E/dL2 to mixed precision round-off there.
   double eps2 = 0;
};

const Fixture kFixtures[] = {
   {"01_water_adt_l05"},
   {"02_water_ast_l05"},
   {"03_water_adt_l06exp"},
   {"04_water_ast_l06exp"},
   {"05_water_ast_nodl_l05"},
   {"06_water_ast_vonly_l05"},
   {"07_water_ast_vcorr_l05"},
   {"08_water_ast_vcorr_annih_l05"},
   {"09_water_ast_vcorr_l06exp"},
   {"10_water_rels_vdwm_vcorr_annih_l05"},
   // at a step of 2e-3 the round-off of the other terms puts the numerical
   // d2E 0.19 off as a rule and up to 0.76 now and then, on the old build too
   {"11_water_rels_vdwm_vcorr_l050", 2.0e-3, 5.0},
   {"12_water_rels_lig1_l085", 4.0e-3, 3.0},
   {"13_water_rels_lig2_l015", 4.0e-3, 3.0, 5.0e-4},
   {"14_water_rels_lig1_ne_l085", 4.0e-3, 3.0},
   // the external field makes E_pol -134 kcal/mol, whose float-atomic noise in
   // mixed precision moves the finite difference d2E/dL2 by 0.49 +/- 0.10
   {"15_water_rels_lig1_nlist_exf_l085", 4.0e-3, 6.0},
   {"16_water_rels_lig1_st_l085", 4.0e-3, 3.0},
   {"17_water_rels_lig2_st_l015", 4.0e-3, 3.0},
   {"18_water_rels_lig1_st_ne_l085", 4.0e-3, 3.0},
   {"19_water_rels_lig1_st_polonly_l085", 4.0e-3, 3.0},
   {"20_water_rels_lig1_dt_polonly_l078", 4.0e-3, 3.0},
   {"21_water_rels_lig1_st_l088", 4.0e-3, 3.0},
   {"22_water_rels_lig1_dt_l088", 4.0e-3, 3.0},
   {"23_water_rels_3stg_l085", 4.0e-3, 3.0},
   {"24_ionwat_ewald_l05", 1.0e-2, 2.0, 1.0e-4, "testlmda/ionwat.xyz", "commit_ebe3611e/amoeba09.prm"},
   {"25_ionwat_ewald_nlist_l05", 1.0e-2, 2.0, 1.0e-4, "testlmda/ionwat.xyz", "commit_ebe3611e/amoeba09.prm"},
   {"26_ionwat_pol_ewald_l05", 1.0e-2, 2.0, 1.0e-4, "testlmda/ionwat.xyz", "commit_ebe3611e/amoeba09.prm"},
   {"27_water_rels_2stg_l075", 4.0e-3, 3.0},
   // charge penetration multipoles, with charge flux but for 40 (test_testlmda.f)
   {"28_hipwat_flux_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipwat.xyz", "commit_aad9340c/water21.prm"},
   {"29_hipwat_flux_ewald_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipwat.xyz", "commit_aad9340c/water21.prm"},
   {"30_hipwat_flux_ewald_nlist_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipwat.xyz", "commit_aad9340c/water21.prm"},
   {"31_hipwat_flux_ewald_lin_l00", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipwat.xyz", "commit_aad9340c/water21.prm"},
   {"32_aptetra_flux_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/aptetra.xyz", "commit_152ecec0/AMOEBAplus_Org.prm"},
   {"33_aptetra_flux_ewald_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/aptetra.xyz", "commit_152ecec0/AMOEBAplus_Org.prm"},
   {"34_aptetra_flux_ewald_nlist_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/aptetra.xyz",
      "commit_152ecec0/AMOEBAplus_Org.prm"},
   {"35_aptetra_flux_ewald_lin_l00", 1.0e-2, 1.0, 1.0e-4, "testlmda/aptetra.xyz", "commit_152ecec0/AMOEBAplus_Org.prm"},
   {"36_apgas_flux_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/apgas.xyz", "commit_152ecec0/AMOEBAplus_Org.prm"},
   {"37_apgas_cross_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/apgas.xyz", "commit_152ecec0/AMOEBAplus_Org.prm"},
   {"38_apgas_cross_lin_l00", 1.0e-2, 1.0, 1.0e-4, "testlmda/apgas.xyz", "commit_152ecec0/AMOEBAplus_Org.prm"},
   {"39_apgas_cross_ewald_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/apgas.xyz", "commit_152ecec0/AMOEBAplus_Org.prm"},
   {"40_hipmix_ewald_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"58_hipwat_flux_mlist_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipwat.xyz", "commit_aad9340c/water21.prm"},
   // polarization with charge penetration, in single topology
   {"41_hipwat_pol_st_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipwat.xyz", "commit_aad9340c/water21.prm"},
   {"42_hipwat_pol_ewald_st_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipwat.xyz", "commit_aad9340c/water21.prm"},
   {"43_hipwat_pol_ewald_nlist_st_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipwat.xyz", "commit_aad9340c/water21.prm"},
   {"44_hipwat_pol_ewald_lin_st_l00", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipwat.xyz", "commit_aad9340c/water21.prm"},
   {"46_aptetra_pol_st_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/aptetra.xyz", "commit_152ecec0/AMOEBAplus_Org.prm"},
   {"47_aptetra_pol_ewald_st_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/aptetra.xyz", "commit_152ecec0/AMOEBAplus_Org.prm"},
   {"48_aptetra_pol_ewald_nlist_st_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/aptetra.xyz",
      "commit_152ecec0/AMOEBAplus_Org.prm"},
   {"49_aptetra_pol_ewald_lin_st_l00", 1.0e-2, 1.0, 1.0e-4, "testlmda/aptetra.xyz",
      "commit_152ecec0/AMOEBAplus_Org.prm"},
   {"51_apgas_pol_st_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/apgas.xyz", "commit_152ecec0/AMOEBAplus_Org.prm"},
   {"53_hipmix_pol_ewald_st_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"57_hipwat_pol_split_st_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipwat.xyz", "commit_aad9340c/water21.prm"},
   // in dual topology, and relative legs; the AMOEBA+ legs take their
   // derivatives across a 0.3 wide stage, whose slope carries the polar-eps
   // convergence of each endpoint's dipoles into dF/dL at about 4e-4
   {"45_hipwat_pol_ewald_dt_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipwat.xyz", "commit_aad9340c/water21.prm"},
   {"50_aptetra_pol_ewald_dt_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/aptetra.xyz", "commit_152ecec0/AMOEBAplus_Org.prm"},
   {"52_apgas_pol_ewald_dt_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/apgas.xyz", "commit_152ecec0/AMOEBAplus_Org.prm"},
   {"54_hipmix_pol_ewald_dt_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"55_hipwat_group_ost_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipwat.xyz", "commit_aad9340c/water21.prm"},
   {"56_hipwat_pol_split_dt_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipwat.xyz", "commit_aad9340c/water21.prm", 4.0e-3},
   {"59_aptetra_pol_mlist_dt_l04", 1.0e-2, 1.0, 5.0e-4, "testlmda/aptetra.xyz", "commit_152ecec0/AMOEBAplus_Org.prm"},
   {"60_aptetra_rel_lig1_l085", 4.0e-3, 3.0, 6.0e-4, "testlmda/aptetra.xyz", "commit_152ecec0/AMOEBAplus_Org.prm",
      4.0e-3},
   {"61_aptetra_rel_lig2_l015", 4.0e-3, 3.0, 6.0e-4, "testlmda/aptetra.xyz", "commit_152ecec0/AMOEBAplus_Org.prm",
      4.0e-3},
   // the multipole brick spread makes the 39-atom grid sum order vary between
   // runs, which 4/eps^2 turns into 0.16 sd of the finite difference d2E/dL2
   // at a step of 4e-3; this step and tolerance keep it and the truncation of
   // dE/dL well inside their margins
   {"62_aptetra_rel_cross_l085", 6.0e-3, 5.0, 6.0e-4, "testlmda/aptetra.xyz", "commit_152ecec0/AMOEBAplus_Org.prm"},
   {"63_hipwat_rel_lig1_ewald_l085", 4.0e-3, 3.0, 1.0e-4, "testlmda/hipwat.xyz", "commit_aad9340c/water21.prm", 4.0e-3},
   // HIPPO polarization driven alone
   {"64_hipwat_pol_only_st_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipwat.xyz", "commit_aad9340c/water21.prm"},
   {"65_hipwat_pol_only_dt_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipwat.xyz", "commit_aad9340c/water21.prm"},
   // HIPPO polarization with exchange polarization
   {"66_expnaclus_na_dt_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/expnaclus.xyz", "commit_dd1761ac/expol.prm"},
   {"67_expnaclus_wat_dt_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/expnaclus.xyz", "commit_dd1761ac/expol.prm"},
   // the finite difference d2E/dL2 (-216) takes the round-off of the multipole
   // energy times 4/eps^2 in mixed precision, about 3x more with fast math in a
   // Release build, and dE/dL takes truncation above; this step keeps both at
   // about a third of their tolerances in Debug and Release
   {"68_expbox_ewald_dt_l04", 1.25e-2, 3.0, 1.0e-4, "testlmda/expbox.xyz", "commit_dd1761ac/expol.prm"},
   {"69_expnaclus_wat_st_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/expnaclus.xyz", "commit_dd1761ac/expol.prm"},
   {"70_expbox_ewald_st_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/expbox.xyz", "commit_dd1761ac/expol.prm"},
   {"71_expnaclus_na_lin_st_l00", 1.0e-2, 1.0, 1.0e-4, "testlmda/expnaclus.xyz", "commit_dd1761ac/expol.prm"},
   {"72_expbox_ewald_nlist_st_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/expbox.xyz", "commit_dd1761ac/expol.prm"},
   // charge transfer follows the polarization lambda in single topology whatever
   // the polarization topology, so 75's squared dual topology weight matches 74
   {"73_hipwat_ct_only_st_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipwat.xyz", "commit_aad9340c/water21.prm"},
   {"74_hipwat_ct_only_dt_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipwat.xyz", "commit_aad9340c/water21.prm"},
   {"75_hipwat_ct_only_dtexp_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipwat.xyz", "commit_aad9340c/water21.prm"},
   {"76_hipwat_ct_mlist_dt_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipwat.xyz", "commit_aad9340c/water21.prm"},
   {"77_hipwat_ct_lin_dt_l00", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipwat.xyz", "commit_aad9340c/water21.prm"},
   {"78_hipwat_pol_ct_split_st_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipwat.xyz", "commit_aad9340c/water21.prm"},
   {"79_hipwat_pol_ct_ewald_dt_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipwat.xyz", "commit_aad9340c/water21.prm"},
   {"80_aptetra_ct_st_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/aptetra.xyz", "commit_152ecec0/AMOEBAplus_Org.prm"},
   {"82_hipwat_ct_group_ost_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipwat.xyz", "commit_aad9340c/water21.prm"},
   {"83_hipwat_ct_off_st_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipwat.xyz", "commit_aad9340c/water21.prm"},
   {"84_aptetra_ct_rel_lig1_st_l085", 4.0e-3, 3.0, 1.0e-4, "testlmda/aptetra.xyz",
      "commit_152ecec0/AMOEBAplus_Org.prm"},
   {"85_aptetra_ct_rel_lig2_st_l015", 4.0e-3, 3.0, 1.0e-4, "testlmda/aptetra.xyz",
      "commit_152ecec0/AMOEBAplus_Org.prm"},
   {"86_aptetra_ct_rel_lig1_dt_l080", 4.0e-3, 3.0, 1.0e-4, "testlmda/aptetra.xyz",
      "commit_152ecec0/AMOEBAplus_Org.prm"},
   {"87_aptetra_ct_rel_lig2_dt_l020", 4.0e-3, 3.0, 1.0e-4, "testlmda/aptetra.xyz",
      "commit_152ecec0/AMOEBAplus_Org.prm"},
   {"88_aptetra_ct_rel_vdwm_l050", 4.0e-3, 3.0, 1.0e-4, "testlmda/aptetra.xyz", "commit_152ecec0/AMOEBAplus_Org.prm"},
   // the stage slope carries polar-eps convergence into dF/dL at about 4e-4, as
   // in 60-62, and its finite difference d2E/dL2 (-1652) is 4e-4 off at this step;
   // the mixed precision d2E/dL2 is 0.64 to 0.68 off on an RTX 4070, hence ntol 6
   {"89_aptetra_pol_ct_rel_lig1_ewald_l080", 4.0e-3, 6.0, 6.0e-4, "testlmda/aptetra.xyz",
      "commit_152ecec0/AMOEBAplus_Org.prm"},
   // d2E/dL2 is 1.4e-3 off in mixed precision; a double build reproduces it
   {"90_hipwat_pol_ct_rel_lig1_ewald_l080", 4.0e-3, 3.0, 1.0e-4, "testlmda/hipwat.xyz", "commit_aad9340c/water21.prm",
      4.0e-3},
   {"91_hipmix_rep_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"92_hipmix_rep_nlist_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"93_hipmix_rep_annih_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"94_hipmix_rep_taper_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"95_hipmix_rep_sc_m0p2_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"96_hipmix_rep_sc_real_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"97_hipmix_rep_l00", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"98_hipmix_rep_l10", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"99_hipmix_rep_sc_m0p2_l10", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"100_hipmix_rep_d1_n12_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"117_hipmix_rep_exp3_l08", 5.0e-3, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"101_hipmix_dsp_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"102_hipmix_dsp_nlist_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"103_hipmix_dsp_annih_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"104_hipmix_dsp_taper_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"105_hipmix_dsp_ewald_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"106_hipmix_dsp_ewald_nlist_annih_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"107_hipmix_dsp_sc_real_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"108_hipmix_dsp_ewald_n2_l00", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"109_hipmix_dsp_ewald_l10", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"110_hipmix_dsp_d1_n1_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"112_hipmix_dsp_ewald_group_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"113_hipmix_dsp_corr_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"114_hipmix_dsp_corr_annih_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"115_hipmix_dsp_corr_n1_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"116_hipmix_dsp_corr_n2_l00", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"118_water_vsoft_m15_p3_l05"},
   {"119_water_vsoft_m05_p1_l03"},
   // the cubic map leaves 0.058 of truncation at this step, growing as the step
   // squared, and mixed precision round-off has reached 0.16 in a full run, so
   // the step stays and the margin is doubled
   {"120_hipmix_dsp_ewald_exp3_l08", 5.0e-3, 2.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"121_hipmix_dsp_corr_exp3_l06", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"122_hipmix_rep_qnt_l045", 5.0e-3, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"123_hipmix_rep_inv_l03", 5.0e-3, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"124_hipmix_dsp_corr_qnt_l06", 5.0e-3, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   // the inverse map is gentle at lambda 0.4, so the full step keeps truncation
   // at 1e-3 and quarters the mixed precision round-off of the finite difference
   // d2E/dL2, 0.06 to 0.24 at a step of 5e-3 depending on the build and the GPU
   {"125_hipmix_dsp_ewald_inv_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"126_water_rep_rels_vdwm_l05", 1.0e-2, 1.0, 1.0e-4, "testlmda/water2.xyz", "commit_aad9340c/water21.prm"},
   {"127_water_rep_rels_vdwm_nlist_l05", 1.0e-2, 1.0, 1.0e-4, "testlmda/water2.xyz", "commit_aad9340c/water21.prm"},
   {"128_water_rep_rels_vdwm_annih_l05", 1.0e-2, 1.0, 1.0e-4, "testlmda/water2.xyz", "commit_aad9340c/water21.prm"},
   // the quintic map leaves 0.55 of truncation in d2E/dL2 at a step of 1e-2,
   // 0.1 at 5e-3, where mixed precision round-off starts to grow
   {"129_water_rep_rels_vdwm_qnt_l035", 5.0e-3, 2.0, 1.0e-4, "testlmda/water2.xyz", "commit_aad9340c/water21.prm"},
   // mid-way through the quintic window of the 0.4 wide vdwm leg, a step of
   // 1e-2 leaves 0.7 of truncation in dE/dL and 4e-3 still 0.11; at 1e-3 every
   // numerical gap is under 0.05
   {"130_water_rep_rels3_l050", 1.0e-3, 1.0, 1.0e-4, "testlmda/water2.xyz", "commit_aad9340c/water21.prm"},
   {"131_water_rep_rels3_l085", 1.0e-2, 1.0, 1.0e-4, "testlmda/water2.xyz", "commit_aad9340c/water21.prm"},
   {"132_water_rep_rels3_l015", 1.0e-2, 1.0, 1.0e-4, "testlmda/water2.xyz", "commit_aad9340c/water21.prm"},
   {"134_water_dsp_rels_vdwm_l05", 1.0e-2, 1.0, 1.0e-4, "testlmda/water2.xyz", "commit_aad9340c/water21.prm"},
   {"135_water_dsp_rels_vdwm_nlist_l05", 1.0e-2, 1.0, 1.0e-4, "testlmda/water2.xyz", "commit_aad9340c/water21.prm"},
   {"136_water_dsp_rels_vdwm_annih_l05", 1.0e-2, 1.0, 1.0e-4, "testlmda/water2.xyz", "commit_aad9340c/water21.prm"},
   {"137_water_dsp_rels_vdwm_corr_l03", 1.0e-2, 1.0, 1.0e-4, "testlmda/water2.xyz", "commit_aad9340c/water21.prm"},
   {"138_water_dsp_ewald_rels_vdwm_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/water2.xyz", "commit_aad9340c/water21.prm"},
   {"139_water_dsp_ewald_rels_vdwm_nlist_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/water2.xyz", "commit_aad9340c/water21.prm"},
   {"140_water_dsp_ewald_rels_vdwm_annih_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/water2.xyz", "commit_aad9340c/water21.prm"},
   {"141_water_dsp_ewald_rels_vdwm_qnt_l035", 1.0e-2, 1.0, 1.0e-4, "testlmda/water2.xyz", "commit_aad9340c/water21.prm"},
   // mid-way through the vdwm leg as 130 is, where a step of 1e-2 leaves 0.09
   // of truncation in dE/dL
   {"142_water_dsp_ewald_rels3_l050", 1.0e-3, 1.0, 1.0e-4, "testlmda/water2.xyz", "commit_aad9340c/water21.prm"},
   {"143_water_dsp_ewald_rels3_l085", 1.0e-2, 1.0, 1.0e-4, "testlmda/water2.xyz", "commit_aad9340c/water21.prm"},
   {"144_water_dsp_ewald_rels3_l015", 1.0e-2, 1.0, 1.0e-4, "testlmda/water2.xyz", "commit_aad9340c/water21.prm"},
   {"146_water_dsp_ewald_annih_all_l00", 1.0e-2, 1.0, 1.0e-4, "testlmda/water2.xyz", "commit_aad9340c/water21.prm"},
   {"147_water_dhal_l05", 1.0e-2, 1.0, 1.0e-4, "testlmda/water2.xyz", "commit_6bd0b6fd/water03.prm"},
   {"148_water_dhal_rels_vdwm_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/water2.xyz", "commit_6bd0b6fd/water03.prm"},
   // mid-way through the 0.3 wide quintic ligand legs, as the staged charging
   // fixtures are: a step of 1e-2 leaves 0.46 of truncation in dE/dL, and
   // mixed precision round-off in d2E/dL2 reaches 0.4 at 4e-3
   {"149_water_dhal_rels3_l015", 4.0e-3, 3.0, 1.0e-4, "testlmda/water2.xyz", "commit_6bd0b6fd/water03.prm"},
   {"150_water_dhal_rels3_l085", 4.0e-3, 3.0, 1.0e-4, "testlmda/water2.xyz", "commit_6bd0b6fd/water03.prm"},
   {"151_water_dhal_rels_vdwm_damp_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/water2.xyz", "commit_6bd0b6fd/water03.prm"},
   // The TIP3P box under Ewald in mixed precision: the float atomics of the
   // charge grid and the single precision charge scaling leave d2E/dL2 a
   // numerical difference 0.1 +/- 0.1 off at this step, up to 0.25, by either
   // the fused or the separate charge and Lennard-Jones kernels; a larger step
   // lets the soft core truncation into dV/dL.
   {"153_tip3_lj_l04", 1.0e-2, 2.0, 1.0e-4, "testlmda/tip3box.xyz", "commit_350df099/amber99sb.prm"},
   {"154_tip3_lj_nlist_soft_l03", 1.0e-2, 2.0, 1.0e-4, "testlmda/tip3box.xyz", "commit_350df099/amber99sb.prm"},
   {"155_tip3_lj_lights_annih_l03", 1.0e-2, 2.0, 1.0e-4, "testlmda/tip3box.xyz", "commit_350df099/amber99sb.prm"},
   {"156_tip3_chg_l04", 1.0e-2, 2.0, 1.0e-4, "testlmda/tip3box.xyz", "commit_350df099/amber99sb.prm"},
   // the charge scaling alone takes this one -0.24 +/- 0.06 off, up to -0.42
   {"157_tip3_both_nlist_l06", 1.0e-2, 3.0, 1.0e-4, "testlmda/tip3box.xyz", "commit_350df099/amber99sb.prm"},
   {"158_tip3_both_lights_inv_l05", 1.0e-2, 2.0, 1.0e-4, "testlmda/tip3box.xyz", "commit_350df099/amber99sb.prm"},
   {"160_trp_both_cut_neutral_l05", 1.0e-2, 1.0, 1.0e-4, "trpcage/trp_charmm.xyz", "commit_11e84c69/charmm19.prm"},
   {"162_trp_chg_exfield_l05", 1.0e-2, 1.0, 1.0e-4, "trpcage/trp_charmm.xyz", "commit_11e84c69/charmm19.prm"},
   {"163_tip3_rels_lig2_l04", 1.0e-2, 2.0, 1.0e-4, "testlmda/tip3box.xyz", "commit_350df099/amber99sb.prm"},
   {"164_tip3_rels_vdwm_nlist_l04", 1.0e-2, 2.0, 1.0e-4, "testlmda/tip3box.xyz", "commit_350df099/amber99sb.prm"},
   // mid-way through the 0.3 wide quintic ligand legs, as 149 and 150 are, on
   // a larger box: a step of 1e-2 leaves 0.3 of truncation in dE/dL, while at
   // 4e-3 the float atomics of the charge grid move d2E/dL2 by up to 0.9; at
   // 6e-3 they leave 0.13 and 0.22 of truncation in dE/dL and dF/dL and up to
   // 0.55 of round-off in d2E/dL2 here and 0.80 on a GTX 1070, and the squared
   // slope of the map takes the mixed precision analytical d2E/dL2 2.7e-3 off
   // here and 3.1e-3 on a V100, hence its margin of 5e-3; d2E/dL2 takes a step
   // of 1.2e-2, where its truncation is only 0.07 (0.02 at 6e-3) and the
   // round-off is quartered
   {"165_tip3_rels3_l015", 6.0e-3, 4.0, 1.0e-4, "testlmda/tip3box.xyz", "commit_350df099/amber99sb.prm", 5.0e-3, 1.2e-2},
   {"166_tip3_rels3_lights_l085", 6.0e-3, 4.0, 1.0e-4, "testlmda/tip3box.xyz", "commit_350df099/amber99sb.prm", 5.0e-3, 1.2e-2},
   // the charges are linear in lambda and the energy quadratic, so a longer step
   // has no truncation; at 1e-2 round-off leaves mixed precision d2E/dL2 0.18 to
   // 0.23 off, at 5e-2 0.004
   {"167_trp_chg_ewald_l05", 1.0e-2, 1.0, 1.0e-4, "trpcage/trp_charmm.xyz", "commit_11e84c69/charmm19.prm", 1.0e-3, 5.0e-2},
   // the AMOEBA water box in its truncated octahedron, both ligands near a
   // hexagonal face (test_testlmda.f cases 168 to 173)
   {"168_octwat_pol_ewald_st_l05", 1.0e-2, 1.0, 1.0e-4, "trunc8/octwater.xyz", "commit_6fe8e913/water03.prm"},
   // the 777 atom box leaves the mixed precision finite difference d2E/dL2
   // +3.5 off at a step of 4e-3, +0.75 at 1e-2 and +0.22 to +0.30 at 2e-2,
   // where the gentle maps keep truncation under 0.06 (0.007 here, 0.06 in 172);
   // ntol 3 leaves room for the run-to-run spread on other GPUs
   {"169_octwat_all_vcorr_nlist_dt_l04", 2.0e-2, 3.0, 1.0e-4, "trunc8/octwater.xyz", "commit_6fe8e913/water03.prm"},
   // mid-way through the 0.3 wide quintic ligand legs a step of 4e-3 leaves 0.08
   // of truncation in dE/dL and 0.14 in dF/dL, but mixed precision round-off
   // takes d2E/dL2 3 to 4 off there; at 2e-2 it is 0.2 off and the double
   // precision truncation of d2E/dL2 is 0.03, so it takes that step
   {"170_octwat_rels3_l085", 4.0e-3, 3.0, 1.0e-4, "trunc8/octwater.xyz", "commit_6fe8e913/water03.prm", 1.0e-3, 2.0e-2},
   {"171_octwat_rels3_l015", 4.0e-3, 3.0, 1.0e-4, "trunc8/octwater.xyz", "commit_6fe8e913/water03.prm", 1.0e-3, 2.0e-2},
   {"172_octwat_rels_vdwm_vcorr_nlist_l05", 2.0e-2, 2.0, 1.0e-4, "trunc8/octwater.xyz",
      "commit_6fe8e913/water03.prm"},
   {"173_octwat_rels_lig1_st_l085", 4.0e-3, 3.0, 1.0e-4, "trunc8/octwater.xyz", "commit_6fe8e913/water03.prm"},
   // the first water decoupled with the correction under a sharp cutoff, whose
   // virial carries the boundary term (test_testlmda.f case 174)
   {"174_octwat_ast_vcorr_trunc_nlist_l05", 2.0e-2, 2.0, 1.0e-4, "trunc8/octwater.xyz",
      "commit_6fe8e913/water03.prm"},
   // AMOEBA water with the bond and angle charge flux of HIPPO water, so flux
   // meets Thole damped multipoles with no charge penetration (test_testlmda.f
   // cases 175 to 179)
   {"175_water_flux_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/water2.xyz", "commit_6bd0b6fd/water03.prm"},
   {"176_water_flux_ewald_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/water2.xyz", "commit_6bd0b6fd/water03.prm"},
   {"177_water_pol_flux_ewald_st_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/water2.xyz", "commit_6bd0b6fd/water03.prm"},
   {"178_water_pol_flux_dt_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/water2.xyz", "commit_6bd0b6fd/water03.prm"},
   {"179_water_pol_flux_ewald_dt_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/water2.xyz", "commit_6bd0b6fd/water03.prm"},
   // soft cores of a linear lambda power or a fractional shift exponent
   // (test_testlmda.f cases 180 to 188)
   {"180_water_vsoft_n1_l00"},
   {"181_water_vsoft_n1_nlist_l04"},
   {"182_water_vsoft_n1_vcorr_l00"},
   {"183_water_rels_vdwm_n1_l05"},
   {"184_hipmix_rep_sc_m02_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"185_hipmix_rep_n1_l00", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"186_hipmix_rep_n1_nlist_l04", 1.0e-2, 1.0, 1.0e-4, "testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm"},
   {"187_tip3_lj_m05_nlist_l03", 1.0e-2, 2.0, 1.0e-4, "testlmda/tip3box.xyz", "commit_350df099/amber99sb.prm"},
   {"188_tip3_lj_m15_l03", 1.0e-2, 2.0, 1.0e-4, "testlmda/tip3box.xyz", "commit_350df099/amber99sb.prm"},
   // the tail of 147 with a linear lambda power (test_testlmda.f case 189)
   {"189_water_dhal_n1_l00", 1.0e-2, 1.0, 1.0e-4, "testlmda/water2.xyz", "commit_6bd0b6fd/water03.prm"},
};

// The fixture of a given name. Cases look their fixture up by name so that
// retiring a fixture does not shift every case after it.
const Fixture& fx(const char* name)
{
   for (const auto& f : kFixtures)
      if (std::string(f.name) == name)
         return f;
   FAIL("no testlmda fixture named " << name);
   return kFixtures[0];
}

// The derivatives a fixture key asks for are on, so that a key whose request is
// lost cannot pass against references that vanish (146).
void requireKeyDerivs(const std::string& keyname)
{
   std::ifstream fin(keyname);
   std::string line;
   bool d1 = false, d2 = false;
   while (std::getline(fin, line)) {
      std::string word;
      std::istringstream(line) >> word;
      std::transform(word.begin(), word.end(), word.begin(), ::toupper);
      d1 = d1 or word == "LAMBDA-DERIV" or word == "LAMBDA-DERIV2";
      d2 = d2 or word == "LAMBDA-DERIV2";
   }
   if (d1)
      REQUIRE(use_dlmda);
   if (d2)
      REQUIRE(use_d2lmda);
}

// With analyz off the fixture runs as dynamics does: the terms keep no lambda
// derivative buffers of their own and add into the shared ones, so only the
// totals are reported and compared.
void runFixture(const Fixture& fx, bool analyz = true)
{
   // The lambda fixtures leave the derivative machinery switched on; clear it
   // once the case ends, however it ends.
   TestLmdaFlagReset lmdaReset;

   const std::string files = TINKER9_DIRSTR "/test/file/";
   const std::string xyzname = testBaseName(fx.xyz);

   TestFile fxyz(files + fx.xyz, xyzname);
   std::string keyname = std::string(fx.name) + ".key";
   // the references are Tinker's, which has no dual topology electrostatics
   TestFile fkey(files + "testlmda/" + keyname, keyname, "\nele-singletopo\n");
   TestFile fprm(files + fx.prm);

   const char* argv[] = {"dummy", xyzname.c_str(), "-k", keyname.c_str()};
   int argc = 4;

   TestSession session(argc, argv);

   FdTestOptions opts;
   opts.analyt = true;
   opts.numer = true;
   opts.eps = fx.eps;

   rc_flag = testlmdaFlags(opts);
   if (not analyz)
      rc_flag &= ~calc::analyz;
   session.init();
   requireKeyDerivs(keyname);
   if (not analyz) {
      if (use_dlmda)
         REQUIRE(dedl_buf != nullptr);
      testRequireSharedLmdaBuffers();
#if TINKER_GPULANG_CUDA
      // Single topology with one lambda runs in one kernel. That of AMOEBA has no charge flux.
      if (use_emast and use_epast and use(Potent::MPOLE) and use(Potent::POLAR) and polTracksEle()
         and (mplpot::use_chgpen or not use(Potent::CHGFLX)))
         REQUIRE(testElecFused());
#endif
   }
   // The total and, under analysis, the van der Waals, multipole and
   // polarization breakdown.
   const int nterm = analyz ? 4 : 1;

   auto r = testlmdaEvaluate(opts);
   // A fixture with its own second derivative step takes the numerical d2E/dL2
   // from a second pass at that step; the first derivatives keep the first.
   if (fx.eps2 > 0) {
      FdTestOptions opts2 = opts;
      opts2.eps = fx.eps2;
      auto r2 = testlmdaEvaluate(opts2);
      for (int k = 0; k < nlmdacol; ++k)
         r.nd2edl2[k] = r2.nd2edl2[k];
   }
   TestReference reffile(std::string(TINKER9_DIRSTR "/test/ref/testlmda/") + fx.name + ".txt");
   const TestLmdaReference& ref = reffile.getLmda();
   REQUIRE((int)ref.lgrad.size() >= n);

   const double eps_d = testGetEps(1.0e-3, fx.dtol);
   const double eps_d2 = testGetEps(fx.d2tol, fx.dtol);
   // dV/dL is printed with 3 decimals in the references.
   const double eps_v = 1.0e-2;

   // ---- Analytical values against the reference ----------------------------
   for (int k = 0; k < nterm; ++k) {
      COMPARE_REALS(r.dedl[k], ref.dedl[k], eps_d);
      COMPARE_REALS(r.d2edl2[k], ref.d2edl2[k], eps_d2);
   }
   COMPARE_GRADIENT_FLAT(r.dfdl, ref.lgrad, eps_d);
   COMPARE_VIR9(r.dvirdl, ref.dvdl, eps_v);

   // ---- Numerical values against the same reference ------------------------
   // Central-difference truncation dominates here; the second derivatives carry
   // an extra factor of 1/eps of it.
   const double eps_n1 = 5.0e-2 * fx.ntol;
   const double eps_n2 = 2.0e-1 * fx.ntol;
   const double eps_nf = 1.0e-1 * fx.ntol;
   // No looser than half the value above a floor at the truncation error, so
   // that a numerical derivative of zero cannot pass for a small one. In mixed
   // precision round-off dominates the second derivative, which keeps its
   // absolute tolerance there.
   const double floor_n2 = testGetEps(eps_n2, 2.0e-2 * fx.ntol);
   auto nearRef = [](double eps, double ref, double floor) {
      return std::min(eps, std::max(0.5 * std::abs(ref), floor));
   };
   for (int k = 0; k < nterm; ++k) {
      COMPARE_REALS(r.ndedl[k], ref.dedl[k], nearRef(eps_n1, ref.dedl[k], 2.0e-3 * fx.ntol));
      COMPARE_REALS(r.nd2edl2[k], ref.d2edl2[k], nearRef(eps_n2, ref.d2edl2[k], floor_n2));
   }
   COMPARE_GRADIENT_FLAT(r.ndfdl, ref.lgrad, eps_nf);
   COMPARE_VIR9(r.ndvirdl, ref.dvdl, eps_nf);

   session.end();
}

// The analytical lambda derivatives of a fixture from two energy calls in a row
// agree, as a dynamics run takes them step after step.
void runRepeatedFixture(const Fixture& fx)
{
   TestLmdaFlagReset lmdaReset;

   const std::string files = TINKER9_DIRSTR "/test/file/";
   const std::string xyzname = testBaseName(fx.xyz);
   TestFile fxyz(files + fx.xyz, xyzname);
   std::string keyname = std::string(fx.name) + ".key";
   TestFile fkey(files + "testlmda/" + keyname, keyname);
   TestFile fprm(files + fx.prm);

   const char* argv[] = {"dummy", xyzname.c_str(), "-k", keyname.c_str()};
   int argc = 4;
   TestSession session(argc, argv);

   FdTestOptions opts;
   opts.analyt = true;
   rc_flag = testlmdaFlags(opts);
   session.init();
   energy(calc::v1);
   const double dedl1 = dedl, depdl1 = depdl;
   energy(calc::v1);
   const double eps = testGetEps(1.0e-5, 1.0e-10);
   COMPARE_REALS(dedl, dedl1, eps);
   COMPARE_REALS(depdl, depdl1, eps);
   session.end();
}

// A fixture whose key tinker9 refuses as it sets up (testRefusedFixture). The
// throws come before pmeData() opens anything a later case could trip on.
void runRefusedFixture(const Fixture& fx, const char* what)
{
   FdTestOptions opts;
   opts.analyt = true;
   opts.numer = true;
   testRefusedFixture("testlmda", fx.name, fx.xyz, fx.prm, testlmdaFlags(opts), what);
}

// The long range correction from its class sums against Fortran evcorr1 at a
// few van der Waals lambdas, for the van der Waals (dsp false) or the
// dispersion correction, with its virial, which is minus the energy and, under
// a sharp cutoff, minus a third of the boundary term. Fortran takes the second
// lambda derivative only with use_d2lmda. evcorr1 compares its whole
// character*6 mode, so the mode is padded to six characters.
void runLrcFixture(const Fixture& fx, bool dsp)
{
   TestLmdaFlagReset lmdaReset;

   const std::string files = TINKER9_DIRSTR "/test/file/";
   const std::string xyzname = testBaseName(fx.xyz);
   TestFile fxyz(files + fx.xyz, xyzname);
   std::string keyname = std::string(fx.name) + ".key";
   TestFile fkey(files + "testlmda/" + keyname, keyname);
   TestFile fprm(files + fx.prm);

   const char* argv[] = {"dummy", xyzname.c_str(), "-k", keyname.c_str()};
   int argc = 4;
   TestSession session(argc, argv);
   rc_flag = calc::xyz | calc::mass | calc::energy;
   session.init();

   LrcSums ls;
   lrcSetup(ls, dsp);
   REQUIRE(ls.s0 != 0);
   REQUIRE(ls.s1 != 0);
   const double vol = boxes::volbox;
   const double saved = mutant::vlambda;
   for (double vl : {0.0, 0.3, 0.7, 1.0}) {
      INFO("vlambda " << vl);
      mutant::vlambda = vl;
      double elrc, vlrc, delrc, dvlrc, d2elrc;
      if (dsp)
         tinker_f_evcorr1({const_cast<char*>("DISP  "), 6}, &elrc, &vlrc, &delrc, &dvlrc, &d2elrc);
      else
         tinker_f_evcorr1({const_cast<char*>("VDW   "), 6}, &elrc, &vlrc, &delrc, &dvlrc, &d2elrc);
      // with respect to vlambda itself
      const LmdaFn f = lrcEval(ls, {vl, 1, 0}, true);
      const LmdaFn w = lrcVirial(ls, {vl, 1, 0}, true);
      const double e = f.f, de = f.d1, d2e = f.d2;
      auto near = [](double a, double b) { return std::fabs(a - b) <= 1.0e-12 * std::fabs(b) + 1.0e-15; };
      CAPTURE(fx.name, e / vol, elrc, de / vol, delrc, d2e / vol, d2elrc, w.f / vol, vlrc, w.d1 / vol, dvlrc);
      REQUIRE(near(e / vol, elrc));
      REQUIRE(near(de / vol, delrc));
      REQUIRE(near(d2e / vol, d2elrc));
      REQUIRE(near(w.f / vol, vlrc));
      REQUIRE(near(w.d1 / vol, dvlrc));
   }
   mutant::vlambda = saved;
}

// What the long range correction adds to the energy, its lambda derivatives,
// the virial and its lambda derivative, as the difference of the fixture's key
// with and without its correction keyword, against Fortran evcorr1 carried to
// the main lambda. The key keeps only the term that owns the correction; its
// cubic van der Waals map puts both map derivatives into the chain rule. The
// keywords in \c extra go into both keys, as "truncate" does for a sharp cutoff.
void runLrcChainFixture(const Fixture& fx, bool dsp, const char* extra = "")
{
   TestLmdaFlagReset lmdaReset;

   const std::string files = TINKER9_DIRSTR "/test/file/";
   const std::string xyzname = testBaseName(fx.xyz);
   TestFile fxyz(files + fx.xyz, xyzname);
   TestFile fprm(files + fx.prm);

   std::ifstream fin(files + "testlmda/" + fx.name + ".key");
   REQUIRE(fin.good());
   const char* corr = dsp ? "disp-correction" : "vdw-correction";
   std::string with, without, line;
   bool found = false;
   while (std::getline(fin, line)) {
      with += line + "\n";
      if (line.rfind(corr, 0) == 0)
         found = true;
      else
         without += line + "\n";
   }
   REQUIRE(found);
   const std::string only = std::string(dsp ? "dispersionterm only\n" : "vdwterm only\n") + extra;
   with += only;
   without += only;

   struct Terms
   {
      double e, dedl, d2edl2, vir[9], dvirdl[9];
   };
   double want[5] = {};
   auto run = [&](const std::string& content, bool expect) {
      const std::string keyname = std::string(fx.name) + "_lrc.key";
      TestFile fkey("", keyname, content);
      const char* argv[] = {"dummy", xyzname.c_str(), "-k", keyname.c_str()};
      int argc = 4;
      TestSession session(argc, argv);
      FdTestOptions opts;
      opts.analyt = true;
      opts.numer = false;
      rc_flag = testlmdaFlags(opts);
      session.init();

      energy(calc::v1);
      // energy() maps the main lambda onto the sub-lambdas.
      REQUIRE(use_d2lmda);
      REQUIRE(dvldlmda != 0);
      REQUIRE(d2vldlmda2 != 0);
      Terms t;
      t.e = esum;
      t.dedl = dedl;
      t.d2edl2 = d2edl2;
      for (int k = 0; k < 9; ++k) {
         t.vir[k] = vir[k];
         t.dvirdl[k] = dvirdl[k];
      }

      if (expect) {
         // Fortran at the vdw lambda tinker9 holds.
         const double saved = mutant::vlambda;
         mutant::vlambda = vlam;
         double elrc, vlrc, delrc, dvlrc, d2elrc;
         if (dsp)
            tinker_f_evcorr1({const_cast<char*>("DISP  "), 6}, &elrc, &vlrc, &delrc, &dvlrc, &d2elrc);
         else
            tinker_f_evcorr1({const_cast<char*>("VDW   "), 6}, &elrc, &vlrc, &delrc, &dvlrc, &d2elrc);
         mutant::vlambda = saved;
         want[0] = elrc;
         want[1] = delrc * dvldlmda;
         want[2] = d2elrc * dvldlmda * dvldlmda + delrc * d2vldlmda2;
         want[3] = vlrc;
         want[4] = dvlrc * dvldlmda;
         REQUIRE(want[1] != 0);
         REQUIRE(want[2] != 0);
      }
      return t;
   };
   const Terms a = run(with, true);
   const Terms b = run(without, false);

   // The box volume is a real, which leaves the correction float round-off
   // apart from Fortran in mixed precision.
   const double rel = testGetEps(1.0e-5, 1.0e-10);
   auto near = [&](double x, double y) { return std::fabs(x - y) <= rel * std::fabs(y) + 1.0e-12; };
   CAPTURE(fx.name, a.e - b.e, want[0], a.dedl - b.dedl, want[1], a.d2edl2 - b.d2edl2, want[2]);
   REQUIRE(near(a.e - b.e, want[0]));
   REQUIRE(near(a.dedl - b.dedl, want[1]));
   REQUIRE(near(a.d2edl2 - b.d2edl2, want[2]));
   for (int k = 0; k < 9; ++k) {
      const bool diag = (k == 0 or k == 4 or k == 8);
      CAPTURE(k, a.vir[k] - b.vir[k], a.dvirdl[k] - b.dvirdl[k], want[3], want[4]);
      REQUIRE(near(a.vir[k] - b.vir[k], diag ? want[3] : 0));
      REQUIRE(near(a.dvirdl[k] - b.dvirdl[k], diag ? want[4] : 0));
   }
}
}

TEST_CASE("TESTLMDA-01_water_adt_l05", "[ff][testlmda][L3]") { runFixture(fx("01_water_adt_l05")); }
TEST_CASE("TESTLMDA-02_water_ast_l05", "[ff][testlmda][L3]") { runFixture(fx("02_water_ast_l05")); }
TEST_CASE("TESTLMDA-03_water_adt_l06exp", "[ff][testlmda][L3]") { runFixture(fx("03_water_adt_l06exp")); }
TEST_CASE("TESTLMDA-04_water_ast_l06exp", "[ff][testlmda][L3]") { runFixture(fx("04_water_ast_l06exp")); }
TEST_CASE("TESTLMDA-05_water_ast_nodl_l05", "[ff][testlmda][L3]") { runFixture(fx("05_water_ast_nodl_l05")); }
TEST_CASE("TESTLMDA-06_water_ast_vonly_l05", "[ff][testlmda][L3]") { runFixture(fx("06_water_ast_vonly_l05")); }
TEST_CASE("TESTLMDA-07_water_ast_vcorr_l05", "[ff][testlmda][L3]") { runFixture(fx("07_water_ast_vcorr_l05")); }
TEST_CASE("TESTLMDA-08_water_ast_vcorr_annih_l05", "[ff][testlmda][L3]") { runFixture(fx("08_water_ast_vcorr_annih_l05")); }
TEST_CASE("TESTLMDA-09_water_ast_vcorr_l06exp", "[ff][testlmda][L3]") { runFixture(fx("09_water_ast_vcorr_l06exp")); }
TEST_CASE("TESTLMDA-10_water_rels_vdwm_vcorr_annih_l05", "[ff][testlmda][rdt][L3]") { runFixture(fx("10_water_rels_vdwm_vcorr_annih_l05")); }
TEST_CASE("TESTLMDA-11_water_rels_vdwm_vcorr_l050", "[ff][testlmda][rdt][L3]") { runFixture(fx("11_water_rels_vdwm_vcorr_l050")); }
TEST_CASE("TESTLMDA-12_water_rels_lig1_l085", "[ff][testlmda][rdt][L3]") { runFixture(fx("12_water_rels_lig1_l085")); }
TEST_CASE("TESTLMDA-13_water_rels_lig2_l015", "[ff][testlmda][rdt][L3]") { runFixture(fx("13_water_rels_lig2_l015")); }
TEST_CASE("TESTLMDA-14_water_rels_lig1_ne_l085", "[ff][testlmda][rdt][L3]") { runFixture(fx("14_water_rels_lig1_ne_l085")); }
TEST_CASE("TESTLMDA-15_water_rels_lig1_nlist_exf_l085", "[ff][testlmda][rdt][L3]") { runFixture(fx("15_water_rels_lig1_nlist_exf_l085")); }
TEST_CASE("TESTLMDA-16_water_rels_lig1_st_l085", "[ff][testlmda][rdt][L3]") { runFixture(fx("16_water_rels_lig1_st_l085")); }
TEST_CASE("TESTLMDA-17_water_rels_lig2_st_l015", "[ff][testlmda][rdt][L3]") { runFixture(fx("17_water_rels_lig2_st_l015")); }
TEST_CASE("TESTLMDA-18_water_rels_lig1_st_ne_l085", "[ff][testlmda][rdt][L3]") { runFixture(fx("18_water_rels_lig1_st_ne_l085")); }
TEST_CASE("TESTLMDA-19_water_rels_lig1_st_polonly_l085", "[ff][testlmda][rdt][L3]") { runFixture(fx("19_water_rels_lig1_st_polonly_l085")); }
TEST_CASE("TESTLMDA-20_water_rels_lig1_dt_polonly_l078", "[ff][testlmda][rdt][L3]") { runFixture(fx("20_water_rels_lig1_dt_polonly_l078")); }
TEST_CASE("TESTLMDA-21_water_rels_lig1_st_l088", "[ff][testlmda][rdt][L3]") { runFixture(fx("21_water_rels_lig1_st_l088")); }
TEST_CASE("TESTLMDA-22_water_rels_lig1_dt_l088", "[ff][testlmda][rdt][L3]") { runFixture(fx("22_water_rels_lig1_dt_l088")); }
TEST_CASE("TESTLMDA-23_water_rels_3stg_l085", "[ff][testlmda][rdt][L3]") { runFixture(fx("23_water_rels_3stg_l085")); }
TEST_CASE("TESTLMDA-24_ionwat_ewald_l05", "[ff][testlmda][L3]") { runFixture(fx("24_ionwat_ewald_l05")); }
TEST_CASE("TESTLMDA-25_ionwat_ewald_nlist_l05", "[ff][testlmda][L3]") { runFixture(fx("25_ionwat_ewald_nlist_l05")); }
TEST_CASE("TESTLMDA-26_ionwat_pol_ewald_l05", "[ff][testlmda][L3]") { runFixture(fx("26_ionwat_pol_ewald_l05")); }
TEST_CASE("TESTLMDA-27_water_rels_2stg_l075", "[ff][testlmda][rdt][L3]") { runFixture(fx("27_water_rels_2stg_l075")); }
TEST_CASE("TESTLMDA-28_hipwat_flux_l04", "[ff][testlmda][cflux][L3]") { runFixture(fx("28_hipwat_flux_l04")); }
TEST_CASE("TESTLMDA-29_hipwat_flux_ewald_l04", "[ff][testlmda][cflux][L3]") { runFixture(fx("29_hipwat_flux_ewald_l04")); }
TEST_CASE("TESTLMDA-30_hipwat_flux_ewald_nlist_l04", "[ff][testlmda][cflux][L3]") { runFixture(fx("30_hipwat_flux_ewald_nlist_l04")); }
TEST_CASE("TESTLMDA-31_hipwat_flux_ewald_lin_l00", "[ff][testlmda][cflux][L3]") { runFixture(fx("31_hipwat_flux_ewald_lin_l00")); }
TEST_CASE("TESTLMDA-32_aptetra_flux_l04", "[ff][testlmda][cflux][L3]") { runFixture(fx("32_aptetra_flux_l04")); }
TEST_CASE("TESTLMDA-33_aptetra_flux_ewald_l04", "[ff][testlmda][cflux][L3]") { runFixture(fx("33_aptetra_flux_ewald_l04")); }
TEST_CASE("TESTLMDA-34_aptetra_flux_ewald_nlist_l04", "[ff][testlmda][cflux][L3]") { runFixture(fx("34_aptetra_flux_ewald_nlist_l04")); }
TEST_CASE("TESTLMDA-35_aptetra_flux_ewald_lin_l00", "[ff][testlmda][cflux][L3]") { runFixture(fx("35_aptetra_flux_ewald_lin_l00")); }
TEST_CASE("TESTLMDA-36_apgas_flux_l04", "[ff][testlmda][cflux][L3]") { runFixture(fx("36_apgas_flux_l04")); }
TEST_CASE("TESTLMDA-37_apgas_cross_l04", "[ff][testlmda][cflux][L3]") { runFixture(fx("37_apgas_cross_l04")); }
TEST_CASE("TESTLMDA-38_apgas_cross_lin_l00", "[ff][testlmda][cflux][L3]") { runFixture(fx("38_apgas_cross_lin_l00")); }
TEST_CASE("TESTLMDA-39_apgas_cross_ewald_l04", "[ff][testlmda][cflux][L3]") { runFixture(fx("39_apgas_cross_ewald_l04")); }
TEST_CASE("TESTLMDA-40_hipmix_ewald_l04", "[ff][testlmda][cflux][L3]") { runFixture(fx("40_hipmix_ewald_l04")); }
TEST_CASE("TESTLMDA-58_hipwat_flux_mlist_l04", "[ff][testlmda][cflux][L3]") { runFixture(fx("58_hipwat_flux_mlist_l04")); }
TEST_CASE("TESTLMDA-41_hipwat_pol_st_l04", "[ff][testlmda][cflux][astpol][L3]") { runFixture(fx("41_hipwat_pol_st_l04")); }
TEST_CASE("TESTLMDA-42_hipwat_pol_ewald_st_l04", "[ff][testlmda][cflux][astpol][L3]") { runFixture(fx("42_hipwat_pol_ewald_st_l04")); }
TEST_CASE("TESTLMDA-43_hipwat_pol_ewald_nlist_st_l04", "[ff][testlmda][cflux][astpol][L3]") { runFixture(fx("43_hipwat_pol_ewald_nlist_st_l04")); }
TEST_CASE("TESTLMDA-44_hipwat_pol_ewald_lin_st_l00", "[ff][testlmda][cflux][astpol][L3]") { runFixture(fx("44_hipwat_pol_ewald_lin_st_l00")); }
TEST_CASE("TESTLMDA-46_aptetra_pol_st_l04", "[ff][testlmda][cflux][astpol][L3]") { runFixture(fx("46_aptetra_pol_st_l04")); }
TEST_CASE("TESTLMDA-47_aptetra_pol_ewald_st_l04", "[ff][testlmda][cflux][astpol][L3]") { runFixture(fx("47_aptetra_pol_ewald_st_l04")); }
TEST_CASE("TESTLMDA-48_aptetra_pol_ewald_nlist_st_l04", "[ff][testlmda][cflux][astpol][L3]") { runFixture(fx("48_aptetra_pol_ewald_nlist_st_l04")); }
TEST_CASE("TESTLMDA-49_aptetra_pol_ewald_lin_st_l00", "[ff][testlmda][cflux][astpol][L3]") { runFixture(fx("49_aptetra_pol_ewald_lin_st_l00")); }
TEST_CASE("TESTLMDA-51_apgas_pol_st_l04", "[ff][testlmda][cflux][astpol][L3]") { runFixture(fx("51_apgas_pol_st_l04")); }
TEST_CASE("TESTLMDA-53_hipmix_pol_ewald_st_l04", "[ff][testlmda][cflux][astpol][L3]") { runFixture(fx("53_hipmix_pol_ewald_st_l04")); }
TEST_CASE("TESTLMDA-57_hipwat_pol_split_st_l04", "[ff][testlmda][cflux][astpol][L3]") { runFixture(fx("57_hipwat_pol_split_st_l04")); }
TEST_CASE("TESTLMDA-45_hipwat_pol_ewald_dt_l04", "[ff][testlmda][cflux][adtpol][L3]") { runFixture(fx("45_hipwat_pol_ewald_dt_l04")); }
TEST_CASE("TESTLMDA-50_aptetra_pol_ewald_dt_l04", "[ff][testlmda][cflux][adtpol][L3]") { runFixture(fx("50_aptetra_pol_ewald_dt_l04")); }
TEST_CASE("TESTLMDA-52_apgas_pol_ewald_dt_l04", "[ff][testlmda][cflux][adtpol][L3]") { runFixture(fx("52_apgas_pol_ewald_dt_l04")); }
TEST_CASE("TESTLMDA-54_hipmix_pol_ewald_dt_l04", "[ff][testlmda][cflux][adtpol][L3]") { runFixture(fx("54_hipmix_pol_ewald_dt_l04")); }
// Atom group weights on HIPPO water with charge flux, which tinker9 refuses
// (test_testlmda.f case 55).
TEST_CASE("TESTLMDA-55_hipwat_group_ost_l04", "[ff][testlmda][cflux][L3]") { runRefusedFixture(fx("55_hipwat_group_ost_l04"), testGroupWeightsRefusal); }
TEST_CASE("TESTLMDA-56_hipwat_pol_split_dt_l04", "[ff][testlmda][cflux][adtpol][L3]") { runFixture(fx("56_hipwat_pol_split_dt_l04")); }
TEST_CASE("TESTLMDA-59_aptetra_pol_mlist_dt_l04", "[ff][testlmda][cflux][adtpol][L3]") { runFixture(fx("59_aptetra_pol_mlist_dt_l04")); }
TEST_CASE("TESTLMDA-60_aptetra_rel_lig1_l085", "[ff][testlmda][cflux][rdt][L3]") { runFixture(fx("60_aptetra_rel_lig1_l085")); }
TEST_CASE("TESTLMDA-61_aptetra_rel_lig2_l015", "[ff][testlmda][cflux][rdt][L3]") { runFixture(fx("61_aptetra_rel_lig2_l015")); }
TEST_CASE("TESTLMDA-62_aptetra_rel_cross_l085", "[ff][testlmda][cflux][rdt][L3]") { runFixture(fx("62_aptetra_rel_cross_l085")); }
TEST_CASE("TESTLMDA-63_hipwat_rel_lig1_ewald_l085", "[ff][testlmda][cflux][rdt][L3]") { runFixture(fx("63_hipwat_rel_lig1_ewald_l085")); }
// HIPPO water polarization driven alone (test_testlmda.f cases 64, 65).
TEST_CASE("TESTLMDA-64_hipwat_pol_only_st_l04", "[ff][testlmda][cflux][astpol][L3]") { runFixture(fx("64_hipwat_pol_only_st_l04")); }
TEST_CASE("TESTLMDA-65_hipwat_pol_only_dt_l04", "[ff][testlmda][cflux][adtpol][L3]") { runFixture(fx("65_hipwat_pol_only_dt_l04")); }
// Exchange polarization of an Na+ water cluster and an ion box, the ion or a
// water mutated, in dual and single topology (test_testlmda.f cases 66 to 72).
TEST_CASE("TESTLMDA-66_expnaclus_na_dt_l04", "[ff][testlmda][expol][adtpol][L3]") { runFixture(fx("66_expnaclus_na_dt_l04")); }
TEST_CASE("TESTLMDA-67_expnaclus_wat_dt_l04", "[ff][testlmda][expol][adtpol][L3]") { runFixture(fx("67_expnaclus_wat_dt_l04")); }
TEST_CASE("TESTLMDA-68_expbox_ewald_dt_l04", "[ff][testlmda][expol][adtpol][L3]") { runFixture(fx("68_expbox_ewald_dt_l04")); }
TEST_CASE("TESTLMDA-69_expnaclus_wat_st_l04", "[ff][testlmda][expol][astpol][L3]") { runFixture(fx("69_expnaclus_wat_st_l04")); }
TEST_CASE("TESTLMDA-70_expbox_ewald_st_l04", "[ff][testlmda][expol][astpol][L3]") { runFixture(fx("70_expbox_ewald_st_l04")); }
TEST_CASE("TESTLMDA-71_expnaclus_na_lin_st_l00", "[ff][testlmda][expol][astpol][L3]") { runFixture(fx("71_expnaclus_na_lin_st_l00")); }
TEST_CASE("TESTLMDA-72_expbox_ewald_nlist_st_l04", "[ff][testlmda][expol][astpol][L3]") { runFixture(fx("72_expbox_ewald_nlist_st_l04")); }
// The exchange polarization overlap that single topology gathers with each
// solve starts from zero every time.
TEST_CASE("TESTLMDA-repeat-70_expbox_ewald_st_l04", "[ff][testlmda][expol][astpol][L3]") { runRepeatedFixture(fx("70_expbox_ewald_st_l04")); }
// Charge transfer follows the polarization lambda (test_testlmda.f cases 73 to
// 90). Case 81 needs replica images, which tinker9 does not have, and 82 weights
// atom groups, which tinker9 refuses for every term.
TEST_CASE("TESTLMDA-73_hipwat_ct_only_st_l04", "[ff][testlmda][ct][L3]") { runFixture(fx("73_hipwat_ct_only_st_l04")); }
TEST_CASE("TESTLMDA-74_hipwat_ct_only_dt_l04", "[ff][testlmda][ct][L3]") { runFixture(fx("74_hipwat_ct_only_dt_l04")); }
TEST_CASE("TESTLMDA-75_hipwat_ct_only_dtexp_l04", "[ff][testlmda][ct][L3]") { runFixture(fx("75_hipwat_ct_only_dtexp_l04")); }
TEST_CASE("TESTLMDA-76_hipwat_ct_mlist_dt_l04", "[ff][testlmda][ct][L3]") { runFixture(fx("76_hipwat_ct_mlist_dt_l04")); }
TEST_CASE("TESTLMDA-77_hipwat_ct_lin_dt_l00", "[ff][testlmda][ct][L3]") { runFixture(fx("77_hipwat_ct_lin_dt_l00")); }
TEST_CASE("TESTLMDA-78_hipwat_pol_ct_split_st_l04", "[ff][testlmda][ct][L3]") { runFixture(fx("78_hipwat_pol_ct_split_st_l04")); }
TEST_CASE("TESTLMDA-79_hipwat_pol_ct_ewald_dt_l04", "[ff][testlmda][ct][L3]") { runFixture(fx("79_hipwat_pol_ct_ewald_dt_l04")); }
TEST_CASE("TESTLMDA-80_aptetra_ct_st_l04", "[ff][testlmda][ct][L3]") { runFixture(fx("80_aptetra_ct_st_l04")); }
TEST_CASE("TESTLMDA-82_hipwat_ct_group_ost_l04", "[ff][testlmda][ct][L3]") { runRefusedFixture(fx("82_hipwat_ct_group_ost_l04"), testGroupWeightsRefusal); }
TEST_CASE("TESTLMDA-83_hipwat_ct_off_st_l04", "[ff][testlmda][ct][L3]") { runFixture(fx("83_hipwat_ct_off_st_l04")); }
TEST_CASE("TESTLMDA-84_aptetra_ct_rel_lig1_st_l085", "[ff][testlmda][ct][rdt][L3]") { runFixture(fx("84_aptetra_ct_rel_lig1_st_l085")); }
TEST_CASE("TESTLMDA-85_aptetra_ct_rel_lig2_st_l015", "[ff][testlmda][ct][rdt][L3]") { runFixture(fx("85_aptetra_ct_rel_lig2_st_l015")); }
TEST_CASE("TESTLMDA-86_aptetra_ct_rel_lig1_dt_l080", "[ff][testlmda][ct][rdt][L3]") { runFixture(fx("86_aptetra_ct_rel_lig1_dt_l080")); }
TEST_CASE("TESTLMDA-87_aptetra_ct_rel_lig2_dt_l020", "[ff][testlmda][ct][rdt][L3]") { runFixture(fx("87_aptetra_ct_rel_lig2_dt_l020")); }
TEST_CASE("TESTLMDA-88_aptetra_ct_rel_vdwm_l050", "[ff][testlmda][ct][rdt][L3]") { runFixture(fx("88_aptetra_ct_rel_vdwm_l050")); }
TEST_CASE("TESTLMDA-89_aptetra_pol_ct_rel_lig1_ewald_l080", "[ff][testlmda][ct][rdt][L3]") { runFixture(fx("89_aptetra_pol_ct_rel_lig1_ewald_l080")); }
TEST_CASE("TESTLMDA-90_hipwat_pol_ct_rel_lig1_ewald_l080", "[ff][testlmda][ct][rdt][L3]") { runFixture(fx("90_hipwat_pol_ct_rel_lig1_ewald_l080")); }
// HIPPO Pauli repulsion follows the van der Waals lambda (test_testlmda.f cases 91 to 100).
TEST_CASE("TESTLMDA-91_hipmix_rep_l04", "[ff][testlmda][repel][L3]") { runFixture(fx("91_hipmix_rep_l04")); }
TEST_CASE("TESTLMDA-92_hipmix_rep_nlist_l04", "[ff][testlmda][repel][L3]") { runFixture(fx("92_hipmix_rep_nlist_l04")); }
TEST_CASE("TESTLMDA-93_hipmix_rep_annih_l04", "[ff][testlmda][repel][L3]") { runFixture(fx("93_hipmix_rep_annih_l04")); }
TEST_CASE("TESTLMDA-94_hipmix_rep_taper_l04", "[ff][testlmda][repel][L3]") { runFixture(fx("94_hipmix_rep_taper_l04")); }
TEST_CASE("TESTLMDA-95_hipmix_rep_sc_m0p2_l04", "[ff][testlmda][repel][L3]") { runFixture(fx("95_hipmix_rep_sc_m0p2_l04")); }
TEST_CASE("TESTLMDA-96_hipmix_rep_sc_real_l04", "[ff][testlmda][repel][L3]") { runFixture(fx("96_hipmix_rep_sc_real_l04")); }
TEST_CASE("TESTLMDA-97_hipmix_rep_l00", "[ff][testlmda][repel][L3]") { runFixture(fx("97_hipmix_rep_l00")); }
TEST_CASE("TESTLMDA-98_hipmix_rep_l10", "[ff][testlmda][repel][L3]") { runFixture(fx("98_hipmix_rep_l10")); }
TEST_CASE("TESTLMDA-99_hipmix_rep_sc_m0p2_l10", "[ff][testlmda][repel][L3]") { runFixture(fx("99_hipmix_rep_sc_m0p2_l10")); }
TEST_CASE("TESTLMDA-100_hipmix_rep_d1_n12_l04", "[ff][testlmda][repel][L3]") { runFixture(fx("100_hipmix_rep_d1_n12_l04")); }
// A cubic van der Waals lambda map, so the in-kernel chain rule factors dv/dL
// and d2v/dL2 are neither one nor zero (test_testlmda.f case 117); the map is
// steep at lambda 0.8, so the step is halved to keep numerical d2E/dL2 close.
TEST_CASE("TESTLMDA-117_hipmix_rep_exp3_l08", "[ff][testlmda][repel][L3]") { runFixture(fx("117_hipmix_rep_exp3_l08")); }
TEST_CASE("TESTLMDA-repeat-94_hipmix_rep_taper_l04", "[ff][testlmda][repel][L3]") { runRepeatedFixture(fx("94_hipmix_rep_taper_l04")); }
// HIPPO damped dispersion follows the van der Waals lambda (test_testlmda.f
// cases 101 to 112). Case 111 needs replica images, which tinker9 does not
// have, and 112 weights atom groups, which tinker9 refuses.
TEST_CASE("TESTLMDA-101_hipmix_dsp_l04", "[ff][testlmda][disp][L3]") { runFixture(fx("101_hipmix_dsp_l04")); }
TEST_CASE("TESTLMDA-102_hipmix_dsp_nlist_l04", "[ff][testlmda][disp][L3]") { runFixture(fx("102_hipmix_dsp_nlist_l04")); }
TEST_CASE("TESTLMDA-103_hipmix_dsp_annih_l04", "[ff][testlmda][disp][L3]") { runFixture(fx("103_hipmix_dsp_annih_l04")); }
TEST_CASE("TESTLMDA-104_hipmix_dsp_taper_l04", "[ff][testlmda][disp][L3]") { runFixture(fx("104_hipmix_dsp_taper_l04")); }
TEST_CASE("TESTLMDA-105_hipmix_dsp_ewald_l04", "[ff][testlmda][disp][L3]") { runFixture(fx("105_hipmix_dsp_ewald_l04")); }
TEST_CASE("TESTLMDA-106_hipmix_dsp_ewald_nlist_annih_l04", "[ff][testlmda][disp][L3]") { runFixture(fx("106_hipmix_dsp_ewald_nlist_annih_l04")); }
TEST_CASE("TESTLMDA-107_hipmix_dsp_sc_real_l04", "[ff][testlmda][disp][L3]") { runFixture(fx("107_hipmix_dsp_sc_real_l04")); }
TEST_CASE("TESTLMDA-108_hipmix_dsp_ewald_n2_l00", "[ff][testlmda][disp][L3]") { runFixture(fx("108_hipmix_dsp_ewald_n2_l00")); }
TEST_CASE("TESTLMDA-109_hipmix_dsp_ewald_l10", "[ff][testlmda][disp][L3]") { runFixture(fx("109_hipmix_dsp_ewald_l10")); }
TEST_CASE("TESTLMDA-110_hipmix_dsp_d1_n1_l04", "[ff][testlmda][disp][L3]") { runFixture(fx("110_hipmix_dsp_d1_n1_l04")); }
// The reciprocal space lambda derivative of the force reuses the PME grid.
TEST_CASE("TESTLMDA-repeat-105_hipmix_dsp_ewald_l04", "[ff][testlmda][disp][L3]") { runRepeatedFixture(fx("105_hipmix_dsp_ewald_l04")); }
TEST_CASE("TESTLMDA-112_hipmix_dsp_ewald_group_l04", "[ff][testlmda][disp][L3]") { runRefusedFixture(fx("112_hipmix_dsp_ewald_group_l04"), testGroupWeightsRefusal); }
// The long range dispersion correction follows the lambda power of the soft
// core, alone, under annihilation, with an exponent of one, and with an
// exponent of two at lambda 0 (test_testlmda.f cases 113 to 116).
TEST_CASE("TESTLMDA-113_hipmix_dsp_corr_l04", "[ff][testlmda][disp][L3]") { runFixture(fx("113_hipmix_dsp_corr_l04")); }
TEST_CASE("TESTLMDA-114_hipmix_dsp_corr_annih_l04", "[ff][testlmda][disp][L3]") { runFixture(fx("114_hipmix_dsp_corr_annih_l04")); }
TEST_CASE("TESTLMDA-115_hipmix_dsp_corr_n1_l04", "[ff][testlmda][disp][L3]") { runFixture(fx("115_hipmix_dsp_corr_n1_l04")); }
TEST_CASE("TESTLMDA-116_hipmix_dsp_corr_n2_l00", "[ff][testlmda][disp][L3]") { runFixture(fx("116_hipmix_dsp_corr_n2_l00")); }
// Ewald dispersion through a cubic van der Waals lambda map, so the soft core
// powers of the real space, reciprocal space and self terms all carry both map
// derivatives (test_testlmda.f case 120); the step is halved as for 117.
// The class sums of the long range correction give Fortran's correction at any
// lambda: buffered 14-7 with ligand 1 decoupled or annihilated and with both
// ligands of a relative leg, and dispersion decoupled or annihilated.
TEST_CASE("TESTLMDA-lrc-evcorr1", "[ff][testlmda][L3]")
{
   runLrcFixture(fx("07_water_ast_vcorr_l05"), false);
   runLrcFixture(fx("08_water_ast_vcorr_annih_l05"), false);
   runLrcFixture(fx("10_water_rels_vdwm_vcorr_annih_l05"), false);
   runLrcFixture(fx("11_water_rels_vdwm_vcorr_l050"), false);
   runLrcFixture(fx("113_hipmix_dsp_corr_l04"), true);
   runLrcFixture(fx("114_hipmix_dsp_corr_annih_l04"), true);
   runLrcFixture(fx("174_octwat_ast_vcorr_trunc_nlist_l05"), false);
}
// The long range correction's own lambda derivatives and virial through a cubic
// van der Waals map, buffered 14-7 and dispersion at lambda 0.6, then both again
// under a sharp cutoff, whose tail starts at the cutoff and whose virial adds
// the boundary term.
TEST_CASE("TESTLMDA-lrc-chain", "[ff][testlmda][L3]")
{
   runLrcChainFixture(fx("09_water_ast_vcorr_l06exp"), false);
   runLrcChainFixture(fx("121_hipmix_dsp_corr_exp3_l06"), true);
   runLrcChainFixture(fx("09_water_ast_vcorr_l06exp"), false, "truncate\n");
   runLrcChainFixture(fx("121_hipmix_dsp_corr_exp3_l06"), true, "truncate\n");
}
TEST_CASE("TESTLMDA-120_hipmix_dsp_ewald_exp3_l08", "[ff][testlmda][disp][L3]") { runFixture(fx("120_hipmix_dsp_ewald_exp3_l08")); }
// The long range dispersion correction through the cubic map (test_testlmda.f
// case 121), whose curvature puts d2vl into the chain rule.
TEST_CASE("TESTLMDA-121_hipmix_dsp_corr_exp3_l06", "[ff][testlmda][disp][L3]") { runFixture(fx("121_hipmix_dsp_corr_exp3_l06")); }
// The other van der Waals map shapes, a quintic taper and an inverse power,
// through repulsion and dispersion (test_testlmda.f cases 122 to 125).
TEST_CASE("TESTLMDA-122_hipmix_rep_qnt_l045", "[ff][testlmda][repel][L3]") { runFixture(fx("122_hipmix_rep_qnt_l045")); }
TEST_CASE("TESTLMDA-123_hipmix_rep_inv_l03", "[ff][testlmda][repel][L3]") { runFixture(fx("123_hipmix_rep_inv_l03")); }
TEST_CASE("TESTLMDA-124_hipmix_dsp_corr_qnt_l06", "[ff][testlmda][disp][L3]") { runFixture(fx("124_hipmix_dsp_corr_qnt_l06")); }
TEST_CASE("TESTLMDA-125_hipmix_dsp_ewald_inv_l04", "[ff][testlmda][disp][L3]") { runFixture(fx("125_hipmix_dsp_ewald_inv_l04")); }
// The buffered 14-7 soft core with a softening of alpha*lambda^m*(1-lambda)^p,
// m 1.5 and p 3, then a non-integer m of 0.5 and p of one (test_testlmda.f
// cases 118 and 119).
TEST_CASE("TESTLMDA-118_water_vsoft_m15_p3_l05", "[ff][testlmda][L3]") { runFixture(fx("118_water_vsoft_m15_p3_l05")); }
TEST_CASE("TESTLMDA-119_water_vsoft_m05_p1_l03", "[ff][testlmda][L3]") { runFixture(fx("119_water_vsoft_m05_p1_l03")); }
// HIPPO Pauli repulsion and damped dispersion on the staged relative legs: the
// van der Waals leg by double loop and neighbor list, under annihilation, with
// a quintic map, and the three legs of one schedule (test_testlmda.f cases 126
// to 137; 133 needs replica images).
TEST_CASE("TESTLMDA-126_water_rep_rels_vdwm_l05", "[ff][testlmda][rdt][repel][L3]") { runFixture(fx("126_water_rep_rels_vdwm_l05")); }
TEST_CASE("TESTLMDA-127_water_rep_rels_vdwm_nlist_l05", "[ff][testlmda][rdt][repel][L3]") { runFixture(fx("127_water_rep_rels_vdwm_nlist_l05")); }
TEST_CASE("TESTLMDA-128_water_rep_rels_vdwm_annih_l05", "[ff][testlmda][rdt][repel][L3]") { runFixture(fx("128_water_rep_rels_vdwm_annih_l05")); }
TEST_CASE("TESTLMDA-129_water_rep_rels_vdwm_qnt_l035", "[ff][testlmda][rdt][repel][L3]") { runFixture(fx("129_water_rep_rels_vdwm_qnt_l035")); }
TEST_CASE("TESTLMDA-130_water_rep_rels3_l050", "[ff][testlmda][rdt][repel][L3]") { runFixture(fx("130_water_rep_rels3_l050")); }
TEST_CASE("TESTLMDA-131_water_rep_rels3_l085", "[ff][testlmda][rdt][repel][L3]") { runFixture(fx("131_water_rep_rels3_l085")); }
TEST_CASE("TESTLMDA-132_water_rep_rels3_l015", "[ff][testlmda][rdt][repel][L3]") { runFixture(fx("132_water_rep_rels3_l015")); }
TEST_CASE("TESTLMDA-134_water_dsp_rels_vdwm_l05", "[ff][testlmda][rdt][disp][L3]") { runFixture(fx("134_water_dsp_rels_vdwm_l05")); }
TEST_CASE("TESTLMDA-135_water_dsp_rels_vdwm_nlist_l05", "[ff][testlmda][rdt][disp][L3]") { runFixture(fx("135_water_dsp_rels_vdwm_nlist_l05")); }
TEST_CASE("TESTLMDA-136_water_dsp_rels_vdwm_annih_l05", "[ff][testlmda][rdt][disp][L3]") { runFixture(fx("136_water_dsp_rels_vdwm_annih_l05")); }
TEST_CASE("TESTLMDA-137_water_dsp_rels_vdwm_corr_l03", "[ff][testlmda][rdt][disp][L3]") { runFixture(fx("137_water_dsp_rels_vdwm_corr_l03")); }
// HIPPO Ewald dispersion on the staged relative legs, whose reciprocal space
// carries the environment and the two ligands in slots of their own: the van
// der Waals leg by double loop and neighbor list, under annihilation, with a
// quintic map, and the three legs of one schedule, where the slots merge or
// drop (test_testlmda.f cases 138 to 144; 145 needs replica images).
TEST_CASE("TESTLMDA-138_water_dsp_ewald_rels_vdwm_l04", "[ff][testlmda][rdt][disp][L3]") { runFixture(fx("138_water_dsp_ewald_rels_vdwm_l04")); }
TEST_CASE("TESTLMDA-139_water_dsp_ewald_rels_vdwm_nlist_l04", "[ff][testlmda][rdt][disp][L3]") { runFixture(fx("139_water_dsp_ewald_rels_vdwm_nlist_l04")); }
TEST_CASE("TESTLMDA-140_water_dsp_ewald_rels_vdwm_annih_l04", "[ff][testlmda][rdt][disp][L3]") { runFixture(fx("140_water_dsp_ewald_rels_vdwm_annih_l04")); }
TEST_CASE("TESTLMDA-141_water_dsp_ewald_rels_vdwm_qnt_l035", "[ff][testlmda][rdt][disp][L3]") { runFixture(fx("141_water_dsp_ewald_rels_vdwm_qnt_l035")); }
TEST_CASE("TESTLMDA-142_water_dsp_ewald_rels3_l050", "[ff][testlmda][rdt][disp][L3]") { runFixture(fx("142_water_dsp_ewald_rels3_l050")); }
TEST_CASE("TESTLMDA-143_water_dsp_ewald_rels3_l085", "[ff][testlmda][rdt][disp][L3]") { runFixture(fx("143_water_dsp_ewald_rels3_l085")); }
TEST_CASE("TESTLMDA-144_water_dsp_ewald_rels3_l015", "[ff][testlmda][rdt][disp][L3]") { runFixture(fx("144_water_dsp_ewald_rels3_l015")); }
// Single topology Ewald dispersion with every atom annihilated, at lambda 0
// (test_testlmda.f case 146), where every derivative vanishes; its energy and
// gradient are those of mutate 281.
TEST_CASE("TESTLMDA-146_water_dsp_ewald_annih_all_l00", "[ff][testlmda][disp][L3]") { runFixture(fx("146_water_dsp_ewald_annih_all_l00")); }
// The Ewald dispersion tail of the buffered 14-7 vdW of AMOEBA water, whose
// lambda power follows that of the vdW: decoupled, on the relative legs, and
// with damped sites (test_testlmda.f cases 147 to 151; 152 needs replica
// images).
TEST_CASE("TESTLMDA-147_water_dhal_l05", "[ff][testlmda][disp][dhal][L3]") { runFixture(fx("147_water_dhal_l05")); }
TEST_CASE("TESTLMDA-148_water_dhal_rels_vdwm_l04", "[ff][testlmda][disp][dhal][L3]") { runFixture(fx("148_water_dhal_rels_vdwm_l04")); }
TEST_CASE("TESTLMDA-149_water_dhal_rels3_l015", "[ff][testlmda][disp][dhal][L3]") { runFixture(fx("149_water_dhal_rels3_l015")); }
TEST_CASE("TESTLMDA-150_water_dhal_rels3_l085", "[ff][testlmda][disp][dhal][L3]") { runFixture(fx("150_water_dhal_rels3_l085")); }
TEST_CASE("TESTLMDA-151_water_dhal_rels_vdwm_damp_l04", "[ff][testlmda][disp][dhal][L3]") { runFixture(fx("151_water_dhal_rels_vdwm_damp_l04")); }
// Lennard-Jones TIP3P water ligand: the double loop, a neighbor list with an
// LJ-SOFTCORE of m 1 and p 2, and annihilation by the method of lights
// (test_testlmda.f cases 153 to 155).
TEST_CASE("TESTLMDA-153_tip3_lj_l04", "[ff][testlmda][lj][L3]") { runFixture(fx("153_tip3_lj_l04")); }
TEST_CASE("TESTLMDA-154_tip3_lj_nlist_soft_l03", "[ff][testlmda][lj][L3]") { runFixture(fx("154_tip3_lj_nlist_soft_l03")); }
TEST_CASE("TESTLMDA-155_tip3_lj_lights_annih_l03", "[ff][testlmda][lj][L3]") { runFixture(fx("155_tip3_lj_lights_annih_l03")); }
// Partial charges of a TIP3P water ligand: under Ewald alone, both terms by
// neighbor list and by the method of lights with the inverse power map, the
// Trp-cage in an external field, and the staged relative legs, where the
// charges of the other ligand vanish, by double loop, by neighbor list and by
// the method of lights (test_testlmda.f cases 156 to 166).
TEST_CASE("TESTLMDA-156_tip3_chg_l04", "[ff][testlmda][charge][L3]") { runFixture(fx("156_tip3_chg_l04")); }
TEST_CASE("TESTLMDA-157_tip3_both_nlist_l06", "[ff][testlmda][charge][L3]") { runFixture(fx("157_tip3_both_nlist_l06")); }
TEST_CASE("TESTLMDA-158_tip3_both_lights_inv_l05", "[ff][testlmda][charge][L3]") { runFixture(fx("158_tip3_both_lights_inv_l05")); }
TEST_CASE("TESTLMDA-162_trp_chg_exfield_l05", "[ff][testlmda][charge][L3]") { runFixture(fx("162_trp_chg_exfield_l05")); }
TEST_CASE("TESTLMDA-163_tip3_rels_lig2_l04", "[ff][testlmda][charge][L3]") { runFixture(fx("163_tip3_rels_lig2_l04")); }
TEST_CASE("TESTLMDA-164_tip3_rels_vdwm_nlist_l04", "[ff][testlmda][charge][L3]") { runFixture(fx("164_tip3_rels_vdwm_nlist_l04")); }
TEST_CASE("TESTLMDA-165_tip3_rels3_l015", "[ff][testlmda][charge][L3]") { runFixture(fx("165_tip3_rels3_l015")); }
TEST_CASE("TESTLMDA-166_tip3_rels3_lights_l085", "[ff][testlmda][charge][L3]") { runFixture(fx("166_tip3_rels3_lights_l085")); }
// Neutral group cutoffs, which tinker9 does not have, refused as they set up.
TEST_CASE("TESTLMDA-160_trp_both_cut_neutral_l05", "[ff][testlmda][charge][L3]") { runRefusedFixture(fx("160_trp_both_cut_neutral_l05"), "NEUTRAL-GROUPS"); }

// The Trp-cage of 162 under Ewald summation with its net charged first residue
// as the ligand, so the uniform background charge follows lambda
// (test_testlmda.f case 167).
TEST_CASE("TESTLMDA-167_trp_chg_ewald_l05", "[ff][testlmda][charge][L3]") { runFixture(fx("167_trp_chg_ewald_l05")); }

// The AMOEBA water box in its truncated octahedron, whose reciprocal space keeps
// only the wavevectors with h+k+l even: absolute legs, then relative legs.
TEST_CASE("TESTLMDA-168_octwat_pol_ewald_st_l05", "[ff][testlmda][octahedron][L3]") { runFixture(fx("168_octwat_pol_ewald_st_l05")); }
TEST_CASE("TESTLMDA-169_octwat_all_vcorr_nlist_dt_l04", "[ff][testlmda][octahedron][L3]") { runFixture(fx("169_octwat_all_vcorr_nlist_dt_l04")); }
TEST_CASE("TESTLMDA-170_octwat_rels3_l085", "[ff][testlmda][octahedron][rdt][L3]") { runFixture(fx("170_octwat_rels3_l085")); }
TEST_CASE("TESTLMDA-171_octwat_rels3_l015", "[ff][testlmda][octahedron][rdt][L3]") { runFixture(fx("171_octwat_rels3_l015")); }
TEST_CASE("TESTLMDA-172_octwat_rels_vdwm_vcorr_nlist_l05", "[ff][testlmda][octahedron][rdt][L3]") { runFixture(fx("172_octwat_rels_vdwm_vcorr_nlist_l05")); }
TEST_CASE("TESTLMDA-173_octwat_rels_lig1_st_l085", "[ff][testlmda][octahedron][rdt][L3]") { runFixture(fx("173_octwat_rels_lig1_st_l085")); }
// The first water decoupled with the correction under a sharp cutoff.
TEST_CASE("TESTLMDA-174_octwat_ast_vcorr_trunc_nlist_l05", "[ff][testlmda][octahedron][L3]") { runFixture(fx("174_octwat_ast_vcorr_trunc_nlist_l05")); }
// AMOEBA water with charge flux and no charge penetration: multipoles alone
// by double loop and under Ewald, then polarization under Ewald in single
// topology, and in dual topology by double loop and under Ewald, where each
// endpoint pass carries its own flux chain rule.
TEST_CASE("TESTLMDA-175_water_flux_l04", "[ff][testlmda][cflux][L3]") { runFixture(fx("175_water_flux_l04")); }
TEST_CASE("TESTLMDA-176_water_flux_ewald_l04", "[ff][testlmda][cflux][L3]") { runFixture(fx("176_water_flux_ewald_l04")); }
TEST_CASE("TESTLMDA-177_water_pol_flux_ewald_st_l04", "[ff][testlmda][cflux][L3]") { runFixture(fx("177_water_pol_flux_ewald_st_l04")); }
TEST_CASE("TESTLMDA-178_water_pol_flux_dt_l04", "[ff][testlmda][cflux][L3]") { runFixture(fx("178_water_pol_flux_dt_l04")); }
TEST_CASE("TESTLMDA-179_water_pol_flux_ewald_dt_l04", "[ff][testlmda][cflux][L3]") { runFixture(fx("179_water_pol_flux_ewald_dt_l04")); }
// The buffered 14-7 soft core with a linear lambda power, whose second
// derivatives stay finite and nonzero at zero lambda: that endpoint, the middle
// of the path by neighbor list, the endpoint with the long range correction, and
// the van der Waals leg of a staged relative calculation, where ligand 2 couples
// as the complement of vlambda (test_testlmda.f cases 180 to 183).
TEST_CASE("TESTLMDA-180_water_vsoft_n1_l00", "[ff][testlmda][L3]") { runFixture(fx("180_water_vsoft_n1_l00")); }
TEST_CASE("TESTLMDA-181_water_vsoft_n1_nlist_l04", "[ff][testlmda][L3]") { runFixture(fx("181_water_vsoft_n1_nlist_l04")); }
TEST_CASE("TESTLMDA-182_water_vsoft_n1_vcorr_l00", "[ff][testlmda][L3]") { runFixture(fx("182_water_vsoft_n1_vcorr_l00")); }
TEST_CASE("TESTLMDA-183_water_rels_vdwm_n1_l05", "[ff][testlmda][rdt][L3]") { runFixture(fx("183_water_rels_vdwm_n1_l05")); }
// Pauli repulsion with a shift exponent m of 0.2, then with a linear lambda power
// at zero lambda and by neighbor list; the Lennard-Jones soft core with an m of
// 0.5 and of 1.5 (test_testlmda.f cases 184 to 188).
TEST_CASE("TESTLMDA-184_hipmix_rep_sc_m02_l04", "[ff][testlmda][repel][L3]") { runFixture(fx("184_hipmix_rep_sc_m02_l04")); }
TEST_CASE("TESTLMDA-185_hipmix_rep_n1_l00", "[ff][testlmda][repel][L3]") { runFixture(fx("185_hipmix_rep_n1_l00")); }
TEST_CASE("TESTLMDA-186_hipmix_rep_n1_nlist_l04", "[ff][testlmda][repel][L3]") { runFixture(fx("186_hipmix_rep_n1_nlist_l04")); }
TEST_CASE("TESTLMDA-187_tip3_lj_m05_nlist_l03", "[ff][testlmda][lj][L3]") { runFixture(fx("187_tip3_lj_m05_nlist_l03")); }
TEST_CASE("TESTLMDA-188_tip3_lj_m15_l03", "[ff][testlmda][lj][L3]") { runFixture(fx("188_tip3_lj_m15_l03")); }
// The Ewald dispersion tail of 147 at zero lambda with a linear lambda power,
// which it takes from the buffered 14-7 soft core, so its first lambda derivative
// does not vanish there (test_testlmda.f case 189).
TEST_CASE("TESTLMDA-189_water_dhal_n1_l00", "[ff][testlmda][disp][dhal][L3]") { runFixture(fx("189_water_dhal_n1_l00")); }

// Every fixture once more without analysis, as dynamics runs it.
TEST_CASE("TESTLMDA-DYN-01_water_adt_l05", "[ff][testlmda][dyn][L3]") { runFixture(fx("01_water_adt_l05"), false); }
TEST_CASE("TESTLMDA-DYN-02_water_ast_l05", "[ff][testlmda][dyn][L3]") { runFixture(fx("02_water_ast_l05"), false); }
TEST_CASE("TESTLMDA-DYN-03_water_adt_l06exp", "[ff][testlmda][dyn][L3]") { runFixture(fx("03_water_adt_l06exp"), false); }
TEST_CASE("TESTLMDA-DYN-04_water_ast_l06exp", "[ff][testlmda][dyn][L3]") { runFixture(fx("04_water_ast_l06exp"), false); }
TEST_CASE("TESTLMDA-DYN-05_water_ast_nodl_l05", "[ff][testlmda][dyn][L3]") { runFixture(fx("05_water_ast_nodl_l05"), false); }
TEST_CASE("TESTLMDA-DYN-06_water_ast_vonly_l05", "[ff][testlmda][dyn][L3]") { runFixture(fx("06_water_ast_vonly_l05"), false); }
TEST_CASE("TESTLMDA-DYN-07_water_ast_vcorr_l05", "[ff][testlmda][dyn][L3]") { runFixture(fx("07_water_ast_vcorr_l05"), false); }
TEST_CASE("TESTLMDA-DYN-08_water_ast_vcorr_annih_l05", "[ff][testlmda][dyn][L3]") { runFixture(fx("08_water_ast_vcorr_annih_l05"), false); }
TEST_CASE("TESTLMDA-DYN-09_water_ast_vcorr_l06exp", "[ff][testlmda][dyn][L3]") { runFixture(fx("09_water_ast_vcorr_l06exp"), false); }
TEST_CASE("TESTLMDA-DYN-10_water_rels_vdwm_vcorr_annih_l05", "[ff][testlmda][dyn][rdt][L3]") { runFixture(fx("10_water_rels_vdwm_vcorr_annih_l05"), false); }
TEST_CASE("TESTLMDA-DYN-11_water_rels_vdwm_vcorr_l050", "[ff][testlmda][dyn][rdt][L3]") { runFixture(fx("11_water_rels_vdwm_vcorr_l050"), false); }
TEST_CASE("TESTLMDA-DYN-12_water_rels_lig1_l085", "[ff][testlmda][dyn][rdt][L3]") { runFixture(fx("12_water_rels_lig1_l085"), false); }
TEST_CASE("TESTLMDA-DYN-13_water_rels_lig2_l015", "[ff][testlmda][dyn][rdt][L3]") { runFixture(fx("13_water_rels_lig2_l015"), false); }
TEST_CASE("TESTLMDA-DYN-14_water_rels_lig1_ne_l085", "[ff][testlmda][dyn][rdt][L3]") { runFixture(fx("14_water_rels_lig1_ne_l085"), false); }
TEST_CASE("TESTLMDA-DYN-15_water_rels_lig1_nlist_exf_l085", "[ff][testlmda][dyn][rdt][L3]") { runFixture(fx("15_water_rels_lig1_nlist_exf_l085"), false); }
TEST_CASE("TESTLMDA-DYN-16_water_rels_lig1_st_l085", "[ff][testlmda][dyn][rdt][L3]") { runFixture(fx("16_water_rels_lig1_st_l085"), false); }
TEST_CASE("TESTLMDA-DYN-17_water_rels_lig2_st_l015", "[ff][testlmda][dyn][rdt][L3]") { runFixture(fx("17_water_rels_lig2_st_l015"), false); }
TEST_CASE("TESTLMDA-DYN-18_water_rels_lig1_st_ne_l085", "[ff][testlmda][dyn][rdt][L3]") { runFixture(fx("18_water_rels_lig1_st_ne_l085"), false); }
TEST_CASE("TESTLMDA-DYN-19_water_rels_lig1_st_polonly_l085", "[ff][testlmda][dyn][rdt][L3]") { runFixture(fx("19_water_rels_lig1_st_polonly_l085"), false); }
TEST_CASE("TESTLMDA-DYN-20_water_rels_lig1_dt_polonly_l078", "[ff][testlmda][dyn][rdt][L3]") { runFixture(fx("20_water_rels_lig1_dt_polonly_l078"), false); }
TEST_CASE("TESTLMDA-DYN-21_water_rels_lig1_st_l088", "[ff][testlmda][dyn][rdt][L3]") { runFixture(fx("21_water_rels_lig1_st_l088"), false); }
TEST_CASE("TESTLMDA-DYN-22_water_rels_lig1_dt_l088", "[ff][testlmda][dyn][rdt][L3]") { runFixture(fx("22_water_rels_lig1_dt_l088"), false); }
TEST_CASE("TESTLMDA-DYN-23_water_rels_3stg_l085", "[ff][testlmda][dyn][rdt][L3]") { runFixture(fx("23_water_rels_3stg_l085"), false); }
TEST_CASE("TESTLMDA-DYN-24_ionwat_ewald_l05", "[ff][testlmda][dyn][L3]") { runFixture(fx("24_ionwat_ewald_l05"), false); }
TEST_CASE("TESTLMDA-DYN-25_ionwat_ewald_nlist_l05", "[ff][testlmda][dyn][L3]") { runFixture(fx("25_ionwat_ewald_nlist_l05"), false); }
TEST_CASE("TESTLMDA-DYN-26_ionwat_pol_ewald_l05", "[ff][testlmda][dyn][L3]") { runFixture(fx("26_ionwat_pol_ewald_l05"), false); }
TEST_CASE("TESTLMDA-DYN-27_water_rels_2stg_l075", "[ff][testlmda][dyn][rdt][L3]") { runFixture(fx("27_water_rels_2stg_l075"), false); }
TEST_CASE("TESTLMDA-DYN-28_hipwat_flux_l04", "[ff][testlmda][dyn][cflux][L3]") { runFixture(fx("28_hipwat_flux_l04"), false); }
TEST_CASE("TESTLMDA-DYN-29_hipwat_flux_ewald_l04", "[ff][testlmda][dyn][cflux][L3]") { runFixture(fx("29_hipwat_flux_ewald_l04"), false); }
TEST_CASE("TESTLMDA-DYN-30_hipwat_flux_ewald_nlist_l04", "[ff][testlmda][dyn][cflux][L3]") { runFixture(fx("30_hipwat_flux_ewald_nlist_l04"), false); }
TEST_CASE("TESTLMDA-DYN-31_hipwat_flux_ewald_lin_l00", "[ff][testlmda][dyn][cflux][L3]") { runFixture(fx("31_hipwat_flux_ewald_lin_l00"), false); }
TEST_CASE("TESTLMDA-DYN-32_aptetra_flux_l04", "[ff][testlmda][dyn][cflux][L3]") { runFixture(fx("32_aptetra_flux_l04"), false); }
TEST_CASE("TESTLMDA-DYN-33_aptetra_flux_ewald_l04", "[ff][testlmda][dyn][cflux][L3]") { runFixture(fx("33_aptetra_flux_ewald_l04"), false); }
TEST_CASE("TESTLMDA-DYN-34_aptetra_flux_ewald_nlist_l04", "[ff][testlmda][dyn][cflux][L3]") { runFixture(fx("34_aptetra_flux_ewald_nlist_l04"), false); }
TEST_CASE("TESTLMDA-DYN-35_aptetra_flux_ewald_lin_l00", "[ff][testlmda][dyn][cflux][L3]") { runFixture(fx("35_aptetra_flux_ewald_lin_l00"), false); }
TEST_CASE("TESTLMDA-DYN-36_apgas_flux_l04", "[ff][testlmda][dyn][cflux][L3]") { runFixture(fx("36_apgas_flux_l04"), false); }
TEST_CASE("TESTLMDA-DYN-37_apgas_cross_l04", "[ff][testlmda][dyn][cflux][L3]") { runFixture(fx("37_apgas_cross_l04"), false); }
TEST_CASE("TESTLMDA-DYN-38_apgas_cross_lin_l00", "[ff][testlmda][dyn][cflux][L3]") { runFixture(fx("38_apgas_cross_lin_l00"), false); }
TEST_CASE("TESTLMDA-DYN-39_apgas_cross_ewald_l04", "[ff][testlmda][dyn][cflux][L3]") { runFixture(fx("39_apgas_cross_ewald_l04"), false); }
TEST_CASE("TESTLMDA-DYN-40_hipmix_ewald_l04", "[ff][testlmda][dyn][cflux][L3]") { runFixture(fx("40_hipmix_ewald_l04"), false); }
TEST_CASE("TESTLMDA-DYN-58_hipwat_flux_mlist_l04", "[ff][testlmda][dyn][cflux][L3]") { runFixture(fx("58_hipwat_flux_mlist_l04"), false); }
TEST_CASE("TESTLMDA-DYN-41_hipwat_pol_st_l04", "[ff][testlmda][dyn][cflux][astpol][L3]") { runFixture(fx("41_hipwat_pol_st_l04"), false); }
TEST_CASE("TESTLMDA-DYN-42_hipwat_pol_ewald_st_l04", "[ff][testlmda][dyn][cflux][astpol][L3]") { runFixture(fx("42_hipwat_pol_ewald_st_l04"), false); }
TEST_CASE("TESTLMDA-DYN-43_hipwat_pol_ewald_nlist_st_l04", "[ff][testlmda][dyn][cflux][astpol][L3]") { runFixture(fx("43_hipwat_pol_ewald_nlist_st_l04"), false); }
TEST_CASE("TESTLMDA-DYN-44_hipwat_pol_ewald_lin_st_l00", "[ff][testlmda][dyn][cflux][astpol][L3]") { runFixture(fx("44_hipwat_pol_ewald_lin_st_l00"), false); }
TEST_CASE("TESTLMDA-DYN-46_aptetra_pol_st_l04", "[ff][testlmda][dyn][cflux][astpol][L3]") { runFixture(fx("46_aptetra_pol_st_l04"), false); }
TEST_CASE("TESTLMDA-DYN-47_aptetra_pol_ewald_st_l04", "[ff][testlmda][dyn][cflux][astpol][L3]") { runFixture(fx("47_aptetra_pol_ewald_st_l04"), false); }
TEST_CASE("TESTLMDA-DYN-48_aptetra_pol_ewald_nlist_st_l04", "[ff][testlmda][dyn][cflux][astpol][L3]") { runFixture(fx("48_aptetra_pol_ewald_nlist_st_l04"), false); }
TEST_CASE("TESTLMDA-DYN-49_aptetra_pol_ewald_lin_st_l00", "[ff][testlmda][dyn][cflux][astpol][L3]") { runFixture(fx("49_aptetra_pol_ewald_lin_st_l00"), false); }
TEST_CASE("TESTLMDA-DYN-51_apgas_pol_st_l04", "[ff][testlmda][dyn][cflux][astpol][L3]") { runFixture(fx("51_apgas_pol_st_l04"), false); }
TEST_CASE("TESTLMDA-DYN-53_hipmix_pol_ewald_st_l04", "[ff][testlmda][dyn][cflux][astpol][L3]") { runFixture(fx("53_hipmix_pol_ewald_st_l04"), false); }
TEST_CASE("TESTLMDA-DYN-57_hipwat_pol_split_st_l04", "[ff][testlmda][dyn][cflux][astpol][L3]") { runFixture(fx("57_hipwat_pol_split_st_l04"), false); }
TEST_CASE("TESTLMDA-DYN-64_hipwat_pol_only_st_l04", "[ff][testlmda][dyn][cflux][astpol][L3]") { runFixture(fx("64_hipwat_pol_only_st_l04"), false); }
TEST_CASE("TESTLMDA-DYN-65_hipwat_pol_only_dt_l04", "[ff][testlmda][dyn][cflux][adtpol][L3]") { runFixture(fx("65_hipwat_pol_only_dt_l04"), false); }
TEST_CASE("TESTLMDA-DYN-45_hipwat_pol_ewald_dt_l04", "[ff][testlmda][dyn][cflux][adtpol][L3]") { runFixture(fx("45_hipwat_pol_ewald_dt_l04"), false); }
TEST_CASE("TESTLMDA-DYN-50_aptetra_pol_ewald_dt_l04", "[ff][testlmda][dyn][cflux][adtpol][L3]") { runFixture(fx("50_aptetra_pol_ewald_dt_l04"), false); }
TEST_CASE("TESTLMDA-DYN-52_apgas_pol_ewald_dt_l04", "[ff][testlmda][dyn][cflux][adtpol][L3]") { runFixture(fx("52_apgas_pol_ewald_dt_l04"), false); }
TEST_CASE("TESTLMDA-DYN-54_hipmix_pol_ewald_dt_l04", "[ff][testlmda][dyn][cflux][adtpol][L3]") { runFixture(fx("54_hipmix_pol_ewald_dt_l04"), false); }
TEST_CASE("TESTLMDA-DYN-56_hipwat_pol_split_dt_l04", "[ff][testlmda][dyn][cflux][adtpol][L3]") { runFixture(fx("56_hipwat_pol_split_dt_l04"), false); }
TEST_CASE("TESTLMDA-DYN-59_aptetra_pol_mlist_dt_l04", "[ff][testlmda][dyn][cflux][adtpol][L3]") { runFixture(fx("59_aptetra_pol_mlist_dt_l04"), false); }
TEST_CASE("TESTLMDA-DYN-60_aptetra_rel_lig1_l085", "[ff][testlmda][dyn][cflux][rdt][L3]") { runFixture(fx("60_aptetra_rel_lig1_l085"), false); }
TEST_CASE("TESTLMDA-DYN-61_aptetra_rel_lig2_l015", "[ff][testlmda][dyn][cflux][rdt][L3]") { runFixture(fx("61_aptetra_rel_lig2_l015"), false); }
TEST_CASE("TESTLMDA-DYN-62_aptetra_rel_cross_l085", "[ff][testlmda][dyn][cflux][rdt][L3]") { runFixture(fx("62_aptetra_rel_cross_l085"), false); }
TEST_CASE("TESTLMDA-DYN-63_hipwat_rel_lig1_ewald_l085", "[ff][testlmda][dyn][cflux][rdt][L3]") { runFixture(fx("63_hipwat_rel_lig1_ewald_l085"), false); }
TEST_CASE("TESTLMDA-DYN-66_expnaclus_na_dt_l04", "[ff][testlmda][dyn][expol][adtpol][L3]") { runFixture(fx("66_expnaclus_na_dt_l04"), false); }
TEST_CASE("TESTLMDA-DYN-67_expnaclus_wat_dt_l04", "[ff][testlmda][dyn][expol][adtpol][L3]") { runFixture(fx("67_expnaclus_wat_dt_l04"), false); }
TEST_CASE("TESTLMDA-DYN-68_expbox_ewald_dt_l04", "[ff][testlmda][dyn][expol][adtpol][L3]") { runFixture(fx("68_expbox_ewald_dt_l04"), false); }
TEST_CASE("TESTLMDA-DYN-69_expnaclus_wat_st_l04", "[ff][testlmda][dyn][expol][astpol][L3]") { runFixture(fx("69_expnaclus_wat_st_l04"), false); }
TEST_CASE("TESTLMDA-DYN-70_expbox_ewald_st_l04", "[ff][testlmda][dyn][expol][astpol][L3]") { runFixture(fx("70_expbox_ewald_st_l04"), false); }
TEST_CASE("TESTLMDA-DYN-71_expnaclus_na_lin_st_l00", "[ff][testlmda][dyn][expol][astpol][L3]") { runFixture(fx("71_expnaclus_na_lin_st_l00"), false); }
TEST_CASE("TESTLMDA-DYN-72_expbox_ewald_nlist_st_l04", "[ff][testlmda][dyn][expol][astpol][L3]") { runFixture(fx("72_expbox_ewald_nlist_st_l04"), false); }
TEST_CASE("TESTLMDA-DYN-73_hipwat_ct_only_st_l04", "[ff][testlmda][dyn][ct][L3]") { runFixture(fx("73_hipwat_ct_only_st_l04"), false); }
TEST_CASE("TESTLMDA-DYN-74_hipwat_ct_only_dt_l04", "[ff][testlmda][dyn][ct][L3]") { runFixture(fx("74_hipwat_ct_only_dt_l04"), false); }
TEST_CASE("TESTLMDA-DYN-75_hipwat_ct_only_dtexp_l04", "[ff][testlmda][dyn][ct][L3]") { runFixture(fx("75_hipwat_ct_only_dtexp_l04"), false); }
TEST_CASE("TESTLMDA-DYN-76_hipwat_ct_mlist_dt_l04", "[ff][testlmda][dyn][ct][L3]") { runFixture(fx("76_hipwat_ct_mlist_dt_l04"), false); }
TEST_CASE("TESTLMDA-DYN-77_hipwat_ct_lin_dt_l00", "[ff][testlmda][dyn][ct][L3]") { runFixture(fx("77_hipwat_ct_lin_dt_l00"), false); }
TEST_CASE("TESTLMDA-DYN-78_hipwat_pol_ct_split_st_l04", "[ff][testlmda][dyn][ct][L3]") { runFixture(fx("78_hipwat_pol_ct_split_st_l04"), false); }
TEST_CASE("TESTLMDA-DYN-79_hipwat_pol_ct_ewald_dt_l04", "[ff][testlmda][dyn][ct][L3]") { runFixture(fx("79_hipwat_pol_ct_ewald_dt_l04"), false); }
TEST_CASE("TESTLMDA-DYN-80_aptetra_ct_st_l04", "[ff][testlmda][dyn][ct][L3]") { runFixture(fx("80_aptetra_ct_st_l04"), false); }
TEST_CASE("TESTLMDA-DYN-83_hipwat_ct_off_st_l04", "[ff][testlmda][dyn][ct][L3]") { runFixture(fx("83_hipwat_ct_off_st_l04"), false); }
TEST_CASE("TESTLMDA-DYN-84_aptetra_ct_rel_lig1_st_l085", "[ff][testlmda][dyn][ct][rdt][L3]") { runFixture(fx("84_aptetra_ct_rel_lig1_st_l085"), false); }
TEST_CASE("TESTLMDA-DYN-85_aptetra_ct_rel_lig2_st_l015", "[ff][testlmda][dyn][ct][rdt][L3]") { runFixture(fx("85_aptetra_ct_rel_lig2_st_l015"), false); }
TEST_CASE("TESTLMDA-DYN-86_aptetra_ct_rel_lig1_dt_l080", "[ff][testlmda][dyn][ct][rdt][L3]") { runFixture(fx("86_aptetra_ct_rel_lig1_dt_l080"), false); }
TEST_CASE("TESTLMDA-DYN-87_aptetra_ct_rel_lig2_dt_l020", "[ff][testlmda][dyn][ct][rdt][L3]") { runFixture(fx("87_aptetra_ct_rel_lig2_dt_l020"), false); }
TEST_CASE("TESTLMDA-DYN-88_aptetra_ct_rel_vdwm_l050", "[ff][testlmda][dyn][ct][rdt][L3]") { runFixture(fx("88_aptetra_ct_rel_vdwm_l050"), false); }
TEST_CASE("TESTLMDA-DYN-89_aptetra_pol_ct_rel_lig1_ewald_l080", "[ff][testlmda][dyn][ct][rdt][L3]") { runFixture(fx("89_aptetra_pol_ct_rel_lig1_ewald_l080"), false); }
TEST_CASE("TESTLMDA-DYN-90_hipwat_pol_ct_rel_lig1_ewald_l080", "[ff][testlmda][dyn][ct][rdt][L3]") { runFixture(fx("90_hipwat_pol_ct_rel_lig1_ewald_l080"), false); }
TEST_CASE("TESTLMDA-DYN-91_hipmix_rep_l04", "[ff][testlmda][dyn][repel][L3]") { runFixture(fx("91_hipmix_rep_l04"), false); }
TEST_CASE("TESTLMDA-DYN-92_hipmix_rep_nlist_l04", "[ff][testlmda][dyn][repel][L3]") { runFixture(fx("92_hipmix_rep_nlist_l04"), false); }
TEST_CASE("TESTLMDA-DYN-93_hipmix_rep_annih_l04", "[ff][testlmda][dyn][repel][L3]") { runFixture(fx("93_hipmix_rep_annih_l04"), false); }
TEST_CASE("TESTLMDA-DYN-94_hipmix_rep_taper_l04", "[ff][testlmda][dyn][repel][L3]") { runFixture(fx("94_hipmix_rep_taper_l04"), false); }
TEST_CASE("TESTLMDA-DYN-95_hipmix_rep_sc_m0p2_l04", "[ff][testlmda][dyn][repel][L3]") { runFixture(fx("95_hipmix_rep_sc_m0p2_l04"), false); }
TEST_CASE("TESTLMDA-DYN-96_hipmix_rep_sc_real_l04", "[ff][testlmda][dyn][repel][L3]") { runFixture(fx("96_hipmix_rep_sc_real_l04"), false); }
TEST_CASE("TESTLMDA-DYN-97_hipmix_rep_l00", "[ff][testlmda][dyn][repel][L3]") { runFixture(fx("97_hipmix_rep_l00"), false); }
TEST_CASE("TESTLMDA-DYN-98_hipmix_rep_l10", "[ff][testlmda][dyn][repel][L3]") { runFixture(fx("98_hipmix_rep_l10"), false); }
TEST_CASE("TESTLMDA-DYN-99_hipmix_rep_sc_m0p2_l10", "[ff][testlmda][dyn][repel][L3]") { runFixture(fx("99_hipmix_rep_sc_m0p2_l10"), false); }
TEST_CASE("TESTLMDA-DYN-100_hipmix_rep_d1_n12_l04", "[ff][testlmda][dyn][repel][L3]") { runFixture(fx("100_hipmix_rep_d1_n12_l04"), false); }
TEST_CASE("TESTLMDA-DYN-117_hipmix_rep_exp3_l08", "[ff][testlmda][dyn][repel][L3]") { runFixture(fx("117_hipmix_rep_exp3_l08"), false); }
TEST_CASE("TESTLMDA-DYN-101_hipmix_dsp_l04", "[ff][testlmda][dyn][disp][L3]") { runFixture(fx("101_hipmix_dsp_l04"), false); }
TEST_CASE("TESTLMDA-DYN-102_hipmix_dsp_nlist_l04", "[ff][testlmda][dyn][disp][L3]") { runFixture(fx("102_hipmix_dsp_nlist_l04"), false); }
TEST_CASE("TESTLMDA-DYN-103_hipmix_dsp_annih_l04", "[ff][testlmda][dyn][disp][L3]") { runFixture(fx("103_hipmix_dsp_annih_l04"), false); }
TEST_CASE("TESTLMDA-DYN-104_hipmix_dsp_taper_l04", "[ff][testlmda][dyn][disp][L3]") { runFixture(fx("104_hipmix_dsp_taper_l04"), false); }
TEST_CASE("TESTLMDA-DYN-105_hipmix_dsp_ewald_l04", "[ff][testlmda][dyn][disp][L3]") { runFixture(fx("105_hipmix_dsp_ewald_l04"), false); }
TEST_CASE("TESTLMDA-DYN-106_hipmix_dsp_ewald_nlist_annih_l04", "[ff][testlmda][dyn][disp][L3]") { runFixture(fx("106_hipmix_dsp_ewald_nlist_annih_l04"), false); }
TEST_CASE("TESTLMDA-DYN-107_hipmix_dsp_sc_real_l04", "[ff][testlmda][dyn][disp][L3]") { runFixture(fx("107_hipmix_dsp_sc_real_l04"), false); }
TEST_CASE("TESTLMDA-DYN-108_hipmix_dsp_ewald_n2_l00", "[ff][testlmda][dyn][disp][L3]") { runFixture(fx("108_hipmix_dsp_ewald_n2_l00"), false); }
TEST_CASE("TESTLMDA-DYN-109_hipmix_dsp_ewald_l10", "[ff][testlmda][dyn][disp][L3]") { runFixture(fx("109_hipmix_dsp_ewald_l10"), false); }
TEST_CASE("TESTLMDA-DYN-110_hipmix_dsp_d1_n1_l04", "[ff][testlmda][dyn][disp][L3]") { runFixture(fx("110_hipmix_dsp_d1_n1_l04"), false); }
TEST_CASE("TESTLMDA-DYN-113_hipmix_dsp_corr_l04", "[ff][testlmda][dyn][disp][L3]") { runFixture(fx("113_hipmix_dsp_corr_l04"), false); }
TEST_CASE("TESTLMDA-DYN-114_hipmix_dsp_corr_annih_l04", "[ff][testlmda][dyn][disp][L3]") { runFixture(fx("114_hipmix_dsp_corr_annih_l04"), false); }
TEST_CASE("TESTLMDA-DYN-115_hipmix_dsp_corr_n1_l04", "[ff][testlmda][dyn][disp][L3]") { runFixture(fx("115_hipmix_dsp_corr_n1_l04"), false); }
TEST_CASE("TESTLMDA-DYN-116_hipmix_dsp_corr_n2_l00", "[ff][testlmda][dyn][disp][L3]") { runFixture(fx("116_hipmix_dsp_corr_n2_l00"), false); }
TEST_CASE("TESTLMDA-DYN-120_hipmix_dsp_ewald_exp3_l08", "[ff][testlmda][dyn][disp][L3]") { runFixture(fx("120_hipmix_dsp_ewald_exp3_l08"), false); }
TEST_CASE("TESTLMDA-DYN-121_hipmix_dsp_corr_exp3_l06", "[ff][testlmda][dyn][disp][L3]") { runFixture(fx("121_hipmix_dsp_corr_exp3_l06"), false); }
TEST_CASE("TESTLMDA-DYN-122_hipmix_rep_qnt_l045", "[ff][testlmda][dyn][repel][L3]") { runFixture(fx("122_hipmix_rep_qnt_l045"), false); }
TEST_CASE("TESTLMDA-DYN-123_hipmix_rep_inv_l03", "[ff][testlmda][dyn][repel][L3]") { runFixture(fx("123_hipmix_rep_inv_l03"), false); }
TEST_CASE("TESTLMDA-DYN-124_hipmix_dsp_corr_qnt_l06", "[ff][testlmda][dyn][disp][L3]") { runFixture(fx("124_hipmix_dsp_corr_qnt_l06"), false); }
TEST_CASE("TESTLMDA-DYN-125_hipmix_dsp_ewald_inv_l04", "[ff][testlmda][dyn][disp][L3]") { runFixture(fx("125_hipmix_dsp_ewald_inv_l04"), false); }
TEST_CASE("TESTLMDA-DYN-118_water_vsoft_m15_p3_l05", "[ff][testlmda][dyn][L3]") { runFixture(fx("118_water_vsoft_m15_p3_l05"), false); }
TEST_CASE("TESTLMDA-DYN-119_water_vsoft_m05_p1_l03", "[ff][testlmda][dyn][L3]") { runFixture(fx("119_water_vsoft_m05_p1_l03"), false); }
TEST_CASE("TESTLMDA-DYN-126_water_rep_rels_vdwm_l05", "[ff][testlmda][dyn][rdt][repel][L3]") { runFixture(fx("126_water_rep_rels_vdwm_l05"), false); }
TEST_CASE("TESTLMDA-DYN-127_water_rep_rels_vdwm_nlist_l05", "[ff][testlmda][dyn][rdt][repel][L3]") { runFixture(fx("127_water_rep_rels_vdwm_nlist_l05"), false); }
TEST_CASE("TESTLMDA-DYN-128_water_rep_rels_vdwm_annih_l05", "[ff][testlmda][dyn][rdt][repel][L3]") { runFixture(fx("128_water_rep_rels_vdwm_annih_l05"), false); }
TEST_CASE("TESTLMDA-DYN-129_water_rep_rels_vdwm_qnt_l035", "[ff][testlmda][dyn][rdt][repel][L3]") { runFixture(fx("129_water_rep_rels_vdwm_qnt_l035"), false); }
TEST_CASE("TESTLMDA-DYN-130_water_rep_rels3_l050", "[ff][testlmda][dyn][rdt][repel][L3]") { runFixture(fx("130_water_rep_rels3_l050"), false); }
TEST_CASE("TESTLMDA-DYN-131_water_rep_rels3_l085", "[ff][testlmda][dyn][rdt][repel][L3]") { runFixture(fx("131_water_rep_rels3_l085"), false); }
TEST_CASE("TESTLMDA-DYN-132_water_rep_rels3_l015", "[ff][testlmda][dyn][rdt][repel][L3]") { runFixture(fx("132_water_rep_rels3_l015"), false); }
TEST_CASE("TESTLMDA-DYN-134_water_dsp_rels_vdwm_l05", "[ff][testlmda][dyn][rdt][disp][L3]") { runFixture(fx("134_water_dsp_rels_vdwm_l05"), false); }
TEST_CASE("TESTLMDA-DYN-135_water_dsp_rels_vdwm_nlist_l05", "[ff][testlmda][dyn][rdt][disp][L3]") { runFixture(fx("135_water_dsp_rels_vdwm_nlist_l05"), false); }
TEST_CASE("TESTLMDA-DYN-136_water_dsp_rels_vdwm_annih_l05", "[ff][testlmda][dyn][rdt][disp][L3]") { runFixture(fx("136_water_dsp_rels_vdwm_annih_l05"), false); }
TEST_CASE("TESTLMDA-DYN-137_water_dsp_rels_vdwm_corr_l03", "[ff][testlmda][dyn][rdt][disp][L3]") { runFixture(fx("137_water_dsp_rels_vdwm_corr_l03"), false); }
TEST_CASE("TESTLMDA-DYN-138_water_dsp_ewald_rels_vdwm_l04", "[ff][testlmda][dyn][rdt][disp][L3]") { runFixture(fx("138_water_dsp_ewald_rels_vdwm_l04"), false); }
TEST_CASE("TESTLMDA-DYN-139_water_dsp_ewald_rels_vdwm_nlist_l04", "[ff][testlmda][dyn][rdt][disp][L3]") { runFixture(fx("139_water_dsp_ewald_rels_vdwm_nlist_l04"), false); }
TEST_CASE("TESTLMDA-DYN-140_water_dsp_ewald_rels_vdwm_annih_l04", "[ff][testlmda][dyn][rdt][disp][L3]") { runFixture(fx("140_water_dsp_ewald_rels_vdwm_annih_l04"), false); }
TEST_CASE("TESTLMDA-DYN-141_water_dsp_ewald_rels_vdwm_qnt_l035", "[ff][testlmda][dyn][rdt][disp][L3]") { runFixture(fx("141_water_dsp_ewald_rels_vdwm_qnt_l035"), false); }
TEST_CASE("TESTLMDA-DYN-142_water_dsp_ewald_rels3_l050", "[ff][testlmda][dyn][rdt][disp][L3]") { runFixture(fx("142_water_dsp_ewald_rels3_l050"), false); }
TEST_CASE("TESTLMDA-DYN-143_water_dsp_ewald_rels3_l085", "[ff][testlmda][dyn][rdt][disp][L3]") { runFixture(fx("143_water_dsp_ewald_rels3_l085"), false); }
TEST_CASE("TESTLMDA-DYN-144_water_dsp_ewald_rels3_l015", "[ff][testlmda][dyn][rdt][disp][L3]") { runFixture(fx("144_water_dsp_ewald_rels3_l015"), false); }
TEST_CASE("TESTLMDA-DYN-146_water_dsp_ewald_annih_all_l00", "[ff][testlmda][dyn][disp][L3]") { runFixture(fx("146_water_dsp_ewald_annih_all_l00"), false); }
TEST_CASE("TESTLMDA-DYN-147_water_dhal_l05", "[ff][testlmda][dyn][dhal][disp][L3]") { runFixture(fx("147_water_dhal_l05"), false); }
TEST_CASE("TESTLMDA-DYN-148_water_dhal_rels_vdwm_l04", "[ff][testlmda][dyn][dhal][disp][L3]") { runFixture(fx("148_water_dhal_rels_vdwm_l04"), false); }
TEST_CASE("TESTLMDA-DYN-149_water_dhal_rels3_l015", "[ff][testlmda][dyn][dhal][disp][L3]") { runFixture(fx("149_water_dhal_rels3_l015"), false); }
TEST_CASE("TESTLMDA-DYN-150_water_dhal_rels3_l085", "[ff][testlmda][dyn][dhal][disp][L3]") { runFixture(fx("150_water_dhal_rels3_l085"), false); }
TEST_CASE("TESTLMDA-DYN-151_water_dhal_rels_vdwm_damp_l04", "[ff][testlmda][dyn][dhal][disp][L3]") { runFixture(fx("151_water_dhal_rels_vdwm_damp_l04"), false); }
TEST_CASE("TESTLMDA-DYN-153_tip3_lj_l04", "[ff][testlmda][dyn][lj][L3]") { runFixture(fx("153_tip3_lj_l04"), false); }
TEST_CASE("TESTLMDA-DYN-154_tip3_lj_nlist_soft_l03", "[ff][testlmda][dyn][lj][L3]") { runFixture(fx("154_tip3_lj_nlist_soft_l03"), false); }
TEST_CASE("TESTLMDA-DYN-155_tip3_lj_lights_annih_l03", "[ff][testlmda][dyn][lj][L3]") { runFixture(fx("155_tip3_lj_lights_annih_l03"), false); }
TEST_CASE("TESTLMDA-DYN-156_tip3_chg_l04", "[ff][testlmda][dyn][charge][L3]") { runFixture(fx("156_tip3_chg_l04"), false); }
TEST_CASE("TESTLMDA-DYN-157_tip3_both_nlist_l06", "[ff][testlmda][dyn][charge][L3]") { runFixture(fx("157_tip3_both_nlist_l06"), false); }
TEST_CASE("TESTLMDA-DYN-158_tip3_both_lights_inv_l05", "[ff][testlmda][dyn][charge][L3]") { runFixture(fx("158_tip3_both_lights_inv_l05"), false); }
TEST_CASE("TESTLMDA-DYN-162_trp_chg_exfield_l05", "[ff][testlmda][dyn][charge][L3]") { runFixture(fx("162_trp_chg_exfield_l05"), false); }
TEST_CASE("TESTLMDA-DYN-163_tip3_rels_lig2_l04", "[ff][testlmda][dyn][charge][L3]") { runFixture(fx("163_tip3_rels_lig2_l04"), false); }
TEST_CASE("TESTLMDA-DYN-164_tip3_rels_vdwm_nlist_l04", "[ff][testlmda][dyn][charge][L3]") { runFixture(fx("164_tip3_rels_vdwm_nlist_l04"), false); }
TEST_CASE("TESTLMDA-DYN-165_tip3_rels3_l015", "[ff][testlmda][dyn][charge][L3]") { runFixture(fx("165_tip3_rels3_l015"), false); }
TEST_CASE("TESTLMDA-DYN-166_tip3_rels3_lights_l085", "[ff][testlmda][dyn][charge][L3]") { runFixture(fx("166_tip3_rels3_lights_l085"), false); }
TEST_CASE("TESTLMDA-DYN-167_trp_chg_ewald_l05", "[ff][testlmda][dyn][charge][L3]") { runFixture(fx("167_trp_chg_ewald_l05"), false); }
TEST_CASE("TESTLMDA-DYN-168_octwat_pol_ewald_st_l05", "[ff][testlmda][dyn][octahedron][L3]") { runFixture(fx("168_octwat_pol_ewald_st_l05"), false); }
TEST_CASE("TESTLMDA-DYN-169_octwat_all_vcorr_nlist_dt_l04", "[ff][testlmda][dyn][octahedron][L3]") { runFixture(fx("169_octwat_all_vcorr_nlist_dt_l04"), false); }
TEST_CASE("TESTLMDA-DYN-170_octwat_rels3_l085", "[ff][testlmda][dyn][octahedron][rdt][L3]") { runFixture(fx("170_octwat_rels3_l085"), false); }
TEST_CASE("TESTLMDA-DYN-171_octwat_rels3_l015", "[ff][testlmda][dyn][octahedron][rdt][L3]") { runFixture(fx("171_octwat_rels3_l015"), false); }
TEST_CASE("TESTLMDA-DYN-172_octwat_rels_vdwm_vcorr_nlist_l05", "[ff][testlmda][dyn][octahedron][rdt][L3]") { runFixture(fx("172_octwat_rels_vdwm_vcorr_nlist_l05"), false); }
TEST_CASE("TESTLMDA-DYN-173_octwat_rels_lig1_st_l085", "[ff][testlmda][dyn][octahedron][rdt][L3]") { runFixture(fx("173_octwat_rels_lig1_st_l085"), false); }
TEST_CASE("TESTLMDA-DYN-174_octwat_ast_vcorr_trunc_nlist_l05", "[ff][testlmda][dyn][octahedron][L3]") { runFixture(fx("174_octwat_ast_vcorr_trunc_nlist_l05"), false); }
TEST_CASE("TESTLMDA-DYN-175_water_flux_l04", "[ff][testlmda][dyn][cflux][L3]") { runFixture(fx("175_water_flux_l04"), false); }
TEST_CASE("TESTLMDA-DYN-176_water_flux_ewald_l04", "[ff][testlmda][dyn][cflux][L3]") { runFixture(fx("176_water_flux_ewald_l04"), false); }
TEST_CASE("TESTLMDA-DYN-177_water_pol_flux_ewald_st_l04", "[ff][testlmda][dyn][cflux][L3]") { runFixture(fx("177_water_pol_flux_ewald_st_l04"), false); }
TEST_CASE("TESTLMDA-DYN-178_water_pol_flux_dt_l04", "[ff][testlmda][dyn][cflux][L3]") { runFixture(fx("178_water_pol_flux_dt_l04"), false); }
TEST_CASE("TESTLMDA-DYN-179_water_pol_flux_ewald_dt_l04", "[ff][testlmda][dyn][cflux][L3]") { runFixture(fx("179_water_pol_flux_ewald_dt_l04"), false); }
TEST_CASE("TESTLMDA-DYN-180_water_vsoft_n1_l00", "[ff][testlmda][dyn][L3]") { runFixture(fx("180_water_vsoft_n1_l00"), false); }
TEST_CASE("TESTLMDA-DYN-181_water_vsoft_n1_nlist_l04", "[ff][testlmda][dyn][L3]") { runFixture(fx("181_water_vsoft_n1_nlist_l04"), false); }
TEST_CASE("TESTLMDA-DYN-182_water_vsoft_n1_vcorr_l00", "[ff][testlmda][dyn][L3]") { runFixture(fx("182_water_vsoft_n1_vcorr_l00"), false); }
TEST_CASE("TESTLMDA-DYN-183_water_rels_vdwm_n1_l05", "[ff][testlmda][dyn][rdt][L3]") { runFixture(fx("183_water_rels_vdwm_n1_l05"), false); }
TEST_CASE("TESTLMDA-DYN-184_hipmix_rep_sc_m02_l04", "[ff][testlmda][dyn][repel][L3]") { runFixture(fx("184_hipmix_rep_sc_m02_l04"), false); }
TEST_CASE("TESTLMDA-DYN-185_hipmix_rep_n1_l00", "[ff][testlmda][dyn][repel][L3]") { runFixture(fx("185_hipmix_rep_n1_l00"), false); }
TEST_CASE("TESTLMDA-DYN-186_hipmix_rep_n1_nlist_l04", "[ff][testlmda][dyn][repel][L3]") { runFixture(fx("186_hipmix_rep_n1_nlist_l04"), false); }
TEST_CASE("TESTLMDA-DYN-187_tip3_lj_m05_nlist_l03", "[ff][testlmda][dyn][lj][L3]") { runFixture(fx("187_tip3_lj_m05_nlist_l03"), false); }
TEST_CASE("TESTLMDA-DYN-188_tip3_lj_m15_l03", "[ff][testlmda][dyn][lj][L3]") { runFixture(fx("188_tip3_lj_m15_l03"), false); }
TEST_CASE("TESTLMDA-DYN-189_water_dhal_n1_l00", "[ff][testlmda][dyn][dhal][disp][L3]") { runFixture(fx("189_water_dhal_n1_l00"), false); }
#endif
