#include "ff/amoeba/empole.h"
#include "ff/amoeba/epolar.h"
#include "ff/amoeba/induce.h"
#include "ff/modamoeba.h"
#include <array>
#include <tinker/detail/units.hh>

#include "test.h"
#include "testrt.h"

using namespace tinker;

/**
 * \brief
 * The last molecule in the local-frame test case is a NH3, where all of its 4
 * atoms are in the xy-plane. Therefore the z-gradient components of this
 * molecule are not included in the test.
 */
static bool do_ij(int i, int /* j */)
{
   return i < n - 4;
}

TEST_CASE("Local-Frame-1", "[ff][empole][nonewald][local-frame][L1]")
{
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");

   const char* k = "test_local_frame.key";

   const char* x1 = "test_local_frame.xyz";
   TestFile fx1(TINKER9_DIRSTR "/test/file/local_frame/local_frame.xyz", x1);

   int usage = 0;
   usage |= calc::xyz;
   usage |= calc::vmask;

   SECTION("empole -- gas phase, no cutoff")
   {
      std::string key1 = "multipoleterm    only\n";
      TestFile fke(TINKER9_DIRSTR "/test/file/local_frame/local_frame.key", k, key1);

      const char* argv[] = {"dummy", x1};
      int argc = 2;

      const double eps_e = 1.0e-5;
      const double ref_eng = -95.7432;
      const int ref_count = 201;
      const double eps_g = 0.0005;
      const double ref_grad[][3] = {
         {-20.9915, 29.4368, 0.5977},
         {12.7503, -9.9272, 3.3604},
         {15.0932, -5.2916, 0.1809},
         {-6.0154, 0.6960, -0.2064},
         {-5.0594, 4.3698, -1.3173},
         {36.4924, -26.8619, 11.0059},
         {-11.2357, 10.4015, -1.8246},
         {-26.9426, 13.9832, -5.6296},
         {12.3270, -4.4632, 9.1612},
         {-6.1247, 3.8477, -1.6673},
         {3.8365, -3.0201, -1.0674},
         {-1.5792, 0.9991, -0.5125},
         {-2.3155, 1.5935, 0.3036},
         {-2.0629, 1.7467, 0.9395},
         {0.1139, -5.1353, 9.9238},
         {-1.9284, 1.1291, -2.8500},
         {1.1353, -0.2388, -5.6115},
         {-0.2273, 6.5552, -7.8322},
         {23.9256, -41.7121, -54.8522},
         {-18.7124, 10.4403, 14.7822},
         {-5.9925, 9.8477, 12.4384},
         {3.5134, 1.6034, 20.6774},
      };
      const double eps_v = 0.005;
      const double ref_v[][3] = {{72.625, -34.730, 8.520}, {-34.730, 53.125, 1.981}, {8.520, 1.981, 5.005}};

      TestSession session(argc, argv);
      rc_flag = usage;
      session.init();

      energy(calc::v0);
      COMPARE_ENERGY(em, ref_eng, eps_e);

      energy(calc::v1);
      COMPARE_ENERGY(em, ref_eng, eps_e);
      COMPARE_GRADIENT2(ref_grad, eps_g, do_ij);
      COMPARE_VIR2(vir_em, vir_trq, ref_v, eps_v);

      energy(calc::v3);
      COMPARE_ENERGY(em, ref_eng, eps_e);
      COMPARE_COUNT(nem, ref_count);

      session.end();
   }
}

TEST_CASE("Local-Frame-2", "[ff][empole][ewald][local-frame][L1]")
{
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");

   const char* k = "test_local_frame.key";

   const char* x1 = "test_local_frame.xyz";
   TestFile fx1(TINKER9_DIRSTR "/test/file/local_frame/local_frame.xyz", x1);

   int usage = 0;
   usage |= calc::xyz;
   usage |= calc::vmask;

   SECTION("empole -- pme")
   {
      std::string key1 = "multipoleterm    only\n";
      key1 += "ewald\newald-eps 1.0D-8\npme-density 3.0\npme-order 8\nppme-order 8\n";
      key1 += "ewald-cutoff    7.0\n";
      key1 += "neighbor-list\n";
      key1 += "list-buffer    0.1\n";
      key1 += "a-axis    20.0\n";
      TestFile fke(TINKER9_DIRSTR "/test/file/local_frame/local_frame.key", k, key1);

      const char* argv[] = {"dummy", x1};
      int argc = 2;

      const double eps_e = 0.0001;
      // emreal 132.76851908903473
      // +recip 279.94500604 // recip 147.17648695
      // +self -99.21521677 // self -379.1602228111336
      const double ref_ereal = 132.76851908903473;
      const double ref_erecip = 147.17648695;
      const double ref_eself = -379.1602228111336;
      const double ref_eng = ref_eself + ref_erecip + ref_ereal;
      const int ref_count = 222;
      const double eps_g = 0.0005;
      const double ref_grad[][3] = {{-20.0027, 29.0420, 0.7689}, {11.7608, -9.5199, 3.2443}, {14.5398, -4.9548, 0.0972},
         {-5.7173, 0.4991, -0.1742}, {-4.7799, 4.2123, -1.2679}, {35.8926, -26.6008, 10.8782},
         {-10.9450, 10.2569, -1.7525}, {-26.6461, 13.8736, -5.5678}, {11.7937, -4.1725, 8.9365},
         {-5.7062, 3.6223, -1.5095}, {3.5424, -2.8764, -1.0881}, {-1.4551, 0.9337, -0.4933}, {-2.1745, 1.4948, 0.3227},
         {-1.9201, 1.7173, 0.9561}, {-0.5579, -4.9838, 9.6136}, {-1.8166, 1.1468, -2.7426}, {1.4004, -0.2999, -5.4506},
         {0.0408, 6.4376, -7.8145}, {22.8761, -41.4445, -54.9923}, {-18.0469, 10.1066, 14.8617},
         {-5.9456, 9.7045, 12.4719}, {3.8675, 1.8050, 20.7024}};
      const double eps_v = 0.001;
      const double ref_v[][3] = {{76.915, -30.895, 6.878}, {-30.895, 53.689, 2.661}, {6.878, 2.661, 3.501}};

      TestSession session(argc, argv);
      rc_flag = usage;
      session.init();

      energy(calc::v0);
      COMPARE_ENERGY(em, ref_eng, eps_e);

      energy(calc::v1);
      COMPARE_ENERGY(em, ref_eng, eps_e);
      COMPARE_GRADIENT(ref_grad, eps_g);
      COMPARE_VIR2(vir_em, vir_trq, ref_v, eps_v);

      energy(calc::v3);
      COMPARE_ENERGY(em, ref_eng, eps_e);
      COMPARE_COUNT(nem, ref_count);

      session.end();
   }
}

#define COMPARE_CODE_BLOCK2                        \
   {                                               \
      energy(calc::v0);                            \
      COMPARE_ENERGY(ep, ref_eng, eps_e);          \
                                                   \
      energy(calc::v1);                            \
      COMPARE_ENERGY(ep, ref_eng, eps_e);          \
      COMPARE_GRADIENT2(ref_grad, eps_g, do_ij);   \
      COMPARE_VIR2(vir_ep, vir_trq, ref_v, eps_v); \
                                                   \
      energy(calc::v3);                            \
      COMPARE_ENERGY(ep, ref_eng, eps_e);          \
      COMPARE_COUNT(nep, ref_count);               \
                                                   \
      energy(calc::v4);                            \
      COMPARE_ENERGY(ep, ref_eng, eps_e);          \
      COMPARE_GRADIENT2(ref_grad, eps_g, do_ij);   \
                                                   \
      energy(calc::v5);                            \
      COMPARE_GRADIENT2(ref_grad, eps_g, do_ij);   \
                                                   \
      energy(calc::v6);                            \
      COMPARE_GRADIENT2(ref_grad, eps_g, do_ij);   \
      COMPARE_VIR2(vir_ep, vir_trq, ref_v, eps_v); \
   }

TEST_CASE("Local-Frame-3", "[ff][epolar][nonewald][local-frame][L1]")
{
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");

   const char* k = "test_local_frame.key";
   std::string key1 = "usolve-cutoff    0.01\n";
   key1 += "polarizeterm    only\n";
   TestFile fke(TINKER9_DIRSTR "/test/file/local_frame/local_frame.key", k, key1);

   const char* x1 = "test_local_frame.xyz";
   TestFile fx1(TINKER9_DIRSTR "/test/file/local_frame/local_frame.xyz", x1);

   int usage = 0;
   usage |= calc::xyz;
   usage |= calc::vmask;

   const char* argv[] = {"dummy", x1};
   int argc = 2;

   const double debye = units::debye;
   const double eps_f = 0.0001;

   TestSession session(argc, argv);
   rc_flag = usage;
   session.init();

   SECTION("dfield -- non-ewald no cutoff")
   {
      const double ref_dir_field_d[][3] = {{0.0632, -0.0886, -0.0018}, {0.0332, -0.0268, 0.0058},
         {0.0771, -0.0274, 0.0004}, {0.0567, -0.0101, -0.0015}, {0.0609, -0.0428, 0.0132}, {0.1799, -0.1501, 0.0475},
         {0.1291, -0.1097, 0.0187}, {0.2264, -0.1796, 0.0300}, {0.0617, -0.0242, 0.0407}, {0.0420, -0.0311, 0.0001},
         {0.0230, -0.0237, -0.0167}, {0.0167, -0.0148, -0.0114}, {0.0190, -0.0233, -0.0202}, {0.0215, -0.0292, -0.0307},
         {-0.0020, -0.0570, 0.0876}, {0.0402, -0.0723, 0.0618}, {-0.0272, -0.0261, 0.0970}, {0.0030, -0.0984, 0.1580},
         {0.0209, -0.1631, -0.0351}, {0.0056, -0.0713, -0.0274}, {0.1466, -0.1529, 0.0013},
         {-0.1215, -0.1945, -0.0897}};
      const double ref_dir_field_p[][3] = {{0.0632, -0.0886, -0.0018}, {0.0332, -0.0268, 0.0058},
         {0.0771, -0.0274, 0.0004}, {0.0567, -0.0101, -0.0015}, {0.0609, -0.0428, 0.0132}, {0.1799, -0.1501, 0.0475},
         {0.1291, -0.1097, 0.0187}, {0.2264, -0.1796, 0.0300}, {0.0697, -0.0275, 0.0461}, {0.0420, -0.0311, 0.0001},
         {0.0230, -0.0237, -0.0167}, {0.0369, -0.0230, 0.0194}, {0.0607, -0.0264, -0.0032}, {0.0483, -0.0565, -0.0134},
         {-0.0020, -0.0570, 0.0876}, {0.0402, -0.0723, 0.0618}, {-0.0272, -0.0261, 0.0970}, {0.0030, -0.0984, 0.1580},
         {0.0209, -0.1631, -0.0351}, {0.0056, -0.0713, -0.0274}, {0.1466, -0.1529, 0.0013},
         {-0.1215, -0.1945, -0.0897}};

      zeroEGV();
      mpoleInit(calc::v0, false);
      dfieldNonEwald(udir, udirp);
      std::vector<std::array<double, 3>> fieldd, fieldp;
      fieldd.resize(n);
      fieldp.resize(n);
      darray::copyout(g::q0, n, &fieldd[0][0], udir);
      darray::copyout(g::q0, n, &fieldp[0][0], udirp);
      waitFor(g::q0);
      for (int i = 0; i < n; ++i) {
         for (int j = 0; j < 3; ++j) {
            REQUIRE(fieldd[i][j] == Approx(ref_dir_field_d[i][j]).margin(eps_f));
            REQUIRE(fieldp[i][j] == Approx(ref_dir_field_p[i][j]).margin(eps_f));
         }
      }
   }

   SECTION("ufield -- non-ewald no cutoff")
   {
      const double ref_ufield_d[][3] = {{0.2171, 1.7393, 0.3937}, {-0.0768, -0.7185, 0.1626},
         {-0.4172, -0.8336, -0.7593}, {-0.3755, -0.4743, -0.5571}, {-0.3918, -1.1932, -0.6319},
         {-0.4074, -0.4488, 0.0958}, {-0.5865, -0.2294, 0.5782}, {-0.2908, -0.4478, 0.2516}, {0.5830, -0.5150, -0.4780},
         {0.1768, -1.2311, 0.0137}, {-1.3528, -1.3973, -0.7081}, {-1.0405, -0.5500, 0.6940}, {-0.0828, 0.0215, -0.2048},
         {-1.0584, 0.0414, -0.1254}, {-1.7674, -1.6456, -1.6328}, {-0.7705, -1.2322, -1.0136},
         {-1.2783, 0.2778, -0.1103}, {-0.9239, -1.1300, 0.6484}, {-1.9449, -2.2349, -2.4348},
         {-0.0062, 0.3626, -1.6759}, {0.7257, -1.4398, -1.0205}, {-1.5095, -0.8471, -1.4955}};
      const double ref_ufield_p[][3] = {{0.1942, 1.6373, 0.3969}, {-0.0770, -0.6580, 0.1638},
         {-0.3878, -0.6974, -0.5665}, {-0.3390, -0.3660, -0.4104}, {-0.3833, -1.0256, -0.4906},
         {-0.3573, -0.3907, 0.1704}, {-0.5076, -0.2187, 0.5236}, {-0.2260, -0.4438, 0.2835}, {0.5554, -0.4572, -0.4330},
         {0.1458, -1.1176, 0.0421}, {-1.3029, -1.2660, -0.6027}, {-0.9806, -0.4974, 0.6001}, {-0.0944, 0.0638, -0.1612},
         {-1.0025, 0.0203, -0.0974}, {-1.6961, -1.5330, -1.4690}, {-0.7433, -1.1496, -0.8978},
         {-1.2131, 0.2382, -0.0705}, {-0.8943, -1.0352, 0.5990}, {-1.8822, -2.1268, -2.2442},
         {-0.0331, 0.4012, -1.5516}, {0.7016, -1.3551, -0.9421}, {-1.4662, -0.8545, -1.3742}};

      zeroEGV();
      mpoleInit(calc::v0, false);
      std::vector<std::array<double, 3>> ud, up;
      ud.resize(n);
      up.resize(n);
      for (int i = 0; i < n; ++i) {
         for (int j = 0; j < 3; ++j) {
            ud[i][j] = 0.1 * (i + 1) + 0.03 * (j + 1);
            up[i][j] = 0.1 * (i + 1) - 0.03 * (j + 1);
         }
      }
      darray::copyin(g::q0, n, uind, &ud[0][0]);
      darray::copyin(g::q0, n, uinp, &up[0][0]);
      waitFor(g::q0);
      ufieldNonEwald(uind, uinp, udir, udirp);
      ud.resize(n);
      up.resize(n);
      darray::copyout(g::q0, n, &ud[0][0], udir);
      darray::copyout(g::q0, n, &up[0][0], udirp);
      waitFor(g::q0);
      for (int i = 0; i < n; ++i) {
         for (int j = 0; j < 3; ++j) {
            REQUIRE(ud[i][j] == Approx(ref_ufield_d[i][j]).margin(eps_f));
            REQUIRE(up[i][j] == Approx(ref_ufield_p[i][j]).margin(eps_f));
         }
      }
   }

   SECTION("default induce routine -- non-ewald no cutoff")
   {
      const double ref_ud_debye[][3] = {{0.0256, -0.0849, -0.0107}, {1.3172, -0.8359, 0.5512},
         {0.2342, -0.0712, 0.0100}, {0.0651, -0.0337, 0.0202}, {0.1076, -0.0967, 0.0939}, {0.5459, -0.5351, 0.1614},
         {0.1637, -0.1555, -0.0992}, {0.5366, -0.4246, -0.0109}, {0.2835, -0.0694, 0.1701}, {0.2570, -0.1309, -0.0448},
         {0.1316, -0.0672, -0.0213}, {0.0195, -0.0099, -0.0283}, {0.0558, -0.0130, -0.0514}, {0.0402, -0.0646, -0.0392},
         {-0.0107, -0.1520, 0.3173}, {0.1540, -0.1650, 0.1211}, {-0.0419, 0.0277, 0.1490}, {0.0006, -0.1720, 0.4521},
         {0.2376, -0.6121, -0.0925}, {0.0203, -0.1166, -0.0128}, {0.3638, -0.1926, 0.0577},
         {-0.2110, -0.4679, -0.1808}};
      const double ref_up_debye[][3] = {{0.0254, -0.0847, -0.0108}, {1.3219, -0.8336, 0.5631},
         {0.2326, -0.0713, 0.0118}, {0.0647, -0.0340, 0.0205}, {0.1068, -0.0964, 0.0940}, {0.5453, -0.5340, 0.1619},
         {0.1633, -0.1551, -0.0986}, {0.5363, -0.4239, -0.0098}, {0.3281, -0.0868, 0.2021}, {0.3042, -0.1482, -0.0182},
         {0.0552, -0.0342, -0.0785}, {0.0683, -0.0313, 0.0402}, {0.1544, -0.0293, -0.0008}, {0.1074, -0.1232, 0.0090},
         {-0.0075, -0.1480, 0.3169}, {0.1544, -0.1631, 0.1208}, {-0.0376, 0.0295, 0.1482}, {0.0018, -0.1711, 0.4538},
         {0.2329, -0.6094, -0.0903}, {0.0180, -0.1162, -0.0128}, {0.3620, -0.1921, 0.0590},
         {-0.2126, -0.4665, -0.1829}};

      zeroEGV();
      mpoleInit(calc::v0, false);
      induce(uind, uinp);
      std::vector<std::array<double, 3>> ud, up;
      ud.resize(n);
      up.resize(n);
      darray::copyout(g::q0, n, &ud[0][0], uind);
      darray::copyout(g::q0, n, &up[0][0], uinp);
      waitFor(g::q0);
      for (int i = 0; i < n; ++i) {
         for (int j = 0; j < 3; ++j) {
            REQUIRE(ud[i][j] * debye == Approx(ref_ud_debye[i][j]).margin(eps_f));
            REQUIRE(up[i][j] * debye == Approx(ref_up_debye[i][j]).margin(eps_f));
         }
      }
   }

   SECTION("epolar via dot product")
   {
      const double ref_eng = -37.7476;

      zeroEGV();
      epolar(calc::v0);
      COMPARE_ENERGY(ep, ref_eng, eps_f);
   }

   SECTION("various epolar versions -- non-ewald no cutoff")
   {
      const double eps_e = eps_f;
      const double ref_eng = -37.7476;
      const int ref_count = 201;
      const double eps_g = eps_f;
      const double ref_grad[][3] = {{6.5312, 20.1361, 5.8824}, {13.2027, -5.6940, 7.3885}, {-3.2986, 0.8521, 1.9560},
         {0.8378, 0.0755, -0.0391}, {1.2206, -1.5629, -2.3336}, {4.3143, -2.4724, 3.7688}, {0.8981, -0.1895, 1.4048},
         {-13.5406, 5.6213, -0.7109}, {-0.9682, 0.7014, -4.1109}, {0.4035, -1.7353, 1.4395}, {0.1023, 0.9368, -0.3637},
         {-0.0900, -0.2618, -0.0421}, {0.1241, -0.2121, 0.2100}, {-0.0689, -0.6002, -0.5924},
         {-0.6472, 1.1960, -0.4438}, {0.8111, -0.4277, -0.1703}, {-0.1691, -0.0039, 0.8109}, {2.2442, 1.1983, -6.2875},
         {0.7050, -6.5825, -2.1732}, {-1.8648, 0.9475, 0.1880}, {-2.9745, -1.0412, -1.0236},
         {-7.7731, -10.8813, -4.7577}};
      const double eps_v = 0.001;
      const double ref_v[][3] = {{49.240, 5.348, 14.007}, {5.348, 37.803, 9.677}, {14.007, 9.677, 33.519}};

      COMPARE_CODE_BLOCK2;
   }

   session.end();
}

TEST_CASE("Local-Frame-4", "[ff][epolar][ewald][local-frame][L1]")
{
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");

   const char* k = "test_local_frame.key";
   std::string key1 = "usolve-cutoff    0.01\n";
   key1 += "polarizeterm    only\n";
   key1 += "ewald\newald-eps 1.0D-8\npme-density 3.0\npme-order 8\nppme-order 8\n";
   key1 += "ewald-cutoff    7.0\n";
   key1 += "neighbor-list\n";
   key1 += "list-buffer    0.1\n";
   key1 += "a-axis    20.0\n";
   TestFile fke(TINKER9_DIRSTR "/test/file/local_frame/local_frame.key", k, key1);

   const char* x1 = "test_local_frame.xyz";
   TestFile fx1(TINKER9_DIRSTR "/test/file/local_frame/local_frame.xyz", x1);

   int usage = 0;
   usage |= calc::xyz;
   usage |= calc::vmask;

   const char* argv[] = {"dummy", x1};
   int argc = 2;

   const double debye = units::debye;
   const double eps_f = 0.0001;

   TestSession session(argc, argv);
   rc_flag = usage;
   session.init();

   SECTION("dfield -- pme")
   {
      const double ref_dir_field_d[][3] = {{0.0602, -0.0874, -0.0023}, {0.0302, -0.0256, 0.0054},
         {0.0742, -0.0256, -0.0002}, {0.0539, -0.0081, -0.0020}, {0.0576, -0.0410, 0.0126}, {0.1771, -0.1486, 0.0468},
         {0.1263, -0.1083, 0.0180}, {0.2235, -0.1782, 0.0294}, {0.0590, -0.0227, 0.0399}, {0.0394, -0.0297, -0.0006},
         {0.0203, -0.0223, -0.0171}, {0.0143, -0.0136, -0.0118}, {0.0160, -0.0218, -0.0204}, {0.0188, -0.0281, -0.0310},
         {-0.0052, -0.0558, 0.0867}, {0.0372, -0.0710, 0.0610}, {-0.0301, -0.0249, 0.0960}, {-0.0002, -0.0972, 0.1573},
         {0.0175, -0.1617, -0.0355}, {0.0020, -0.0698, -0.0279}, {0.1435, -0.1515, 0.0008},
         {-0.1250, -0.1933, -0.0901}};
      const double ref_dir_field_p[][3] = {{0.0602, -0.0874, -0.0023}, {0.0302, -0.0256, 0.0054},
         {0.0742, -0.0256, -0.0002}, {0.0539, -0.0081, -0.0020}, {0.0576, -0.0410, 0.0126}, {0.1771, -0.1486, 0.0468},
         {0.1263, -0.1083, 0.0180}, {0.2235, -0.1782, 0.0294}, {0.0670, -0.0260, 0.0454}, {0.0394, -0.0297, -0.0006},
         {0.0203, -0.0223, -0.0171}, {0.0345, -0.0217, 0.0189}, {0.0577, -0.0249, -0.0035}, {0.0455, -0.0554, -0.0137},
         {-0.0052, -0.0558, 0.0867}, {0.0372, -0.0710, 0.0610}, {-0.0301, -0.0249, 0.0960}, {-0.0002, -0.0972, 0.1573},
         {0.0175, -0.1617, -0.0355}, {0.0020, -0.0698, -0.0279}, {0.1435, -0.1515, 0.0008},
         {-0.1250, -0.1933, -0.0901}};

      zeroEGV();
      mpoleInit(calc::v0, false);
      dfieldEwald(udir, udirp);
      std::vector<std::array<double, 3>> fieldd, fieldp;
      fieldd.resize(n);
      fieldp.resize(n);
      darray::copyout(g::q0, n, &fieldd[0][0], udir);
      darray::copyout(g::q0, n, &fieldp[0][0], udirp);
      waitFor(g::q0);
      for (int i = 0; i < n; ++i) {
         for (int j = 0; j < 3; ++j) {
            REQUIRE(fieldd[i][j] == Approx(ref_dir_field_d[i][j]).margin(eps_f));
            REQUIRE(fieldp[i][j] == Approx(ref_dir_field_p[i][j]).margin(eps_f));
         }
      }
   }

   SECTION("ufield -- pme")
   {
      const double ref_ufield_d[][3] = {{0.2325, 1.7538, 0.4068}, {-0.0626, -0.7064, 0.1753},
         {-0.4041, -0.8192, -0.7420}, {-0.3633, -0.4585, -0.5383}, {-0.3776, -1.1801, -0.6148},
         {-0.3950, -0.4375, 0.1104}, {-0.5751, -0.2193, 0.5945}, {-0.2780, -0.4360, 0.2665}, {0.5978, -0.5015, -0.4640},
         {0.1909, -1.2184, 0.0282}, {-1.3396, -1.3853, -0.6934}, {-1.0286, -0.5390, 0.7101}, {-0.0696, 0.0328, -0.1916},
         {-1.0447, 0.0547, -0.1105}, {-1.7494, -1.6342, -1.6193}, {-0.7547, -1.2202, -0.9995},
         {-1.2594, 0.2901, -0.0968}, {-0.9071, -1.1185, 0.6608}, {-1.9288, -2.2222, -2.4206}, {0.0099, 0.3746, -1.6617},
         {0.7405, -1.4269, -1.0060}, {-1.4920, -0.8339, -1.4820}};
      const double ref_ufield_p[][3] = {{0.2087, 1.6504, 0.4081}, {-0.0634, -0.6471, 0.1744},
         {-0.3754, -0.6845, -0.5515}, {-0.3274, -0.3519, -0.3941}, {-0.3699, -1.0138, -0.4758},
         {-0.3455, -0.3806, 0.1828}, {-0.4967, -0.2097, 0.5375}, {-0.2137, -0.4332, 0.2962}, {0.5695, -0.4450, -0.4210},
         {0.1593, -1.1061, 0.0543}, {-1.2902, -1.2552, -0.5903}, {-0.9691, -0.4875, 0.6135}, {-0.0816, 0.0741, -0.1502},
         {-0.9895, 0.0322, -0.0849}, {-1.6790, -1.5228, -1.4575}, {-0.7283, -1.1390, -0.8858},
         {-1.1953, 0.2493, -0.0590}, {-0.8782, -1.0248, 0.6094}, {-1.8670, -2.1153, -2.2321},
         {-0.0178, 0.4119, -1.5394}, {0.7156, -1.3435, -0.9297}, {-1.4497, -0.8425, -1.3626}};

      zeroEGV();
      mpoleInit(calc::v0, false);
      std::vector<std::array<double, 3>> ud, up;
      ud.resize(n);
      up.resize(n);
      for (int i = 0; i < n; ++i) {
         for (int j = 0; j < 3; ++j) {
            ud[i][j] = 0.1 * (i + 1) + 0.03 * (j + 1);
            up[i][j] = 0.1 * (i + 1) - 0.03 * (j + 1);
         }
      }
      darray::copyin(g::q0, n, uind, &ud[0][0]);
      darray::copyin(g::q0, n, uinp, &up[0][0]);
      waitFor(g::q0);
      ufieldEwald(uind, uinp, udir, udirp);
      ud.resize(n);
      up.resize(n);
      darray::copyout(g::q0, n, &ud[0][0], udir);
      darray::copyout(g::q0, n, &up[0][0], udirp);
      waitFor(g::q0);

      for (int i = 0; i < n; ++i) {
         for (int j = 0; j < 3; ++j) {
            REQUIRE(ud[i][j] == Approx(ref_ufield_d[i][j]).margin(eps_f));
            REQUIRE(up[i][j] == Approx(ref_ufield_p[i][j]).margin(eps_f));
         }
      }
   }

   SECTION("default induce routine -- pme")
   {
      const double ref_ud_debye[][3] = {{0.0243, -0.0843, -0.0109}, {1.2605, -0.8169, 0.5414},
         {0.2264, -0.0679, 0.0079}, {0.0616, -0.0299, 0.0186}, {0.1019, -0.0929, 0.0913}, {0.5379, -0.5300, 0.1599},
         {0.1600, -0.1535, -0.0983}, {0.5290, -0.4208, -0.0111}, {0.2706, -0.0656, 0.1656}, {0.2417, -0.1246, -0.0508},
         {0.1208, -0.0629, -0.0252}, {0.0169, -0.0089, -0.0296}, {0.0500, -0.0125, -0.0516}, {0.0365, -0.0617, -0.0396},
         {-0.0210, -0.1503, 0.3150}, {0.1490, -0.1623, 0.1194}, {-0.0465, 0.0288, 0.1483}, {-0.0021, -0.1710, 0.4494},
         {0.2269, -0.6074, -0.0936}, {0.0143, -0.1149, -0.0139}, {0.3568, -0.1909, 0.0563},
         {-0.2176, -0.4643, -0.1812}};
      const double ref_up_debye[][3] = {{0.0241, -0.0841, -0.0110}, {1.2657, -0.8148, 0.5536},
         {0.2249, -0.0680, 0.0098}, {0.0612, -0.0303, 0.0190}, {0.1011, -0.0927, 0.0914}, {0.5373, -0.5290, 0.1605},
         {0.1596, -0.1531, -0.0977}, {0.5287, -0.4200, -0.0100}, {0.3153, -0.0830, 0.1977}, {0.2891, -0.1419, -0.0240},
         {0.0444, -0.0299, -0.0822}, {0.0657, -0.0302, 0.0390}, {0.1486, -0.0288, -0.0010}, {0.1037, -0.1203, 0.0086},
         {-0.0177, -0.1463, 0.3146}, {0.1494, -0.1604, 0.1192}, {-0.0421, 0.0306, 0.1474}, {-0.0008, -0.1700, 0.4511},
         {0.2223, -0.6048, -0.0914}, {0.0120, -0.1146, -0.0138}, {0.3551, -0.1904, 0.0576},
         {-0.2192, -0.4630, -0.1832}};

      zeroEGV();
      mpoleInit(calc::v0, false);
      induce(uind, uinp);
      std::vector<std::array<double, 3>> ud, up;
      ud.resize(n);
      up.resize(n);
      darray::copyout(g::q0, n, &ud[0][0], uind);
      darray::copyout(g::q0, n, &up[0][0], uinp);
      waitFor(g::q0);
      for (int i = 0; i < n; ++i) {
         for (int j = 0; j < 3; ++j) {
            REQUIRE(ud[i][j] * debye == Approx(ref_ud_debye[i][j]).margin(eps_f));
            REQUIRE(up[i][j] * debye == Approx(ref_up_debye[i][j]).margin(eps_f));
         }
      }
   }

   SECTION("epolar via dot product")
   {
      const double ref_eng = -36.5358;

      zeroEGV();
      epolar(calc::v0);
      COMPARE_ENERGY(ep, ref_eng, eps_f);
   }

   SECTION("various epolar versions -- pme")
   {
      const double eps_e = eps_f;
      const double ref_eng = -36.5358;
      const int ref_count = 222;
      const double eps_g = eps_f;
      const double ref_grad[][3] = {{6.2882, 20.1990, 5.8448}, {13.1894, -5.7171, 7.3435}, {-3.1597, 0.7245, 1.9344},
         {0.7798, 0.1383, -0.0485}, {1.1148, -1.4945, -2.3242}, {4.2564, -2.4422, 3.7057}, {0.8260, -0.1611, 1.3525},
         {-13.2119, 5.4978, -0.7025}, {-0.8940, 0.5915, -4.0001}, {0.3315, -1.6385, 1.3979}, {0.1629, 0.8812, -0.3597},
         {-0.1042, -0.2420, -0.0410}, {0.0932, -0.1812, 0.2300}, {-0.0959, -0.5823, -0.5773},
         {-0.5347, 1.1113, -0.3534}, {0.7530, -0.3986, -0.1977}, {-0.2048, 0.0231, 0.7399}, {2.1023, 1.2489, -6.2343},
         {0.8706, -6.6258, -1.9869}, {-1.9105, 1.0177, 0.1352}, {-2.8875, -1.0216, -1.0387},
         {-7.7650, -10.9286, -4.8197}};
      const double eps_v = 0.001;
      const double ref_v[][3] = {{46.554, 4.245, 14.287}, {4.245, 36.913, 9.399}, {14.287, 9.399, 33.336}};

      COMPARE_CODE_BLOCK2;
   }

   session.end();
}
