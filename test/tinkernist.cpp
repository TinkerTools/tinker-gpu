#include "md/integrator.h"
#include "md/misc.h"
#include "md/pq.h"
#include <tinker/detail/inform.hh>
#include <tinker/detail/output.hh>
#include <tinker/routines.h>

#include "test.h"
#include "testrt.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace tinker;

static const std::string nodyn = "nodyn\n";
static const std::string nocoord = "nocoord\n";

TEST_CASE("TinkerNIST-NODYN", "[ff][tinkerNIST][L4]")
{
   int mask = calc::xyz | calc::vel | calc::mass | calc::energy | calc::grad | calc::md | calc::virial;

   TestFile fx1(TINKER9_DIRSTR "/test/file/tinkernist/water30.xyz");
   TestFile fk1(TINKER9_DIRSTR "/test/file/tinkernist/water30.key", "", nodyn);
   TestFile fp1(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   const char* xn = "water30.xyz";
   static const std::string fn = "water30";
   fileExistsAndDelete(fn + ".arc");
   fileExistsAndDelete(fn + ".dyn");

   const char* argv[] = {"dummy", xn};
   int argc = 2;
   TestSession session(argc, argv);
   testMdInit(0.0, 0.0);

   rc_flag = mask;
   session.init();

   // NVE
   const double dt_ps = 0.001;
   const int nsteps = 1;
   int old = inform::iwrite;
   inform::iwrite = 1;
   VerletIntegrator vvi(ThermostatEnum::NONE, BarostatEnum::NONE);
   for (int istep = 1; istep <= nsteps; ++istep) {
      vvi.dynamic(istep, dt_ps);

      // mdstat
      bool save = (istep % inform::iwrite == 0);
      if (save || (istep % BOUNDS_EVERY_X_STEPS) == 0)
         bounds();
      if (save) {
         T_prec temp;
         kinetic(temp);
         mdsaveAsync(istep, dt_ps);
      }
      mdrest(istep);
   }
   mdsaveSynchronize();
   inform::iwrite = old;

   bool arcExists = fileExistsAndDelete(fn + ".arc");
   bool dynExists = fileExistsAndDelete(fn + ".dyn");
   REQUIRE(arcExists == true);
   REQUIRE(dynExists == false);

   session.end();
}

TEST_CASE("TinkerNIST-NOCOORD", "[ff][tinkerNIST][L4]")
{
   int mask = calc::xyz | calc::vel | calc::mass | calc::energy | calc::grad | calc::md | calc::virial;

   TestFile fx1(TINKER9_DIRSTR "/test/file/tinkernist/water30.xyz");
   TestFile fk1(TINKER9_DIRSTR "/test/file/tinkernist/water30.key", "", nocoord);
   TestFile fp1(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   const char* xn = "water30.xyz";
   static const std::string fn = "water30";
   fileExistsAndDelete(fn + ".arc");
   fileExistsAndDelete(fn + ".dyn");

   const char* argv[] = {"dummy", xn};
   int argc = 2;
   TestSession session(argc, argv);
   testMdInit(0.0, 0.0);

   rc_flag = mask;
   session.init();

   // NVE
   const double dt_ps = 0.001;
   const int nsteps = 1;
   int old = inform::iwrite;
   inform::iwrite = 1;
   VerletIntegrator vvi(ThermostatEnum::NONE, BarostatEnum::NONE);
   for (int istep = 1; istep <= nsteps; ++istep) {
      vvi.dynamic(istep, dt_ps);

      // mdstat
      bool save = (istep % inform::iwrite == 0);
      if (save || (istep % BOUNDS_EVERY_X_STEPS) == 0)
         bounds();
      if (save) {
         T_prec temp;
         kinetic(temp);
         mdsaveAsync(istep, dt_ps);
      }
      mdrest(istep);
   }
   mdsaveSynchronize();
   inform::iwrite = old;

   bool arcExists = fileExistsAndDelete(fn + ".arc");
   bool dynExists = fileExistsAndDelete(fn + ".dyn");
   REQUIRE(arcExists == false);
   REQUIRE(dynExists == true);

   session.end();
}

TEST_CASE("TinkerNIST-DCD", "[ff][tinkerNIST][L4]")
{
   int mask = calc::xyz | calc::vel | calc::mass | calc::energy | calc::grad | calc::md | calc::virial;

   TestFile fx1(TINKER9_DIRSTR "/test/file/tinkernist/water30.xyz");
   TestFile fd1(TINKER9_DIRSTR "/test/file/tinkernist/water30.dyn");
   static const std::string dcdkey = "save-ucharge\nsave-ustatic\nsave-uinduce\nsave-udirect\nsave-defield\nsave-"
                                     "tefield\nsave-velocity\ndcd-archive\n";
   TestFile fk1(TINKER9_DIRSTR "/test/file/tinkernist/water30.key", "", dcdkey);
   TestFile fp1(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   const char* xn = "water30.xyz";
   static const std::string fn = "water30";
   fileExistsAndDelete(fn + ".dcd");
   fileExistsAndDelete(fn + ".dcdv");
   fileExistsAndDelete(fn + ".dcduc");
   fileExistsAndDelete(fn + ".dcdus");
   fileExistsAndDelete(fn + ".dcdui");
   fileExistsAndDelete(fn + ".dcdud");
   fileExistsAndDelete(fn + ".dcdde");
   fileExistsAndDelete(fn + ".dcdte");

   const char* argv[] = {"dummy", xn};
   int argc = 2;
   TestSession session(argc, argv);
   testMdInit(0.0, 0.0);

   rc_flag = mask;
   session.init();

   // NVE
   const double dt_ps = 0.001;
   const int nsteps = 2;
   int old = inform::iwrite;
   inform::iwrite = 1;
   VerletIntegrator vvi(ThermostatEnum::NONE, BarostatEnum::NONE);
   for (int istep = 1; istep <= nsteps; ++istep) {
      vvi.dynamic(istep, dt_ps);

      // mdstat
      bool save = (istep % inform::iwrite == 0);
      if (save || (istep % BOUNDS_EVERY_X_STEPS) == 0)
         bounds();
      if (save) {
         T_prec temp;
         kinetic(temp);
         mdsaveAsync(istep, dt_ps);
      }
      mdrest(istep);
   }
   mdsaveSynchronize();
   inform::iwrite = old;

   bool dcdExists = fileExistsAndDelete(fn + ".dcd");
   bool dcdvExists = fileExistsAndDelete(fn + ".dcdv");
   bool dcducExists = fileExistsAndDelete(fn + ".dcduc");
   bool dcdusExists = fileExistsAndDelete(fn + ".dcdus");
   bool dcduiExists = fileExistsAndDelete(fn + ".dcdui");
   bool dcdudExists = fileExistsAndDelete(fn + ".dcdud");
   bool dcddeExists = fileExistsAndDelete(fn + ".dcdde");
   bool dcdteExists = fileExistsAndDelete(fn + ".dcdte");
   REQUIRE(dcdExists == true);
   REQUIRE(dcdvExists == true);
   REQUIRE(dcducExists == true);
   REQUIRE(dcdusExists == true);
   REQUIRE(dcduiExists == true);
   REQUIRE(dcdudExists == true);
   REQUIRE(dcddeExists == true);
   REQUIRE(dcdteExists == true);

   session.end();
}

TEST_CASE("TinkerNIST-SAVE1", "[ff][tinkerNIST][L4]")
{
   int mask = calc::xyz | calc::vel | calc::mass | calc::energy | calc::grad | calc::md | calc::virial;

   TestFile fx1(TINKER9_DIRSTR "/test/file/tinkernist/water30.xyz");
   TestFile fd1(TINKER9_DIRSTR "/test/file/tinkernist/water30.dyn");
   static const std::string
      savekey = "save-ucharge\nsave-ustatic\nsave-uinduce\nsave-udirect\nsave-defield\nsave-tefield\nsave-velocity\n";
   TestFile fk1(TINKER9_DIRSTR "/test/file/tinkernist/water30.key", "", savekey + nodyn);
   TestFile fp1(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   const char* xn = "water30.xyz";
   static const std::string fn = "water30";
   fileExistsAndDelete(fn + ".arc");
   fileExistsAndDelete(fn + ".vel");
   fileExistsAndDelete(fn + ".uchg");
   fileExistsAndDelete(fn + ".ustc");
   fileExistsAndDelete(fn + ".uind");
   fileExistsAndDelete(fn + ".udir");
   fileExistsAndDelete(fn + ".def");
   fileExistsAndDelete(fn + ".tef");

   auto arc_ref = readAmoebaCoordinateFile(TINKER9_DIRSTR "/test/ref/tinkernist.arc");
   auto vel_ref = readAmoebaCoordinateFile(TINKER9_DIRSTR "/test/ref/tinkernist.vel");
   auto uchg_ref = readAmoebaCoordinateFile(TINKER9_DIRSTR "/test/ref/tinkernist.uchg");
   auto ustc_ref = readAmoebaCoordinateFile(TINKER9_DIRSTR "/test/ref/tinkernist.ustc");
   auto uind_ref = readAmoebaCoordinateFile(TINKER9_DIRSTR "/test/ref/tinkernist.uind");
   auto udir_ref = readAmoebaCoordinateFile(TINKER9_DIRSTR "/test/ref/tinkernist.udir");
   auto def_ref = readAmoebaCoordinateFile(TINKER9_DIRSTR "/test/ref/tinkernist.def");
   auto tef_ref = readAmoebaCoordinateFile(TINKER9_DIRSTR "/test/ref/tinkernist.tef");
   const double eps_arc = 0.001;
   const double eps_vel = 0.002;
   const double eps_uchg = 0.001;
   const double eps_ustc = 0.001;
   const double eps_uind = 0.001;
   const double eps_udir = 0.001;
   const double eps_def = 0.001;
   const double eps_tef = 0.001;

   const char* argv[] = {"dummy", xn};
   int argc = 2;
   TestSession session(argc, argv);
   testMdInit(0.0, 0.0);

   rc_flag = mask;
   session.init();

   // NVE
   const double dt_ps = 0.001;
   const int nsteps = 2;
   int old = inform::iwrite;
   inform::iwrite = 1;
   VerletIntegrator vvi(ThermostatEnum::NONE, BarostatEnum::NONE);
   for (int istep = 1; istep <= nsteps; ++istep) {
      vvi.dynamic(istep, dt_ps);

      // mdstat
      bool save = (istep % inform::iwrite == 0);
      if (save || (istep % BOUNDS_EVERY_X_STEPS) == 0)
         bounds();
      if (save) {
         T_prec temp;
         kinetic(temp);
         mdsaveAsync(istep, dt_ps);
      }
      mdrest(istep);
   }
   mdsaveSynchronize();
   inform::iwrite = old;

   auto arc_tst = readAmoebaCoordinateFile(fn + ".arc");
   auto vel_tst = readAmoebaCoordinateFile(fn + ".vel");
   auto uchg_tst = readAmoebaCoordinateFile(fn + ".uchg");
   auto ustc_tst = readAmoebaCoordinateFile(fn + ".ustc");
   auto uind_tst = readAmoebaCoordinateFile(fn + ".uind");
   auto udir_tst = readAmoebaCoordinateFile(fn + ".udir");
   auto def_tst = readAmoebaCoordinateFile(fn + ".def");
   auto tef_tst = readAmoebaCoordinateFile(fn + ".tef");

   for (int istep = 0; istep < nsteps; ++istep) {
      /// arc
      auto compare_arc = [&](int i) {
         COMPARE_REALS(arc_tst[istep][i].x, arc_ref[istep][i].x, eps_arc);
         COMPARE_REALS(arc_tst[istep][i].y, arc_ref[istep][i].y, eps_arc);
         COMPARE_REALS(arc_tst[istep][i].z, arc_ref[istep][i].z, eps_arc);
      };
      /// vel
      auto compare_vel = [&](int i) {
         COMPARE_REALS(vel_tst[istep][i].x, vel_ref[istep][i].x, eps_vel);
         COMPARE_REALS(vel_tst[istep][i].y, vel_ref[istep][i].y, eps_vel);
         COMPARE_REALS(vel_tst[istep][i].z, vel_ref[istep][i].z, eps_vel);
      };
      /// uchg
      auto compare_uchg = [&](int i) {
         COMPARE_REALS(uchg_tst[istep][i].x, uchg_ref[istep][i].x, eps_uchg);
         COMPARE_REALS(uchg_tst[istep][i].y, uchg_ref[istep][i].y, eps_uchg);
         COMPARE_REALS(uchg_tst[istep][i].z, uchg_ref[istep][i].z, eps_uchg);
      };
      /// ustc
      auto compare_ustc = [&](int i) {
         COMPARE_REALS(ustc_tst[istep][i].x, ustc_ref[istep][i].x, eps_ustc);
         COMPARE_REALS(ustc_tst[istep][i].y, ustc_ref[istep][i].y, eps_ustc);
         COMPARE_REALS(ustc_tst[istep][i].z, ustc_ref[istep][i].z, eps_ustc);
      };
      /// uind
      auto compare_uind = [&](int i) {
         COMPARE_REALS(uind_tst[istep][i].x, uind_ref[istep][i].x, eps_uind);
         COMPARE_REALS(uind_tst[istep][i].y, uind_ref[istep][i].y, eps_uind);
         COMPARE_REALS(uind_tst[istep][i].z, uind_ref[istep][i].z, eps_uind);
      };
      /// udir
      auto compare_udir = [&](int i) {
         COMPARE_REALS(udir_tst[istep][i].x, udir_ref[istep][i].x, eps_udir);
         COMPARE_REALS(udir_tst[istep][i].y, udir_ref[istep][i].y, eps_udir);
         COMPARE_REALS(udir_tst[istep][i].z, udir_ref[istep][i].z, eps_udir);
      };
      /// def
      auto compare_def = [&](int i) {
         COMPARE_REALS(def_tst[istep][i].x, def_ref[istep][i].x, eps_def);
         COMPARE_REALS(def_tst[istep][i].y, def_ref[istep][i].y, eps_def);
         COMPARE_REALS(def_tst[istep][i].z, def_ref[istep][i].z, eps_def);
      };
      /// tef
      auto compare_tef = [&](int i) {
         COMPARE_REALS(tef_tst[istep][i].x, tef_ref[istep][i].x, eps_tef);
         COMPARE_REALS(tef_tst[istep][i].y, tef_ref[istep][i].y, eps_tef);
         COMPARE_REALS(tef_tst[istep][i].z, tef_ref[istep][i].z, eps_tef);
      };
      // test the first j and last j atoms
      int j = 2;
      for (int i = 0; i < j; ++i) {
         compare_arc(i);
         compare_vel(i);
         compare_uchg(i);
         compare_ustc(i);
         compare_uind(i);
         compare_udir(i);
         compare_def(i);
         compare_tef(i);
      }
      for (int i = n - j; i < n; ++i) {
         compare_arc(i);
         compare_vel(i);
         compare_uchg(i);
         compare_ustc(i);
         compare_uind(i);
         compare_udir(i);
         compare_def(i);
         compare_tef(i);
      }
   }

   bool arcExists = fileExistsAndDelete(fn + ".arc");
   bool velExists = fileExistsAndDelete(fn + ".vel");
   bool uchgExists = fileExistsAndDelete(fn + ".uchg");
   bool ustcExists = fileExistsAndDelete(fn + ".ustc");
   bool uindExists = fileExistsAndDelete(fn + ".uind");
   bool udirExists = fileExistsAndDelete(fn + ".udir");
   bool defExists = fileExistsAndDelete(fn + ".def");
   bool tefExists = fileExistsAndDelete(fn + ".tef");
   REQUIRE(arcExists == true);
   REQUIRE(velExists == true);
   REQUIRE(uchgExists == true);
   REQUIRE(ustcExists == true);
   REQUIRE(uindExists == true);
   REQUIRE(udirExists == true);
   REQUIRE(defExists == true);
   REQUIRE(tefExists == true);

   session.end();
}

TEST_CASE("TinkerNIST-SAVE2", "[ff][tinkerNIST][L4]")
{
   int mask = calc::xyz | calc::vel | calc::mass | calc::energy | calc::grad | calc::md | calc::virial;

   TestFile fx1(TINKER9_DIRSTR "/test/file/tinkernist/water30_2.xyz");
   TestFile fd1(TINKER9_DIRSTR "/test/file/tinkernist/water30_2.dyn");
   static const std::string
      savekey = "save-ucharge\nsave-ustatic\nsave-uinduce\nsave-udirect\nsave-defield\nsave-tefield\nsave-velocity\n";
   TestFile fk1(TINKER9_DIRSTR "/test/file/tinkernist/water30_2.key", "", savekey + nodyn);
   TestFile fp1(TINKER9_DIRSTR "/test/file/commit_aad9340c/water21.prm");
   const char* xn = "water30_2.xyz";
   static const std::string fn = "water30_2";
   fileExistsAndDelete(fn + ".arc");
   fileExistsAndDelete(fn + ".vel");
   fileExistsAndDelete(fn + ".uchg");
   fileExistsAndDelete(fn + ".ustc");
   fileExistsAndDelete(fn + ".uind");
   fileExistsAndDelete(fn + ".udir");
   fileExistsAndDelete(fn + ".def");
   fileExistsAndDelete(fn + ".tef");

   auto arc_ref = readAmoebaCoordinateFile(TINKER9_DIRSTR "/test/ref/tinkernist_2.arc");
   auto vel_ref = readAmoebaCoordinateFile(TINKER9_DIRSTR "/test/ref/tinkernist_2.vel");
   auto uchg_ref = readAmoebaCoordinateFile(TINKER9_DIRSTR "/test/ref/tinkernist_2.uchg");
   auto ustc_ref = readAmoebaCoordinateFile(TINKER9_DIRSTR "/test/ref/tinkernist_2.ustc");
   auto uind_ref = readAmoebaCoordinateFile(TINKER9_DIRSTR "/test/ref/tinkernist_2.uind");
   auto udir_ref = readAmoebaCoordinateFile(TINKER9_DIRSTR "/test/ref/tinkernist_2.udir");
   auto def_ref = readAmoebaCoordinateFile(TINKER9_DIRSTR "/test/ref/tinkernist_2.def");
   auto tef_ref = readAmoebaCoordinateFile(TINKER9_DIRSTR "/test/ref/tinkernist_2.tef");
   const double eps_arc = 0.001;
   const double eps_vel = 0.002;
   const double eps_uchg = 0.001;
   const double eps_ustc = 0.001;
   const double eps_uind = 0.001;
   const double eps_udir = 0.001;
   const double eps_def = 0.001;
   const double eps_tef = 0.001;

   const char* argv[] = {"dummy", xn};
   int argc = 2;
   TestSession session(argc, argv);
   testMdInit(0.0, 0.0);

   rc_flag = mask;
   session.init();

   // NVE
   const double dt_ps = 0.001;
   const int nsteps = 2;
   int old = inform::iwrite;
   inform::iwrite = 1;
   VerletIntegrator vvi(ThermostatEnum::NONE, BarostatEnum::NONE);
   for (int istep = 1; istep <= nsteps; ++istep) {
      vvi.dynamic(istep, dt_ps);

      // mdstat
      bool save = (istep % inform::iwrite == 0);
      if (save || (istep % BOUNDS_EVERY_X_STEPS) == 0)
         bounds();
      if (save) {
         T_prec temp;
         kinetic(temp);
         mdsaveAsync(istep, dt_ps);
      }
      mdrest(istep);
   }
   mdsaveSynchronize();
   inform::iwrite = old;

   auto arc_tst = readAmoebaCoordinateFile(fn + ".arc");
   auto vel_tst = readAmoebaCoordinateFile(fn + ".vel");
   auto uchg_tst = readAmoebaCoordinateFile(fn + ".uchg");
   auto ustc_tst = readAmoebaCoordinateFile(fn + ".ustc");
   auto uind_tst = readAmoebaCoordinateFile(fn + ".uind");
   auto udir_tst = readAmoebaCoordinateFile(fn + ".udir");
   auto def_tst = readAmoebaCoordinateFile(fn + ".def");
   auto tef_tst = readAmoebaCoordinateFile(fn + ".tef");

   for (int istep = 0; istep < nsteps; ++istep) {
      /// arc
      auto compare_arc = [&](int i) {
         COMPARE_REALS(arc_tst[istep][i].x, arc_ref[istep][i].x, eps_arc);
         COMPARE_REALS(arc_tst[istep][i].y, arc_ref[istep][i].y, eps_arc);
         COMPARE_REALS(arc_tst[istep][i].z, arc_ref[istep][i].z, eps_arc);
      };
      /// vel
      auto compare_vel = [&](int i) {
         COMPARE_REALS(vel_tst[istep][i].x, vel_ref[istep][i].x, eps_vel);
         COMPARE_REALS(vel_tst[istep][i].y, vel_ref[istep][i].y, eps_vel);
         COMPARE_REALS(vel_tst[istep][i].z, vel_ref[istep][i].z, eps_vel);
      };
      /// uchg
      auto compare_uchg = [&](int i) {
         COMPARE_REALS(uchg_tst[istep][i].x, uchg_ref[istep][i].x, eps_uchg);
         COMPARE_REALS(uchg_tst[istep][i].y, uchg_ref[istep][i].y, eps_uchg);
         COMPARE_REALS(uchg_tst[istep][i].z, uchg_ref[istep][i].z, eps_uchg);
      };
      /// ustc
      auto compare_ustc = [&](int i) {
         COMPARE_REALS(ustc_tst[istep][i].x, ustc_ref[istep][i].x, eps_ustc);
         COMPARE_REALS(ustc_tst[istep][i].y, ustc_ref[istep][i].y, eps_ustc);
         COMPARE_REALS(ustc_tst[istep][i].z, ustc_ref[istep][i].z, eps_ustc);
      };
      /// uind
      auto compare_uind = [&](int i) {
         COMPARE_REALS(uind_tst[istep][i].x, uind_ref[istep][i].x, eps_uind);
         COMPARE_REALS(uind_tst[istep][i].y, uind_ref[istep][i].y, eps_uind);
         COMPARE_REALS(uind_tst[istep][i].z, uind_ref[istep][i].z, eps_uind);
      };
      /// udir
      auto compare_udir = [&](int i) {
         COMPARE_REALS(udir_tst[istep][i].x, udir_ref[istep][i].x, eps_udir);
         COMPARE_REALS(udir_tst[istep][i].y, udir_ref[istep][i].y, eps_udir);
         COMPARE_REALS(udir_tst[istep][i].z, udir_ref[istep][i].z, eps_udir);
      };
      /// def
      auto compare_def = [&](int i) {
         COMPARE_REALS(def_tst[istep][i].x, def_ref[istep][i].x, eps_def);
         COMPARE_REALS(def_tst[istep][i].y, def_ref[istep][i].y, eps_def);
         COMPARE_REALS(def_tst[istep][i].z, def_ref[istep][i].z, eps_def);
      };
      /// tef
      auto compare_tef = [&](int i) {
         COMPARE_REALS(tef_tst[istep][i].x, tef_ref[istep][i].x, eps_tef);
         COMPARE_REALS(tef_tst[istep][i].y, tef_ref[istep][i].y, eps_tef);
         COMPARE_REALS(tef_tst[istep][i].z, tef_ref[istep][i].z, eps_tef);
      };
      // test the first j and last j atoms
      int j = 2;
      for (int i = 0; i < j; ++i) {
         compare_arc(i);
         compare_vel(i);
         compare_uchg(i);
         compare_ustc(i);
         compare_uind(i);
         compare_udir(i);
         compare_def(i);
         compare_tef(i);
      }
      for (int i = n - j; i < n; ++i) {
         compare_arc(i);
         compare_vel(i);
         compare_uchg(i);
         compare_ustc(i);
         compare_uind(i);
         compare_udir(i);
         compare_def(i);
         compare_tef(i);
      }
   }

   bool arcExists = fileExistsAndDelete(fn + ".arc");
   bool velExists = fileExistsAndDelete(fn + ".vel");
   bool uchgExists = fileExistsAndDelete(fn + ".uchg");
   bool ustcExists = fileExistsAndDelete(fn + ".ustc");
   bool uindExists = fileExistsAndDelete(fn + ".uind");
   bool udirExists = fileExistsAndDelete(fn + ".udir");
   bool defExists = fileExistsAndDelete(fn + ".def");
   bool tefExists = fileExistsAndDelete(fn + ".tef");
   REQUIRE(arcExists == true);
   REQUIRE(velExists == true);
   REQUIRE(uchgExists == true);
   REQUIRE(ustcExists == true);
   REQUIRE(uindExists == true);
   REQUIRE(udirExists == true);
   REQUIRE(defExists == true);
   REQUIRE(tefExists == true);

   session.end();
}

TEST_CASE("TinkerNIST-SAVE-ONLY", "[ff][tinkerNIST][L4]")
{
   int mask = calc::xyz | calc::vel | calc::mass | calc::energy | calc::grad | calc::md | calc::virial;

   TestFile fx1(TINKER9_DIRSTR "/test/file/tinkernist/water30.xyz");
   TestFile fd1(TINKER9_DIRSTR "/test/file/tinkernist/water30.dyn");
   static const std::string savekey = "save-only -4 "
                                      "102\nsave-ucharge\nsave-ustatic\nsave-uinduce\nsave-udirect\nsave-defield\nsave-"
                                      "tefield\nsave-velocity\n";
   TestFile fk1(TINKER9_DIRSTR "/test/file/tinkernist/water30.key", "", savekey + nodyn);
   TestFile fp1(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   const char* xn = "water30.xyz";
   static const std::string fn = "water30";
   fileExistsAndDelete(fn + ".arc");
   fileExistsAndDelete(fn + ".vel");
   fileExistsAndDelete(fn + ".uchg");
   fileExistsAndDelete(fn + ".ustc");
   fileExistsAndDelete(fn + ".uind");
   fileExistsAndDelete(fn + ".udir");
   fileExistsAndDelete(fn + ".def");
   fileExistsAndDelete(fn + ".tef");

   const char* argv[] = {"dummy", xn};
   int argc = 2;
   TestSession session(argc, argv);
   testMdInit(0.0, 0.0);

   rc_flag = mask;
   session.init();

   // NVE
   const double dt_ps = 0.001;
   const int nsteps = 2;
   int old = inform::iwrite;
   inform::iwrite = 1;
   VerletIntegrator vvi(ThermostatEnum::NONE, BarostatEnum::NONE);
   for (int istep = 1; istep <= nsteps; ++istep) {
      vvi.dynamic(istep, dt_ps);

      // mdstat
      bool save = (istep % inform::iwrite == 0);
      if (save || (istep % BOUNDS_EVERY_X_STEPS) == 0)
         bounds();
      if (save) {
         T_prec temp;
         kinetic(temp);
         mdsaveAsync(istep, dt_ps);
      }
      mdrest(istep);
   }
   mdsaveSynchronize();
   inform::iwrite = old;

   auto arc_tst = readAmoebaCoordinateFile(fn + ".arc");
   auto vel_tst = readAmoebaCoordinateFile(fn + ".vel");
   auto uchg_tst = readAmoebaCoordinateFile(fn + ".uchg");
   auto ustc_tst = readAmoebaCoordinateFile(fn + ".ustc");
   auto uind_tst = readAmoebaCoordinateFile(fn + ".uind");
   auto udir_tst = readAmoebaCoordinateFile(fn + ".udir");
   auto def_tst = readAmoebaCoordinateFile(fn + ".def");
   auto tef_tst = readAmoebaCoordinateFile(fn + ".tef");

   for (int istep = 0; istep < nsteps; ++istep) {
      REQUIRE(arc_tst[0].size() == 99);
      REQUIRE(vel_tst[0].size() == 99);
      REQUIRE(uchg_tst[0].size() == 99);
      REQUIRE(ustc_tst[0].size() == 99);
      REQUIRE(uind_tst[0].size() == 99);
      REQUIRE(udir_tst[0].size() == 99);
      REQUIRE(def_tst[0].size() == 99);
      REQUIRE(tef_tst[0].size() == 99);
   }

   bool arcExists = fileExistsAndDelete(fn + ".arc");
   bool velExists = fileExistsAndDelete(fn + ".vel");
   bool uchgExists = fileExistsAndDelete(fn + ".uchg");
   bool ustcExists = fileExistsAndDelete(fn + ".ustc");
   bool uindExists = fileExistsAndDelete(fn + ".uind");
   bool udirExists = fileExistsAndDelete(fn + ".udir");
   bool defExists = fileExistsAndDelete(fn + ".def");
   bool tefExists = fileExistsAndDelete(fn + ".tef");
   REQUIRE(arcExists == true);
   REQUIRE(velExists == true);
   REQUIRE(uchgExists == true);
   REQUIRE(ustcExists == true);
   REQUIRE(uindExists == true);
   REQUIRE(udirExists == true);
   REQUIRE(defExists == true);
   REQUIRE(tefExists == true);

   session.end();
}

std::vector<std::array<double, 3>> read_logfile_1(const std::string& filename, const std::string& label)
{
   std::vector<std::array<double, 3>> vectors;
   std::ifstream file(filename);
   std::string line;
   while (std::getline(file, line)) {
      if (line.find(label) != std::string::npos) {
         std::istringstream iss(line);
         std::string tmp;
         double x, y, z;
         iss >> tmp >> tmp >> tmp >> x >> y >> z;
         vectors.push_back({x, y, z});
      }
   }
   return vectors;
}

std::vector<std::array<double, 3>> read_logfile_2(const std::string& filename, const std::string& label)
{
   std::vector<std::array<double, 3>> vectors;
   std::ifstream file(filename);
   std::string line;
   while (std::getline(file, line)) {
      if (line.find(label) != std::string::npos) {
         // Skip the column header
         std::getline(file, line);
         for (int k = 0; k < 4; ++k) {
            std::getline(file, line);
            std::istringstream iss(line);
            int tmp;
            double x, y, z;
            iss >> tmp >> x >> y >> z;
            vectors.push_back({x, y, z});
         }
      }
   }
   return vectors;
}

TEST_CASE("TinkerNIST-SAVE-SYSTEM", "[ff][tinkerNIST][L4]")
{
   int mask = calc::xyz | calc::vel | calc::mass | calc::energy | calc::grad | calc::md | calc::virial;

   TestFile fx1(TINKER9_DIRSTR "/test/file/tinkernist/water30.xyz");
   TestFile fd1(TINKER9_DIRSTR "/test/file/tinkernist/water30.dyn");
   static const std::string savekey = "save-usystem\nsave-vsystem\n";
   TestFile fk1(TINKER9_DIRSTR "/test/file/tinkernist/water30.key", "", savekey + nocoord + nodyn);
   TestFile fp1(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   const char* xn = "water30.xyz";
   static const std::string fn = "water30";

   const double eps_u = 0.0001;
   const double eps_v = 0.01;

   const char* argv[] = {"dummy", xn};
   int argc = 2;
   TestSession session(argc, argv);
   testMdInit(0.0, 0.0);

   rc_flag = mask;
   session.init();

   int saved_stdout_fd = dup(fileno(stdout));
   if (saved_stdout_fd == -1) {
      throw std::runtime_error("Failed to duplicate stdout");
   }
   static const std::string outputfn = "output.log";
   FILE* out = freopen(outputfn.c_str(), "w", stdout);
   if (!out) {
      close(saved_stdout_fd);
      throw std::runtime_error("Failed to redirect stdout to " + outputfn);
   }

   // NVE
   const double dt_ps = 0.001;
   const int nsteps = 2;
   int old = inform::iwrite;
   inform::iwrite = 1;
   VerletIntegrator vvi(ThermostatEnum::NONE, BarostatEnum::NONE);
   for (int istep = 1; istep <= nsteps; ++istep) {
      vvi.dynamic(istep, dt_ps);

      // mdstat
      bool save = (istep % inform::iwrite == 0);
      if (save || (istep % BOUNDS_EVERY_X_STEPS) == 0)
         bounds();
      if (save) {
         T_prec temp;
         kinetic(temp);
         mdsaveAsync(istep, dt_ps);
      }
      mdrest(istep);
   }
   mdsaveSynchronize();
   inform::iwrite = old;

   session.end();

   // run after testEnd(); to flush fortran buffer
   fflush(stdout);
   dup2(saved_stdout_fd, fileno(stdout));
   close(saved_stdout_fd);

   std::vector<std::array<double, 3>> uchg_ref;
   std::vector<std::array<double, 3>> ustc_ref;
   std::vector<std::array<double, 3>> uind_ref;
   std::vector<std::array<double, 3>> auchg_ref;
   std::vector<std::array<double, 3>> austc_ref;
   std::vector<std::array<double, 3>> auind_ref;
   std::vector<std::array<double, 3>> avelo_ref;
   uchg_ref.push_back({6.892475, -27.773106, 75.057947});
   uchg_ref.push_back({6.828710, -27.794156, 74.921140});
   ustc_ref.push_back({-7.366151, -7.871259, 6.450477});
   ustc_ref.push_back({-7.348345, -7.888320, 6.419733});
   uind_ref.push_back({-26.750077, -16.240223, 4.791842});
   uind_ref.push_back({-26.853272, -16.318897, 4.647218});
   auchg_ref.push_back({303.700915, 230.038177, 292.209093});
   auchg_ref.push_back({-331.939830, -259.883316, -267.692897});
   auchg_ref.push_back({203.333734, 139.690857, 202.363497});
   auchg_ref.push_back({-168.202344, -137.618824, -151.821745});
   auchg_ref.push_back({303.710023, 230.037016, 292.181472});
   auchg_ref.push_back({-331.966745, -259.925779, -267.829672});
   auchg_ref.push_back({203.312440, 139.706757, 202.374761});
   auchg_ref.push_back({-168.227007, -137.612151, -151.805421});
   austc_ref.push_back({-6.783190, -7.362755, 6.004682});
   austc_ref.push_back({-0.582961, -0.508504, 0.445795});
   austc_ref.push_back({0.000000, 0.000000, 0.000000});
   austc_ref.push_back({0.000000, 0.000000, 0.000000});
   austc_ref.push_back({-6.766150, -7.383471, 5.971223});
   austc_ref.push_back({-0.582195, -0.504849, 0.448510});
   austc_ref.push_back({0.000000, 0.000000, 0.000000});
   austc_ref.push_back({0.000000, 0.000000, 0.000000});
   auind_ref.push_back({-13.632139, -10.872713, 4.357485});
   auind_ref.push_back({-11.934267, -7.997760, 2.412255});
   auind_ref.push_back({0.049231, -0.011184, -0.006057});
   auind_ref.push_back({-1.232902, 2.641434, -1.971841});
   auind_ref.push_back({-13.671233, -10.894615, 4.230468});
   auind_ref.push_back({-11.979505, -8.038469, 2.344462});
   auind_ref.push_back({0.048886, -0.010730, -0.005660});
   auind_ref.push_back({-1.251420, 2.624918, -1.922052});
   avelo_ref.push_back({-0.257010, 3.817302, 13.491337});
   avelo_ref.push_back({-9.966097, -29.152519, -93.702846});
   avelo_ref.push_back({-4.357733, 3.195632, 2.387899});
   avelo_ref.push_back({5.174273, -1.272753, -3.401010});
   avelo_ref.push_back({-0.350790, 3.871726, 14.207257});
   avelo_ref.push_back({-4.337156, -28.648493, -104.587164});
   avelo_ref.push_back({-4.469439, 3.447535, 2.322974});
   avelo_ref.push_back({5.128989, -1.474994, -3.372521});

   auto uchg_tst = read_logfile_1(outputfn, " System Charge Dipole");
   auto ustc_tst = read_logfile_1(outputfn, " System Static Dipole");
   auto uind_tst = read_logfile_1(outputfn, " System Induced Dipole");
   auto auchg_tst = read_logfile_2(outputfn, " Charge Dipole by Atom Type:");
   auto austc_tst = read_logfile_2(outputfn, " Static Dipole by Atom Type:");
   auto auind_tst = read_logfile_2(outputfn, " Induced Dipole by Atom Type:");
   auto avelo_tst = read_logfile_2(outputfn, " Velocity by Atom Type:");

   fileExistsAndDelete(outputfn);

   for (int istep = 0; istep < nsteps; ++istep) {
      for (int i = 0; i < 3; ++i) {
         COMPARE_REALS(uchg_ref[istep][i], uchg_tst[istep][i], eps_u);
         COMPARE_REALS(ustc_ref[istep][i], ustc_tst[istep][i], eps_u);
         COMPARE_REALS(uind_ref[istep][i], uind_tst[istep][i], eps_u);
      }
   }

   for (int istep = 0; istep < nsteps * 4; ++istep) {
      for (int i = 0; i < 3; ++i) {
         COMPARE_REALS(auchg_ref[istep][i], auchg_tst[istep][i], eps_u);
         COMPARE_REALS(austc_ref[istep][i], austc_tst[istep][i], eps_u);
         COMPARE_REALS(auind_ref[istep][i], auind_tst[istep][i], eps_u);
         COMPARE_REALS(avelo_ref[istep][i], avelo_tst[istep][i], eps_v);
      }
   }
}

TEST_CASE("TinkerNIST-EXC-MOMENT", "[ff][tinkerNIST][L4]")
{
   int mask = calc::xyz | calc::vel | calc::mass | calc::energy | calc::grad | calc::md | calc::virial;

   TestFile fx1(TINKER9_DIRSTR "/test/file/tinkernist/water30.xyz");
   TestFile fd1(TINKER9_DIRSTR "/test/file/tinkernist/water30.dyn");
   static const std::string savekey = "exc-moment -2677 2684\nsave-usystem\n";
   TestFile fk1(TINKER9_DIRSTR "/test/file/tinkernist/water30.key", "", savekey + nocoord + nodyn);
   TestFile fp1(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   const char* xn = "water30.xyz";
   static const std::string fn = "water30";

   const double eps_u = 0.0001;

   const char* argv[] = {"dummy", xn};
   int argc = 2;
   TestSession session(argc, argv);
   testMdInit(0.0, 0.0);

   rc_flag = mask;
   session.init();

   int saved_stdout_fd = dup(fileno(stdout));
   if (saved_stdout_fd == -1) {
      throw std::runtime_error("Failed to duplicate stdout");
   }
   static const std::string outputfn = "output.log";
   FILE* out = freopen(outputfn.c_str(), "w", stdout);
   if (!out) {
      close(saved_stdout_fd);
      throw std::runtime_error("Failed to redirect stdout to " + outputfn);
   }

   // NVE
   const double dt_ps = 0.001;
   const int nsteps = 2;
   int old = inform::iwrite;
   inform::iwrite = 1;
   VerletIntegrator vvi(ThermostatEnum::NONE, BarostatEnum::NONE);
   for (int istep = 1; istep <= nsteps; ++istep) {
      vvi.dynamic(istep, dt_ps);

      // mdstat
      bool save = (istep % inform::iwrite == 0);
      if (save || (istep % BOUNDS_EVERY_X_STEPS) == 0)
         bounds();
      if (save) {
         T_prec temp;
         kinetic(temp);
         mdsaveAsync(istep, dt_ps);
      }
      mdrest(istep);
   }
   mdsaveSynchronize();
   inform::iwrite = old;

   session.end();

   // run after testEnd(); to flush fortran buffer
   fflush(stdout);
   dup2(saved_stdout_fd, fileno(stdout));
   close(saved_stdout_fd);

   std::vector<std::array<double, 3>> uchg_ref;
   std::vector<std::array<double, 3>> ustc_ref;
   std::vector<std::array<double, 3>> uind_ref;
   uchg_ref.push_back({-28.238915, -29.845139, 24.516196});
   uchg_ref.push_back({-28.256722, -29.888763, 24.351800});
   ustc_ref.push_back({-7.366151, -7.871259, 6.450477});
   ustc_ref.push_back({-7.348345, -7.888320, 6.419733});
   uind_ref.push_back({-25.566406, -18.870473, 6.769740});
   uind_ref.push_back({-25.650738, -18.933084, 6.574930});

   auto uchg_tst = read_logfile_1(outputfn, " System Charge Dipole");
   auto ustc_tst = read_logfile_1(outputfn, " System Static Dipole");
   auto uind_tst = read_logfile_1(outputfn, " System Induced Dipole");

   fileExistsAndDelete(outputfn);

   for (int istep = 0; istep < nsteps; ++istep) {
      for (int i = 0; i < 3; ++i) {
         COMPARE_REALS(uchg_ref[istep][i], uchg_tst[istep][i], eps_u);
         COMPARE_REALS(ustc_ref[istep][i], ustc_tst[istep][i], eps_u);
         COMPARE_REALS(uind_ref[istep][i], uind_tst[istep][i], eps_u);
      }
   }
}

// A run stopped by an end file writes the frame of that step and ends
// normally. Fortran mdsave ends the program once it finds the file, so the
// dynamic program runs apart from this one (test_thermint.f:test_thermint_stop).
TEST_CASE("TinkerNIST-END-FILE", "[ff][tinkerNIST][L5]")
{
   const std::string files = TINKER9_DIRSTR "/test/file/";
   TestFile fx(files + "mutate/water2.xyz", "endstop.xyz");
   TestFile fp(files + "commit_6bd0b6fd/water03.prm");
   TestFile fk("", "endstop.key",
      "parameters water03\na-axis 18.643\nvdw-cutoff 7.0\newald\newald-cutoff 7.0\nintegrator verlet\nrandomseed 1\n");
   TestFile fe("", "endstop.end", "\n");
   TestRemoveFileOnExit farc("endstop.arc"), fdyn("endstop.dyn"), flog("endstop.log");

   // 20 steps of 1 fs, saved every 10
   const std::string cmd =
      std::string(TINKER9_BINDIRSTR) + "/tinker9 dynamic endstop.xyz 20 1.0 0.01 2 300 > endstop.log 2>&1";
   const int rc = std::system(cmd.c_str());
   REQUIRE(WIFEXITED(rc));
   REQUIRE(WEXITSTATUS(rc) == 0);

   std::ifstream log("endstop.log");
   std::string text((std::istreambuf_iterator<char>(log)), std::istreambuf_iterator<char>());
   REQUIRE(text.find("due to User Request") != std::string::npos);

   // the first frame alone: the title, the box and 30 atoms
   std::ifstream arc("endstop.arc");
   int nline = 0;
   for (std::string line; std::getline(arc, line);)
      ++nline;
   REQUIRE(nline == 32);
}

// A second OST run continues the bias history and the trajectory of the first
// in place, and runs whose stored settings differ from the history or that
// have no thermostat are refused and leave the history as it was. The history
// stores the lambda particle temperature, and metadynamics refuses Monte Carlo
// lambda moves away from the bath temperature. A run that does not end on a
// save step writes its restart file at its last step, as the history is. The
// refusals end the program, so it runs apart from this one
// (test_eost.f:eostrstrun). Lambda dynamics needs the CUDA platform
// (dlmdaData2).
#if TINKER_GPULANG_CUDA
TEST_CASE("TinkerNIST-LMDA-RESTART", "[ff][tinkerNIST][L5]")
{
   const std::string files = TINKER9_DIRSTR "/test/file/";
   TestFile fx(files + "mutate/water2.xyz", "lmdarst.xyz");
   TestFile fp(files + "commit_6bd0b6fd/water03.prm");
   const std::string keytext =
      "parameters water03\na-axis 18.643\nvdw-cutoff 7.0\newald\newald-cutoff 7.0\npolarization MUTUAL\n"
      "polar-eps 0.00001\nvdw-annihilate\nvdw-softcore 0.2 5.0\nvalenceterm none\nligand -1 6\n"
      "vdw-lmda-map exp\nvdw-lmda-exp 1\nele-lambda 0.0\npol-lambda 0.0\nlambda 0.5\n"
      "lambda-sample held\nlambda-interval 10\nintegrator verlet\nrandomseed 1\n";
   TestFile fk("", "lmdarst.key", keytext + "lambda-mode ost\n");
   TestFile fx2(files + "mutate/water2.xyz", "lmdamc.xyz");
   TestFile fk2("", "lmdamc.key",
      keytext + "lambda-mode meta\nlambda-propagate mc\nlambda-mc-trial 1\nlambda-temperature 600\n");
   TestRemoveFileOnExit farc("lmdarst.arc"), fdyn("lmdarst.dyn"), fost("lmdarst.ost"), fost2("lmdarst.ost_2"),
      flog("lmdarst.log"), fmeta("lmdamc.meta"), fdyn2("lmdamc.dyn"), farc2("lmdamc.arc");

   // runs of 1 fs steps, saved every 10, at the given step count and temperature
   auto run = [](const char* args, const char* base = "lmdarst") {
      const std::string cmd = std::string(TINKER9_BINDIRSTR) + "/tinker9 dynamic " + base + ".xyz " + args +
         " > lmdarst.log 2>&1";
      const int rc = std::system(cmd.c_str());
      std::ifstream log("lmdarst.log");
      std::string text((std::istreambuf_iterator<char>(log)), std::istreambuf_iterator<char>());
      return std::make_pair(rc, text);
   };
   auto has = [](const std::string& text, const char* phrase) { return text.find(phrase) != std::string::npos; };
   auto historyStep = []() {
      std::ifstream f("lmdarst.ost");
      std::string line;
      for (int i = 0; i < 3; ++i)
         std::getline(f, line);
      return std::stoi(line);
   };
   // the values of the lambda state record of the history header
   auto lmdaState = []() {
      std::ifstream f("lmdarst.ost");
      std::string line;
      for (int i = 0; i < 7; ++i)
         std::getline(f, line);
      std::replace(line.begin(), line.end(), 'D', 'E');
      std::istringstream ss(line);
      std::vector<double> v;
      for (double x; ss >> x;)
         v.push_back(x);
      return v;
   };

   auto r1 = run("20 1.0 0.01 2 300");
   REQUIRE(WIFEXITED(r1.first));
   REQUIRE(WEXITSTATUS(r1.first) == 0);
   REQUIRE(has(r1.second, "Bias History Written To"));
   REQUIRE(historyStep() == 20);

   auto r2 = run("20 1.0 0.01 2 300");
   REQUIRE(WIFEXITED(r2.first));
   REQUIRE(WEXITSTATUS(r2.first) == 0);
   REQUIRE(has(r2.second, "Bias History Continued From"));
   REQUIRE(has(r2.second, "Restarting Molecular Dynamics"));
   REQUIRE(historyStep() == 40);
   std::ifstream ost2("lmdarst.ost_2");
   REQUIRE(not ost2.good());

   auto r3 = run("20 1.0 0.01 2 310");
   REQUIRE(has(r3.second, "Setting Differs from the Bias History"));
   auto r4 = run("20 1.0 0.01 1");
   REQUIRE(has(r4.second, "a Constant Temperature Ensemble"));
   REQUIRE(historyStep() == 40);

   // the history stores the lambda particle temperature, which follows the
   // bath without the keyword, and a run with a different one is refused
   auto state = lmdaState();
   REQUIRE(state.size() == 8);
   REQUIRE(state[7] == 300.0);
   std::ofstream("lmdarst.key", std::ios::app) << "lambda-temperature 600\n";
   auto r4b = run("20 1.0 0.01 2 300");
   std::ofstream("lmdarst.key") << keytext + "lambda-mode ost\n";
   REQUIRE(has(r4b.second, "Setting Differs from the Bias History"));
   REQUIRE(has(r4b.second, "LAMBDA-TEMPERATURE"));
   REQUIRE(historyStep() == 40);

   // metadynamics refuses Monte Carlo lambda moves away from the bath
   // temperature, before it opens a history
   auto rmc = run("20 1.0 0.01 2 300", "lmdamc");
   REQUIRE(has(rmc.second, "Monte Carlo Lambda Moves"));
   REQUIRE(not std::ifstream("lmdamc.meta").good());

   // a run shorter than the save interval saves nothing on the way, so the
   // restart file is written at its last step, along with the history
   fileExistsAndDelete("lmdarst.dyn");
   auto r5 = run("5 1.0 0.01 2 300");
   REQUIRE(WIFEXITED(r5.first));
   REQUIRE(WEXITSTATUS(r5.first) == 0);
   REQUIRE(std::ifstream("lmdarst.dyn").good());
   REQUIRE(historyStep() == 45);

   // the next run continues both, the history from its last full interval
   auto r6 = run("20 1.0 0.01 2 300");
   REQUIRE(WIFEXITED(r6.first));
   REQUIRE(WEXITSTATUS(r6.first) == 0);
   REQUIRE(has(r6.second, "Bias History Continued From"));
   REQUIRE(has(r6.second, "Restarting Molecular Dynamics"));
   REQUIRE(historyStep() == 60);
}
#endif
