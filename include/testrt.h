#pragma once
#include "ff/dlmda.h"
#include "ff/energy.h"
#include "ff/ost.h"
#include "ff/spatial.h"

#include "tinker9.h"

#include <tinker/detail/dlmda.hh>
#include <tinker/detail/ost.hh>

#include <array>
#include <string>
#include <vector>

namespace tinker {
/// \addtogroup test
/// \{

/// \brief Writes a file to disk in its constructor and removes the file in its destructor, unless the file is set to be kept.
class TestFile
{
private:
   std::string name;
   bool good;

public:
   TestFile(std::string src,       ///< Path to the source file.
                                   ///  If empty, \c extra will be written to  \c dst which must be a valid path for the new file.
            std::string dst = "",  ///< Path to the new file. If empty, the source file is copied to the current working directory.
            std::string extra = "" ///< Optional extra content.
   );                              ///< Copies file from source to destination with optional extra content appended to the new copy.
   ~TestFile();                    ///< Removes the file on disk on exit.
   void __keep();                  ///< Prevents the file from being deleted.
};

/// \brief Removes the file, and the later versions of it that Tinker numbers
/// from _2, in its destructor as necessary.
class TestRemoveFileOnExit
{
private:
   std::string m_name;

public:
   TestRemoveFileOnExit(std::string fileToDelete); ///< Filename.
   ~TestRemoveFileOnExit();                        ///< Removes the file in the destructor.
};

/// \brief Begins a test with testBeginWithArgs(), and ends it with end() or,
/// failing that, in its destructor. A failed REQUIRE throws past the end of the
/// case; without this the teardown is skipped, and the device state left
/// behind breaks the cases that run after it (zero energies, then a sticky
/// cudaErrorIllegalAddress, or the evdwData assert in a Debug build). Declare
/// it after the TestFile objects, so that the files outlive the teardown.
class TestSession
{
public:
   TestSession(int argc, const char** argv); ///< Calls testBeginWithArgs().
   ~TestSession();                           ///< Calls end() unless it has run.
   TestSession(const TestSession&) = delete;
   TestSession& operator=(const TestSession&) = delete;
   /// \brief Runs the session on the OpenACC kernels of a build that has them,
   /// whatever the key file or a GPU_PACKAGE environment variable names
   /// (platformData keeps a platform set before it), and init() requires that
   /// it did. Does nothing on a CUDA build. Call it before init().
   void useAccKernels();
   void init(); ///< Calls initialize().
   void end();  ///< Calls finish() after init(), then testEnd(); only the first call does anything.

private:
   bool m_init = false;
   bool m_ended = false;
   bool m_acc = false;
};

/// \brief Restores the lambda method flags, the interval convergence gate, the
/// bias fill reach, the samples the bias keeps, the OST mean force and bias
/// evaluation in tinker9 and in the Fortran setup, and the lambda particle
/// temperature, theta map, mass, friction and time step, which lmdaBiasOpen
/// copies from the Fortran setup, in its destructor, so that a failed check
/// cannot leave them set for the cases that run after it.
struct TestLmdaFlagGuard
{
   bool ost = use_ost, meta = use_meta, abf = use_abf, cv = use_lmdacv, mc = use_lmdamc,
        fill = use_lmdafill, hold = use_lmdahold, last = use_lmdalast;
   double fillr = lmdafillr, lkelvin = lmdakelvin;
   LmdaThMap thmap = lmdathmap;
   double thalpha = lmdathalpha, lmass = lmdamass, lfric = lmdafric, ldt = lmdadt;
   bool drop = use_lmdadrop;
   double dropf = lmdadropf;
   bool keep = use_lmdakeep;
   int keepn = lmdakeepn;
   int fdrop = dlmda::use_lmdadrop;
   double fdropf = dlmda::lmdadropf;
   int fkeep = dlmda::use_lmdakeep, fkeepn = dlmda::lmdakeepn;
   bool sampmean = ostsampmean, offset = ostoffset, interp = ostinterpol, fast = fastkernel;
   int fsampmean = ost::ostsampmean, foffset = ost::ostoffset, finterp = ost::ostinterpol;
   ~TestLmdaFlagGuard()
   {
      ostsampmean = sampmean;
      ostoffset = offset;
      ostinterpol = interp;
      fastkernel = fast;
      ost::ostsampmean = fsampmean;
      ost::ostoffset = foffset;
      ost::ostinterpol = finterp;
      use_ost = ost;
      use_meta = meta;
      use_abf = abf;
      use_lmdacv = cv;
      use_lmdamc = mc;
      use_lmdafill = fill;
      use_lmdahold = hold;
      use_lmdalast = last;
      lmdafillr = fillr;
      lmdakelvin = lkelvin;
      lmdathmap = thmap;
      lmdathalpha = thalpha;
      lmdamass = lmass;
      lmdafric = lfric;
      lmdadt = ldt;
      use_lmdadrop = drop;
      lmdadropf = dropf;
      use_lmdakeep = keep;
      lmdakeepn = keepn;
      dlmda::use_lmdadrop = fdrop;
      dlmda::lmdadropf = fdropf;
      dlmda::use_lmdakeep = fkeep;
      dlmda::lmdakeepn = fkeepn;
   }
};

/// \brief Sets the mean force of lambda bin \c i to \c f as one sample of data,
/// so the bin counts as sampled and the fill of the bias keeps its value.
inline void testSetLmdaBin(int i, double f)
{
   lmdafmean[i] = f;
   lmdafsum[i] = f;
   lmdafwt[i] = 1.0;
}

/// \brief Leaves lambda bin \c i without data, so the fill of the bias
/// replaces its mean force.
inline void testClearLmdaBin(int i)
{
   lmdafmean[i] = 0.0;
   lmdafsum[i] = 0.0;
   lmdafwt[i] = 0.0;
}

/// \brief The lambda-derivative sections of a reference file.
///
/// Filled from the \c "Analytical Lambda Derivatives", \c "Analytical 2nd Lambda
/// Derivatives", \c "Lambda Gradient Breakdown" (rows tagged \c Lambda), and
/// \c "Analytical dV/dL" blocks. Sections absent from the file stay zeroed, so a
/// reference without lambda data simply reads back as all zeros.
struct TestLmdaReference
{
   double dedl[4] = {};                      ///< dE/dL, dEV/dL, dEM/dL, dEP/dL.
   double d2edl2[4] = {};                    ///< d2E/dL2, d2EV/dL2, d2EM/dL2, d2EP/dL2.
   std::vector<std::array<double, 3>> lgrad; ///< Per-atom dF/dL, sized by the atom indices read.
   double dvdl[3][3] = {};                   ///< dV/dL tensor.
};

/// \brief Reads reference values from a text file.
class TestReference
{
private:
   class Impl;
   Impl* pimpl;

public:
   ~TestReference();
   TestReference(std::string pathToRefFile);
   int getCount() const;
   double getEnergy() const;
   const double (*getVirial() const)[3];        ///< \c Internal or \c Analytical \c Virial \c Tensor.
   const double (*getNumerVirial() const)[3];   ///< \c Numerical \c Virial \c Tensor.
   const double (*getGradient() const)[3];      ///< Per-atom rows tagged \c Anlyt.
   const double (*getNumerGradient() const)[3]; ///< Per-atom rows tagged \c Numer.
   int getGradientCount() const;                ///< Number of atoms read from the \c Anlyt rows.
   int getNumerGradientCount() const;           ///< Number of atoms read from the \c Numer rows.
   void getEnergyCountByName(std::string name, double& energy, int& count);
   /// \brief As getEnergyCountByName(), with zeros for a component the file
   /// does not list, as analyze leaves out a term with no interactions.
   void getEnergyCountOrZero(std::string name, double& energy, int& count);

   /// \brief The lambda-derivative blocks, all zero if the file has none.
   const TestLmdaReference& getLmda() const;
};

/// \brief Returns tolerance eps depending on the predefined floating-point precision.
double testGetEps(double epsSingle, ///< Larger eps value for lower floating-point precision.
                  double epsDouble  ///< Smaller eps value for higher floating-point precision.
);

/// \brief The RMS difference of two flat gradients over the RMS of the second.
double testGradientError(const std::vector<double>& g, const std::vector<double>& ref);

/// \brief As testGetEps(), but \c epsAccSingle in place of \c epsSingle when the
/// session runs the OpenACC kernels in mixed precision, whose Ewald exclusions
/// lose more to round-off. It reads the platform, so call it after init().
double testGetEpsAcc(double epsSingle, double epsAccSingle, double epsDouble);

/// \brief Initializes the test.
void testBeginWithArgs(int argc, const char** argv);

/// \brief Ends the test.
void testEnd();

/// \brief Switches the lambda derivative machinery, the lambda methods and the
/// relative mutation flag back off, in both the Fortran modules and tinker9, so
/// that a lambda fixture cannot leave them set for the cases that run after it.
void testResetLmdaFlags();

/// \brief Calls testResetLmdaFlags() in its destructor. Declared before the
/// TestSession of a case, it runs after the session ends, including when a
/// failed check unwinds the case.
struct TestLmdaFlagReset
{
   ~TestLmdaFlagReset()
   {
      testResetLmdaFlags();
   }
};

/// \brief Sends stdout to a file until destroyed.
class TestStdoutToFile
{
   int m_saved;

public:
   TestStdoutToFile(const std::string& file);
   ~TestStdoutToFile();
   TestStdoutToFile(const TestStdoutToFile&) = delete;
   TestStdoutToFile& operator=(const TestStdoutToFile&) = delete;
};

/// \brief Returns the file name part of a path.
std::string testBaseName(const std::string& path);

/// \brief Requires that without analysis every term adds into the shared lambda
/// derivative buffers rather than keep its own (LmdaBuffer).
void testRequireSharedLmdaBuffers();

/// Whether one kernel runs the multipoles and the polarization: that of AMOEBA, or that of HIPPO and AMOEBA+. A CUDA
/// session without analysis takes it, one with analysis runs the two terms apart, so a case runs in both to test both.
bool testElecFused();

/// Requires two vectors of the same length to agree element by element within
/// an absolute margin.
void testRequireNear(const std::vector<double>& a, const std::vector<double>& b, double eps);

/// \brief The trpcage fixture (amoebapro13) with key lines added to its key
/// file, run as testTrpcageArgv(); declare it before the TestSession.
struct TestTrpcage
{
   TestFile fx, fk, fp;
   TestTrpcage(const std::string& keys);
};

/// \brief The arguments of a run of the trpcage fixture.
const char** testTrpcageArgv();

/// \brief The energy, gradient and virial of every version without analysis.
struct TestVersions
{
   static constexpr int nv = 5;
   int vers[nv] = {calc::v0, calc::v1, calc::v4, calc::v5, calc::v6};
   energy_prec e[nv] = {};
   double dedl[nv] = {}; ///< The lambda derivative of the energy, if there is one.
   std::vector<double> g[nv];
   double v[nv][9] = {};
};

/// \brief Runs energy() in every version without analysis; \c rc_flag must
/// hold the energy, the gradient and the virial.
TestVersions testEvalVersions();

/// \brief The value of the test torsion-torsion grid function of a kind at
/// two angles in degrees (test_tbias.f:tbias_ttfn): kind 0 is zero, 1 is
/// f(x,y), 2 is f(-x,-y), 3 is the transpose f(y,x) and 4 is f(-y,-x).
double testTtFn(int kind, double xd, double yd);

/// \brief \c n grid angles from \c x0 in steps of \c dx degrees.
std::vector<double> testTtNodes(double x0 = -180, double dx = 30, int n = 13);

/// \brief 13 unevenly spaced grid angles from -180 to 180 degrees.
std::vector<double> testTtUnevenNodes();

/// \brief A keyword line followed by the grid of the test function of a kind
/// at the given angles, the first angle changing fastest; the default is the
/// 13 by 13 grid at 30 degree spacing of test_tbias.f:tbias_grid.
std::string testTtGrid(const std::string& head, int kind, const std::vector<double>& xs = testTtNodes(), const std::vector<double>& ys = testTtNodes());

/// \brief The energy, interleaved gradient and virial of a set of terms.
struct TestEgv
{
   double e = 0;
   std::vector<double> g;
   double v[9] = {};
};

/// \brief The Fortran reference of the torsion-torsion terms at the Fortran
/// coordinates, each chain from ttgrid.f:ttbitor: the TORTORS parameters if
/// \c tortors, and the TORTORS-BIAS grids if \c biases. Call it after init().
TestEgv testTtRef(bool tortors, bool biases);

/// \brief Requires every version of \c a, less that of \c b if given, to equal
/// the energy, gradient and virial of a reference.
void testRequireVersions(const TestVersions& a, const TestEgv& ref, const TestVersions* b = nullptr);

/// \brief Bitorsions of the trpcage fixture for the torsion-torsion tests: the
/// first whose chirality check (chkttor) flips the angles in one order of its
/// atoms, as a class line in that order, and one without a parameter.
struct TestTtProbe
{
   std::string cls, rcls; ///< the classes of the first, and reversed
   int nref;              ///< the bitorsions with those classes
   int atoms[5];          ///< the first in the order of \c cls, in which
                          ///< chkttor flips its angles
   int kind, rkind;       ///< the raw grid kinds equal to kind 1 on the class
                          ///< line in the order of \c cls and reversed
   int free[5];           ///< the atoms of a bitorsion without a parameter
                          ///< and other classes

   /// A keyword line on the classes, or reversed, and the 13 by 13 test grid.
   std::string clsGrid(const std::string& keyword, int kind, bool rev = false) const;
};

/// \brief The probe of the trpcage fixture, found once with only the
/// torsion-torsion term; it requires that chkttor flips with the order of the
/// atoms on every bitorsion of the classes (test_tbias.f:tbias_ttcls). The
/// first call runs its own session on the trpcage files, so call it before
/// creating a trpcage fixture or session.
const TestTtProbe& testTtProbe();

/// \brief The atoms of a bitorsion as the negative numbers of a keyword line,
/// reversed if \c rev.
std::string testTtAtoms(const int (&atoms)[5], bool rev = false);

/// \brief Runs the trpcage fixture with the key lines added, on the OpenACC
/// kernels if \c acc, requires every version to give the Fortran reference of
/// the chosen terms, and returns that reference.
TestEgv testTtTrpcage(const std::string& keys, bool tortors, bool biases, bool acc);

/// \brief The message of the refusal of atom group weights (groupData).
constexpr const char* testGroupWeightsRefusal = "Atom group weights";

/// \brief Requires that a fixture whose key, \c dir/name.key under test/file,
/// tinker9 refuses as it sets up, with \c xyz and \c prm under test/file and
/// the run flags \c flags, throws a message containing \c what, so that a
/// throw for another reason does not pass.
void testRefusedFixture(
   const char* dir, const char* name, const char* xyz, const char* prm, int flags, const char* what);

/// \brief Initializes MD in the test.
void testMdInit(double t = 0,  ///< Temperature in Kelvin.
                double atm = 0 ///< Atmosphere in atm.
);

/// \brief Determine whether file exists and deletes it.
bool fileExistsAndDelete(const std::string& fname);

struct AtomData
{
   int atom_type;
   double x, y, z;
};

/// \brief Reads AMOEBA file
std::vector<std::vector<AtomData>> readAmoebaCoordinateFile(const std::string& fname);

/// \brief The energy, virial and gradient of energy(calc::v1), with their main
/// lambda derivatives where the run takes them and zeros where it does not.
struct TestLmdaSnapshot
{
   double e, dedl, d2edl2;
   double vir[9], dvirdl[9];
   std::vector<double> g, dfdl;
};

/// \brief Runs energy(calc::v1) and records it.
TestLmdaSnapshot testLmdaSnapshot();

/// \brief Checks that two snapshots of one system agree: the energies and their
/// lambda derivatives to \c eps_e, the virials and theirs to \c eps_v, and the
/// largest difference of a gradient component or of its lambda derivative to
/// \c eps_g.
void testLmdaCompare(const TestLmdaSnapshot& a, const TestLmdaSnapshot& b, double eps_e, double eps_g, double eps_v);

/// \brief The blocks of a spatial list whose tiles image once (LOCAL_TILES in
/// ck3.py), with the block centers in \c akc.
int testCountLocal(const Spatial& st, std::vector<Spatial::Center>& akc);

/// \brief The blocks of a spatial list whose tiles image once.
int testCountLocal(const Spatial& st);

/// \}
}

/// \addtogroup test
/// \{

/// \def COMPARE_INTS
/// \brief Compares two integers.
///
/// \def COMPARE_INTS_EPS
/// \brief Approximately compares two integers.
///
/// \def COMPARE_REALS
/// \brief Compares two floating-point numbers with a margin of error.
///
/// \def COMPARE_ENERGY
/// \brief Reduces the energy from the energy buffer and compares to the reference value with a margin of error.
///
/// \def COMPARE_COUNT
/// \brief Reduces the number of interactions from the count buffer and compares to the reference value.
#define COMPARE_INTS(i1, refi) REQUIRE(i1 == refi)
#define COMPARE_INTS_EPS(i1, refi, epsi) \
   {                                     \
      int c1 = i1;                       \
      int r1 = refi;                     \
      REQUIRE(r1 - epsi <= c1);          \
      REQUIRE(c1 <= r1 + epsi);          \
   }
#define COMPARE_REALS(v1, refv, eps) REQUIRE(v1 == Approx(refv).margin(eps))
#define COMPARE_ENERGY(gpuptr, ref_eng, eps)       \
   {                                               \
      double eng = energyReduce(gpuptr);           \
      REQUIRE(eng == Approx(ref_eng).margin(eps)); \
   }
#define COMPARE_COUNT(gpuptr, ref_count) \
   {                                     \
      int count = countReduce(gpuptr);   \
      REQUIRE(count == ref_count);       \
   }

/// \def COMPARE_VIR9
/// \brief Compares a virial tensor to the reference values with a margin of error.
///
/// \def COMPARE_VIR
/// \brief Reduces a virial tensor from a virial buffer and compares to the reference values with a margin of error.
///
/// \def COMPARE_VIR2
/// \brief Reduces two virial tensors from two virial buffers and compares the sum to the reference with a margin of error.
#define COMPARE_VIR9(vir1, ref_v, eps)                     \
   {                                                       \
      REQUIRE(vir1[0] == Approx(ref_v[0][0]).margin(eps)); \
      REQUIRE(vir1[1] == Approx(ref_v[0][1]).margin(eps)); \
      REQUIRE(vir1[2] == Approx(ref_v[0][2]).margin(eps)); \
      REQUIRE(vir1[3] == Approx(ref_v[1][0]).margin(eps)); \
      REQUIRE(vir1[4] == Approx(ref_v[1][1]).margin(eps)); \
      REQUIRE(vir1[5] == Approx(ref_v[1][2]).margin(eps)); \
      REQUIRE(vir1[6] == Approx(ref_v[2][0]).margin(eps)); \
      REQUIRE(vir1[7] == Approx(ref_v[2][1]).margin(eps)); \
      REQUIRE(vir1[8] == Approx(ref_v[2][2]).margin(eps)); \
   }
#define COMPARE_VIR(gpuptr, ref_v, eps)                    \
   {                                                       \
      virial_prec vir1[9];                                 \
      virialReduce(vir1, gpuptr);                          \
      REQUIRE(vir1[0] == Approx(ref_v[0][0]).margin(eps)); \
      REQUIRE(vir1[1] == Approx(ref_v[0][1]).margin(eps)); \
      REQUIRE(vir1[2] == Approx(ref_v[0][2]).margin(eps)); \
      REQUIRE(vir1[3] == Approx(ref_v[1][0]).margin(eps)); \
      REQUIRE(vir1[4] == Approx(ref_v[1][1]).margin(eps)); \
      REQUIRE(vir1[5] == Approx(ref_v[1][2]).margin(eps)); \
      REQUIRE(vir1[6] == Approx(ref_v[2][0]).margin(eps)); \
      REQUIRE(vir1[7] == Approx(ref_v[2][1]).margin(eps)); \
      REQUIRE(vir1[8] == Approx(ref_v[2][2]).margin(eps)); \
   }
#define COMPARE_VIR2(gpuptr, gpuptr2, ref_v, eps)                    \
   {                                                                 \
      virial_prec vir1[9], vir2[9];                                  \
      virialReduce(vir1, gpuptr);                                    \
      virialReduce(vir2, gpuptr2);                                   \
      REQUIRE(vir1[0] + vir2[0] == Approx(ref_v[0][0]).margin(eps)); \
      REQUIRE(vir1[1] + vir2[1] == Approx(ref_v[0][1]).margin(eps)); \
      REQUIRE(vir1[2] + vir2[2] == Approx(ref_v[0][2]).margin(eps)); \
      REQUIRE(vir1[3] + vir2[3] == Approx(ref_v[1][0]).margin(eps)); \
      REQUIRE(vir1[4] + vir2[4] == Approx(ref_v[1][1]).margin(eps)); \
      REQUIRE(vir1[5] + vir2[5] == Approx(ref_v[1][2]).margin(eps)); \
      REQUIRE(vir1[6] + vir2[6] == Approx(ref_v[2][0]).margin(eps)); \
      REQUIRE(vir1[7] + vir2[7] == Approx(ref_v[2][1]).margin(eps)); \
      REQUIRE(vir1[8] + vir2[8] == Approx(ref_v[2][2]).margin(eps)); \
   }

/// \def COMPARE_GRADIENT
/// \brief Copies out gradients from device to host and compares to the reference values with a margin of error.
///
/// \def COMPARE_GRADIENT2
/// \brief Compares the flitered gradients[i][j] components.
#define COMPARE_GRADIENT2(ref_grad, eps, check_ij)                        \
   {                                                                      \
      std::vector<double> gradx(n), grady(n), gradz(n);                   \
      copyGradient(calc::grad, gradx.data(), grady.data(), gradz.data()); \
      for (int i = 0; i < n; ++i) {                                       \
         if (check_ij(i, 0))                                              \
            REQUIRE(gradx[i] == Approx(ref_grad[i][0]).margin(eps));      \
         if (check_ij(i, 1))                                              \
            REQUIRE(grady[i] == Approx(ref_grad[i][1]).margin(eps));      \
         if (check_ij(i, 2))                                              \
            REQUIRE(gradz[i] == Approx(ref_grad[i][2]).margin(eps));      \
      }                                                                   \
   }
#define COMPARE_GRADIENT(ref_grad, eps) COMPARE_GRADIENT2(ref_grad, eps, [](int, int) { return true; })

/// \def COMPARE_GRADIENT_FLAT
/// \brief Compares an interleaved 3n host gradient to a [n][3] reference.
///
/// The device-side #COMPARE_GRADIENT copies the gradient out itself; this one takes a
/// gradient already on the host, in the interleaved layout the \c x*test* drivers use.
#define COMPARE_GRADIENT_FLAT(g, ref_grad, eps)                          \
   {                                                                     \
      for (int i = 0; i < n; ++i)                                        \
         for (int j = 0; j < 3; ++j)                                     \
            REQUIRE(g[3 * i + j] == Approx(ref_grad[i][j]).margin(eps)); \
   }
/// \}
