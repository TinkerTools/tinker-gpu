#include "ff/nblist.h"
#include "ff/atom.h"
#include "ff/box.h"
#include "ff/spatial.h"
#include "tool/error.h"
#include "tool/ioread.h"
#include "tool/platform.h"
#include "tool/rcman.h"
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <sstream>

#include "test.h"
#include "testrt.h"

using namespace tinker;

#if TINKER_GPULANG_OPENACC
// static const int ans[5][216][70];
#include "nblist.hh"

// if all integers in ref can be found in array
static bool find_match(const int* array, int na, int iframe, int iatom)
{
   std::set<int> array_set(array, array + na);
   std::vector<int> missing;

   for (int i = 0; i < nmax; ++i) {
      int r = ans[iframe][iatom][i];
      if (r >= 0) {
         if (!array_set.count(r)) {
            missing.push_back(r);
         }
      }
   }

   if (missing.size() == 0) {
      return true;
   } else {
      std::string line = format("The following neighbors of atom %3d in frame %d are missing:", iatom + 1, iframe + 1);
      for (auto i : missing) {
         line += format(" %3d", i + 1);
      }
      line += "\n";
      print(stdout, line);
      return false;
   }
}

static void goto_frame(int idx0)
{
   assert(calc::traj & rc_flag);
   x = trajx + n * idx0;
   y = trajy + n * idx0;
   z = trajz + n * idx0;
   const Box& b = trajbox[idx0];
   boxSetCurrent(b);
}

static void copyin_arc_file(const std::string& arcfile, int first1, int last1, int step)
{

   if (!(first1 >= 1 && last1 >= first1 && step > 0)) {
      std::string msg = format("Invalid First/Last/Step Values  : %d/%d/%d", first1, last1, step);
      TINKER_THROW(msg);
   }

   // (1, 7, 2) -> 4
   // (1, 8, 2) -> 4
   int tn = (last1 - first1) / step + 1;
   assert(tn <= trajn);

   std::ifstream iarc(arcfile);
   if (iarc) {
      std::string line;
      std::getline(iarc, line); // n and title

      std::getline(iarc, line); // either box size or first atom
      bool has_boxsize;
      try {
         auto vs = Text::split(line);
         std::stod(vs.at(1)); // will throw an exception here if
                              // this file does not include box size
         has_boxsize = true;
      } catch (std::invalid_argument&) {
         has_boxsize = false;
      }
      int nlines_to_skip = n + 1;
      if (has_boxsize)
         nlines_to_skip += 1;

      std::vector<double> bbuf;
      if (has_boxsize)
         bbuf.resize(tn * 6);
      std::vector<real> xbuf(tn * n), ybuf(tn * n), zbuf(tn * n);

      auto skip = [](std::ifstream& f, int nl) {
         for (int i = 0; i < nl; ++i)
            f.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
      };

      ioRewindStream(iarc);

      int current = 0;
      int dummy1;
      char dummy2[8];
      for (int i = 1; i <= last1; i += step) {
         bool require1 = (i >= first1);
         bool require2 = ((i - first1) % step == 0);
         if (require1 && require2) {
            skip(iarc, 1); // skip n and title
            if (has_boxsize) {
               std::getline(iarc, line);
               std::istringstream ss(line);
               int c = 6 * current;
               ss >> bbuf[c] >> bbuf[c + 1] >> bbuf[c + 2] >> bbuf[c + 3] >> bbuf[c + 4] >> bbuf[c + 5];
            }
            int off = current * n;
            for (int j = 0; j < n; ++j) {
               std::getline(iarc, line);
               std::istringstream ss(line);
               ss >> dummy1 >> dummy2 >> xbuf[off + j] >> ybuf[off + j] >> zbuf[off + j];
            }
            ++current;
         } else {
            skip(iarc, nlines_to_skip);
         }
      }

      // copyin
      if (has_boxsize) {
         for (int i = 0; i < tn; ++i) {
            int c = i * 6;
            boxLattice(trajbox[i], box_shape, bbuf[c], bbuf[c + 1], bbuf[c + 2], bbuf[c + 3], bbuf[c + 4], bbuf[c + 5]);
         }
      }
      darray::copyin(g::q0, n * tn, trajx, xbuf.data());
      darray::copyin(g::q0, n * tn, trajy, ybuf.data());
      darray::copyin(g::q0, n * tn, trajz, zbuf.data());
      waitFor(g::q0);
   } else {
      std::string msg = "Cannot Open File ";
      msg += arcfile;
      TINKER_THROW(msg);
   }
}

TEST_CASE("NBList-ArBox", "[ff][nblist][arbox][L2]")
{
   int usage_ = calc::xyz | calc::mass | calc::traj | calc::energy;

   const char* k = "test_arbox.key";
   const char* x1 = "test_arbox.arc";

   TestFile fke(TINKER9_DIRSTR "/test/file/arbox/arbox.key", k);

   TestFile fx1(TINKER9_DIRSTR "/test/file/arbox/arbox.arc", x1);
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");

   const char* argv[] = {"dummy", x1};
   int argc = 2;
   TestSession session(argc, argv);

   rc_flag = usage_;
   session.useAccKernels(); // to always use nblist
   trajn = 5;
   session.init();

   copyin_arc_file(x1, 1, 5, 1);

   const int maxnlst = vlist_unit->maxnlst;
   std::vector<int> nlst;
   nlst.resize(n);
   std::vector<int> lst;
   lst.resize(n * maxnlst);

   for (int ifr = 0;;) {
      darray::copyout(g::q0, n, nlst.data(), vlist_unit->nlst);
      darray::copyout(g::q0, n * maxnlst, lst.data(), vlist_unit->lst);
      waitFor(g::q0);

      for (int iatom = 0; iatom < n; ++iatom)
         REQUIRE(find_match(&lst[iatom * maxnlst], nlst[iatom], ifr, iatom));

      ++ifr;
      // update nblist
      if (ifr < trajn) {
         goto_frame(ifr);
         nblistRefresh();
      } else
         break;
   }

   session.end();
}
#endif

#if !TINKER_GPULANG_CUDA
// The pairs within the cutoff of a list, at its current coordinates, that it does not hold.
static int countMissing(const NBList& st)
{
   const int maxnlst = st.maxnlst;
   std::vector<int> nlst(n), lst((size_t)n * maxnlst);
   std::vector<real> xs(n), ys(n), zs(n);
   darray::copyout(g::q0, n, nlst.data(), st.nlst);
   darray::copyout(g::q0, n * maxnlst, lst.data(), st.lst);
   darray::copyout(g::q0, n, xs.data(), st.x);
   darray::copyout(g::q0, n, ys.data(), st.y);
   darray::copyout(g::q0, n, zs.data(), st.z);
   waitFor(g::q0);

   Box box;
   boxGetCurrent(box);
   const double len[3] = {box.lvec1.x, box.lvec2.y, box.lvec3.z};
   const double c2 = st.cutoff * st.cutoff * (1 - 1e-4); // the list compares single precision distances
   int nmissing = 0;
   std::vector<char> held(n);
   for (int i = 0; i < n; ++i) {
      std::fill(held.begin(), held.end(), 0);
      for (int j = 0; j < nlst[i]; ++j)
         held[lst[(size_t)i * maxnlst + j]] = 1;
      for (int k = i + 1; k < n; ++k) {
         double d[3] = {xs[i] - xs[k], ys[i] - ys[k], zs[i] - zs[k]};
         double r2 = 0;
         for (int m = 0; m < 3; ++m) {
            d[m] -= len[m] * std::round(d[m] / len[m]);
            r2 += d[m] * d[m];
         }
         nmissing += r2 <= c2 and not held[k];
      }
   }
   return nmissing;
}

// The lists of the OpenACC kernels, which also run without a GPU, hold every pair within their cutoffs wherever the
// atoms have moved, a few of them or all, and that of an atom and the one before it too.
TEST_CASE("NBList-Verlet-Update", "[ff][nblist][L2]")
{
   const char* k = "test_water30.key";
   const char* x1 = "test_water30.xyz";
   TestFile fke(TINKER9_DIRSTR "/test/file/water30/water30.key", k);
   TestFile fx1(TINKER9_DIRSTR "/test/file/water30/water30_iso.xyz", x1);
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");

   const char* argv[] = {"dummy", x1};
   int argc = 2;
   TestSession session(argc, argv);
   rc_flag = calc::xyz | calc::energy;
   session.useAccKernels();
   session.init();

   std::vector<pos_prec> xs(n), ys(n), zs(n);
   darray::copyout(g::q0, n, xs.data(), xpos);
   darray::copyout(g::q0, n, ys.data(), ypos);
   darray::copyout(g::q0, n, zs.data(), zpos);
   waitFor(g::q0);
   auto check = [&] {
      darray::copyin(g::q0, n, xpos, xs.data());
      darray::copyin(g::q0, n, ypos, ys.data());
      darray::copyin(g::q0, n, zpos, zs.data());
      waitFor(g::q0);
      copyPosToXyz(true);
      for (auto* u : {&vlist_unit, &mlist_unit, &ulist_unit}) {
         REQUIRE((*u)->maxnlst > 1);
         REQUIRE(countMissing(**u) == 0);
      }
   };
   check();

   // an atom from across the box to the side of the one before it
   int nmoved = 0;
   for (int i = 3; i < n and nmoved < 4; i += 3) {
      const double d[3] = {xs[i] - xs[i - 1], ys[i] - ys[i - 1], zs[i] - zs[i - 1]};
      const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
      if (r2 > 12.0 * 12.0 and r2 < 15.0 * 15.0) {
         CAPTURE(i);
         xs[i] = xs[i - 1] + 2.0, ys[i] = ys[i - 1], zs[i] = zs[i - 1];
         check();
         ++nmoved;
      }
   }
   REQUIRE(nmoved == 4);

   // a walk of all atoms, of which more and more go past half the buffer
   std::mt19937 gen(2027);
   std::uniform_real_distribution<double> step(-0.4, 0.4);
   for (int t = 0; t < 12; ++t) {
      CAPTURE(t);
      for (int i = 0; i < n; ++i)
         xs[i] += step(gen), ys[i] += step(gen), zs[i] += step(gen);
      check();
   }
   session.end();
}
#endif

#if TINKER_GPULANG_CUDA
// The kernels reach a pair through a block pair of iakpl or as a neighbor of its lower block in lst. Every pair
// within the pruning distance of a pruned list must stay reachable, and every neighbor left in the pruned lst must
// be within it. A list that is not pruned must reach every pair within its cutoff, and right after it was \c built
// every pair within `cutoff+buffer`.
static void checkSpatialList(const Spatial& st, bool built = false)
{
   const int n = st.n;
   const int nak = (n + Spatial::BLOCK - 1) / Spatial::BLOCK;
   std::vector<Spatial::SortedAtom> s(n);
   std::vector<int> iakpl(st.nakpl), iak(st.niak), lst(st.niak * Spatial::BLOCK);
   darray::copyout(g::q0, n, s.data(), st.sorted);
   darray::copyout(g::q0, st.nakpl, iakpl.data(), st.iakpl);
   darray::copyout(g::q0, st.niak, iak.data(), st.iak);
   darray::copyout(g::q0, st.niak * Spatial::BLOCK, lst.data(), st.lst);
   waitFor(g::q0);

   // The image the kernels use, in double precision: round the fractional coordinates, and in the octahedron also
   // move the corners across the hexagonal faces. For a skewed cell this is not always the minimum image, but the
   // list has to agree with the kernels, not with the minimum image.
   Box box;
   boxGetCurrent(box);
   const bool oct = box.box_shape == BoxShape::OCT;
   const real3 rc[3] = {box.recipa, box.recipb, box.recipc};
   const real3 lv[3] = {box.lvec1, box.lvec2, box.lvec3};
   auto image = [&](double d[3]) {
      double f[3];
      for (int m = 0; m < 3; ++m) {
         f[m] = rc[m].x * d[0] + rc[m].y * d[1] + rc[m].z * d[2];
         f[m] -= std::round(f[m]);
      }
      if (oct and std::fabs(f[0]) + std::fabs(f[1]) + std::fabs(f[2]) > 0.75)
         for (int m = 0; m < 3; ++m)
            f[m] -= std::copysign(0.5, f[m]);
      for (int m = 0; m < 3; ++m)
         d[m] = lv[m].x * f[0] + lv[m].y * f[1] + lv[m].z * f[2];
   };
   auto dist2 = [&](int i, int k) {
      double d[3] = {s[i].x - s[k].x, s[i].y - s[k].y, s[i].z - s[k].z};
      image(d);
      return d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
   };

   // The tests of whole blocks rely on every atom of a block, imaged next to its first atom, lying within the half
   // sizes and the radius around its center; this includes the last block, which may be partly filled.
   std::vector<Spatial::Center> akc(nak), half(nak);
   darray::copyout(g::q0, nak, akc.data(), st.akc);
   darray::copyout(g::q0, nak, half.data(), st.half);
   waitFor(g::q0);
   int noutside = 0;
   for (int b = 0; b < nak; ++b) {
      const int i0 = b * Spatial::BLOCK;
      for (int i = i0; i < std::min(n, i0 + Spatial::BLOCK); ++i) {
         double d[3] = {s[i].x - s[i0].x, s[i].y - s[i0].y, s[i].z - s[i0].z};
         image(d);
         double u[3] = {s[i0].x + d[0] - akc[b].x, s[i0].y + d[1] - akc[b].y, s[i0].z + d[2] - akc[b].z};
         const double tol = 1e-3;
         bool out = std::fabs(u[0]) > half[b].x + tol or std::fabs(u[1]) > half[b].y + tol
            or std::fabs(u[2]) > half[b].z + tol or std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]) > half[b].w + tol;
         noutside += out ? 1 : 0;
      }
   }
   REQUIRE(noutside == 0);

   std::set<int> tiles(iakpl.begin(), iakpl.end());
   std::vector<std::set<int>> nb(nak);
   for (int t = 0; t < st.niak; ++t)
      for (int j = 0; j < Spatial::BLOCK; ++j)
         if (int k = lst[t * Spatial::BLOCK + j])
            nb[iak[t]].insert(k);

   const bool pruned = st.prune_cut > 0;
   const double cut = pruned ? st.prune_cut : built ? st.cutoff + st.buffer : st.cutoff;
   const double c2 = cut * cut;
   int nmissing = 0;
   double rmissing = 0;
   for (int i = 0; i < n; ++i) {
      for (int k = i + 1; k < n; ++k) {
         // The list compares single precision distances.
         double r2 = dist2(i, k);
         if (r2 > c2 * (1 - 1e-4))
            continue;
         int bi = i / Spatial::BLOCK, bk = k / Spatial::BLOCK;
         bool reached = bi == bk or tiles.count(bk * (bk + 1) / 2 + bi) or nb[bi].count(k);
         if (not reached) {
            ++nmissing;
            rmissing = std::max(rmissing, std::sqrt(r2));
         }
      }
   }
   INFO("shape " << (int)box.box_shape << ", checked to " << cut << " (cutoff " << st.cutoff << ", buffer " << st.buffer << ", pruned " << pruned
                      << ", built " << built << "); farthest missing pair " << rmissing);
   REQUIRE(nmissing == 0);
   if (not pruned)
      return;

   int nfar = 0;
   for (int b = 0; b < nak; ++b) {
      for (int k : nb[b]) {
         double r2 = c2 * 4;
         for (int i = b * Spatial::BLOCK; i < std::min(n, (b + 1) * Spatial::BLOCK); ++i)
            r2 = std::min(r2, dist2(i, k));
         nfar += r2 > c2 * (1 + 1e-3) ? 1 : 0;
      }
   }
   REQUIRE(nfar == 0);
   REQUIRE(st.niak < st.niak_full);
}

// Nudges every atom by up to 0.25 Angstrom along each axis and moves the first one by \c far along x, then refreshes
// the lists. Moves within half of the buffer only update the sorted coordinates; a longer one rebuilds the lists.
static void moveAtoms(std::mt19937& gen, double far)
{
   std::vector<pos_prec> xs(n), ys(n), zs(n);
   std::uniform_real_distribution<double> nudge(-0.25, 0.25);
   darray::copyout(g::q0, n, xs.data(), xpos);
   darray::copyout(g::q0, n, ys.data(), ypos);
   darray::copyout(g::q0, n, zs.data(), zpos);
   waitFor(g::q0);
   for (int i = 0; i < n; ++i) {
      xs[i] += nudge(gen);
      ys[i] += nudge(gen);
      zs[i] += nudge(gen);
   }
   xs[0] += far;
   darray::copyin(g::q0, n, xpos, xs.data());
   darray::copyin(g::q0, n, ypos, ys.data());
   darray::copyin(g::q0, n, zpos, zs.data());
   waitFor(g::q0);
   copyPosToXyz(true);
}

// Skewed boxes and the octahedron take their own image routines. Only the geometry of the lists is checked, so the
// atoms need not fit the box.
struct TestLattice
{
   BoxShape shape;
   double alpha, beta, gamma;
};
static const TestLattice testLattices[] = {{BoxShape::MONO, 90, 100, 90}, {BoxShape::TRI, 85, 95, 100},
   {BoxShape::TRI, 90, 90, 120}, {BoxShape::TRI, 70, 80, 65}, {BoxShape::OCT, 90, 90, 90}};

TEST_CASE("NBList-Prune-Water30", "[ff][nblist][prune][L2]")
{
   const char* k = "test_water30.key";
   const char* x1 = "test_water30.xyz";
   TestFile fke(TINKER9_DIRSTR "/test/file/water30/water30.key", k);
   TestFile fx1(TINKER9_DIRSTR "/test/file/water30/water30_iso.xyz", x1);
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");

   const char* argv[] = {"dummy", x1};
   int argc = 2;
   TestSession session(argc, argv);
   rc_flag = calc::xyz | calc::energy;
   session.init();

   REQUIRE(mspatial_v2_unit->prune_cut > 0);
   checkSpatialList(*mspatial_v2_unit);
   checkSpatialList(*vspatial_v2_unit, true);

   std::mt19937 gen(2026);
   auto move = [&](double far) {
      moveAtoms(gen, far);
      checkSpatialList(*mspatial_v2_unit);
      checkSpatialList(*vspatial_v2_unit, far > 0);
   };
   move(0.0);
   move(3.0);

   // The long move rebuilds the lists in the new box.
   for (auto l : testLattices) {
      Box b;
      boxLattice(b, l.shape, 30.0, 30.0, 30.0, l.alpha, l.beta, l.gamma);
      boxSetCurrent(b);
      move(3.0);
      move(0.0);
   }

   session.end();
}

// The lists built for three free atoms, here those of a water, hold every pair of theirs wherever they are moved, and
// are not rebuilt while the other atoms stay. After that a move of theirs rebuilds the lists like any other.
TEST_CASE("NBList-Free-Atoms", "[ff][nblist][prune][L2]")
{
   const char* x1 = "test_water30.xyz";
   TestFile fx1(TINKER9_DIRSTR "/test/file/water30/water30_iso.xyz", x1);
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");
   for (std::string prune : {"on", "off"}) {
      TestFile fke(TINKER9_DIRSTR "/test/file/water30/water30.key", "test_water30.key", "\nlist-prune " + prune + "\n");
      const char* argv[] = {"dummy", x1};
      TestSession session(2, argv);
      rc_flag = calc::xyz | calc::energy;
      session.init();
      const SpatialUnit lists[] = {vspatial_v2_unit, mspatial_v2_unit};

      std::mt19937 gen(7);
      std::uniform_real_distribution<double> anywhere(-25, 25);
      std::vector<pos_prec> xs(n), ys(n), zs(n);
      auto moveWater = [&](int o, double dx, double dy, double dz) {
         for (int i = o; i < o + 3; ++i)
            xs[i] += dx, ys[i] += dy, zs[i] += dz;
         darray::copyin(g::q0, n, xpos, xs.data());
         darray::copyin(g::q0, n, ypos, ys.data());
         darray::copyin(g::q0, n, zpos, zs.data());
         waitFor(g::q0);
         copyPosToXyz(true);
      };
      auto order = [](const Spatial& st) {
         std::vector<int> b(st.n);
         darray::copyout(g::q0, st.n, b.data(), st.bnum);
         waitFor(g::q0);
         return b;
      };
      // the free atoms of every list, and the number of its entries before pruning
      auto state = [&] {
         std::vector<int> v;
         for (const auto& u : lists) {
            v.insert(v.end(), u->free, u->free + 3);
            v.push_back(u->niak_full);
            const auto b = order(*u);
            v.insert(v.end(), b.begin(), b.end());
         }
         return v;
      };

      // a water of every lattice, the first and the last among them
      const int first[] = {0, n - 3, 1350, 600, 2100};
      for (int i = 0; i < 5; ++i) {
         const int o = first[i];
         const auto& l = testLattices[i];
         CAPTURE(prune, o, (int)l.shape, l.alpha);
         Box b;
         boxLattice(b, l.shape, 30.0, 30.0, 30.0, l.alpha, l.beta, l.gamma);
         boxSetCurrent(b);
         moveAtoms(gen, 3.0);
         darray::copyout(g::q0, n, xs.data(), xpos);
         darray::copyout(g::q0, n, ys.data(), ypos);
         darray::copyout(g::q0, n, zs.data(), zpos);
         waitFor(g::q0);
         {
            const NblistFreeAtoms freed(std::array<int, 3>{{o, o + 1, o + 2}});
            const auto held = state();
            for (const auto& u : lists) {
               REQUIRE(u->free[0] == o);
               checkSpatialList(*u, true);
            }
            for (int k = 0; k < 2; ++k) {
               moveWater(o, anywhere(gen), anywhere(gen), anywhere(gen));
               for (const auto& u : lists)
                  checkSpatialList(*u);
               REQUIRE(state() == held);
            }
         }
         moveWater(o, 5, 4, 3);
         for (const auto& u : lists) {
            REQUIRE(u->free[0] == -1);
            checkSpatialList(*u, true);
         }
      }
      session.end();
   }
}

// A list that is almost full still has room for what three free atoms add.
TEST_CASE("NBList-Free-Atoms-Full", "[ff][nblist][L2]")
{
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   std::mt19937 gen(7);
   std::uniform_real_distribution<double> place(-30, 30);
   const int na = 6400;
   std::ostringstream xyz;
   xyz << na << "  Argon\n    60.0 60.0 60.0 90.0 90.0 90.0\n";
   for (int i = 0; i < na; ++i)
      xyz << i + 1 << " Ar " << place(gen) << " " << place(gen) << " " << place(gen) << " 3\n";
   const char* x1 = "test_full.xyz";
   TestFile fx1("", x1, xyz.str());
   TestFile fke("", "test_full.key", "parameters amoeba09\nneighbor-list\nlist-buffer 1.0\ncutoff 9.0\nvdwterm only\n");
   TestRemoveFileOnExit ferr("test_full.err"); // written before an error is thrown
   const char* argv[] = {"dummy", x1};
   int argc = 2;
   TestSession session(argc, argv);
   rc_flag = calc::xyz | calc::energy;
   session.init();

   auto& st = *vspatial_v2_unit;
   const double nak = (n + Spatial::BLOCK - 1) / Spatial::BLOCK;
   // the entries of each block with a buffer, or LSTCAP + 1 if they do not fit
   auto fill = [&](double buffer) {
      st.buffer = buffer;
      try {
         Spatial::dataInit(vspatial_v2_unit);
      } catch (const FatalError&) {
         return Spatial::LSTCAP + 1.0;
      }
      return st.niak_full / nak;
   };
   double lo = 1, hi = 20;
   REQUIRE(fill(lo) < Spatial::LSTCAP);
   REQUIRE(fill(hi) > Spatial::LSTCAP);
   for (int k = 0; k < 12; ++k) {
      const double mid = 0.5 * (lo + hi);
      (fill(mid) <= Spatial::LSTCAP ? lo : hi) = mid;
   }
   REQUIRE(fill(lo) > Spatial::LSTCAP - 0.1);

   // atoms apart, which take three blocks
   for (int i = 0; i < 5; ++i) {
      CAPTURE(i);
      const NblistFreeAtoms freed(std::array<int, 3>{{i, na / 2 + i, na - 1 - i}});
      REQUIRE(st.niak_full > Spatial::LSTCAP * nak);
      checkSpatialList(st, true);
   }
   session.end();
}

// A gas of atoms spread over the box makes blocks too large for the per-axis bound on the image of their centers in a
// skewed cell, and half of the atoms in a cluster mixes small blocks with large ones.
TEST_CASE("NBList-Gas", "[ff][nblist][L2]")
{
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");
   for (bool cluster : {false, true}) {
      std::mt19937 gen(cluster ? 6 : 5);
      std::uniform_real_distribution<double> gas(-20, 20), near(-3, 3);
      const int na = 300;
      std::string xyz = std::to_string(na) + "  Argon\n    40.0 40.0 40.0 90.0 90.0 90.0\n";
      for (int i = 0; i < na; ++i) {
         auto& u = cluster and i < na / 2 ? near : gas;
         std::ostringstream line;
         line << i + 1 << " Ar " << u(gen) << " " << u(gen) << " " << u(gen) << " 3\n";
         xyz += line.str();
      }
      const char* x1 = "test_gas.xyz";
      TestFile fx1("", x1, xyz);
      TestFile fke("", "test_gas.key", "parameters amoeba09\nneighbor-list\nlist-buffer 1.0\ncutoff 9.0\nvdwterm only\n");
      const char* argv[] = {"dummy", x1};
      int argc = 2;
      TestSession session(argc, argv);
      rc_flag = calc::xyz | calc::energy;
      session.init();

      checkSpatialList(*vspatial_v2_unit, true);
      for (auto l : testLattices) {
         Box b;
         boxLattice(b, l.shape, 40.0, 40.0, 40.0, l.alpha, l.beta, l.gamma);
         boxSetCurrent(b);
         moveAtoms(gen, 3.0);
         checkSpatialList(*vspatial_v2_unit, true);
         moveAtoms(gen, 0.0);
         checkSpatialList(*vspatial_v2_unit);
      }
      session.end();
   }
}

// The octahedron's minimum image crosses its hexagonal faces. The list used to drop such pairs where it imaged a
// block of atoms once around its center, and where it rejected a block pair by the bounding boxes of the minimum
// image of the two centers.
TEST_CASE("NBList-Octahedron", "[ff][nblist][octahedron][L2]")
{
   const char* x1 = "test_oct.xyz";
   TestFile fx1(TINKER9_DIRSTR "/test/file/trunc8/octwater.xyz", x1);
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");

   for (std::string prune : {"on", "off"}) {
      for (std::string buf : {"0.5", "2.0"}) {
         const char* k = "test_oct.key";
         TestFile fke(TINKER9_DIRSTR "/test/file/trunc8/octamoeba.key", k,
            "\nlist-buffer " + buf + "\nlist-prune " + prune + "\n");
         const char* argv[] = {"dummy", x1};
         int argc = 2;
         TestSession session(argc, argv);
         rc_flag = calc::xyz | calc::energy;
         session.init();

         REQUIRE(box_shape == BoxShape::OCT);
         checkSpatialList(*vspatial_v2_unit, true);
         checkSpatialList(*mspatial_v2_unit, true);
         session.end();
      }
   }
}

// Scales the box and the coordinates by s, as a barostat does, then refreshes
// the lists.
static void scaleBoxAndAtoms(double s)
{
   Box b;
   boxGetCurrent(b);
   for (real3* v : {&b.lvec1, &b.lvec2, &b.lvec3})
      v->x *= s, v->y *= s, v->z *= s;
   for (real3* v : {&b.recipa, &b.recipb, &b.recipc})
      v->x /= s, v->y /= s, v->z /= s;
   boxSetCurrent(b);
   std::vector<pos_prec> xs(n), ys(n), zs(n);
   darray::copyout(g::q0, n, xs.data(), xpos);
   darray::copyout(g::q0, n, ys.data(), ypos);
   darray::copyout(g::q0, n, zs.data(), zpos);
   waitFor(g::q0);
   for (int i = 0; i < n; ++i) {
      xs[i] *= s;
      ys[i] *= s;
      zs[i] *= s;
   }
   darray::copyin(g::q0, n, xpos, xs.data());
   darray::copyin(g::q0, n, ypos, ys.data());
   darray::copyin(g::q0, n, zpos, zs.data());
   waitFor(g::q0);
   copyPosToXyz(true);
}

// The four force fields of the octahedral water box in every list they use:
// built, after short and long moves, and after the box and the coordinates
// are scaled as a barostat scales them (test_nblist.f:test_nblist_key).
TEST_CASE("NBList-Octwater-Keys", "[ff][nblist][octahedron][L2]")
{
   const std::string f = TINKER9_DIRSTR "/test/file/";
   struct Case
   {
      const char* key;
      const char* prm;
      std::vector<SpatialUnit*> units;
      const char* extra = "";
   };
   const Case cases[] = {
      {"octamoeba", "commit_6fe8e913/water03.prm", {&vspatial_v2_unit, &mspatial_v2_unit}},
      {"octhippo", "commit_aad9340c/water21.prm", {&mspatial_v2_unit}},
      // a longer cutoff of dispersion has a list of its own
      {"octhippo", "commit_aad9340c/water21.prm", {&mspatial_v2_unit, &dspspatial_v2_unit}, "\ndewald-cutoff 8.0\n"},
      {"octhippoc6", "trunc8/water21c6.prm", {&mspatial_v2_unit}},
      {"octtip3p", nullptr, {&cspatial_v2_unit}},
   };
   const char* x1 = "test_oct.xyz";
   TestFile fx1(f + "trunc8/octwater.xyz", x1);
   for (const auto& c : cases) {
      INFO(c.key);
      const char* k = "test_oct.key";
      TestFile fke(f + "trunc8/" + c.key + ".key", k, c.extra);
      std::unique_ptr<TestFile> fpr;
      if (c.prm)
         fpr = std::make_unique<TestFile>(f + c.prm);
      const char* argv[] = {"dummy", x1};
      int argc = 2;
      TestSession session(argc, argv);
      rc_flag = calc::xyz | calc::energy;
      session.init();
      REQUIRE(box_shape == BoxShape::OCT);

      auto check = [&](bool built) {
         for (auto* u : c.units)
            checkSpatialList(**u, built);
      };
      check(true);
      std::mt19937 gen(2026);
      moveAtoms(gen, 0.0);
      check(false);
      moveAtoms(gen, 3.0);
      check(true);
      scaleBoxAndAtoms(1.003);
      check(false);
      session.end();
   }
}

TEST_CASE("NBList-Prune-Keyword", "[ff][nblist][prune][L2]")
{
   const char* x1 = "test_water30.xyz";
   TestFile fx1(TINKER9_DIRSTR "/test/file/water30/water30_iso.xyz", x1);
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");

   for (std::string v : {"off", "none", "", "on"}) {
      const char* k = "test_water30.key";
      TestFile fke(TINKER9_DIRSTR "/test/file/water30/water30.key", k, "\nlist-prune " + v + "\n");
      const char* argv[] = {"dummy", x1};
      int argc = 2;
      TestSession session(argc, argv);
      rc_flag = calc::xyz | calc::energy;
      session.init();

      bool on = v == "" or v == "on";
      const Spatial& st = *mspatial_v2_unit;
      REQUIRE((st.prune_cut > 0) == on);
      REQUIRE((st.niak < st.niak_full) == on);
      session.end();
   }
}
#endif

// Repulsion, exchange polarization and charge transfer share the multipole
// list, which holds pairs only out to the Ewald cutoff, so a longer cutoff of
// theirs is refused. With NEIGHBOR-LIST, Fortran mechanic.f refuses the key
// with a fatal error that would end this program (test_nblist_cutoff covers
// those keys). Without it Fortran loops over all pairs and runs, as the ACC
// build does, but the CUDA build still uses the list and refuses the key.
TEST_CASE("NBList-MlistCutoff", "[ff][nblist][hippo][L2]")
{
   const std::string files = TINKER9_DIRSTR "/test/file/";
   const char* x1 = "water2.xyz";
   TestFile fx1(files + "mutate/water2.xyz", x1);
   TestFile fpr(files + "commit_aad9340c/water21.prm");

   // the charge transfer cutoff of the key, repulsion's in its place, and both
   const char* k = "mlist_ctcut_nolist.key";
   auto run = [&](const char* extra, const char* what, bool refused) {
      TestFile fke(files + "mutate/" + k, k, extra);
      const char* argv[] = {"dummy", x1, "-k", k};
      int argc = 4;
      TestSession session(argc, argv);
      rc_flag = calc::xyz | calc::energy;
      if (refused)
         REQUIRE_THROWS_WITH(session.init(),
            Catch::Matchers::ContainsSubstring(what) and Catch::Matchers::ContainsSubstring("exceeds the multipole list cutoff"));
      else
         REQUIRE_NOTHROW(session.init());
   };
   const bool cuda = TINKER_GPULANG_CUDA;
   run("", "CHGTRN-CUTOFF 7.00", cuda);
   run("\nchgtrn-cutoff 6.0\nrepuls-cutoff 7.0\n", "REPULS-CUTOFF 7.00", cuda);
   run("\nrepuls-cutoff 7.0\n", "REPULS-CUTOFF 7.00 and CHGTRN-CUTOFF 7.00", cuda);
}
