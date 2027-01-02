#pragma once
#include "ff/pme.h"
#include "ff/prolate.h"
#include "seq/launch.h"
#include "seq/pmebrick.h"
#include "tool/error.h"
#include <utility>

namespace tinker {
/// \addtogroup pme
/// \{
/// \brief The atoms sorted by brick, for the grids of one size and window order.
struct Bricks
{
   BrickParam param;
   bool charge;              ///< Whether it is for the partial charges, whose PME may run on a stream of its own.
   int nblock;               ///< Number of bricks times nshare.
   unsigned long long epoch; ///< #xyz_epoch of the atoms.
   int* count;               ///< Number of atoms of a block; 0 between two assignments.
   int* offset;              ///< The first atom of a block in #atoms.
   int2* slot;               ///< The block of an atom, and its place there.
   BrickAtom* temp;          ///< In the order of the atoms.
   BrickAtom* atoms;         ///< Sorted by block.
   int nset;                 ///< Reals a point that #pad has room for.
   real* pad;                ///< The padded bricks.
   real* grid2;              ///< The grid of the second pair of sets, if nset is 4.
};

/// \brief The bricks of the grid of a unit, with the atoms sorted for the current coordinates.
const Bricks& bricksOfGrid(PMEUnit, cudaStream_t, bool charge = false);

/// \brief Turns the padded bricks of \c nset sets into their potentials in the grid of the unit, as brickSum_cu1, the
/// transforms and pmeConv() do. Returns false without doing anything unless meshSupported_cu(). \c second is for the
/// second pair of sets, from the other half of Bricks::pad to Bricks::grid2.
bool meshConvolve_cu(PMEUnit, const Bricks&, int nset, bool second = false);

/// \brief The potential in the grid of the unit of the dipoles \c cind, and of \c cinp unless that is null, as
/// gridCuind(), the transforms and pmeConv() give it. The dipole of atom \c i is at \c stride times \c order[i], or
/// times \c i if \c order is null.
void uindConvolve_cu(PMEUnit, const real* cind, const real* cinp, int stride, const int* order);

/// \brief uindConvolve_cu() of two pairs of sets in one pass over the atoms. The 12 reals of atom \c i are those from
/// 12 times \c order[i] in \c cind. The potential of the second pair goes to Bricks::grid2. Returns false without doing
/// anything unless Bricks::nset is 4, a brick has room for all sets (BrickSets), and meshSupported_cu().
bool uindConvolve2_cu(PMEUnit, const real* cind, const int* order);

/// \brief Bytes of a brick in shared memory with \c nset reals a point.
template <int bsorder>
size_t brickSharedSize(const BrickParam& p, int nset)
{
   return nset * sizeof(real) * BrickWalk<bsorder>::LDX * p.ax1.npad;
}

/// \brief How many sets a brick has room for. In double precision, that of a wide window with two sets does not fit in
/// 48 KB, so the sets go one by one. Four sets fit in single precision, and only with a narrow window.
template <class WIN>
struct BrickSets
{
   static constexpr bool ONE_BY_ONE = sizeof(real) == sizeof(double) and WIN::bsorder > 6;
   static constexpr int NSET = ONE_BY_ONE ? 1 : 2;
   static constexpr bool FOUR = sizeof(real) == sizeof(float) and WIN::bsorder <= 6;
};

/// \brief Launches a kernel around brick_load(). The arguments of the kernel are the parameters, the first atoms, and
/// the atoms of the bricks, the grid, and then \c args.
template <int bsorder, class K, class... Ts>
void launchBrickGather(cudaStream_t stream, const Bricks& b, int nset, const real* grid, K kernel, Ts&&... args)
{
   constexpr int BLOCK = 4 * WARP_SIZE;
   const size_t size = brickSharedSize<bsorder>(b.param, nset);
   launch_k3s(stream, size, BLOCK, BLOCK * b.nblock, kernel, b.param, b.offset, b.atoms, grid,
      std::forward<Ts>(args)...);
}

/// \brief Calls \c func with a window of the type WIN and \c bsorder points, if those are MINORDER or more.
/// \return  Whether there is one.
template <template <int> class WIN, int MINORDER, class F>
bool brickWindowOfOrder(int bsorder, F&& func)
{
   constexpr int NEXT = MINORDER < MeshWindow::MAXORDER ? MINORDER + 1 : MINORDER;
   if (bsorder == MINORDER) {
      func(WIN<MINORDER>());
      return true;
   }
   return bsorder > MINORDER and MINORDER < NEXT and brickWindowOfOrder<WIN, NEXT>(bsorder, func);
}

/// \brief Calls \c func with the B-spline of a unit, a SplineWindow with MINORDER points or more.
template <int MINORDER, class F>
void brickSpline(PMEUnit u, F&& func)
{
   if (u->prolate or not brickWindowOfOrder<SplineWindow, MINORDER>(u->bsorder, func))
      TINKER_THROW(format("A PME window of order %d is not supported here.", u->bsorder));
}

/// \brief Calls \c func with the window of a unit, a B-spline as in brickSpline() or a ProlateWindow.
template <int MINORDER, class F>
void brickWindow(PMEUnit u, F&& func)
{
   if (not u->prolate or not brickWindowOfOrder<ProlateWindow, MeshWindow::MINORDER>(u->bsorder, func))
      brickSpline<MINORDER>(u, func);
}
/// \}
}
