#if TINKER_CUDART
// ahead of the vector types of tinker9
#include <cuda_runtime.h>
#endif
#include "ff/atom.h"
#include "tool/darray.h"
#include "tool/error.h"
#include "tool/thrustcache.h"

#include "test.h"
#include "testrt.h"

using namespace tinker;

#if TINKER_GPULANG_CUDA || TINKER_GPULANG_OPENACC

// An array that no GPU has the memory for has to stop the program in every
// build: a null pointer that goes unnoticed gives wrong numbers later on. What
// kept a size for its arrays must not keep it without them, or the next use
// would take the arrays to be there.
TEST_CASE("DArray-Out-Of-Memory", "[util][darray][L1]")
{
   const size_t huge = (size_t)1 << 50;

   const char* k = "test_trpcage.key";
   const char* x = "test_trpcage.xyz";
   TestFile fke(TINKER9_DIRSTR "/test/file/trpcage/trpcage.key", k, "bondterm only\n");
   TestFile fx(TINKER9_DIRSTR "/test/file/trpcage/trpcage.xyz", x);
   TestFile fpr(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoebapro13.prm");
   const char* argv[] = {"dummy", x};
   rc_flag = calc::xyz | calc::vmask;
   TestSession session(2, argv);
   session.init();

   auto usable = [](int* p) {
      const std::vector<int> v = {3, 1, 4, 1, 5};
      std::vector<int> w(v.size());
      darray::copyin(g::q0, v.size(), p, v.data());
      darray::copyout(g::q0, w.size(), w.data(), p);
      waitFor(g::q0);
      REQUIRE(v == w);
   };

   SECTION("allocate")
   {
      int* p = nullptr;
      REQUIRE_THROWS_AS(darray::allocate(huge, &p), FatalError);
      REQUIRE(p == nullptr);
      // the sorts of later systems would fail on an error left behind
      REQUIRE(cudaPeekAtLastError() == cudaSuccess);
      darray::allocate(5, &p);
      usable(p);
      darray::deallocate(p);
   }

   SECTION("renew")
   {
      int *p = nullptr, *q = nullptr;
      int size = 0;
      darray::renew(size, 5, p, q);
      REQUIRE(size == 0);
      size = 5;
      usable(p);
      REQUIRE_THROWS_AS(darray::renew(size, huge, p, q), FatalError);
      REQUIRE(size == 0);
      REQUIRE(p == nullptr);
      REQUIRE(q == nullptr);
      darray::renew(size, 5, p, q);
      usable(p);
      usable(q);
      darray::deallocate(p, q);
   }

   SECTION("the cache of the Thrust library")
   {
      ThrustCache cache;
      REQUIRE(cache.allocate(20) != nullptr);
      REQUIRE_THROWS_AS(cache.allocate(huge), FatalError);
      char* p = cache.allocate(20);
      REQUIRE(p != nullptr);
      usable(reinterpret_cast<int*>(p));
      cache.clear();
   }

   session.end();
}

#endif
