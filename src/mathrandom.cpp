#include "math/random.h"
#include "tool/argkey.h"
#include <algorithm>
#include <random>

#define USE_TINKER_RANDOM_FUNC 0

namespace tinker {
static std::default_random_engine generator;

template <class T>
static std::normal_distribution<T>& normalDistribution()
{
   static std::normal_distribution<T> norm(0, 1);
   return norm;
}

template <class T>
T random()
{
#if USE_TINKER_RANDOM_FUNC
   return tinker_f_random();
#else
   static std::uniform_real_distribution<T> unif(0, 1);
   return unif(generator);
#endif
}
template float random<float>();
template double random<double>();

template <class T>
T normal()
{
#if USE_TINKER_RANDOM_FUNC
   return tinker_f_normal();
#else
   return normalDistribution<T>()(generator);
#endif
}
template float normal<float>();
template double normal<double>();

template <class T>
T normal(T u, T s)
{
   // Box-Muller Transform.
   constexpr T eps = std::numeric_limits<T>::epsilon();
   constexpr T twopi = 2 * M_PI;
   T uniform1, uniform2;
   do {
      uniform1 = random<T>();
      uniform2 = random<T>();
   } while (uniform1 <= eps);
   T z0 = std::sqrt(-2.0 * std::log(uniform1)) * std::cos(twopi * uniform2);
   return u + s * z0;
}
template float normal<float>(float, float);
template double normal<double>(double, double);

template <class T>
T chiSquared(int k)
{
   if (k == 0)
      return 0;
#if USE_TINKER_RANDOM_FUNC
   T s = 0;
   for (int i = 0; i < k; ++i) {
      double si = tinker_f_normal();
      s += si * si;
   }
   return s;
#else
   static std::gamma_distribution<T> gam(1, 1);
   using param_type = typename std::gamma_distribution<T>::param_type;
   gam.param(param_type((T)0.5 * k, 2));
   return gam(generator);
#endif
}
template float chiSquared<float>(int);
template double chiSquared<double>(int);

static int random_seed = 1;

int randomSeed()
{
   return random_seed;
}

void randomData(RcOp op)
{
   if (op & RcOp::INIT) {
      // RANDOMSEED if the key gives one; otherwise a fresh seed every time, so
      // runs started together still differ. The range also suits the L'Ecuyer
      // generator of the Tinker-order SD noise.
      int seed;
      getKV("RANDOMSEED", seed, 0);
      if (seed == 0)
         seed = std::random_device{}() % 2147483562u + 1;
      random_seed = std::max(1, seed);
      generator.seed(random_seed);
      normalDistribution<float>().reset();
      normalDistribution<double>().reset();
   }
}
}
