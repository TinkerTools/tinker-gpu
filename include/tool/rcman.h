#pragma once
#include "tool/macro.h"
#include <type_traits>

namespace tinker {
inline namespace v1 {
/// \ingroup rc
/// \brief Direct mathematical calculation of enum class is prohibited in C++.
template <class E>
struct EnableEnumBitMask
{
   static constexpr bool value = false;
};
}

/// \def TINKER_ENABLE_ENUM_BITMASK
/// \ingroup rc
/// \brief Explicitly enables mathematical calculation by
/// casting enum class to integer.
#define TINKER_ENABLE_ENUM_BITMASK(x)     \
   template <>                            \
   struct EnableEnumBitMask<x>            \
   {                                      \
      static constexpr bool value = true; \
   }

/// \ingroup rc
template <class E>
constexpr typename std::enable_if<EnableEnumBitMask<E>::value, E>::type operator|(E lhs, E rhs)
{
   using ut = typename std::underlying_type<E>::type;
   return static_cast<E>(static_cast<ut>(lhs) | static_cast<ut>(rhs));
}

/// \ingroup rc
template <class E>
constexpr bool operator&(E lhs, E rhs)
{
   using ut = typename std::underlying_type<E>::type;
   return static_cast<bool>(static_cast<ut>(lhs) & static_cast<ut>(rhs));
}

/// \ingroup rc
enum class ResourceOperation
{
   DEALLOC = 0x001, ///< Deallocates resource.
   ALLOC = 0x002,   ///< Allocates resource.
   INIT = 0x004     ///< Initializes resource.
};
TINKER_ENABLE_ENUM_BITMASK(ResourceOperation);
/// \ingroup rc
/// Type alias.
using RcOp = ResourceOperation;

/// \ingroup rc
/// \brief Resource management. Allocates resources in the object constructor
/// and deallocates resources in the object destructor.
///
/// To deallocate resource in reverse order of allocation, use named objects.
/// \code
/// RcMan foo42{fooData, op};
/// RcMan bar42{barData, op};
/// \endcode
///
/// To deallocate resource in the same order of allocation, use unnamed objects.
/// \code
/// RcMan {fooData, op};
/// RcMan {barData, op};
/// \endcode
class ResourceManagement
{
private:
   void (*m_f)(RcOp); // pointer to function void fooData(RcOp);
   RcOp m_op;

public:
   /// \param f   Function to (de)allocate and/or initialize resource.
   /// \param op  Resource operation flag.
   ResourceManagement(void (*f)(RcOp), RcOp op);
   ~ResourceManagement();
};

/// \ingroup rc
/// \brief Type alias.
using RcMan = ResourceManagement;

/// \ingroup rc
/// \brief Set up and clean up device environment.
void deviceData(RcOp);
}

extern "C"
{
   struct Eng;
   struct EngGradVir;
   struct EngAlyz;
   struct EngGrad;
   struct Grad;
   struct GradVir;
   struct EngGradVirDlmda1;
   struct EngGradDlmda1;
   struct EngGradVirDlmda2;
   struct EngGradDlmda2;
}

namespace tinker {
/// \ingroup rc
/// \brief Bitmasks for MD.
struct calc
{
   static constexpr int xyz = 0x001;  ///< Use coordinates.
   static constexpr int vel = 0x002;  ///< Use velocities.
   static constexpr int mass = 0x004; ///< Use mass.
   static constexpr int traj = 0x008; ///< Use multi-frame trajectory.

   static constexpr int energy = 0x010; ///< Evaluate energy.
   static constexpr int grad = 0x020;   ///< Evaluate energy gradient.
   static constexpr int virial = 0x040; ///< Evaluate virial tensor.
   static constexpr int analyz = 0x080; ///< Evaluate number of interactions.
   static constexpr int md = 0x100;     ///< Run MD simulation.

   static constexpr int energy_dlmda1 = 0x200; ///< Evaluate first lambda derivative energy.
   static constexpr int energy_dlmda2 = 0x400; ///< Evaluate second lambda derivative energy.
   static constexpr int grad_dlmda = 0x800;    ///< Evaluate lambda derivative energy gradient.
   static constexpr int virial_dlmda = 0x1000;  ///< Evaluate lambda derivative virial tensor.
   /// Bits of every lambda derivative.
   static constexpr int dlmda = energy_dlmda1 + energy_dlmda2 + grad_dlmda + virial_dlmda;

   /// Asks energy() for a dynamics step that keeps its energy only for the
   /// lambda derivatives: the terms lambda does not drive now run without
   /// their energy, and neither the energy totals nor their parts are reduced,
   /// so esum holds just the bias and esum_epoch is left behind, and the
   /// energy reads as stale. Not an energy version, so outside vmask; energy()
   /// takes it off before anything else sees the version.
   static constexpr int dlmda_only = 0x2000;

   /// Bits mask to clear energy-irrelevant flags.
   static constexpr int vmask = energy + grad + virial + analyz + dlmda;
   /// Similar to Tinker energy routines. Energy only.
   static constexpr int v0 = energy;
   /// Similar to version 1 Tinker energy routines.
   /// Energy, gradient, and virial.
   static constexpr int v1 = energy + grad + virial;
   /// Similar to version 3 Tinker energy routines.
   /// Energy and number of interactions.
   static constexpr int v3 = energy + analyz;
   /// Energy and gradient.
   static constexpr int v4 = energy + grad;
   /// Gradient only.
   static constexpr int v5 = grad;
   /// Gradient and virial.
   static constexpr int v6 = grad + virial;
   // thermodynamic integration and metadynamics
   static constexpr int v7 = v1 + energy_dlmda1;
   static constexpr int v8 = v4 + energy_dlmda1;
   // orthogonal space sampling
   static constexpr int v9 = v1 + energy_dlmda1 + energy_dlmda2 + grad_dlmda + virial_dlmda;
   static constexpr int v10 = v4 + energy_dlmda1 + energy_dlmda2 + grad_dlmda;

   using V0 = Eng;
   using V1 = EngGradVir;
   using V3 = EngAlyz;
   using V4 = EngGrad;
   using V5 = Grad;
   using V6 = GradVir;
   using V7 = EngGradVirDlmda1;
   using V8 = EngGradDlmda1;
   using V9 = EngGradVirDlmda2;
   using V10 = EngGradDlmda2;

   /// \brief Sanity checks for version constants.
   template <int USE>
   class Vers
   {
   public:
      static constexpr int value = USE;
      static constexpr int e = USE & calc::energy;
      static constexpr int a = USE & calc::analyz;
      static constexpr int g = USE & calc::grad;
      static constexpr int v = USE & calc::virial;
      static constexpr int e_dlmda1 = USE & calc::energy_dlmda1;
      static constexpr int e_dlmda2 = USE & calc::energy_dlmda2;
      static constexpr int g_dlmda = USE & calc::grad_dlmda;
      static constexpr int v_dlmda = USE & calc::virial_dlmda;
      static_assert(v ? (bool)g : true, "If calc::virial, must calc::grad.");
      static_assert(a ? (bool)e : true, "If calc::analyz, must calc::energy.");
      static_assert(e_dlmda1 ? (bool)e : true, "If calc::energy_dlmda1, must calc::energy.");
      static_assert(e_dlmda2 ? (bool)e : true, "If calc::energy_dlmda2, must calc::energy.");
      static_assert(g_dlmda ? (bool)g : true, "If calc::grad_dlmda, must calc::grad.");
      static_assert(v_dlmda ? (bool)g : true, "If calc::virial_dlmda, must calc::grad.");
      static_assert(v_dlmda ? (bool)g_dlmda : true, "If calc::virial_dlmda, must calc::grad_dlmda.");
   };
};
}

extern "C"
{
   struct Eng : public tinker::calc::Vers<tinker::calc::v0>
   {};
   struct EngGradVir : public tinker::calc::Vers<tinker::calc::v1>
   {};
   struct EngAlyz : public tinker::calc::Vers<tinker::calc::v3>
   {};
   struct EngGrad : public tinker::calc::Vers<tinker::calc::v4>
   {};
   struct Grad : public tinker::calc::Vers<tinker::calc::v5>
   {};
   struct GradVir : public tinker::calc::Vers<tinker::calc::v6>
   {};
   struct EngGradVirDlmda1 : public tinker::calc::Vers<tinker::calc::v7>
   {};
   struct EngGradDlmda1 : public tinker::calc::Vers<tinker::calc::v8>
   {};
   struct EngGradVirDlmda2 : public tinker::calc::Vers<tinker::calc::v9>
   {};
   struct EngGradDlmda2 : public tinker::calc::Vers<tinker::calc::v10>
   {};
}

namespace tinker {
/// \ingroup rc
/// \brief Throws the exception of #versDispatch.
[[noreturn]] void versMissing(int vers, const char* name, const char* why = nullptr);

/// \ingroup rc
/// \brief Calls \c f with an object of the one of the classes \c Vs, such as #calc::V0, whose version is \c vers:
/// `versDispatch<calc::V0, calc::V4>(vers, __func__, [&](auto v) { using Ver = decltype(v); ... });`.
/// Throws an exception if \c vers is not one of them, which has the \c name of the caller and the reason \c why if
/// there is one.
template <class... Vs, class F>
void versDispatch(int vers, const char* name, F&& f, const char* why = nullptr)
{
   bool found = false;
   int unused[] = {(vers == Vs::value ? (f(Vs()), found = true, 0) : 0)...};
   (void)unused;
   if (not found)
      versMissing(vers, name, why);
}

/// \ingroup rc
/// \brief #versDispatch for a term with every version, from #calc::V0 to #calc::V10.
template <class F>
void versDispatchAll(int vers, const char* name, F&& f)
{
   versDispatch<calc::V0, calc::V1, calc::V3, calc::V4, calc::V5, calc::V6, calc::V7, calc::V8, calc::V9,
      calc::V10>(vers, name, f);
}
}

//====================================================================//
//                                                                    //
//                          Global Variables                          //
//                                                                    //
//====================================================================//

namespace tinker {
/// \ingroup rc
/// \brief Global bitmask.
TINKER_EXTERN int rc_flag;
}
