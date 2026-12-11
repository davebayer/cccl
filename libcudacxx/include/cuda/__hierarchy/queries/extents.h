//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___HIERARCHY_QUERIES_EXTENTS_H
#define _CUDA___HIERARCHY_QUERIES_EXTENTS_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_HAS_CTK()

#  include <cuda/__fwd/hierarchy.h>
#  include <cuda/__hierarchy/traits.h>
#  include <cuda/std/__algorithm/max.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__mdspan/extents.h>
#  include <cuda/std/__type_traits/conditional.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/__type_traits/make_unsigned.h>
#  include <cuda/std/__utility/integer_sequence.h>
#  include <cuda/std/array>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA

// helpers

[[nodiscard]] _CCCL_API constexpr ::cuda::std::uint32_t
__hierarchy_warps_per_block(::cuda::std::uint32_t __thread_count) noexcept
{
  // A CUDA block contains at most 1024 threads.
  return (__thread_count + 31) / 32;
}

[[nodiscard]] _CCCL_API _CCCL_CONSTEVAL ::cuda::std::size_t
__hierarchy_static_extents_mul_helper(::cuda::std::size_t __lhs, ::cuda::std::size_t __rhs) noexcept
{
  // Static extents are encoded in size_t. Compute larger values in the requested index type.
  if (__lhs == ::cuda::std::dynamic_extent || __rhs == ::cuda::std::dynamic_extent
      || (__lhs != 0 && __rhs > ::cuda::std::dynamic_extent / __lhs))
  {
    return ::cuda::std::dynamic_extent;
  }
  return __lhs * __rhs;
}

template <class _Exts>
[[nodiscard]] _CCCL_API constexpr ::cuda::std::size_t
__hierarchy_static_extent_or_one(::cuda::std::size_t __axis) noexcept
{
  return __axis < _Exts::rank() ? _Exts::static_extent(__axis) : 1;
}

template <class _Exts>
[[nodiscard]] _CCCL_API constexpr typename _Exts::index_type
__hierarchy_extent_or_one(const _Exts& __exts, ::cuda::std::size_t __axis) noexcept
{
  return __axis < _Exts::rank() ? __exts.extent(__axis) : 1;
}

template <class _Index, class _Exts>
[[nodiscard]] _CCCL_API constexpr _Index __hierarchy_extents_product(const _Exts& __exts) noexcept
{
  constexpr auto __rank = _Exts::rank();
  _Index __ret          = 1;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < __rank; ++__i)
  {
    __ret *= static_cast<_Index>(__exts.extent(__i));
  }
  return __ret;
}

template <class _ResultIndex, class _LhsExts, class _RhsExts, ::cuda::std::size_t... _Is>
[[nodiscard]] _CCCL_API constexpr auto __hierarchy_static_extents_mul(::cuda::std::index_sequence<_Is...>) noexcept
{
  return ::cuda::std::extents<
    _ResultIndex,
    ::cuda::__hierarchy_static_extents_mul_helper(::cuda::__hierarchy_static_extent_or_one<_LhsExts>(_Is),
                                                  ::cuda::__hierarchy_static_extent_or_one<_RhsExts>(_Is))...>{};
}

//! @brief Multiplies 2 extents in column major order together, returning a new extents type. If the ranks don't match,
//!        the extent with lower rank is padded with 1s on the right to match the rank of the other.
//!
//! @param __lhs The left hand side extents to multiply.
//! @param __rhs The right hand side extents to multiply.
//!
//! @return The result of multiplying the extents together.
template <class _Index, class _Lhs, class _Rhs>
[[nodiscard]] _CCCL_API constexpr auto __hierarchy_extents_mul(const _Lhs& __lhs, const _Rhs& __rhs) noexcept
{
  using _Product        = ::cuda::std::make_unsigned_t<__hierarchy_promote_t<_Index>>;
  constexpr auto __rank = (::cuda::std::max) (_Lhs::rank(), _Rhs::rank());
  using _Ret =
    decltype(::cuda::__hierarchy_static_extents_mul<_Index, _Lhs, _Rhs>(::cuda::std::make_index_sequence<__rank>{}));

  ::cuda::std::array<_Index, __rank> __ret{};
  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < __rank; ++__i)
  {
    if (_Ret::static_extent(__i) == ::cuda::std::dynamic_extent)
    {
      const auto __lhs_i = static_cast<_Product>(::cuda::__hierarchy_extent_or_one(__lhs, __i));
      const auto __rhs_i = static_cast<_Product>(::cuda::__hierarchy_extent_or_one(__rhs, __i));
      __ret[__i]         = static_cast<_Index>(__lhs_i * __rhs_i);
    }
    else
    {
      __ret[__i] = static_cast<_Index>(_Ret::static_extent(__i));
    }
  }
  return _Ret{__ret};
}

template <class _Index, class _OrgIndex, ::cuda::std::size_t... _StaticExts>
[[nodiscard]] _CCCL_API constexpr ::cuda::std::extents<_Index, _StaticExts...>
__hierarchy_extents_cast(::cuda::std::extents<_OrgIndex, _StaticExts...> __org_exts) noexcept
{
  if constexpr (::cuda::std::is_same_v<_Index, _OrgIndex>)
  {
    return __org_exts;
  }
  else
  {
    ::cuda::std::array<_Index, sizeof...(_StaticExts)> __ret{};
    _CCCL_PRAGMA_UNROLL_FULL()
    for (::cuda::std::size_t __i = 0; __i < sizeof...(_StaticExts); ++__i)
    {
      __ret[__i] = static_cast<_Index>(__org_exts.extent(__i));
    }
    return ::cuda::std::extents<_Index, _StaticExts...>{__ret};
  }
}

template <class _Tp, class _Unit, class _Level, class _Hierarchy>
[[nodiscard]] _CCCL_API constexpr auto __extents_query_generic(const _Hierarchy& __hier) noexcept
{
  static_assert(__has_bottom_unit_or_level_v<_Unit, _Hierarchy> || __is_native_hierarchy_level_v<_Unit>,
                "_Hierarchy doesn't contain _Unit");
  static_assert(_Hierarchy::has_level(_Level{}) || __is_native_hierarchy_level_v<_Level>,
                "_Hierarchy doesn't contain _Level");

  using _NextLevel = __next_hierarchy_level_t<_Unit, _Hierarchy>;
  using _CurrExts  = decltype(__hier.level(_NextLevel{}).extents());

  // Remove dependency on runtime storage. This makes the queries work for hierarchy levels with all static extents
  // in constant evaluated context.
  _CurrExts __curr_exts{}; // NOLINT(misc-const-correctness)
  if constexpr (_CurrExts::rank_dynamic() > 0)
  {
    __curr_exts = __hier.level(_NextLevel{}).extents();
  }

  if constexpr (!::cuda::std::is_same_v<_NextLevel, _Level>)
  {
    const auto __next_exts = __extents_query<_NextLevel, _Level>::template __call<_Tp>(__hier);
    return ::cuda::__hierarchy_extents_mul<_Tp>(__curr_exts, __next_exts);
  }
  else
  {
    return ::cuda::__hierarchy_extents_cast<_Tp>(__curr_exts);
  }
}

// native hierarchy queries

#  if _CCCL_CUDA_COMPILATION()

// cudafe++ makes the queries (that are device only) return void when compiling for host, which causes host compilers
// to warn about applying [[nodiscard]] to a function that returns void.
_CCCL_DIAG_PUSH
_CCCL_DIAG_SUPPRESS_NVHPC(nodiscard_doesnt_apply)
#    if _CCCL_CUDA_COMPILER(NVCC, <, 13, 0)
_CCCL_DIAG_SUPPRESS_GCC("-Wattributes")
_CCCL_DIAG_SUPPRESS_CLANG("-Wignored-attributes")
#    endif // _CCCL_CUDA_COMPILER(NVCC, <, 13, 0)

template <class _Unit, class _Level>
struct __extents_query_native
{
  template <class _Tp>
  [[nodiscard]] _CCCL_DEVICE_API static auto __call() noexcept
  {
    static_assert(__is_natively_reachable_hierarchy_level_v<_Unit, _Level>, "_Level must be reachable from _Unit");

    using _NextLevel       = typename _Unit::__next_native_level;
    const auto __curr_exts = __extents_query_native<_Unit, _NextLevel>::template __call<::cuda::std::uint32_t>();
    const auto __next_exts = __extents_query_native<_NextLevel, _Level>::template __call<::cuda::std::uint32_t>();
    return ::cuda::__hierarchy_extents_mul<_Tp>(__curr_exts, __next_exts);
  }
};

template <>
struct __extents_query_native<thread_level, warp_level>
{
  template <class _Tp>
  [[nodiscard]] _CCCL_DEVICE_API static ::cuda::std::extents<_Tp, 32> __call() noexcept
  {
    return {};
  }
};

template <>
struct __extents_query_native<thread_level, block_level>
{
  template <class _Tp>
  [[nodiscard]] _CCCL_DEVICE_API static ::cuda::std::dims<3, _Tp> __call() noexcept
  {
    return ::cuda::std::dims<3, _Tp>{
      static_cast<_Tp>(blockDim.x), static_cast<_Tp>(blockDim.y), static_cast<_Tp>(blockDim.z)};
  }
};

template <>
struct __extents_query_native<warp_level, block_level>
{
  template <class _Tp>
  [[nodiscard]] _CCCL_DEVICE_API static ::cuda::std::dims<1, _Tp> __call() noexcept
  {
    const auto __thread_count = blockDim.x * blockDim.y * blockDim.z;
    return ::cuda::std::dims<1, _Tp>{static_cast<_Tp>(::cuda::__hierarchy_warps_per_block(__thread_count))};
  }
};

template <>
struct __extents_query_native<block_level, cluster_level>
{
  template <class _Tp>
  [[nodiscard]] _CCCL_DEVICE_API static ::cuda::std::dims<3, _Tp> __call() noexcept
  {
    ::dim3 __dims{1u, 1u, 1u}; // NOLINT(misc-const-correctness)
    NV_IF_TARGET(NV_PROVIDES_SM_90, (__dims = ::__clusterDim();))
    return ::cuda::std::dims<3, _Tp>{static_cast<_Tp>(__dims.x), static_cast<_Tp>(__dims.y), static_cast<_Tp>(__dims.z)};
  }
};

template <>
struct __extents_query_native<block_level, grid_level>
{
  template <class _Tp>
  [[nodiscard]] _CCCL_DEVICE_API static ::cuda::std::dims<3, _Tp> __call() noexcept
  {
    return ::cuda::std::dims<3, _Tp>{
      static_cast<_Tp>(gridDim.x), static_cast<_Tp>(gridDim.y), static_cast<_Tp>(gridDim.z)};
  }
};

template <>
struct __extents_query_native<cluster_level, grid_level>
{
  template <class _Tp>
  [[nodiscard]] _CCCL_DEVICE_API static ::cuda::std::dims<3, _Tp> __call() noexcept
  {
    ::dim3 __dims{gridDim}; // NOLINT(misc-const-correctness)
    NV_IF_TARGET(NV_PROVIDES_SM_90, (__dims = ::__clusterGridDimInClusters();))
    return ::cuda::std::dims<3, _Tp>{static_cast<_Tp>(__dims.x), static_cast<_Tp>(__dims.y), static_cast<_Tp>(__dims.z)};
  }
};

_CCCL_DIAG_POP
#  endif // _CCCL_CUDA_COMPILATION()

// hierarchy queries

template <class _Unit, class _Level>
struct __extents_query
{
  template <class _Tp, class _Hierarchy>
  [[nodiscard]] _CCCL_API static constexpr auto __call(const _Hierarchy& __hier) noexcept
  {
    return ::cuda::__extents_query_generic<_Tp, _Unit, _Level>(__hier);
  }
};

template <>
struct __extents_query<thread_level, warp_level>
{
  template <class _Tp, class _Hierarchy>
  [[nodiscard]] _CCCL_API static constexpr ::cuda::std::extents<_Tp, 32> __call(const _Hierarchy&) noexcept
  {
    static_assert(__has_bottom_unit_or_level_v<thread_level, _Hierarchy>, "_Hierarchy doesn't contain thread_level");
    static_assert(_Hierarchy::template has_level<block_level>(), "_Hierarchy doesn't contain block_level");
    return {};
  }
};

template <class _Exts>
[[nodiscard]] _CCCL_API constexpr bool __hierarchy_block_contains_warp(const _Exts& __exts) noexcept
{
  const auto __x = __exts.extent(0);
  const auto __y = __exts.extent(1);
  const auto __z = __exts.extent(2);
  return __x != 0 && __y != 0 && __z != 0 && (__x >= 32 || __y >= 32 || __z >= 32 || __x * __y * __z >= 32);
}

template <class _Hierarchy>
[[nodiscard]] _CCCL_API constexpr auto __hierarchy_warp_block_extents(const _Hierarchy& __hier) noexcept
{
  using _BlockExts = typename _Hierarchy::template level_desc_type<block_level>::extents_type;
  const auto __exts =
    __extents_query<thread_level, block_level>::template __call<typename _BlockExts::index_type>(__hier);
  using _Exts = decltype(__exts);
  if constexpr (_Exts::rank_dynamic() == 0)
  {
    static_assert(::cuda::__hierarchy_block_contains_warp(_Exts{}),
                  "_Hierarchy doesn't contain enough threads to fill a single warp");
  }
  else
  {
    _CCCL_ASSERT(::cuda::__hierarchy_block_contains_warp(__exts),
                 "_Hierarchy doesn't contain enough threads to fill a single warp");
  }
  return __exts;
}

template <class _Tp, class _Exts>
[[nodiscard]] _CCCL_API constexpr _Tp __hierarchy_descriptor_warp_count(const _Exts& __exts) noexcept
{
  // Division by 32 needs five more product bits than the requested warp count.
  using _Wide = ::cuda::std::conditional_t<
    (sizeof(_Tp) < 4),
    ::cuda::std::uint32_t,
    ::cuda::std::conditional_t<(sizeof(_Tp) < 8), ::cuda::std::uint64_t, ::cuda::std::__cccl_uintmax_t>>;
  if constexpr (sizeof(_Wide) > sizeof(_Tp) || sizeof(_Wide) >= 3 * sizeof(typename _Exts::index_type))
  {
    const auto __volume = static_cast<_Wide>(__exts.extent(0)) * static_cast<_Wide>(__exts.extent(1))
                        * static_cast<_Wide>(__exts.extent(2));
    return static_cast<_Tp>((__volume + 31) / 32);
  }
  else
  {
    // At the widest supported width, keep the quotient and the five-bit remainder separately.
    _Wide __warps                     = 0;
    ::cuda::std::uint32_t __remainder = 1;
    _CCCL_PRAGMA_UNROLL_FULL()
    for (::cuda::std::size_t __i = 0; __i < 3; ++__i)
    {
      const auto __extent = static_cast<_Wide>(__exts.extent(__i));
      const auto __tail   = __remainder * static_cast<::cuda::std::uint32_t>(__extent % 32);
      __warps             = (__warps * __extent) + (__remainder * (__extent / 32)) + (__tail / 32);
      __remainder         = __tail % 32;
    }
    return static_cast<_Tp>(__warps + (__remainder != 0));
  }
}

template <>
struct __extents_query<warp_level, block_level>
{
  template <class _Tp, class _Hierarchy>
  [[nodiscard]] _CCCL_API static constexpr auto __call(const _Hierarchy& __hier) noexcept
  {
    const auto __exts = ::cuda::__hierarchy_warp_block_extents(__hier);
    using _Exts       = decltype(__exts);
    if constexpr (_Exts::rank_dynamic() == 0)
    {
      constexpr auto __warps = ::cuda::__hierarchy_descriptor_warp_count<::cuda::std::__cccl_uintmax_t>(_Exts{});
      constexpr auto __static_warps =
        __warps < ::cuda::std::dynamic_extent ? static_cast<::cuda::std::size_t>(__warps) : ::cuda::std::dynamic_extent;
      return ::cuda::std::extents<_Tp, __static_warps>{static_cast<_Tp>(__warps)};
    }
    else
    {
      return ::cuda::std::dims<1, _Tp>{::cuda::__hierarchy_descriptor_warp_count<_Tp>(__exts)};
    }
  }
};

template <class _Level>
struct __extents_query<warp_level, _Level>
{
  template <class _Tp, class _Hierarchy>
  [[nodiscard]] _CCCL_API static constexpr auto __call(const _Hierarchy& __hier) noexcept
  {
    const auto __curr_exts = __extents_query<warp_level, block_level>::template __call<_Tp>(__hier);
    const auto __next_exts = __extents_query<block_level, _Level>::template __call<_Tp>(__hier);
    return ::cuda::__hierarchy_extents_mul<_Tp>(__curr_exts, __next_exts);
  }
};

template <>
struct __extents_query<block_level, cluster_level>
{
  template <class _Tp, class _Hierarchy>
  [[nodiscard]] _CCCL_API static constexpr auto __call(const _Hierarchy& __hier) noexcept
  {
    if constexpr (_Hierarchy::template has_level<cluster_level>())
    {
      return ::cuda::__extents_query_generic<_Tp, block_level, cluster_level>(__hier);
    }
    else
    {
      static_assert(__has_bottom_unit_or_level_v<block_level, _Hierarchy>, "_Hierarchy doesn't contain block_level");
      static_assert(_Hierarchy::template has_level<grid_level>(), "_Hierarchy doesn't contain grid_level");
      return ::cuda::std::extents<_Tp, 1, 1, 1>{};
    }
  }
};

template <>
struct __extents_query<cluster_level, grid_level>
{
  template <class _Tp, class _Hierarchy>
  [[nodiscard]] _CCCL_API static constexpr auto __call(const _Hierarchy& __hier) noexcept
  {
    if constexpr (_Hierarchy::template has_level<cluster_level>())
    {
      return ::cuda::__extents_query_generic<_Tp, cluster_level, grid_level>(__hier);
    }
    else
    {
      return __extents_query<block_level, grid_level>::template __call<_Tp>(__hier);
    }
  }
};

_CCCL_END_NAMESPACE_CUDA

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_HAS_CTK()

#endif // _CUDA___HIERARCHY_QUERIES_EXTENTS_H
