//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___HIERARCHY_QUERIES_INDEX_H
#define _CUDA___HIERARCHY_QUERIES_INDEX_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_HAS_CTK()

#  include <cuda/__cmath/ceil_div.h>
#  include <cuda/__fwd/hierarchy.h>
#  include <cuda/__hierarchy/hierarchy_query_result.h>
#  include <cuda/__hierarchy/queries/extents.h>
#  include <cuda/__hierarchy/traits.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/cstdint>

#  if _CCCL_CUDA_COMPILATION()
#    include <cuda/__ptx/instructions/get_sreg.h> // IWYU pragma: keep
#  endif // _CCCL_CUDA_COMPILATION()

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA

#  if _CCCL_CUDA_COMPILATION()

// cudafe++ makes the queries (that are device only) return void when compiling for host, which causes host compilers
// to warn about applying [[nodiscard]] to a function that returns void.
_CCCL_DIAG_PUSH
_CCCL_DIAG_SUPPRESS_NVHPC(nodiscard_doesnt_apply)
#    if _CCCL_CUDA_COMPILER(NVCC, <, 13, 0)
_CCCL_DIAG_SUPPRESS_GCC("-Wattributes")
_CCCL_DIAG_SUPPRESS_CLANG("-Wignored-attributes")
#    endif // _CCCL_CUDA_COMPILER(NVCC, <, 13, 0)

// native hierarchy queries

template <class _Tp, class _Index, class _Exts, class _Coord>
[[nodiscard]] _CCCL_DEVICE_API hierarchy_query_result<_Tp> __hierarchy_compose_index(
  const _Exts& __exts,
  const hierarchy_query_result<_Coord>& __outer,
  const hierarchy_query_result<_Coord>& __inner) noexcept
{
  hierarchy_query_result<_Tp> __ret{};
  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < 3; ++__i)
  {
    const auto __extent = ::cuda::__hierarchy_extent_or_one(__exts, __i);
    const auto __index  = (static_cast<_Index>(__outer[__i]) * __extent) + __inner[__i];
    __ret[__i]          = static_cast<_Tp>(__index);
  }
  return __ret;
}

template <class _Unit, class _Level>
struct __index_query_native
{
  template <class _Tp>
  [[nodiscard]] _CCCL_DEVICE_API static hierarchy_query_result<_Tp> __call() noexcept
  {
    static_assert(__is_natively_reachable_hierarchy_level_v<_Unit, _Level>, "_Level must be reachable from _Unit");

    using _NextLevel       = typename _Unit::__next_native_level;
    using _Index           = __hierarchy_query_arithmetic_t<_Tp, _Level>;
    const auto __curr_exts = __extents_query_native<_Unit, _NextLevel>::template __call<::cuda::std::uint32_t>();
    const auto __next_idx  = __index_query_native<_NextLevel, _Level>::template __call<::cuda::std::uint32_t>();
    const auto __curr_idx  = __index_query_native<_Unit, _NextLevel>::template __call<::cuda::std::uint32_t>();
    return ::cuda::__hierarchy_compose_index<_Tp, _Index>(__curr_exts, __next_idx, __curr_idx);
  }
};

template <>
struct __index_query_native<thread_level, warp_level>
{
  template <class _Tp>
  [[nodiscard]] _CCCL_DEVICE_API static hierarchy_query_result<_Tp> __call() noexcept
  {
    return {static_cast<_Tp>(::cuda::ptx::get_sreg_laneid()), 0, 0};
  }
};

template <>
struct __index_query_native<thread_level, block_level>
{
  template <class _Tp>
  [[nodiscard]] _CCCL_DEVICE_API static hierarchy_query_result<_Tp> __call() noexcept
  {
    return {static_cast<_Tp>(threadIdx.x), static_cast<_Tp>(threadIdx.y), static_cast<_Tp>(threadIdx.z)};
  }
};

template <>
struct __index_query_native<warp_level, block_level>
{
  template <class _Tp>
  [[nodiscard]] _CCCL_DEVICE_API static hierarchy_query_result<_Tp> __call() noexcept
  {
    const auto __thread_rank = (((threadIdx.z * blockDim.y) + threadIdx.y) * blockDim.x) + threadIdx.x;
    return {static_cast<_Tp>(__thread_rank / 32), 0, 0};
  }
};

template <>
struct __index_query_native<block_level, cluster_level>
{
  template <class _Tp>
  [[nodiscard]] _CCCL_DEVICE_API static hierarchy_query_result<_Tp> __call() noexcept
  {
    ::dim3 __idx{0u, 0u, 0u}; // NOLINT(misc-const-correctness)
    NV_IF_TARGET(NV_PROVIDES_SM_90, (__idx = ::__clusterRelativeBlockIdx();))
    return {static_cast<_Tp>(__idx.x), static_cast<_Tp>(__idx.y), static_cast<_Tp>(__idx.z)};
  }
};

[[nodiscard]] _CCCL_DEVICE_API inline ::cuda::std::uint32_t __hierarchy_cluster_block_rank() noexcept
{
  NV_IF_ELSE_TARGET(NV_PROVIDES_SM_90, (return ::__clusterRelativeBlockRank();), (return 0;))
}

template <>
struct __index_query_native<block_level, grid_level>
{
  template <class _Tp>
  [[nodiscard]] _CCCL_DEVICE_API static hierarchy_query_result<_Tp> __call() noexcept
  {
    return {static_cast<_Tp>(blockIdx.x), static_cast<_Tp>(blockIdx.y), static_cast<_Tp>(blockIdx.z)};
  }
};

template <>
struct __index_query_native<cluster_level, grid_level>
{
  template <class _Tp>
  [[nodiscard]] _CCCL_DEVICE_API static hierarchy_query_result<_Tp> __call() noexcept
  {
    ::dim3 __idx{blockIdx}; // NOLINT(misc-const-correctness)
    NV_IF_TARGET(NV_PROVIDES_SM_90, (__idx = ::__clusterIdx();))
    return {static_cast<_Tp>(__idx.x), static_cast<_Tp>(__idx.y), static_cast<_Tp>(__idx.z)};
  }
};

// hierarchy queries

template <class _Unit, class _Level>
struct __index_query_impl
{
  template <class _Tp, bool _NativeBounds, class _Hierarchy>
  [[nodiscard]] _CCCL_DEVICE_API static hierarchy_query_result<_Tp> __call(const _Hierarchy& __hier) noexcept
  {
    static_assert(__has_bottom_unit_or_level_v<_Unit, _Hierarchy> || __is_native_hierarchy_level_v<_Unit>,
                  "_Hierarchy doesn't contain _Unit");
    static_assert(_Hierarchy::template has_level<_Level>() || __is_native_hierarchy_level_v<_Level>,
                  "_Hierarchy doesn't contain _Level");

    using _NextLevel = __next_hierarchy_level_t<_Unit, _Hierarchy>;
    if constexpr (::cuda::std::is_same_v<_Level, _NextLevel>)
    {
      using _Exts = decltype(__hier.level(_Level{}).extents());
      auto __idx  = __index_query_native<_Unit, _Level>::template __call<_Tp>();
      _CCCL_PRAGMA_UNROLL_FULL()
      for (::cuda::std::size_t __i = 0; __i < 3; ++__i)
      {
        if (::cuda::__hierarchy_static_extent_or_one<_Exts>(__i) == 1)
        {
          __idx[__i] = 0;
        }
      }
      return __idx;
    }
    else
    {
      using _Index           = __hierarchy_query_arithmetic_t<_Tp, _Level, _NativeBounds>;
      using _Local           = __hierarchy_query_arithmetic_t<_Tp, _NextLevel, _NativeBounds>;
      const auto __curr_exts = __extents_query<_Unit, _NextLevel>::template __call<_Local>(__hier);
      const auto __next_idx  = __index_query_impl<_NextLevel, _Level>::template __call<_Local, _NativeBounds>(__hier);
      const auto __curr_idx  = __index_query_impl<_Unit, _NextLevel>::template __call<_Local, _NativeBounds>(__hier);
      return ::cuda::__hierarchy_compose_index<_Tp, _Index>(__curr_exts, __next_idx, __curr_idx);
    }
  }
};

template <>
struct __index_query_impl<thread_level, warp_level>
{
  template <class _Tp, bool, class _Hierarchy>
  [[nodiscard]] _CCCL_DEVICE_API static hierarchy_query_result<_Tp> __call(const _Hierarchy&) noexcept
  {
    static_assert(__has_bottom_unit_or_level_v<thread_level, _Hierarchy>, "_Hierarchy doesn't contain thread_level");
    static_assert(_Hierarchy::template has_level<block_level>(), "_Hierarchy doesn't contain block_level");
    return __index_query_native<thread_level, warp_level>::template __call<_Tp>();
  }
};

template <class _Level>
struct __index_query_impl<warp_level, _Level>
{
  template <class _Tp, bool _NativeBounds, class _Hierarchy>
  [[nodiscard]] _CCCL_DEVICE_API static hierarchy_query_result<_Tp> __call(const _Hierarchy& __hier) noexcept
  {
    const auto __block_exts =
      __extents_query<thread_level, block_level>::template __call<::cuda::std::uint32_t>(__hier);
    const auto __thread_idx =
      __index_query_impl<thread_level, block_level>::template __call<::cuda::std::uint32_t, _NativeBounds>(__hier);
    const auto __thread_rank =
      (((__thread_idx.z * __block_exts.extent(1)) + __thread_idx.y) * __block_exts.extent(0)) + __thread_idx.x;
    const auto __warp_rank = __thread_rank / 32;

    if constexpr (::cuda::std::is_same_v<_Level, block_level>)
    {
      return {static_cast<_Tp>(__warp_rank), 0, 0};
    }
    else
    {
      const auto __thread_count = __block_exts.extent(0) * __block_exts.extent(1) * __block_exts.extent(2);
      const auto __warp_count =
        _NativeBounds ? ::cuda::__hierarchy_warps_per_block(__thread_count) : ::cuda::ceil_div(__thread_count, 32);
      using _Index          = __hierarchy_query_arithmetic_t<_Tp, _Level, _NativeBounds>;
      using _Local          = __hierarchy_query_arithmetic_t<_Tp, block_level, _NativeBounds>;
      const auto __next_idx = __index_query_impl<block_level, _Level>::template __call<_Local, _NativeBounds>(__hier);
      const auto __x        = (static_cast<_Index>(__next_idx.x) * __warp_count) + __warp_rank;
      return {static_cast<_Tp>(__x), static_cast<_Tp>(__next_idx.y), static_cast<_Tp>(__next_idx.z)};
    }
  }
};

template <class _Unit, class _Level>
struct __index_query_block_or_cluster
{
  template <class _Tp, bool _NativeBounds, class _Hierarchy>
  [[nodiscard]] _CCCL_DEVICE_API static hierarchy_query_result<_Tp> __call(const _Hierarchy& __hier) noexcept
  {
    auto __idx = __index_query_native<_Unit, _Level>::template __call<_Tp>();
    if constexpr (_NativeBounds && __has_hierarchy_levels_v<block_level, _Level, _Hierarchy>)
    {
      using _Exts = decltype(__extents_query<_Unit, _Level>::template __call<::cuda::std::size_t>(__hier));
      _CCCL_PRAGMA_UNROLL_FULL()
      for (::cuda::std::size_t __i = 0; __i < 3; ++__i)
      {
        if (::cuda::__hierarchy_static_extent_or_one<_Exts>(__i) == 1)
        {
          __idx[__i] = 0;
        }
        else if constexpr (_Hierarchy::template has_level<cluster_level>()
                           && (::cuda::std::is_same_v<_Unit, cluster_level>
                               || ::cuda::std::is_same_v<_Level, cluster_level>) )
        {
          using _ClusterExts = typename _Hierarchy::template level_desc_type<cluster_level>::extents_type;
          const auto __dim   = ::cuda::__hierarchy_static_extent_or_one<_ClusterExts>(__i);
          if (__dim != 0 && __dim != ::cuda::std::dynamic_extent)
          {
            // A static cluster extent turns a hardware coordinate query into a constant division or remainder.
            NV_IF_TARGET(
              NV_PROVIDES_SM_90, ({
                const auto __block =
                  __index_query_native<block_level, grid_level>::template __call<::cuda::std::uint32_t>();
                __idx[__i] = static_cast<_Tp>(
                  ::cuda::std::is_same_v<_Level, cluster_level> ? __block[__i] % __dim : __block[__i] / __dim);
              }))
          }
        }
      }
    }
    return __idx;
  }
};

template <>
struct __index_query_impl<block_level, cluster_level>
{
  template <class _Tp, bool _NativeBounds, class _Hierarchy>
  [[nodiscard]] _CCCL_DEVICE_API static hierarchy_query_result<_Tp> __call(const _Hierarchy& __hier) noexcept
  {
    if constexpr (_NativeBounds && __has_hierarchy_levels_v<block_level, cluster_level, _Hierarchy>)
    {
      using _Exts = typename _Hierarchy::template level_desc_type<cluster_level>::extents_type;
      if constexpr (_Exts::rank_dynamic() == 3)
      {
        return __index_query_native<block_level, cluster_level>::template __call<_Tp>();
      }
      else if constexpr (_Exts::rank() == 3)
      {
        constexpr auto __x = _Exts::static_extent(0);
        constexpr auto __y = _Exts::static_extent(1);
        constexpr auto __z = _Exts::static_extent(2);
        // A static row or plane stride lets us decode coordinates directly from the cluster block rank.
        if constexpr (__y == 1 && __z == 1)
        {
          return {__x == 1 ? _Tp{0} : static_cast<_Tp>(::cuda::__hierarchy_cluster_block_rank()), 0, 0};
        }
        else if constexpr (__x != 0 && __x != ::cuda::std::dynamic_extent
                           && (__z == 1 || (__y != 0 && __y != ::cuda::std::dynamic_extent)))
        {
          const auto __rank = ::cuda::__hierarchy_cluster_block_rank();
          const auto __row  = __rank / __x;
          return {static_cast<_Tp>(__rank % __x),
                  static_cast<_Tp>(__z == 1 ? __row : __row % __y),
                  static_cast<_Tp>(__z == 1 ? 0 : __row / __y)};
        }
      }
    }
    return __index_query_block_or_cluster<block_level, cluster_level>::template __call<_Tp, _NativeBounds>(__hier);
  }
};

template <>
struct __index_query_impl<block_level, grid_level> : __index_query_block_or_cluster<block_level, grid_level>
{};

template <>
struct __index_query_impl<cluster_level, grid_level> : __index_query_block_or_cluster<cluster_level, grid_level>
{};

template <class _Unit, class _Level>
struct __index_query : __dispatch_hierarchy_query<__index_query_impl<_Unit, _Level>>
{};

_CCCL_DIAG_POP
#  endif // _CCCL_CUDA_COMPILATION()

_CCCL_END_NAMESPACE_CUDA

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_HAS_CTK()

#endif // _CUDA___HIERARCHY_QUERIES_INDEX_H
