//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___HIERARCHY_QUERIES_RANK_H
#define _CUDA___HIERARCHY_QUERIES_RANK_H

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
#  include <cuda/__hierarchy/queries/count.h>
#  include <cuda/__hierarchy/queries/extents.h>
#  include <cuda/__hierarchy/queries/index.h>
#  include <cuda/__hierarchy/traits.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__type_traits/conditional.h>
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

template <class _Index, bool _GridOfBlocksOrClusters, class _Exts, class _Coord>
[[nodiscard]] _CCCL_DEVICE_API
_Index __hierarchy_linear_rank(const _Exts& __exts, const hierarchy_query_result<_Coord>& __idx, _Index __rank) noexcept
{
  if constexpr (_GridOfBlocksOrClusters && _Exts::rank() == 3)
  {
    using ::cuda::std::uint32_t;

    // The rank in the yz plane fits in 32 bits even at the maximum grid dimensions.
    const auto __x_extent = static_cast<uint32_t>(__exts.extent(0));
    const auto __yz =
      (static_cast<uint32_t>(__idx.z) * static_cast<uint32_t>(__exts.extent(1))) + static_cast<uint32_t>(__idx.y);
    return (static_cast<_Index>(__yz) * __x_extent) + __idx.x;
  }
  else
  {
    constexpr auto __ndims = _Exts::rank();
    _CCCL_PRAGMA_UNROLL_FULL()
    for (::cuda::std::size_t __i = 0; __i < __ndims; ++__i)
    {
      __rank = (__rank * __exts.extent(__ndims - __i - 1)) + __idx[__ndims - __i - 1];
    }
    return __rank;
  }
}

template <class _Unit, class _Level>
struct __rank_query_impl;

template <class _Unit, class _Level, bool _Native>
struct __rank_query_sources
{
  template <template <class, class> class _NativeQuery, template <class, class> class _DescriptorQuery>
  using __select _CCCL_NODEBUG =
    ::cuda::std::conditional_t<_Native, _NativeQuery<_Unit, _Level>, _DescriptorQuery<_Unit, _Level>>;
  using __rank _CCCL_NODEBUG    = __select<__rank_query_native, __rank_query_impl>;
  using __index _CCCL_NODEBUG   = __select<__index_query_native, __index_query_impl>;
  using __extents _CCCL_NODEBUG = __select<__extents_query_native, __extents_query>;
  using __count _CCCL_NODEBUG   = __select<__count_query_native, __count_query>;
};

// A descriptor rank or index inherits the bounds selected for its enclosing query.
template <class _Tp, bool _NativeBounds, class _Query, class... _Hierarchy>
[[nodiscard]] _CCCL_DEVICE_API auto __rank_subquery(const _Hierarchy&... __hier) noexcept
{
  if constexpr (sizeof...(_Hierarchy) == 0)
  {
    return _Query::template __call<_Tp>();
  }
  else
  {
    return _Query::template __call<_Tp, _NativeBounds>(__hier...);
  }
}

template <class _Tp, class _Unit, class _NextLevel, class _Level, bool _NativeBounds, class... _Hierarchy>
[[nodiscard]] _CCCL_DEVICE_API _Tp __rank_query_generic(const _Hierarchy&... __hier) noexcept
{
  using ::cuda::std::uint32_t;
  constexpr bool __native   = sizeof...(_Hierarchy) == 0;
  constexpr bool __adjacent = ::cuda::std::is_same_v<_Level, _NextLevel>;
  using _Index              = __hierarchy_query_arithmetic_t<_Tp, _Level, _NativeBounds>;
  using _Inner              = __rank_query_sources<_Unit, _NextLevel, __native>;
  using _Outer              = __rank_query_sources<_NextLevel, _Level, __native>;

  if constexpr (!__adjacent && sizeof(_Index) > sizeof(uint32_t))
  {
    // Compute the inner rank and count at their own width before composing the wide rank.
    using _Local       = __hierarchy_query_arithmetic_t<_Index, _NextLevel, _NativeBounds>;
    const auto __rank  = ::cuda::__rank_subquery<_Local, _NativeBounds, typename _Inner::__rank>(__hier...);
    const auto __count = _Inner::__count::template __call<_Local>(__hier...);
    const auto __outer = ::cuda::__rank_subquery<_Index, _NativeBounds, typename _Outer::__rank>(__hier...);
    return static_cast<_Tp>((__outer * __count) + __rank);
  }
  else
  {
    using _Coord      = ::cuda::std::conditional_t<__native, uint32_t, _Index>;
    const auto __exts = _Inner::__extents::template __call<_Coord>(__hier...);
    const auto __idx  = ::cuda::__rank_subquery<_Coord, _NativeBounds, typename _Inner::__index>(__hier...);
    _Index __outer    = 0;
    if constexpr (!__adjacent)
    {
      __outer = ::cuda::__rank_subquery<_Index, _NativeBounds, typename _Outer::__rank>(__hier...);
    }
    constexpr bool __grid = __adjacent && _NativeBounds && ::cuda::std::is_same_v<_Level, grid_level>;
    return static_cast<_Tp>(::cuda::__hierarchy_linear_rank<_Index, __grid>(__exts, __idx, __outer));
  }
}

// native hierarchy queries

template <class _Unit, class _Level>
struct __rank_query_native
{
  template <class _Tp>
  [[nodiscard]] _CCCL_DEVICE_API static _Tp __call() noexcept
  {
    using _NextLevel = typename _Unit::__next_native_level;
    return ::cuda::__rank_query_generic<_Tp, _Unit, _NextLevel, _Level, true>();
  }
};

template <>
struct __rank_query_native<thread_level, warp_level>
{
  template <class _Tp>
  [[nodiscard]] _CCCL_DEVICE_API static _Tp __call() noexcept
  {
    return static_cast<_Tp>(::cuda::ptx::get_sreg_laneid());
  }
};

template <>
struct __rank_query_native<block_level, cluster_level>
{
  template <class _Tp>
  [[nodiscard]] _CCCL_DEVICE_API static _Tp __call() noexcept
  {
    return static_cast<_Tp>(::cuda::__hierarchy_cluster_block_rank());
  }
};

template <>
struct __rank_query_native<block_level, grid_level>
{
  template <class _Tp>
  [[nodiscard]] _CCCL_DEVICE_API static _Tp __call() noexcept
  {
    using _Index         = __hierarchy_query_arithmetic_t<_Tp, grid_level>;
    const ::uint3 __dims = gridDim;
    const auto __yz      = (blockIdx.z * __dims.y) + blockIdx.y;
    return static_cast<_Tp>((static_cast<_Index>(__yz) * __dims.x) + blockIdx.x);
  }
};

// hierarchy queries

template <class _Unit, class _Level>
struct __rank_query_impl
{
  template <class _Tp, bool _NativeBounds, class _Hierarchy>
  [[nodiscard]] _CCCL_DEVICE_API static _Tp __call(const _Hierarchy& __hier) noexcept
  {
    using _NextLevel = __next_hierarchy_level_t<_Unit, _Hierarchy>;
    return ::cuda::__rank_query_generic<_Tp, _Unit, _NextLevel, _Level, _NativeBounds>(__hier);
  }
};

template <>
struct __rank_query_impl<thread_level, warp_level>
{
  template <class _Tp, bool _NativeBounds, class _Hierarchy>
  [[nodiscard]] _CCCL_DEVICE_API static _Tp __call(const _Hierarchy& __hier) noexcept
  {
    return __index_query_impl<thread_level, warp_level>::template __call<_Tp, _NativeBounds>(__hier).x;
  }
};

template <class _Level>
struct __rank_query_impl<warp_level, _Level>
{
  template <class _Tp, bool _NativeBounds, class _Hierarchy>
  [[nodiscard]] _CCCL_DEVICE_API static _Tp __call(const _Hierarchy& __hier) noexcept
  {
    if constexpr (_NativeBounds && !::cuda::std::is_same_v<_Level, block_level>)
    {
      using _Index         = __hierarchy_query_arithmetic_t<_Tp, _Level>;
      const auto __exts    = ::cuda::__hierarchy_warp_block_extents(__hier);
      const auto __threads = ::cuda::__hierarchy_extents_product<::cuda::std::uint32_t>(__exts);
      const auto __warps   = ::cuda::__hierarchy_warps_per_block(__threads);
      const auto __warp =
        __index_query_impl<warp_level, block_level>::template __call<::cuda::std::uint32_t, _NativeBounds>(__hier).x;
      const auto __block = __rank_query_impl<block_level, _Level>::template __call<_Index, _NativeBounds>(__hier);
      return static_cast<_Tp>((__block * __warps) + __warp);
    }
    else
    {
      return ::cuda::__rank_query_generic<_Tp, warp_level, block_level, _Level, _NativeBounds>(__hier);
    }
  }
};

template <>
struct __rank_query_impl<block_level, cluster_level>
{
  template <class _Tp, bool _NativeBounds, class _Hierarchy>
  [[nodiscard]] _CCCL_DEVICE_API static _Tp __call(const _Hierarchy&) noexcept
  {
    if constexpr (_NativeBounds && __has_hierarchy_levels_v<block_level, cluster_level, _Hierarchy>)
    {
      if constexpr (::cuda::__static_count_query<block_level, cluster_level, _Hierarchy>() == 1)
      {
        return 0;
      }
    }
    return __rank_query_native<block_level, cluster_level>::template __call<_Tp>();
  }
};

template <>
struct __rank_query_impl<block_level, grid_level>
{
  template <class _Tp, bool _NativeBounds, class _Hierarchy>
  [[nodiscard]] _CCCL_DEVICE_API static _Tp __call(const _Hierarchy& __hier) noexcept
  {
    if constexpr (_NativeBounds && __has_hierarchy_levels_v<block_level, grid_level, _Hierarchy>)
    {
      using _Exts = decltype(__extents_query<block_level, grid_level>::template __call<::cuda::std::size_t>(__hier));
      if constexpr (_Exts::rank_dynamic() < _Exts::rank())
      {
        return ::cuda::__rank_query_generic<_Tp, block_level, grid_level, grid_level, _NativeBounds>(__hier);
      }
    }
    return __rank_query_native<block_level, grid_level>::template __call<_Tp>();
  }
};

template <>
struct __rank_query_impl<cluster_level, grid_level>
{
  template <class _Tp, bool _NativeBounds, class _Hierarchy>
  [[nodiscard]] _CCCL_DEVICE_API static _Tp __call(const _Hierarchy& __hier) noexcept
  {
    return ::cuda::__rank_query_generic<_Tp, cluster_level, grid_level, grid_level, _NativeBounds>(__hier);
  }
};

template <class _Unit, class _Level>
struct __rank_query : __dispatch_hierarchy_query<__rank_query_impl<_Unit, _Level>>
{};

_CCCL_DIAG_POP
#  endif // _CCCL_CUDA_COMPILATION()

_CCCL_END_NAMESPACE_CUDA

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_HAS_CTK()

#endif // _CUDA___HIERARCHY_QUERIES_RANK_H
