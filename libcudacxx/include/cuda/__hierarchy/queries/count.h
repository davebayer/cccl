//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___HIERARCHY_QUERIES_COUNT_H
#define _CUDA___HIERARCHY_QUERIES_COUNT_H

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
#  include <cuda/__hierarchy/queries/extents.h>
#  include <cuda/__hierarchy/traits.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__fwd/span.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/__type_traits/make_unsigned.h>
#  include <cuda/std/__utility/declval.h>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA

template <class _Unit, class _Level>
inline constexpr bool __count_via_block_v =
  (::cuda::std::is_same_v<_Unit, thread_level> || ::cuda::std::is_same_v<_Unit, warp_level>)
  && (::cuda::std::is_same_v<_Level, cluster_level> || ::cuda::std::is_same_v<_Level, grid_level>);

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
struct __count_query_native
{
  template <class _Tp>
  [[nodiscard]] _CCCL_DEVICE_API static _Tp __call() noexcept
  {
    using _Index = __hierarchy_query_arithmetic_t<_Tp, _Level>;
    if constexpr (__count_via_block_v<_Unit, _Level>)
    {
      const auto __per_block = __count_query_native<_Unit, block_level>::template __call<::cuda::std::uint32_t>();
      if constexpr (::cuda::std::is_same_v<_Level, grid_level>)
      {
        // Even a full block times gridDim.y fits in 32 bits.
        const auto __column = __per_block * gridDim.y;
        return static_cast<_Tp>(static_cast<_Index>(__column) * gridDim.z * gridDim.x);
      }
      else
      {
        const auto __blocks = __count_query_native<block_level, _Level>::template __call<_Index>();
        const auto __count  = __blocks * __per_block;
        return static_cast<_Tp>(__count);
      }
    }
    else
    {
      const auto __exts = __extents_query_native<_Unit, _Level>::template __call<::cuda::std::uint32_t>();
      if constexpr (::cuda::std::is_same_v<_Level, grid_level>)
      {
        // Both gridDim.y and gridDim.z are at most 65535.
        const auto __yz = __exts.extent(2) * __exts.extent(1);
        return static_cast<_Tp>(static_cast<_Index>(__yz) * __exts.extent(0));
      }
      else
      {
        return static_cast<_Tp>(::cuda::__hierarchy_extents_product<_Index>(__exts));
      }
    }
  }
};

template <>
struct __count_query_native<block_level, cluster_level>
{
  template <class _Tp>
  [[nodiscard]] _CCCL_DEVICE_API static _Tp __call() noexcept
  {
    ::cuda::std::uint32_t __count = 1; // NOLINT(misc-const-correctness)
    NV_IF_TARGET(NV_PROVIDES_SM_90, (__count = ::__clusterSizeInBlocks();))
    return static_cast<_Tp>(__count);
  }
};

// native static hierarchy queries

template <class _Unit, class _Level>
[[nodiscard]] _CCCL_API constexpr ::cuda::std::size_t __static_count_query_native() noexcept
{
  if constexpr (::cuda::std::is_same_v<_Unit, thread_level> && ::cuda::std::is_same_v<_Level, warp_level>)
  {
    return 32;
  }
  else
  {
    return ::cuda::std::dynamic_extent;
  }
}

_CCCL_DIAG_POP
#  endif // _CCCL_CUDA_COMPILATION()

// hierarchy queries

template <class _Unit, class _Level>
struct __count_query
{
  template <class _Tp, class _Hierarchy>
  [[nodiscard]] _CCCL_API static constexpr _Tp __call(const _Hierarchy& __hier) noexcept
  {
    using _Index = ::cuda::std::make_unsigned_t<__hierarchy_promote_t<_Tp>>;
    if constexpr (::cuda::std::is_same_v<_Unit, warp_level>)
    {
      const auto __exts  = ::cuda::__hierarchy_warp_block_extents(__hier);
      const auto __warps = ::cuda::__hierarchy_descriptor_warp_count<::cuda::std::make_unsigned_t<_Tp>>(__exts);
      if constexpr (::cuda::std::is_same_v<_Level, block_level>)
      {
        return static_cast<_Tp>(__warps);
      }
      else
      {
        const auto __blocks = __count_query<block_level, _Level>::template __call<_Index>(__hier);
        return static_cast<_Tp>(__blocks * __warps);
      }
    }
    else
    {
      const auto __exts = __extents_query<_Unit, _Level>::template __call<_Index>(__hier);
      return static_cast<_Tp>(::cuda::__hierarchy_extents_product<_Index>(__exts));
    }
  }
};

// static hierarchy queries

template <class _Unit, class _Level, class _Hierarchy>
[[nodiscard]] _CCCL_API constexpr ::cuda::std::size_t __static_count_query() noexcept
{
  using _Exts =
    decltype(__extents_query<_Unit, _Level>::template __call<::cuda::std::size_t>(::cuda::std::declval<_Hierarchy>()));

  if constexpr (_Exts::rank_dynamic() == 0)
  {
    return ::cuda::__hierarchy_extents_product<::cuda::std::size_t>(_Exts{});
  }
  else
  {
    return ::cuda::std::dynamic_extent;
  }
}

_CCCL_END_NAMESPACE_CUDA

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_HAS_CTK()

#endif // _CUDA___HIERARCHY_QUERIES_COUNT_H
