//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_EXPERIMENTAL_COOP___ALGORITHM_COMM_REDUCE_CUH
#define _CUDA_EXPERIMENTAL_COOP___ALGORITHM_COMM_REDUCE_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS) && __has_include(<nccl_device.h>)

#  include <cub/detail/uninitialized.cuh>

#  include <cuda/__cmath/ceil_div.h>
#  include <cuda/__coop/__group/generic_group.h>
#  include <cuda/__coop/__group/make_group.h>
#  include <cuda/__coop/__group/mapping/take.h>
#  include <cuda/__coop/__group/synchronizer/lane_synchronizer.h>
#  include <cuda/__coop/__group/tags.h>
#  include <cuda/__coop/__group/this_group.h>
#  include <cuda/hierarchy>
#  include <cuda/std/__algorithm/min.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/optional>

#  include <cuda/experimental/__hierarchy/node_level.cuh>
#  include <cuda/experimental/__utility/result_policy.cuh>
#  include <cuda/experimental/coop/__algorithm/reduce.cuh>
#  include <cuda/experimental/coop/__group/comm_group.cuh>
#  include <cuda/experimental/coop/__group/fwd.cuh> // IWYU pragma: keep

#  include <nccl_device.h> // IWYU pragma: keep

#  include <nccl_device/core.h>

#  ifndef _CCCL_DOXYGEN_INVOKED

#    include <cuda/std/__cccl/prologue.h>

namespace cuda::experimental::coop
{
// Each local reduction returns a value only to its first thread. Restrict the warp
// to the lanes with input so partial warps need no padding or identity element.
template <class _Hierarchy, class _Tp, ::cuda::std::size_t _Np, class _RedFn>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::optional<_Tp>
__reduce_comm_warp(const _Hierarchy& __hier, unsigned __nlanes, const _Tp (&__thread_data)[_Np], _RedFn __red_fn)
{
  const this_warp<_Hierarchy> __warp{__hier};
  const auto __lanes = ::cuda::__coop::make_group<generic_group>(
    non_exhaustive, gpu_thread, __warp, take<>{__nlanes}, lane_synchronizer{});
  return ::cuda::experimental::coop::reduce(*__lanes, __thread_data, __red_fn);
}

template <class _Hierarchy, class _Tp, ::cuda::std::size_t _Np, class _RedFn>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::optional<_Tp>
__reduce_comm_block(const _Hierarchy& __hier, const _Tp (&__thread_data)[_Np], _RedFn __red_fn)
{
  // Count a partial warp even when the entire block is smaller than a warp.
  constexpr unsigned __warp_size = gpu_thread.static_count(warp);
  const auto __thread_rank       = gpu_thread.rank(block, __hier);
  const auto __nthreads          = gpu_thread.count(block, __hier);
  const auto __warp_rank         = __thread_rank / __warp_size;
  const auto __nwarps            = ::cuda::ceil_div(__nthreads, __warp_size);
  const auto __nlanes            = (::cuda::std::min) (__warp_size, __nthreads - __warp_rank * __warp_size);

  constexpr unsigned __max_warps_per_block = 1024 / __warp_size;
  alignas(_Tp) __shared__ ::cub::Uninitialized<_Tp[__max_warps_per_block]> __storage;
  auto& __warp_partials    = __storage.Alias();
  const auto __warp_result = ::cuda::experimental::coop::__reduce_comm_warp(__hier, __nlanes, __thread_data, __red_fn);
  if (__warp_result)
  {
    __warp_partials[__warp_rank] = *__warp_result;
  }
  ::__syncthreads();

  // The first warp takes one partial per lane.
  if (__thread_rank >= __nwarps)
  {
    return ::cuda::std::nullopt;
  }
  const _Tp __value[1] = {__warp_partials[__thread_rank]};
  return ::cuda::experimental::coop::__reduce_comm_warp(__hier, __nwarps, __value, __red_fn);
}

// The first warp of the grid reduces the block partials in rank order.
template <class _Hierarchy, class _Tp, class _RedFn>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::optional<_Tp>
__reduce_comm_grid(const _Hierarchy& __hier, const _Tp* __block_partials, _RedFn __red_fn)
{
  constexpr unsigned __warp_size = gpu_thread.static_count(warp);
  const auto __nblocks           = block.count_as<unsigned>(grid, __hier);
  const auto __first_warp_size   = (::cuda::std::min) (__warp_size, gpu_thread.count(block, __hier));
  const auto __nlanes            = (::cuda::std::min) (__nblocks, __first_warp_size);
  const auto __thread_rank       = gpu_thread.rank(block, __hier);
  if (block.rank(grid, __hier) != 0 || __thread_rank >= __nlanes)
  {
    return ::cuda::std::nullopt;
  }

  // Keep each lane's range contiguous and distribute leftover blocks to the lowest-ranked lanes.
  const auto __blocks_per_lane = __nblocks / __nlanes;
  const auto __remainder       = __nblocks % __nlanes;
  const auto __begin           = __blocks_per_lane * __thread_rank + (::cuda::std::min) (__thread_rank, __remainder);
  const auto __end             = __begin + __blocks_per_lane + (__thread_rank < __remainder);

  _Tp __value[1] = {__block_partials[__begin]};
  for (auto __i = __begin + 1; __i < __end; ++__i)
  {
    __value[0] = __red_fn(__value[0], __block_partials[__i]);
  }
  return ::cuda::experimental::coop::__reduce_comm_warp(__hier, __nlanes, __value, __red_fn);
}

// The root starts with its local result and folds in the remaining grids in rank order.
template <bool _Broadcasted, class _Tp, class _RedFn>
[[nodiscard]] _CCCL_DEVICE_API _Tp
__reduce_comm_node(const ::ncclDevComm& __comm, ::ncclDevResourceHandle_t __scratch, _Tp __result, _RedFn& __red_fn)
{
  for (int __peer = 1; __peer < __comm.nRanks; ++__peer)
  {
    const auto* __peer_result = static_cast<const _Tp*>(::ncclGetResourceBufferLsaPointer(__comm, __scratch, __peer));
    __result                  = __red_fn(__result, *__peer_result);
  }

  if constexpr (_Broadcasted)
  {
    for (int __peer = 0; __peer < __comm.nRanks; ++__peer)
    {
      auto* __peer_result = static_cast<_Tp*>(::ncclGetResourceBufferLsaPointer(__comm, __scratch, __peer));
      *__peer_result      = __result;
    }
  }
  return __result;
}

template <bool _Broadcasted, class _Hierarchy, class _Tp, ::cuda::std::size_t _Np, class _RedFn>
[[nodiscard]] _CCCL_DEVICE_API auto __reduce_comm(
  const comm_group<grid_level, node_level, _Hierarchy>& __group,
  const _Tp (&__thread_data)[_Np],
  _RedFn __red_fn,
  ::ncclDevResourceHandle_t __scratch)
{
  const auto& __comm = __group.__comm();
  const auto __hier  = __group.__grid_hierarchy();
  const this_grid __grid{__hier};
  auto* const __block_partials = static_cast<_Tp*>(::ncclGetResourceBufferLocalPointer(__comm, __scratch));

  const auto __block_result = ::cuda::experimental::coop::__reduce_comm_block(__hier, __thread_data, __red_fn);
  if (__block_result)
  {
    __block_partials[block.rank(grid, __hier)] = *__block_result;
  }
  __grid.sync(aligned);

  const auto __grid_result = ::cuda::experimental::coop::__reduce_comm_grid(__hier, __block_partials, __red_fn);
  ::cuda::std::optional<_Tp> __node_result;
  if (__grid_result)
  {
    // Each grid root publishes its result in slot zero before rank zero reads the peer buffers.
    __block_partials[0] = *__grid_result;
    __group.__sync_grid_roots();

    if (grid.is_root_rank(__group))
    {
      __node_result =
        ::cuda::experimental::coop::__reduce_comm_node<_Broadcasted>(__comm, __scratch, *__grid_result, __red_fn);
    }

    // Finish all peer accesses before releasing the other threads in each grid.
    __group.__sync_grid_roots();
  }
  __grid.sync(aligned);

  if constexpr (_Broadcasted)
  {
    // Every local thread must read the broadcast value before the next reduction reuses slot zero.
    const auto __value = __block_partials[0];
    __grid.sync(aligned);
    return __value;
  }
  else
  {
    return __node_result;
  }
}

//! @brief Reduces all thread inputs across the node. Only thread zero of rank zero receives the result.
//! @pre Each rank reserves a symmetric NCCL resource buffer with one aligned @c _Tp per local block.
//!      All threads call the collective in the same order with the corresponding buffer handle.
template <class _Hierarchy, class _Tp, ::cuda::std::size_t _Np, class _RedFn>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::optional<_Tp>
reduce(const comm_group<grid_level, node_level, _Hierarchy>& __group,
       const _Tp (&__thread_data)[_Np],
       _RedFn __red_fn,
       ::ncclDevResourceHandle_t __scratch)
{
  return ::cuda::experimental::coop::__reduce_comm<false>(__group, __thread_data, __red_fn, __scratch);
}

//! @brief Reduces all thread inputs across the node and returns the result to every thread.
//! @pre The same buffer and participation requirements apply as for the root-only overload.
template <class _Hierarchy, class _Tp, ::cuda::std::size_t _Np, class _RedFn>
[[nodiscard]] _CCCL_DEVICE_API _Tp reduce(
  broadcasted_t,
  const comm_group<grid_level, node_level, _Hierarchy>& __group,
  const _Tp (&__thread_data)[_Np],
  _RedFn __red_fn,
  ::ncclDevResourceHandle_t __scratch)
{
  return ::cuda::experimental::coop::__reduce_comm<true>(__group, __thread_data, __red_fn, __scratch);
}
} // namespace cuda::experimental::coop

#    include <cuda/std/__cccl/epilogue.h>

#  endif // !_CCCL_DOXYGEN_INVOKED

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS) && __has_include(<nccl_device.h>)

#endif // _CUDA_EXPERIMENTAL_COOP___ALGORITHM_COMM_REDUCE_CUH
