//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_EXPERIMENTAL_COOP___GROUP_COMM_GROUP_CUH
#define _CUDA_EXPERIMENTAL_COOP___GROUP_COMM_GROUP_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS) && __has_include(<nccl_device.h>)

#  include <cuda/__coop/__group/fwd.h>
#  include <cuda/__coop/__group/mapping/mapping_result.h>
#  include <cuda/__coop/__group/tags.h>
#  include <cuda/__coop/__group/this_group.h>
#  include <cuda/__coop/__group/traits.h>
#  include <cuda/__hierarchy/hierarchy_level_base.h>
#  include <cuda/__hierarchy/queries/count.h>
#  include <cuda/__hierarchy/traits.h>
#  include <cuda/__warp/lane_mask.h>
#  include <cuda/hierarchy>
#  include <cuda/std/__atomic/order.h>
#  include <cuda/std/__concepts/concept_macros.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/cstdint>

#  include <cuda/experimental/__hierarchy/node_level.cuh>
#  include <cuda/experimental/coop/__group/fwd.cuh> // IWYU pragma: keep

#  include <nccl_device.h> // IWYU pragma: keep

#  include <nccl_device/coop.h>
#  include <nccl_device/core.h>
#  if __has_include(<nccl_device/lsa_barrier.h>)
#    include <nccl_device/lsa_barrier.h>
#  endif

#  include <cuda/std/__cccl/prologue.h>

namespace cuda::experimental::coop
{
//! @brief A group of cooperative grids in a single NCCL load/store accessible (LSA) team.
template <class _Unit, class _Boundary, class _Hierarchy>
class comm_group;

template <class _Hierarchy>
class comm_group<grid_level, node_level, _Hierarchy>
{
  static_assert(_Hierarchy::has_level(node) && _Hierarchy::has_level(grid) && _Hierarchy::has_level(block),
                "comm_group requires node, grid and block dimensions");

  // One group spans all grids on the node, in communicator rank order.
  static constexpr auto __grids_per_node = ::cuda::__static_count_query<grid_level, node_level, _Hierarchy>();
  using _GridCounts _CCCL_NODEBUG        = __uniform_static_unit_count<1, __grids_per_node>;

  const ::ncclDevComm& __comm_;
  _Hierarchy __hierarchy_;

  // Gather each grid at its root, synchronize the roots through NCCL, then release each grid.
  template <class... _Tags>
  _CCCL_DEVICE_API void __sync_impl(const _Tags&... __tags) const
  {
    const this_grid __grid{__grid_hierarchy()};
    __grid.sync(__tags...);
    if (gpu_thread.is_root_rank(__grid))
    {
      __sync_grid_roots();
    }
    __grid.sync(__tags...);
  }

public:
  using unit_level                          = grid_level;
  using boundary_level                      = node_level;
  using hierarchy_type                      = _Hierarchy;
  using arrival_token                       = disabled_arrival_token;
  using __mapping_result_type _CCCL_NODEBUG = ::cuda::__coop::__mapping_result<_GridCounts, true, true>;

  //! @brief Groups one identically shaped cooperative grid per rank. The communicator must outlive the group.
  //! @pre The launch hierarchy or configuration must specify one grid per communicator rank.
  //! @pre All ranks form one LSA team and reserve LSA barrier zero exclusively for this group.
  _CCCL_TEMPLATE(class _HierarchyLike)
  _CCCL_REQUIRES(::cuda::std::is_same_v<_Hierarchy, __hierarchy_type_of<_HierarchyLike>>)
  _CCCL_DEVICE_API explicit comm_group(
    grid_level, node_level, const ::ncclDevComm& __comm _CCCL_LIFETIMEBOUND, const _HierarchyLike& __hier_like)
      : __comm_{__comm}
      , __hierarchy_{::cuda::__unpack_hierarchy_if_needed(__hier_like)}
  {
    _CCCL_ASSERT(grid.count_as<int>(node, __hierarchy_) == __comm.nRanks, "node size must match the communicator size");
    _CCCL_ASSERT(__comm.lsaSize == __comm.nRanks, "comm_group requires a single LSA team");
  }

  comm_group(const comm_group&)            = delete;
  comm_group(comm_group&&)                 = delete;
  comm_group& operator=(const comm_group&) = delete;
  comm_group& operator=(comm_group&&)      = delete;

  //! @brief Returns the launch hierarchy, including the node dimensions.
  [[nodiscard]] _CCCL_DEVICE_API hierarchy_type hierarchy() const
  {
    return __hierarchy_;
  }

  //! @brief The grids are numbered consecutively in communicator rank order.
  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool is_always_contiguous()
  {
    return true;
  }

  //! @brief Only whole-group synchronization is supported.
  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool provides_arrive_wait()
  {
    return false;
  }

  //! @brief Synchronizes all threads of all participating grids.
  _CCCL_DEVICE_API void sync() const
  {
    __sync_impl();
  }

  //! @brief Synchronizes the group at a common synchronization statement.
  _CCCL_DEVICE_API void sync(const aligned_t& __tag) const
  {
    __sync_impl(__tag);
  }

  // Local groups reconstruct their hierarchy from CUDA built-ins, which have no node dimension.
  [[nodiscard]] _CCCL_DEVICE_API auto __grid_hierarchy() const
  {
    return __hierarchy_.fragment(gpu_thread, grid);
  }

  [[nodiscard]] _CCCL_DEVICE_API __mapping_result_type __mapping_result() const
  {
    return {1,
            0,
            static_cast<::cuda::std::uint32_t>(__comm_.nRanks),
            static_cast<::cuda::std::uint32_t>(__comm_.rank),
            ::cuda::device::lane_mask::all()};
  }

  [[nodiscard]] _CCCL_DEVICE_API const ::ncclDevComm& __comm() const
  {
    return __comm_;
  }

  // Exactly one thread per grid participates in this barrier.
  _CCCL_DEVICE_API void __sync_grid_roots() const
  {
    ::ncclLsaBarrierSession<::ncclCoopThread> __barrier{::ncclCoopThread{}, __comm_, ::ncclTeamTagLsa{}, 0};
    __barrier.sync(::ncclCoopThread{}, ::cuda::memory_order_acq_rel);
  }
};

_CCCL_TEMPLATE(class _HierarchyLike)
_CCCL_REQUIRES(
  __is_or_has_hierarchy_member_v<_HierarchyLike> _CCCL_AND(__hierarchy_type_of<_HierarchyLike>::has_level(node)))
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES comm_group(grid_level, node_level, const ::ncclDevComm&, const _HierarchyLike&)
  -> comm_group<grid_level, node_level, __hierarchy_type_of<_HierarchyLike>>;
} // namespace cuda::experimental::coop

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS) && __has_include(<nccl_device.h>)

#endif // _CUDA_EXPERIMENTAL_COOP___GROUP_COMM_GROUP_CUH
