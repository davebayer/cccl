//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_EXPERIMENTAL_COOP___GROUP_COALESCED_GROUP_CUH
#define _CUDA_EXPERIMENTAL_COOP___GROUP_COALESCED_GROUP_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__warp/lane_mask.h>
#include <cuda/hierarchy>
#include <cuda/std/__bit/popcount.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__fwd/span.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/cstdint>

#include <cuda/experimental/coop/__group/fwd.cuh>
#include <cuda/experimental/coop/__group/group_base.cuh>
#include <cuda/experimental/coop/__group/group_view.cuh> // IWYU pragma: keep
#include <cuda/experimental/coop/__group/synchronizer/lane_synchronizer.cuh>
#include <cuda/experimental/coop/__group/traits.cuh>

#include <cuda/std/__cccl/prologue.h>

#ifndef _CCCL_DOXYGEN_INVOKED

namespace cuda::experimental::coop
{
class __coalesced_mapping_result
{
  ::cuda::device::lane_mask __lane_mask_;
  ::cuda::std::uint32_t __unit_count_;
  ::cuda::std::uint32_t __unit_rank_;

public:
  _CCCL_DEVICE_API __coalesced_mapping_result()
      : __lane_mask_{::cuda::device::lane_mask::all_active()}
      , __unit_count_{static_cast<::cuda::std::uint32_t>(::cuda::std::popcount(__lane_mask_.value()))}
      , __unit_rank_{static_cast<::cuda::std::uint32_t>(
          ::cuda::std::popcount((__lane_mask_ & ::cuda::device::lane_mask::all_less()).value()))}
  {}

  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t static_group_count()
  {
    return 1;
  }

  [[nodiscard]] _CCCL_DEVICE_API ::cuda::std::uint32_t group_count() const
  {
    return 1;
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t static_group_rank()
  {
    return 0;
  }

  [[nodiscard]] _CCCL_DEVICE_API ::cuda::std::uint32_t group_rank() const
  {
    return 0;
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool has_uniform_static_unit_count()
  {
    return true;
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t static_unit_count()
  {
    return ::cuda::std::dynamic_extent;
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t static_unit_count(::cuda::std::size_t __i)
  {
    _CCCL_ASSERT(__i < static_group_count(), "__i out of range");
    return ::cuda::std::dynamic_extent;
  }

  [[nodiscard]] _CCCL_DEVICE_API ::cuda::std::uint32_t unit_count() const
  {
    return __unit_count_;
  }

  [[nodiscard]] _CCCL_DEVICE_API ::cuda::std::uint32_t unit_rank() const
  {
    return __unit_rank_;
  }

  [[nodiscard]] _CCCL_DEVICE_API ::cuda::device::lane_mask lane_mask() const
  {
    return __lane_mask_;
  }

  [[nodiscard]] _CCCL_DEVICE_API bool is_valid() const
  {
    return true;
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool is_always_exhaustive()
  {
    return true;
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool is_always_contiguous()
  {
    return false;
  }
};

template <class _Hierarchy>
class coalesced_group
    : public __group_base<coalesced_group<_Hierarchy>,
                          _Hierarchy,
                          __coalesced_mapping_result,
                          lane_synchronizer::__synchronizer_instance,
                          __hierarchy_group_queries<warp_level, _Hierarchy>>
{
  using __base_type _CCCL_NODEBUG = typename coalesced_group::__group_base;

  _CCCL_DEVICE_API coalesced_group(const _Hierarchy& __hier, const __coalesced_mapping_result& __mapping_result)
      : __base_type{__hier, __mapping_result, {__mapping_result.lane_mask()}}
  {}

public:
  using unit_level     = thread_level;
  using boundary_level = warp_level;
  using arrival_token  = lane_synchronizer::__synchronizer_instance::arrival_token;

  _CCCL_TEMPLATE(class _HierarchyLike)
  _CCCL_REQUIRES(::cuda::std::is_same_v<_Hierarchy, __hierarchy_type_of<_HierarchyLike>>)
  _CCCL_DEVICE_API explicit coalesced_group(const _HierarchyLike& __hier_like)
      : coalesced_group{::cuda::__unpack_hierarchy_if_needed(__hier_like), __coalesced_mapping_result{}}
  {}

  // Groups can't be copied, moved nor assigned.
  coalesced_group(const coalesced_group&)            = delete;
  coalesced_group(coalesced_group&&)                 = delete;
  coalesced_group& operator=(const coalesced_group&) = delete;
  coalesced_group& operator=(coalesced_group&&)      = delete;
};

_CCCL_TEMPLATE(class _Hierarchy)
_CCCL_REQUIRES(__is_or_has_hierarchy_member_v<_Hierarchy>)
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES coalesced_group(const _Hierarchy&) -> coalesced_group<__hierarchy_type_of<_Hierarchy>>;
} // namespace cuda::experimental::coop

#endif // !_CCCL_DOXYGEN_INVOKED

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_EXPERIMENTAL_COOP___GROUP_COALESCED_GROUP_CUH
