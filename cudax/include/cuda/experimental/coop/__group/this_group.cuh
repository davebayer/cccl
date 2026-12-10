//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_EXPERIMENTAL_COOP___GROUP_THIS_GROUP_CUH
#define _CUDA_EXPERIMENTAL_COOP___GROUP_THIS_GROUP_CUH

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
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__type_traits/always_false.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/cstdint>

#include <cuda/experimental/coop/__group/fwd.cuh>
#include <cuda/experimental/coop/__group/group_base.cuh>
#include <cuda/experimental/coop/__group/group_view.cuh> // IWYU pragma: keep
#include <cuda/experimental/coop/__group/synchronizer/level_synchronizer.cuh>
#include <cuda/experimental/coop/__group/traits.cuh>

#include <cuda/std/__cccl/prologue.h>

#ifndef _CCCL_DOXYGEN_INVOKED

namespace cuda::experimental::coop
{
template <class _Level>
struct __this_mapping_result
{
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
    return 1;
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t static_unit_count(::cuda::std::size_t __i)
  {
    _CCCL_ASSERT(__i < static_group_count(), "__i out of range");
    return 1;
  }

  [[nodiscard]] _CCCL_DEVICE_API ::cuda::std::uint32_t unit_count() const
  {
    return 1;
  }

  [[nodiscard]] _CCCL_DEVICE_API ::cuda::std::uint32_t unit_rank() const
  {
    return 0;
  }

  [[nodiscard]] _CCCL_DEVICE_API ::cuda::device::lane_mask lane_mask() const
  {
    if constexpr (::cuda::std::is_same_v<_Level, thread_level>)
    {
      return ::cuda::device::lane_mask::this_lane();
    }
    else
    {
      return ::cuda::device::lane_mask::all();
    }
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
    return true;
  }
};

template <class _Level, class _Hierarchy>
class __this_group_base
    : public __group_base<__this_group_base<_Level, _Hierarchy>,
                          _Hierarchy,
                          __this_mapping_result<_Level>,
                          level_synchronizer::__synchronizer_instance<_Level>,
                          __hierarchy_group_queries<_Level, _Hierarchy>>
{
  using __base_type _CCCL_NODEBUG = typename __this_group_base::__group_base;

  static_assert(__is_hierarchy_level_v<_Level>);
  static_assert(__is_hierarchy_v<_Hierarchy>);

public:
  using unit_level     = _Level;
  using boundary_level = _Level;
  using arrival_token  = typename level_synchronizer::__synchronizer_instance<_Level>::arrival_token;

  _CCCL_TEMPLATE(class _HierarchyLike)
  _CCCL_REQUIRES(::cuda::std::is_same_v<_Hierarchy, __hierarchy_type_of<_HierarchyLike>>)
  _CCCL_DEVICE_API __this_group_base(const _HierarchyLike& __hier_like)
      : __base_type{::cuda::__unpack_hierarchy_if_needed(__hier_like), {}, {}}
  {}

  // Groups can't be copied, moved nor assigned.
  __this_group_base(const __this_group_base&)            = delete;
  __this_group_base(__this_group_base&&)                 = delete;
  __this_group_base& operator=(const __this_group_base&) = delete;
  __this_group_base& operator=(__this_group_base&&)      = delete;
};

template <class _Hierarchy>
class this_thread : public __this_group_base<thread_level, _Hierarchy>
{
  using __base_type _CCCL_NODEBUG = __this_group_base<thread_level, _Hierarchy>;

public:
  using __base_type::__base_type;
};

_CCCL_TEMPLATE(class _Hierarchy)
_CCCL_REQUIRES(__is_or_has_hierarchy_member_v<_Hierarchy>)
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES this_thread(const _Hierarchy&) -> this_thread<__hierarchy_type_of<_Hierarchy>>;

template <class _Hierarchy>
class this_warp : public __this_group_base<warp_level, _Hierarchy>
{
  using __base_type _CCCL_NODEBUG = __this_group_base<warp_level, _Hierarchy>;

public:
  using __base_type::__base_type;
};

_CCCL_TEMPLATE(class _Hierarchy)
_CCCL_REQUIRES(__is_or_has_hierarchy_member_v<_Hierarchy>)
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES this_warp(const _Hierarchy&) -> this_warp<__hierarchy_type_of<_Hierarchy>>;

template <class _Hierarchy>
class this_block : public __this_group_base<block_level, _Hierarchy>
{
  using __base_type _CCCL_NODEBUG = __this_group_base<block_level, _Hierarchy>;

public:
  using __base_type::__base_type;
};

_CCCL_TEMPLATE(class _Hierarchy)
_CCCL_REQUIRES(__is_or_has_hierarchy_member_v<_Hierarchy>)
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES this_block(const _Hierarchy&) -> this_block<__hierarchy_type_of<_Hierarchy>>;

template <class _Hierarchy>
class this_cluster : public __this_group_base<cluster_level, _Hierarchy>
{
  using __base_type _CCCL_NODEBUG = __this_group_base<cluster_level, _Hierarchy>;

public:
  using __base_type::__base_type;
};

_CCCL_TEMPLATE(class _Hierarchy)
_CCCL_REQUIRES(__is_or_has_hierarchy_member_v<_Hierarchy>)
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES this_cluster(const _Hierarchy&) -> this_cluster<__hierarchy_type_of<_Hierarchy>>;

template <class _Hierarchy>
class this_grid : public __this_group_base<grid_level, _Hierarchy>
{
  using __base_type _CCCL_NODEBUG = __this_group_base<grid_level, _Hierarchy>;

public:
  using __base_type::__base_type;
};

_CCCL_TEMPLATE(class _Hierarchy)
_CCCL_REQUIRES(__is_or_has_hierarchy_member_v<_Hierarchy>)
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES this_grid(const _Hierarchy&) -> this_grid<__hierarchy_type_of<_Hierarchy>>;

_CCCL_TEMPLATE(class _Level, class _HierarchyLike)
_CCCL_REQUIRES(__is_hierarchy_level_v<_Level> _CCCL_AND __is_or_has_hierarchy_member_v<_HierarchyLike>)
[[nodiscard]] _CCCL_DEVICE_API auto make_this_group(const _Level&, const _HierarchyLike& __hier_like)
{
  if constexpr (::cuda::std::is_same_v<_Level, thread_level>)
  {
    return this_thread{__hier_like};
  }
  else if constexpr (::cuda::std::is_same_v<_Level, warp_level>)
  {
    return this_warp{__hier_like};
  }
  else if constexpr (::cuda::std::is_same_v<_Level, block_level>)
  {
    return this_block{__hier_like};
  }
  else if constexpr (::cuda::std::is_same_v<_Level, cluster_level>)
  {
    return this_cluster{__hier_like};
  }
  else if constexpr (::cuda::std::is_same_v<_Level, grid_level>)
  {
    return this_grid{__hier_like};
  }
  else
  {
    static_assert(::cuda::std::__always_false_v<_Level>, "unknown _Level");
  }
}
} // namespace cuda::experimental::coop

#endif // !_CCCL_DOXYGEN_INVOKED

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_EXPERIMENTAL_COOP___GROUP_THIS_GROUP_CUH
