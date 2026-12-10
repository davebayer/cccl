//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_EXPERIMENTAL_COOP___GROUP_VIRTUAL_GROUP_CUH
#define _CUDA_EXPERIMENTAL_COOP___GROUP_VIRTUAL_GROUP_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/hierarchy>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__utility/forward.h>

#include <cuda/experimental/coop/__group/concepts.cuh>
#include <cuda/experimental/coop/__group/fwd.cuh>
#include <cuda/experimental/coop/__group/group_base.cuh>
#include <cuda/experimental/coop/__group/group_view.cuh>
#include <cuda/experimental/coop/__group/mapping/apply_mapping.cuh>
#include <cuda/experimental/coop/__group/traits.cuh>

#include <cuda/std/__cccl/prologue.h>

#ifndef _CCCL_DOXYGEN_INVOKED

namespace cuda::experimental::coop
{
template <class _Unit, class _ParentGroup, class _MappingResult>
class virtual_group
    : public __group_base<virtual_group<_Unit, _ParentGroup, _MappingResult>,
                          typename _ParentGroup::hierarchy_type,
                          _MappingResult,
                          typename _ParentGroup::__synchronizer_instance_type,
                          __parent_group_queries<_ParentGroup, _MappingResult>>
{
  using __base_type _CCCL_NODEBUG = typename virtual_group::__group_base;

  static_assert(__is_hierarchy_level_v<_Unit>);
  static_assert(group<_ParentGroup>);
  static_assert(::cuda::std::is_same_v<_ParentGroup, __viewed_group_t<_ParentGroup>>,
                "the parent group must not be a group_view");
  static_assert(__unit_same_as_or_below_v<_Unit, typename _ParentGroup::unit_level>,
                "unit_level must be same as or below _ParentGroup's unit_level");

public:
  using unit_level     = _Unit;
  using boundary_level = typename _ParentGroup::boundary_level;
  using arrival_token  = typename _ParentGroup::arrival_token;

  _CCCL_TEMPLATE(class _Mapping)
  _CCCL_REQUIRES(::cuda::std::is_same_v<_MappingResult, __group_mapping_result_t<_Unit, _ParentGroup, _Mapping>>)
  _CCCL_DEVICE_API explicit virtual_group(
    const _Unit& __unit, const _ParentGroup& __parent _CCCL_LIFETIMEBOUND, _Mapping&& __mapping)
      : __base_type{
          __parent.hierarchy(),
          ::cuda::experimental::coop::__do_group_mapping(__unit, __parent, ::cuda::std::forward<_Mapping>(__mapping)),
          __parent.__synchronizer_instance()}
  {
    _CCCL_ASSERT(this->__mapping_result_.is_valid(), "virtual_group requires all units to be part of the group");
  }

  _CCCL_TEMPLATE(class _ParentUnit, class _ParentMappingResult, class _Mapping)
  _CCCL_REQUIRES(::cuda::std::is_same_v<
                 _MappingResult,
                 __group_mapping_result_t<_Unit, group_view<_ParentUnit, _ParentGroup, _ParentMappingResult>, _Mapping>>)
  _CCCL_DEVICE_API explicit virtual_group(const _Unit& __unit,
                                          const group_view<_ParentUnit, _ParentGroup, _ParentMappingResult>& __parent,
                                          _Mapping&& __mapping)
      : __base_type{
          __parent.hierarchy(),
          ::cuda::experimental::coop::__do_group_mapping(__unit, __parent, ::cuda::std::forward<_Mapping>(__mapping)),
          __parent.__synchronizer_instance()}
  {
    _CCCL_ASSERT(this->__mapping_result_.is_valid(), "virtual_group requires all units to be part of the group");
  }

  // Groups can't be copied, moved nor assigned.
  virtual_group(const virtual_group&)            = delete;
  virtual_group(virtual_group&&)                 = delete;
  virtual_group& operator=(const virtual_group&) = delete;
  virtual_group& operator=(virtual_group&&)      = delete;
};

_CCCL_TEMPLATE(class _Unit,
               class _ParentGroup,
               class _Mapping,
               class _MappingResult = __group_mapping_result_t<_Unit, _ParentGroup, _Mapping>)
_CCCL_REQUIRES(__is_hierarchy_level_v<_Unit> _CCCL_AND group<_ParentGroup> _CCCL_AND
                 __unit_same_as_or_below_v<_Unit, typename _ParentGroup::unit_level>)
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES virtual_group(const _Unit&, const _ParentGroup&, _Mapping&&)
  -> virtual_group<_Unit, _ParentGroup, _MappingResult>;

_CCCL_TEMPLATE(class _Unit,
               class _ParentUnit,
               class _ParentGroup,
               class _ParentMappingResult,
               class _Mapping,
               class _MappingResult =
                 __group_mapping_result_t<_Unit, group_view<_ParentUnit, _ParentGroup, _ParentMappingResult>, _Mapping>)
_CCCL_REQUIRES(__is_hierarchy_level_v<_Unit> _CCCL_AND __unit_same_as_or_below_v<_Unit, _ParentUnit>)
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES
virtual_group(const _Unit&, const group_view<_ParentUnit, _ParentGroup, _ParentMappingResult>&, _Mapping&&)
  -> virtual_group<_Unit, _ParentGroup, _MappingResult>;
} // namespace cuda::experimental::coop

#endif // !_CCCL_DOXYGEN_INVOKED

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_EXPERIMENTAL_COOP___GROUP_VIRTUAL_GROUP_CUH
