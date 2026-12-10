//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_EXPERIMENTAL_COOP___GROUP_GROUP_BASE_CUH
#define _CUDA_EXPERIMENTAL_COOP___GROUP_GROUP_BASE_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__hierarchy/queries/count.h>
#include <cuda/__hierarchy/queries/rank.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__fwd/span.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_integer.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/__utility/move.h>

#include <cuda/experimental/coop/__group/concepts.cuh>
#include <cuda/experimental/coop/__group/dispatch.cuh>
#include <cuda/experimental/coop/__group/mapping/apply_mapping.cuh>
#include <cuda/experimental/coop/__group/tags.cuh>
#include <cuda/experimental/coop/__group/traits.cuh>

#include <cuda/std/__cccl/prologue.h>

#ifndef _CCCL_DOXYGEN_INVOKED

namespace cuda::experimental::coop
{
// Native and coalesced groups query their boundary level within a hierarchy level.
template <class _Level, class _Hierarchy>
struct __hierarchy_group_queries
{
  template <class _Tp, class _InLevel>
  using __count_as_type _CCCL_NODEBUG = ::cuda::std::enable_if_t<__is_hierarchy_level_v<_InLevel>, _Tp>;

  template <class _Tp, class _InLevel>
  using __rank_as_type _CCCL_NODEBUG = __count_as_type<_Tp, _InLevel>;

  template <class _InLevel>
  using __count_type _CCCL_NODEBUG = __count_as_type<typename _InLevel::__product_type, _InLevel>;

  template <class _InLevel>
  using __rank_type _CCCL_NODEBUG = __count_type<_InLevel>;

  _CCCL_TEMPLATE(class _InLevel)
  _CCCL_REQUIRES(__is_hierarchy_level_v<_InLevel>)
  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t static_count(const _InLevel&)
  {
    if constexpr (::cuda::std::is_same_v<_InLevel, _Level>)
    {
      return 1;
    }
    else
    {
      return ::cuda::__static_count_query<_Level, _InLevel, _Hierarchy>();
    }
  }

  _CCCL_TEMPLATE(class _Tp, class _MappingResult, class _InLevel)
  _CCCL_REQUIRES(__is_hierarchy_level_v<_InLevel>)
  [[nodiscard]] _CCCL_DEVICE_API static constexpr _Tp
  __count_as_impl(const _MappingResult&, const _Hierarchy& __hier, const _InLevel&)
  {
    if constexpr (::cuda::std::is_same_v<_InLevel, _Level>)
    {
      return _Tp{1};
    }
    else
    {
      return __count_query<_Level, _InLevel>::template __call<_Tp>(__hier);
    }
  }

  //! @brief Returns the group rank within the level known at compile time, or @c cuda::std::dynamic_extent.
  _CCCL_TEMPLATE(class _InLevel)
  _CCCL_REQUIRES(__is_hierarchy_level_v<_InLevel>)
  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t static_rank(const _InLevel&)
  {
    return static_count(_InLevel{}) == 1 ? 0 : ::cuda::std::dynamic_extent;
  }

  _CCCL_TEMPLATE(class _Tp, class _MappingResult, class _InLevel)
  _CCCL_REQUIRES(__is_hierarchy_level_v<_InLevel>)
  [[nodiscard]] _CCCL_DEVICE_API static _Tp
  __rank_as_impl(const _MappingResult&, const _Hierarchy& __hier, const _InLevel&)
  {
    if constexpr (::cuda::std::is_same_v<_InLevel, _Level>)
    {
      return _Tp{0};
    }
    else
    {
      return __rank_query<_Level, _InLevel>::template __call<_Tp>(__hier);
    }
  }
};

// Mapped groups query their position within the parent used to create them.
template <class _ParentGroup, class _MappingResult>
struct __parent_group_queries
{
  using _Hierarchy _CCCL_NODEBUG = typename _ParentGroup::hierarchy_type;

  template <class _Tp, class _Arg>
  using __count_as_type _CCCL_NODEBUG = ::cuda::std::enable_if_t<__is_parent_group_query_v<_Arg, _ParentGroup>, _Tp>;

  template <class _Tp, class _Arg>
  using __rank_as_type _CCCL_NODEBUG = __count_as_type<_Tp, _Arg>;

  template <class _Arg>
  using __count_type _CCCL_NODEBUG = __count_as_type<typename _ParentGroup::boundary_level::__product_type, _Arg>;

  template <class _Arg>
  using __rank_type _CCCL_NODEBUG = __count_type<_Arg>;

  _CCCL_TEMPLATE(class _Arg)
  _CCCL_REQUIRES(__is_parent_group_query_v<_Arg, _ParentGroup>)
  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t static_count(const _Arg&)
  {
    return _MappingResult::static_group_count();
  }

  _CCCL_TEMPLATE(class _Tp, class _QueryMappingResult, class _Arg)
  _CCCL_REQUIRES(__is_parent_group_query_v<_Arg, _ParentGroup>)
  [[nodiscard]] _CCCL_DEVICE_API static constexpr _Tp
  __count_as_impl(const _QueryMappingResult& __mapping_result, const _Hierarchy&, const _Arg&)
  {
    return static_cast<_Tp>(__mapping_result.group_count());
  }

  //! @brief Returns the group rank within the parent known at compile time, or @c cuda::std::dynamic_extent.
  _CCCL_TEMPLATE(class _Arg)
  _CCCL_REQUIRES(__is_parent_group_query_v<_Arg, _ParentGroup>)
  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t static_rank(const _Arg&)
  {
    return _MappingResult::static_group_rank();
  }

  _CCCL_TEMPLATE(class _Tp, class _QueryMappingResult, class _Arg)
  _CCCL_REQUIRES(__is_parent_group_query_v<_Arg, _ParentGroup>)
  [[nodiscard]] _CCCL_DEVICE_API static constexpr _Tp
  __rank_as_impl(const _QueryMappingResult& __mapping_result, const _Hierarchy&, const _Arg&)
  {
    return static_cast<_Tp>(__mapping_result.group_rank());
  }
};

template <class _Derived, class _Hierarchy, class _MappingResult, class _SynchronizerInstance, class _Queries>
class __group_base : public _Queries
{
  static_assert(__group_mapping_result<_MappingResult>);

  friend _Derived;

  _Hierarchy __hier_;
  _MappingResult __mapping_result_;
  _SynchronizerInstance __synchronizer_instance_;

  _CCCL_DEVICE_API __group_base(const _Hierarchy& __hier,
                                const _MappingResult& __mapping_result,
                                const _SynchronizerInstance& __synchronizer_instance)
      : __hier_{__hier}
      , __mapping_result_{__mapping_result}
      , __synchronizer_instance_{__synchronizer_instance}
  {}

  // Construct the synchronizer from the stored mapping, which outlives the instance.
  template <class _Unit, class _ParentGroup, class _Mapping, class _Synchronizer>
  _CCCL_DEVICE_API
  __group_base(const _Unit& __unit, const _ParentGroup& __parent, _Mapping&& __mapping, _Synchronizer&& __synchronizer)
      : __hier_{__parent.hierarchy()}
      , __mapping_result_{::cuda::experimental::coop::__do_group_mapping(
          __unit, __parent, ::cuda::std::forward<_Mapping>(__mapping))}
      , __synchronizer_instance_{
          ::cuda::std::forward<_Synchronizer>(__synchronizer).make_instance(__unit, __parent, __mapping_result_)}
  {}

  _CCCL_HIDE_FROM_ABI __group_base(const __group_base&)            = default;
  _CCCL_HIDE_FROM_ABI __group_base(__group_base&&)                 = default;
  _CCCL_HIDE_FROM_ABI __group_base& operator=(const __group_base&) = default;
  _CCCL_HIDE_FROM_ABI __group_base& operator=(__group_base&&)      = default;
  _CCCL_HIDE_FROM_ABI ~__group_base()                              = default;

public:
  using hierarchy_type                             = _Hierarchy;
  using __mapping_result_type _CCCL_NODEBUG        = _MappingResult;
  using __synchronizer_instance_type _CCCL_NODEBUG = _SynchronizerInstance;

  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool provides_arrive_wait()
  {
    return _SynchronizerInstance::provides_arrive_wait();
  }

  template <class _Fn>
  _CCCL_DEVICE_API decltype(auto) dispatch(const by_group_rank_t& __tag, _Fn&& __fn) const
  {
    return ::cuda::experimental::coop::__dispatch(
      static_cast<const _Derived&>(*this), __tag, ::cuda::std::forward<_Fn>(__fn));
  }

  template <class _Fn>
  _CCCL_DEVICE_API decltype(auto) dispatch(const by_unit_count_t& __tag, _Fn&& __fn) const
  {
    return ::cuda::experimental::coop::__dispatch(
      static_cast<const _Derived&>(*this), __tag, ::cuda::std::forward<_Fn>(__fn));
  }

  [[nodiscard]] _CCCL_DEVICE_API const hierarchy_type& hierarchy() const _CCCL_LIFETIMEBOUND
  {
    return __hier_;
  }

  [[nodiscard]] _CCCL_DEVICE_API const _MappingResult& __mapping_result() const _CCCL_LIFETIMEBOUND
  {
    return __mapping_result_;
  }

  [[nodiscard]] _CCCL_DEVICE_API const _SynchronizerInstance& __synchronizer_instance() const _CCCL_LIFETIMEBOUND
  {
    return __synchronizer_instance_;
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool is_always_contiguous()
  {
    return _MappingResult::is_always_contiguous();
  }

  _CCCL_DEVICE_API void sync() const
  {
    __synchronizer_instance_.do_sync(__hier_);
  }

  _CCCL_DEVICE_API void sync(const aligned_t&) const
  {
    __synchronizer_instance_.do_sync_aligned(__hier_);
  }

  _CCCL_TEMPLATE(class _SynchronizerInstance2 = _SynchronizerInstance)
  _CCCL_REQUIRES((_SynchronizerInstance2::provides_arrive_wait()))
  [[nodiscard]] _CCCL_DEVICE_API typename _SynchronizerInstance2::arrival_token arrive() const
  {
    return __synchronizer_instance_.do_arrive(__hier_);
  }

  _CCCL_TEMPLATE(class _SynchronizerInstance2 = _SynchronizerInstance)
  _CCCL_REQUIRES((_SynchronizerInstance2::provides_arrive_wait()))
  [[nodiscard]] _CCCL_DEVICE_API typename _SynchronizerInstance2::arrival_token arrive(const aligned_t&) const
  {
    return __synchronizer_instance_.do_arrive_aligned(__hier_);
  }

  _CCCL_TEMPLATE(class _SynchronizerInstance2 = _SynchronizerInstance)
  _CCCL_REQUIRES((_SynchronizerInstance2::provides_arrive_wait()))
  _CCCL_DEVICE_API void wait(typename _SynchronizerInstance2::arrival_token&& __tok) const
  {
    __synchronizer_instance_.do_wait(__hier_, ::cuda::std::move(__tok));
  }

  _CCCL_TEMPLATE(class _SynchronizerInstance2 = _SynchronizerInstance)
  _CCCL_REQUIRES((_SynchronizerInstance2::provides_arrive_wait()))
  _CCCL_DEVICE_API void wait(const aligned_t&, typename _SynchronizerInstance2::arrival_token&& __tok) const
  {
    __synchronizer_instance_.do_wait_aligned(__hier_, ::cuda::std::move(__tok));
  }

  _CCCL_TEMPLATE(class _Tp, class _Arg)
  _CCCL_REQUIRES(::cuda::std::__cccl_is_integer_v<_Tp>)
  [[nodiscard]] _CCCL_DEVICE_API constexpr typename _Queries::template __count_as_type<_Tp, _Arg>
  count_as(const _Arg& __arg) const
  {
    return _Queries::template __count_as_impl<_Tp>(__mapping_result_, __hier_, __arg);
  }

  template <class _Arg>
  [[nodiscard]] _CCCL_DEVICE_API constexpr typename _Queries::template __count_type<_Arg> count(const _Arg& __arg) const
  {
    using _Result = typename _Queries::template __count_type<_Arg>;
    return _Queries::template __count_as_impl<_Result>(__mapping_result_, __hier_, __arg);
  }

  _CCCL_TEMPLATE(class _Tp, class _Arg)
  _CCCL_REQUIRES(::cuda::std::__cccl_is_integer_v<_Tp>)
  [[nodiscard]] _CCCL_DEVICE_API constexpr typename _Queries::template __rank_as_type<_Tp, _Arg>
  rank_as(const _Arg& __arg) const
  {
    return _Queries::template __rank_as_impl<_Tp>(__mapping_result_, __hier_, __arg);
  }

  template <class _Arg>
  [[nodiscard]] _CCCL_DEVICE_API constexpr typename _Queries::template __rank_type<_Arg> rank(const _Arg& __arg) const
  {
    using _Result = typename _Queries::template __rank_type<_Arg>;
    return _Queries::template __rank_as_impl<_Result>(__mapping_result_, __hier_, __arg);
  }
};
} // namespace cuda::experimental::coop

#endif // !_CCCL_DOXYGEN_INVOKED

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_EXPERIMENTAL_COOP___GROUP_GROUP_BASE_CUH
