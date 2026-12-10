//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_EXPERIMENTAL_COOP___GROUP_MAPPING_APPLY_MAPPING_CUH
#define _CUDA_EXPERIMENTAL_COOP___GROUP_MAPPING_APPLY_MAPPING_CUH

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
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__utility/declval.h>
#include <cuda/std/cstdint>

#include <cuda/experimental/coop/__group/mapping/mapping_result.cuh>
#include <cuda/experimental/coop/__group/queries.cuh>
#include <cuda/experimental/coop/__group/tags.cuh>

#include <cuda/std/__cccl/prologue.h>

#ifndef _CCCL_DOXYGEN_INVOKED

namespace cuda::experimental::coop
{
template <class _Unit, class _ParentGroup>
[[nodiscard]] _CCCL_DEVICE_API constexpr auto __make_init_group_mapping_result(const _ParentGroup& __parent_group)
{
  using _ParentMappingResult = typename _ParentGroup::__mapping_result_type;
  using _InitMappingResult   = __mapping_result<
    __uniform_static_unit_count<1, ::cuda::experimental::coop::__static_count_query_group<_Unit, _ParentGroup>()>,
    /*initial is always exhaustive*/ true,
    _ParentMappingResult::is_always_contiguous()>;

  return _InitMappingResult{
    /*initial group count*/ 1,
    /*initial group rank*/ 0,
    ::cuda::experimental::coop::__count_query_group<::cuda::std::uint32_t, _Unit>(__parent_group),
    ::cuda::experimental::coop::__rank_query_group<::cuda::std::uint32_t, _Unit>(__parent_group),
    __parent_group.__mapping_result().lane_mask()};
}

template <class _Unit, class _MappingResult>
_CCCL_DEVICE_API void __check_group_mapping_result(const _MappingResult& __mapping_result)
{
  _CCCL_ASSERT(__mapping_result.group_rank() < __mapping_result.group_count(), "invalid group rank");
  _CCCL_ASSERT(__mapping_result.unit_rank() < __mapping_result.unit_count(), "invalid unit rank");

  if constexpr (::cuda::std::is_same_v<_Unit, thread_level>)
  {
    _CCCL_ASSERT(
      (__mapping_result.lane_mask() & ::cuda::device::lane_mask::this_lane()) != ::cuda::device::lane_mask::none(),
      "invalid lane mask - this lane must be contained in the lane mask");
    _CCCL_ASSERT(static_cast<::cuda::std::uint32_t>(::cuda::std::popcount(__mapping_result.lane_mask().value()))
                   <= __mapping_result.unit_count(),
                 "invalid lane mask - too many lanes are set in the lane mask");
  }
  else
  {
    _CCCL_ASSERT(__mapping_result.lane_mask() == ::cuda::device::lane_mask::all(),
                 "invalid lane mask - must be equal to cuda::device::lane_mask::all() when _Unit is not "
                 "cuda::thread_level");
  }
}

template <class _Unit, class _ParentGroup, class _Mapping>
[[nodiscard]] _CCCL_DEVICE_API constexpr auto
__do_group_mapping(const _Unit& __unit, const _ParentGroup& __parent, _Mapping&& __mapping)
{
  const auto __init_mapping_result = ::cuda::experimental::coop::__make_init_group_mapping_result<_Unit>(__parent);
  const auto __mapping_result      = __mapping.map(__unit, __parent, __init_mapping_result);
  _CCCL_ASSERT(__mapping_result.is_valid(), "every unit must have an assigned group");
  ::cuda::experimental::coop::__check_group_mapping_result<_Unit>(__mapping_result);
  return __mapping_result;
}

template <class _Unit, class _ParentGroup, class _Mapping>
[[nodiscard]] _CCCL_DEVICE_API constexpr auto __do_group_mapping(
  const non_exhaustive_t& __non_exhaustive, const _Unit& __unit, const _ParentGroup& __parent, _Mapping&& __mapping)
{
  const auto __init_mapping_result = ::cuda::experimental::coop::__make_init_group_mapping_result<_Unit>(__parent);
  const auto __mapping_result      = __mapping.map(__non_exhaustive, __unit, __parent, __init_mapping_result);
  if (__mapping_result.is_valid())
  {
    ::cuda::experimental::coop::__check_group_mapping_result<_Unit>(__mapping_result);
  }
  return __mapping_result;
}

template <class... _Args>
using __group_mapping_result_t _CCCL_NODEBUG =
  decltype(::cuda::experimental::coop::__do_group_mapping(::cuda::std::declval<_Args>()...));
} // namespace cuda::experimental::coop

#endif // !_CCCL_DOXYGEN_INVOKED

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_EXPERIMENTAL_COOP___GROUP_MAPPING_APPLY_MAPPING_CUH
