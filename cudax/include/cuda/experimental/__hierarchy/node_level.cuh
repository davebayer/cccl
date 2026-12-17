//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_EXPERIMENTAL___HIERARCHY_NODE_LEVEL_CUH
#define _CUDA_EXPERIMENTAL___HIERARCHY_NODE_LEVEL_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_HAS_CTK()

#  include <cuda/__hierarchy/hierarchy_level_base.h>
#  include <cuda/__hierarchy/hierarchy_levels.h>
#  include <cuda/__hierarchy/level_dimensions.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__fwd/span.h>
#  include <cuda/std/__mdspan/extents.h>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

namespace cuda::experimental
{
//! @brief A hierarchy level containing one grid per participating device on a node.
struct node_level : ::cuda::hierarchy_level_base<node_level>
{
  using __product_type _CCCL_NODEBUG  = ::cuda::std::uint64_t;
  using __allowed_above _CCCL_NODEBUG = ::cuda::__allowed_levels<>;
  using __allowed_below _CCCL_NODEBUG = ::cuda::__allowed_levels<grid_level>;
};

//! @brief The node level for hierarchy and cooperative group queries.
_CCCL_GLOBAL_CONSTANT node_level node;

//! @brief Describes a node with a statically known number of grids.
template <::cuda::std::size_t _Grids>
[[nodiscard]] _CCCL_API constexpr auto node_dims() noexcept
{
  return hierarchy_level_desc<node_level, ::cuda::std::extents<unsigned, _Grids, 1, 1>>{};
}

//! @brief Describes a node with a runtime number of grids.
[[nodiscard]] _CCCL_API constexpr auto node_dims(unsigned __grids) noexcept
{
  using _Extents = ::cuda::std::extents<unsigned, ::cuda::std::dynamic_extent, 1, 1>;
  return hierarchy_level_desc<node_level, _Extents>{_Extents{__grids}};
}
} // namespace cuda::experimental

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_HAS_CTK()

#endif // _CUDA_EXPERIMENTAL___HIERARCHY_NODE_LEVEL_CUH
