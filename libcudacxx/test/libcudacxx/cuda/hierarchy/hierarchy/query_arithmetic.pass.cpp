//===----------------------------------------------------------------------===//
//
// Part of the libcu++ Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/hierarchy>
#include <cuda/std/cassert>
#include <cuda/std/cstdint>

#include "test_macros.h"

using cuda::std::uint32_t;
using cuda::std::uint64_t;

TEST_FUNC constexpr bool test()
{
  constexpr uint32_t grid_x = (uint32_t{1} << 24) + 1;
  constexpr auto blocks     = uint64_t{grid_x} * 65535 * 65535;
  const auto hier           = cuda::make_hierarchy(cuda::grid_dims(dim3{grid_x, 65535, 65535}), cuda::block_dims(256));
  assert(cuda::block.count_as<cuda::std::int64_t>(cuda::grid, hier) == static_cast<cuda::std::int64_t>(blocks));
  assert(cuda::gpu_thread.count_as<uint64_t>(cuda::grid, hier) == blocks * 256);
  assert(cuda::gpu_thread.extents_as<uint64_t>(cuda::grid, hier).extent(0) == uint64_t{grid_x} * 256);
  assert(cuda::warp.count_as<cuda::std::uint8_t>(cuda::block, hier) == 8);
  assert(cuda::warp.extents_as<cuda::std::uint8_t>(cuda::block, hier).extent(0) == 8);

  return true;
}

TEST_FUNC constexpr bool test_standalone(uint32_t side)
{
  const auto square = uint64_t{side} * side;
  const auto blocks = cuda::make_hierarchy<cuda::block_level>(cuda::grid_dims(dim3{1, side, side}));
  assert(cuda::block.count_as<uint64_t>(cuda::grid, blocks) == square);

  const auto width         = (uint32_t{1} << 29) + side;
  const auto block_threads = uint64_t{width} * 33;
  const auto clustered = cuda::make_hierarchy(cuda::block_dims(dim3{width, 33, 1}), cuda::cluster_dims(dim3{8, 2, 1}));
  assert(cuda::gpu_thread.count_as<uint64_t>(cuda::block, clustered) == block_threads);
  assert(cuda::gpu_thread.count_as<uint64_t>(cuda::cluster, clustered) == block_threads * 16);
  const auto dims = cuda::gpu_thread.dims_as<uint64_t>(cuda::cluster, clustered);
  assert(dims.x == uint64_t{width} * 8 && dims.y == 66 && dims.z == 1);
  const auto warps_per_block = (block_threads + 31) / 32;
  assert(cuda::warp.count_as<uint32_t>(cuda::block, clustered) == warps_per_block);
  assert(cuda::warp.extents_as<uint64_t>(cuda::cluster, clustered).extent(0) == warps_per_block * 8);

  const auto nested = cuda::make_hierarchy(cuda::block_dims<2>(), cuda::cluster_dims(8), cuda::grid_dims(width));
  assert(cuda::gpu_thread.extents_as<uint64_t>(cuda::grid, nested).extent(0) == uint64_t{width} * 16);

  // The thread count exceeds UINT64_MAX. Each xy plane leaves one thread after its complete warps.
  constexpr uint32_t edge   = (uint32_t{1} << 24) + 1;
  constexpr auto plane      = uint64_t{edge} * edge;
  const auto wide_block     = cuda::make_hierarchy(cuda::block_dims(dim3{edge, edge, side}));
  const auto expected_warps = ((plane / 32) * side) + ((side + 31) / 32);
  assert(cuda::warp.count_as<uint64_t>(cuda::block, wide_block) == expected_warps);
  constexpr auto static_block = cuda::make_hierarchy(cuda::block_dims<edge, edge, 65537>());
  static_assert(cuda::warp.static_count(cuda::block, static_block) == ((plane / 32) * 65537) + ((65537 + 31) / 32));

  constexpr auto static_hier =
    cuda::make_hierarchy(cuda::block_dims<256>(), cuda::cluster_dims<16>(), cuda::grid_dims<uint32_t{1} << 21>());
  static_assert(cuda::gpu_thread.extents_as<uint64_t>(cuda::grid, static_hier).extent(0) == (uint64_t{1} << 33));

#if _CCCL_HAS_INT128()
  constexpr uint32_t axis = uint32_t{1} << 30;
  constexpr auto cube     = cuda::make_hierarchy(cuda::block_dims<axis, axis, axis>());
  static_assert(cuda::warp.count_as<__uint128_t>(cuda::block, cube) == (__uint128_t{1} << 85));
  static_assert(cuda::warp.extents_as<__uint128_t>(cuda::block, cube).extent(0) == (__uint128_t{1} << 85));
  constexpr auto line =
    cuda::make_hierarchy(cuda::block_dims<axis>(), cuda::cluster_dims<16>(), cuda::grid_dims<axis>());
  static_assert(cuda::gpu_thread.count_as<__uint128_t>(cuda::grid, line) == (__uint128_t{1} << 64));
  static_assert(cuda::gpu_thread.extents_as<__uint128_t>(cuda::grid, line).extent(0) == (__uint128_t{1} << 64));
#endif // _CCCL_HAS_INT128()
  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());
  static_assert(test_standalone(65537));
  uint32_t side = 65537;
  DoNotOptimize(side);
  test_standalone(side);
  return 0;
}
