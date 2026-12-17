//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/span>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <cuda/experimental/hierarchy.cuh>

#include <testing.cuh>

namespace
{
struct check_node_launch
{
  template <class Config>
  __device__ void operator()(const Config& config, unsigned grids) const
  {
    // The kernel sees the entire node, while CUDA launches just one of its grids.
    REQUIRE_DEVICE(cuda::grid.count(cudax::node, config) == grids);
    REQUIRE_DEVICE(cuda::gpu_thread.count(cudax::node, config) == grids * cuda::gpu_thread.count(cuda::grid));
    REQUIRE_DEVICE(gridDim.x == 4 && gridDim.y == 2 && gridDim.z == 1);
    REQUIRE_DEVICE(blockDim.x == 32 && blockDim.y == 2 && blockDim.z == 1);
  }
};
} // namespace

C2H_TEST("A node contains a one-dimensional range of grids", "[hierarchy][node_level]")
{
  constexpr auto local = cuda::make_hierarchy(cuda::grid_dims<4, 2>(), cuda::block_dims<32, 2>());
  constexpr auto fixed = cuda::hierarchy_add_level(local, cudax::node_dims<3>());
  constexpr auto dims  = cuda::grid.dims(cudax::node, fixed);
  static_assert(cuda::std::is_same_v<decltype(fixed)::top_level_type, cudax::node_level>);
  static_assert(dims.x == 3 && dims.y == 1 && dims.z == 1);
  static_assert(cuda::grid.static_count(cudax::node, fixed) == 3);
  static_assert(cuda::block.static_count(cudax::node, fixed) == 3 * 8);
  static_assert(cuda::gpu_thread.static_count(cudax::node, fixed) == 3 * 8 * 64);

  for (const unsigned grids : {1u, 4u})
  {
    CAPTURE(grids);
    const auto dynamic = cuda::hierarchy_add_level(local, cudax::node_dims(grids));
    static_assert(cuda::grid.static_count(cudax::node, dynamic) == cuda::std::dynamic_extent);
    static_assert(cuda::gpu_thread.static_count(cudax::node, dynamic) == cuda::std::dynamic_extent);
    static_assert(cuda::gpu_thread.static_count(cuda::grid, dynamic) == 8 * 64);
    REQUIRE(cuda::grid.count(cudax::node, dynamic) == grids);
    REQUIRE(cuda::gpu_thread.count(cudax::node, dynamic) == grids * 8 * 64);
    REQUIRE(dynamic.fragment(cuda::gpu_thread, cuda::grid) == local);
  }
}

C2H_TEST("Node counts include every block in a cluster", "[hierarchy][node_level]")
{
  constexpr auto hierarchy =
    cuda::make_hierarchy(cudax::node_dims<3>(), cuda::grid_dims<4>(), cuda::cluster_dims<2>(), cuda::block_dims<64>());
  static_assert(cuda::cluster.count(cudax::node, hierarchy) == 3 * 4);
  static_assert(cuda::block.count(cudax::node, hierarchy) == 3 * 4 * 2);
  static_assert(cuda::gpu_thread.count(cudax::node, hierarchy) == 3 * 4 * 2 * 64);
}

C2H_TEST("Node dimensions preserve the local launch shape", "[hierarchy][node_level]")
{
  const cuda::stream stream{cuda::devices[0]};
  const auto launch = [&](auto node, unsigned grids) {
    const auto config = cuda::make_config(node, cuda::grid_dims<4, 2>(), cuda::block_dims<32, 2>());
    cuda::launch(stream, config, check_node_launch{}, grids);
  };
  launch(cudax::node_dims<3>(), 3u);
  launch(cudax::node_dims(1), 1u);
  launch(cudax::node_dims(4), 4u);
  stream.sync();
}
