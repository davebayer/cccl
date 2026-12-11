//===----------------------------------------------------------------------===//
//
// Part of the libcu++ Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: nvrtc
// The host checks the ranks produced by the kernel.

// UNSUPPORTED: force-tile
// This test uses SIMT thread coordinates.

#include <cuda/hierarchy>
#include <cuda/std/cassert>
#include <cuda/std/cstdint>

#include <nv/target>

#include <cuda_runtime.h>

constexpr dim3 rank_block_dims{4, 3, 2};
__device__ cuda::std::uint64_t thread_ranks[rank_block_dims.x * rank_block_dims.y * rank_block_dims.z];

__global__ void store_thread_ranks()
{
  constexpr auto hier =
    cuda::make_hierarchy(cuda::block_dims<rank_block_dims.x, rank_block_dims.y, rank_block_dims.z>());
  const auto slot    = (((threadIdx.z * blockDim.y) + threadIdx.y) * blockDim.x) + threadIdx.x;
  thread_ranks[slot] = cuda::gpu_thread.rank_as<cuda::std::uint64_t>(cuda::block, hier);
}

void test()
{
  store_thread_ranks<<<1, rank_block_dims>>>();
  decltype(thread_ranks) ranks{};
  assert(cudaMemcpyFromSymbol(ranks, thread_ranks, sizeof(ranks)) == cudaSuccess);
  cuda::std::uint64_t expected = 0;
  for (const auto rank : ranks)
  {
    assert(rank == expected);
    ++expected;
  }
}

int main(int, char**)
{
  NV_IF_TARGET(NV_IS_HOST, (test();))
  return 0;
}
