//===----------------------------------------------------------------------===//
//
// Part of libcu++ in the CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/hierarchy>
#include <cuda/std/cstdint>

using cuda::std::int64_t;
using cuda::std::uint16_t;
using cuda::std::uint32_t;
using cuda::std::uint64_t;
using cuda::std::uint8_t;

extern "C" __global__ void static_warp_count_in_oversized_block(uint64_t* out)
{
  constexpr auto side = (uint32_t{1} << 31) + 1;
  constexpr auto h    = cuda::make_hierarchy(cuda::block_dims<side, side, 4>());
  // The block contains 2^64 + 2^34 + 4 threads, including a final partial warp.
  constexpr auto expected = (uint64_t{1} << 59) + (uint64_t{1} << 29) + 1;
  *out                    = cuda::warp.count_as<uint64_t>(cuda::block, h) - expected;
}

extern "C" __global__ void native_thread_count_in_block(uint64_t* out)
{
  *out = cuda::gpu_thread.count_as<uint64_t>(cuda::block);
}

extern "C" __global__ void dynamic_thread_count_in_block(int64_t* out, dim3 threads)
{
  const auto h = cuda::make_hierarchy(cuda::block_dims(threads));
  *out         = cuda::gpu_thread.count_as<int64_t>(cuda::block, h);
}

extern "C" __global__ void dynamic_warp_count_in_block(uint8_t* out, dim3 threads)
{
  const auto h = cuda::make_hierarchy(cuda::block_dims(threads));
  *out         = cuda::warp.count_as<uint8_t>(cuda::block, h);
}

extern "C" __global__ void dynamic_warp_count_in_block_u32(uint32_t* out, dim3 threads)
{
  const auto h = cuda::make_hierarchy(cuda::block_dims(threads));
  *out         = cuda::warp.count_as<uint32_t>(cuda::block, h);
}

extern "C" __global__ void dynamic_warp_count_in_block_u64(uint64_t* out, dim3 threads)
{
  const auto h = cuda::make_hierarchy(cuda::block_dims(threads));
  *out         = cuda::warp.count_as<uint64_t>(cuda::block, h);
}

extern "C" __global__ void native_warp_count_in_block(uint64_t* out)
{
  *out = cuda::warp.count_as<uint64_t>(cuda::block);
}

extern "C" __global__ void native_block_count_in_cluster(uint16_t* out)
{
  *out = cuda::block.count_as<uint16_t>(cuda::cluster);
}

extern "C" __global__ void native_thread_count_in_cluster(uint64_t* out)
{
  *out = cuda::gpu_thread.count_as<uint64_t>(cuda::cluster);
}

extern "C" __global__ void native_thread_count_in_grid(uint64_t* out)
{
  *out = cuda::gpu_thread.count_as<uint64_t>(cuda::grid);
}

extern "C" __global__ void native_block_count_in_grid_u32(uint32_t* out)
{
  *out = cuda::block.count_as<uint32_t>(cuda::grid);
}

extern "C" __global__ void native_block_count_in_grid_u64(uint64_t* out)
{
  *out = cuda::block.count_as<uint64_t>(cuda::grid);
}

extern "C" __global__ void dynamic_block_count_in_grid(uint64_t* out, dim3 blocks)
{
  const auto h = cuda::make_hierarchy(cuda::grid_dims(blocks));
  *out         = cuda::block.count_as<uint64_t>(cuda::grid, h);
}

extern "C" __global__ void dynamic_thread_count_in_grid(uint64_t* out, dim3 clusters, dim3 blocks, dim3 threads)
{
  const auto h = cuda::make_hierarchy(cuda::grid_dims(clusters), cuda::cluster_dims(blocks), cuda::block_dims(threads));
  *out         = cuda::gpu_thread.count_as<uint64_t>(cuda::grid, h);
}

extern "C" __global__ void mixed_thread_count_in_grid(uint64_t* out, uint32_t clusters)
{
  const auto h = cuda::make_hierarchy(cuda::grid_dims(clusters), cuda::cluster_dims<2>(), cuda::block_dims<128>());
  *out         = cuda::gpu_thread.count_as<uint64_t>(cuda::grid, h);
}

extern "C" __global__ void static_warp_count_in_grid(uint32_t* out)
{
  constexpr auto h = cuda::make_hierarchy(cuda::grid_dims<7, 3>(), cuda::cluster_dims<2>(), cuda::block_dims<33>());
  *out             = cuda::warp.count(cuda::grid, h);
}

/*

cuobjdump lists kernels in reverse definition order. Each SASS instruction occupies 16 bytes.
The offset of EXIT bounds the instruction count including the kernel prologue.

Seven by three clusters, two blocks per cluster, and two warps per block fold to a constant.
; SMXX-LABEL: {{[[:space:]]*}}Function : static_warp_count_in_grid
; SMXX-NOT: {{.*(S2R|IMAD |IMAD\.(WIDE|HI)|SHF\.).*}}
; SMXX: {{.*STG\.E.*}}

The group size (2 * 128) folds into a single widening multiply. At most eight instructions including EXIT.
; SMXX-LABEL: {{[[:space:]]*}}Function : mixed_thread_count_in_grid
; SMXX: {{.*IMAD\.WIDE.*}}
; SMXX-NOT: {{.*IMAD.*}}
; SMXX: {{.*[/][*]00[0-7]0[*]/ +EXIT .*}}

Nine independent 32-bit descriptor dimensions take eight wide multiplies for a 64-bit count.
; SMXX-LABEL: {{[[:space:]]*}}Function : dynamic_thread_count_in_grid
; SMXX-COUNT-8: {{.*IMAD\.(WIDE|HI).*}}
; SMXX-NOT: {{.*IMAD\.(WIDE|HI).*}}
; SMXX: {{.*STG\.E\.64.*}}

Both products of the three descriptor grid dimensions require their high words.
; SMXX-LABEL: {{[[:space:]]*}}Function : dynamic_block_count_in_grid
; SMXX-COUNT-2: {{.*IMAD\.(WIDE|HI).*}}
; SMXX-NOT: {{.*IMAD\.(WIDE|HI).*}}
; SMXX: {{.*STG\.E\.64.*}}
; SMXX: {{.*[/][*]00[0-9a-e]0[*]/ +EXIT .*}}

; SMXX-LABEL: {{[[:space:]]*}}Function : native_block_count_in_grid_u64
; SMXX: {{.*IMAD .*}}
; SMXX: {{.*IMAD\.WIDE.*}}
; SMXX-NOT: {{.*IMAD.*}}
; SMXX: {{.*STG\.E\.64.*}}

; SMXX-LABEL: {{[[:space:]]*}}Function : native_block_count_in_grid_u32
; SMXX-COUNT-2: {{.*IMAD .*}}
; SMXX-NOT: {{.*IMAD.*}}
; SMXX: {{.*STG\.E.*}}

A block's thread count times gridDim.y fits in 32 bits. Only the two remaining factors need a wide product.
; SMXX-LABEL: {{[[:space:]]*}}Function : native_thread_count_in_grid
; SMXX-COUNT-2: {{.*IMAD\.(WIDE|HI).*}}
; SMXX-NOT: {{.*IMAD\.(WIDE|HI).*}}
; SMXX: {{.*STG\.E\.64.*}}

; SMXX-LABEL: {{[[:space:]]*}}Function : native_thread_count_in_cluster
; SMXX-NOT: {{.*IMAD\.(WIDE|HI).*}}
; SMXX: {{.*STG\.E\.64.*}}

; SMXX-LABEL: {{[[:space:]]*}}Function : native_block_count_in_cluster
; SMXX-NOT: {{.*IMAD\.(WIDE|HI).*}}
; SMXX: {{.*STG\.E\.U16.*}}

A native block's thread volume and warp round-up fit in 32 bits even for a 64-bit result.
; SMXX-LABEL: {{[[:space:]]*}}Function : native_warp_count_in_block
; SMXX-COUNT-2: {{.*IMAD .*}}
; SMXX: {{.*SHF\.R\.U32.*}}
; SMXX: {{.*STG\.E\.64.*}}
; SMXX: {{.*[/][*]00[0-9a-c]0[*]/ +EXIT .*}}

The low 64 bits of a descriptor's rounded warp count depend on the low 69 bits of its thread volume.
The instruction budget accommodates the quotient-and-remainder calculation on platforms without 128-bit integers.
; SMXX-LABEL: {{[[:space:]]*}}Function : dynamic_warp_count_in_block_u64
; SMXX-COUNT-3: {{.*IMAD\.(WIDE|HI).*}}
; SMXX: {{.*SHF\..*}}
; SMXX: {{.*STG\.E\.64.*}}
; SMXX: {{.*[/][*]0([01][0-9a-f]|2[0-4])0[*]/ +EXIT .*}}

The low 32 bits of the rounded warp count depend on the low 37 bits of the thread volume.
; SMXX-LABEL: {{[[:space:]]*}}Function : dynamic_warp_count_in_block_u32
; SMXX-COUNT-2: {{.*IMAD\.(WIDE|HI).*}}
; SMXX: {{.*SHF\.R\.U64.*}}
; SMXX: {{.*[/][*]00[0-9a-d]0[*]/ +EXIT .*}}

The low eight bits of the rounded warp count depend only on the low 13 bits of the block volume.
; SMXX-LABEL: {{[[:space:]]*}}Function : dynamic_warp_count_in_block
; SMXX-COUNT-2: {{.*IMAD .*}}
; SMXX: {{.*SHF\.R\.U32.*}}
; SMXX: {{.*[/][*]00[0-9a]0[*]/ +EXIT .*}}

Arbitrary 32-bit descriptor dimensions require both products to retain their high words.
; SMXX-LABEL: {{[[:space:]]*}}Function : dynamic_thread_count_in_block
; SMXX-COUNT-2: {{.*IMAD\.(WIDE|HI).*}}
; SMXX-NOT: {{.*IMAD\.(WIDE|HI).*}}
; SMXX: {{.*STG\.E\.64.*}}

NVCC can fuse zero-extension into the final multiply of built-in block dimensions.
; SMXX-LABEL: {{[[:space:]]*}}Function : native_thread_count_in_block
; SMXX: {{.*IMAD .*}}
; SMXX: {{.*IMAD(\.WIDE\.U32)? .*}}
; SMXX-NOT: {{.*IMAD\.(WIDE|HI).*}}
; SMXX: {{.*STG\.E\.64.*}}

The exact rounded count folds to the expected constant even though the thread volume overflows uint64_t.
; SMXX-LABEL: {{[[:space:]]*}}Function : static_warp_count_in_oversized_block
; SMXX-NOT: {{.*(S2R|IMAD |IMAD\.(WIDE|HI)|SHF\.).*}}
; SMXX: {{.*STG\.E\.64(\.SYS)? .*, RZ .*}}

*/
