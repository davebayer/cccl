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

using cuda::std::int32_t;
using cuda::std::uint16_t;
using cuda::std::uint32_t;
using cuda::std::uint64_t;

extern "C" __global__ void native_thread_rank_in_block(int32_t* out)
{
  *out = cuda::gpu_thread.rank_as<int32_t>(cuda::block);
}

extern "C" __global__ void native_thread_rank_in_cluster(uint32_t* out)
{
  *out = cuda::gpu_thread.rank_as<uint32_t>(cuda::cluster);
}

extern "C" __global__ void native_block_rank_in_grid(uint64_t* out)
{
  *out = cuda::block.rank_as<uint64_t>(cuda::grid);
}

extern "C" __global__ void native_thread_rank_in_grid(uint64_t* out)
{
  *out = cuda::gpu_thread.rank_as<uint64_t>(cuda::grid);
}

extern "C" __global__ void dynamic_warp_rank_in_grid(uint64_t* out, dim3 blocks, dim3 threads)
{
  const auto h = cuda::make_hierarchy(cuda::grid_dims(blocks), cuda::block_dims(threads));
  *out         = cuda::warp.rank_as<uint64_t>(cuda::grid, h);
}

extern "C" __global__ void mixed_thread_rank_in_grid(uint64_t* out, uint32_t blocks)
{
  const auto h = cuda::make_hierarchy(cuda::grid_dims(blocks), cuda::block_dims<256>());
  *out         = cuda::gpu_thread.rank_as<uint64_t>(cuda::grid, h);
}

extern "C" __global__ void one_dimensional_lane_rank(uint16_t* out, uint32_t threads)
{
  const auto h = cuda::make_hierarchy(cuda::block_dims(threads));
  *out         = cuda::gpu_thread.rank_as<uint16_t>(cuda::warp, h);
}

extern "C" __global__ void dynamic_thread_rank_in_block(uint64_t* out, dim3 threads)
{
  const auto h = cuda::make_hierarchy(cuda::block_dims(threads));
  *out         = cuda::gpu_thread.rank_as<uint64_t>(cuda::block, h);
}

extern "C" __global__ void native_block_rank_in_cluster(uint64_t* out)
{
  *out = cuda::block.rank_as<uint64_t>(cuda::cluster);
}

extern "C" __global__ void mixed_thread_rank_in_cluster(uint64_t* out, dim3 blocks)
{
  const auto h = cuda::make_hierarchy(cuda::cluster_dims(blocks), cuda::block_dims<8, 4>());
  *out         = cuda::gpu_thread.rank_as<uint64_t>(cuda::cluster, h);
}

extern "C" __global__ void static_cluster_rank_in_grid(uint16_t* out)
{
  const auto h = cuda::make_hierarchy<cuda::block_level>(cuda::grid_dims<7, 3>(), cuda::cluster_dims<4, 2>());
  *out         = cuda::cluster.rank_as<uint16_t>(cuda::grid, h);
}

/*

Each SASS instruction occupies 16 bytes. The EXIT offset bounds the whole kernel, including its prologue.

On SM90 and later the cluster rank is (blockIdx.y / 2) * 7 + blockIdx.x / 4.
; SMXX-LABEL: {{[[:space:]]*}}Function : static_cluster_rank_in_grid
; SMXX-DAG: {{.*SR_CTAID\.X.*}}
; SMXX-DAG: {{.*SR_CTAID\.Y.*}}
; SM90-PLUS-COUNT-2: {{.*SHF\.R\.U32.*}}
; SMXX: {{.*IMAD .*}}
; SMXX: {{.*STG\.E\.U16.*}}

An 8x4 block gives rank (block_rank * 4 + threadIdx.y) * 8 + threadIdx.x.
; SMXX-LABEL: {{[[:space:]]*}}Function : mixed_thread_rank_in_cluster
; SMXX-NOT: {{.*(SR_TID\.Z|IMAD\.(WIDE|HI)).*}}
; SMXX: {{.*STG\.E\.64.*}}
; SMXX: {{.*[/][*]00[0-9ab]0[*]/ +EXIT .*}}

Read the cluster-relative block rank where supported. Earlier architectures have a single block per cluster.
; SMXX-LABEL: {{[[:space:]]*}}Function : native_block_rank_in_cluster
; SM90-PLUS: {{.*SR_CgaCtaId.*}}
; SM90-PLUS: {{.*STG\.E\.64.*}}
; NOT-SM90-PLUS: {{.*STG\.E\.64.*RZ .*}}

A runtime block shape uses two low-word multiply-adds before storing the 64-bit rank.
; SMXX-LABEL: {{[[:space:]]*}}Function : dynamic_thread_rank_in_block
; SMXX-COUNT-2: {{.*IMAD .*}}
; SMXX-NOT: {{.*IMAD.*}}
; SMXX: {{.*STG\.E\.64.*}}
; SMXX: {{.*[/][*]00[0-9ab]0[*]/ +EXIT .*}}

; SMXX-LABEL: {{[[:space:]]*}}Function : one_dimensional_lane_rank
; SMXX: {{.*SR_LANEID.*}}
; SMXX-NOT: {{.*(LOP3|IMAD |SHF\.).*}}
; SMXX: {{.*STG\.E\.U16.*}}

In a one-dimensional grid the rank is blockIdx.x * 256 + threadIdx.x. At most ten instructions including EXIT.
; SMXX-LABEL: {{[[:space:]]*}}Function : mixed_thread_rank_in_grid
; SMXX-NOT: {{.*SR_(CTAID|TID)\.[YZ].*}}
; SMXX: {{.*IMAD\.WIDE.*}}
; SMXX-NOT: {{.*IMAD.*}}
; SMXX: {{.*[/][*]00[0-9]0[*]/ +EXIT .*}}

The running block's warp count and local warp rank each use a 32-bit shift. Allow 29 instructions including EXIT.
; SMXX-LABEL: {{[[:space:]]*}}Function : dynamic_warp_rank_in_grid
; SMXX-COUNT-2: {{.*SHF\.R\.U32.*}}
; SMXX: {{.*STG\.E\.64.*}}
; SMXX: {{.*[/][*]0(0[[:xdigit:]]|1[0-9a-c])0[*]/ +EXIT .*}}

A full 3D grid needs wide arithmetic for the block rank and its product with the block size. At most 28 instructions.
; SMXX-LABEL: {{[[:space:]]*}}Function : native_thread_rank_in_grid
; SMXX-COUNT-2: {{.*IMAD\.WIDE.*}}
; SMXX: {{.*STG\.E\.64.*}}
; SMXX: {{.*[/][*]0(0[[:xdigit:]]|1[0-9ab])0[*]/ +EXIT .*}}

The block's yz rank fits in 32 bits. Only the x stride needs a widening multiply-add.
; SMXX-LABEL: {{[[:space:]]*}}Function : native_block_rank_in_grid
; SMXX: {{.*IMAD .*}}
; SMXX: {{.*IMAD\.WIDE.*}}
; SMXX-NOT: {{.*IMAD.*}}
; SMXX: {{.*STG\.E\.64.*}}

Fold the outer block rank into the same row-major multiply-adds as the thread coordinates.
; SMXX-LABEL: {{[[:space:]]*}}Function : native_thread_rank_in_cluster
; SMXX-NOT: {{.*IMAD\.(WIDE|HI).*}}
; SMXX: {{.*STG\.E.*}}
; SMXX: {{.*[/][*]00[0-9a-e]0[*]/ +EXIT .*}}

; SMXX-LABEL: {{[[:space:]]*}}Function : native_thread_rank_in_block
; SMXX-COUNT-2: {{.*IMAD .*}}
; SMXX-NOT: {{.*IMAD.*}}
; SMXX: {{.*[/][*]00[0-9ab]0[*]/ +EXIT .*}}

*/
