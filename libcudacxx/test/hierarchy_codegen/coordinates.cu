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

using cuda::std::uint32_t;
using cuda::std::uint64_t;
using cuda::std::uint8_t;

extern "C" __global__ void wide_static_thread_stride_in_grid(uint64_t* out, uint32_t blocks_per_cluster)
{
  const auto h = cuda::make_hierarchy(
    cuda::grid_dims<uint32_t{1} << 24>(), cuda::cluster_dims(blocks_per_cluster), cuda::block_dims<256>());
  *out = cuda::gpu_thread.extents_as<uint64_t>(cuda::grid, h).extent(0);
}

extern "C" __global__ void one_dimensional_warp_index(uint8_t* out)
{
  constexpr auto h = cuda::make_hierarchy(cuda::block_dims<256>());
  *out             = cuda::warp.index_as<uint8_t>(cuda::block, h).x;
}

extern "C" __global__ void native_thread_index_in_grid(uint64_t* out)
{
  *out = cuda::gpu_thread.index_as<uint64_t>(cuda::grid).x;
}

extern "C" __global__ void static_block_index_in_cluster(cuda::hierarchy_query_result<uint32_t>* out)
{
  constexpr auto h = cuda::make_hierarchy(cuda::cluster_dims<4>(), cuda::block_dims<256>());
  *out             = cuda::block.index_as<uint32_t>(cuda::cluster, h);
}

extern "C" __global__ void singleton_cluster_index(cuda::hierarchy_query_result<uint32_t>* out)
{
  constexpr auto h = cuda::make_hierarchy(cuda::cluster_dims<1>());
  *out             = cuda::block.index(cuda::cluster, h);
}

extern "C" __global__ void mixed_cluster_index_in_grid(uint32_t* out, uint32_t clusters)
{
  const auto h = cuda::make_hierarchy(cuda::grid_dims(clusters), cuda::cluster_dims<4>());
  *out         = cuda::cluster.index(cuda::grid, h).x;
}

extern "C" __global__ void mixed_warp_extent_in_cluster(uint32_t* out, uint32_t blocks)
{
  const auto h = cuda::make_hierarchy(cuda::cluster_dims(blocks), cuda::block_dims<33>());
  *out         = cuda::warp.extents_as<uint32_t>(cuda::cluster, h).extent(0);
}

extern "C" __global__ void
dynamic_thread_dims_in_grid(cuda::hierarchy_query_result<uint64_t>* out, dim3 clusters, dim3 blocks, dim3 threads)
{
  const auto h = cuda::make_hierarchy(cuda::grid_dims(clusters), cuda::cluster_dims(blocks), cuda::block_dims(threads));
  *out         = cuda::gpu_thread.dims_as<uint64_t>(cuda::grid, h);
}

extern "C" __global__ void mixed_thread_extent_in_grid(uint64_t* out, uint32_t clusters)
{
  const auto h = cuda::make_hierarchy(cuda::grid_dims(clusters), cuda::cluster_dims<2>(), cuda::block_dims<16, 8, 2>());
  *out         = cuda::gpu_thread.extents_as<uint64_t>(cuda::grid, h).extent(1);
}

extern "C" __global__ void native_thread_extent_in_cluster(uint64_t* out)
{
  *out = cuda::gpu_thread.extents_as<uint64_t>(cuda::cluster).extent(1);
}

extern "C" __global__ void dynamic_thread_dims_in_cluster(uint64_t* out, dim3 blocks, dim3 threads)
{
  const auto h    = cuda::make_hierarchy(cuda::cluster_dims(blocks), cuda::block_dims(threads));
  const auto dims = cuda::gpu_thread.dims_as<uint64_t>(cuda::cluster, h);
  out[0]          = dims.y;
  out[1]          = dims.z;
}

extern "C" __global__ void wide_thread_index_in_cluster(uint64_t* out, dim3 threads)
{
  const auto h = cuda::make_hierarchy(cuda::cluster_dims<4>(), cuda::block_dims(threads));
  *out         = cuda::gpu_thread.index_as<uint64_t>(cuda::cluster, h).x;
}

extern "C" __global__ void native_cluster_extent_in_grid(uint32_t* out)
{
  *out = cuda::cluster.extents_as<uint32_t>(cuda::grid).extent(2);
}

extern "C" __global__ void mixed_thread_index_in_cluster(cuda::hierarchy_query_result<uint32_t>* out, dim3 threads)
{
  const auto h = cuda::make_hierarchy(cuda::cluster_dims<2, 2, 2>(), cuda::block_dims(threads));
  *out         = cuda::gpu_thread.index_as<uint32_t>(cuda::cluster, h);
}

extern "C" __global__ void mixed_block_index_in_grid(cuda::hierarchy_query_result<uint32_t>* out, uint32_t blocks)
{
  const auto h = cuda::make_hierarchy(cuda::grid_dims(blocks), cuda::cluster_dims<2, 1, 2>());
  *out         = cuda::block.index_as<uint32_t>(cuda::grid, h);
}

/*

The EXIT offsets below use the 16-byte SASS instruction size.

Only the x and z block coordinates vary across the grid.
; SMXX-LABEL: {{[[:space:]]*}}Function : mixed_block_index_in_grid
; SMXX-DAG: {{.*SR_CTAID\.X.*}}
; SMXX-DAG: {{.*SR_CTAID\.Z.*}}
; SMXX-DAG: {{.*STG\.E(\.SYS)? .*\+0x4\], RZ .*}}
; SMXX: {{.*[/][*]00[0-9]0[*]/ +EXIT .*}}

Decode the three block coordinates from the rank within the 2x2x2 cluster.
; SMXX-LABEL: {{[[:space:]]*}}Function : mixed_thread_index_in_cluster
; SM90-PLUS: {{.*SR_CgaCtaId.*}}
; SMXX-NOT: {{.*(MUFU|IMAD\.(HI|WIDE)).*}}
; SM90-PLUS: {{.*[/][*]0(0[[:xdigit:]]|1[0-6])0[*]/ +EXIT .*}}
; NOT-SM90-PLUS: {{.*[/][*]00[0-9a]0[*]/ +EXIT .*}}

Load the grid's z extent in clusters directly from the launch dimensions.
; SMXX-LABEL: {{[[:space:]]*}}Function : native_cluster_extent_in_grid
; SMXX-NOT: {{.*(MUFU|IMAD\.(HI|WIDE)).*}}
; SMXX: {{.*STG\.E(\.SYS)? .*, R[0-9]+ .*}}
; SMXX: {{.*[/][*]00[0-7]0[*]/ +EXIT .*}}

In a 4x1x1 cluster the x index is block_rank * threads.x + threadIdx.x. It fits in one 32-bit multiply-add.
; SMXX-LABEL: {{[[:space:]]*}}Function : wide_thread_index_in_cluster
; SMXX-DAG: {{.*SR_TID\.X.*}}
; SM90-PLUS-DAG: {{.*SR_CgaCtaId.*}}
; SM90-PLUS: {{.*IMAD .*}}
; SMXX-NOT: {{.*IMAD( |\.(HI|WIDE)).*}}
; SMXX: {{.*STG\.E\.64.*}}
; SMXX: {{.*[/][*]00[0-9]0[*]/ +EXIT .*}}

The descriptor supplies two independent 32-bit factors for each requested coordinate.
; SMXX-LABEL: {{[[:space:]]*}}Function : dynamic_thread_dims_in_cluster
; SMXX-COUNT-2: {{.*IMAD\.WIDE\.U32.*}}
; SMXX-NOT: {{.*IMAD.*}}
; SMXX: {{.*[/][*]00[0-9ab]0[*]/ +EXIT .*}}

A native thread extent needs one product on cluster-capable hardware. Allow ten instructions including EXIT.
; SMXX-LABEL: {{[[:space:]]*}}Function : native_thread_extent_in_cluster
; SM90-PLUS: {{.*IMAD\.WIDE\.U32.*}}
; NOT-SM90-PLUS-NOT: {{.*IMAD\.WIDE.*}}
; SMXX: {{.*STG\.E\.64.*}}
; SMXX: {{.*[/][*]00[0-9]0[*]/ +EXIT .*}}

; SMXX-LABEL: {{[[:space:]]*}}Function : mixed_thread_extent_in_grid
; SMXX-NOT: {{.*(IMAD |IMAD\.(HI|WIDE)|SHF\.|S2R).*}}
; SMXX: {{.*STG\.E\.64.*}}

Each coordinate multiplies three independent descriptor dimensions, retaining both products in 64 bits.
; SMXX-LABEL: {{[[:space:]]*}}Function : dynamic_thread_dims_in_grid
; SMXX-COUNT-6: {{.*IMAD\.(HI|WIDE).*}}
; SMXX-NOT: {{.*IMAD\.(HI|WIDE).*}}
; SMXX: {{.*EXIT .*}}

A 33-thread block contributes two warps. Scaling the cluster dimension takes one shift or add.
; SMXX-LABEL: {{[[:space:]]*}}Function : mixed_warp_extent_in_cluster
; SMXX: {{.*(SHF\.L|IMAD\.SHL|IADD).*}}
; SMXX-NOT: {{.*IMAD .*}}
; SMXX: {{.*STG\.E.*}}

A four-block cluster needs a constant shift for the x coordinate. Older SMs use blockIdx.x directly.
; SMXX-LABEL: {{[[:space:]]*}}Function : mixed_cluster_index_in_grid
; SMXX: {{.*SR_CTAID\.X.*}}
; SMXX-NOT: {{.*(MUFU|IMAD\.(HI|WIDE)).*}}
; SMXX: {{.*[/][*]00[0-6]0[*]/ +EXIT .*}}

A singleton cluster puts every block at (0, 0, 0) without reading a hardware coordinate.
; SMXX-LABEL: {{[[:space:]]*}}Function : singleton_cluster_index
; SMXX-NOT: {{.*SR_.*}}
; SMXX: {{.* EXIT .*}}

A static 4x1x1 cluster gives two constant zero coordinates. Allow up to nine instructions including EXIT.
; SMXX-LABEL: {{[[:space:]]*}}Function : static_block_index_in_cluster
; SMXX-NOT: {{.*(MUFU|IMAD\.(HI|WIDE)).*}}
; SMXX: {{.*[/][*]00[0-8]0[*]/ +EXIT .*}}

; SMXX-LABEL: {{[[:space:]]*}}Function : native_thread_index_in_grid
; SMXX: {{.*IMAD\.WIDE.*}}
; SMXX-NOT: {{.*IMAD.*}}
; SMXX: {{.*STG\.E\.64.*}}

; SMXX-LABEL: {{[[:space:]]*}}Function : one_dimensional_warp_index
; SMXX: {{.*SR_TID\.X.*}}
; SMXX: {{.*SHF\.R\.U32.*}}
; SMXX-NOT: {{.*IMAD .*}}
; SMXX: {{.*STG\.E\.U8.*}}

With 2^24 clusters and 256 threads per block, the blocks per cluster become the high word of the extent.
; SMXX-LABEL: {{[[:space:]]*}}Function : wide_static_thread_stride_in_grid
; SMXX-NOT: {{.*(S2R|IMAD |IMAD\.(WIDE|HI)|SHF\.).*}}
; SMXX: {{.*STG\.E\.64(\.SYS)? .*, R[0-9]+ .*}}

*/
