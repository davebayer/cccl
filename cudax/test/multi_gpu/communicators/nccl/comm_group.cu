//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <nccl.h>

#include <c2h/catch2_test_helper.h>

// NCCL 2.29 introduced ncclCommQueryProperties for detecting device API support.
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 29, 0) && __has_include(<nccl_device.h>)

#  include <cuda/devices>
#  include <cuda/functional>
#  include <cuda/hierarchy>
#  include <cuda/launch>
#  include <cuda/std/cstddef>
#  include <cuda/std/cstdint>
#  include <cuda/std/functional>
#  include <cuda/std/span>
#  include <cuda/std/type_traits>

#  include <cuda/experimental/coop/algorithm>
#  include <cuda/experimental/coop/group>
#  include <cuda/experimental/coop/nccl>
#  include <cuda/experimental/mgmn/nccl_communicators>

#  include <vector>

#  include <nccl_device.h> // IWYU pragma: keep
#  include <nccl_test_common.h>

#  include <nccl_device/core.h>
#  if __has_include(<nccl_device/host.h>)
#    include <nccl_device/host.h>
#  endif

namespace
{
using hierarchy_type = decltype(cuda::make_hierarchy(cudax::node_dims(1), cuda::grid_dims(1), cuda::block_dims(1)));
using group_type     = cudax::coop::comm_group<cuda::grid_level, cudax::node_level, hierarchy_type>;
static_assert(cudax::coop::group<group_type>);
static_assert(cuda::std::is_same_v<group_type::unit_level, cuda::grid_level>);
static_assert(cuda::std::is_same_v<group_type::boundary_level, cudax::node_level>);
static_assert(
  !cuda::std::is_constructible_v<group_type, cuda::block_level, cudax::node_level, const ncclDevComm&, hierarchy_type>);
static_assert(
  !cuda::std::is_constructible_v<group_type, cuda::grid_level, cuda::grid_level, const ncclDevComm&, hierarchy_type>);
static_assert(!cuda::std::is_constructible_v<group_type, cuda::grid_level, cudax::node_level, const ncclDevComm&>);

using sum_type      = cuda::std::int64_t;
using communicators = cuda::std::span<cudax::mgmn::nccl_communicator_ref>;

// The synchronization check uses the same storage as a single block partial.
struct mailbox
{
  int message;
  int reply;
};
static_assert(sizeof(mailbox) <= sizeof(sum_type) && alignof(mailbox) <= alignof(sum_type));

struct check_queries_and_sync
{
  template <class Config>
  __device__ void operator()(const Config& config, const ncclDevComm& comm, ncclDevResourceHandle_t scratch) const
  {
    const auto hierarchy = config.hierarchy();
    const cudax::coop::comm_group group{cuda::grid, cudax::node, comm, config};
    const cudax::coop::comm_group from_hierarchy{cuda::grid, cudax::node, comm, hierarchy};
    static_assert(cuda::std::is_same_v<decltype(group), decltype(from_hierarchy)>);
    static_assert(cuda::std::is_same_v<typename decltype(group)::hierarchy_type, typename Config::hierarchy_type>);
    static_assert(cuda::grid.static_count(group) == cuda::grid.static_count(cudax::node, hierarchy));
    static_assert(cuda::gpu_thread.static_count(group) == cuda::gpu_thread.static_count(cudax::node, hierarchy));

    // Derive the expected position from native CUDA queries, independently of the group mapping.
    const int threads_per_grid = cuda::gpu_thread.count_as<int>(cuda::grid);
    const int thread_in_grid   = cuda::gpu_thread.rank_as<int>(cuda::grid);
    const int thread_in_node   = (comm.rank * threads_per_grid) + thread_in_grid;

    const int peer       = (comm.rank + 1) % comm.nRanks;
    auto* const local    = static_cast<mailbox*>(ncclGetResourceBufferLocalPointer(comm, scratch));
    auto* const neighbor = static_cast<mailbox*>(ncclGetResourceBufferLsaPointer(comm, scratch, peer));

    // The last thread publishes a message. Every thread reads its neighbor's message.
    if (thread_in_grid == threads_per_grid - 1)
    {
      local->message = comm.rank + 1;
    }
    group.sync();
    const int received = neighbor->message;

    // Each grid root replies directly to its neighbor. All local threads must see the reply.
    if (thread_in_grid == 0)
    {
      neighbor->reply = received;
    }
    from_hierarchy.sync(cudax::coop::aligned);

    REQUIRE_DEVICE(received == peer + 1);
    REQUIRE_DEVICE(local->reply == comm.rank + 1);
    REQUIRE_DEVICE(group.hierarchy() == hierarchy);
    REQUIRE_DEVICE(from_hierarchy.hierarchy() == hierarchy);
    REQUIRE_DEVICE(cuda::grid.rank_as<int>(group) == comm.rank);
    REQUIRE_DEVICE(cuda::grid.count_as<int>(group) == comm.nRanks);
    REQUIRE_DEVICE(cuda::grid.count_as<int>(cudax::node, group) == comm.nRanks);
    REQUIRE_DEVICE(cuda::grid.is_root_rank(group) == (comm.rank == 0));
    REQUIRE_DEVICE(cuda::gpu_thread.rank_as<int>(group) == thread_in_node);
    REQUIRE_DEVICE(cuda::gpu_thread.count_as<int>(group) == comm.nRanks * threads_per_grid);
    REQUIRE_DEVICE(cuda::gpu_thread.is_root_rank(group) == (thread_in_node == 0));
  }
};

struct check_reductions
{
  template <class Config>
  __device__ void operator()(const Config& config, const ncclDevComm& comm, ncclDevResourceHandle_t scratch) const
  {
    const cudax::coop::comm_group group{cuda::grid, cudax::node, comm, config};
    const int rank          = cuda::gpu_thread.rank_as<int>(group);
    const int count         = cuda::gpu_thread.count_as<int>(group);
    const sum_type rank_sum = sum_type{count} * (count + 1) / 2;

    // Reuse scratch immediately across different result policies and element sizes.
    bool correct_recipient = true;
    bool correct_sum       = true;
    bool correct_max       = true;
    for (int repeat = 0; repeat < 8; ++repeat)
    {
      const sum_type inputs[] = {rank + 1, repeat};
      const auto sum          = cudax::coop::reduce(group, inputs, cuda::std::plus<>{}, scratch);
      correct_recipient &= sum.has_value() == (rank == 0);
      if (sum)
      {
        correct_sum &= *sum == rank_sum + (sum_type{count} * repeat);
      }

      // The last thread of the last rank contributes the maximum. Zero padding would change it.
      const int negatives[] = {-count - repeat, rank - count - repeat};
      const auto maximum    = cudax::coop::reduce(cudax::broadcasted, group, negatives, cuda::maximum<>{}, scratch);
      correct_max &= maximum == -1 - repeat;
    }

    // Check a single input per thread and a broadcast that depends on every rank.
    const sum_type single_input[] = {rank + 1};
    const auto total = cudax::coop::reduce(cudax::broadcasted, group, single_input, cuda::std::plus<>{}, scratch);

    // A device assertion before the last collective could leave other ranks waiting in a barrier.
    REQUIRE_DEVICE(correct_recipient);
    REQUIRE_DEVICE(correct_sum);
    REQUIRE_DEVICE(correct_max);
    REQUIRE_DEVICE(total == rank_sum);
  }
};

void require_device_support(communicators comms)
{
  for (const auto& comm : comms)
  {
    CAPTURE(comm.rank());
    // NCCL's required initializer only sets the versioning fields.
    _CCCL_DIAG_PUSH
    _CCCL_DIAG_SUPPRESS_GCC("-Wmissing-field-initializers")
    _CCCL_DIAG_SUPPRESS_CLANG("-Wmissing-field-initializers")
    ncclCommProperties_t properties = NCCL_COMM_PROPERTIES_INITIALIZER;
    _CCCL_DIAG_POP
    REQUIRE(ncclCommQueryProperties(comm.native_handle(), &properties) == ncclSuccess);
    if (!properties.deviceApiSupport || ncclTeamLsa(comm.native_handle()).nRanks != comm.size())
    {
      SKIP("The NCCL device API and a single LSA team are required");
    }
    if (!cuda::device_attributes::cooperative_launch(comm.logical_device().underlying_device()))
    {
      SKIP("Cooperative launch is required on every device");
    }
  }
}

// Keep the resource descriptors and output handles alive until the NCCL group completes.
struct rank_state
{
  ncclDevComm dev_comm{};
  ncclDevResourceHandle_t scratch{};
  ncclDevResourceRequirements_t resource{};
  ncclDevCommRequirements_t requirements = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
};

template <class... Dims>
void check_config(communicators comms, const Dims&... dims)
{
  const auto config          = cuda::make_config(dims..., cuda::cooperative_launch{});
  const auto blocks_per_grid = cuda::block.count(cuda::grid, config);
  CAPTURE(comms.size(), blocks_per_grid, cuda::gpu_thread.count(cuda::block, config));
  std::vector<rank_state> states(comms.size());
  {
    auto guard = comms.front().group_guard();
    for (cuda::std::size_t i = 0; i < comms.size(); ++i)
    {
      CAPTURE(i);
      auto& state                                 = states[i];
      state.resource.bufferSize                   = blocks_per_grid * sizeof(sum_type);
      state.resource.bufferAlign                  = alignof(sum_type);
      state.resource.outBufferHandle              = &state.scratch;
      state.requirements.resourceRequirementsList = &state.resource;
      state.requirements.lsaBarrierCount          = 1;
      const auto result = ncclDevCommCreate(comms[i].native_handle(), &state.requirements, &state.dev_comm);
      INFO(ncclGetErrorString(result));
      REQUIRE(result == ncclSuccess);
    }
  }

  auto streams      = nccl_test_util::make_streams();
  const auto launch = [&](auto kernel) {
    for (cuda::std::size_t i = 0; i < comms.size(); ++i)
    {
      cuda::launch(streams[i], config, kernel, states[i].dev_comm, states[i].scratch);
    }
    // Check all ranks before queuing another collective in case one rank trapped.
    for (cuda::std::size_t i = 0; i < streams.size(); ++i)
    {
      CAPTURE(i);
      streams[i].sync();
    }
  };
  launch(check_queries_and_sync{});
  launch(check_reductions{});

  for (cuda::std::size_t i = 0; i < comms.size(); ++i)
  {
    CAPTURE(i);
    REQUIRE(ncclDevCommDestroy(comms[i].native_handle(), &states[i].dev_comm) == ncclSuccess);
  }
}
} // namespace

MULTI_GPU_TEST("comm_group queries, synchronization and reductions", )
{
  const auto comms = this->communicators();
  require_device_support(comms);
  const auto node = cudax::node_dims(static_cast<unsigned>(comms.size()));

  SECTION("one thread per grid")
  {
    check_config(comms, node, cuda::grid_dims<1>(), cuda::block_dims<1>());
  }
  SECTION("a single partial warp")
  {
    check_config(comms, node, cuda::grid_dims<3>(), cuda::block_dims<7>());
  }
  SECTION("runtime dimensions with uneven work for the first warp")
  {
    check_config(comms, node, cuda::grid_dims(37), cuda::block_dims(45));
  }
  SECTION("three-dimensional grids and blocks")
  {
    check_config(comms, node, cuda::grid_dims<2, 3, 2>(), cuda::block_dims<5, 3, 3>());
  }
  SECTION("multiple full warps")
  {
    const auto run = [&](auto node_dims) {
      check_config(comms, node_dims, cuda::grid_dims<2>(), cuda::block_dims<64>());
    };
    if (comms.size() == 1)
    {
      run(cudax::node_dims<1>());
    }
    else if (comms.size() == 2)
    {
      run(cudax::node_dims<2>());
    }
    else
    {
      run(node);
    }
  }
  SECTION("two blocks per cluster")
  {
    for (const auto& comm : comms)
    {
      if (cuda::device_attributes::compute_capability_major(comm.logical_device().underlying_device()) < 9)
      {
        SKIP("Thread block clusters require compute capability 9.0 or newer on every device");
      }
    }
    check_config(comms, node, cuda::grid_dims<2, 2>(), cuda::cluster_dims<2>(), cuda::block_dims<8, 8>());
  }
}

#else

C2H_TEST("comm_group queries, synchronization and reductions", "[multi_gpu][nccl]")
{
  SKIP("NCCL 2.29 or newer with device headers is required");
}

#endif
