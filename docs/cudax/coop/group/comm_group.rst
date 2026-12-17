.. _cudax-coop-group-comm-group:

``cuda::experimental::coop::comm_group``
========================================

A ``comm_group`` groups one cooperative grid per NCCL rank on a node.
Its unit is ``cuda::grid_level`` and its boundary is ``cuda::experimental::node_level``.
All ranks must belong to one NCCL load/store accessible (LSA) team.
Set ``cudax::node_dims(nranks)`` in the launch configuration and call ``cuda::launch``
once per rank. The node dimension describes the participating grids. Each launch
starts one local grid, and all grids must have the same shape and be able to run concurrently.
Every thread must execute the collectives in the same order.

.. code:: cuda

  #define _CCCL_ENABLE_GROUPS
  #include <cuda/hierarchy>
  #include <cuda/launch>
  #include <cuda/std/functional>
  #include <cuda/stream>
  #include <cuda/experimental/coop/algorithm>
  #include <cuda/experimental/coop/nccl>
  #include <nccl_device.h>

  namespace cudax = cuda::experimental;

  struct sum_kernel
  {
    template <class Config>
    __device__ void operator()(const Config& config, const ncclDevComm& comm,
                               ncclDevResourceHandle_t scratch, int* output) const
    {
      const cudax::coop::comm_group group{cuda::grid, cudax::node, comm, config};
      const int inputs[] = {cuda::grid.rank_as<int>(group) + 1};
      const auto result = cudax::coop::reduce(group, inputs, cuda::std::plus<>{}, scratch);
      if (result)
      {
        *output = *result;
      }
    }
  };

  void launch_sum(cuda::stream_ref stream, unsigned nranks, unsigned blocks_per_grid,
                  const ncclDevComm& comm, ncclDevResourceHandle_t scratch, int* output)
  {
    const auto config = cuda::make_config(cudax::node_dims(nranks),
                                          cuda::grid_dims(blocks_per_grid),
                                          cuda::block_dims<128>(),
                                          cuda::cooperative_launch{});
    cuda::launch(stream, config, sum_kernel{}, comm, scratch, output);
  }

``comm_group`` accepts either ``config`` or ``config.hierarchy()`` as its last argument.
``group.hierarchy()`` returns the supplied hierarchy, including its static dimensions.
The node size must equal the communicator size. Use ``cudax::node_dims<N>()`` if the
number of ranks is known at compile time.
``cuda::grid.rank(group)`` and ``cuda::grid.count(group)`` return the communicator's rank and size.
``cuda::gpu_thread.rank(group)`` numbers threads in grid rank order.

Reduction combines every element of every thread's input array.
Only thread zero of rank zero receives a populated ``cuda::std::optional``.
Use ``cudax::coop::reduce(cudax::broadcasted, group, inputs, op, scratch)`` to return
the value directly to every thread. Both overloads allow immediate reuse of the scratch buffer.

NCCL setup
----------

Create a device communicator for each rank with ``ncclDevCommCreate``.
Check that the communicator supports the device API and reserve LSA barrier zero for the group.
Both ``group.sync()`` and ``group.sync(cudax::coop::aligned)`` synchronize all grids.
For a reduction of values of type ``T``, reserve one aligned ``T`` per local thread block
in a symmetric resource buffer on each rank. For the example above, use the following
requirements before creating the communicator.

.. code:: cpp

  ncclDevResourceHandle_t scratch{};
  ncclDevResourceRequirements_t resource{};
  resource.bufferSize = blocks_per_grid * sizeof(int);
  resource.bufferAlign = alignof(int);
  resource.outBufferHandle = &scratch;

  ncclDevCommRequirements_t requirements = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  requirements.lsaBarrierCount = 1;
  requirements.resourceRequirementsList = &resource;

Pass the resulting device communicator and scratch handle to the kernel on that rank.
Keep the communicator alive until all participating kernels finish.
See the `NCCL device API setup guide <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/device_setup.html>`__
for communicator creation and lifetime.
