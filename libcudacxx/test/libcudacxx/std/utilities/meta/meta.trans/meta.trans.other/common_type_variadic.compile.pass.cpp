//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/type_traits>

#if _LIBCUDACXX_HAS_NVFP16()
#  include <cuda_fp16.h>
#endif

#include "test_macros.h"

template <class T, class = void>
inline constexpr bool has_type = false;

template <class T>
inline constexpr bool has_type<T, cuda::std::void_t<typename T::type>> = true;

struct number
{
  TEST_FUNC operator int() const;
};

struct number_proxy
{
  TEST_FUNC operator number() const;
};

// Only a left-to-right reduction can convert the proxy to number before combining it with int.
static_assert(cuda::std::is_same_v<cuda::std::common_type_t<number_proxy, number, int>, int>);
static_assert(!has_type<cuda::std::common_type<int, number, number_proxy>>);

struct immovable
{
  immovable(immovable&&) = delete;
};

struct converts_to_immovable
{
  TEST_FUNC operator immovable() &&;
};

// The final pair's conditional expression would have to move the immovable xvalue.
static_assert(!has_type<cuda::std::common_type<immovable, immovable, converts_to_immovable>>);

// A cv-qualified function type cannot decay to a pointer.
using null_t             = decltype(nullptr);
using qualified_function = int(double) const;
static_assert(!has_type<cuda::std::common_type<null_t, null_t, qualified_function>>);

#if _LIBCUDACXX_HAS_NVFP16()
// Exercise CUDA promotion in both the first and the final pair.
static_assert(cuda::std::is_same_v<cuda::std::common_type_t<const __half&, float, double>, double>);
static_assert(cuda::std::is_same_v<cuda::std::common_type_t<int, short, const __half&>, float>);
#endif

int main(int, char**)
{
  return 0;
}
