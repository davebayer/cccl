//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___NUMERIC_SATURATING_CAST_H
#define _CUDA_STD___NUMERIC_SATURATING_CAST_H

#include <cuda/std/detail/__config>

#if defined(_CCCL_IMPLICIT_SYSTEM_HEADER_GCC)
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__numeric/saturating_overflow_cast.h>
#include <cuda/std/__algorithm/max.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__limits/numeric_limits.h>
#include <cuda/std/__type_traits/is_integer.h>
#include <cuda/std/__type_traits/is_signed.h>
#include <cuda/std/__utility/cmp.h>
#include <cuda/std/cstdint>

#include <nv/target>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

#if _CCCL_CUDA_COMPILATION()
// Before SM100, clamp the high word first so narrowing needs only 32-bit comparisons.
template <class _To, class _From>
[[nodiscard]] _CCCL_DEVICE_API _To __saturating_cast_from_64(_From __x) noexcept
{
  if constexpr (is_signed_v<_From> && is_signed_v<_To>)
  {
    const auto __high = static_cast<int32_t>(__x >> 32);
    const auto __low  = static_cast<int32_t>(__x);
    // A signed 32-bit value fits exactly when the high word is the sign extension of the low word.
    const auto __bound = __high < 0 ? numeric_limits<int32_t>::min() : numeric_limits<int32_t>::max();
    const auto __word  = __high == (__low >> 31) ? __low : __bound;
    return static_cast<_To>(::cuda::std::min(
      ::cuda::std::max(__word, int32_t{numeric_limits<_To>::min()}), int32_t{numeric_limits<_To>::max()}));
  }
  else
  {
    const auto __high = __x >> 32;
    auto __word       = __high != 0 ? numeric_limits<uint32_t>::max() : static_cast<uint32_t>(__x);
    if constexpr (is_signed_v<_From>)
    {
      if (__high < 0)
      {
        __word = 0;
      }
    }
    return static_cast<_To>(::cuda::std::min(__word, static_cast<uint32_t>(numeric_limits<_To>::max())));
  }
}

template <class _To, class _From>
[[nodiscard]] _CCCL_DEVICE_API _To __saturating_cast_value_device(_From __x) noexcept
{
  _To __value{};
  if (::cuda::__try_saturating_cast_i2i(__x, __value))
  {
    return __value;
  }

  constexpr bool __clip_low  = !::cuda::std::in_range<_To>(numeric_limits<_From>::min());
  constexpr bool __clip_high = !::cuda::std::in_range<_To>(numeric_limits<_From>::max());
  if constexpr (__clip_low && !__clip_high && sizeof(_From) <= sizeof(int32_t))
  {
    const auto __word = static_cast<int32_t>(__x);
    if constexpr (sizeof(_From) == sizeof(int8_t) && sizeof(_To) > sizeof(_From))
    {
      // Subtract the negative part in a full register to avoid packed min/max and sign extension.
      return static_cast<uint32_t>(__word - ::cuda::std::min(__word, int32_t{0}));
    }
    return static_cast<uint32_t>(::cuda::std::max(__word, int32_t{0}));
  }
  if constexpr (sizeof(_From) == sizeof(int64_t) && sizeof(_To) <= sizeof(int32_t))
  {
    NV_IF_ELSE_TARGET(NV_PROVIDES_SM_100, (), (return ::cuda::std::__saturating_cast_from_64<_To>(__x);))
  }
  if constexpr (__clip_low)
  {
    __x = ::cuda::std::max(__x, static_cast<_From>(numeric_limits<_To>::min()));
  }
  if constexpr (__clip_high)
  {
    __x = ::cuda::std::min(__x, static_cast<_From>(numeric_limits<_To>::max()));
  }
  return static_cast<_To>(__x);
}
#endif // _CCCL_CUDA_COMPILATION()

_CCCL_TEMPLATE(class _To, class _From)
_CCCL_REQUIRES(__cccl_is_integer_v<_To> _CCCL_AND __cccl_is_integer_v<_From>)
[[nodiscard]] _CCCL_API constexpr _To saturating_cast(_From __x) noexcept
{
#if !_CCCL_TILE_COMPILATION()
  _CCCL_IF_NOT_CONSTEVAL_DEFAULT
  {
    NV_IF_TARGET(NV_IS_DEVICE, ({
                   if constexpr (sizeof(_From) <= sizeof(int64_t) && sizeof(_To) <= sizeof(int64_t))
                   {
                     return ::cuda::std::__saturating_cast_value_device<_To>(__x);
                   }
                 }))
  }
#endif // !_CCCL_TILE_COMPILATION()
  return ::cuda::saturating_overflow_cast<_To>(__x).value;
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___NUMERIC_SATURATING_CAST_H
