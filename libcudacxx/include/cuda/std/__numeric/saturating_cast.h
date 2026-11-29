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
#include <cuda/std/__utility/cmp.h>
#include <cuda/std/cstdint>

#include <nv/target>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

#if _CCCL_CUDA_COMPILATION()
template <class _To, class _From>
[[nodiscard]] _CCCL_DEVICE_API _To __saturating_cast_value_device(_From __x) noexcept
{
  if constexpr (::cuda::__has_saturating_cast_i2i_v<_To, _From>)
  {
    return ::cuda::__saturating_cast_impl_device<_To>(__x);
  }

  constexpr bool __clip_low  = !::cuda::std::in_range<_To>(numeric_limits<_From>::min());
  constexpr bool __clip_high = !::cuda::std::in_range<_To>(numeric_limits<_From>::max());
  if constexpr (__clip_low && !__clip_high && sizeof(_From) <= sizeof(int32_t))
  {
    const auto __word = static_cast<int32_t>(__x);
    if constexpr (sizeof(_From) == sizeof(int8_t) && sizeof(_To) > sizeof(_From))
    {
      // Subtracting the negative part keeps the byte clamp in a full-width register.
      return static_cast<uint32_t>(__word - ::cuda::std::min(__word, int32_t{0}));
    }
    // Zero-extend the clamped word when widening to an unsigned destination.
    return static_cast<uint32_t>(::cuda::std::max(__word, int32_t{0}));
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
    NV_IF_TARGET(NV_PROVIDES_SM_75, ({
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
