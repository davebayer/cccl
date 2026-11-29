//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___NUMERIC_SATURATING_OVERFLOW_CAST_H
#define _CUDA___NUMERIC_SATURATING_OVERFLOW_CAST_H

#include <cuda/std/detail/__config>

#if defined(_CCCL_IMPLICIT_SYSTEM_HEADER_GCC)
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__numeric/overflow_result.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__limits/numeric_limits.h>
#include <cuda/std/__type_traits/is_integer.h>
#include <cuda/std/__type_traits/is_signed.h>
#include <cuda/std/__type_traits/make_unsigned.h>
#include <cuda/std/__utility/cmp.h>
#include <cuda/std/cstdint>

#include <nv/target>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA

#if _CCCL_CUDA_COMPILATION()
template <class _To, class _From>
inline constexpr bool __is_signed_128_narrowing_v =
  ::cuda::std::is_signed_v<_From> && sizeof(_From) > sizeof(::cuda::std::int64_t)
  && ::cuda::std::is_signed_v<_To> && sizeof(_To) < sizeof(_From);

template <class _To, class _From>
inline constexpr bool __has_saturating_cast_i2i_v =
  ::cuda::std::is_signed_v<_From> && sizeof(_From) == sizeof(::cuda::std::int32_t) && sizeof(_To) < sizeof(_From);

template <class _To>
[[nodiscard]] _CCCL_CONST _CCCL_DEVICE_API _To __saturating_cast_impl_device(::cuda::std::int32_t __x) noexcept
{
  if constexpr (sizeof(_To) == sizeof(::cuda::std::int8_t))
  {
    int __ret;
    if constexpr (::cuda::std::is_signed_v<_To>)
    {
      asm("cvt.sat.s8.s32 %0, %1;" : "=r"(__ret) : "r"(__x));
    }
    else
    {
      asm("cvt.sat.u8.s32 %0, %1;" : "=r"(__ret) : "r"(__x));
    }
    return static_cast<_To>(__ret);
  }
  else if constexpr (::cuda::std::is_signed_v<_To>)
  {
    // Reuse the input register to work around incorrect negative results on Blackwell (nvbug 6423103).
    asm("cvt.sat.s16.s32 %0, %0;" : "+r"(__x));
    return static_cast<_To>(__x);
  }
  else
  {
    _To __ret;
    asm("cvt.sat.u16.s32 %0, %1;" : "=h"(__ret) : "r"(__x));
    return __ret;
  }
}

#endif // _CCCL_CUDA_COMPILATION()

template <class _To, class _From>
[[nodiscard]] _CCCL_API constexpr overflow_result<_To> __saturating_overflow_cast_generic(_From __x) noexcept
{
  if constexpr (sizeof(_From) > sizeof(::cuda::std::int64_t)
                && ::cuda::std::is_signed_v<_From> && !::cuda::std::is_signed_v<_To>)
  {
    // Clip negative inputs before using the unsigned upper-bound check.
    if (__x >= 0)
    {
      return ::cuda::__saturating_overflow_cast_generic<_To>(static_cast<::cuda::std::make_unsigned_t<_From>>(__x));
    }
    return {_To{0}, true};
  }
  else if constexpr (!::cuda::std::in_range<_To>(::cuda::std::numeric_limits<_From>::min()))
  {
    if (::cuda::std::cmp_less(__x, ::cuda::std::numeric_limits<_To>::min()))
    {
      return {::cuda::std::numeric_limits<_To>::min(), true};
    }
  }
  if constexpr (!::cuda::std::is_signed_v<_From> && sizeof(_From) > sizeof(::cuda::std::uint64_t)
                && sizeof(_To) < sizeof(_From))
  {
    // SM8x can test the discarded bits in fewer instructions at the same register count.
    NV_DISPATCH_TARGET(NV_PROVIDES_SM_90, (), NV_PROVIDES_SM_80, ({
                         if ((__x >> ::cuda::std::numeric_limits<_To>::digits) != 0)
                         {
                           return {::cuda::std::numeric_limits<_To>::max(), true};
                         }
                         return {static_cast<_To>(__x), false};
                       }))
  }
  if constexpr (!::cuda::std::in_range<_To>(::cuda::std::numeric_limits<_From>::max()))
  {
    if (::cuda::std::cmp_greater(__x, ::cuda::std::numeric_limits<_To>::max()))
    {
      return {::cuda::std::numeric_limits<_To>::max(), true};
    }
  }
  if constexpr (sizeof(_To) > sizeof(::cuda::std::int64_t) && sizeof(_From) < sizeof(_To)
                && !::cuda::std::is_signed_v<_To> && ::cuda::std::is_signed_v<_From>)
  {
    // Negative inputs were clipped above, so zero-extend the source into the wide result.
    return {static_cast<::cuda::std::make_unsigned_t<_From>>(__x), false};
  }
  return {static_cast<_To>(__x), false};
}

#if _CCCL_CUDA_COMPILATION()
template <class _To, bool _UseOverflow, class _From>
[[nodiscard]] _CCCL_DEVICE_API constexpr overflow_result<_To> __saturating_cast_from_signed_128(_From __x) noexcept
{
  using _Unsigned = ::cuda::std::make_unsigned_t<_From>;
  using _Limits   = ::cuda::std::numeric_limits<_To>;
  // Blackwell's 64-bit comparisons favor direct bounds checks when the overflow flag is used.
  NV_DISPATCH_TARGET(
    NV_PROVIDES_SM_120,
    (if constexpr (_UseOverflow) {
      if constexpr (sizeof(_To) == sizeof(::cuda::std::int32_t))
      {
        // A signed word fits exactly when sign-extending it recovers the input.
        const auto __word     = static_cast<_To>(__x);
        const bool __overflow = static_cast<_From>(__word) != __x;
        return {__overflow ? (__x < 0 ? _Limits::min() : _Limits::max()) : __word, __overflow};
      }
      return ::cuda::__saturating_overflow_cast_generic<_To>(__x);
    }),
    NV_PROVIDES_SM_100,
    (return ::cuda::__saturating_overflow_cast_generic<_To>(__x);))
  // Subtracting min() modulo 2^128 maps the destination interval to [0, 2^(digits + 1)).
  const auto __offset = static_cast<_Unsigned>(__x) - static_cast<_Unsigned>(_Limits::min());
  if ((__offset >> (_Limits::digits + 1)) != 0)
  {
    return {__x < 0 ? _Limits::min() : _Limits::max(), true};
  }
  return {static_cast<_To>(__x), false};
}
#endif // _CCCL_CUDA_COMPILATION()

_CCCL_TEMPLATE(class _To, class _From)
_CCCL_REQUIRES(::cuda::std::__cccl_is_integer_v<_To> _CCCL_AND ::cuda::std::__cccl_is_integer_v<_From>)
[[nodiscard]] _CCCL_API constexpr overflow_result<_To> saturating_overflow_cast(_From __x) noexcept
{
  const auto __result = ::cuda::__saturating_overflow_cast_generic<_To>(__x);
#if !_CCCL_TILE_COMPILATION()
  _CCCL_IF_NOT_CONSTEVAL_DEFAULT
  {
    NV_IF_TARGET(NV_PROVIDES_SM_75, ({
                   if constexpr (::cuda::__has_saturating_cast_i2i_v<_To, _From>)
                   {
                     const auto __value = ::cuda::__saturating_cast_impl_device<_To>(__x);
                     _CCCL_ASSUME(__value == __result.value);
                     return {__value, __result.overflow};
                   }
                   if constexpr (::cuda::__is_signed_128_narrowing_v<_To, _From>)
                   {
                     return ::cuda::__saturating_cast_from_signed_128<_To, true>(__x);
                   }
                 }))
  }
#endif // !_CCCL_TILE_COMPILATION()
  return __result;
}

_CCCL_END_NAMESPACE_CUDA

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA___NUMERIC_SATURATING_OVERFLOW_CAST_H
