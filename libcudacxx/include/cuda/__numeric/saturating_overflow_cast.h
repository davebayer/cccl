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
#include <cuda/std/__type_traits/is_unsigned.h>
#include <cuda/std/__utility/cmp.h>
#include <cuda/std/cstdint>

#include <nv/target>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA

// clang-tidy thinks that branches in __saturating_cast_impl_device are all the same.
// NOLINTBEGIN(bugprone-branch-clone)

#if _CCCL_CUDA_COMPILATION()
_CCCL_TEMPLATE(class _To, class _From)
_CCCL_REQUIRES((sizeof(_To) == sizeof(::cuda::std::int8_t)))
[[nodiscard]] _CCCL_CONST _CCCL_DEVICE_API _To __saturating_cast_impl_device(_From __x) noexcept
{
  [[maybe_unused]] int __ret;

  if constexpr (sizeof(_From) == sizeof(::cuda::std::int8_t))
  {
    if constexpr (::cuda::std::is_signed_v<_To> && ::cuda::std::is_unsigned_v<_From>)
    {
      asm("cvt.sat.s8.u8 %0, %1;" : "=r"(__ret) : "r"(int{__x}));
      return static_cast<_To>(__ret);
    }
    else if constexpr (::cuda::std::is_unsigned_v<_To> && ::cuda::std::is_signed_v<_From>)
    {
      asm("cvt.sat.u8.s8 %0, %1;" : "=r"(__ret) : "r"(int{__x}));
      return static_cast<_To>(__ret);
    }
    else
    {
      return __x;
    }
  }
  else if constexpr (sizeof(_From) == sizeof(::cuda::std::int16_t))
  {
    if constexpr (::cuda::std::is_signed_v<_To> && ::cuda::std::is_signed_v<_From>)
    {
      asm("cvt.sat.s8.s16 %0, %1;" : "=r"(__ret) : "h"(__x));
      return static_cast<_To>(__ret);
    }
    else if constexpr (::cuda::std::is_signed_v<_To> && ::cuda::std::is_unsigned_v<_From>)
    {
      asm("cvt.sat.s8.u16 %0, %1;" : "=r"(__ret) : "h"(__x));
      return static_cast<_To>(__ret);
    }
    else if constexpr (::cuda::std::is_unsigned_v<_To> && ::cuda::std::is_signed_v<_From>)
    {
      asm("cvt.sat.u8.s16 %0, %1;" : "=r"(__ret) : "h"(__x));
      return static_cast<_To>(__ret);
    }
    else
    {
      asm("cvt.sat.u8.u16 %0, %1;" : "=r"(__ret) : "h"(__x));
      return static_cast<_To>(__ret);
    }
  }
  else if constexpr (sizeof(_From) == sizeof(::cuda::std::int32_t))
  {
    if constexpr (::cuda::std::is_signed_v<_To> && ::cuda::std::is_signed_v<_From>)
    {
      asm("cvt.sat.s8.s32 %0, %1;" : "=r"(__ret) : "r"(__x));
      return static_cast<_To>(__ret);
    }
    else if constexpr (::cuda::std::is_signed_v<_To> && ::cuda::std::is_unsigned_v<_From>)
    {
      asm("cvt.sat.s8.u32 %0, %1;" : "=r"(__ret) : "r"(__x));
      return static_cast<_To>(__ret);
    }
    else if constexpr (::cuda::std::is_unsigned_v<_To> && ::cuda::std::is_signed_v<_From>)
    {
      asm("cvt.sat.u8.s32 %0, %1;" : "=r"(__ret) : "r"(__x));
      return static_cast<_To>(__ret);
    }
    else
    {
      asm("cvt.sat.u8.u32 %0, %1;" : "=r"(__ret) : "r"(__x));
      return static_cast<_To>(__ret);
    }
  }
  else // sizeof(_From) == sizeof(::cuda::std::int64_t)
  {
    if constexpr (::cuda::std::is_signed_v<_To> && ::cuda::std::is_signed_v<_From>)
    {
      asm("cvt.sat.s8.s64 %0, %1;" : "=r"(__ret) : "l"(__x));
      return static_cast<_To>(__ret);
    }
    else if constexpr (::cuda::std::is_signed_v<_To> && ::cuda::std::is_unsigned_v<_From>)
    {
      asm("cvt.sat.s8.u64 %0, %1;" : "=r"(__ret) : "l"(__x));
      return static_cast<_To>(__ret);
    }
    else if constexpr (::cuda::std::is_unsigned_v<_To> && ::cuda::std::is_signed_v<_From>)
    {
      asm("cvt.sat.u8.s64 %0, %1;" : "=r"(__ret) : "l"(__x));
      return static_cast<_To>(__ret);
    }
    else
    {
      asm("cvt.sat.u8.u64 %0, %1;" : "=r"(__ret) : "l"(__x));
      return static_cast<_To>(__ret);
    }
  }
}

_CCCL_TEMPLATE(class _To, class _From)
_CCCL_REQUIRES((sizeof(_To) == sizeof(::cuda::std::int16_t)))
[[nodiscard]] _CCCL_CONST _CCCL_DEVICE_API _To __saturating_cast_impl_device(_From __x) noexcept
{
  [[maybe_unused]] _To __ret;

  if constexpr (sizeof(_From) == sizeof(::cuda::std::int8_t))
  {
    if constexpr (::cuda::std::is_unsigned_v<_To> && ::cuda::std::is_signed_v<_From>)
    {
      asm("cvt.sat.u16.s8 %0, %1;" : "=h"(__ret) : "r"(int{__x}));
      return __ret;
    }
    else
    {
      return static_cast<_To>(__x);
    }
  }
  else if constexpr (sizeof(_From) == sizeof(::cuda::std::int16_t))
  {
    if constexpr (::cuda::std::is_signed_v<_To> && ::cuda::std::is_unsigned_v<_From>)
    {
      asm("cvt.sat.s16.u16 %0, %1;" : "=h"(__ret) : "h"(__x));
      return __ret;
    }
    else if constexpr (::cuda::std::is_unsigned_v<_To> && ::cuda::std::is_signed_v<_From>)
    {
      asm("cvt.sat.u16.s16 %0, %1;" : "=h"(__ret) : "h"(__x));
      return __ret;
    }
    else
    {
      return __x;
    }
  }
  else if constexpr (sizeof(_From) == sizeof(::cuda::std::int32_t))
  {
    if constexpr (::cuda::std::is_signed_v<_To> && ::cuda::std::is_signed_v<_From>)
    {
      // There is a bug on Blackwell this PTX instruction giving invalid result for negative inputs (nvbug 6423103).
      // Converting to the same 32-bit register and then casting to short is a workaround for this bug.
      asm("cvt.sat.s16.s32 %0, %0;" : "+r"(__x));
      return static_cast<_To>(__x);
    }
    else if constexpr (::cuda::std::is_signed_v<_To> && ::cuda::std::is_unsigned_v<_From>)
    {
      asm("cvt.sat.s16.u32 %0, %1;" : "=h"(__ret) : "r"(__x));
      return __ret;
    }
    else if constexpr (::cuda::std::is_unsigned_v<_To> && ::cuda::std::is_signed_v<_From>)
    {
      asm("cvt.sat.u16.s32 %0, %1;" : "=h"(__ret) : "r"(__x));
      return __ret;
    }
    else
    {
      asm("cvt.sat.u16.u32 %0, %1;" : "=h"(__ret) : "r"(__x));
      return __ret;
    }
  }
  else // sizeof(_From) == sizeof(::cuda::std::int64_t)
  {
    if constexpr (::cuda::std::is_signed_v<_To> && ::cuda::std::is_signed_v<_From>)
    {
      // There is a bug on Blackwell this PTX instruction giving invalid result for negative inputs (nvbug 6423103).
      // Converting to the same 64-bit register and then casting to short is a workaround for this bug.
      asm("cvt.sat.s16.s64 %0, %0;" : "+l"(__x));
      return static_cast<_To>(__x);
    }
    else if constexpr (::cuda::std::is_signed_v<_To> && ::cuda::std::is_unsigned_v<_From>)
    {
      asm("cvt.sat.s16.u64 %0, %1;" : "=h"(__ret) : "l"(__x));
      return __ret;
    }
    else if constexpr (::cuda::std::is_unsigned_v<_To> && ::cuda::std::is_signed_v<_From>)
    {
      asm("cvt.sat.u16.s64 %0, %1;" : "=h"(__ret) : "l"(__x));
      return __ret;
    }
    else
    {
      asm("cvt.sat.u16.u64 %0, %1;" : "=h"(__ret) : "l"(__x));
      return __ret;
    }
  }
}

_CCCL_TEMPLATE(class _To, class _From)
_CCCL_REQUIRES((sizeof(_To) == sizeof(::cuda::std::int32_t)))
[[nodiscard]] _CCCL_CONST _CCCL_DEVICE_API _To __saturating_cast_impl_device(_From __x) noexcept
{
  [[maybe_unused]] _To __ret;

  if constexpr (sizeof(_From) == sizeof(::cuda::std::int8_t))
  {
    if constexpr (::cuda::std::is_unsigned_v<_To> && ::cuda::std::is_signed_v<_From>)
    {
      asm("cvt.sat.u32.s8 %0, %1;" : "=r"(__ret) : "r"(int{__x}));
      return __ret;
    }
    else
    {
      return static_cast<_To>(__x);
    }
  }
  else if constexpr (sizeof(_From) == sizeof(::cuda::std::int16_t))
  {
    if constexpr (::cuda::std::is_unsigned_v<_To> && ::cuda::std::is_signed_v<_From>)
    {
      asm("cvt.sat.u32.s16 %0, %1;" : "=r"(__ret) : "h"(__x));
      return __ret;
    }
    else
    {
      return static_cast<_To>(__x);
    }
  }
  else if constexpr (sizeof(_From) == sizeof(::cuda::std::int32_t))
  {
    if constexpr (::cuda::std::is_signed_v<_To> && ::cuda::std::is_unsigned_v<_From>)
    {
      asm("cvt.sat.s32.u32 %0, %1;" : "=r"(__ret) : "r"(__x));
      return __ret;
    }
    else if constexpr (::cuda::std::is_unsigned_v<_To> && ::cuda::std::is_signed_v<_From>)
    {
      asm("cvt.sat.u32.s32 %0, %1;" : "=r"(__ret) : "r"(__x));
      return __ret;
    }
    else
    {
      return __x;
    }
  }
  else // sizeof(_From) == sizeof(::cuda::std::int64_t)
  {
    if constexpr (::cuda::std::is_signed_v<_To> && ::cuda::std::is_signed_v<_From>)
    {
      asm("cvt.sat.s32.s64 %0, %1;" : "=r"(__ret) : "l"(__x));
      return __ret;
    }
    else if constexpr (::cuda::std::is_signed_v<_To> && ::cuda::std::is_unsigned_v<_From>)
    {
      asm("cvt.sat.s32.u64 %0, %1;" : "=r"(__ret) : "l"(__x));
      return __ret;
    }
    else if constexpr (::cuda::std::is_unsigned_v<_To> && ::cuda::std::is_signed_v<_From>)
    {
      asm("cvt.sat.u32.s64 %0, %1;" : "=r"(__ret) : "l"(__x));
      return __ret;
    }
    else
    {
      asm("cvt.sat.u32.u64 %0, %1;" : "=r"(__ret) : "l"(__x));
      return __ret;
    }
  }
}

_CCCL_TEMPLATE(class _To, class _From)
_CCCL_REQUIRES((sizeof(_To) == sizeof(::cuda::std::int64_t)))
[[nodiscard]] _CCCL_CONST _CCCL_DEVICE_API _To __saturating_cast_impl_device(_From __x) noexcept
{
  [[maybe_unused]] _To __ret;

  if constexpr (sizeof(_From) == sizeof(::cuda::std::int8_t))
  {
    if constexpr (::cuda::std::is_unsigned_v<_To> && ::cuda::std::is_signed_v<_From>)
    {
      asm("cvt.sat.u64.s8 %0, %1;" : "=l"(__ret) : "r"(int{__x}));
      return __ret;
    }
    else
    {
      return static_cast<_To>(__x);
    }
  }
  else if constexpr (sizeof(_From) == sizeof(::cuda::std::int16_t))
  {
    if constexpr (::cuda::std::is_unsigned_v<_To> && ::cuda::std::is_signed_v<_From>)
    {
      asm("cvt.sat.u64.s16 %0, %1;" : "=l"(__ret) : "h"(__x));
      return __ret;
    }
    else
    {
      return static_cast<_To>(__x);
    }
  }
  else if constexpr (sizeof(_From) == sizeof(::cuda::std::int32_t))
  {
    if constexpr (::cuda::std::is_unsigned_v<_To> && ::cuda::std::is_signed_v<_From>)
    {
      asm("cvt.sat.u64.s32 %0, %1;" : "=l"(__ret) : "r"(__x));
      return __ret;
    }
    else
    {
      return static_cast<_To>(__x);
    }
  }
  else // sizeof(_From) == sizeof(::cuda::std::int64_t)
  {
    if constexpr (::cuda::std::is_signed_v<_To> && ::cuda::std::is_unsigned_v<_From>)
    {
      asm("cvt.sat.s64.u64 %0, %1;" : "=l"(__ret) : "l"(__x));
      return __ret;
    }
    else if constexpr (::cuda::std::is_unsigned_v<_To> && ::cuda::std::is_signed_v<_From>)
    {
      asm("cvt.sat.u64.s64 %0, %1;" : "=l"(__ret) : "l"(__x));
      return __ret;
    }
    else
    {
      return __x;
    }
  }
}

#endif // _CCCL_CUDA_COMPILATION()

// NOLINTEND(bugprone-branch-clone)

template <class _To, class _From>
[[nodiscard]] _CCCL_CONST _CCCL_API constexpr overflow_result<_To> __saturating_overflow_cast_generic(_From __x) noexcept
{
  if constexpr (!::cuda::std::in_range<_To>(::cuda::std::numeric_limits<_From>::min()))
  {
    if (::cuda::std::cmp_less(__x, ::cuda::std::numeric_limits<_To>::min()))
    {
      return {::cuda::std::numeric_limits<_To>::min(), true};
    }
  }
  if constexpr (!::cuda::std::in_range<_To>(::cuda::std::numeric_limits<_From>::max()))
  {
    if (::cuda::std::cmp_greater(__x, ::cuda::std::numeric_limits<_To>::max()))
    {
      return {::cuda::std::numeric_limits<_To>::max(), true};
    }
  }
  return {static_cast<_To>(__x), false};
}

_CCCL_TEMPLATE(class _To, class _From)
_CCCL_REQUIRES(::cuda::std::__cccl_is_integer_v<_To> _CCCL_AND ::cuda::std::__cccl_is_integer_v<_From>)
[[nodiscard]] _CCCL_API constexpr overflow_result<_To> saturating_overflow_cast(_From __x) noexcept
{
#if !_CCCL_TILE_COMPILATION()
  _CCCL_IF_NOT_CONSTEVAL_DEFAULT
  {
    NV_IF_TARGET(
      NV_IS_DEVICE, ({
        if constexpr (sizeof(_To) <= sizeof(::cuda::std::int64_t) && sizeof(_From) <= sizeof(::cuda::std::int64_t))
        {
          const auto __value = ::cuda::__saturating_cast_impl_device<_To>(__x);
          _CCCL_ASSUME(__value == ::cuda::__saturating_overflow_cast_generic<_To>(__x).value);
          // A clipped endpoint lies between zero and the input, so it fits in the source type.
          return {__value, static_cast<_From>(__value) != __x};
        }
      }))
  }
#endif // !_CCCL_TILE_COMPILATION()
  return ::cuda::__saturating_overflow_cast_generic<_To>(__x);
}

_CCCL_END_NAMESPACE_CUDA

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA___NUMERIC_SATURATING_OVERFLOW_CAST_H
