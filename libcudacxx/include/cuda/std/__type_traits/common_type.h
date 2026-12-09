//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___TYPE_TRAITS_COMMON_TYPE_H
#define _CUDA_STD___TYPE_TRAITS_COMMON_TYPE_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/decay.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_arithmetic.h>
#include <cuda/std/__type_traits/is_extended_floating_point.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/remove_cvref.h>
#include <cuda/std/__type_traits/type_identity.h>
#include <cuda/std/__type_traits/void_t.h>
#include <cuda/std/__utility/declval.h>

#include <cuda/std/__cccl/prologue.h>

// NVCC uses its host compiler's feature detection and supports this builtin starting in 13.1.
#if _CCCL_HAS_BUILTIN(__builtin_common_type) && !_CCCL_CUDA_COMPILER(NVCC, <, 13, 1)
#  define _CCCL_BUILTIN_COMMON_TYPE(...) __builtin_common_type<__VA_ARGS__>
#endif // _CCCL_HAS_BUILTIN(__builtin_common_type) && !_CCCL_CUDA_COMPILER(NVCC, <, 13, 1)

_CCCL_BEGIN_NAMESPACE_CUDA_STD

template <class... _Tp>
struct _CCCL_TYPE_VISIBILITY_DEFAULT common_type;

template <class... _Tp>
using common_type_t _CCCL_NODEBUG = typename common_type<_Tp...>::type;

// Let COND_RES(X, Y) be:
template <class _Tp, class _Up>
using __cond_type _CCCL_NODEBUG = decltype(false ? declval<_Tp>() : declval<_Up>());

// The operands have already decayed. Promote extended floating-point types such as __half to float
// when the conditional expressions fail.
template <class _Tp, class _Up, class = void>
struct __common_type_extended_floating_point
{};

#if !defined(__CUDA_NO_HALF_CONVERSIONS__) && !defined(__CUDA_NO_HALF_OPERATORS__) \
  && !defined(__CUDA_NO_BFLOAT16_CONVERSIONS__) && !defined(__CUDA_NO_BFLOAT16_OPERATORS__)
template <class _Tp, class _Up>
struct __common_type_extended_floating_point<_Tp,
                                             _Up,
                                             enable_if_t<__is_extended_floating_point_v<_Tp> && is_arithmetic_v<_Up>>>
{
  using type _CCCL_NODEBUG = common_type_t<float, _Up>;
};

template <class _Tp, class _Up>
struct __common_type_extended_floating_point<_Tp,
                                             _Up,
                                             enable_if_t<is_arithmetic_v<_Tp> && __is_extended_floating_point_v<_Up>>>
{
  using type _CCCL_NODEBUG = common_type_t<_Tp, float>;
};
#endif // extended floating point as arithmetic type

template <class _Tp, class _Up, class = void>
struct __common_type3 : __common_type_extended_floating_point<_Tp, _Up>
{};

#if _CCCL_STD_VER >= 2020
// sub-bullet 4 - "if COND_RES(CREF(D1), CREF(D2)) denotes a type..."
template <class _Tp, class _Up>
struct __common_type3<_Tp, _Up, void_t<__cond_type<const _Tp&, const _Up&>>>
{
  using type _CCCL_NODEBUG = remove_cvref_t<__cond_type<const _Tp&, const _Up&>>;
};
#endif // _CCCL_STD_VER >= 2020

// MSVC has a bug in its declval handling, where it happily accepts __cond_type<_Tp, _Up>, even though both
// branches have diverging return types, this happens for extended floating point types
template <class _Tp, class _Up>
using __msvc_declval_workaround _CCCL_NODEBUG =
#if _CCCL_COMPILER(MSVC)
  enable_if_t<is_same_v<__cond_type<_Tp, _Up>, __cond_type<_Up, _Tp>>>;
#else // ^^^ _CCCL_COMPILER(MSVC) ^^^ / vvv !_CCCL_COMPILER(MSVC) vvv
  void;
#endif // !_CCCL_COMPILER(MSVC)

// bullet 1 - sizeof...(Tp) == 0

template <>
struct _CCCL_TYPE_VISIBILITY_DEFAULT common_type<>
{};

// bullet 2 - sizeof...(Tp) == 1

template <class _Tp>
struct _CCCL_TYPE_VISIBILITY_DEFAULT common_type<_Tp> : public common_type<_Tp, _Tp>
{};

// bullet 3 - sizeof...(Tp) == 2

// sub-bullet 1 - "If is_same_v<T1, D1> is false or ..."
template <class _Tp, class _Up, class _D1 = decay_t<_Tp>, class _D2 = decay_t<_Up>, class = void>
struct __common_type2 : _If<is_same_v<_Tp, _D1> && is_same_v<_Up, _D2>, __common_type3<_Tp, _Up>, common_type<_D1, _D2>>
{};

// sub-bullet 3 - If both operands are decayed, the conditional result only needs its cvref qualifiers removed.
template <class _Tp, class _Up>
struct __common_type2<_Tp, _Up, _Tp, _Up, void_t<__cond_type<_Tp, _Up>, __msvc_declval_workaround<_Tp, _Up>>>
{
  using type _CCCL_NODEBUG = remove_cvref_t<__cond_type<_Tp, _Up>>;
};

template <class _Tp, class _Up>
struct _CCCL_TYPE_VISIBILITY_DEFAULT common_type<_Tp, _Up> : __common_type2<_Tp, _Up>
{};

// bullet 4 - sizeof...(Tp) > 2

#if defined(_CCCL_BUILTIN_COMMON_TYPE) && _CCCL_CUDA_COMPILER(NVCC)
// NVCC decays qualified function types before calling the binary trait. Wrap the operands and the
// intermediate results so that common_type_t receives the original types at every step.
template <class _Lhs, class _Rhs>
using __common_type_combine _CCCL_NODEBUG = type_identity<common_type_t<typename _Lhs::type, typename _Rhs::type>>;

template <class... _Ts>
using __common_type_fold_t _CCCL_NODEBUG =
  _CCCL_BUILTIN_COMMON_TYPE(__common_type_combine, type_identity_t, common_type<>, type_identity<_Ts>...);
#elif defined(_CCCL_BUILTIN_COMMON_TYPE)
// Fold through common_type_t so that class types use the binary trait's xvalue conversions and CUDA promotions.
template <class... _Ts>
using __common_type_fold_t
  _CCCL_NODEBUG = _CCCL_BUILTIN_COMMON_TYPE(common_type_t, type_identity, common_type<>, _Ts...);
#else // ^^^ _CCCL_BUILTIN_COMMON_TYPE ^^^ / vvv !_CCCL_BUILTIN_COMMON_TYPE vvv
template <class, class...>
struct __common_type_fold
{};

template <class _Tp>
struct __common_type_fold<void, _Tp> : type_identity<_Tp>
{};

template <class _Tp, class _Up>
struct __common_type_fold<void_t<common_type_t<_Tp, _Up>>, _Tp, _Up> : type_identity<common_type_t<_Tp, _Up>>
{};

// Resolve two consecutive pairs per instantiation. Substitution stops at the first missing common type.
template <class _Tp, class _Up, class _Vp>
using __common_type_fold3_t _CCCL_NODEBUG = common_type_t<common_type_t<_Tp, _Up>, _Vp>;

template <class _Tp, class _Up, class _Vp, class... _Rest>
struct __common_type_fold<void_t<__common_type_fold3_t<_Tp, _Up, _Vp>>, _Tp, _Up, _Vp, _Rest...>
    : __common_type_fold<void, __common_type_fold3_t<_Tp, _Up, _Vp>, _Rest...>
{};

template <class... _Ts>
using __common_type_fold_t _CCCL_NODEBUG = __common_type_fold<void, _Ts...>;
#endif // !_CCCL_BUILTIN_COMMON_TYPE

template <class... _Ts>
struct _CCCL_TYPE_VISIBILITY_DEFAULT common_type : __common_type_fold_t<_Ts...>
{};

template <class, class, class = void>
inline constexpr bool __has_common_type = false;

template <class _Tp, class _Up>
inline constexpr bool __has_common_type<_Tp, _Up, void_t<common_type_t<_Tp, _Up>>> = true;

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___TYPE_TRAITS_COMMON_TYPE_H
