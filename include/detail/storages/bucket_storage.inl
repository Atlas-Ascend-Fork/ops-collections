/*
 * Copyright (c) 2022-2025， NVIDIA CPRPORATION.
 * Copyright (c) Huawei Technologies Co., Ltd. 2026.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include <acl/acl.h>

#include <cstddef>
#include <limits>
#include <new>

#include "detail/open_addressing/kernels.h"
#include "tiling/platform/platform_ascendc.h"
#include "utility/kernel_launch_utils.h"

namespace aclco {

namespace {
// 向上取整到 BucketSize 倍数，并防回绕/溢出：容量接近 SizeType 上限时，
// 取整结果可能越过 SizeType 最大值（此时 cap + (BucketSize-1) 在 size_t 加法中
// 也必然溢出），若直接 cast 回 Extent 会回绕成小值（如 0），使 Capacity() 与实际分配失配。
// 此时饱和到 SizeType 内最大的 BucketSize 倍数；比较用减法形式，避免任何溢出。
template <typename SizeType, int32_t BucketSize>
constexpr SizeType RoundUpToBucketSize(SizeType capacity) noexcept
{
  static_assert(BucketSize > 0, "BucketSize must be positive");
  const std::size_t bucket = static_cast<std::size_t>(BucketSize);
  const std::size_t cap = static_cast<std::size_t>(capacity);
  const std::size_t maxValue = static_cast<std::size_t>(std::numeric_limits<SizeType>::max());
  const std::size_t maxBucketMultiple = maxValue / bucket * bucket;
  if (bucket - 1U > maxValue - cap) {
    return static_cast<SizeType>(maxBucketMultiple);
  }
  const std::size_t remainder = cap % bucket;
  if (remainder == 0) {
    return static_cast<SizeType>(cap);
  }
  return static_cast<SizeType>(cap - remainder + bucket);
}
} // namespace

template <typename T, int32_t BucketSize, typename Extent, typename Allocator>
constexpr BucketStorage<T, BucketSize, Extent, Allocator>::BucketStorage(
  Extent capacity, Allocator const& allocator)
  : extent_{RoundUpToBucketSize<SizeType, BucketSize>(static_cast<SizeType>(capacity))},
  allocator_{allocator},
  slots_{nullptr, SlotDeleterType{allocator_}}
{
  slots_.reset(allocator_.Allocate(this->Capacity()));
  if (static_cast<std::size_t>(this->Capacity()) != 0 && !slots_) {
    throw std::bad_alloc{};
  }
}

template <typename T, int32_t BucketSize, typename Extent, typename Allocator>
constexpr typename BucketStorage<T, BucketSize, Extent, Allocator>::ValueType*
BucketStorage<T, BucketSize, Extent, Allocator>::Data() const noexcept
{
  return slots_.get();
}

template <typename T, int32_t BucketSize, typename Extent, typename Allocator>
void BucketStorage<T, BucketSize, Extent, Allocator>::Initialize(ValueType* key, aclrtStream stream)
{
  this->InitializeAsync(key, stream);
  uint32_t ret = aclrtSynchronizeStream(stream);
  CheckRet(ret, "aclrtSynchronizeStream in BucketStorage::Initialize");
}

template <typename T, int32_t BucketSize, typename Extent, typename Allocator>
void BucketStorage<T, BucketSize, Extent, Allocator>::InitializeAsync(ValueType* key, aclrtStream stream)
{
  if (this->Capacity() == 0) {
    return;
  }
  // auto aivCoreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAiv();
  // 设置blockNum = 64时，性能有提升
  aclco::Clear<ValueType><<<64, 0, stream>>>(
    (uint8_t*)this->Data(),
    this->Capacity(),
    (uint8_t*)key);
}

template <typename T, int32_t BucketSize, typename Extent, typename Allocator>
constexpr typename BucketStorage<T, BucketSize, Extent, Allocator>::SizeType
BucketStorage<T, BucketSize, Extent, Allocator>::Capacity() const noexcept
{
  return static_cast<SizeType>(extent_);
}

template <typename T, int32_t BucketSize, typename Extent, typename Allocator>
constexpr typename BucketStorage<T, BucketSize, Extent, Allocator>::ExtentType
BucketStorage<T, BucketSize, Extent, Allocator>::GetExtent() const noexcept
{
  return extent_;
}

} // namespace aclco
