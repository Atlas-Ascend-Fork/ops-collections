/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <catch2/catch_test_macros.hpp>

#include <acl/acl.h>
#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "pair.h"
#include "bucket_storage.h"
#include "detail/storages/arg_storage.h"
#include "utility/allocator.h"

#include "../common/acl_env.h"

namespace {
template <typename T, typename Extent = std::uint32_t>
void RequireArgStorageRoundTrip(T value)
{
  aclco::ArgStorage<T, Extent> storage;
  static_assert(std::is_same_v<decltype(storage.LoadToHost()), T>, "readback must return the value type");
  storage.Initialize(value);
  REQUIRE(storage.LoadToHost() == value);
  REQUIRE(storage.Capacity() == sizeof(T));
}

struct AllocStats {
  std::atomic<int> allocs{0};
  std::atomic<int> frees{0};
  std::atomic<int> identityMismatch{0};
  std::atomic<std::uint64_t> ownerId{0};
};

template <typename T>
class TrackingAllocator {
 public:
  using ValueType = T;
  using value_type = T;

  explicit TrackingAllocator(std::uint64_t id = 0, std::shared_ptr<AllocStats> stats = std::make_shared<AllocStats>())
    : id_{id}, stats_{std::move(stats)}
  {
  }

  template <class U>
  TrackingAllocator(TrackingAllocator<U> const& other) noexcept
    : id_{other.id_}, stats_{other.stats_}
  {
  }

  ValueType* Allocate(std::size_t n)
  {
    void* memory = nullptr;
    if (aclrtMalloc(&memory, sizeof(ValueType) * n, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
      return nullptr;
    }
    stats_->ownerId.store(id_);
    stats_->allocs.fetch_add(1);
    return static_cast<ValueType*>(memory);
  }

  void Deallocate(ValueType* p)
  {
    if (p == nullptr) {
      return;
    }
    if (id_ != stats_->ownerId.load()) {
      stats_->identityMismatch.fetch_add(1);
    }
    (void)aclrtFree(p);
    stats_->frees.fetch_add(1);
  }

  std::uint64_t id_;
  std::shared_ptr<AllocStats> stats_;
};

template <typename T>
class ThrowingCopyAllocator {
 public:
  using ValueType = T;
  using value_type = T;

  ThrowingCopyAllocator() = default;
  ThrowingCopyAllocator(ThrowingCopyAllocator const&)
  {
    throw std::runtime_error("allocator copy failed");
  }
  ThrowingCopyAllocator& operator=(ThrowingCopyAllocator const&) = delete;

  ValueType* Allocate(std::size_t)
  {
    return nullptr;
  }
  void Deallocate(ValueType*) {}
};

// 仅用于验证容量取整/饱和语义的桩分配器：不真正分配，返回固定非空指针，
// 记录最后一次请求的元素数，析构路径的 Deallocate 为空操作。
template <typename T>
class FakeAllocator {
 public:
  using ValueType = T;
  using value_type = T;

  FakeAllocator() = default;
  template <class U>
  FakeAllocator(FakeAllocator<U> const&) noexcept
  {
  }

  ValueType* Allocate(std::size_t n)
  {
    lastRequest = n;
    return reinterpret_cast<ValueType*>(0x1000);
  }
  void Deallocate(ValueType*) {}

  std::size_t lastRequest = 0;
};
} // namespace

TEST_CASE("ArgStorage LoadToHost preserves the value type and size", "[storage][arg_storage]")
{
  aclco::test::AclGlobalGuard aclGlobal{};

  SECTION("uint32 value has the same width as the default extent") {
    RequireArgStorageRoundTrip<std::uint32_t>(0xaabbccddU);
  }
  SECTION("uint64 value is wider than the default extent") {
    RequireArgStorageRoundTrip<std::uint64_t>(0x1122334455667788ULL);
  }
  SECTION("float value retains its fractional part") {
    RequireArgStorageRoundTrip<float>(1.5f);
  }
  SECTION("double value retains its sign and fractional part") {
    RequireArgStorageRoundTrip<double>(-2.25);
  }
  SECTION("uint16 value is narrower than a uint64 extent") {
    RequireArgStorageRoundTrip<std::uint16_t, std::uint64_t>(0xabcdu);
  }
}

TEST_CASE("ArgStorage move construction detaches from the destroyed source allocator", "[storage][move][issue93]")
{
  aclco::test::AclGlobalGuard aclGlobal{};

  auto stats = std::make_shared<AllocStats>();
  constexpr std::uint32_t value = 123U;
  using Storage = aclco::ArgStorage<std::uint32_t, std::uint32_t, TrackingAllocator<std::uint32_t>>;

  auto makeMoved = [](TrackingAllocator<std::uint32_t>& alloc) {
    Storage source{alloc};
    source.Initialize(value);
    return source;
  };

  TrackingAllocator<std::uint32_t> alloc{7U, stats};
  {
    Storage dest = makeMoved(alloc);
    REQUIRE(dest.LoadToHost() == value);
    REQUIRE(stats->frees.load() == 0);
  }
  REQUIRE(stats->allocs.load() == 1);
  REQUIRE(stats->frees.load() == 1);
  REQUIRE(stats->identityMismatch.load() == 0);
}

TEST_CASE("ArgStorage chained move keeps exactly one deallocation", "[storage][move][issue93]")
{
  aclco::test::AclGlobalGuard aclGlobal{};

  auto stats = std::make_shared<AllocStats>();
  constexpr std::uint32_t value = 0xfeedbeefU;
  using Storage = aclco::ArgStorage<std::uint32_t, std::uint32_t, TrackingAllocator<std::uint32_t>>;

  auto makeChained = [](TrackingAllocator<std::uint32_t>& alloc) {
    Storage first{alloc};
    first.Initialize(value);
    Storage second{std::move(first)};
    return second;
  };

  TrackingAllocator<std::uint32_t> alloc{11U, stats};
  {
    Storage third = makeChained(alloc);
    REQUIRE(third.LoadToHost() == value);
    REQUIRE(stats->frees.load() == 0);
  }
  REQUIRE(stats->allocs.load() == 1);
  REQUIRE(stats->frees.load() == 1);
  REQUIRE(stats->identityMismatch.load() == 0);
}

TEST_CASE("ArgStorage move assignment frees the previous slot once", "[storage][move][issue93]")
{
  aclco::test::AclGlobalGuard aclGlobal{};

  auto stats = std::make_shared<AllocStats>();
  {
    TrackingAllocator<std::uint32_t> alloc{13U, stats};
    using Storage = aclco::ArgStorage<std::uint32_t, std::uint32_t, TrackingAllocator<std::uint32_t>>;
    Storage dest{alloc};
    dest.Initialize(1U);

    Storage source{alloc};
    source.Initialize(2U);
    dest = std::move(source);
    REQUIRE(dest.LoadToHost() == 2U);
  }
  REQUIRE(stats->allocs.load() == 2);
  REQUIRE(stats->frees.load() == 2);
  REQUIRE(stats->identityMismatch.load() == 0);
}

TEST_CASE("ArgStorage move construction works with the default allocator", "[storage][move][issue93]")
{
  aclco::test::AclGlobalGuard aclGlobal{};

  aclco::ArgStorage<std::uint32_t> source;
  source.Initialize(0x12345678U);
  aclco::ArgStorage<std::uint32_t> dest{std::move(source)};
  REQUIRE(dest.LoadToHost() == 0x12345678U);
}

TEST_CASE("BucketStorage move construction detaches from the destroyed source allocator", "[storage][move][issue93]")
{
  aclco::test::AclGlobalGuard aclGlobal{};
  aclco::test::AclStreamGuard streamGuard{};

  using ValueType = aclco::Pair<std::uint32_t, std::uint32_t>;
  using Storage = aclco::BucketStorage<ValueType, 5, std::uint32_t, TrackingAllocator<ValueType>>;
  auto stats = std::make_shared<AllocStats>();

  auto makeMoved = [](TrackingAllocator<ValueType>& alloc) {
    Storage source{20, alloc};
    return source;
  };

  TrackingAllocator<ValueType> alloc{17U, stats};
  {
    Storage dest = makeMoved(alloc);
    REQUIRE(dest.Capacity() == 20);
    REQUIRE(stats->frees.load() == 0);
  }
  REQUIRE(stats->allocs.load() == 1);
  REQUIRE(stats->frees.load() == 1);
  REQUIRE(stats->identityMismatch.load() == 0);
}

TEST_CASE("ArgStorage constructor propagates allocator copy failures", "[storage][exception][issue93]")
{
  aclco::test::AclGlobalGuard aclGlobal{};

  ThrowingCopyAllocator<std::uint32_t> alloc;
  REQUIRE_THROWS_AS((aclco::ArgStorage<std::uint32_t, std::uint32_t, ThrowingCopyAllocator<std::uint32_t>>{alloc}),
                    std::runtime_error);
}

TEST_CASE("BucketStorage Initialize sets all values and capacity", "[storage]")
{
  aclco::test::AclGlobalGuard aclGlobal{};
  aclco::test::AclStreamGuard streamGuard{};

  using ValueType = aclco::Pair<uint32_t, uint32_t>;
  constexpr int32_t bucketSize = 5;
  constexpr std::uint32_t wholeSize = 20; // 4 buckets, 5 elements per bucket
  constexpr ValueType initValue = {3, 3};
  ValueType *initValuePtr;
  auto ret = aclrtMalloc((void**)&initValuePtr, sizeof(ValueType), ACL_MEM_MALLOC_HUGE_FIRST);
  REQUIRE(ret == ACL_SUCCESS);
  ret = aclrtMemcpy((void*)initValuePtr, sizeof(ValueType), (void*)&initValue, sizeof(ValueType), ACL_MEMCPY_HOST_TO_DEVICE);
  REQUIRE(ret == ACL_SUCCESS);

  aclco::DefaultAllocator<ValueType> allocator;

  auto bucketStorage =
    std::make_shared<aclco::BucketStorage<ValueType, bucketSize>>(wholeSize, allocator);

  bucketStorage->Initialize(initValuePtr, streamGuard.stream);

  auto const capacity = bucketStorage->Capacity();
  REQUIRE(capacity == wholeSize);

  std::vector<ValueType> host(capacity, {0, 0});
  ret = aclrtMemcpy(host.data(), sizeof(ValueType) * capacity,
                         bucketStorage->Data(), sizeof(ValueType) * capacity,
                         ACL_MEMCPY_DEVICE_TO_HOST);
  REQUIRE(ret == ACL_SUCCESS);

  for (std::uint32_t i = 0; i < capacity; ++i) {
    REQUIRE(host[i] == initValue);
  }
}

TEST_CASE("BucketStorage rounds capacity up to the bucket multiple", "[storage][roundup]")
{
  aclco::test::AclGlobalGuard aclGlobal{};

  using Value = std::uint64_t;
  FakeAllocator<Value> allocator;
  aclco::BucketStorage<Value, 4, std::uint32_t, FakeAllocator<Value>> storage{10U, allocator};
  REQUIRE(storage.Capacity() == 12U);
  REQUIRE(storage.GetExtent() == 12U);
}

TEST_CASE("BucketStorage saturates capacity near the size-type limit instead of wrapping", "[storage][roundup]")
{
  aclco::test::AclGlobalGuard aclGlobal{};

  // 尺寸域用 uint8_t 压缩「取整越过上限」路径：255 向上取整到 4 的倍数（256）会越过
  // uint8_t 上限，直接 cast 回 Extent 将回绕成 0；正确行为是饱和到 252（63*4）。
  using Value = std::uint8_t;
  FakeAllocator<Value> allocator;
  constexpr std::uint8_t maxMultiple = std::numeric_limits<std::uint8_t>::max() / 4U * 4U;
  REQUIRE(maxMultiple == 252U);

  aclco::BucketStorage<Value, 4, std::uint8_t, FakeAllocator<Value>> saturated{
      std::numeric_limits<std::uint8_t>::max(), allocator};
  REQUIRE(saturated.Capacity() == maxMultiple);
  REQUIRE(saturated.GetExtent() == maxMultiple);

  // 恰好落在最大倍数上时不触发饱和路径，容量原样保留
  aclco::BucketStorage<Value, 4, std::uint8_t, FakeAllocator<Value>> exact{maxMultiple, allocator};
  REQUIRE(exact.Capacity() == maxMultiple);
}

TEST_CASE("BucketStorage roundup covers partial, exact-multiple and zero capacities", "[storage][roundup]")
{
  aclco::test::AclGlobalGuard aclGlobal{};

  using Value = std::uint64_t;
  FakeAllocator<Value> allocator;

  // BucketSize=5：6→10（向上取整）、5→5（恰为倍数）、0→0（零容量不分配）
  aclco::BucketStorage<Value, 5, std::uint32_t, FakeAllocator<Value>> partial{6U, allocator};
  REQUIRE(partial.Capacity() == 10U);
  REQUIRE(partial.GetExtent() == 10U);

  aclco::BucketStorage<Value, 5, std::uint32_t, FakeAllocator<Value>> exactMultiple{5U, allocator};
  REQUIRE(exactMultiple.Capacity() == 5U);
  REQUIRE(exactMultiple.GetExtent() == 5U);

  aclco::BucketStorage<Value, 5, std::uint32_t, FakeAllocator<Value>> zero{0U, allocator};
  REQUIRE(zero.Capacity() == 0U);
  REQUIRE(zero.GetExtent() == 0U);
}
