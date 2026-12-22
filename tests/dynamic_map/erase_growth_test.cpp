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
#include <algorithm>
#include <cstdint>
#include <vector>

#include "dynamic_map.h"
#include "pair.h"
#include "tests/common/acl_env.h"
#include "tests/common/device_buffer.h"
#include "tests/common/generators.h"

using K = uint32_t;
using V = uint32_t;
using PairKV = aclco::Pair<K, V>;
using DMap = aclco::DynamicMap<K, V, aclco::Extent<std::size_t>, aclco::EqualTo<K>,
                               aclco::LinearProbing<aclco::murmurhash3_32<K>>, aclco::Storage<1>>;

TEST_CASE("dynamic_map grows after erasing unique batches", "[dynamic_map][erase][growth]")
{
    using Extent = aclco::Extent<std::size_t>;
    aclco::test::AclGlobalGuard acl;
    aclco::test::AclStreamGuard guard;
    auto stream = guard.stream;
    auto sent = aclco::test::MakeDefaultSentinels<K, V>();
    constexpr std::size_t batch = 10000;
    constexpr std::size_t total = 4 * batch + 1;
    std::vector<PairKV> pairs;
    std::vector<K> keys;
    for (K key = 1; key <= total; ++key) {
        pairs.emplace_back(key, key);
        keys.push_back(key);
    }
    aclco::test::DeviceBuffer<PairKV> input(total);
    aclco::test::DeviceBuffer<K> queries(total);
    aclco::test::DeviceBuffer<V> result(total);
    input.CopyFromHostAsync(pairs.data(), total, stream);
    queries.CopyFromHostAsync(keys.data(), total, stream);
    DMap map(Extent{4 * batch}, sent.emptyKey, sent.emptyValue, sent.erasedKey, {}, {}, {}, stream);
    REQUIRE(map.Insert(input.Data(), Extent{1}, stream) == 1);
    // Keep the first key live while filling the active submap with tombstones.
    for (std::size_t offset = 1; offset < total - batch; offset += batch) {
        REQUIRE(map.Insert(input.Data() + offset, Extent{batch}, stream) == batch);
        REQUIRE(map.Erase(queries.Data() + offset, Extent{batch}, stream) == batch);
        REQUIRE(map.Size() == 1);
    }
    auto* last = input.Data() + total - batch;
    SECTION("exact insert") { CHECK(map.Insert(last, Extent{batch}, stream) == batch); }
    SECTION("append unique")
    {
        CHECK(map.Insert(last, Extent{batch}, stream, DMap::InsertMode::kAppendUnique) == batch);
    }
    SECTION("insert or assign") { CHECK(map.InsertOrAssign(last, Extent{batch}, stream) == batch); }
    SECTION("unique async insert") { CHECK(map.InsertAsync(last, Extent{batch}, stream) == batch); }
    CHECK(map.Size() == batch + 1);
    map.Find(queries.Data(), result.Data(), Extent{total}, stream);
    std::vector<V> values(total);
    result.CopyToHostAsync(values.data(), total, stream);
    REQUIRE(aclrtSynchronizeStream(stream) == ACL_SUCCESS);
    std::fill(keys.begin() + 1, keys.end() - batch, sent.emptyValue);
    CHECK(std::equal(values.begin(), values.end(), keys.begin()));
}

TEST_CASE("dynamic_map reclaims a fully erased active submap", "[dynamic_map][erase][growth]")
{
    using Extent = aclco::Extent<std::size_t>;
    aclco::test::AclGlobalGuard acl;
    aclco::test::AclStreamGuard guard;
    auto stream = guard.stream;
    auto sent = aclco::test::MakeDefaultSentinels<K, V>();
    constexpr std::size_t batch = 10000;
    std::vector<PairKV> pairs;
    std::vector<K> keys;
    for (K key = 1; key <= batch; ++key) {
        pairs.emplace_back(key, key);
        keys.push_back(key);
    }
    aclco::test::DeviceBuffer<PairKV> input(batch);
    aclco::test::DeviceBuffer<K> queries(batch);
    aclco::test::DeviceBuffer<V> result(batch);
    input.CopyFromHostAsync(pairs.data(), batch, stream);
    queries.CopyFromHostAsync(keys.data(), batch, stream);
    DMap map(Extent{4 * batch}, sent.emptyKey, sent.emptyValue, sent.erasedKey, {}, {}, {}, stream);
    for (int round = 0; round < 5; ++round) {
        REQUIRE(map.Insert(input.Data(), Extent{batch}, stream) == batch);
        REQUIRE(map.NumSubmaps() == 1);
        REQUIRE(map.Size() == batch);
        map.Find(queries.Data(), result.Data(), Extent{batch}, stream);
        std::vector<V> values(batch);
        result.CopyToHostAsync(values.data(), batch, stream);
        REQUIRE(aclrtSynchronizeStream(stream) == ACL_SUCCESS);
        CHECK(std::equal(values.begin(), values.end(), keys.begin()));
        REQUIRE(map.Erase(queries.Data(), Extent{batch}, stream) == batch);
        REQUIRE(map.Size() == 0);
    }
}
