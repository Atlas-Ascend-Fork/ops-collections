/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <vector>

#include "tests/common/acl_env.h"
#include "tests/common/device_buffer.h"
#include "tests/common/map_factory.h"

namespace {
struct ConstantHash {
    COLLECTION_HOST_DEVICE constexpr uint32_t operator()(uint32_t) const noexcept { return 3; }
};
} // namespace

TEMPLATE_TEST_CASE("StaticMap keeps colliding keys reachable after erase", "[static_map][erase][collision]", uint32_t,
                   uint64_t)
{
    using Key = uint32_t;
    using Value = TestType;
    using Pair = aclco::Pair<Key, Value>;
    using Extent = aclco::Extent<std::size_t>;
    using Probe = aclco::LinearProbing<ConstantHash>;
    aclco::test::AclGlobalGuard acl;
    aclco::test::AclStreamGuard guard;
    auto stream = guard.stream;
    const bool async = GENERATE(false, true);
    const bool tombstone = GENERATE(false, true);
    CAPTURE(async, tombstone);
    const auto sent = aclco::test::MakeDefaultSentinels<Key, Value>();
    auto map = aclco::test::map_factory::MakeStaticMap<Key, Value, 1, Probe>(16, sent, stream);
    if (tombstone) {
        map.SetErasedKey(sent.erasedKey, stream);
    }
    const Pair pairs[] = {{7, 70}, {11, 110}, {13, 130}};
    const Key keys[] = {7, 11, 13};
    aclco::test::DeviceBuffer<Pair> input(3);
    aclco::test::DeviceBuffer<Key> queries(3);
    aclco::test::DeviceBuffer<Value> output(3);
    input.CopyFromHostAsync(pairs, 3, stream);
    queries.CopyFromHostAsync(keys, 3, stream);
    REQUIRE(map.Insert(input.Data(), Extent{1}, stream) == 0);
    REQUIRE(map.Insert(input.Data() + 1, Extent{2}, stream) == 0);
    auto* data = map.Data();
    if (async) {
        map.EraseAsync(queries.Data(), Extent{1}, stream);
    } else {
        REQUIRE(map.Erase(queries.Data(), Extent{1}, stream) == 0);
    }
    map.Find(queries.Data(), output.Data(), Extent{3}, stream);
    const auto values = output.CopyToHost(stream);
    CHECK(map.Data() == data);
    CHECK(values[0] == sent.emptyValue);
    CHECK(values[1] == 110);
    CHECK(values[2] == 130);
    CHECK(map.Insert(input.Data() + 1, Extent{1}, stream) == 1);
    if (!tombstone) {
        // Queue two repairs on the same stream before reading back the last survivor.
        REQUIRE(map.Insert(input.Data(), Extent{1}, stream) == 0);
        map.EraseAsync(queries.Data() + 1, Extent{1}, stream);
        map.EraseAsync(queries.Data(), Extent{1}, stream);
        map.Find(queries.Data(), output.Data(), Extent{3}, stream);
        const auto remaining = output.CopyToHost(stream);
        CHECK(remaining[0] == sent.emptyValue);
        CHECK(remaining[1] == sent.emptyValue);
        CHECK(remaining[2] == 130);
        CHECK(map.Erase(queries.Data(), Extent{1}, stream) == 1);
        CHECK(map.Data() == data);
    }
}

TEST_CASE("StaticMap reuse preserves the later mapping across query and update APIs", "[static_map][erase][collision]")
{
    using Key = uint32_t;
    using Value = uint64_t;
    using Pair = aclco::Pair<Key, Value>;
    using Extent = aclco::Extent<std::size_t>;
    using Probe = aclco::LinearProbing<ConstantHash>;
    aclco::test::AclGlobalGuard acl;
    aclco::test::AclStreamGuard guard;
    auto stream = guard.stream;
    const auto sent = aclco::test::MakeDefaultSentinels<Key, Value>();
    auto map = aclco::test::map_factory::MakeStaticMap<Key, Value, 4, Probe>(16, sent, stream);
    const Pair pairs[] = {{1, 10}, {2, 20}, {3, 30}, {4, 40}, {5, 50}, {5, 55}};
    const Key keys[] = {1, 5, 6};
    aclco::test::DeviceBuffer<Pair> input(6);
    aclco::test::DeviceBuffer<Key> queries(3);
    aclco::test::DeviceBuffer<Value> output(1);
    aclco::test::DeviceBuffer<unsigned char> flags(3);
    input.CopyFromHostAsync(pairs, 6, stream);
    queries.CopyFromHostAsync(keys, 3, stream);
    for (unsigned i = 0; i < 5; ++i) {
        REQUIRE(map.Insert(input.Data() + i, Extent{1}, stream) == 0);
    }
    REQUIRE(map.Erase(queries.Data(), Extent{1}, stream) == 0);
    CHECK(map.Count(queries.Data(), Extent{3}, stream) == 1);
    map.Contains(queries.Data(), flags.Data(), Extent{3}, stream);
    const auto hits = flags.CopyToHost(stream);
    CHECK(hits[0] == 0);
    CHECK(hits[1] != 0);
    CHECK(hits[2] == 0);
    map.InsertAndFind(input.Data() + 5, output.Data(), flags.Data(), Extent{1}, stream);
    CHECK(output.CopyToHost(stream)[0] == 50);
    CHECK(flags.CopyToHost(stream)[0] == 0);
    std::size_t assigned = 0;
    CHECK(map.InsertOrAssign(input.Data() + 5, Extent{1}, stream, assigned) == 0);
    CHECK(assigned == 1);
    map.Find(queries.Data() + 1, output.Data(), Extent{1}, stream);
    CHECK(output.CopyToHost(stream)[0] == 55);
    map.ClearAsync(stream);
    CHECK(map.Count(queries.Data(), Extent{3}, stream) == 0);
    CHECK(map.Insert(input.Data() + 4, Extent{1}, stream) == 0);
}

TEST_CASE("StaticMap erase misses and refills on a full double-hash table", "[static_map][erase][collision]")
{
    using Key = uint32_t;
    using Pair = aclco::Pair<Key, Key>;
    using Extent = aclco::Extent<std::size_t>;
    using Probe = aclco::test::map_factory::DoubleHashing<Key>;
    aclco::test::AclGlobalGuard acl;
    aclco::test::AclStreamGuard guard;
    auto stream = guard.stream;
    const auto sent = aclco::test::MakeDefaultSentinels<Key, Key>();
    auto map = aclco::test::map_factory::MakeStaticMap<Key, Key, 1, Probe>(31, sent, stream);
    const std::size_t n = map.Capacity();
    std::vector<Pair> pairs;
    std::vector<Key> keys;
    for (std::size_t i = 0; i <= n; ++i) {
        const auto key = static_cast<Key>(i + 1);
        pairs.push_back(Pair{key, key + 100});
        keys.push_back(key);
    }
    aclco::test::DeviceBuffer<Pair> input(n + 1);
    aclco::test::DeviceBuffer<Key> queries(n + 1);
    aclco::test::DeviceBuffer<Key> output(n + 1);
    input.CopyFromHostAsync(pairs.data(), n + 1, stream);
    queries.CopyFromHostAsync(keys.data(), n + 1, stream);
    REQUIRE(map.Insert(input.Data(), Extent{n}, stream) == 0);
    REQUIRE(map.Erase(queries.Data() + n, Extent{1}, stream) == 1);
    map.EraseAsync(queries.Data() + n, Extent{1}, stream);
    REQUIRE(map.Erase(queries.Data(), Extent{1}, stream) == 0);
    REQUIRE(map.Insert(input.Data() + 1, Extent{n - 1}, stream) == n - 1);
    REQUIRE(map.Insert(input.Data() + n, Extent{1}, stream) == 0);
    map.Find(queries.Data(), output.Data(), Extent{n + 1}, stream);
    const auto values = output.CopyToHost(stream);
    CHECK(values[0] == sent.emptyValue);
    for (std::size_t i = 1; i <= n; ++i) {
        CHECK(values[i] == pairs[i].second);
    }
}

TEST_CASE("StaticMap fp16 probes with one slot per bucket before any erase", "[static_map][erase][fp16]")
{
    using Key = aclco::fp16_t;
    using Pair = aclco::Pair<Key, Key>;
    using Probe = aclco::test::map_factory::LinearProbing<Key>;
    using Extent = aclco::Extent<std::size_t>;
    aclco::test::AclGlobalGuard acl;
    aclco::test::AclStreamGuard guard;
    auto stream = guard.stream;
    const auto sent = aclco::test::MakeDefaultSentinels<Key, Key>();
    auto map = aclco::test::map_factory::MakeStaticMap<Key, Key, 1, Probe>(157, sent, stream);
    const Pair item{Key(7), Key(11)};
    const Key keys[] = {Key(7), Key(13)};
    aclco::test::DeviceBuffer<Pair> input(1);
    aclco::test::DeviceBuffer<Key> queries(2);
    aclco::test::DeviceBuffer<Key> output(2);
    aclco::test::DeviceBuffer<unsigned char> found(2);
    input.CopyFromHostAsync(&item, 1, stream);
    queries.CopyFromHostAsync(keys, 2, stream);
    REQUIRE(map.Insert(input.Data(), Extent{1}, stream) == 0);
    map.Find(queries.Data(), output.Data(), Extent{2}, stream);
    map.Contains(queries.Data(), found.Data(), Extent{2}, stream);
    const auto values = output.CopyToHost(stream);
    const auto matches = found.CopyToHost(stream);
    CHECK(values[0] == item.second);
    CHECK(values[1] == sent.emptyValue);
    CHECK(matches[0] == 1);
    CHECK(matches[1] == 0);
}
