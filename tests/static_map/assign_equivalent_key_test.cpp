/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_template_test_macros.hpp>

#include <cstddef>
#include <cstdint>

#include "static_map.h"
#include "tests/common/acl_env.h"
#include "tests/common/device_buffer.h"
#include "tests/common/generators.h"
#include "tests/common/dump_table.h"

namespace {
struct GroupHash {
    COLLECTION_HOST_DEVICE constexpr uint32_t operator()(uint32_t key) const noexcept { return key >> 1; }
};

struct SameGroup {
    COLLECTION_HOST_DEVICE constexpr bool operator()(uint32_t lhs, uint32_t rhs) const noexcept
    {
        return GroupHash{}(lhs) == GroupHash{}(rhs);
    }
};
} // namespace

TEMPLATE_TEST_CASE("static_map assignment preserves the original equivalent key", "[static_map][equivalent_key]",
                   uint16_t, uint32_t, uint64_t)
{
    aclco::test::AclGlobalGuard acl;
    aclco::test::AclStreamGuard guard;
    auto stream = guard.stream;
    using Key = uint32_t;
    using Value = TestType;
    using Extent = aclco::Extent<std::size_t>;
    using Map = aclco::StaticMap<Key, Value, Extent, SameGroup, aclco::LinearProbing<GroupHash>>;
    auto sent = aclco::test::MakeDefaultSentinels<Key, Value>();
    Map map(Extent{128}, sent.emptyKey, sent.emptyValue, {}, {}, {}, stream);
    aclco::Pair<Key, Value> entries[] = {{10, 1}, {11, 2}};
    aclco::test::DeviceBuffer<aclco::Pair<Key, Value>> input(2);
    input.CopyFromHostAsync(entries, 2, stream);
    REQUIRE(map.Insert(input.Data(), Extent{1}, stream) == 0);
    SECTION("sync") { REQUIRE(map.InsertOrAssign(input.Data() + 1, Extent{1}, stream) == 0); }
    SECTION("async") { map.InsertOrAssignAsync(input.Data() + 1, Extent{1}, stream); }
    auto slots = aclco::test::DumpTable<Key, Value>(map, sent, stream);
    REQUIRE(slots.size() == 1);
    CHECK(slots.front().second == 2);
    CHECK(slots.front().first == 10);
}
