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
#include <algorithm>
#include <limits>
#include <stdexcept>
#include "utility/math_utils.h"
#include "utility/prime.h"
#include "probing_scheme.h"

namespace aclco {

template <int32_t Stride, bool DoubleHash, typename SizeType, std::size_t N>
[[nodiscard]] constexpr uint64_t RoundedExtentSize(uint64_t requested)
{
    static_assert(Stride > 0, "BucketSize must be positive");
    auto buckets = IntDivCeil(std::max(requested, uint64_t{1}), Stride);
    if constexpr (DoubleHash) {
        auto const prime = LowerBound(primes.begin(), primes.end(), buckets);
        if (prime == primes.end()) {
            return 0;
        }
        buckets = static_cast<uint64_t>(*prime);
    } else {
        buckets += (requested == 0);
    }

    // Check before multiplication to avoid overflow. Static extents reserve dynamicExtent.
    constexpr auto limit = N == dynamicExtent ?
                               std::numeric_limits<SizeType>::max() :
                               std::min<uint64_t>(std::numeric_limits<SizeType>::max(), dynamicExtent - 1);
    return buckets <= limit / Stride ? buckets * Stride : 0;
}

template <int32_t Stride, bool DoubleHash, typename SizeType, std::size_t N>
[[nodiscard]] constexpr auto MakeRoundedExtent(Extent<SizeType, N> ext)
{
    if constexpr (N == dynamicExtent) {
        auto const size = RoundedExtentSize<Stride, DoubleHash, SizeType, N>(static_cast<SizeType>(ext));
        if (size == 0) {
            throw std::invalid_argument("Invalid input Extent");
        }
        return Extent<SizeType, dynamicExtent>{static_cast<SizeType>(size)};
    } else {
        constexpr auto size = RoundedExtentSize<Stride, DoubleHash, SizeType, N>(N);
        if (size == 0) {
            throw std::invalid_argument("Invalid input Extent");
        }
        return Extent<SizeType, size>{};
    }
}

template <int32_t BucketSize, typename SizeType, std::size_t N>
[[nodiscard]] auto constexpr MakeValidExtent(Extent<SizeType, N> ext)
{
    return MakeRoundedExtent<BucketSize, true>(ext);
}

template <typename ProbingScheme, typename Storage, typename SizeType, std::size_t N>
[[nodiscard]] auto constexpr MakeValidExtent(Extent<SizeType, N> ext)
{
    return MakeRoundedExtent<Storage::bucketSize, IsDoubleHashing<ProbingScheme>::value>(ext);
}

} // namespace aclco
