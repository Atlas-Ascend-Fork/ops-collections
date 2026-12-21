# BloomFilter API Reference and Usage Examples

## 1. Overview

`aclco::BloomFilter` is a fixed-capacity, device-memory-resident sectorized Bloom filter.
Each key accesses only one 256-bit block; the default policy uses `XXHash_64`, 8
`uint32_t` words, and 8 fingerprint bits. The container supports `int32_t`, `uint32_t`,
`int64_t`, `uint64_t`, and `float` keys.

A Bloom filter produces no false negatives for keys that have been successfully added with the stream dependencies satisfied, but false positives are allowed when querying keys that were never inserted.

## 2. Header File and Default Types

```cpp
#include "bloom_filter.h"

using Filter = aclco::BloomFilter<std::uint32_t>;
```

For compatibility with existing callers, the following two policy names are also available:

```cpp
using DefaultPolicy =
  aclco::DefaultFilterPolicy<aclco::xxhash_64<std::uint32_t>,
                             std::uint32_t,
                             8>;
using ArrowPolicy = aclco::ArrowFilterPolicy<std::uint32_t>;
```

Both `DefaultFilterPolicy` and `ArrowFilterPolicy` are same-type aliases of the existing `BloomFilterPolicy`, containing no extra state or independent execution paths, so they add no runtime overhead.

A block is 32 bytes by default, so the block count is computed from the target byte count:

```cpp
std::size_t const filterBytes = 32ull * 1024 * 1024;
std::size_t const numBlocks = filterBytes / 32;
```

## 3. Public Interfaces

### 3.1 Construction, Destruction, and Ownership

```cpp
explicit BloomFilter(
    Extent numBlocks,
    Policy const& policy = Policy{},
    Allocator const& allocator = Allocator{},
    aclrtStream stream = nullptr);

explicit BloomFilter(
    Extent numBlocks,
    Policy const& policy,
    aclrtStream stream);
```

The constructor allocates device memory and zeroes it on the specified stream, synchronizing that stream before returning. Copying is deleted; move construction and move assignment transfer ownership. The destructor releases only the storage and does not implicitly synchronize outstanding asynchronous tasks;
before destruction, the caller must guarantee that the relevant streams have completed.

The three-argument overload uses a default-constructed allocator and delegates to the full constructor; it provides calling compatibility only,
adding no device operations, synchronization, or extra state.

### 3.2 Clear

```cpp
void Clear(aclrtStream stream = nullptr);
void ClearAsync(aclrtStream stream = nullptr);
```

`Clear` synchronizes before returning; `ClearAsync` only enqueues the asynchronous zeroing into the stream.

### 3.3 Add

```cpp
void Add(void* keys, Extent keyNum, aclrtStream stream = nullptr);
void AddAsync(void* keys, Extent keyNum, aclrtStream stream = nullptr);
```

`keys` must be a device address containing `keyNum` `Key` elements. When `keyNum==0`, `keys==nullptr` is allowed
and no kernel is launched. For sufficiently large dense batches, the default H8V1 container uses a two-phase bounded-aggregation fast path:

1. The Route phase computes the hash only once, obtains a unique slot through a per-block atomic counter, and saves
   `lowerHash`; keys beyond the slot capacity immediately use four U64 `asc_atomic_or` operations;
2. The Apply phase executes subsequently on the same stream; each active block has a unique thread aggregate the reserved slots,
   performing the 32-byte OR write-back via `asc_ldcg/asc_stcg` for non-empty or overflowed blocks, and
   resetting the counter; the old-value read is omitted when the container can prove itself empty and the block did not overflow.

The kernel boundary guarantees that Apply can observe the Route's slot writes and overflow atomic results, so hot spots, duplicate keys,
consecutive multi-batch Adds, and non-empty filters all maintain exact bitwise unions without requiring a full second hash/repair pass. The workspace is lazily allocated through the container's allocator on the first applicable Add and reused; its capacity is chosen according to the batch density and available HBM,
holding at most 1 GiB of slots and 256 MiB of counters. `SizeBytes()` still denotes only the public BloomFilter
bit array, excluding this internal workspace. Small batches, sparse batches, workspace allocation failures, or a custom allocator
that does not satisfy the 32-byte block alignment safely fall back to per-key four U64 packed atomics; when only
4-byte alignment is satisfied, U32 atomics are used. All paths produce exactly the same eight U32 word layout.

The fast path is attempted only when the batch contains at least `max(16384, ceil(numBlocks/2))` keys, preventing sparse
batches from paying the full block-counter scan for Apply. The first applicable `AddAsync` queries the available HBM on the host side and calls the allocator, so the first call may include allocation and counter initialization overhead; steady-state
performance cases warm up before timing. `Clear/ClearAsync` clears only the public bit array and does not reclaim the allocated workspace;
subsequent Adds continue to reuse it, a move transfers its ownership, and it is released separately from the public bit array at destruction. The workspace capacity is determined by the batch density at the first successful allocation and does not grow afterward; after the first allocation failure, the object stays on the atomic fallback
without repeated retries. These policies do not affect correctness, but a smaller initial capacity may cause later large batches to take the
overflow atomic fallback more often.

### 3.4 AddIf

```cpp
void AddIf(
    void* keys, void* stencil, Extent keyNum, aclrtStream stream = nullptr);
void AddIfAsync(
    void* keys, void* stencil, Extent keyNum, aclrtStream stream = nullptr);
```

`stencil` is a device address containing `keyNum` `uint8_t` elements. `keys[i]` is added only when `stencil[i] != 0`.
The synchronous interface waits on the stream before returning; the asynchronous interface only issues an independent conditional kernel.
This implementation adds no stencil branch to the plain Add kernel, so the instruction path and performance of the plain Add are unchanged.

### 3.5 Contains

```cpp
void Contains(
    void* keys, ExtentType keyNum, void* outputValues, aclrtStream stream = nullptr) const;
void ContainsAsync(
    void* keys, ExtentType keyNum, void* outputValues, aclrtStream stream = nullptr) const;
void Contains(
    void* keys, void* outputValues, ExtentType keyNum, aclrtStream stream = nullptr) const;
void ContainsAsync(
    void* keys, void* outputValues, ExtentType keyNum, aclrtStream stream = nullptr) const;
```

`outputValues` is a device address containing `keyNum` `uint8_t` elements, with results written strictly as `0` or `1`.
The first two overloads follow the input-address, element-count, output-address order corresponding to the cuCollections range parameters;
the last two overloads are compatible with the input-address, output-address, element-count order used by the acceptance calls and the other collection containers in the repository.
The compatibility overloads only forward to the first two overloads on the host side, adding no kernel, synchronization, or device computation.

### 3.6 ContainsIf

```cpp
void ContainsIf(
    void* keys,
    void* stencil,
    void* outputValues,
    Extent keyNum,
    aclrtStream stream = nullptr) const;
void ContainsIfAsync(
    void* keys,
    void* stencil,
    void* outputValues,
    Extent keyNum,
    aclrtStream stream = nullptr) const;
```

`stencil` and `outputValues` are both interpreted as `uint8_t` arrays. When `stencil[i] != 0`,
`keys[i]` is queried and `0` or `1` is written; skipped positions are explicitly written with `0`. The conditional query uses
a separate kernel and does not change the device code of the plain Contains.

### 3.7 Merge and Intersect

```cpp
void Merge(BloomFilter const& other, aclrtStream stream = nullptr);
void MergeAsync(BloomFilter const& other, aclrtStream stream = nullptr);
void Intersect(BloomFilter const& other, aclrtStream stream = nullptr);
void IntersectAsync(BloomFilter const& other, aclrtStream stream = nullptr);
```

They perform in-place word-wise OR and AND respectively, without modifying `other`. Both filters must have the same
block count and hash seed; otherwise `std::invalid_argument` is thrown before the kernels are launched.

### 3.8 Observer Interfaces and Device Reference

```cpp
WordType* Data() noexcept;
WordType const* Data() const noexcept;
Extent BlockExtent() const noexcept;
SizeType NumWords() const noexcept;
std::size_t SizeBytes() const noexcept;
Policy const& GetPolicy() const noexcept;
```

`BloomFilterRef` is a non-owning reference used only on the AICore device side. A custom kernel should be
passed `Data()`, the block count, and the scalar state required by the Policy from the host, and construct a `BloomFilterRef`
from the `__gm__ WordType*` inside the kernel; Ref objects are not constructed or passed on the host side.

Calling the mutable overload `WordType* Data()` does not permanently disable the bounded-aggregation fast path; Apply reads and ORs
the existing block contents. Since the container can no longer prove that nothing was written externally, the mutable `Data()` permanently disables
the optimization of "omitting the old-block read when known empty". The caller must still observe stream ordering: writes to that address by external kernels
or copies must establish dependencies through the same stream or events before Add, Clear, Merge, Intersect, or Contains.

## 4. Complete Example

The following code omits ACL initialization and error handling; `deviceKeys`, `deviceQueries`, and
`deviceOutput` are all device addresses:

```cpp
#include "bloom_filter.h"

using Key = std::uint32_t;
using Filter = aclco::BloomFilter<Key>;

aclrtStream stream = nullptr;
aclrtCreateStream(&stream);

std::size_t const numBlocks = (32ull * 1024 * 1024) / 32;
Filter filter(aclco::Extent<std::size_t>{numBlocks},
              Filter::PolicyType{},
              Filter::AllocatorType{},
              stream);

filter.Add(deviceKeys, aclco::Extent<std::size_t>{numKeys}, stream);
filter.Contains(deviceQueries,
                aclco::Extent<std::size_t>{numQueries},
                deviceOutput,
                stream);

Filter other(aclco::Extent<std::size_t>{numBlocks},
             Filter::PolicyType{},
             Filter::AllocatorType{},
             stream);
other.Add(deviceOtherKeys, aclco::Extent<std::size_t>{numOtherKeys}, stream);
filter.Merge(other, stream);

aclrtSynchronizeStream(stream);
aclrtDestroyStream(stream);
```

## 5. Policy and Constraints

The host bulk kernel in this phase supports:

- `Key`: `int32_t`, `uint32_t`, `int64_t`, `uint64_t`, `float`;
- `Hasher`: `aclco::xxhash_64<Key>` with a configurable 64-bit seed;
- `Word`: `uint32_t`;
- `Extent::ValueType`: unsigned integer types;
- `WordsPerBlock`: a non-zero power of two no greater than 32;
- `PatternBits`: a positive multiple of `WordsPerBlock` up to `min(64, 32 * WordsPerBlock)`;
- Each Add and Contains layout must have non-zero dimensions whose product divides `WordsPerBlock`;
- `0 < numBlocks <= UINT32_MAX`, and the word count and byte count must not overflow the host types.

The default Add layout is H8V1, and the default Contains layout is H1V8. The task-book Contains performance cases require explicitly
instantiating the H8V1 Policy. The layout describes the policy semantics and selects the applicable fast path; the internal kernels may use
bitwise-equivalent independent lane scheduling, bounded block aggregation, and adjacent-word paired atomics, without guaranteeing that H8V1
necessarily uses cooperative shuffles or changing the bit-array semantics.

Add, AddIf, Clear, Contains, ContainsIf, Merge, and Intersect on the same filter
should not be concurrently issued across streams without dependencies. Custom write kernels launched through `Data()` or `BloomFilterRef`
must also establish ordering with batch Adds, and must not concurrently mix overlapping plain writes with U32/U64 atomic writes.
When used across streams, read-after-write/write-after-write ordering should be established through ACL events.

## 6. Build and Test

```bash
# Functional tests
bash scripts/build.sh -b
bash scripts/build.sh -r --test-name bloom_filter

# Performance tests (32/256/2048 MiB, I32/I64)
bash scripts/build.sh -p
bash scripts/build.sh -rp
```

Before building, set `ASCEND_HOME_PATH` to match the Ascend 950PR&950DT product environment, and use the CANN
version specified by the repository together with the `ccec` or Bisheng ASC compiler.
