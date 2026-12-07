# RoaringBitmap Container Design Document

# 1. Background

## 1.1 RoaringBitmap functional background

A Roaring Bitmap is a compressed data structure for integer sets. For 32-bit keys, it groups
data by the high 16 bits and then chooses an array, bitset, or run container according to the
distribution of the low 16 bits, striking a balance between compression ratio and membership
query efficiency. Portable serialization stores the containers and their index metadata in a
fixed byte format, which can be exchanged on the host side or read directly by device kernels.

This task designs a read-only, batch-query-oriented device container. The host side parses the
portable serialized bitmap once during construction; the device side retains the serialized bytes
and query metadata. `Contains` or `ContainsAsync` receives a device key array and outputs bool
results in the input order. This task does not include insertion, deletion, dynamic updates, or
generating a bitmap from an unordered key array.

## 1.2 Reference implementation analysis

This document references the cuCollections `cuco::experimental::roaring_bitmap` CUDA
implementation. The related modules are as follows:

| Module | Purpose |
| --- | --- |
| `include/cuco/roaring_bitmap.cuh` | Owning container public interface |
| `include/cuco/roaring_bitmap_ref.cuh` | Non-owning device query view |
| `detail/roaring_bitmap/roaring_bitmap_storage.cuh` | Storage management of serialized bytes and metadata |
| `detail/roaring_bitmap/roaring_bitmap_impl.cuh` | U32/U64 membership query algorithm |
| `detail/roaring_bitmap/util.cuh` | Portable format parsing, aligned loads, and common metadata |

cuCollections reads the portable serialized bitmap on the host side, computes the serialized
size, key count, container offsets, and U64 bucket metadata, then places the serialized bytes
and query metadata into device storage. The batch `contains_async` uses
`cub::DeviceTransform::Transform`, with each CUDA thread independently processing one input key.

A U32 query first locates the container by the high 16 bits of the key, then enters the array,
bitset, or run query using the low 16 bits. Small tables use linear search; other cases use
binary search. A U64 query first locates the bucket by the high 32 bits, then reuses the U32
query with the low 32 bits. Queries read the serialized representation directly and do not
expand it into a plain key set before querying.

## 1.3 Reference implementation flowchart

```mermaid
flowchart TD
    A[Host portable serialized bitmap] --> B[Parse metadata]
    B --> C[Allocate and initialize device storage]
    C --> D[contains / contains_async]
    D --> E{Key type}
    E -->|uint32_t| F[Locate container by high 16 bits]
    E -->|uint64_t| G[Binary-search the high 32-bit bucket]
    G --> F
    F --> H{Container type}
    H -->|array| I[Linear or binary search]
    H -->|bitset| J[Read byte and test bit]
    H -->|run| K[Scan ordered runs]
    I --> L[Write bool]
    J --> L
    K --> L
```

This task keeps the portable format and membership semantics above, and maps the CUDA storage,
bulk transform, and device queries to C++ host management and Ascend C AIV SIMT kernels.

# 2. Requirement Analysis

## 2.1 Functional requirements

### 2.1.1 Requirement breakdown

| ID | Requirement | Design requirement |
| --- | --- | --- |
| R1 | Key types | Supports `uint32_t` and `uint64_t` |
| R2 | U32 format | Supports array, bitset, and run containers, plus legal portable formats with or without an offset table |
| R3 | U64 format | Supports the portable 64-bit format of high 32-bit bucket keys plus nested U32 bitmaps |
| R4 | Lifecycle | Supports construction, destruction, move construction, and move assignment; copying containers that own the same device allocation is forbidden |
| R5 | Queries | Supports synchronous `Contains`, asynchronous `ContainsAsync`, and a device single-key query view |
| R6 | Generalization | `keyNum` supports 0, any positive integer, and non-multiples of the block size; input keys are not required to be ordered |
| R7 | Illegal input | Bounded construction must reject truncation, illegal cookies, unordered keys, illegal offsets, and integer overflow |
| R8 | Accuracy | U32/U64 query results are element-wise binary-identical to the reference results |

The container itself carries no tensor shape. Batch input is treated as a 1-D `Key[keyNum]`,
and output as a 1-D `bool[keyNum]`; the output order matches the input order.

## 2.2 Interface requirements

The `Contains` interface order is:

```cpp
void Contains(void* keys, void* outputValues, Extent keyNum, aclrtStream stream);
```

This design keeps the parameter order and meaning unchanged, and uses const qualifiers to
express read-only inputs:

```cpp
void Contains(void const* keys, void* outputValues,
              Extent keyNum, aclrtStream stream) const;
```

cuCollections uses two device iterators, `first` and `last`, to express the input range.
Since the target public interface has no corresponding device iterator, this design uses a
"device start address + element count" to express the same semantics.

The interface capability requirements are as follows:

| Interface category | Requirement |
| --- | --- |
| Construction | Accepts a host-side portable serialized bitmap, optionally with the available byte count and an ACL stream |
| Destruction | Releases the device allocation owned by the container |
| Synchronous query | `Contains` submits the query and synchronizes the specified stream before returning |
| Asynchronous query | `ContainsAsync` only submits the query; the caller is responsible for input, output, and container lifetime |
| State queries | Provides `Size`, `Empty`, `Data`, `SizeBytes`, and `GetAllocator` |
| Device view | Provides a non-owning `RoaringBitmapRef<Key>` supporting a device single-key `Contains` |

## 2.3 Performance requirements

Performance tests cover construction, destruction, and batch Contains of U32/U64 bitmaps. The
query data volume should be configured according to the host and device memory capacity of the
test environment, avoiding query sets that exceed the available memory.

## 2.4 External component dependencies

| Component | Purpose | Dependency nature |
| --- | --- | --- |
| cuCollections `roaring_bitmap` | Interface, format parsing, and query algorithm reference | Design reference, not a runtime dependency |
| Roaring portable serialization | U32/U64 input format | Data format constraint |
| ACL Runtime | Device memory, H2D copies, streams, and synchronization | Runtime dependency |
| Ascend C SIMT | AIV kernels, thread indexing, and GM access | Kernel dependency |
| ops-collections `Extent` / `Allocator` | Query count and device allocation abstractions | In-repo common component |

## 2.5 Adaptation modules

| Module | Design responsibility |
| --- | --- |
| `include/roaring_bitmap.h` | Owning container public interface and lifecycle |
| `include/roaring_bitmap_ref.h` | Device non-owning view and membership queries |
| `include/detail/roaring_bitmap/format.h` | Portable format parsing, boundary validation, and metadata definitions |
| `include/detail/roaring_bitmap/roaring_bitmap.inl` | Host initialization, device memory management, and kernel dispatch |
| `include/detail/roaring_bitmap/kernels.h` | U32/U64 AIV SIMT kernels |

# 3. Overall Design Philosophy

This design adopts the overall approach of "parse once on the host, store compactly on the
device, and query independently per SIMT thread".

```text
Host portable serialized bitmap
    -> Format parsing and validity validation
    -> One device allocation for serialized bytes + metadata
    -> H2D initialization
    -> U32/U64 AIV SIMT batch queries
    -> Device bool output
```

The host side is responsible for format understanding, boundary checking, memory layout, and
kernel selection; the device side only executes deterministic membership queries, without
dynamic allocation, without modifying the bitmap, and without re-parsing the full serialized
stream.

## 3.1 Operator analysis

### 3.1.1 Mathematical formula

Let the bitmap represent the integer set `B`, and the input key be `x`. The membership query is
defined as:

```text
contains(x, B) = true,  x in B
                 false, x not in B
```

For an input array of length `N`:

```text
outputValues[i] = contains(keys[i], B), 0 <= i < N
```

The operation produces only boolean results, involving no floating-point computation, rounding,
or error tolerance.

### 3.1.2 Supported data types

| Object | Supported data types | Description |
| --- | --- | --- |
| U32 bitmap key | `uint32_t` | Corresponds to the U32 portable serialization |
| U64 bitmap key | `uint64_t` | Corresponds to the portable 64-bit bucket format |
| Query output | `bool` | One membership result per input key |
| Other key types | Not supported | Rejected by the compile-time `static_assert` |

### 3.1.3 Supported shapes

RoaringBitmap is not a tensor operator and stores no multi-dimensional shape. `keys` and
`outputValues` are both interpreted as 1-D contiguous arrays, with logical shapes of `[keyNum]`
and `[keyNum]` respectively. `keyNum` can be 0 or any positive integer and is not required to be
divisible by the SIMT thread count or the number of AIV blocks.

## 3.2 Portable format and query algorithm

A U32 key is split into:

```text
upper = value >> 16
lower = value & 0xffff
```

`upper` locates the container, and `lower` queries within the container. All U32 portable format
fields are little-endian:

1. The cookie of the run-free format is `12346`, followed by `uint32_t numContainers`.
2. The cookie of the run format has `12347` in the low 16 bits and `numContainers - 1` in the
   high 16 bits.
3. In the run format, a run-container bitmap is stored after the cookie.
4. Each key/cardinality entry consists of two `uint16_t` values, with the cardinality stored as
   `cardinality - 1`.
5. When not run and the cardinality is no greater than 4096, an array is used; otherwise an
   8192-byte bitset is used.
6. A run container stores ordered `(start, length)` pairs, and the query interval is
   `[start, start + length]`.
7. Without runs, or with runs and a container count of at least 4, the serialized data contains
   an offset table; with runs and fewer than 4 containers, the host computes the container
   offsets.

The U64 portable format is:

```text
uint64_t numBuckets
repeat numBuckets times:
    uint32_t bucketKey
    serialized U32 roaring bitmap
```

A U64 key is split into:

```text
bucketKey   = value >> 32
bucketValue = value & 0xffffffff
```

The query first binary-searches `bucketKey` in the bucket descriptors; on a hit, `bucketValue`
is handed to the same U32 membership logic.

## 3.3 Layered architecture

```text
public API: RoaringBitmap / RoaringBitmapRef
        |
        +-- Host parser and validation
        |       +-- U32 metadata
        |       +-- U64 bucket descriptors
        |
        +-- Device ownership and Kernel dispatch
        |
        +-- AIV SIMT query
                +-- array / bitset / run
                +-- U64 bucket binary search
```

## 3.4 Ascend solution flowchart

```mermaid
flowchart TD
    A[Host serialized bytes] --> B{Key type}
    B -->|uint32_t| C[Parse the U32 header and containers]
    B -->|uint64_t| D[Parse buckets and nested U32 bitmaps]
    C --> E[Validate boundaries, ordering, and integer overflow]
    D --> E
    E --> F[Compute the contiguous device layout]
    F --> G[One allocation, copying serialized bytes and metadata]
    G --> H[Synchronize the stream before construction ends]
    H --> I[Contains / ContainsAsync]
    I --> J[Host selects the U32 aligned path or the U64 path]
    J --> K[AIV SIMT grid-stride query]
    K --> L[Write out the device bool array]
```

# 4. Detailed Design (required)

## 4.1 Enablement

RoaringBitmap is provided as an ops-collections header-file container. The caller includes the
public header file and uses the `aclco` namespace:

```cpp
#include "roaring_bitmap.h"

aclco::RoaringBitmap<uint32_t> bitmap(serializedData, serializedBytes,
                                      allocator, stream);
bitmap.Contains(deviceKeys, deviceOutput, keyNum, stream);
```

The construction input is on the host, and `keys` and `outputValues` are on the device. U32/U64
are split at template instantiation; the key type is not judged inside a single query.

## 4.2 Interface design

### 4.2.1 Owning container interface

```cpp
template <typename Key,
          typename Extent = aclco::Extent<size_t>,
          typename Allocator = aclco::DefaultAllocator<uint8_t>>
class RoaringBitmap {
public:
    explicit RoaringBitmap(void const* bitmap,
                           Allocator const& allocator = {},
                           aclrtStream stream = nullptr);

    RoaringBitmap(void const* bitmap, size_t bitmapBytes,
                  Allocator const& allocator = {},
                  aclrtStream stream = nullptr);

    RoaringBitmap(RoaringBitmap const&) = delete;
    RoaringBitmap& operator=(RoaringBitmap const&) = delete;
    RoaringBitmap(RoaringBitmap&& other);
    RoaringBitmap& operator=(RoaringBitmap&& other);
    ~RoaringBitmap();

    void Contains(void const* keys, void* outputValues,
                  Extent keyNum, aclrtStream stream) const;
    void ContainsAsync(void const* keys, void* outputValues,
                       Extent keyNum, aclrtStream stream) const;

    uint64_t Size() const noexcept;
    bool Empty() const noexcept;
    uint8_t const* Data() const noexcept;
    uint64_t SizeBytes() const noexcept;
    Allocator GetAllocator() const;
    RoaringBitmapRef<Key> Ref() const noexcept;
};
```

The constructor overload that takes only the `bitmap` pointer aligns with the cuCollections
usage. That overload cannot know the actual length of the host buffer and is only suitable for a
complete, trusted serialized bitmap. The overload with `bitmapBytes` performs bounded parsing
and is used for files, network data, or other inputs that need protection against out-of-bounds
reads.

### 4.2.2 Device Ref interface

```cpp
template <typename Key>
class RoaringBitmapRef;
```

`RoaringBitmapRef<uint32_t>` and `RoaringBitmapRef<uint64_t>` hold non-owning pointers to the
device serialized bytes, metadata, and U64 bucket descriptors, and provide a device single-key
`Contains`, `Size`, `Empty`, `Data`, and `SizeBytes`. The Ref does not allocate or free memory,
and its lifetime must not exceed that of the owning container and related asynchronous tasks.

### 4.2.3 Parameter and exception semantics

| Parameter | Direction | Location | Semantics and constraints |
| --- | --- | --- | --- |
| `bitmap` | Input | Host | Start address of the portable serialized bitmap; must not be null |
| `bitmapBytes` | Input | Host | Available byte count, used for bounded parsing |
| `keys` | Input | Device GM | Start address of `Key[keyNum]`; must not be null when `keyNum > 0` |
| `outputValues` | Output | Device GM | Start address of `bool[keyNum]`; must not be null when `keyNum > 0` |
| `keyNum` | Input | Host | Query count; the signed `Extent::ValueType` must not be negative |
| `stream` | Input | Host | ACL stream used for construction, queries, and synchronization |

The exception policy is as follows:

1. An illegal portable format, a negative `keyNum`, or null device pointers with a positive
   count throws `std::invalid_argument`.
2. A device allocation failure throws `std::bad_alloc`.
3. ACL call failures are converted into runtime exceptions containing the operation name.
4. When `keyNum == 0`, no kernel is launched and `keys` and `outputValues` may be null.
5. A `Key` other than `uint32_t` or `uint64_t` is rejected by the compile-time `static_assert`.

## 4.3 Host-side design

### 4.3.1 Parsing and validation

`ParseRoaringBitmap<Key>` performs the following steps on the host:

1. Checks that `bitmap` is non-null, and reads the little-endian cookie or the U64 bucket count.
2. Parses the header, run bitmap, key/cardinality table, and offset table using the bounded or
   unbounded reader.
3. Validates the container/bucket counts, strictly ascending keys, and no overflow of the key
   count accumulation.
4. Parses each container's type and byte range, and validates that offsets lie after the header,
   are monotonic, and that the content does not go out of bounds.
5. Computes the serialized size, key count, and device metadata.
6. For U64, generates the bucket key, byte offset, and U32 metadata for each nested U32 bitmap.

The reader uses byte-by-byte little-endian reads, independent of host pointer alignment and host
endianness. All size additions and multiplications are overflow-checked.

### 4.3.2 Device memory layout

U32 uses the following layout:

```text
+----------------------+------------------------+
| serialized bytes     | aligned Metadata32     |
+----------------------+------------------------+
^ Data()
```

Let the serialized byte size be `S`; then:

```text
metadataOffset = AlignUp(S, alignof(Metadata32))
allocationBytes = metadataOffset + sizeof(Metadata32)
```

U64 uses the following layout:

```text
+----------------------+------------------------+----------------------+
| serialized bytes     | aligned Metadata64     | Bucket descriptors   |
+----------------------+------------------------+----------------------+
^ Data()
```

Let the bucket count be `B`; then:

```text
metadataOffset = AlignUp(S, alignof(Metadata64))
bucketsOffset  = AlignUp(metadataOffset + sizeof(Metadata64), alignof(Bucket))
allocationBytes = bucketsOffset + B * sizeof(Bucket)
```

`SizeBytes()` denotes `S`, excluding the internal metadata and bucket descriptors; `Data()`
returns the device start address of the serialized bytes.

### 4.3.3 Allocation, copy, and lifecycle initialization

The construction phase requests a single device allocation, and writes the serialized bytes,
metadata, and optional bucket descriptors into the corresponding regions via
`aclrtMemcpyAsync`. After all initialization copies are submitted, the specified stream is
synchronized, guaranteeing that the object is query-ready when the constructor returns and that
the host temporary metadata can be released.

If any ACL operation fails during initialization, the copies already submitted to the stream
are first awaited, then the allocation is released, preventing asynchronous copies from
continuing to access the freed target. The destructor releases only the owning allocation and
does not implicitly wait for query tasks on unknown streams.

This container has no separate workspace and does not need TilingData. The host selects the
kernel directly by key type, query count, and alignment status.

### 4.3.4 Core splitting strategy

Each AIV block uses a fixed `T = 1024` SIMT threads. Let the query count be `N` and the number
of AIVs available on the platform be `A`:

```text
requiredBlocks = ceil(N / T)
availableBlocks = max(A, 1)
blockDim = min(requiredBlocks, availableBlocks), N > 0
```

`N == 0` returns directly on the host without computing `blockDim` or launching a kernel. When
`N > 0`, each thread uses a grid-stride loop, so cases where `N` is smaller than the total
thread count, not divisible by 1024, or far larger than the total thread count are all covered
by the same path.

### 4.3.5 U32 aligned-path selection

The U32 key/cardinality table contains 16-bit fields, and the offset table contains 32-bit
fields. The construction phase computes from the actual device allocation base:

```text
aligned16 = (deviceBase + keyCardsOffset) % alignof(uint16_t) == 0
offsetsAligned = offsetsExist &&
                 (deviceBase + containerOffsetsOffset) % alignof(uint32_t) == 0
```

In the portable format, the 16-bit alignment of the key/cardinality table is consistent with
that of containers, so `aligned16` simultaneously determines whether the 16-bit entries, array
elements, and run fields use direct loads. The host selects outside the kernel:

| Condition | Kernel | Load behavior |
| --- | --- | --- |
| Both 16-bit and 32-bit addresses aligned | `RoaringBitmapContains32AlignedKernel` | 16/32-bit direct GM loads |
| Only 16-bit addresses aligned | `RoaringBitmapContains32Aligned16Kernel` | 16-bit direct loads; 32-bit assembled byte-wise |
| Other cases | `RoaringBitmapContains32Kernel` | Both 16/32-bit assembled byte-wise |

The alignment decision is not placed inside the query loop, avoiding repeated execution of the
same branch per key. The starting alignment of the U64 bucket's nested bitmaps may differ, so a
conservative byte-load path is used.

## 4.4 Kernel-side design

### 4.4.1 Kernel paths

| Kernel | Key type | Selection condition |
| --- | --- | --- |
| `RoaringBitmapContains32AlignedKernel` | U32 | Both 16-bit and 32-bit fields aligned |
| `RoaringBitmapContains32Aligned16Kernel` | U32 | Only 16-bit fields aligned |
| `RoaringBitmapContains32Kernel` | U32 | General unaligned fallback |
| `RoaringBitmapContains64Kernel` | U64 | U64 portable bucket query |

The three U32 kernels share the same algorithm template, differing only in load strategy. U64
queries the bucket first, then reuses the U32 container algorithm.

### 4.4.2 SIMT task mapping

Let the block index be `b` and the thread index be `t`:

```text
globalThread = b * T + t
totalThreads = blockDim * T
queryIndex = globalThread + k * totalThreads, k = 0, 1, 2, ...
```

When `queryIndex < N`, the thread reads one key, performs the membership determination, and
directly writes the corresponding bool. Different queries have no data dependencies and require
no cross-core synchronization or atomic operations.

### 4.4.3 U32 query flow

```mermaid
flowchart TD
    A[Read a uint32 key] --> B[Split upper and lower]
    B --> C{numContainers < 8?}
    C -->|Yes| D[Linear-search the upper key]
    C -->|No| E[Binary-search the upper key]
    D --> F{Container found?}
    E --> F
    F -->|No| G[Result false]
    F -->|Yes| H{Is the run bit set?}
    H -->|Yes| I[Scan ordered runs and exit early]
    H -->|No| J[Read the cardinality]
    J --> K{Cardinality <= 4096?}
    K -->|Yes| L[Array linear or binary search]
    K -->|No| M[Bitset byte and bit test]
    I --> N[Write out the bool]
    L --> N
    M --> N
```

When the container count and the array cardinality are below 8, linear search is used to avoid
the loop and branch overhead of binary search on tiny inputs; other cases use binary search. Run
containers are scanned in start order, returning false early when `start > lower`.

### 4.4.4 U64 query flow

The U64 kernel splits the key into `bucketKey` and `bucketValue`, and binary-searches
`bucketKey` in the contiguous bucket descriptor array. On a hit, `bitmap + bucket.byteOffset`
serves as the nested U32 bitmap base, and the U32 membership logic is invoked; on a miss, false
is written directly. The bucket descriptors are generated during construction, and queries do
not scan the outer serialized stream.

### 4.4.5 Tails, empty inputs, and exception paths

The grid-stride loop always uses `queryIndex < keyNum` as its condition, so tails that are not
multiples of 1024 never go out of bounds. `keyNum == 0` returns on the host without reading or
writing device pointers. In positive-count scenarios, exactly one bool is written per input
position; input keys may be unordered and are not modified.

Format errors are rejected during host construction and never reach device queries; the kernel
receives only the already-generated metadata and a legal owning allocation.

### 4.4.6 Storage, pipelining, and device APIs

This kernel does not use the traditional `CopyIn -> Compute -> CopyOut` UB pipeline. The bitmap,
metadata, keys, and output all reside in GM; each thread performs a few discrete, on-demand reads
by key and directly writes back one bool.

| Item | Design |
| --- | --- |
| UB/L1/L0 | Not requested; random queries have no continuously reusable tiles |
| workspace | Not requested |
| double buffer | Not applicable; there is no continuous CopyIn/CopyOut pipeline |
| shared memory | Not used; threads share no intermediate results |
| warp shuffle/reduce | Not used; single-key queries need no cross-thread reduction |
| atomic | Not used; each thread writes a different output element |

The device mechanisms used include `AscendC::Simt::VF_CALL`, `AscendC::Simt::Dim3`, `__gm__`,
`GetBlockIdx`, `GetBlockNum`, `GetThreadIdx`, `GetThreadNum`, and plain GM loads/stores.

## 4.5 Device Ref and stream lifecycle

```text
construct(bitmap, stream)
    Host parse -> one allocation -> H2D copies -> synchronize(stream)
        |
        +-- ContainsAsync(..., stream): enqueue only
        |       bitmap / keys / output remain alive until the stream completes
        |
        +-- Contains(..., stream): enqueue + synchronize(stream)
    destroy only after outstanding asynchronous work completes
```

The construction synchronization guarantees that the internal data is readable after the object
is returned. `ContainsAsync` does not copy or retain keys/output; the caller must guarantee that
the owning bitmap, inputs, and outputs remain valid until the corresponding stream completes.
`RoaringBitmapRef` likewise owns no memory and cannot extend the owning container's lifetime.

# 5. Key Design Decisions

## 5.1 Portable format preserved as-is

This design does not expand the bitmap into a plain key array; the device allocation retains the
original serialized bytes. This preserves the compression benefits of the portable format and
uses the same array, bitset, run, and U64 bucket semantics as cuCollections.

The host metadata stores only the offsets, counts, and format flags needed by device queries.
With format validation decoupled from queries, each `Contains` no longer re-reads the cookie or
re-derives the container layout.

## 5.2 Bounded parsing and compatible construction

| Option | Advantage | Limitation | Applicable scenario |
| --- | --- | --- | --- |
| `bitmap + bitmapBytes` | Every read range is verifiable; truncated inputs can be rejected | The caller must supply the length | Files, networks, and external inputs |
| `bitmap` only | Usage close to cuCollections | Cannot know the real boundary of the host allocation | Complete, trusted memory objects |

Both constructions produce the same device layout and query path, without affecting membership
semantics.

## 5.3 Single device allocation

The serialized bytes, metadata, and bucket descriptors use one contiguous allocation, reducing
allocation and free counts and simplifying move semantics and exception cleanup. The metadata is
placed after the serialized bytes according to its own alignment requirements, and the U64
bucket descriptors are then aligned to `alignof(Bucket)`.

The query phase requests no temporary device memory; the extra storage is:

```text
U32 overhead = alignment padding + sizeof(Metadata32)
U64 overhead = alignment padding + sizeof(Metadata64)
               + B * sizeof(Bucket)
```

## 5.4 Search strategies

| Query target | Small-scale path | General path | Worst-case complexity |
| --- | --- | --- | --- |
| U32 container key | Linear search for `C < 8` | Binary search | `O(log C)` |
| Array element | Linear search for `cardinality < 8` | Binary search | `O(log N)` |
| Bitset | Byte load + bit test | Same as left | `O(1)` |
| Run | Ordered linear scan with early exit | Same as left | `O(R)` |
| U64 bucket | No separate small-scale branch | Binary search | `O(log B)` |

The threshold 8 stays consistent with cuCollections' small-scale search strategy, avoiding
binary-search loop overhead for extremely small tables.

## 5.5 Aligned loads and the general fallback

Aligned integer GM loads can reduce byte-wise assembly instructions, but the actual device
address of the portable bytes is determined jointly by the allocator and the format offsets. The
design generates three U32 paths by splitting before the host launch, retaining direct loads for
the aligned case while providing a byte-wise little-endian fallback for any legal unaligned
input.

The nested U32 bitmaps of U64 have different bucket byte offsets, and a single top-level check
cannot prove that the 16/32-bit addresses of all buckets are aligned; therefore a uniform
byte-load path is used first to guarantee correctness.

## 5.6 Random GM access scheme

The accessed query positions are determined by the key, the container type, and the hit outcome.
Different threads typically access different containers, making reusable contiguous UB tiles
unlikely; bitset and array binary searches and U64 bucket binary searches are also
data-dependent accesses. Therefore this design introduces no UB bulk transfers, shared memory,
warp shuffles, or atomic operations.

This choice is consistent with the CUDA reference implementation's structure of "one thread
processing one key, directly reading the serialized data". If upper-layer interfaces with
per-bucket or per-container pre-grouping appear later, grouped transfers can be re-evaluated, but
the input order and output semantics of the basic
`Contains(keys, outputValues, keyNum, stream)` should not change.

# 6. Supported Hardware

| Supported chip version | Ticked items |
| --- | --- |
| Ascend 950PR&950DT products | √ |

# 7. Operator Constraints

| Type | Constraint |
| --- | --- |
| Key types | Only `uint32_t` and `uint64_t` are supported |
| Bitmap format | Only portable serialization is supported; frozen serialization is not supported |
| U32 containers | array, bitset, and run are supported |
| U64 format | Bucket keys must be strictly ascending, and each bucket contains a legal U32 portable bitmap |
| Container capability | Read-only; no insertion, deletion, dynamic updates, or bitmap construction from a key array |
| Query input | `keys` and `outputValues` are device pointers, logically 1-D contiguous arrays |
| Empty query | Null pointers are allowed when `keyNum == 0`, and no kernel is launched |
| Positive-count queries | `keys` and `outputValues` must not be null; the signed `keyNum` must not be negative |
| Owning semantics | The container is move-only; copying is forbidden |
| Pointer-only construction | Only for complete, trusted host serialized bitmaps |
| Asynchronous lifecycle | The bitmap, keys, and output must not be freed or overwritten before the stream completes |
| Alignment | U32 automatically falls back to byte-loads when unaligned; U64 uses the conservative byte-load |
| Other hardware | Outside this task's support scope; compilation, AIV resources, and performance metrics require re-validation |

# 8. Feature Cross-Analysis

The RoaringBitmap implementation path is jointly determined by the key type, container type,
offset table, and device address alignment:

| Feature combination | Host handling | Kernel path |
| --- | --- | --- |
| U32 + array | Parses key/cardinality and offsets | Linear search for small arrays, binary search for large arrays |
| U32 + bitset | Parses cardinality and offsets | Reads the byte at `lower / 8` and tests the bit |
| U32 + run | Parses the run bitmap and offsets | Scans `(start, length)` pairs with early exit |
| U32 + no offset table | The host computes at most 4 container offsets | Reads computed offsets from metadata |
| U32 + aligned tables | Records 16/32-bit alignment flags | Alignment-specific kernels |
| U32 + unaligned tables | Records the general fallback flag | Byte-wise little-endian kernel |
| U64 | Generates contiguous bucket descriptors | Bucket binary search + U32 byte-load query |
| `keyNum == 0` | Returns directly on the host | No kernel launched |
| `keyNum > 0` | Computes `blockDim` | Grid-stride loop covers all keys |

The conceptual mapping to cuCollections is as follows:

| cuCollections concept | Ascend design |
| --- | --- |
| serialized roaring bitmap | Parsed on the host and copied as-is to GM |
| Device iterator range | `void* + keyNum` |
| CUDA stream | `aclrtStream` |
| `cub::DeviceTransform` | Ascend C AIV SIMT grid-stride kernel |
| owning bitmap | Move-only `RoaringBitmap` |
| non-owning reference | `RoaringBitmapRef` |

The bitmap allocation is read-only during queries and can serve multiple read-only queries; each
query writes only its own output range. If multiple streams use the same bitmap, the caller must
ensure the bitmap's lifetime covers all streams and avoid different queries writing overlapping
output regions.

# 9. Maintainability and Testability Analysis

## 9.1 Verification standards and criteria

### 9.1.1 Functional and documentation standards

| Verification item | Criterion |
| --- | --- |
| Function | Supports construction, destruction, and Contains; keys support U32/U64; covers legal generalized inputs |
| Documentation | Design document, API description, and test cases complete and standardized |

### 9.1.2 Accuracy standard

Contains results are required to be binary-identical. This design compares bool outputs per
input key and sets no floating-point error threshold.

### 9.1.3 Performance standard

Performance results record the host submission elapsed time and the device execution elapsed
time, used to identify performance regressions in the construction, destruction, and query paths.

## 9.2 Verification matrix

| Case category | Typical scenario | Related requirement | Expectation |
| --- | --- | --- | --- |
| Empty input | Empty U32/U64 bitmaps, `keyNum == 0` | R1, R3, R6 | No kernel launched, no out-of-bounds access |
| Query count boundaries | 1, 1023, 1024, 1025, far greater than the total thread count | R5, R6 | Exactly one correct bool written per position |
| U32 array | Small/large cardinality, hits and misses | R2, R8 | Binary-identical to the host reference |
| U32 bitset | Boundary bits, hits and misses | R2, R8 | Binary-identical to the host reference |
| U32 run | Single run, multiple runs, with/without an offset table | R2, R8 | Binary-identical to the host reference |
| U32 mixed | Mixed array, bitset, and run containers | R2, R8 | Container routing correct |
| U32 alignment | Both 16/32-bit aligned, only 16-bit aligned, general fallback | R2, R8 | The three kernels produce identical results |
| U64 buckets | Empty bucket, single bucket, multiple buckets, bucket gaps and boundaries | R3, R8 | Bucket binary search and nested U32 queries correct |
| Key boundaries | 0, maximum, high-bit switchover points, hits and misses | R1, R8 | Unsigned splitting and comparison correct |
| Lifecycle | Move construction, move assignment, synchronous/asynchronous queries, Ref | R4, R5 | Unique ownership, consistent results |
| Illegal format | Illegal cookie, truncation, unordered keys, illegal offsets, overflow | R7 | Host construction rejects; no kernel launched |
| Portable format data | `bitmapwithoutruns.bin`, `bitmapwithruns.bin`, `portable_bitmap64.bin` | R1-R3, R8 | Consistent with the format reference results |
| Performance matrix | U32/U64 construction, destruction, and Contains | R1-R5 | Host and device elapsed times recorded |

## 9.3 Maintainability analysis

This design splits modules by responsibility:

```text
public API       : Interface contract and owning lifecycle
Host parser      : Portable format, boundary, ordering, and overflow validation
Device metadata  : Compact read-only descriptions needed by queries
Kernel dispatch  : Key type, blockDim, and aligned-path selection
Device query     : Array / bitset / run / U64 bucket queries
```

Format parsing and device queries share the same metadata definitions, so adding format
validation does not change the public interface; the three U32 alignment kernels share the
algorithm template, preventing semantic divergence between optimized paths. Performance
threshold or search-strategy adjustments must cover the corresponding paths in 9.2, and a single
input must not substitute for the full matrix.

## 9.4 Accuracy verification

Contains outputs bools, involving no floating-point error. Accuracy verification computes golden
results using a trusted host Roaring implementation or portable format reference data, compared
element-wise:

```text
for i in [0, keyNum):
    ascendOutput[i] == referenceContains(keys[i], bitmap)
```

Verification also covers hits, misses, container boundaries, the U32 maximum, U64 bucket
boundaries, and non-multiple-of-block tails. Any single mismatched bool fails the case.

## 9.5 Performance verification

Performance verification covers U32/U64 construction, destruction, and Contains. Performance
analysis focuses on parsing, allocation, and H2D initialization in the construction phase, and
on kernel launch, random GM reads, container/bucket searches, run scans, and low-parallelism
scenarios in the Contains phase.

## 9.6 Compatibility and risk analysis

This design adds `RoaringBitmap` and `RoaringBitmapRef` without changing the public interfaces
of the existing `StaticMap`, `StaticSet`, or `DynamicMap`. The public query interfaces use ACL
streams and `void*` device addresses, introducing no CUDA iterator types; the internal metadata
is trivially copyable and does not depend on device-side STL.

| Risk | Trigger condition | Impact | Design measure |
| --- | --- | --- | --- |
| Pointer-only construction goes out of bounds | Incomplete or untrusted input | Host parsing may access invalid addresses | External input uses the `bitmapBytes` overload |
| Run scan long tail | A single container contains many runs | Query branches and GM reads increase | Keep ordered early exit and include run cases |
| U64 two-level search | Many buckets with high hit rates | A U32 query still follows the bucket binary search | The host pre-generates descriptors, avoiding repeated parsing |
| Unaligned loads | Serialized table addresses do not satisfy integer alignment | Direct integer reads are unsafe | Split to the byte-load fallback before launch |
| Asynchronous early release | Destructing or freeing inputs/outputs before the stream completes | Device accesses invalid memory | Public interfaces and usage documentation state the lifecycle clearly |
| Overlapping writes from multiple streams | Two queries write the same output region | Data race | The caller guarantees non-overlapping output regions or synchronizes them |
