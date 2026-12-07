# StaticMultiset API and Usage Examples

`aclco::StaticMultiset<Key>` is a fixed-capacity multiset that supports `int32_t` and `int64_t`.
Every successful insertion occupies one element, including duplicate keys. The capacity remains fixed after construction.

## Construction and Lifecycle

```cpp
#include "static_multiset.h"
#include <limits>

aclco::StaticMultiset<int64_t> set(
    aclco::Extent<std::size_t>(1024), std::numeric_limits<int64_t>::lowest(), stream);
// keys, counts, probes, and matches are allocated by the caller on the device.
auto failed = set.Insert(keys, aclco::Extent<std::size_t>(n), stream);
set.CountEach(keys, counts, aclco::Extent<std::size_t>(n), stream);
auto total = set.Count(keys, aclco::Extent<std::size_t>(n), stream);
auto written = set.Retrieve(keys, aclco::Extent<std::size_t>(n), probes, matches,
                            aclco::Extent<std::size_t>(outputCapacity), stream);
```

The constructor arguments are, in order, the capacity, the reserved empty key, and the ACL stream. A capacity of 0 or an allocation byte-count overflow throws
`std::invalid_argument`; an ACL allocation or execution failure throws `std::runtime_error`.
The destructor releases the container's own device storage and does not release the caller's input, output, or stream.
The container cannot be copied but can be moved; a moved-from source object only allows destruction, reassignment, and the Capacity query.

All batch interfaces complete the work on the current stream before returning. Calls from multiple streams or threads to the same instance must be serialized by the caller.
When the input depends on another stream, the caller must first establish the inter-stream dependency. The destructor must complete before the ACL context is destroyed.

## Interfaces

In the following, `Extent` denotes `aclco::Extent<std::size_t>`, and all array pointers refer to device storage.
The stream argument may be omitted; its default value is `nullptr`, denoting the ACL default stream.

| Interface | Behavior |
| --- | --- |
| `Capacity()` | Returns the logical capacity. |
| `Size(stream)` | Returns the total number of elements, including duplicates. |
| `Clear(stream)` | Clears all elements; the capacity is unchanged. |
| `Insert(keys, n, stream)` | Inserts keys and returns the failure count; duplicate keys are inserted normally. |
| `InsertIf<Stencil, Predicate>(keys, stencil, n, stream)` | Uses `Predicate{}` to select elements; unselected elements do not count toward the failure count. |
| `Contains(keys, output, n, stream)` | Writes one byte of 0 or 1 for each item. |
| `ContainsIf<Stencil, Predicate>(keys, stencil, output, n, stream)` | Queries the elements that satisfy the condition; other positions are written with 0. |
| `Find(keys, output, n, stream)` | Writes the key on a hit, or the reserved empty key on a miss. |
| `FindIf<Stencil, Predicate>(keys, stencil, output, n, stream)` | Writes the reserved empty key at positions that do not satisfy the condition or miss. |
| `Count(keys, n, stream)` | Returns the total number of matches for each queried key, counting duplicates repeatedly. |
| `CountEach(keys, output, n, stream)` | Writes the `uint64_t` match count for each query. |
| `CountEachOuter(keys, output, n, stream)` | Writes `max(match count, 1)` for each query; the output is `uint64_t`. |
| `Retrieve(keys, n, probes, matches, outputCapacity, stream)` | Outputs all matching pairs in the query input order and returns the pair count. |
| `RetrieveAll(output, outputCapacity, stream)` | Outputs all keys in the order of successful insertion and returns the element count. |

Contains, Find, CountEach, and CountEachOuter also provide `(keys, n, output, stream)` overloads.
The conditional interfaces additionally provide reference-order overloads that take a predicate object and preserve that object's state:

```cpp
set.InsertIf(keys, n, stencil, pred, stream);
set.ContainsIf(keys, n, stencil, pred, output, stream);
set.FindIf(keys, n, stencil, pred, output, stream);
```

CountEach and CountEachOuter also provide `(keys, n, equal, hash, output, stream)` overloads.
The probing equivalence relation must be consistent with key equality, and the hash must match the table-building hash; the default hash can use
`StaticMultiset<Key>::Hasher`, which is MurmurHash3 Fmix32 for I32 and Fmix64 for I64, with a seed of 0.
Incompatible probing strategies do not guarantee correct results.

## Boundaries, Capacity, and Determinism

Zero-length inputs allow null pointers. A non-zero-length `Insert(nullptr, n)` returns n; a non-zero-length empty input or empty output for other queries
throws `std::invalid_argument`. A non-zero-length empty stencil for the conditional interfaces also throws an exception.
The query batch size is independent of the container capacity; for example, a container with a capacity of 128 can accept 130 queries.
The output must not overlap the input arrays.
The actual array lengths behind the pointers are the caller's responsibility; the interfaces cannot infer the allocation lengths from raw pointers.

A selected reserved empty key counts as an insertion failure. When the capacity is insufficient, earlier valid, selected elements from the input are retained first, and the failure total of the remaining valid elements plus the reserved empty keys is returned; insertions that already succeeded are not rolled back. When the explicit output capacity of Retrieve and RetrieveAll is insufficient, `std::length_error` is thrown and nothing is written. When the total count could exceed the uint64 range, an overflow is conservatively reported.

For example, if the container holds `[2, 2, 3]` and the query is `[2, 2, 4]`, CountEach returns `[2, 2, 0]`, Count returns 4,
and Retrieve outputs the four pairs `(2, 2)`. After clearing and rebuilding with the same batch order, RetrieveAll still outputs `[2, 2, 3]`.
The internal hash slots are not public state, and a consistent physical slot layout after parallel rebuilds is not guaranteed.

## Implementation and Memory

When the numeric range of valid keys is smaller than the number of internal slots, a directly addressed uint64 counting table is used; when the numeric range is larger,
an open-addressing table holding keys and uint64 duplicate counts is used. The strategy is determined by the key range of the first valid insertion and
does not depend on a fixed shape, specific key values, or test patterns. In direct-addressing mode, when a subsequent valid key exceeds the current range,
the hash table is rebuilt with the existing elements before performing the insertion. Another static array stores the sequence of successfully inserted keys.
The logical capacity C is separate from the number of internal hash slots. The slot count P is the smallest power of two not less than C. Keys and uint64 counts use separate contiguous arrays,
allocated according to their actual representations; in addition, there is a 73968-byte segmented counting and prefix-sum workspace. The static device allocations are as follows, excluding the caller's input/output and ACL allocation alignment:

| Current representation | Allocated bytes (plus the fixed workspace) |
| --- | --- |
| Empty container or contiguous interval | `C*sizeof(Key)`. |
| Direct-addressing counting table | `C*sizeof(Key) + 8*P`. |
| General hash table | `C*sizeof(Key) + (sizeof(Key)+8)*P`. |

For example, when C is 200 million, the interval representation occupies about 0.800 GB and 1.600 GB for I32/I64 respectively; the general hash-table representation
occupies about 4.021 GB and 5.895 GB respectively. The required arrays are allocated and initialized only on the first general insertion or interval conversion,
and those costs belong to that Insert/InsertIf; the later costs must not be ignored by comparing only the creation latency.
Clear releases the counting and hash-key arrays after synchronization and retains the element array and the fixed workspace.
The input is not additionally copied to a temporary device array.
The sorted array is the element storage held by the container and is used for stable retrieval and the fixed overflow-retention rule.

`static_multiset_ref.h` provides read-only Count, Contains, and Find device references; concurrent reads and writes are not supported.
The general hash table uses bounded linear probing. When the logical capacity is a power of two and distinct keys fill the table, a miss query traverses all slots in the worst case.
Performance results for contiguous-interval inputs cannot be generalized to that case.

## Build and Validation

Use CANN 9.0.0-beta.2 or later and a 950-capable ccec/bisheng. Follow the repository's Catch2 build method.
The functional tests are located in `tests/static_multiset/`, and the performance tests are located in `tests/performance/static_multiset/`.

```bash
bash scripts/build.sh -b
bash scripts/build.sh -r --test-name static_multiset
bash scripts/build.sh -p
```

You can also build specific targets in a configured CMake build directory and run them serially:

```bash
cmake --build build_cmake/ccec_build --target collection_tests_static_multiset_insert_test
ctest --test-dir build_cmake/ccec_build -R '^collection_tests_static_multiset_' -j1 --output-on-failure
```

Each performance file produces an independent `static_multiset_perf_*` program. The performance uses the synchronous-interface wall-clock time of the original tests;
the Mean CPU Time and Mean Device Time in the framework report come from the same source and cannot be treated as two independent metrics.
The original 14 functional tests and 10 performance files keep their assertions and parameters; the shared helper header is `tests/common/static_multiset_test_common.h`.
The additional semantic tests cover exact retrieval of frequencies and ordering, the over-capacity retention rule, no writing when the output capacity is insufficient, stateful predicates,
the reserved empty key, I64 extremes, uint64 total counting, move ownership, and stable compaction across compute cores.
