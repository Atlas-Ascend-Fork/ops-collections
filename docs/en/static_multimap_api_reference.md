# StaticMultimap API and Usage Examples

`aclco::StaticMultimap<Key, Value>` is a fixed-capacity device multimap container. Each key-value pair occupies its own slot, and both duplicate keys and fully identical key-value pairs are retained. Key and Value support `int32_t` and `int64_t`, targeting the SIMT-capable Ascend 950PR&950DT products, built with C++17 and the CANN compiler.

## Lifecycle and Calling Conventions

```cpp
#include "static_multimap.h"

// The caller completes ACL initialization, device selection, and stream creation first.
aclco::StaticMultimap<int32_t, int32_t> map(
    aclco::Extent<std::size_t>(1024), INT32_MIN, INT32_MIN, stream);
// devicePairs points to aclco::Pair<int32_t, int32_t>[n] already copied to the device.
auto failed = map.Insert(devicePairs, aclco::Extent<std::size_t>(n), stream);
auto size = map.Size(stream);
// deviceKeys points to int32_t[q] on the device, and deviceValues points to int32_t[q].
map.Find(deviceKeys, deviceValues, aclco::Extent<std::size_t>(q), stream);
map.Clear(stream);
```

The construction capacity must be greater than 0. `Capacity()` returns the actual capacity, `Size(stream)` returns the total number of elements, and `Clear(stream)` clears the elements while keeping the capacity. The destructor releases the owned device memory, so the object must be destructed before the ACL device reset and finalization. Copying is forbidden; moving transfers ownership, and after the move the original object's Capacity is 0 and its other methods report `std::logic_error`.

Inputs, outputs, and stencils all point to contiguous device memory; the caller guarantees that the actual types, allocation lengths, and lifetimes are correct. Non-zero inputs and outputs must not overlap. All batch methods complete the current device work synchronously; when different host threads or ACL streams call the same object, the caller must serialize them. The default `stream=nullptr` uses the ACL default stream.

## Interfaces

In the following table, `n` and `outputCapacity` are both of type `aclco::Extent<std::size_t>`, and `stream` may be omitted. Data pointers use `void*` in the public interfaces; stencils keep the `Stencil*` type.

| Method | Behavior |
| --- | --- |
| `Insert(pairs, n, stream)` | Inserts a Pair array and returns the failure count. When the capacity is insufficient, a prefix of the input indices is accepted and existing elements are unchanged. If `n > 0` and `pairs` is null, throws `std::invalid_argument`. |
| `InsertIf<Stencil, Predicate>(pairs, stencil, n, stream)` | Default-constructs the device predicate and inserts only the selected elements. When the capacity is insufficient, a prefix of the selected elements in input order is accepted, and the number of selected-but-not-inserted elements is returned. |
| `Contains(keys, output, n, stream)` | Outputs n bools, `true` on a hit. |
| `ContainsIf<Stencil, Predicate>(keys, stencil, output, n, stream)` | Writes `false` when the predicate does not hold; otherwise performs the query. |
| `Find(keys, values, n, stream)` | Writes the smallest Value for the key on a hit, and emptyValue on a miss. |
| `FindIf<Stencil, Predicate>(keys, stencil, values, n, stream)` | Writes emptyValue when the predicate does not hold; otherwise queries following the Find rule. |
| `Count(keys, n, stream)` | Returns a `uint64_t` scalar total match count. Duplicate queries are counted repeatedly. |
| `Retrieve(keys, n, probeOut, valueOut, outputCapacity, stream)` | Outputs all matches and returns the count. Ordered by query index, with each query's Values in ascending order; probeOut writes the corresponding query Key. |
| `RetrieveAll(keyOut, valueOut, outputCapacity, stream)` | Outputs all elements and returns the count, retaining duplicate key-value pairs; the output order is not part of the interface contract. |

Zero-length calls allow null data pointers, and a zero-match retrieval also allows a null output. Querying emptyKey always results in a miss.

emptyKey and emptyValue are reserved values and must not appear in the selected insertion elements. The insertion checks all selected inputs before modifying the container; if any reserved value exists, it throws `std::invalid_argument` and keeps the original state. Unselected elements are not validated. A non-zero-length empty input or empty stencil for InsertIf throws `std::invalid_argument`; a non-zero-length empty input or empty output for other queries also reports a parameter error.

Retrieve and RetrieveAll verify the match count before writing. Insufficient capacity throws `std::length_error` without truncating or rewriting the output. Overflow of the declared byte count or of the counting upper bound reports `std::overflow_error`. ACL allocation and execution failures report `std::runtime_error` with an error code. After a device execution error, no transactional rollback is guaranteed; the object should be rebuilt after the device error is handled.

## Implementation and Performance Scope

When the capacity does not exceed `UINT32_MAX`, the container densely stores Pairs in acceptance order, and each slot of the hash table holds a 32-bit Key or key digest plus a 32-bit element index. Nonnegative integer keys within `[0, capacity)` are first scattered to unique starting slots through a reversible permutation within the capacity range; the permutation uses an odd multiplier and cycle walking over the smallest power-of-two domain, which both avoids starting-slot collisions and avoids consecutive keys contending for atomic operations within the same cache line. Other I32 keys use integer-multiplication hashing, and other I64 keys use the MurmurHash3 finalizer; multiplicative range reduction maps the hash to the actual capacity. Bounded linear probing retains all duplicate Pairs. The insertion writes Pairs contiguously and publishes the slot index with a single 64-bit CAS; the inserting thread does not read other threads' Pairs, and queries run after the insertion kernels complete. I64 queries compare the full Key after the digest matches, so digest collisions are not treated as key equality.

The static device storage of this representation is `capacity * (sizeof(Pair<Key,Value>) + 8) + 4` bytes, excluding allocator overhead; the trailing 4 bytes are a state word reused by insertion calls. Capacities beyond the 32-bit index range use direct key-value slots and 64-bit probe indices to avoid index truncation. Clear empties the slot indices and resets the element count; the dense region is subsequently overwritten by new inputs, and historically valid elements are not retained.

Count uses uint64_t local counting and multi-level blocked prefix sums; within each block a warp scans cooperatively, and offsets are accumulated across blocks by subsequent kernels. Retrieve performs a prefix sum over the total counts of every 256-query block, and the output kernel recomputes intra-block offsets with a warp scan, preserving the query order and in-segment in-place heap sorting. RetrieveAll only guarantees returning the complete key-value pair multiset, not the output order. In the regular dense mode, elements are exported directly by acceptance position, so the current implementation retains the cross-batch acceptance order; this is an implementation behavior that callers must not rely on. The large-capacity direct-slot mode first compacts valid slots and sorts them to guarantee the reproducibility of repeated runs required by the task.

Retrieve caches single-match Values during the counting phase; when the capacity hint and budget conditions are satisfied, it additionally records multi-match Values to avoid a second probing pass. When a single query hits the whole table and the result is 32–2048 entries, it reads the dense values directly and sorts them with one warp. The extra cache request does not exceed 32 MiB, at most 1024 values per query, and reuses the existing matches allocation. When not enabled, on cache overflow, or on allocation failure, it falls back to the original probing path; the capacity check and per-query ascending Value order are unchanged.

Count and Retrieve reuse the in-object query buffers and the prefix workspace, allocated only on first use or when the capacity is insufficient. Clear keeps the cache, and the destructor releases it; calls on the same object still require external serialization.

A nearly full table, high collision rates, or highly duplicated keys increase the linear probing cost; a single query returning a large number of matches also increases the cost. In dense mode, the RetrieveAll latency is independent of the input permutation and is always a single contiguous export; the direct-slot mode still includes compaction and sorting costs. Validation, synchronization, and workspace allocation happen inside the corresponding interfaces, and timing cannot exclude these costs. Passing the functional tests does not replace the per-case acceptance of the official 32 large-scale performance cases.

## Tests

The functional tests are located in `tests/static_multimap`, the performance tests are located in `tests/performance/static_multimap`, and the shared helper functions are located in `tests/common/static_multimap_test_common.h`. The tests retain the task attachment's inputs, assertions, and performance timing ranges.

`contract_test.cpp` covers conditional-insertion prefixes, error paths that do not modify the output, 64-bit sweeps, integer boundaries, and resource moves. `bulk_sequence_test.cpp` checks mixed operations under different capacities, duplicate counts, and hit rates. `direct_storage_test.cpp` forces direct storage at small capacities and covers the common batch operations, a full table, cross-block queries, reinsertion after clearing, and moves; the production constructor still selects the storage mode by capacity.

After building with the repository's CMake configuration, you can run:

```bash
ctest --test-dir <build-directory> -R '^collection_tests_static_multimap_' --output-on-failure -j1
```

The performance tests use the repository's existing framework and the official attachment scales; both time fields come from host wall-clock timing of synchronous calls, not independently measured kernel execution times. Device performance profiling uses the official msopprof and is interpreted separately from the end-to-end elapsed time.

With `BUILD_PERFORMANCE` enabled, you can run the query-buffer reuse benchmark, which checks result consistency, the number of explicit device allocations/frees, and the host elapsed time:

```bash
cmake --build <build-directory> --target multimap_query_scratch
<build-directory>/tests/multimap_query_scratch 1000 0 --expect-reuse
```
