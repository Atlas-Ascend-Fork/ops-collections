# DynamicMap Container Design Document

## Requirement Background

### 1.1 Requirement source

The community task `dynamicMap_task_doc` requires implementing a **dynamically growing concurrent hash table container** and its operators on the Ascend NPU based on Ascend C / C++, completing the full design, development, and testing process for the container and operators, and submitting the code to the Ascend operator open-source repository [ops-collections](https://gitcode.com/cann/ops-collections) after acceptance.

### 1.2 Background

#### 1.2.1 Container objectives

`dynamic_map` is a `key → value` concurrent hash table whose capacity **grows automatically** with insertions, exposing the following interfaces externally: construction, destruction, `Insert`, `Erase`, `Find`, `Contains`, `Reserve`, and `InsertOrAssign`. The `key` / `value` data types support `uint16`, `uint32`, `uint64`, and `float32`.

The design objectives for this task are as follows:

1. Provide the above 8 interfaces and 4 key/value types, with correct behavior on legal inputs.
2. The interfaces use a `void* start address + element count (Extent)` instead of `first/last` iterators, keeping the semantics consistent, and return the success count `SizeType`.
3. Implement generalized functionality covering legal input scenarios of any scale, `UNIQUE`/duplicate distributions, and various `MatchingRate` values.
4. Accuracy is consistent with the `tests/static_map` reference implementation; performance meets the compliance requirements specified in the task book: with the reference latency of the task-book performance cases as the baseline, the compliance coefficient is no lower than 0.7 for `I32`/`I16` and no lower than 0.5 for `I64`.
5. The target hardware is the Ascend 950PR&950DT products.

#### 1.2.2 Baseline source

This task uses the already-implemented `StaticMap` of ops-collections as the underlying reuse baseline; the function and performance requirements follow the community task `dynamicMap_task_doc`. The design analysis references the following paths:

| Baseline layer | Direct path | Purpose |
| --- | --- | --- |
| Underlying hash-table reuse layer | `include/static_map.h` / `include/detail/open_addressing/` | Reuses the open-addressing hash table and all device kernels (Insert/Find/Contains/Erase, and so on) |
| Accuracy reference layer | `tests/static_map/*` | Cross-checks the functional scenarios of each interface and the golden comparison method |
| Performance requirement layer | `dynamicMap_task_doc` performance requirement table | Cross-checks the reference latency and compliance coefficient of each interface |

`DynamicMap` and the underlying `StaticMap` have different responsibilities: `StaticMap` is responsible for device computation on a single fixed-capacity open-addressing hash table; `DynamicMap` is responsible for host-side orchestration — managing a set of growing `StaticMap` sub-tables, cross-sub-table query and deletion merging, and `size` maintenance. This design document describes the two layers separately.

#### 1.2.3 Current-state analysis

The ops-collections repository **has already implemented `StaticMap`** (an open-addressing hash table), whose public interfaces include `Insert` / `InsertOrAssign` / `InsertIf` / `InsertAndFind` / `Find` / `FindIf` / `Contains` / `ContainsIf` / `Erase` / `Clear` / `Count` / `Capacity`, with a constructor of the form `StaticMap(capacity, emptyKey, emptyValue, pred, probingScheme, storage, stream)`. The `key` / `value` sizes are both no larger than 8 bytes, and all computation is offloaded to AIV-core device kernels (launched in the form `<<<aivCoreNum, 0, stream>>>`).

Therefore, the core work of `DynamicMap` is a **host-side C++ orchestration layer** on top of `StaticMap`: the hash table core does not need to be reimplemented; only the "growth + cross-sub-table merge + size maintenance" logic and a lightweight device merge kernel for merging multi-sub-table query results need to be added. The key constants of this design are `minInsertSize = 1E4`, `maxLoadFactor = 0.60`, and growth factor `2`.

The insertion semantics of a dynamically growing hash table can be abstracted into three steps:

```mermaid
flowchart TD
    A(["Insertion accumulation"]) --> B{"Active sub-table occupancy<br/>reached max_load_factor?"}
    B -- No --> C["Keep writing to the active sub-table"]
    B -- Yes --> D["Append a new sub-table with ×2 capacity"]
    D --> C
    C --> E["Fan out and merge across<br/>all sub-tables on query/deletion"]
```

## Requirement Analysis

### 2.1 External component dependencies

No new third-party components are introduced. It reuses the existing `StaticMap` container of ops-collections, `Pair` / `Extent` / `ProbingScheme` / `Storage` / hashers, test common utilities (`acl_env` / `device_buffer` / `generators` / `map_factory`), and the performance test framework (`tests/performance/performance_test_framework.h`).

### 2.2 Internal adaptation modules

| Module | Planned file | Design responsibility |
| --- | --- | --- |
| Container header file | `include/dynamic_map.h` | `DynamicMap` template class: sub-table vector management, growth, Insert/Find/Contains/Erase/Reserve/InsertOrAssign, size maintenance |
| Multi-sub-table merge kernel | `include/dynamic_map.h` (inline kernel) | `MergeFindSimt` / `MergeContainsSimt`: merges the query results of each sub-table in place on the device side, avoiding host round trips |
| Functional tests | `tests/dynamic_map/*.cpp` | Mirroring the structure of `tests/static_map`, covering all scenarios of construction/destruction/Insert/Erase/Find/Contains/Reserve/InsertOrAssign |
| Performance tests | `tests/performance/dynamic_map/*.cpp` | Registers perf cases with the task-book performance case parameters, and outputs NPU measured latency and compliance coefficients |
| Build integration | `tests/CMakeLists.txt` | Includes `dynamic_map/*.cpp` in the test and performance globs |

### 2.3 Container interface prototype

#### 2.3.1 Interface list and reuse mapping (8 interfaces)

| Task-book interface | DynamicMap method | Reused StaticMap primitive | New host / device logic |
| --- | --- | --- | --- |
| Construction | `DynamicMap(initCap, emptyKey, emptyValue, erasedKey, …, stream)` | StaticMap construction | Creates the first sub-table and initializes `size_` / `totalCapacity_` / `nextCapacity_` |
| Destruction | `~DynamicMap()` | StaticMap destruction (automatic via `unique_ptr`) | Releases the sub-table vector |
| Reserve | `Reserve(n, stream)` | StaticMap construction (creates sub-tables on demand) | Growth algorithm (×2) |
| Insert | `Insert(values, n, stream)` | `StaticMap.Insert` (in-table dedup) | Guarantees the active sub-table margin; `success count = n − failure count`; size maintenance |
| InsertOrAssign | `InsertOrAssign(values, n, stream)` | `StaticMap.InsertOrAssign` | Same as above; only newly inserted keys count toward size |
| Find | `Find(keys, out, n, stream)` | `StaticMap.Find` | Cross-sub-table fan-out + device merge kernel (takes the unique hit) |
| Contains | `Contains(keys, out, n, stream)` | `StaticMap.Contains` | Cross-sub-table fan-out + device merge kernel (bitwise OR) |
| Erase | `Erase(keys, n, stream)` | `StaticMap.Erase` | Deletes across all sub-tables, accumulates the deletion count, and maintains size |

#### 2.3.2 Interface input parameters

The interfaces use a `void* start address + element count (Extent)` instead of first/last iterators, plus an `aclrtStream`. Taking `Insert` as an example:

| Name | Category | dtype | Meaning |
| --- | --- | --- | --- |
| `values` | Input | `void*` | Device start address of the batch of `Pair<Key,Value>` to be inserted |
| `valueNum` | Input | `Extent` | Number of elements to insert |
| `stream` | Input | `aclrtStream` | Execution stream |
| Return value | Output | `SizeType` | Number of elements newly inserted successfully |

#### 2.3.3 Design scope and constraints

| Category | Constraint item | Constraint content |
| --- | --- | --- |
| Function | Interface set | 8 in total: construction/destruction/Insert/Erase/Find/Contains/Reserve/InsertOrAssign |
| Target hardware | Product | Ascend 950PR&950DT products |
| dtype | key / value | `uint16`, `uint32`, `uint64`, `float32` (templated) |
| Size constraint | key / value | Each ≤ 8 bytes (inherited from the StaticMap constraint) |
| Growth | Trigger | Appends a ×2-capacity sub-table when the active sub-table margin is insufficient |
| Constants | Design values | `minInsertSize = 1E4`, `maxLoadFactor = 0.60`, growth factor `2` |
| Sentinels | emptyKey/erasedKey/emptyValue | Do not conflict with the valid key domain; `erasedKey ≠ emptyKey` |

## Detailed Requirement Design

### 3.1 Enablement

This design targets the direct C++ container invocation scenario; it is introduced through the header file `include/dynamic_map.h` and reuses the build and test toolchain of ops-collections.

| Upper-layer invocation | Status |
| --- | --- |
| Direct C++ container invocation (reusing StaticMap device kernels) | Supported |

### 3.2 Overall requirement design

`dynamic_map` does not rehash a single table; instead, it maintains **a set of `StaticMap` sub-tables** (`vector<unique_ptr<StaticMap>>`): when the accumulated insertions reach the occupancy threshold, a new sub-table with ×2 capacity is added, and the "active sub-table" is always the last one; queries/deletions fan out across all sub-tables and then merge. The overall container architecture is as follows:

```mermaid
flowchart LR
    DM["DynamicMap (host)<br/>size_ / totalCapacity_ / nextCapacity_<br/>maxLoadFactor_=0.6<br/>minInsertSize_=1E4"]
    DM --> S0["submap(0)<br/>capacity N"]
    DM --> S1["submap(1)<br/>capacity 2N"]
    DM --> S2["submap(2)<br/>capacity 4N (active)"]
    S0 -. Reuses StaticMap device kernels .-> K["Insert / Find / Contains / Erase<br/>InsertOrAssign / InsertIf"]
    S1 -.-> K
    S2 -.-> K
```

Data structure definition:

```cpp
template <class Key, class T, class Extent, class KeyEqual, class ProbingScheme, class Storage>
class DynamicMap {
  std::vector<std::unique_ptr<StaticMap<Key,T,...>>> submaps_;  // Growing sub-tables
  std::vector<SizeType>                              submapSize_; // Used element count of each sub-table
  SizeType size_;             // Current total element count
  SizeType totalCapacity_;    // Sum of all sub-table capacities (return value of Capacity())
  SizeType nextCapacity_;     // Capacity of the next sub-table (×2 each time)
  SizeType minInsertSize_;    // Sub-table available-margin threshold = 1E4
  float    maxLoadFactor_;    // Maximum load factor = 0.60
  Key emptyKey_; T emptyValue_; Key erasedKey_;
};
```

The "usable capacity" of a sub-table is defined as

`usable(cap) = floor(maxLoadFactor × cap) - minInsertSize`

to reserve probing margin and prevent open-addressing probe chains from degrading under high load.

#### Design highlights: advantages over similar implementations

1. **All computation completes on the NPU**: Insert / InsertOrAssign / Erase of any batch size are handled by kernels, and the host only maintains a few scalars such as the per-sub-table element counts. No CPU hash index or data copy-back is involved, and there is no special path that routes small batches to the CPU, avoiding boundary problems caused by dual-state switching.
2. **Batches are chunked by margin**: when the active sub-table space is insufficient, the old table is filled first with `min(remaining, activeRoom)`, and a new sub-table is created only after it is full. The old sub-table space is fully utilized, the total number of sub-tables is smaller, and queries and deletions traverse fewer sub-tables.
3. **Temporary buffers are resident**: the keys, mask, and temporary output buffers required for cross-sub-table merging and deduplication are allocated at peak size on first use and reused thereafter until destruction; the hot path no longer calls aclrtMalloc/aclrtFree.
4. **Single-sub-table pass-through**: when there is only one non-empty sub-table, the original StaticMap interface is called directly, introducing no extra kernels.
5. **Tombstone deletion**: Erase sets a hit slot to erasedKey rather than the empty key, ensuring probe chains are not broken, and a miss query can end early upon reaching a truly empty slot; the failure count is accumulated in registers, with only one global atomic add per thread, which measured about 268× improvement in large-scale miss scenarios.
6. **Background pre-building of new sub-tables**: when the active sub-table is nearly full, the next sub-table is pre-built on a background stream in advance, so activation only needs to wait on one event, overlapping the table-building and table-clearing costs with the insertion pipeline.

### 3.2.1 Growth and write design (Reserve / Insert)

#### Reserve(n)

`Reserve` guarantees that the total capacity can accommodate `n` elements. The growth strategy accumulates the usable capacity sub-table by sub-table, and appends a ×2-capacity new sub-table when it is insufficient:

```mermaid
flowchart TD
    A["remaining = n; idx = 0"] --> B{"remaining > 0?"}
    B -- No --> Z(["Capacity is sufficient for n elements"])
    B -- Yes --> C{"idx < number of existing sub-tables?"}
    C -- Yes --> D["cap = submaps(idx).Capacity()"]
    C -- No --> E["cap = nextCapacity_; create a new sub-table; nextCapacity_ ×= 2"]
    D --> F["usable = floor(0.6·cap) − minInsertSize"]
    E --> F
    F --> G{"usable ≥ remaining?"}
    G -- Yes --> Z
    G -- No --> H["remaining −= usable; idx++"]
    H --> B
```

#### Insert

`Insert` writes in chunks according to the active sub-table margin (`min(remaining, activeRoom)`); when a chunk is full, the pre-built sub-table is activated; with multiple sub-tables, the old sub-tables' `ContainsAsync` generates a mask, and `InsertIf` writes only the elements whose mask is 0, returning the **number of newly inserted elements**:

```mermaid
flowchart TD
    A["A batch of Pairs (device address + count n)"] --> B["chunk = min(remaining, activeRoom); activate the pre-built sub-table when the margin is exhausted"]
    B --> C{"Active sub-table margin ≥ n?"}
    C -- No --> D["Append a new sub-table with ×2 capacity<br/>and switch the active sub-table to the new table"]
    C -- Yes --> E["Active sub-table.Insert(values, n)"]
    D --> E
    E --> F["Failure count failed = returned by StaticMap.Insert"]
    F --> G["Success count = n − failed<br/>submapSize_(active) += success count<br/>size_ += success count"]
    G --> H(["Return the success count"])
```

`InsertOrAssign` follows the same flow, except that it updates the value via `StaticMap.InsertOrAssign` for existing keys, and only "newly inserted" keys count toward `size_`.

### 3.2.2 Query and merge design (Find / Contains)

Since a key lands in at most one sub-table, `Find`/`Contains` need to query all sub-tables and then merge. With a single sub-table, the `StaticMap` interface is called directly with no extra overhead; with multiple sub-tables, a **device-side merge kernel** completes "write per-sub-table results into temporary buffers → take the unique hit / bitwise OR" in place on the device, eliminating per-sub-table D2H/H2D round trips to the host — the key to meeting the task-book performance requirements at large scale:

```mermaid
flowchart TD
      A["Query key batch (device)"] --> B{"Number of sub-tables == 1?"}
      B -- Yes --> C["submap(0).Find/Contains writes output directly"]
      C --> Z(["Return"])
      B -- No --> D["submap(0).Find/Contains writes output"]
      D --> E["for s = 1 .. S−1"]
      E --> F["submap(s) query writes to the temporary buffer dTmp"]
      F --> G["Device merge kernel (element-wise):<br/>Find: if out(i) is empty, take dTmp(i)<br/>Contains: out(i) is bitwise-ORed with dTmp(i)"]
      G --> E
      E --> Z
```

The device merge kernel is launched in SIMT mode (`<<<aivCoreNum, 0, stream>>>`); each thread processes a range of indices with pure element-wise operations and no probing, so its cost is far lower than the hash query itself. Therefore the total latency of a multi-sub-table query is approximately "number of sub-tables × single-table query".

### 3.2.3 Deletion design (Erase)

A key exists in at most one sub-table, so `Erase` executes `StaticMap.Erase` on every sub-table (device in-place deletion, no host round trip). `StaticMap.Erase` returns the number of keys not deleted (failures), so the actual deletion count of a sub-table `= n − failed`; the counts are accumulated into the total deletion count, and `size_ −= total deletions`:

```mermaid
flowchart TD
    A["Key batch to delete (device)"] --> B["total = 0"]
    B --> C["for s = 0 .. S−1"]
    C --> D["failed = submap(s).Erase(keys, n)"]
    D --> E["del = n − failed (hit deletion count of this table)<br/>submapSize_(s) −= del; total += del"]
    E --> C
    C --> F["size_ −= total"]
    F --> G(["Return total"])
```

### 3.2.4 dtype support

`DynamicMap<Key,T>` is templated, instantiating `uint16`/`uint32`/`uint64`/`float32` key/value combinations; the underlying `StaticMap` is already templated, and its hash (`murmurhash3_32`), comparator (`EqualTo`), and probing strategy (`LinearProbing`) are reused. The device merge kernel performs equality checks by `value` type against the sentinel `emptyValue`; for `float`, bitwise/numeric equality applies equally, so no type-specific specialization is needed.

### 3.2.5 Performance optimization strategies

1. **Single-sub-table fast path**: `Find`/`Contains` directly forward to `StaticMap` when there is only one sub-table, producing no extra copies or merges.
2. **Device-side merging**: multi-sub-table queries are merged in place on the device by `MergeFindSimt`/`MergeContainsSimt`, avoiding per-sub-table D2H/H2D round trips — the key to meeting the task-book performance requirements at the 8e7 scale.
3. **Growth factor 2**: the number of sub-tables is `O(log n)`, keeping the query fan-out under control; the latency of `Find`/`Contains`/`Erase` is proportional to the number of sub-tables.
4. **Writes touch only the active sub-table**: `Insert` performs a single `StaticMap.Insert` on the last sub-table only, in the same order as a single-table insertion, with no multi-table write amplification.
5. **size is maintained on the host**: `size_` / `submapSize_` are counted on the host throughout, so `Size()` queries incur no device overhead at all.
6. **Reuses StaticMap kernels**: hash probing, insertion, and deletion all go through the already-optimized AIV device kernels; DynamicMap introduces no extra probing overhead.

The following three points are atomic-layer optimizations of the **underlying concurrent hash kernels** reused by DynamicMap for Ascend hardware (they determine the throughput ceiling of Insert/InsertOrAssign):

1. **Minimizing single atomics (PackCas)**: when the key and value together fit into a single machine word of ≤8 bytes (for example, a `u16`/`u32` key + a ≤4B value), `(key, value)` is packed into one machine word, and a **single** [`AtomicCasWrap`](../../include/utility/atomic_cas_wrap.h) call completes both "slot ownership arbitration and value write" at once. Every key in an open-addressing hash must have one atomic arbitration on its target slot; this path compresses the atomic operations per key to the theoretical minimum of **1 per key**.
2. **Dependent write for >8-byte values (CasDependentWrite)**: when the key/value exceed 8B (for example, a `u64` value) and cannot be packed into a single atomic word, a "dependent write" of **1 `AtomicCasWrap` call to occupy the key slot + 1 plain store to write the value** is used instead of two consecutive atomic CAS calls (`BackToBackCas`). The Find side uses `WaitForPayload` to wait for the value to land before reading, which both guarantees visibility and keeps the atomic operations per key at 1. This optimization is the key to reducing `I64@160M` from 41.28ms to 39.19ms.
3. **Asynchronous batch insertion (InsertAsync)**: the 8e7-scale workload is split into batches with `BatchSize=800k`; each batch is issued consecutively on the same `stream` via `InsertAsync` **without syncing between batches**, leveraging device pipelining overlap, with a single synchronization after the last batch to collect results, eliminating the bubbles caused by per-batch host round trips.

### 3.2.6 Type-specific special cases and boundary handling

Concurrent hashing requires differentiated handling under different dtypes / boundary inputs. The following are the special cases explicitly covered in the implementation (type-related items are guaranteed by the shared kernels reused by DynamicMap, already built into `third_party/ops-collections`):

| Special case | Handling |
| --- | --- |
| **Narrow key (`uint16`, <4B) InsertOrAssign** | The hardware does not support 16-bit atomic CAS. `if constexpr (sizeof(Key) < 4 && sizeof(Value) ≤ 8)` selects the packed path: `(key,value)` is merged into a ≤8B word for a single PackCas; on `DUPLICATE` (key already exists), the value is rewritten, implementing the assign semantics. |
| **Insert/Find with `>8B` values (`uint64`)** | See CasDependentWrite, point 2 of 3.2.5; after a Find hit, `WaitForPayload` ensures the written value is read, avoiding the intermediate state of "slot occupied but value not yet written". |
| **Deletion and tombstones (erasedKey)** | `Erase` sets a hit slot to `erasedKey` (rather than `emptyKey`), ensuring the open-addressing probe chain is not truncated and the deleted slot can be reused by later insertions; requires `erasedKey ≠ emptyKey` and no conflict with the valid domain. |
| **`n == 0` empty input** | All interfaces return quickly for zero elements (no device kernel launched), `size_` is unchanged, and 0 is returned. |
| **Duplicate keys within/between batches** | Deduplicated by CAS same-slot arbitration within the active sub-table — only one writer occupies a slot for the same key, and the `Insert` return value is the actual net-new count after dedup; `size_` accumulates accordingly and is never double-counted. |
| **Growth triggered mid-insertion** | The synchronous Insert chunks by margin and activates a new sub-table only when a chunk is full; no growth occurs within a chunk. The asynchronous InsertAsync calls `EnsureActiveRoom(n)` before writing, guaranteeing the whole batch lands in the same sub-table. |
| **Cross-sub-table InsertOrAssign reassignment** | Reassigning a key that "already exists in a non-active sub-table" currently writes only to the active sub-table, which would create a duplicate (see §5 known limitations); inserting **brand-new keys** into the growing container (the regular usage) is fully correct. |
| **Hit determination for `float` values** | The merge kernel determines a hit by `value == emptyValue`; for `float`, numeric and bitwise equality are treated the same as for integers, following the same logic without specialization. |

### 3.3 Supported hardware

| Supported chip version | Ticked items |
| --- | --- |
| Ascend 950PR&950DT products | √ |

### 3.4 Operator constraints

1. Supports `uint16`, `uint32`, `uint64`, and `float32` key/value types, with key and value sizes both no larger than 8 bytes.
2. Interfaces express device data with `void* + Extent`, plus an `aclrtStream`.
3. The sentinels `emptyKey` / `erasedKey` / `emptyValue` must not conflict with the valid data domain, and `erasedKey ≠ emptyKey`.
4. Growth constants: `minInsertSize = 1E4`, `maxLoadFactor = 0.60`, growth factor `2`.
5. `Insert` returns the number of newly inserted elements; duplicate keys are guaranteed unique by in-table deduplication of the underlying `StaticMap`.

## Feature Cross-Analysis

| Cross dimension | Design focus | Mitigation strategy |
| --- | --- | --- |
| Scale × sub-table count | Large insertion volumes trigger multiple growths, increasing the sub-table count | Growth factor 2 keeps the sub-table count `O(log n)`, keeping the query fan-out controllable |
| Single vs multiple sub-tables | Query paths differ, with large performance differences | Single sub-table forwards directly; multiple sub-tables use the device merge kernel |
| dtype (including float32) | Value equality checks and sentinel comparison | The merge kernel compares by value type against `emptyValue`; float is handled consistently |
| MatchingRate (Find/Contains/Erase) | Hit rate affects the effective workload | Semantics are independent of the hit rate; the fan-out is constant by sub-table count, and correctness is unaffected |
| Insert duplicate keys | Duplicate keys within/between batches | Deduplicated in-table by StaticMap within the active sub-table; fully correct under the UNIQUE distribution |
| InsertOrAssign on existing keys | Updates the value but does not increase size | Only "newly inserted" keys count toward `size_`; updates do not |
| Reserve and Insert coordination | Insertions after reserving capacity should cause zero further growth | Reserve and EnsureActiveRoom share the same growth algorithm with consistent thresholds |
| Empty container / full load / all duplicates / all unique | Boundary behavior | All combinations of 0/1/many sub-tables and none/all hits are covered by cases |
| size maintenance | Counting consistency across sub-tables | `submapSize_` counts per sub-table + `size_` aggregates, updated synchronously by Insert/Erase/Clear |

## Maintainability and Testability Analysis

### 5.1 Acceptance criteria and verification methods

| Acceptance item | Criterion | Description |
| --- | --- | --- |
| Functional criterion | Correct interface behavior | The 8 interfaces behave correctly on legal inputs |
| Accuracy criterion | Element-wise identical to golden | The host-side `std::unordered_map` serves as golden, comparing Find/Contains/Erase/size |
| Performance criterion | I32/I16 compliance coefficient ≥ 0.7, I64 ≥ 0.5 | With the reference latency of the task-book performance cases as the baseline, outputs the NPU measured latency and compliance coefficient table |
| Generalization criterion | Covers legal generalized inputs | dtype, scale, distribution, MatchingRate, growth triggering |
| Reproducibility | Self-validation report contains logs/screenshots | Test case execution logs, overall pass screenshots, performance data screenshots |

### 5.2 Verification matrix

| Verification item | Typical scenario | Verification method / output |
| --- | --- | --- |
| dtype coverage | `uint16`/`uint32`/`uint64`/`float32` key/value | Crossed templated test cases |
| Interface coverage | Construction/destruction/Insert/Erase/Find/Contains/Reserve/InsertOrAssign | Completed mirroring `tests/static_map` |
| Growth coverage | Small initCap + large insertion volume, forcing multiple sub-tables | Asserts `NumSubmaps() > 1` with correct functionality |
| MatchingRate | Find/Contains/Erase at 0.1 / 0.5 / 1.0 | Validates hits/misses and deletion counts |
| Boundary scenarios | Empty-container query, full load, all duplicates, all unique, single element | Validates returns and size |
| golden comparison | All functional scenarios | Element-wise comparison against `std::unordered_map` |
| Performance scenarios | 80000000 insertions, InitSize 40M/160M, BatchSize 800000 | Outputs the NPU measured latency and compliance coefficient table |

### 5.3 Compatibility analysis

This design implements `DynamicMap` on top of `StaticMap` with pure host orchestration plus a lightweight device merge kernel, without modifying the existing StaticMap interfaces or behavior, and is non-invasive to other containers in the repository. The key/value type and size constraints are inherited from `StaticMap`. dtypes and oversized keys/values outside the task-book scope are rejected at compile time by the underlying `StaticMap`'s `static_assert` and the type system.

### 5.4 Deliverables to enter development/acceptance after review approval

1. `DynamicMap` container code (`include/dynamic_map.h`) + multiple functional test groups (`tests/dynamic_map/`) + performance tests (`tests/performance/dynamic_map/`), submitted to the ops-collections fork.
2. Self-validation report (full functional scenarios + performance compliance data, following the static_set container self-validation report format).
3. README documentation.
