# DynamicMap Container API Documentation and Usage Examples

> DynamicMap is the C++ container class `aclco::DynamicMap` in ops-collections, a concurrent hash table whose capacity grows automatically with insertions.
> This library provides a **C++ class interface**, not an aclnn operator.

## Type Definitions

```cpp
#include "dynamic_map.h"

using Key   = uint32_t;
using Value = uint32_t;
using ProbingScheme = aclco::LinearProbing<aclco::murmurhash3_32<Key>>;
using KeyEqual      = aclco::EqualTo<Key>;

using MyDynamicMap = aclco::DynamicMap<Key, Value, aclco::Extent<std::size_t>,
                                       KeyEqual, ProbingScheme, aclco::Storage<1>>;
```

**Type description:**

| Template parameter | Description |
| --- | --- |
| `Key` | Key type; supports `uint16_t`, `uint32_t`, `uint64_t`, and `float` |
| `Value` | Value type; supports the same types as above |
| `Extent` | Capacity/count type; defaults to `aclco::Extent<std::size_t>` |
| `KeyEqual` | Key comparator; defaults to `aclco::EqualTo<Key>` |
| `ProbingScheme` | Probing strategy; defaults to linear probing `aclco::LinearProbing<aclco::murmurhash3_32<Key>>` |
| `Storage` | Storage strategy (bucket size); defaults to `aclco::Storage<5>` |

---

## Interface Description

### 2.1 Construction / Destruction

**Function signature:**

```cpp
DynamicMap(Extent initialCapacity, Key emptyKey, T emptyValue, Key erasedKey,
           KeyEqual const& pred = {}, ProbingScheme const& ps = {},
           Storage storage = {}, aclrtStream stream = nullptr);
~DynamicMap();   // Automatically releases all sub-tables
```

**Parameter description:**

| Parameter | Type | Input/Output | Description |
| --- | --- | --- | --- |
| initialCapacity | Extent | Input | Initial slot count (initial capacity of the active sub-table; a larger sub-table is appended automatically once it is full) |
| emptyKey | Key | Input | Empty-slot marker key (a reserved value that cannot be inserted as a valid key) |
| emptyValue | T | Input | Empty-slot marker value |
| erasedKey | Key | Input | Delete-tombstone marker key (a reserved value that must differ from emptyKey; required to enable Erase) |
| pred / ps / storage | — | Input | Comparator / probing strategy / storage strategy, all with default values |
| stream | aclrtStream | Input | ACL stream |

**Function description:** Creates a concurrent hash table whose capacity grows automatically with insertions. When the occupancy exceeds `maxLoadFactor` (default 0.60), a new sub-table with doubled capacity is appended automatically.

### 2.2 Insert - Insertion

```cpp
SizeType Insert(void* values, Extent valueNum, aclrtStream stream);                   // Returns the number of successfully inserted elements (kExactDedup)
SizeType Insert(void* values, Extent valueNum, aclrtStream stream, InsertMode mode);  // Specifies the insertion mode
SizeType InsertAsync(void* values, Extent valueNum, aclrtStream stream);              // Asynchronous; returns an optimistic insertion count
```

| Parameter | Type | Input/Output | Description |
| --- | --- | --- | --- |
| values | void* | Input | Pointer to a device-side `Pair<Key,Value>` array |
| valueNum | Extent | Input | Number of insertions; must match the actual size of the array |
| stream | aclrtStream | Input | ACL stream |
| mode | InsertMode | Input | Insertion mode; defaults to `kExactDedup` (see the table below) |
| Return value | SizeType | Output | Number of successfully inserted elements (duplicate keys are not counted again) |

**Function description:** Inserts a batch of key-value pairs; existing keys are not overwritten. The capacity grows automatically when it is insufficient.

**Insertion mode `InsertMode`:**

| Mode | Applicable scenario | Principle |
| --- | --- | --- |
| `kExactDedup` (default) | General insertion: the input may contain duplicate keys, or old keys are re-inserted into a container that has already grown (multiple sub-tables) | After the container grows into multiple sub-tables, a dedup scan is performed block by block over all old sub-tables (extracting keys → Contains hit check → inserting only the missed elements), guaranteeing that "re-inserting an existing key returns 0 and `Size()` is exact". |
| `kAppendUnique` | Large-scale/multi-batch bulk insertions where the caller guarantees that **all keys in this batch and historically are globally unique** (for example, a high-throughput scenario feeding 800k unique keys in batches) | Skips the cross-sub-table dedup scan after growth, and each batch is appended directly to the single active sub-table; uses optimistic counting — `Size()` is accumulated by the batch size first without reading back the actual insertion failure count, and `Size()` only returns the host's optimistic count without synchronization or count correction, thereby eliminating the host↔device synchronization stall per batch. **The count is exact only when the keys are indeed globally unique**; if it is mistakenly used on inputs containing duplicate keys, the duplicate keys are not deduplicated and `Size()` will be overestimated. |

> `InsertAsync` also uses optimistic counting (without reading back the failure count per batch) and is suitable for high-throughput asynchronous insertion of unique keys; `Size()` directly returns the host count and does not read back failure counts or correct the overestimation caused by duplicate inputs when read. For scenarios containing duplicate keys or requiring an immediately exact count, use the default synchronous `Insert` (`kExactDedup`).

### 2.3 InsertOrAssign - Insertion or Assignment

```cpp
SizeType InsertOrAssign(void* values, Extent valueNum, aclrtStream stream);
```

**Function description:** Inserts a key if it does not exist; otherwise updates its value. The parameters are the same as Insert.

### 2.4 Find - Lookup

```cpp
void Find(void* keys, void* outputValues, Extent keyNum, aclrtStream stream);
```

| Parameter | Type | Input/Output | Description |
| --- | --- | --- | --- |
| keys | void* | Input | Device-side array of keys to query |
| outputValues | void* | Output | Device-side value output array; the corresponding value is written on a hit, and emptyValue is written on a miss |
| keyNum | Extent | Input | Number of queries |

### 2.5 Contains - Containment Check

```cpp
void Contains(void* keys, void* outputValues, Extent keyNum, aclrtStream stream);
```

| Parameter | Type | Input/Output | Description |
| --- | --- | --- | --- |
| outputValues | void* | Output | Device-side `uint8` array; 1 if present, otherwise 0 |

### 2.6 Erase - Deletion

```cpp
SizeType Erase(void* keys, Extent keyNum, aclrtStream stream);       // Returns the number of successfully deleted keys
void     EraseAsync(void* keys, Extent keyNum, aclrtStream stream);  // Asynchronous
```

**Function description:** The synchronous `Erase` deletes a batch of keys (tombstone deletion, without breaking the probe chains), reads back the number of successful deletions, and updates the host count. Deleting a non-existent key has no side effects. A valid `erasedKey` must be provided at construction. `EraseAsync` only issues the device deletion and does not update the host count; even if the stream is subsequently synchronized, `Size()` does not automatically reflect that asynchronous deletion. When an exact element count is needed, use the synchronous `Insert` (`kExactDedup`) and `Erase`, avoiding unmixed asynchronous modifications that have not been counted.

### 2.7 Reserve - Capacity Reservation

```cpp
void Reserve(SizeType n, aclrtStream stream);
```

**Function description:** Grows the capacity in advance to accommodate `n` elements, avoiding multiple growths during insertion.

### 2.8 Clear / Capacity Queries

```cpp
void     Clear(aclrtStream stream);   // Clears all elements (capacity unchanged)
SizeType Size() const noexcept;       // Host count, without synchronization/read-back; may be inaccurate after asynchronous modifications
SizeType Capacity() const noexcept;   // Sum of the capacities of all sub-tables
size_t   NumSubmaps() const noexcept; // Current number of sub-tables
```

---

## Data Types and Constraints

- key / value support `uint16` / `uint32` / `uint64` / `float32`, with a single element no larger than 8 bytes.
- `emptyKey` and `erasedKey` are reserved marker values that cannot be inserted as valid keys, and the two must differ.
- Input arrays must be on the device side; `valueNum`/`keyNum` must match the actual array lengths.
- The key value space of `uint16` is only 65536 entries, so the number of elements that can be stored after deduplication is limited by the value range.

---

## Usage Example (device buffers provided by the caller)

Before calling, ACL must be initialized, the device set, and a `stream` created; `dPairs` (`n` `aclco::Pair<Key, Value>` elements) and `dKeys` (`n` `Key` elements) must be allocated and filled on the device, and output buffers allocated for `dValues` (`n` `Value` elements) and `dFlags` (`n` `uint8_t` elements). The following example demonstrates the calling order of the container APIs; a real program should also check the ACL return values, and the caller is responsible for releasing these buffers, destroying the stream, and finalizing ACL.

```cpp
#include "dynamic_map.h"
#include <acl/acl.h>
#include <cstddef>
#include <cstdint>
#include <limits>

using Key = std::uint32_t;
using Value = std::uint32_t;
using DMap = aclco::DynamicMap<Key, Value, aclco::Extent<std::size_t>,
                               aclco::EqualTo<Key>,
                               aclco::LinearProbing<aclco::murmurhash3_32<Key>>,
                               aclco::Storage<1>>;

void RunDynamicMapExample(void* dPairs, void* dKeys, void* dValues, void* dFlags,
                          std::size_t n, aclrtStream stream)
{
    Key emptyKey = std::numeric_limits<Key>::max();
    Value emptyValue = std::numeric_limits<Value>::max();
    Key erasedKey = emptyKey - 1;

    // Construction: initial capacity 40,000,000, with automatic growth
    DMap map(aclco::Extent<std::size_t>(40000000), emptyKey, emptyValue, erasedKey, {}, {}, {}, stream);

    DMap::SizeType inserted = map.Insert(dPairs, aclco::Extent<std::size_t>(n), stream);
    aclrtSynchronizeStream(stream);

    // Find (dKeys → dValues)
    map.Find(dKeys, dValues, aclco::Extent<std::size_t>(n), stream);

    // Contains (dKeys → dFlags)
    map.Contains(dKeys, dFlags, aclco::Extent<std::size_t>(n), stream);

    DMap::SizeType erased = map.Erase(dKeys, aclco::Extent<std::size_t>(n), stream);
    aclrtSynchronizeStream(stream);
    (void)inserted;
    (void)erased;
}
```
