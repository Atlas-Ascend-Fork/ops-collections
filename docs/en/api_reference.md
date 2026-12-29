# ops-collections API Reference and Usage Examples

This document provides detailed API interface descriptions for the ops-collections library, covering construction, insertion, lookup, deletion, clearing, and other operations.

> Note: The `aclco::test::DeviceBuffer` in the examples is a test helper type defined in `tests/common/device_buffer.h`, used only to simplify device memory allocation and copies in the examples; it is not part of the library's public interface. For production code, use public interfaces such as `aclrtMalloc`/`aclrtMemcpy`.

## 1. Type Definitions

### 1.1 StaticMap

```cpp
using Key = uint32_t;
using Value = uint32_t;
constexpr int BucketSize = 5;
using ProbingScheme = aclco::LinearProbing<aclco::murmurhash3_32<Key>>;
using KeyEqual = aclco::EqualTo<Key>;

using MyStaticMap = aclco::StaticMap<Key, Value, aclco::Extent<size_t>, KeyEqual, ProbingScheme>;
```

**Type description:**

- `Key`: Key type; supports `int32_t`, `uint32_t`, and `float`, no larger than 8 bytes
- `Value`: Value type; supports the same types as above, no larger than 8 bytes
- `BucketSize`: Bucket size
- `ProbingScheme`: Probing strategy; defaults to linear probing `aclco::LinearProbing<aclco::murmurhash3_32<Key>>`
- `KeyEqual`: Key comparator; defaults to `aclco::EqualTo<Key>`

### 1.2 StaticSet

```cpp
using SetKey = uint32_t;
constexpr int SetBucketSize = 5;
using SetProbingScheme = aclco::LinearProbing<aclco::murmurhash3_32<SetKey>>;
using SetKeyEqual = aclco::EqualTo<SetKey>;

using MyStaticSet = aclco::StaticSet<SetKey, aclco::Extent<size_t>, SetKeyEqual, SetProbingScheme>;
```

**Type description:**

- `Key`: Key type; supports `int32_t`, `uint32_t`, and `float`, no larger than 8 bytes
- `BucketSize`: Bucket size
- `ProbingScheme`: Probing strategy; defaults to double-hashing probes `aclco::DoubleHashing<aclco::xxhash_32<SetKey>>`
- `KeyEqual`: Key comparator; defaults to `aclco::EqualTo<SetKey>`

## 2. Container Classes

### 2.1 StaticMap

A static hash table container providing efficient key-value pair storage and lookup.

### 2.2 StaticSet

A static hash set container providing efficient key storage and lookup. Unlike StaticMap, StaticSet stores only keys, not values.

## 3. Core Operator APIs

### 3.1 Constructors

**Function signature:**

```cpp
// StaticMap
constexpr StaticMap(Extent capacity,
                    Key emptyKey,
                    T emptyValue,
                    KeyEqual const& pred = {},
                    ProbingScheme const& probingScheme = {},
                    Storage storage = {},
                    aclrtStream stream = nullptr);

// StaticSet
constexpr StaticSet(Extent capacity,
                    Key emptyKey,
                    KeyEqual const& pred = {},
                    ProbingScheme const& probingScheme = {},
                    Storage storage = {},
                    aclrtStream stream = nullptr);
```

**Parameter description:**

**StaticMap:**

| Parameter | Type | Input/Output | Description |
|------|------|------|------|
| capacity | Extent | Input | Capacity of the map |
| emptyKey | Key | Input | Marker value representing an empty key |
| emptyValue | T | Input | Marker value representing an empty value |
| pred | KeyEqual const& | Input | Key comparator; defaults to `KeyEqual()` |
| probingScheme | ProbingScheme const& | Input | Probing strategy; defaults to `ProbingScheme()` |
| storage | Storage | Input | Storage strategy; defaults to `Storage<BucketSize>()` |
| stream | aclrtStream | Input | ACL stream; defaults to `nullptr` |

**StaticSet:**

| Parameter | Type | Input/Output | Description |
|------|------|------|------|
| capacity | Extent | Input | Capacity of the set |
| emptyKey | Key | Input | Marker value representing an empty key |
| pred | KeyEqual const& | Input | Key comparator; defaults to `KeyEqual()` |
| probingScheme | ProbingScheme const& | Input | Probing strategy; defaults to `ProbingScheme()` |
| storage | Storage | Input | Storage strategy; defaults to `Storage<BucketSize>()` |
| stream | aclrtStream | Input | ACL stream; defaults to `nullptr` |

**Function description:**
For a positive requested capacity, linear probing rounds up to the bucket width. Double hashing also rounds the bucket count up to the smallest suitable entry in the built-in prime table. The actual capacity is the bucket count times the bucket width. For example, requesting 20 slots in the default `StaticSet` with bucket width 5 yields 25 slots.

**Usage example:**

```cpp
// Initialize the ACL environment
aclInit(nullptr);
aclrtSetDevice(0);
aclrtStream stream;
aclrtCreateStream(&stream);

// Define the empty key-value pair (the appropriate empty value is selected automatically by type)
Key emptyKey = std::is_signed_v<Key> ? static_cast<Key>(-1) : std::numeric_limits<Key>::max();
Value emptyValue = std::is_signed_v<Value> ? static_cast<Value>(-1) : std::numeric_limits<Value>::max();

// Create a static_map with a capacity of 100000
size_t capacity = 100000;
MyStaticMap map(capacity, emptyKey, emptyValue, KeyEqual(), ProbingScheme(), aclco::Storage<BucketSize>(), stream);

// StaticSet construction
SetKey setEmptyKey = std::is_signed_v<SetKey> ? static_cast<SetKey>(-1) : std::numeric_limits<SetKey>::max();
size_t setCapacity = 100000;
MyStaticSet set(setCapacity, setEmptyKey, SetKeyEqual(), SetProbingScheme(), aclco::Storage<SetBucketSize>(), stream);
```

---

### 3.2 Insert - Insertion

**Function signature:**

```cpp
// StaticMap: insert key-value pairs
SizeType Insert(void *values, Extent valueNum, aclrtStream stream);
void InsertAsync(void *values, Extent valueNum, aclrtStream stream);

// StaticSet: insert keys
SizeType Insert(void *keys, Extent keyNum, aclrtStream stream);
void InsertAsync(void *keys, Extent keyNum, aclrtStream stream);
```

**Parameter description:**

**StaticMap:**

| Parameter | Type | Input/Output | Description |
|------|------|------|------|
| values | void* | Input | Device-side pointer to the key-value pair array |
| valueNum | Extent | Input | Number of items to insert; **must match the actual size of the array the pointer refers to** |
| stream | aclrtStream | Input | ACL stream |

**StaticSet:**

| Parameter | Type | Input/Output | Description |
|------|------|------|------|
| keys | void* | Input | Device-side pointer to the key array |
| keyNum | Extent | Input | Number of items to insert; **must match the actual size of the array the pointer refers to** |
| stream | aclrtStream | Input | ACL stream |

**Return value description:**

- `Insert`: Returns the number of failed insertions
- `InsertAsync`: No return value

**Function description:**

- `Insert`: Synchronous insertion; waits for the operation to complete before returning
- `InsertAsync`: Asynchronous insertion; call `aclrtSynchronizeStream` to wait for completion

**Precautions:**

- The insertion count parameter must match the actual size of the array the pointer refers to; otherwise out-of-bounds access or incomplete data may occur
- It is recommended to use `values.size()` / `keys.size()` as the insertion count parameter to ensure consistency
- The data types in the passed pointers must correspond to those in the container

**Usage example:**

```cpp
// StaticMap: insert key-value pairs
size_t insertCount = 10000;
std::vector<aclco::Pair<Key, Value>> hostPairs(insertCount);
for (size_t i = 0; i < insertCount; ++i) {
    hostPairs[i] = aclco::MakePair<Key, Value>(i, i * 2);
}

// Allocate device memory and copy the data
aclco::test::DeviceBuffer<aclco::Pair<Key, Value>> devicePairs(insertCount);
devicePairs.CopyFromHostAsync(hostPairs.data(), insertCount, stream);

// Synchronous insertion
auto failedCount = map.Insert(static_cast<void*>(devicePairs.Data()),
                              aclco::Extent<size_t>(insertCount), stream);
// Print the number of failed insertions
std::cout << "Insert failed count: " << failedCount << std::endl;

// Asynchronous insertion
map.InsertAsync(static_cast<void*>(devicePairs.Data()),
               aclco::Extent<size_t>(insertCount), stream);
aclrtSynchronizeStream(stream);
```

```cpp
// StaticSet: insert keys
size_t insertCount = 10000;
std::vector<SetKey> hostKeys(insertCount);
for (size_t i = 0; i < insertCount; ++i) {
    hostKeys[i] = static_cast<SetKey>(i);
}

// Allocate device memory and copy the data
aclco::test::DeviceBuffer<SetKey> deviceKeys(insertCount);
deviceKeys.CopyFromHostAsync(hostKeys.data(), insertCount, stream);

// Synchronous insertion
auto failedCount = set.Insert(static_cast<void*>(deviceKeys.Data()),
                              aclco::Extent<size_t>(insertCount), stream);

// Print the number of failed insertions
std::cout << "Insert failed count: " << failedCount << std::endl;

// Asynchronous insertion
set.InsertAsync(static_cast<void*>(deviceKeys.Data()),
               aclco::Extent<size_t>(insertCount), stream);
aclrtSynchronizeStream(stream);
```

---

### 3.3 InsertIf - Conditional Insertion

**Function signature:**

```cpp
// StaticMap: conditionally insert key-value pairs
template <typename StencilT, typename Predicate>
SizeType InsertIf(void *values, StencilT *stencil, Extent valueNum, aclrtStream stream);

template <typename StencilT, typename Predicate>
void InsertIfAsync(void *values, StencilT *stencil, Extent valueNum, aclrtStream stream);

// StaticSet: conditionally insert keys
template <typename StencilT, typename Predicate>
SizeType InsertIf(void *keys, StencilT *stencil, Extent keyNum, aclrtStream stream);

template <typename StencilT, typename Predicate>
void InsertIfAsync(void *keys, StencilT *stencil, Extent keyNum, aclrtStream stream);
```

**Template parameter description:**

| Template parameter | Description |
|------|------|
| StencilT | Element type of the stencil array. The stencil array corresponds one-to-one with the input array; each element serves as the predicate input for the corresponding item, and the functor decides whether to insert based on stencil[i] |
| Predicate | Functor type that must provide an `operator()(StencilT) const` overload returning `bool`; returning `true` means perform the insertion, and returning `false` means skip. The functor must be decorated with the `COLLECTION_HOST_DEVICE` macro so that it is callable on both the host and device sides |

**Parameter description:**

**StaticMap:**

| Parameter | Type | Input/Output | Description |
|------|------|------|------|
| values | void* | Input | Device-side pointer to the key-value pair array |
| stencil | StencilT* | Input | Device-side pointer to the stencil array, corresponding one-to-one with values, used for predicate evaluation |
| valueNum | Extent | Input | Number of items to insert; **must match the actual sizes of the arrays the input and stencil pointers refer to** |
| stream | aclrtStream | Input | ACL stream |

**StaticSet:**

| Parameter | Type | Input/Output | Description |
|------|------|------|------|
| keys | void* | Input | Device-side pointer to the key array |
| stencil | StencilT* | Input | Device-side pointer to the stencil array, corresponding one-to-one with keys, used for predicate evaluation |
| keyNum | Extent | Input | Number of items to insert; **must match the actual sizes of the arrays the input and stencil pointers refer to** |
| stream | aclrtStream | Input | ACL stream |

**Return value description:**

- `InsertIf`: Returns the number of elements that failed insertion (counting only elements where `pred(stencil[i])` is `true` and the insertion failed)
- `InsertIfAsync`: No return value

**Function description:**

- `InsertIf`: Synchronous conditional insertion; waits for the operation to complete before returning
- `InsertIfAsync`: Asynchronous conditional insertion; call `aclrtSynchronizeStream` to wait for completion
- Insertion is attempted only when `pred(stencil[i])` is `true`

**Precautions:**

- The insertion count parameter must match the actual sizes of the arrays the input and stencil pointers refer to; otherwise out-of-bounds access or incomplete data may occur
- It is recommended to use `values.size()` / `keys.size()` as the insertion count parameter to ensure consistency
- The data types in the passed pointers must correspond to those in the container
- The element type in the stencil must match `StencilT`
- The functor must be decorated with the `COLLECTION_HOST_DEVICE` macro so that it is callable on both the host and device sides

**Usage example:**

```cpp
// Define the functor: check whether the stencil value is odd
struct IsOdd {
    COLLECTION_HOST_DEVICE bool operator()(uint32_t val) const noexcept
    {
        return val % 2 != 0;
    }
};

// StaticMap: conditionally insert key-value pairs
size_t insertCount = 10000;
std::vector<aclco::Pair<Key, Value>> hostPairs(insertCount);
for (size_t i = 0; i < insertCount; ++i) {
    hostPairs[i] = aclco::MakePair<Key, Value>(i, i * 2);
}

// Prepare the stencil array, corresponding one-to-one with the key-value pairs
std::vector<uint32_t> hostStencil(insertCount);
for (size_t i = 0; i < insertCount; ++i) {
    hostStencil[i] = static_cast<uint32_t>(i);
}

// Allocate device memory and copy the data
aclco::test::DeviceBuffer<aclco::Pair<Key, Value>> devicePairs(insertCount);
devicePairs.CopyFromHostAsync(hostPairs.data(), insertCount, stream);

aclco::test::DeviceBuffer<uint32_t> deviceStencil(insertCount);
deviceStencil.CopyFromHostAsync(hostStencil.data(), insertCount, stream);

// Synchronous conditional insertion: insert the corresponding key-value pair only when the stencil is odd
auto failedCount = map.InsertIf<uint32_t, IsOdd>(
    static_cast<void*>(devicePairs.Data()), deviceStencil.Data(),
    aclco::Extent<size_t>(insertCount), stream);
std::cout << "InsertIf failed count: " << failedCount << std::endl;

// Asynchronous conditional insertion
map.InsertIfAsync<uint32_t, IsOdd>(
    static_cast<void*>(devicePairs.Data()), deviceStencil.Data(),
    aclco::Extent<size_t>(insertCount), stream);
aclrtSynchronizeStream(stream);
```

```cpp
// StaticSet: conditionally insert keys
size_t insertCount = 10000;
std::vector<SetKey> hostKeys(insertCount);
for (size_t i = 0; i < insertCount; ++i) {
    hostKeys[i] = static_cast<SetKey>(i);
}

// Prepare the stencil array, corresponding one-to-one with the keys
std::vector<uint32_t> hostStencil(insertCount);
for (size_t i = 0; i < insertCount; ++i) {
    hostStencil[i] = static_cast<uint32_t>(i);
}

// Allocate device memory and copy the data
aclco::test::DeviceBuffer<SetKey> deviceKeys(insertCount);
deviceKeys.CopyFromHostAsync(hostKeys.data(), insertCount, stream);

aclco::test::DeviceBuffer<uint32_t> deviceStencil(insertCount);
deviceStencil.CopyFromHostAsync(hostStencil.data(), insertCount, stream);

// Synchronous conditional insertion: insert the corresponding key only when the stencil is odd
auto failedCount = set.InsertIf<uint32_t, IsOdd>(
    static_cast<void*>(deviceKeys.Data()), deviceStencil.Data(),
    aclco::Extent<size_t>(insertCount), stream);
std::cout << "InsertIf failed count: " << failedCount << std::endl;

// Asynchronous conditional insertion
set.InsertIfAsync<uint32_t, IsOdd>(
    static_cast<void*>(deviceKeys.Data()), deviceStencil.Data(),
    aclco::Extent<size_t>(insertCount), stream);
aclrtSynchronizeStream(stream);
```

---

### 3.4 InsertOrAssign - Insertion or Assignment

**Function signature:**

```cpp
// StaticMap: insert or update key-value pairs
SizeType InsertOrAssign(void *values, Extent valueNum, aclrtStream stream);
void InsertOrAssignAsync(void *values, Extent valueNum, aclrtStream stream);
```

**Parameter description:**

**StaticMap:**

| Parameter | Type | Input/Output | Description |
|------|------|------|------|
| values | void* | Input | Device-side pointer to the key-value pair array |
| valueNum | Extent | Input | Number of key-value pairs to insert or update; **must match the actual size of the array values refers to (values.size())** |
| stream | aclrtStream | Input | ACL stream |

> **Note:** This interface applies only to StaticMap; StaticSet does not support this operation (a Set has no value concept, so no "update" semantics are needed — inserting a duplicate key makes Insert itself idempotent)

**Return value description:**

- `InsertOrAssign`: Returns the number of key-value pairs that failed insertion or assignment (including failures caused by the reserved `emptyKey` or a full table)
- `InsertOrAssignAsync`: No return value

**Function description:**

- `InsertOrAssign`: Synchronously inserts or updates key-value pairs in the map, waiting for the operation to complete before returning
- `InsertOrAssignAsync`: Asynchronously inserts or updates key-value pairs in the map; call `aclrtSynchronizeStream` to wait for completion
- If the key already exists, the corresponding value is updated; if the key does not exist, a new key-value pair is inserted
- Difference from `Insert`: `Insert` skips when the key already exists (returning a failure), while `InsertOrAssign` updates the value when the key already exists

**Precautions:**

- The `valueNum` parameter must match the actual size of the array `values` refers to; otherwise out-of-bounds access or incomplete data may occur
- It is recommended to use `values.size()` as the `valueNum` parameter to ensure consistency
- The data types in the passed pointers must correspond to those in the map
- When multiple threads concurrently execute `InsertOrAssign` on the same key, the final written value is nondeterministic, but each key is guaranteed to have exactly one valid value

**Usage example:**

```cpp

// Prepare the initial key-value pair data
size_t insertCount = 10000;
std::vector<aclco::Pair<Key, Value>> hostPairs(insertCount);
for (size_t i = 0; i < insertCount; ++i) {
    hostPairs[i] = aclco::MakePair<Key, Value>(i, i);
}

// Allocate device memory and copy the data
aclco::test::DeviceBuffer<aclco::Pair<Key, Value>> devicePairs(insertCount);
devicePairs.CopyFromHostAsync(hostPairs.data(), insertCount, stream);

// Insert the initial key-value pairs first
auto failedCount = map.Insert(static_cast<void*>(devicePairs.Data()),
                              aclco::Extent<size_t>(insertCount), stream);
std::cout << "Insert failed count: " << failedCount << std::endl;

// Prepare the update data: same keys, new values
std::vector<aclco::Pair<Key, Value>> updatePairs(insertCount);
for (size_t i = 0; i < insertCount; ++i) {
    updatePairs[i] = aclco::MakePair<Key, Value>(i, i * 2);
}

// Allocate device memory and copy the update data
aclco::test::DeviceBuffer<aclco::Pair<Key, Value>> deviceUpdatePairs(insertCount);
deviceUpdatePairs.CopyFromHostAsync(updatePairs.data(), insertCount, stream);

// Synchronous insert-or-assign: updates the value if the key exists, inserts if not
auto updateFailedCount = map.InsertOrAssign(static_cast<void*>(deviceUpdatePairs.Data()),
                                            aclco::Extent<size_t>(insertCount), stream);
std::cout << "InsertOrAssign failed count: " << updateFailedCount << std::endl;

// Asynchronous insert-or-assign
map.InsertOrAssignAsync(static_cast<void*>(deviceUpdatePairs.Data()),
                        aclco::Extent<size_t>(insertCount), stream);
aclrtSynchronizeStream(stream);
```

---

### 3.5 InsertAndFind - Insert and Lookup

**Function signature:**

```cpp
// StaticMap: insert and look up key-value pairs
void InsertAndFind(void *values, void *outputFind, void *outputInsert, Extent valueNum, aclrtStream stream);
void InsertAndFindAsync(void *values, void *outputFind, void *outputInsert, Extent valueNum, aclrtStream stream);

// StaticSet: insert and look up keys
void InsertAndFind(void *keys, void *outputFind, void *outputInsert, Extent keyNum, aclrtStream stream);
void InsertAndFindAsync(void *keys, void *outputFind, void *outputInsert, Extent keyNum, aclrtStream stream);
```

**Parameter description:**

**StaticMap:**

| Parameter | Type | Input/Output | Description |
|------|------|------|------|
| values | void* | Input | Device-side pointer to the key-value pair array |
| outputFind | void* | Output | Device-side pointer to the output lookup-result array, with element type Value. If the key already exists, the existing value is returned; if the key does not exist, the newly inserted value is returned; if the key is the empty key or the capacity is full, the empty value (emptyValue) is returned |
| outputInsert | void* | Output | Device-side pointer to the output insertion-flag array, with element type unsigned char. Non-zero means the insertion succeeded; 0 means the key already exists or the insertion failed |
| valueNum | Extent | Input | Number of key-value pairs to insert and look up; **must match the actual size of the array values refers to (values.size())** |
| stream | aclrtStream | Input | ACL stream |

**StaticSet:**

| Parameter | Type | Input/Output | Description |
|------|------|------|------|
| keys | void* | Input | Device-side pointer to the key array |
| outputFind | void* | Output | Device-side pointer to the output lookup-result array, with element type Key. If the key already exists, the existing key is returned; if the key does not exist, the newly inserted key is returned; if the key is the empty key or the capacity is full, the empty key (emptyKey) is returned |
| outputInsert | void* | Output | Device-side pointer to the output insertion-flag array, with element type unsigned char. Non-zero means the insertion succeeded; 0 means the key already exists or the insertion failed |
| keyNum | Extent | Input | Number of keys to insert and look up; **must match the actual size of the array keys refers to (keys.size())** |
| stream | aclrtStream | Input | ACL stream |

**Return value description:**
No return value; results are output through `outputFind` and `outputInsert`.

**Function description:**

- `InsertAndFind`: Synchronous insert-and-lookup; waits for the operation to complete before returning
- `InsertAndFindAsync`: Asynchronous insert-and-lookup; call `aclrtSynchronizeStream` to wait for completion
- For each key-value pair/key, insertion is attempted first; if the key already exists, the existing value/key is returned with the insertion flag 0; if the insertion succeeds, the newly inserted value/key is returned with a non-zero insertion flag
- If the key is the empty key or the capacity is full, `outputFind` returns the empty value (emptyValue/emptyKey) and `outputInsert` is 0

**Precautions:**

- The `valueNum` / `keyNum` parameters must match the actual size of the input array; otherwise out-of-bounds access or incomplete data may occur
- It is recommended to use `values.size()` / `keys.size()` as the count parameters to ensure consistency
- The data types in the passed pointers must correspond to those in the container
- The element type of `outputFind` is Value for Map and Key for Set, and the element type of `outputInsert` is unsigned char

**Usage example:**

```cpp
// StaticMap: insert and look up key-value pairs
size_t insertCount = 10000;
std::vector<aclco::Pair<Key, Value>> hostPairs(insertCount);
for (size_t i = 0; i < insertCount; ++i) {
    hostPairs[i] = aclco::MakePair<Key, Value>(i, i * 2);
}

// Allocate device memory and copy the data
aclco::test::DeviceBuffer<aclco::Pair<Key, Value>> devicePairs(insertCount);
devicePairs.CopyFromHostAsync(hostPairs.data(), insertCount, stream);

// Allocate the output buffers
aclco::test::DeviceBuffer<Value> deviceOutputFind(insertCount);
aclco::test::DeviceBuffer<unsigned char> deviceOutputInsert(insertCount);

// Synchronous insert-and-lookup
map.InsertAndFind(static_cast<void*>(devicePairs.Data()),
                  static_cast<void*>(deviceOutputFind.Data()),
                  static_cast<void*>(deviceOutputInsert.Data()),
                  aclco::Extent<size_t>(insertCount), stream);

// Copy the results back to the host
std::vector<Value> hostOutputFind(insertCount);
std::vector<unsigned char> hostOutputInsert(insertCount);
deviceOutputFind.CopyToHostAsync(hostOutputFind.data(), insertCount, stream);
deviceOutputInsert.CopyToHostAsync(hostOutputInsert.data(), insertCount, stream);
aclrtSynchronizeStream(stream);

// Print the results
for (size_t i = 0; i < insertCount; ++i) {
    if (hostOutputInsert[i] != 0) {
        std::cout << "Key: " << hostPairs[i].first
                  << " inserted, value: " << hostOutputFind[i] << std::endl;
    } else {
        std::cout << "Key: " << hostPairs[i].first
                  << " already exists, value: " << hostOutputFind[i] << std::endl;
    }
}

// Asynchronous insert-and-lookup
map.InsertAndFindAsync(static_cast<void*>(devicePairs.Data()),
                       static_cast<void*>(deviceOutputFind.Data()),
                       static_cast<void*>(deviceOutputInsert.Data()),
                       aclco::Extent<size_t>(insertCount), stream);
aclrtSynchronizeStream(stream);
```

```cpp
// StaticSet: insert and look up keys
size_t insertCount = 10000;
std::vector<SetKey> hostKeys(insertCount);
for (size_t i = 0; i < insertCount; ++i) {
    hostKeys[i] = static_cast<SetKey>(i);
}

// Allocate device memory and copy the data
aclco::test::DeviceBuffer<SetKey> deviceKeys(insertCount);
deviceKeys.CopyFromHostAsync(hostKeys.data(), insertCount, stream);

// Allocate the output buffers
aclco::test::DeviceBuffer<SetKey> deviceOutputFind(insertCount);
aclco::test::DeviceBuffer<unsigned char> deviceOutputInsert(insertCount);

// Synchronous insert-and-lookup
set.InsertAndFind(static_cast<void*>(deviceKeys.Data()),
                  static_cast<void*>(deviceOutputFind.Data()),
                  static_cast<void*>(deviceOutputInsert.Data()),
                  aclco::Extent<size_t>(insertCount), stream);

// Copy the results back to the host
std::vector<SetKey> hostOutputFind(insertCount);
std::vector<unsigned char> hostOutputInsert(insertCount);
deviceOutputFind.CopyToHostAsync(hostOutputFind.data(), insertCount, stream);
deviceOutputInsert.CopyToHostAsync(hostOutputInsert.data(), insertCount, stream);
aclrtSynchronizeStream(stream);

// Print the results
for (size_t i = 0; i < insertCount; ++i) {
    if (hostOutputInsert[i] != 0) {
        std::cout << "Key: " << hostKeys[i]
                  << " inserted" << std::endl;
    } else {
        std::cout << "Key: " << hostKeys[i]
                  << " already exists" << std::endl;
    }
}

// Asynchronous insert-and-lookup
set.InsertAndFindAsync(static_cast<void*>(deviceKeys.Data()),
                       static_cast<void*>(deviceOutputFind.Data()),
                       static_cast<void*>(deviceOutputInsert.Data()),
                       aclco::Extent<size_t>(insertCount), stream);
aclrtSynchronizeStream(stream);
```

---

### 3.6 Find - Lookup

**Function signature:**

```cpp
// StaticMap: look up the value of a key
void Find(void *keys, void *outputValues, Extent keyNum, aclrtStream stream);
void FindAsync(void *keys, void *outputValues, Extent keyNum, aclrtStream stream);

// StaticSet: look up keys
void Find(void *keys, void *outputValues, Extent keyNum, aclrtStream stream);
void FindAsync(void *keys, void *outputValues, Extent keyNum, aclrtStream stream);
```

**Parameter description:**

**StaticMap:**

| Parameter | Type | Input/Output | Description |
|------|------|------|------|
| keys | void* | Input | Device-side pointer to the key array |
| outputValues | void* | Output | Device-side pointer to the output value array |
| keyNum | Extent | Input | Number of keys to look up; **must match the actual size of the array keys refers to (keys.size())** |
| stream | aclrtStream | Input | ACL stream |

**StaticSet:**

| Parameter | Type | Input/Output | Description |
|------|------|------|------|
| keys | void* | Input | Device-side pointer to the key array |
| outputValues | void* | Output | Device-side pointer to the output key array |
| keyNum | Extent | Input | Number of keys to look up; **must match the actual size of the array keys refers to (keys.size())** |
| stream | aclrtStream | Input | ACL stream |

**Return value description:**
No return value; the lookup results are output through `outputValues`.

**Function description:**

- `Find`: Synchronous lookup; waits for the operation to complete before returning
- `FindAsync`: Asynchronous lookup; call `aclrtSynchronizeStream` to wait for completion
- If the key does not exist, the empty value (emptyValue) is returned

**Precautions:**

- The `keyNum` parameter must match the actual size of the array `keys` refers to; otherwise out-of-bounds access or incomplete data may occur
- It is recommended to use `keys.size()` as the `keyNum` parameter to ensure consistency
- The data types in the passed pointers must correspond to those in the container

**Usage example:**

```cpp
// StaticMap: look up the value of a key
size_t findCount = 1000;
std::vector<Key> hostKeys(findCount);
for (size_t i = 0; i < findCount; ++i) {
    hostKeys[i] = i * 10;
}

// Allocate device memory and copy the key data
aclco::test::DeviceBuffer<Key> deviceKeys(findCount);
deviceKeys.CopyFromHostAsync(hostKeys.data(), findCount, stream);

// Allocate the output buffer
aclco::test::DeviceBuffer<Value> deviceValues(findCount);

// Synchronous lookup
map.Find(static_cast<void*>(deviceKeys.Data()),
         static_cast<void*>(deviceValues.Data()),
         aclco::Extent<size_t>(findCount), stream);

// Copy the results back to the host
std::vector<Value> hostValues(findCount);
deviceValues.CopyToHostAsync(hostValues.data(), findCount, stream);
aclrtSynchronizeStream(stream);

// Print the lookup results
for (size_t i = 0; i < findCount; ++i) {
    if (hostValues[i] != emptyValue) {
        std::cout << "Key: " << hostKeys[i] << ", Value: " << hostValues[i] << std::endl;
    } else {
        std::cout << "Key: " << hostKeys[i] << " not found" << std::endl;
    }
}

// Asynchronous lookup
map.FindAsync(static_cast<void*>(deviceKeys.Data()),
             static_cast<void*>(deviceValues.Data()),
             aclco::Extent<size_t>(findCount), stream);
aclrtSynchronizeStream(stream);
```

```cpp
// StaticSet: look up keys
size_t findCount = 1000;
std::vector<SetKey> hostKeys(findCount);
for (size_t i = 0; i < findCount; ++i) {
    hostKeys[i] = i * 10;
}

// Allocate device memory and copy the key data
aclco::test::DeviceBuffer<SetKey> deviceKeys(findCount);
deviceKeys.CopyFromHostAsync(hostKeys.data(), findCount, stream);

// Allocate the output buffer
aclco::test::DeviceBuffer<SetKey> deviceOutputKeys(findCount);

// Synchronous lookup
set.Find(static_cast<void*>(deviceKeys.Data()),
         static_cast<void*>(deviceOutputKeys.Data()),
         aclco::Extent<size_t>(findCount), stream);

// Asynchronous lookup
set.FindAsync(static_cast<void*>(deviceKeys.Data()),
             static_cast<void*>(deviceOutputKeys.Data()),
             aclco::Extent<size_t>(findCount), stream);
aclrtSynchronizeStream(stream);
```

---

### 3.7 FindIf - Conditional Lookup

**Function signature:**

```cpp
// StaticMap: conditionally look up the value of a key
template <typename StencilT, typename Predicate>
void FindIf(void *keys, StencilT *stencil, void *outputValues, Extent keyNum, aclrtStream stream);

template <typename StencilT, typename Predicate>
void FindIfAsync(void *keys, StencilT *stencil, void *outputValues, Extent keyNum, aclrtStream stream);

// StaticSet: conditionally look up keys
template <typename StencilT, typename Predicate>
void FindIf(void *keys, StencilT *stencil, void *outputValues, Extent keyNum, aclrtStream stream);

template <typename StencilT, typename Predicate>
void FindIfAsync(void *keys, StencilT *stencil, void *outputValues, Extent keyNum, aclrtStream stream);
```

**Template parameter description:**

| Template parameter | Description |
|------|------|
| StencilT | Element type of the stencil array. The stencil array corresponds one-to-one with the keys array; each element serves as the predicate input for the corresponding key, and the functor decides whether to look up keys[i] based on stencil[i] |
| Predicate | Functor type that must provide an `operator()(StencilT) const` overload returning `bool`; returning `true` means perform the lookup, and returning `false` means skip. The functor must be decorated with the `COLLECTION_HOST_DEVICE` macro so that it is callable on both the host and device sides |

**Parameter description:**

**StaticMap:**

| Parameter | Type | Input/Output | Description |
|------|------|------|------|
| keys | void* | Input | Device-side pointer to the key array |
| stencil | StencilT* | Input | Device-side pointer to the stencil array, corresponding one-to-one with keys, used for predicate evaluation |
| outputValues | void* | Output | Device-side pointer to the output value array |
| keyNum | Extent | Input | Number of keys to look up; **must match the actual sizes of the arrays keys and stencil refer to** |
| stream | aclrtStream | Input | ACL stream |

**StaticSet:**

| Parameter | Type | Input/Output | Description |
|------|------|------|------|
| keys | void* | Input | Device-side pointer to the key array |
| stencil | StencilT* | Input | Device-side pointer to the stencil array, corresponding one-to-one with keys, used for predicate evaluation |
| outputValues | void* | Output | Device-side pointer to the output key array |
| keyNum | Extent | Input | Number of keys to look up; **must match the actual sizes of the arrays keys and stencil refer to** |
| stream | aclrtStream | Input | ACL stream |

**Return value description:**
No return value; the lookup results are output through `outputValues`.

**Function description:**

- `FindIf`: Synchronous conditional lookup; waits for the operation to complete before returning
- `FindIfAsync`: Asynchronous conditional lookup; call `aclrtSynchronizeStream` to wait for completion
- `keys[i]` is looked up only when `pred(stencil[i])` is `true`
- When `pred(stencil[i])` is `false`, `outputValues[i]` is written with the empty value (emptyValue)
- If the key does not exist, the empty value (emptyValue) is returned

**Precautions:**
- The `keyNum` parameter must match the actual sizes of the arrays `keys` and `stencil` refer to; otherwise out-of-bounds access or incomplete data may occur
- It is recommended to use `keys.size()` as the `keyNum` parameter to ensure consistency
- The data types in the passed pointers must correspond to those in the container
- The element type in the stencil must match `StencilT`
- The functor must be decorated with the `COLLECTION_HOST_DEVICE` macro so that it is callable on both the host and device sides

**Usage example:**

```cpp
// Define the functor: check whether the stencil value is odd
struct IsOdd {
    COLLECTION_HOST_DEVICE bool operator()(uint32_t val) const noexcept
    {
        return val % 2 != 0;
    }
};

// StaticMap: conditionally look up the value of a key
size_t findCount = 10000;
std::vector<Key> hostKeys(findCount);
for (size_t i = 0; i < findCount; ++i) {
    hostKeys[i] = i * 10;
}

// Prepare the stencil array, corresponding one-to-one with the keys
std::vector<uint32_t> hostStencil(findCount);
for (size_t i = 0; i < findCount; ++i) {
    hostStencil[i] = static_cast<uint32_t>(i);
}

// Allocate device memory and copy the data
aclco::test::DeviceBuffer<Key> deviceKeys(findCount);
deviceKeys.CopyFromHostAsync(hostKeys.data(), findCount, stream);

aclco::test::DeviceBuffer<uint32_t> deviceStencil(findCount);
deviceStencil.CopyFromHostAsync(hostStencil.data(), findCount, stream);

// Allocate the output buffer
aclco::test::DeviceBuffer<Value> deviceValues(findCount);

// Synchronous conditional lookup: look up the corresponding key only when the stencil is odd
map.FindIf<uint32_t, IsOdd>(
    static_cast<void*>(deviceKeys.Data()), deviceStencil.Data(),
    static_cast<void*>(deviceValues.Data()),
    aclco::Extent<size_t>(findCount), stream);

// Asynchronous conditional lookup
map.FindIfAsync<uint32_t, IsOdd>(
    static_cast<void*>(deviceKeys.Data()), deviceStencil.Data(),
    static_cast<void*>(deviceValues.Data()),
    aclco::Extent<size_t>(findCount), stream);
aclrtSynchronizeStream(stream);
```

```cpp
// StaticSet: conditionally look up keys
size_t findCount = 10000;
std::vector<SetKey> hostKeys(findCount);
for (size_t i = 0; i < findCount; ++i) {
    hostKeys[i] = i * 10;
}

// Prepare the stencil array, corresponding one-to-one with the keys
std::vector<uint32_t> hostStencil(findCount);
for (size_t i = 0; i < findCount; ++i) {
    hostStencil[i] = static_cast<uint32_t>(i);
}

// Allocate device memory and copy the data
aclco::test::DeviceBuffer<SetKey> deviceKeys(findCount);
deviceKeys.CopyFromHostAsync(hostKeys.data(), findCount, stream);

aclco::test::DeviceBuffer<uint32_t> deviceStencil(findCount);
deviceStencil.CopyFromHostAsync(hostStencil.data(), findCount, stream);

// Allocate the output buffer
aclco::test::DeviceBuffer<SetKey> deviceOutputKeys(findCount);

// Synchronous conditional lookup: look up the corresponding key only when the stencil is odd
set.FindIf<uint32_t, IsOdd>(
    static_cast<void*>(deviceKeys.Data()), deviceStencil.Data(),
    static_cast<void*>(deviceOutputKeys.Data()),
    aclco::Extent<size_t>(findCount), stream);

// Asynchronous conditional lookup
set.FindIfAsync<uint32_t, IsOdd>(
    static_cast<void*>(deviceKeys.Data()), deviceStencil.Data(),
    static_cast<void*>(deviceOutputKeys.Data()),
    aclco::Extent<size_t>(findCount), stream);
aclrtSynchronizeStream(stream);
```

---

### 3.8 Contains - Containment Check

**Function signature:**

```cpp
// StaticMap / StaticSet: check whether keys exist
void Contains(void *keys, void *outputValues, Extent keyNum, aclrtStream stream);
void ContainsAsync(void *keys, void *outputValues, Extent keyNum, aclrtStream stream);
```

**Parameter description:**

**StaticMap:**

| Parameter | Type | Input/Output | Description |
|------|------|------|------|
| keys | void* | Input | Device-side pointer to the key array |
| outputValues | void* | Output | Device-side pointer to the output value array (bool type) |
| keyNum | Extent | Input | Number of keys to look up; **must match the actual size of the array keys refers to (keys.size())** |
| stream | aclrtStream | Input | ACL stream |

**StaticSet:**

| Parameter | Type | Input/Output | Description |
|------|------|------|------|
| keys | void* | Input | Device-side pointer to the key array |
| outputValues | void* | Output | Device-side pointer to the output value array (bool type) |
| keyNum | Extent | Input | Number of keys to look up; **must match the actual size of the array keys refers to (keys.size())** |
| stream | aclrtStream | Input | ACL stream |

**Return value description:**
No return value; the check results are output through `outputValues` (bool type).

**Function description:**

- `Contains`: Synchronously checks whether keys exist; waits for the operation to complete before returning
- `ContainsAsync`: Asynchronously checks whether keys exist; call `aclrtSynchronizeStream` to wait for completion
- An output value of `true` means the key exists, and `false` means the key does not exist

**Precautions:**

- The `keyNum` parameter must match the actual size of the array `keys` refers to; otherwise out-of-bounds access or incomplete data may occur
- It is recommended to use `keys.size()` as the `keyNum` parameter to ensure consistency
- The data types in the passed pointers must correspond to those in the container

**Usage example:**

```cpp
// StaticMap / StaticSet share the same usage
size_t checkCount = 1000;
std::vector<Key> hostKeys(checkCount);
for (size_t i = 0; i < checkCount; ++i) {
    hostKeys[i] = i * 10;
}

// Allocate device memory and copy the key data
aclco::test::DeviceBuffer<Key> deviceKeys(checkCount);
deviceKeys.CopyFromHostAsync(hostKeys.data(), checkCount, stream);

// Allocate the output buffer (bool type)
aclco::test::DeviceBuffer<bool> deviceResults(checkCount);

// Synchronous containment check
map.Contains(static_cast<void*>(deviceKeys.Data()),
            static_cast<void*>(deviceResults.Data()),
            aclco::Extent<size_t>(checkCount), stream);

// Copy the results back to the host
std::unique_ptr<bool[]> hostResults = std::make_unique<bool[]>(checkCount);
deviceResults.CopyToHostAsync(hostResults.get(), checkCount, stream);
aclrtSynchronizeStream(stream);

// Print the check results
for (size_t i = 0; i < checkCount; ++i) {
    std::cout << "Key: " << hostKeys[i]
              << ", Exists: " << (hostResults[i] ? "Yes" : "No") << std::endl;
}

// Asynchronous containment check
map.ContainsAsync(static_cast<void*>(deviceKeys.Data()),
                 static_cast<void*>(deviceResults.Data()),
                 aclco::Extent<size_t>(checkCount), stream);
aclrtSynchronizeStream(stream);
```

---

### 3.9 ContainsIf - Conditional Containment Check

**Function signature:**

```cpp
// StaticMap / StaticSet: conditionally check whether keys exist
template <typename StencilT, typename Predicate>
void ContainsIf(void *keys, StencilT *stencil, void *outputValues, Extent keyNum, aclrtStream stream);

template <typename StencilT, typename Predicate>
void ContainsIfAsync(void *keys, StencilT *stencil, void *outputValues, Extent keyNum, aclrtStream stream);
```

**Template parameter description:**

| Template parameter | Description |
|------|------|
| StencilT | Element type of the stencil array. The stencil array corresponds one-to-one with the keys array; each element serves as the predicate input for the corresponding key, and the functor decides whether to check keys[i] based on stencil[i] |
| Predicate | Functor type that must provide an `operator()(StencilT) const` overload returning `bool`; returning `true` means perform the check, and returning `false` means skip. The functor must be decorated with the `COLLECTION_HOST_DEVICE` macro so that it is callable on both the host and device sides |

**Parameter description:**

**StaticMap:**

| Parameter | Type | Input/Output | Description |
|------|------|------|------|
| keys | void* | Input | Device-side pointer to the key array |
| stencil | StencilT* | Input | Device-side pointer to the stencil array, corresponding one-to-one with keys, used for predicate evaluation |
| outputValues | void* | Output | Device-side pointer to the output value array (bool type) |
| keyNum | Extent | Input | Number of keys to look up; **must match the actual sizes of the arrays keys and stencil refer to** |
| stream | aclrtStream | Input | ACL stream |

**StaticSet:**

| Parameter | Type | Input/Output | Description |
|------|------|------|------|
| keys | void* | Input | Device-side pointer to the key array |
| stencil | StencilT* | Input | Device-side pointer to the stencil array, corresponding one-to-one with keys, used for predicate evaluation |
| outputValues | void* | Output | Device-side pointer to the output value array (bool type) |
| keyNum | Extent | Input | Number of keys to look up; **must match the actual sizes of the arrays keys and stencil refer to** |
| stream | aclrtStream | Input | ACL stream |

**Return value description:**
No return value; the check results are output through `outputValues` (bool type).

**Function description:**

- `ContainsIf`: Synchronous conditional containment check; waits for the operation to complete before returning
- `ContainsIfAsync`: Asynchronous conditional containment check; call `aclrtSynchronizeStream` to wait for completion
- `keys[i]` is checked only when `pred(stencil[i])` is `true`
- When `pred(stencil[i])` is `false`, `outputValues[i]` is written with `false`
- An output value of `true` means the key exists, and `false` means the key does not exist or the predicate is false

**Precautions:**

- The `keyNum` parameter must match the actual sizes of the arrays `keys` and `stencil` refer to; otherwise out-of-bounds access or incomplete data may occur
- It is recommended to use `keys.size()` as the `keyNum` parameter to ensure consistency
- The data types in the passed pointers must correspond to those in the container
- The element type in the stencil must match `StencilT`
- The functor must be decorated with the `COLLECTION_HOST_DEVICE` macro so that it is callable on both the host and device sides

**Usage example:**

```cpp
// StaticMap / StaticSet share the same usage
// Define the functor: check whether the stencil value is odd
struct IsOdd {
    COLLECTION_HOST_DEVICE bool operator()(uint32_t val) const noexcept
    {
        return val % 2 != 0;
    }
};

// Prepare the keys to check
size_t checkCount = 10000;
std::vector<Key> hostKeys(checkCount);
for (size_t i = 0; i < checkCount; ++i) {
    hostKeys[i] = i * 10;
}

// Prepare the stencil array, corresponding one-to-one with the keys
std::vector<uint32_t> hostStencil(checkCount);
for (size_t i = 0; i < checkCount; ++i) {
    hostStencil[i] = static_cast<uint32_t>(i);
}

// Allocate device memory and copy the data
aclco::test::DeviceBuffer<Key> deviceKeys(checkCount);
deviceKeys.CopyFromHostAsync(hostKeys.data(), checkCount, stream);

aclco::test::DeviceBuffer<uint32_t> deviceStencil(checkCount);
deviceStencil.CopyFromHostAsync(hostStencil.data(), checkCount, stream);

// Allocate the output buffer (bool type)
aclco::test::DeviceBuffer<bool> deviceResults(checkCount);

// Synchronous conditional check: check the corresponding key only when the stencil is odd
map.ContainsIf<uint32_t, IsOdd>(
    static_cast<void*>(deviceKeys.Data()), deviceStencil.Data(),
    static_cast<void*>(deviceResults.Data()),
    aclco::Extent<size_t>(checkCount), stream);

// Asynchronous conditional check
map.ContainsIfAsync<uint32_t, IsOdd>(
    static_cast<void*>(deviceKeys.Data()), deviceStencil.Data(),
    static_cast<void*>(deviceResults.Data()),
    aclco::Extent<size_t>(checkCount), stream);
aclrtSynchronizeStream(stream);
```

---

### 3.10 Erase - Deletion

**Function signature:**

```cpp
// StaticMap / StaticSet: delete keys
SizeType Erase(void *keys, Extent keyNum, aclrtStream stream);
void EraseAsync(void *keys, Extent keyNum, aclrtStream stream);
```

**Parameter description:**

**StaticMap:**

| Parameter | Type | Input/Output | Description |
|------|------|------|------|
| keys | void* | Input | Device-side pointer to the key array |
| keyNum | Extent | Input | Number of keys to delete; **must match the actual size of the array keys refers to (keys.size())** |
| stream | aclrtStream | Input | ACL stream |

**StaticSet:**

| Parameter | Type | Input/Output | Description |
|------|------|------|------|
| keys | void* | Input | Device-side pointer to the key array |
| keyNum | Extent | Input | Number of keys to delete; **must match the actual size of the array keys refers to (keys.size())** |
| stream | aclrtStream | Input | ACL stream |

**Return value description:**

- `Erase`: Returns the number of keys that failed deletion
- `EraseAsync`: No return value

**Function description:**

- `Erase`: Synchronous deletion; waits for the operation to complete before returning
- `EraseAsync`: Asynchronous deletion; call `aclrtSynchronizeStream` to wait for completion

**Precautions:**

- The `keyNum` parameter must match the actual size of the array `keys` refers to; otherwise out-of-bounds access or incomplete data may occur
- It is recommended to use `keys.size()` as the `keyNum` parameter to ensure consistency
- The data types in the passed pointers must correspond to those in the container

**Usage example:**

```cpp
// StaticMap / StaticSet share the same usage
// Prepare the keys to delete
size_t eraseCount = 500;
std::vector<Key> hostKeys(eraseCount);
for (size_t i = 0; i < eraseCount; ++i) {
    hostKeys[i] = i * 20;
}

// Allocate device memory and copy the key data
aclco::test::DeviceBuffer<Key> deviceKeys(eraseCount);
deviceKeys.CopyFromHostAsync(hostKeys.data(), eraseCount, stream);

// Synchronous deletion
auto failedCount = map.Erase(static_cast<void*>(deviceKeys.Data()),
                              aclco::Extent<size_t>(eraseCount), stream);

// Print the number of failed deletions
std::cout << "Erase failed count: " << failedCount << std::endl;

// Asynchronous deletion
map.EraseAsync(static_cast<void*>(deviceKeys.Data()),
               aclco::Extent<size_t>(eraseCount), stream);
aclrtSynchronizeStream(stream);
```

---

### 3.11 ForEach - Iterate Over Matching Slots and Execute a Callback

**Function signature:**

```cpp
template <typename CallbackOp>
void ForEach(void *keys, Extent keyNum, void *callbackArgs, aclrtStream stream);

template <typename CallbackOp>
void ForEachAsync(void *keys, Extent keyNum, void *callbackArgs, aclrtStream stream);
```

**Template parameter description:**

| Template parameter | Description |
|------|------|
| CallbackOp | Functor type with the following requirements: ① **Map** provides a `COLLECTION_SIMT_DEVICE void operator()(Pair<Key, T>) const` overload, and **Set** provides a `COLLECTION_SIMT_DEVICE void operator()(Key) const` overload, receiving the matched slot as a parameter; ② provides a `COLLECTION_SIMT_DEVICE` constructor that accepts a `__gm__ uint8_t*` argument, receiving the callbackArgs pointer and `reinterpret_cast`-ing it internally to the actual type; ③ operator() may use device-side atomic operations such as `asc_atomic_add` to access the device memory pointed to by callbackArgs |

**Parameter description:**

| Parameter | Type | Input/Output | Description |
|------|------|------|------|
| keys | void* | Input | Device-side pointer to the key array |
| keyNum | Extent | Input | Number of keys to iterate; **must match the actual size of the array keys refers to** |
| callbackArgs | void* | Input | Device-side pointer to user-defined data, passed into the kernel type-erased as `void*` and `reinterpret_cast`-ed to the actual type by the CallbackOp constructor |
| stream | aclrtStream | Input | ACL stream |

**Return value description:**
No return value; callback results are output through the device memory pointed to by callbackArgs.

**Function description:**
- `ForEach`: Synchronously iterates over the slots in the hash table matching the specified keys, executing the callback function for each matched slot, and waits for the operation to complete before returning
- `ForEachAsync`: Asynchronously iterates over the slots in the hash table matching the specified keys, executing the callback function for each matched slot; call `aclrtSynchronizeStream` to wait for completion
- For each key, the matching slot is located along the probe sequence, and `callback(slot)` is invoked on a match; probing stops when an empty slot is encountered
- Rationale for the callbackArgs design: the SIMT programming model of the Ascend NPU does not support passing function pointers or capturing lambdas to the device side, so **a template functor + callbackArgs pointer** is used to pass device-side state

**Precautions:**

- The `keyNum` parameter must match the actual size of the array `keys` refers to; otherwise out-of-bounds access or incomplete data may occur
- The data types in the passed pointers must correspond to those in the container
- The callback function must not modify the state of the hash table; otherwise undefined behavior may result
- The device memory pointed to by callbackArgs must be properly initialized before the call (for example, zeroing a counter with `MemsetZero`)
- The operator() of CallbackOp is called only on the device side and must not be decorated with `COLLECTION_HOST_DEVICE` (otherwise the device-only functions it calls, such as `AtomicAdd`, would fail to compile on the host)
- The constructor of CallbackOp needs the `COLLECTION_SIMT_DEVICE` decoration, because the functor is constructed inside the kernel and executed only on the device side

**Usage example:**

```cpp
// StaticMap: define the callback functor, counting slots with even keys and value 1
template <typename Key, typename Value>
struct CountEvenKeyWithValueOne {
    __gm__ uint32_t *counter;

    CountEvenKeyWithValueOne() : counter{nullptr} {}
    COLLECTION_SIMT_DEVICE CountEvenKeyWithValueOne(__gm__ uint8_t *state)
        : counter{reinterpret_cast<__gm__ uint32_t*>(state)} {}

    COLLECTION_SIMT_DEVICE void operator()(aclco::Pair<Key, Value> slot) const noexcept
    {
        if (slot.first % 2 == 0 && slot.second == 1) {
            asc_atomic_add(counter, 1u);
        }
    }
};

// Prepare the probe keys
size_t keyCount = 1000;
std::vector<Key> hostKeys(keyCount);
for (size_t i = 0; i < keyCount; ++i) {
    hostKeys[i] = static_cast<Key>(i);
}

// Allocate device memory and copy the key data
aclco::test::DeviceBuffer<Key> deviceKeys(keyCount);
deviceKeys.CopyFromHostAsync(hostKeys.data(), keyCount, stream);

// Allocate and initialize the callback arguments (the counter)
aclco::test::DeviceBuffer<uint32_t> deviceCounter(1);
deviceCounter.MemsetZero(stream);

// Synchronous iteration
map.ForEach<CountEvenKeyWithValueOne<Key, Value>>(
    static_cast<void*>(deviceKeys.Data()),
    aclco::Extent<size_t>(keyCount),
    static_cast<void*>(deviceCounter.Data()),
    stream);

// Read the result
auto result = deviceCounter.CopyToHost(stream);
std::cout << "Even keys with value 1 count: " << result[0] << std::endl;

// Asynchronous iteration
map.ForEachAsync<CountEvenKeyWithValueOne<Key, Value>>(
    static_cast<void*>(deviceKeys.Data()),
    aclco::Extent<size_t>(keyCount),
    static_cast<void*>(deviceCounter.Data()),
    stream);
aclrtSynchronizeStream(stream);
```

```cpp
// StaticSet: define the callback functor, counting slots with even keys
template <typename Key>
struct CountEvenKey {
    __gm__ uint32_t *counter;

    CountEvenKey() : counter{nullptr} {}
    COLLECTION_SIMT_DEVICE CountEvenKey(__gm__ uint8_t *state)
        : counter{reinterpret_cast<__gm__ uint32_t*>(state)} {}

    COLLECTION_SIMT_DEVICE void operator()(Key key) const noexcept
    {
        if (key % 2 == 0) {
            asc_atomic_add(counter, 1u);
        }
    }
};

// Prepare the probe keys
size_t keyCount = 1000;
std::vector<SetKey> hostKeys(keyCount);
for (size_t i = 0; i < keyCount; ++i) {
    hostKeys[i] = static_cast<SetKey>(i);
}

// Allocate device memory and copy the key data
aclco::test::DeviceBuffer<SetKey> deviceKeys(keyCount);
deviceKeys.CopyFromHostAsync(hostKeys.data(), keyCount, stream);

// Allocate and initialize the callback arguments (the counter)
aclco::test::DeviceBuffer<uint32_t> deviceCounter(1);
deviceCounter.MemsetZero(stream);

// Synchronous iteration
set.ForEach<CountEvenKey<SetKey>>(
    static_cast<void*>(deviceKeys.Data()),
    aclco::Extent<size_t>(keyCount),
    static_cast<void*>(deviceCounter.Data()),
    stream);

// Read the result
auto result = deviceCounter.CopyToHost(stream);
std::cout << "Even key count: " << result[0] << std::endl;

// Asynchronous iteration
set.ForEachAsync<CountEvenKey<SetKey>>(
    static_cast<void*>(deviceKeys.Data()),
    aclco::Extent<size_t>(keyCount),
    static_cast<void*>(deviceCounter.Data()),
    stream);
aclrtSynchronizeStream(stream);
```

---

### 3.12 Clear - Clearing the Container

**Function signature:**

```cpp
void Clear(aclrtStream stream);
void ClearAsync(aclrtStream stream) noexcept;
```

**Parameter description:**

| Parameter | Type | Input/Output | Description |
|------|------|------|------|
| stream | aclrtStream | Input | ACL stream |

**Return value description:**
No return value.

**Function description:**

- `Clear`: Synchronously clears the container, waiting for the operation to complete before returning
- `ClearAsync`: Asynchronously clears the container; call `aclrtSynchronizeStream` to wait for completion

**Usage example:**

```cpp
// StaticMap / StaticSet share the same usage
// Synchronous clearing
map.Clear(stream);

// Asynchronous clearing
map.ClearAsync(stream);
aclrtSynchronizeStream(stream);
```

---

### 3.13 Count - Counting Existing Keys

**Function signature:**

```cpp
SizeType Count(void *keys, Extent keyNum, aclrtStream stream);
```

**Parameter description:**

| Parameter | Type | Input/Output | Description |
|------|------|------|------|
| keys | void* | Input | Device-side pointer to the key array |
| keyNum | Extent | Input | Number of keys to look up; **must match the actual size of the array keys refers to (keys.size())** |
| stream | aclrtStream | Input | ACL stream |

**Return value description:**
Returns the number of existing keys.

**Function description:**

- `Count`: Synchronously counts the occurrences of the specified keys in the container, waiting for the operation to complete before returning

**Precautions:**

- The `keyNum` parameter must match the actual size of the array `keys` refers to; otherwise out-of-bounds access or incomplete data may occur
- It is recommended to use `keys.size()` as the `keyNum` parameter to ensure consistency
- The data types in the passed pointers must correspond to those in the container

**Usage example:**

```cpp
// StaticMap / StaticSet share the same usage
// Prepare the keys to count
size_t countKeyNum = 1000;
std::vector<Key> hostKeys(countKeyNum);
for (size_t i = 0; i < countKeyNum; ++i) {
    hostKeys[i] = i * 10;
}

// Allocate device memory and copy the key data
aclco::test::DeviceBuffer<Key> deviceKeys(countKeyNum);
deviceKeys.CopyFromHostAsync(hostKeys.data(), countKeyNum, stream);

// Synchronous counting
auto existCount = map.Count(static_cast<void*>(deviceKeys.Data()),
                            aclco::Extent<size_t>(countKeyNum), stream);
std::cout << "Exist key count: " << existCount << std::endl;
```

---

### 3.14 Capacity - Obtaining the Capacity

**Function signature:**

```cpp
constexpr auto Capacity() const noexcept;
```

**Parameter description:**
No parameters.

**Return value description:**
Returns the actual capacity of the container.

**Function description:**
Returns the actual number of slots determined at construction. See the constructor for the rounding rules.

**Usage example:**

```cpp
// StaticMap
size_t mapCapacity = map.Capacity();
std::cout << "Map capacity: " << mapCapacity << std::endl;

// StaticSet
size_t setCapacity = set.Capacity();
std::cout << "Set capacity: " << setCapacity << std::endl;
```

---

### 3.15 Data - Obtaining the Data Pointer

**Function signature:**

```cpp
ValueType* Data() const;
```

**Parameter description:**
No parameters.

**Return value description:**
Returns the pointer to the container's internal data on the device side.

**Function description:**
Obtains the pointer to the container's internal data on the device side, for direct access to the underlying storage.

**Usage example:**

```cpp
// StaticMap
auto mapDataPtr = map.Data();

// StaticSet
auto setDataPtr = set.Data();
```

---

## 4. Auxiliary Component APIs

### 4.1 Pair - Key-Value Pair

**Function signature:**

```cpp
template<typename F, typename S>
constexpr Pair<F, S> MakePair(F&& f, S&& s) noexcept;
```

**Function description:**
Creates a key-value pair object. The interface parameters are forwarding references; when `F` and `S` are explicitly specified as value types, the corresponding rvalues must be passed. The following example constructs a `Pair<uint32_t, uint32_t>` from value-converted temporaries. Omitting the template arguments and passing lvalues directly would deduce reference types, and such a result must not be treated as a Pair of the same value types.

**Usage example:**

```cpp
uint32_t key = 1;
uint32_t value = 2;
auto pair = aclco::MakePair<uint32_t, uint32_t>(
    static_cast<uint32_t>(key), static_cast<uint32_t>(value));
```

### 4.2 Extent - Capacity Representation

**Function signature:**

```cpp
template<typename SizeType>
Extent(SizeType capacity);
```

**Function description:**
Creates a capacity representation object.

**Usage example:**

```cpp
auto extent = aclco::Extent<size_t>(10000);
```

### 4.3 Storage - Storage Strategy

**Function signature:**

```cpp
template<int BucketSize>
Storage();
```

**Function description:**
Creates a storage strategy object, defining the bucket size.

**Usage example:**

```cpp
auto storage = aclco::Storage<5>();
```

### 4.4 LinearProbing - Linear Probing Strategy

**Function signature:**

```cpp
template<typename Hash>
LinearProbing(Hash const& hash = {});
```

**Function description:**
Creates a linear probing strategy object.

**Usage example:**

```cpp
using ProbingScheme = aclco::LinearProbing<aclco::murmurhash3_32<Key>>;
```

### 4.5 DoubleHashing - Double-Hashing Probing Strategy

**Function signature:**

```cpp
template<typename Hash1, typename Hash2 = Hash1>
DoubleHashing(Hash1 const& hash1 = {}, Hash2 const& hash2 = {1});
```

**Function description:**
Creates a double-hashing probing strategy object.

**Usage example:**

```cpp
using ProbingScheme = aclco::DoubleHashing<aclco::xxhash_32<Key>>;
```

### 4.6 Hash Functions - Hash Functions

**Supported hash functions:**

- `aclco::murmurhash3_32<Key>` - MurmurHash3 hash function
- `aclco::murmurhash3_fmix32<Key>` - MurmurHash3 Fmix hash function (32-bit)
- `aclco::murmurhash3_fmix64<Key>` - MurmurHash3 Fmix hash function (64-bit)
- `aclco::xxhash_32<Key>` - XXHash hash function

**Usage example:**

```cpp
using HashFunc = aclco::murmurhash3_32<Key>;
using HashFunc = aclco::murmurhash3_fmix32<Key>;
using HashFunc = aclco::murmurhash3_fmix64<Key>;
using HashFunc = aclco::xxhash_32<Key>;
```

---

## 5. Back to the Main Document

- **[Back to README](../../README.md)**
- **[Development guide](development_guide.md)**
