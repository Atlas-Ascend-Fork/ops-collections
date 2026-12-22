# ops-collections Development Guide

This document describes how to set up the development environment for the ops-collections library, provides an operator development guide, and explains testing.

## Environment Setup

### 1.1 Quick CANN installation

#### Pre-installation

For offline installation, click [Get Link](https://www.hiascend.com/developer/download/community/result?module=cann) to download the CANN software package, and upload it to any path in the installation environment.

#### Install CANN

Use CANN 9.0.0-beta.2 or later; other versions are not yet supported.

```sh
chmod +x Ascend-cann-toolkit_${VERSION}_linux-$(arch).run # ${VERSION} denotes the corresponding CANN version, for example, 9.0.0-beta.2
./Ascend-cann-toolkit_${VERSION}_linux-$(arch).run --install
```

#### Post-installation configuration

Configure the environment variable script set_env.sh. The current installation path uses ${HOME}/Ascend as an example.

```sh
source ${HOME}/Ascend/ascend-toolkit/set_env.sh
```

### 1.2 Detailed CANN installation guide

Developers can visit [Ascend Documentation - Ascend Community](https://www.hiascend.com/document) -> CANN Community Edition -> Software Installation to view the CANN software installation guide, and read the detailed installation steps after selecting according to the machine environment, operating system, and service scenario.

### 1.3 Basic tool version requirements and installation

After installing CANN, you can install some tools to facilitate subsequent development. See the following:

* [CANN dependency list](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta2/softwareinst/instg/instg_0045.html?Mode=PmIns&InstallType=local&OS=Debian&Software=cannToolKit)
* [Post-installation operations for CANN](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta2/softwareinst/instg/instg_0094.html?Mode=PmIns&InstallType=local&OS=Debian&Software=cannToolKit)

## Project Architecture

### 2.1 Layered architecture design

ops-collections adopts a layered architecture design, divided into multiple layers from the host side to the device side:

```sh
┌─────────────────────────────────────────┐
│          Application layer               │
│    StaticMap / StaticMapRef             │
├─────────────────────────────────────────┤
│          Implementation layer            │
│    OpenAddressingImpl                   │
├─────────────────────────────────────────┤
│          Component layer                 │
│  ProbingScheme | Storage | Hash         │
├─────────────────────────────────────────┤
│          Foundation layer                │
│    Pair | Extent | Allocator            │
└─────────────────────────────────────────┘
```

**Architecture description:**

- **Application layer**: Provides container classes. StaticMap is the host-side container, offering operator interfaces such as Insert, Find, and Erase; StaticMapRef is the device-side internal implementation
- **Implementation layer**: Hash table implementation based on open addressing
- **Component layer**: Configurable components such as the probing scheme, storage management, and hash functions
- **Foundation layer**: Basic data structures and utility classes

### 2.2 Directory structure

```sh
ops-collections
├── docs           // Documentation files
├── doxygen        // Doxygen configuration files
├── include        // Public header files
│   ├── detail     // Container implementation details
│   │   ├── open_addressing     // Open-addressing implementation
│   │   ├── static_map          // static_map implementation
│   │   ├── static_set          // static_set implementation
│   │   └── ...                 // Other container implementation details (bloom_filter, dynamic_map, storages, and so on)
│   ├── utility                 // Common functions and utilities
│   ├── bloom_filter.h          // BloomFilter container public header file
│   ├── dynamic_map.h           // DynamicMap container public header file
│   ├── hyperloglog.h           // HyperLogLog container public header file
│   ├── roaring_bitmap.h        // RoaringBitmap container public header file
│   ├── static_map.h            // StaticMap container public header file
│   ├── static_multimap.h       // StaticMultimap container public header file
│   ├── static_multiset.h       // StaticMultiset container public header file
│   ├── static_set.h            // StaticSet container public header file
│   └── ...                     // Other basic component header files (pair.h, extent.h, storage.h, and so on)
├── scripts        // Script directory
│   └── build.sh   // Build script
└── tests          // Test code
    ├── common     // Common test utilities
    ├── performance// Performance tests
    ├── static_map // Unit test directories for each container (static_map, static_set, static_multimap, and so on)
    └── utility    // Basic component tests
```

### 2.3 Core header file description

| Header file | Description |
|--------|---------|
| `static_map.h` | StaticMap container public header file, providing the main container interfaces |
| `static_map_ref.h` | StaticMapRef device-side reference header file, used for the NPU internal implementation |
| `static_set.h` | StaticSet container public header file, providing the main container interfaces |
| `static_set_ref.h` | StaticSetRef device-side reference header file, used for the NPU internal implementation |
| `static_multimap.h` | StaticMultimap container public header file |
| `static_multiset.h` | StaticMultiset container public header file |
| `dynamic_map.h` | DynamicMap container public header file |
| `hyperloglog.h` | HyperLogLog container public header file |
| `roaring_bitmap.h` | RoaringBitmap container public header file |
| `bloom_filter.h` | BloomFilter container public header file |
| `detail/open_addressing/open_addressing_impl.h` | Open-addressing implementation, the core hash table algorithm |
| `detail/open_addressing/open_addressing_ref_impl.h` | Open-addressing device-side implementation |
| `hash_functions.h` | Hash function collection |
| `detail/open_addressing/kernels.h` | NPU kernel functions, device-side execution logic |
| `pair.h` | Key-value pair structure definition |
| `extent.h` | Capacity representation class |
| `storage.h` | Storage strategy class |
| `probing_scheme.h` | Probing scheme definition |

## Coding Standards

### 3.1 Naming conventions

- All functions are named in UpperCamelCase
- Examples:
  - Incorrect: `add_test`
  - Correct: `AddTest`

### 3.2 Code style

- Follow the C++17 standard, consistent with `CMAKE_CXX_STANDARD=17` and the required-standard settings in the repository's CMake configuration
- Use template programming for generics
- Use constexpr to improve compile-time computation
- Use noexcept to mark functions that do not throw exceptions

## Testing Guide

### 4.1 Functional tests

#### Running all functional tests

```sh
bash scripts/build.sh -r
```

#### Running a single test

Use `--test-name` to select test binaries by filename or substring and `--test-pattern` to filter Catch2 test cases by tag.

```sh
bash scripts/build.sh -r --test-name collection_tests_static_map_insert_test --test-pattern "[insert]"
```

### 4.2 Performance tests

#### Building the performance tests

```sh
bash scripts/build.sh -p
```

The generated performance test executables are under the `build/performance` folder.

#### Running the performance tests

```sh
bash scripts/build.sh -rp
```

### 4.3 Test tools

#### Common test tools

Located in the `tests/common/` directory:

| Tool | Description |
|------|---------|
| `acl_env.h` | ACL environment initialization and cleanup |
| `device_buffer.h` | Device memory management utility |
| `dump_table.h` | Table content export tool |
| `generators.h` | Test data generator |
| `golden.h` | Data comparison tool |
| `map_factory.h` | Container factory class |
| `matchers.h` | Test matchers |
| `test_print.h` | Test printing tool |

## Operator Development Example

This section uses the Insert operator of StaticMap as an example to describe in detail how to develop operators based on ops-collections, including architecture analysis, development steps, and testing methods.

### 5.1 Insert operator architecture analysis

The Insert operator adopts a layered architecture design, divided into three layers from the host side to the device side:

```sh
Host API layer (StaticMap::Insert)
    │
    ├── Parameter validation and initialization
    ├── Kernel launch configuration
    └── Stream synchronization and result return
            │
            ▼
Kernel entry layer (Insert Kernel)
    │
    ├── Thread index computation
    ├── StaticMapRef construction
    └── Data distribution processing
            │
            ▼
Device implementation layer (StaticMapRef::Insert)
    │
    ├── Hash computation
    ├── Probing strategy
    ├── Atomic CAS operations
    └── Conflict handling
```

### 5.2 Development steps in detail

#### 5.2.0 Call chain overview

The complete call chain of the Insert operator is as follows:

```sh
User code
    │
    └─→ StaticMap::Insert (include/static_map.h, implemented in include/detail/static_map/static_map.inl)
            │
            └─→ OpenAddressingImpl::Insert (include/detail/open_addressing/open_addressing_impl.h)
                    │  Forwards to InsertIf<ValueType, AlwaysTrue> (same file)
                    │
                    └─→ aclco::InsertIf Kernel (include/detail/open_addressing/kernels.h)
                            │
                            └─→ InsertIfSimt (SIMT VF function, same file)
                                    │
                                    └─→ StaticMapRef::Insert (include/static_map_ref.h, implemented in include/detail/static_map/static_map_ref.inl)
                                            │
                                            └─→ OpenAddressingRefImpl::Insert → InsertVerdict (include/detail/open_addressing/open_addressing_ref_impl.h)
```

**Responsibilities of each layer:**

- **`StaticMap::Insert`**: User interface, providing a type-safe API
- **`OpenAddressingImpl::Insert`**: Implementation-layer entry that directly forwards to `InsertIf<ValueType, AlwaysTrue>`; `InsertIf` performs parameter validation, kernel launch, and result collection
- **`aclco::InsertIf` Kernel**: NPU kernel entry that launches the SIMT vector function via `VF_CALL`
- **`InsertIfSimt`**: SIMT VF function, responsible for thread assignment and data distribution
- **`StaticMapRef::Insert`**: Device-side reference, encapsulating implementation details
- **`OpenAddressingRefImpl::Insert`**: A wrapper of `InsertVerdict`; the probing loop resides in `InsertVerdict`, which executes the concrete insertion logic

#### 5.2.1 Step 1: User interface layer (StaticMap::Insert)

The user interface layer provides a type-safe API and forwards calls to the implementation layer.

**Code location:** `include/static_map.h`

**Interface declaration:**

```cpp
SizeType Insert(void *values, Extent valueNum, aclrtStream stream);
```

**Implementation:** `include/detail/static_map/static_map.inl`

```cpp
template <class Key,
          class T,
          class Extent,
          class KeyEqual,
          class ProbingScheme,
          class Storage>
typename StaticMap<Key, T, Extent, KeyEqual, ProbingScheme, Storage>::SizeType
StaticMap<Key, T, Extent, KeyEqual, ProbingScheme, Storage>::Insert(void *values, Extent valueNum, aclrtStream stream)
{
  return impl_->Insert(values, valueNum, stream);
}
```

**Key points:**

- Provides a unified user interface
- Forwards the call to the implementation layer `impl_`
- Maintains type safety and a concise interface

#### 5.2.2 Step 2: Implementation layer (OpenAddressingImpl::Insert → InsertIf)

The implementation-layer entry `Insert` directly forwards to `InsertIf<ValueType, AlwaysTrue>`, which performs parameter validation, kernel launch, and result collection.

**Code location:** `include/detail/open_addressing/open_addressing_impl.h`

**Implementation essentials:**

```cpp
SizeType Insert(void *values, Extent valueNum, aclrtStream stream)
{
    return InsertIf<ValueType, AlwaysTrue>(values, values, valueNum, stream);
}

template <typename StencilT, typename Predicate>
SizeType InsertIf(void *values, void *stencil, Extent valueNum, aclrtStream stream)
{
    // 1. Parameter validation
    if (valueNum == 0) { return 0; }
    if (values == nullptr) { return valueNum; }
    if (stencil == nullptr) { return valueNum; }

    // 2. Initialize the failure counter
    argStorage_.Initialize(0, stream);

    // 3. Obtain the AIV core count and launch the kernel
    auto aivCoreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAiv();
    aclco::InsertIf<KeyType, ValueType, bucketSize, ProbingScheme, KeyEqual, StencilT, Predicate>
        <<<aivCoreNum, 0, stream>>>(
        (uint8_t*)storage_.Data(),      // Hash table pointer
        (uint8_t*)values,                // Pointer to the data to insert
        (uint8_t*)stencil,               // Mask pointer (AlwaysTrue always passes for Insert)
        (uint8_t*)emptyValueStorage_.Data(), // Empty-value pointer
        storage_.Capacity(),             // Table capacity
        valueNum,                        // Data count
        (uint8_t*)argStorage_.Data());   // Failure counter

    // 4. Synchronize the stream and return the result
    uint32_t ret = aclrtSynchronizeStream(stream);
    CheckRet(ret, "StaticMap::InsertIf::aclrtSynchronizeStream");
    return argStorage_.LoadToHost(stream);
}
```

**Key points:**

- `Insert` forwards to `InsertIf<ValueType, AlwaysTrue>`; the `AlwaysTrue` predicate makes the mask always pass, semantically equivalent to unconditional insertion
- Parameter validation ensures input validity
- `argStorage_` is used to count the number of insertion failures
- Uses AIV cores for parallel computation
- Synchronizes and waits for the kernel to complete

#### 5.2.3 Step 3: Kernel entry implementation

The kernel entry is responsible for thread assignment and data distribution.

**Code location:** `include/detail/open_addressing/kernels.h`

**Implementation essentials:**

```cpp
template <typename Key, typename Value, uint32_t BucketSize,
          typename ProbingScheme, typename KeyEqual, typename StencilT, typename Predicate>
COLLECTION_SIMT_VF LAUNCH_BOUND(THREAD_NUM_LAUNCH_BOUND) inline void InsertIfSimt(
  __gm__ uint8_t *table, __gm__ uint8_t *values, __gm__ uint8_t *stencil, __gm__ uint8_t *emptyValue,
  uint32_t tableSize, uint32_t valueNum, __gm__ uint32_t *insertFailedNum)
{
    // 1. Compute the global thread index
    uint32_t blockIndex = blockIdx.x;
    uint32_t blockNumber = gridDim.x;
    uint32_t globalThreadIdx = blockIndex * blockDim.x
                               + threadIdx.x;
    uint32_t totalThreadNum = blockNumber * blockDim.x;

    // 2. Construct the device-side reference (Map/Set are selected automatically by value type)
    using StorageRefType = aclco::BucketStorageRef<Value, BucketSize>;
    using ProbingSchemeType = ProbingScheme;
    using RefType = typename std::conditional<!isPairV<Value>,
      StaticSetRef<Key, KeyEqual, ProbingSchemeType, StorageRefType>,
      StaticMapRef<Key, KeyEqual, ProbingSchemeType, StorageRefType>>::type;

    StorageRefType tableRef = StorageRefType(tableSize, (__gm__ Value*)table);
    ProbingSchemeType probingScheme = {};
    KeyEqual keyEqual = {};
    Predicate pred = {};
    RefType ref(*((__gm__ Value*)emptyValue), keyEqual, probingScheme, tableRef);

    // 3. Loop over the data (each thread processes multiple items; mask failures are skipped)
    uint32_t localFailed = 0;
    for (uint32_t i = globalThreadIdx; i < valueNum; i = i + totalThreadNum) {
        StencilT stencilValue = *((__gm__ StencilT*)(stencil) + i);
        if (!pred(stencilValue)) { continue; }
        Value insertValue = *((__gm__ Value*)(values) + i);
        if (!ref.Insert(insertValue)) {
            localFailed += 1;
        }
    }
    // 4. Accumulate the failure count in per-thread registers, with one global atomic add at the end of the loop (avoiding serialization on highly duplicated batches)
    if (localFailed != 0) {
        asc_atomic_add(insertFailedNum, localFailed);
    }
}

template <typename Key, typename Value, uint32_t BucketSize,
          typename ProbingScheme, typename KeyEqual, typename StencilT, typename Predicate>
COLLECTION_AIV_GLOBAL void InsertIf(__gm__ uint8_t *table, __gm__ uint8_t *values,
                                    __gm__ uint8_t *stencil, __gm__ uint8_t *emptyValue,
                                    uint32_t tableSize, uint32_t valueNum,
                                    __gm__ uint8_t *insertFailedNum)
{
    asc_vf_call<InsertIfSimt<Key, Value, BucketSize, ProbingScheme, KeyEqual, StencilT, Predicate>>(
        dim3{DEFAULT_THREAD_NUM},
        table, values, stencil, emptyValue, tableSize, valueNum,
        (__gm__ uint32_t*)insertFailedNum);
}
```

**Key points:**

- `aclco::InsertIf` is the AIV kernel entry that launches the SIMT vector function `InsertIfSimt` via `VF_CALL`
- Uses the SIMT programming model, with each thread processing one or more data items
- Achieves data distribution through `globalThreadIdx` and `totalThreadNum`
- Constructs `StaticMapRef`/`StaticSetRef` objects for device-side operations (selected automatically by whether the value type is a Pair)
- The failure count is accumulated in per-thread registers first and then atomically added once, reducing atomic contention

#### 5.2.4 Step 4: Device-side reference layer (StaticMapRef::Insert)

The device-side reference layer encapsulates implementation details and provides a concise device-side interface.

**Code location:** `include/static_map_ref.h`

**Interface declaration:**

```cpp
template <typename Value>
COLLECTION_SIMT_DEVICE bool Insert(Value value) noexcept;
```

**Implementation:** `include/detail/static_map/static_map_ref.inl`

```cpp
template <typename Key,
          typename KeyEqual,
          typename ProbingScheme,
          typename StorageRef>
template <typename Value>
COLLECTION_SIMT_DEVICE bool StaticMapRef<
  Key,
  KeyEqual,
  ProbingScheme,
  StorageRef>::Insert(Value value) noexcept
{
  return impl_.Insert(value);
}
```

**Key points:**

- Provides a concise device-side interface
- Forwards the call to the core implementation `impl_`
- Encapsulates the underlying implementation details

#### 5.2.5 Step 5: Device-side core implementation (OpenAddressingRefImpl::Insert → InsertVerdict)

The device-side implementation is responsible for the concrete insertion logic, including hash computation, the probing strategy, and atomic operations. `Insert` is a thin wrapper of `InsertVerdict<false>`, and the probing loop resides in `InsertVerdict`.

**Code location:** `include/detail/open_addressing/open_addressing_ref_impl.h`

**Interface wrapper:**

```cpp
template <typename Value>
COLLECTION_SIMT_DEVICE bool Insert(Value value)
{
    return InsertVerdict<false>(value) == InsertResult::SUCCESS;
}
```

**Implementation essentials (probing loop, `InsertVerdict`):**

```cpp
template <bool assign, typename Value>
COLLECTION_SIMT_DEVICE InsertResult InsertVerdict(Value value)
{
    __gm__ Value* tableHandle = storageRef_.Data();
    SizeType tableSize = storageRef_.Capacity();
    auto const key = this->ExtractKey(value);

    // 1. Create the probing iterator
    auto probingIter = probingScheme_.template MakeIterator<bucketSize>(key, tableSize);
    auto const initIdx = *probingIter;

    while (true) {
        __gm__ Value* bucketSlotsAddr = tableHandle + *probingIter;

        // 2. Iterate over each slot in the bucket
        for (size_t i = 0; i < bucketSize; i++) {
            auto const slotContent = *(bucketSlotsAddr + i);

            // 3. Check whether the key is equal or the slot is available
            EqualResult insertFlag = predicate_.template operator()<IsInsert::YES>(
                key, this->ExtractKey(slotContent), this->ExtractKey(emptySlotValue_));

            if (insertFlag == EqualResult::EQUAL) {
                if constexpr (assign) {
                    AssignPayload(bucketSlotsAddr + i, value);
                }
                return InsertResult::DUPLICATE;  // Key already exists
            }

            if (insertFlag == EqualResult::AVAILABLE) {
                // 4. Attempt the atomic CAS insertion
                InsertResult result;
                if constexpr (assign) {
                    result = AttemptInsertOrAssign(bucketSlotsAddr + i, emptySlotValue_, value);
                } else {
                    result = AttemptInsert(bucketSlotsAddr + i, emptySlotValue_, value);
                }
                if (result != InsertResult::FAILED) {
                    return result;
                }
            }
        }

        // 5. Move to the next probing position
        ++probingIter;
        if (*probingIter == initIdx) {
            return InsertResult::FAILED;  // Table is full
        }
    }
}
```

**Key points:**

- `Insert` (`assign=false`) returns whether a new insertion succeeded; `InsertOrAssignVerdict` (`assign=true`) updates the payload when the key already exists
- Returns the three-state `InsertResult`: SUCCESS (newly inserted), DUPLICATE (key already exists), FAILED (table is full)
- Uses the probing strategy to resolve hash collisions
- Uses atomic CAS operations to guarantee thread safety
- Checks key equality and slot availability

**Atomic operation implementation:**

```cpp
template <typename Value>
COLLECTION_SIMT_DEVICE InsertResult AttemptInsert(__gm__ Value *address,
                                             Value expected,
                                             Value desired) noexcept
{
    if constexpr (sizeof(Value) <= 8) {
        return PackCas(address, expected, desired);
    } else {
        return BackToBackCas(address, expected, desired);
    }
}

// For values no larger than 8 bytes, use a packed CAS
template <typename Value>
COLLECTION_SIMT_DEVICE InsertResult PackCas(__gm__ Value *address,
                                       Value expected,
                                       Value desired) noexcept
{
    using PackedType = typename Conditional<sizeof(Value) == 4, uint32_t, uint64_t>::Type;

    __gm__ auto *slotPtr = reinterpret_cast<__gm__ PackedType*>(address);
    auto *expectedPtr = reinterpret_cast<PackedType*>(&expected);
    auto *desirePtr = reinterpret_cast<PackedType*>(&desired);

    auto oldSlot = asc_atomic_cas(slotPtr, *expectedPtr, *desirePtr);
    auto *oldSlotPtr = reinterpret_cast<Value *>(&oldSlot);

    if (this->predicate_.EqualTo(this->ExtractKey(expected),
                                  this->ExtractKey(*oldSlotPtr)) == EqualResult::EQUAL) {
        return InsertResult::SUCCESS;
    } else {
        if (this->predicate_.EqualTo(this->ExtractKey(desired),
                                      this->ExtractKey(*oldSlotPtr)) == EqualResult::EQUAL) {
            return InsertResult::DUPLICATE;
        }
        return InsertResult::FAILED;
    }
}
```

### 5.3 Testing methods

#### 5.3.1 Unit tests

**Code location:** `tests/static_map/insert_test.cpp`

**Test essentials:**

```cpp
TEMPLATE_TEST_CASE_SIG(
  "static_map insert correctness",
  "[static_map][insert]",
  ((typename K, typename V, int BucketSize), K, V, BucketSize),
  (uint32_t, uint32_t, 1),
  (uint32_t, uint32_t, 5),
  (uint32_t, uint64_t, 5),
  (uint64_t, uint32_t, 1),
  (float, float, 1),
  (uint8_t, uint32_t, 1),
  (int8_t, int32_t, 1),
  (uint64_t, float, 1))
{
  // 1. Initialize the ACL environment
  aclco::test::AclGlobalGuard g_acl;
  aclco::test::AclStreamGuard sg;
  auto stream = sg.stream;

  // 2. Create the test data
  auto hostPairs = aclco::test::MakeExamples<Key, Value>(seed, n, sent, "uniform", true);

  // 3. Perform the insertion
  aclco::test::DeviceBuffer<Pair<Key, Value>> dPairs(n);
  dPairs.CopyFromHostAsync(hostPairs.data(), n, stream);
  auto fail = map.Insert(static_cast<void*>(dPairs.Data()),
                        aclco::Extent<std::size_t>(n), stream);

  // 4. Verify the results
  auto observed = aclco::test::DumpTable<Key, Value>(map, sent, stream);
  auto golden   = aclco::test::GoldenInsert<Key, Value>(hostPairs, sent);

  std::string diff;
  bool ok = aclco::test::EqualAsMap<Key, Value>(observed, golden, &diff);
  REQUIRE_PRINT(ok);
}
```

**Test coverage:**

- Different key-value type combinations
- Different bucket sizes
- Different load factors
- Boundary cases (empty table, full table, duplicate keys)

#### 5.3.2 Performance tests

**Code location:** `tests/performance/static_map/perf_insert.cpp`

**Test metrics:**

- Insertion throughput (ops/s)
- Performance under different data scales
- Performance under different load factors

### 5.4 Summary of steps for developing a new operator

Based on the Insert operator development experience, the steps for developing a new operator are as follows:

1. **Requirement analysis**
   - Clarify the operator function
   - Determine the input and output parameters
   - Design the synchronous/asynchronous interfaces

2. **Architecture design**
   - Determine the layered architecture (user interface layer, implementation layer, kernel layer, device implementation layer)
   - Design the data flow and control flow
   - Determine the concurrency strategy

3. **Host-side implementation**
   - Add the interface declaration to the `StaticMap` class
   - Add the concrete implementation in the implementation layer
   - Handle parameter validation and error handling

4. **Kernel implementation**
   - Write the kernel entry function
   - Implement the thread assignment logic
   - Construct the device-side reference object

5. **Device-side implementation**
   - Add the device-side interface in `StaticMapRef`
   - Implement the core logic in `OpenAddressingRefImpl`
   - Use atomic operations to guarantee thread safety

6. **Testing and validation**
   - Write unit tests
   - Write performance tests
   - Verify correctness and performance

7. **Documentation**
   - Update the API documentation
   - Add usage examples
   - Write development notes

## More Resources

- **[Back to README](../../README.md)**
- **[API documentation](api_reference.md)**
- **[CANN Community Edition documentation](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta2/index/index.html)**
