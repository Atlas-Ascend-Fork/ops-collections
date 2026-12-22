# ops-collections

## 1. What is ops-collections

### ops-collections introduction
ops-collections is a high-performance container template library built on Ascend hardware, providing containers that run on the NPU, such as static_map, static_multimap, dynamic_map, set, RoaringBitmap, BloomFilter, and StaticMultiset. Leveraging the latest SIMT concurrency capabilities, it supports batch insertion, lookup, and other operations on containers, improving overall system capability.

### Software architecture

![Architecture diagram](docs/en/images/architecture.drawio.svg)

**Core features:**
- Supports high-performance execution of multiple containers on the NPU
- The library consists of header files only; simply include the headers to use it
- Usage style is close to the STL library

### Directory structure

```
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

## 2. Environment Setup

### Hardware requirements
Ascend 950PR&950DT products and subsequent Ascend products that support SIMT capabilities.

### Software requirements
- CANN 9.0.0-beta.2 or later
- CMake 3.16 or later (required for building the tests). On Ubuntu, run the following command to install it:
```sh
sudo apt-get install cmake
```

### Quick CANN installation

This section provides example commands for quickly installing the CANN software. For more installation steps, see the [Detailed CANN installation guide](#detailed-cann-installation-guide).

#### Pre-installation
For offline installation, click [Get Link](https://www.hiascend.com/developer/download/community/result?module=cann) to download the CANN software package, and upload it to any path in the installation environment.

#### Install CANN
Use CANN 9.0.0-beta.2 or later; other versions are not yet supported.
```shell
chmod +x Ascend-cann-toolkit_${VERSION}_linux-$(arch).run  # ${VERSION} denotes the corresponding CANN version
./Ascend-cann-toolkit_${VERSION}_linux-$(arch).run --install
```

#### Post-installation configuration
Configure the environment variable script set_env.sh. The current installation path uses ${HOME}/Ascend as an example.
```
source ${HOME}/Ascend/ascend-toolkit/set_env.sh
```

### Detailed CANN installation guide
Developers can visit [Ascend Documentation - Ascend Community](https://www.hiascend.com/document)->CANN Community Edition->Software Installation to view the CANN software installation guide, and read the detailed installation steps after selecting according to the machine environment, operating system, and service scenario.

### Test dependencies

The functional tests of ops-collections depend on the **Catch2** test framework.

#### Catch2 version requirements
- **Minimum version**: v3.5.4
- **Recommended version**: v3.5.4 or later

#### Automatic installation
The build script automatically downloads and installs the Catch2 framework; no manual installation is needed. When the functional tests run for the first time, the script automatically clones Catch2 v3.5.4 into the local `3rdparty/Catch2` directory, with GitHub as the default source. If GitHub is unreachable, you can specify a mirror via the `CATCH2_REPO` environment variable, for example:
```sh
export CATCH2_REPO=https://gitcode.com/gh_mirrors/ca/Catch2.git
```

#### Offline installation (optional)
You can also place the Catch2 source code in the `3rdparty/Catch2` directory in advance; the script will not clone it when it detects that the directory already exists:
```sh
git clone --depth 1 --branch v3.5.4 https://github.com/catchorg/Catch2.git 3rdparty/Catch2
```

**Note**: The functional and performance tests are optional. If you do not need to run the tests, you do not need to install the Catch2 framework. The core functionality of ops-collections, as a header-only library, depends on no third-party libraries.

## 3. Quick Start

### Running the ops-collections examples

#### Download
```sh
git clone https://gitcode.com/cann/ops-collections.git
```
You can choose the branch you need.

#### Build

Note: The formal functionality of ops-collections is provided through header files, and no build artifacts such as .so or .bin are produced, so no compilation is required. To help users quickly understand its usage, ops-collections provides several invocation examples, which need to be compiled before they can run.

Build the library and set the library environment variables:
```sh
cd ops-collections
bash scripts/build.sh -b
```

##### Configuring the target architecture

CMake uses the corresponding target architecture variables based on the C++ compiler:

| Compiler | CMake variable | Default | Corresponding compilation option |
|-------|------------|--------|--------------|
| ccec | `CCE_AICORE_ARCH` | `dav-c310` | `--cce-aicore-arch=${CCE_AICORE_ARCH}` |
| Bisheng | `BISHENG_AICORE_ARCH` | `dav-3510` | `--npu-arch=${BISHENG_AICORE_ARCH}` |

`dav-c310` and `dav-3510` are the default target architectures when compiling with ccec and Bisheng respectively in this project. They can be specified explicitly via the build script:

```sh
# ccec
export CCE_AICORE_ARCH=dav-c310
bash scripts/build.sh -b

# Bisheng
export BISHENG_AICORE_ARCH=dav-3510
bash scripts/build.sh -b
```

The build script reads the `CCE_AICORE_ARCH` and `BISHENG_AICORE_ARCH` environment variables and passes them to CMake, which then selects the corresponding values based on the actually detected compiler. When the environment variables are unset, the defaults in the table apply.

The available architecture values depend on the installed CANN version and compiler; refer to the compiler documentation of the corresponding version.

#### Running functional test cases

Run all functional test cases:
```sh
bash scripts/build.sh -r
```

Use `--test-name` to select test binaries by filename or substring and `--test-pattern` to filter Catch2 test cases by tag.
```sh
bash scripts/build.sh -r --test-name collection_tests_static_map_insert_test --test-pattern "[insert]"
```

#### Running performance test cases

Build the performance tests:
```sh
bash scripts/build.sh -p
```

The generated performance test executables are under the `build/performance` folder.

Run all performance tests:
```sh
bash scripts/build.sh -rp
```

To add a new performance test sample for a container, see [How to Add a Performance Test Sample](tests/performance/HOW_TO_ADD_PERFORMANCE_TEST_en.md), which covers the performance test framework, the steps to add a sample, a complete example, and FAQ.

## 4. API Introduction

### API overview

#### Container classes

| Container | Description | Key features |
|---------|---------|---------|
| HyperLogLog | Probabilistic cardinality estimation container | Supports I32/I64, 8–256 KiB sketches, batch Add, Merge, and Estimate |
| StaticMap | Static hash table container providing efficient key-value pair storage and lookup | Based on open addressing; supports batch operations; supports synchronous/asynchronous modes; key-value types ≤8 bytes |
| DynamicMap | Dynamic hash table container whose capacity grows automatically with insertions | Supports batch insertion, lookup, and deletion; supports synchronous/asynchronous insertion; scales through multiple sub-tables |
| StaticMultimap | Fixed-capacity multimap retaining duplicate key-value pairs | Supports I32/I64, synchronous batch operations, and deterministic queries; see [API and examples](docs/en/static_multimap_api_reference.md) |
| StaticSet | Static hash set container providing efficient key storage and lookup | Based on open addressing; supports batch operations; supports synchronous/asynchronous modes; key types ≤8 bytes; uses double hashing by default |
| RoaringBitmap | Read-only compressed bitmap container querying portable serialized Roaring data directly | Supports uint32/uint64; supports array/bitset/run containers; supports synchronous/asynchronous batch queries |
| BloomFilter | Fixed-capacity probabilistic membership container | 256-bit blocking; supports batch Add/AddIf, Contains/ContainsIf, Clear, Merge, Intersect; supports I32/U32/I64/U64/F32 keys |
| StaticMultiset | Static multiset container supporting duplicate keys | Supports I32/I64, conditional insertion and queries, uint64 counting, and stable retrieval |

#### Core APIs

| API | Description | Detailed documentation |
|---------|---------|---------|
| Insert / InsertAsync | Batch-inserts key-value pairs into the hash table | [API - Insert](docs/en/api_reference.md#32-insert---insertion) |
| InsertIf / InsertIfAsync | Batch-conditionally inserts key-value pairs into the hash table | [API - InsertIf](docs/en/api_reference.md#33-insertif---conditional-insertion) |
| InsertOrAssign / InsertOrAssignAsync | Batch-inserts or updates key-value pairs in the hash table | [API - InsertOrAssign](docs/en/api_reference.md#34-insertorassign---insertion-or-assignment) |
| InsertAndFind / InsertAndFindAsync | Batch-inserts and looks up key-value pairs, returning both the lookup result and the insertion flag | [API - InsertAndFind](docs/en/api_reference.md#35-insertandfind---insert-and-lookup) |
| Find / FindAsync | Batch-looks up the values of keys | [API - Find](docs/en/api_reference.md#36-find---lookup) |
| FindIf / FindIfAsync | Batch-conditionally looks up the values of keys | [API - FindIf](docs/en/api_reference.md#37-findif---conditional-lookup) |
| Contains / ContainsAsync | Batch-checks whether keys exist | [API - Contains](docs/en/api_reference.md#38-contains---containment-check) |
| RoaringBitmap Contains / ContainsAsync | Batch-checks whether RoaringBitmap keys exist | [RoaringBitmap API - Contains](docs/en/RoaringBitmap_api_reference.md#contains) |
| ContainsIf / ContainsIfAsync | Batch-conditionally checks whether keys exist | [API - ContainsIf](docs/en/api_reference.md#39-containsif---conditional-containment-check) |
| Erase / EraseAsync | Batch-deletes key-value pairs | [API - Erase](docs/en/api_reference.md#310-erase---deletion) |
| ForEach / ForEachAsync | Iterates over matching slots and executes a callback | [API - ForEach](docs/en/api_reference.md#311-foreach---iterate-over-matching-slots-and-execute-a-callback) |
| Clear / ClearAsync | Clears the hash table | [API - Clear](docs/en/api_reference.md#312-clear---clearing-the-container) |
| Count | Batch-counts the number of existing keys | [API - Count](docs/en/api_reference.md#313-count---counting-existing-keys) |
| Capacity | Obtains the hash table capacity | [API - Capacity](docs/en/api_reference.md#314-capacity---obtaining-the-capacity) |
| Data | Obtains the data pointer | [API - Data](docs/en/api_reference.md#315-data---obtaining-the-data-pointer) |

#### Auxiliary components

| Component | Description | Usage example |
|---------|---------|---------|
| LinearProbing | Linear probing strategy, resolving hash collisions | `aclco::LinearProbing<aclco::murmurhash3_32<Key>>` |
| DoubleHashing | Double-hashing probing strategy, resolving hash collisions | `aclco::DoubleHashing<aclco::xxhash_32<Key>>` |
| BucketStorage | Bucket-style storage manager, responsible for memory allocation and initialization | Used automatically, no manual configuration needed |
| Pair | Key-value pair structure for storing and passing key-value data | `aclco::MakePair(key, value)` |
| Extent | Capacity representation class, supporting static and dynamic capacities | `aclco::Extent<size_t>(10000)` |
| Storage | Storage strategy class, defining the bucket size | `aclco::Storage<5>` |
| Hash Functions | Hash function collection | `aclco::murmurhash3_32<Key>`, `aclco::xxhash_32<Key>` |

### API documentation

This project uses the open-source Doxygen tool to generate API documentation automatically. Doxygen, as a documentation generation tool for C++ code, generates HTML documents from comments in specific formats within the code; this project extracts content from the `README.md` and `include` folders.

Run the following command to generate HTML files in `docs/html`:
```sh
bash scripts/build.sh -doc
```
Open the `index.html` file in the `docs/html` folder; that is the documentation home page.

The commonly used Doxygen comment commands are as follows:
| Command                     | Description            |
|-----------------------|-------------------|
|`@brief`                  | Brief description of a function or class|
|`@param`                  | Describes a function parameter     |
|`@return`/ `@returns`     | Describes the function return value|
|`@tparam`        | Describes template parameters|
|`@note`          | Highlights important notes, such as performance and usage precautions|
|`@warning`       | Warns users of potential risks, such as type restrictions and memory access|
|`@see`/ `@sa`    | Cross-references other functions or classes|

## 5. Project Integration

ops-collections is a header-only library and can be used without compilation. Simply include the header files in your project:

```cpp
#include "static_map.h"
#include "dynamic_map.h"
#include "static_set.h"
#include "roaring_bitmap.h"
#include "bloom_filter.h"
#include "static_multiset.h"
```

For detailed usage, see the [API reference and usage examples](docs/en/api_reference.md). For the RoaringBitmap portable data format and construction and query examples, see the [RoaringBitmap API reference and usage examples](docs/en/RoaringBitmap_api_reference.md).

## 6. Documentation Navigation

- **[HyperLogLog API reference and usage examples](docs/en/hyperloglog_api_reference.md)** - Cardinality estimation interfaces, usage examples, and testing methods
- **[StaticMultimap API reference and usage examples](docs/en/static_multimap_api_reference.md)** - Multimap interfaces, usage examples, and testing methods

- **[API reference and usage examples](docs/en/api_reference.md)** - Detailed API interface descriptions, parameter descriptions, and usage examples
- **[DynamicMap API reference and usage examples](docs/en/DynamicMap_api_reference.md)** - Dynamic scaling, insertion modes, and usage examples
- **[RoaringBitmap API reference and usage examples](docs/en/RoaringBitmap_api_reference.md)** - Roaring portable format, query interfaces, test and performance entries
- **[RoaringBitmap design](docs/en/RoaringBitmap_design.md)** - Data layout, parsing and validation, device query algorithms, and the test matrix
- **[DynamicMap design](docs/en/DynamicMap_design.md)** - Requirement background, the 8-interface list, growth and write design, the cross-sub-table query merge algorithm, and the verification matrix
- **[BloomFilter API reference and usage examples](docs/en/BloomFilter_api_reference.md)** - BloomFilter interfaces, constraints, stream semantics, and how to run
- **[StaticMultiset API reference and usage examples](docs/en/static_multiset_api_reference.md)** - Multiset interfaces, boundary constraints, and test entries
- **[Development guide](docs/en/development_guide.md)** - Environment setup, development guide, and performance tests
- **[How to add a performance test sample](tests/performance/HOW_TO_ADD_PERFORMANCE_TEST_en.md)** - Performance test framework, steps to add a sample, a complete example, and FAQ

## 7. Contributing

- **[Submit issues](https://gitcode.com/cann/ops-collections/issues)** - Report bugs, request new features, or propose improvements
- **[Contribute code](https://gitcode.com/cann/ops-collections/contribute)** - Feel free to fork the project and submit pull requests

## 8. More Resources

[CANN Community Edition documentation](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta2/index/index.html)

## 9. License
[CANN Open Software License Agreement Version 2.0](LICENSE)
