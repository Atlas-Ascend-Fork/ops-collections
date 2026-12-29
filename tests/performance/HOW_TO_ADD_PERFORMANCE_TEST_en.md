# How to Add a Performance Test Sample

This document describes in detail how to add a new performance test sample under the `tests/performance/static_map` directory.

---

## Contents

1. [Test Framework Overview](#test-framework-overview)
2. [Steps to Add a Test Sample](#steps-to-add-a-test-sample)
3. [Complete Example](#complete-example)
4. [Common Utility Functions](#common-utility-functions)
5. [Test Parameter Description](#test-parameter-description)
6. [FAQ](#faq)

---

## Test Framework Overview

The performance test framework is based on the following core components:

### Core Components

- **`TestResult`**: Test result structure, containing CPU time, device time, and iteration count
- **`TestStatistics`**: Test statistics, containing the mean, standard deviation, and other statistics
- **`PerformanceTestsRegister`**: Test register, responsible for managing test functions and parameters
- **`PerformanceTestsRegisterManager`**: Test manager, responsible for running all registered tests

### Automatic Statistics

The framework automatically performs the following operations:
- Multiple test iterations (up to 50)
- Computes the mean CPU time, mean device time, and standard deviation of device time
- Stops iterating when the relative standard deviation (RSD) of device time indicates stable results
- Outputs detailed test statistics

### Test Execution Flow

1. The framework iterates over test parameter combinations
2. For each parameter combination, calls `SETUP_FUNC` to set up the test environment
3. Calls `FUNC_PTR` to run the test; the test function obtains the previously set data from the static context
4. Repeats the execution multiple times to obtain statistics

---

## Steps to Add a Test Sample

### Step 1: Create the test file

Create a new `.cpp` file under the `tests/performance/static_map/` directory, named `perf_<operation>.cpp`.

For example: `perf_count.cpp`

**Important**: All test code must be placed inside the `namespace aclco::test` namespace to avoid function naming conflicts.

### Step 2: Define the test context structure

Define a template structure to hold the test context data (including the ACL stream, device buffers, the map object, and so on):

```cpp
namespace aclco::test {

template <typename K, typename V, int BucketSize>
struct CountTestContext {
    AclStreamGuard streamGuard;
    aclrtStream stream;
    std::optional<map_factory::StaticMapT<K, V, BucketSize, map_factory::DefaultProbing<K>, aclco::EqualTo<K>>> map;
    // Add other required members...
};

}
```

### Step 3: Define the context accessor function

Define a static function to obtain the context instance:

```cpp
namespace aclco::test {

template <typename K, typename V, int BucketSize>
CountTestContext<K, V, BucketSize>& GetContext() {
    static CountTestContext<K, V, BucketSize> ctx;
    return ctx;
}

}
```

### Step 4: Write the setup function

Write the setup function, which receives the parameters and initializes the test environment:

```cpp
namespace aclco::test {

template <typename K, typename V, int BucketSize>
void SetupCountTest(int numKeys, double loadFactor, int seed, std::string keyDistribution)
{
    auto& ctx = GetContext<K, V, BucketSize>();
    ctx.stream = ctx.streamGuard.stream;

    using Key = K;
    using Value = V;
    constexpr int BS = BucketSize;

    auto sent = MakeDefaultSentinels<Key, Value>();
    auto capacity = static_cast<size_t>(numKeys / loadFactor);
    ctx.map = map_factory::MakeStaticMap<Key, Value, BS, map_factory::DefaultProbing<Key>>(capacity, sent, ctx.stream);
    
    // Prepare test data and save it to the context
    auto hostPairs = MakeExamples<Key, Value>(seed, numKeys, sent, keyDistribution);
    ctx.hostPairs = hostPairs;
    
    // Prepare device buffers
    ctx.dPairs = DeviceBuffer<aclco::Pair<K, V>>(hostPairs.size());
    ctx.dPairs.CopyFromHostAsync(hostPairs.data(), hostPairs.size(), ctx.stream);

    // Perform the preparatory operations (such as inserting data)
    ctx.map->Clear(ctx.stream);
    ctx.map->Insert(static_cast<void*>(ctx.dPairs.Data()),
                    aclco::Extent<std::size_t>(hostPairs.size()), ctx.stream);
}

}
```

### Step 5: Write the test function

Write the test function, which takes no arguments and obtains the data from the static context:

```cpp
namespace aclco::test {

template <typename K, typename V, int BucketSize>
TestResult TestCount()
{
    auto& ctx = GetContext<K, V, BucketSize>();

    // Timing logic
    auto start = std::chrono::high_resolution_clock::now();
    
    // Perform the operation to be measured here, using the data in the context
    size_t count = ctx.map->Count(ctx.stream);
    
    auto end = std::chrono::high_resolution_clock::now();
    double cpuTimeUs = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();

    // Return the test result
    return TestResult(cpuTimeUs, cpuTimeUs, 0);
}

}
```

### Step 6: Register the test case

Use the `REGISTER_PERFORMANCE_TEST` macro to register the test function and the setup function:

```cpp
// Arguments: test name, test function pointer, setup function pointer, parameter type list
REGISTER_PERFORMANCE_TEST(count_case_1, (TestCount<uint32_t,uint32_t,12>), (SetupCountTest<uint32_t,uint32_t,12>), int, double, int, std::string);
REGISTER_PERFORMANCE_TEST(count_case_2, (TestCount<uint64_t,uint64_t,12>), (SetupCountTest<uint64_t,uint64_t,12>), int, double, int, std::string);
```

### Step 7: Register the test parameters

Use the `REGISTER_PERFORMANCE_ARGS` macro to register the test parameters:

```cpp
// Arguments: test name, parameter group name, parameter value list, parameter type list
REGISTER_PERFORMANCE_ARGS(count_case_1, "count_uint32",
    (std::initializer_list<std::tuple<int,double,int,std::string>>{
        {500, 0.5, 200, "uniform"},
        {200, 0.5, 200, "uniform"}
    }),
    int, double, int, std::string);

REGISTER_PERFORMANCE_ARGS(count_case_2, "count_uint64",
    (std::initializer_list<std::tuple<int,double,int,std::string>>{
        {500, 0.5, 200, "uniform"},
        {200, 0.5, 200, "uniform"}
    }),
    int, double, int, std::string);
```


## Complete Example

The following is a complete `perf_clear.cpp` example:

```cpp
#include "../performance_test_framework.h"

namespace aclco::test {

template <typename K, typename V, int BucketSize>
struct CountTestContext {
    AclStreamGuard streamGuard;
    aclrtStream stream;
    std::optional<map_factory::StaticMapT<K, V, BucketSize, map_factory::DefaultProbing<K>, aclco::EqualTo<K>>> map;
};

template <typename K, typename V, int BucketSize>
CountTestContext<K, V, BucketSize>& GetContext() {
    static CountTestContext<K, V, BucketSize> ctx;
    return ctx;
}

template <typename K, typename V, int BucketSize>
void SetupCountTest(int numKeys, double loadFactor, int seed, std::string keyDistribution)
{
    auto& ctx = GetContext<K, V, BucketSize>();
    ctx.stream = ctx.streamGuard.stream;

    using Key = K;
    using Value = V;
    constexpr int BS = BucketSize;

    auto sent = MakeDefaultSentinels<Key, Value>();
    auto capacity = static_cast<size_t>(numKeys / loadFactor);
    ctx.map = map_factory::MakeStaticMap<Key, Value, BS, map_factory::DefaultProbing<Key>>(capacity, sent, ctx.stream);
    
    auto hostPairs = MakeExamples<Key, Value>(seed, numKeys, sent, keyDistribution);
    auto dPairs = DeviceBuffer<aclco::Pair<K, V>>(hostPairs.size());
    dPairs.CopyFromHostAsync(hostPairs.data(), hostPairs.size(), ctx.stream);

    ctx.map->Clear(ctx.stream);
    ctx.map->Insert(static_cast<void*>(dPairs.Data()),
                    aclco::Extent<std::size_t>(hostPairs.size()), ctx.stream);
}

template <typename K, typename V, int BucketSize>
TestResult TestCount()
{
    auto& ctx = GetContext<K, V, BucketSize>();

    auto start = std::chrono::high_resolution_clock::now();
    
    size_t count = ctx.map->Count(ctx.stream);
    
    auto end = std::chrono::high_resolution_clock::now();
    double cpuTimeUs = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();

    return TestResult(cpuTimeUs, cpuTimeUs, 0);
}

REGISTER_PERFORMANCE_TEST(count_case_1, (TestCount<uint32_t,uint32_t,12>), (SetupCountTest<uint32_t,uint32_t,12>), int, double, int, std::string);
REGISTER_PERFORMANCE_TEST(count_case_2, (TestCount<uint64_t,uint64_t,12>), (SetupCountTest<uint64_t,uint64_t,12>), int, double, int, std::string);

REGISTER_PERFORMANCE_ARGS(count_case_1, "count_uint32",
    (std::initializer_list<std::tuple<int,double,int,std::string>>{
        {500, 0.5, 200, "uniform"},
        {200, 0.5, 200, "uniform"}
    }),
    int, double, int, std::string);

REGISTER_PERFORMANCE_ARGS(count_case_2, "count_uint64",
    (std::initializer_list<std::tuple<int,double,int,std::string>>{
        {500, 0.5, 200, "uniform"},
        {200, 0.5, 200, "uniform"}
    }),
    int, double, int, std::string);

}
```

---

## Common Utility Functions

**Note**: The following code examples assume that you are inside the `namespace aclco::test` namespace.

### ACL resource management

```cpp
AclStreamGuard streamGuard;
auto stream = streamGuard.stream;
```

### Data generation

```cpp
auto sent = MakeDefaultSentinels<Key, Value>();

auto hostPairs = MakeExamples<Key, Value>(seed, numKeys, sent, keyDistribution);
```

### Device memory management

```cpp
// Create a device buffer
DeviceBuffer<aclco::Pair<Key, Value>> dPairs(hostPairs.size());

// Copy from host to device (asynchronous)
dPairs.CopyFromHostAsync(hostPairs.data(), hostPairs.size(), stream);

// Copy from device to host (asynchronous)
dPairs.CopyToHostAsync(hostPairs.data(), hostPairs.size(), stream);

// Synchronize the stream
Sync(stream);
```

### Map creation

```cpp
// Create a StaticMap
auto map = map_factory::MakeStaticMap<Key, Value, BS, map_factory::DefaultProbing<Key>>(capacity, sent, stream);
```

## Test Parameter Description

### Parameter types

| Parameter | Type | Description |
|------|------|------|
| `numKeys` | `int` | Number of keys |
| `loadFactor` | `double` | Load factor (0.0 - 1.0) |
| `seed` | `int` | Random seed |
| `keyDistribution` | `std::string` | Key distribution type ("uniform", "normal", and so on) |

### Load factor description

- **Low load factor (0.3 - 0.5)**: More free space; insertion is fast but space utilization is low
- **Medium load factor (0.5 - 0.7)**: Balances performance and space utilization
- **High load factor (0.7 - 0.9)**: High space utilization but may increase collisions

### Key distribution types

- `"uniform"`: Uniform distribution
- `"normal"`: Normal distribution
- `"zipfian"`: Zipfian distribution
- `"exponential"`: Exponential distribution

---

## FAQ

### Q1: How do I change the number of test iterations?

**A**: Change the `max_iters` constant in `performance_test_framework.h`:

```cpp
const int max_iters = 50;  // Change to the desired count
```

### Q2: How do I change the stability criterion?

**A**: Change the threshold in the `ShouldStopIteration` function in `performance_test_framework.h`:

```cpp
if (relStd < 0.005) {  // Change 0.005 to the desired threshold
    stopReason = "Stable (<0.5% RSD)";
    return true;
}
```

### Q3: How do I add multiple parameter groups?

**A**: Call `REGISTER_PERFORMANCE_ARGS` multiple times:

```cpp
REGISTER_PERFORMANCE_ARGS(count_case_1, "small_data",
    (std::initializer_list<std::tuple<int,double,int,std::string>>{
        {100, 0.5, 200, "uniform"}
    }),
    int, double, int, std::string);

REGISTER_PERFORMANCE_ARGS(count_case_1, "large_data",
    (std::initializer_list<std::tuple<int,double,int,std::string>>{
        {10000, 0.7, 300, "normal"}
    }),
    int, double, int, std::string);
```

### Q4: How do I test different bucket sizes?

**A**: Register multiple test cases:

```cpp
REGISTER_PERFORMANCE_TEST(count_case_8, (TestCount<uint64_t,uint64_t,8>), (SetupCountTest<uint64_t,uint64_t,8>), int, double, int, std::string);
REGISTER_PERFORMANCE_TEST(count_case_12, (TestCount<uint64_t,uint64_t,12>), (SetupCountTest<uint64_t,uint64_t,12>), int, double, int, std::string);
REGISTER_PERFORMANCE_TEST(count_case_16, (TestCount<uint64_t,uint64_t,16>), (SetupCountTest<uint64_t,uint64_t,16>), int, double, int, std::string);
```
