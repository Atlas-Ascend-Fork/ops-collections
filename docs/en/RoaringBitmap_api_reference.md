# RoaringBitmap API Reference and Usage Examples

## Function Description

`aclco::RoaringBitmap` is a read-only compressed bitmap container for the Ascend 950PR&950DT products, implemented with reference to `cuco::experimental::roaring_bitmap`. The container parses the Roaring portable serialization on the host side, copies the raw bytes and query metadata to the device, and uses an AIV SIMT kernel to batch-check whether keys exist.

Supported:

- `uint32_t` and `uint64_t` keys.
- Array, bitset, and run containers in the 32-bit portable format.
- High 32-bit buckets and nested 32-bit bitmaps in the 64-bit portable format.
- Synchronous `Contains` and asynchronous `ContainsAsync`.
- `Size`, `Empty`, `Data`, `SizeBytes`, `GetAllocator`, `Ref`.

Frozen serialization is not supported, and the container is not responsible for generating a serialized bitmap from a key array.

## Type Definitions

```cpp
#include "roaring_bitmap.h"

using Bitmap32 = aclco::RoaringBitmap<uint32_t>;
using Bitmap64 = aclco::RoaringBitmap<uint64_t>;
```

Full template parameters:

```cpp
template <typename Key,
          typename Extent = aclco::Extent<size_t>,
          typename Allocator = aclco::DefaultAllocator<uint8_t>>
class RoaringBitmap;
```

`Key` can only be `uint32_t` or `uint64_t`. The `ValueType` of the custom allocator must be `uint8_t`, and it must provide `Allocate(size_t)` and `Deallocate(uint8_t*)`.

## Construction and Destruction

```cpp
explicit RoaringBitmap(void const* bitmap,
                       Allocator const& allocator = {},
                       aclrtStream stream = nullptr);

RoaringBitmap(void const* bitmap,
              size_t bitmapBytes,
              Allocator const& allocator = {},
              aclrtStream stream = nullptr);
```

| Parameter | Location | Description |
|------|------|------|
| `bitmap` | Host | Start address of the serialized Roaring bitmap |
| `bitmapBytes` | Host | Length of the input buffer, used for full boundary validation |
| `allocator` | Host | Allocator for device byte storage |
| `stream` | Host | ACL stream used by the H2D copy |

The overload that takes only `bitmap` aligns with the cuCollections interface; the parser derives the length from the format itself, and the caller must ensure that the data is complete and trusted. Files, networks, or other external inputs should use the overload with `bitmapBytes`.

The constructor synchronizes the specified stream before returning, so the host input buffer can be released after the call returns. The container cannot be copied but can be moved. Before destruction, all asynchronous operations using the container must have completed.

## Contains

```cpp
void Contains(void const* keys,
              void* outputValues,
              Extent keyNum,
              aclrtStream stream) const;

void ContainsAsync(void const* keys,
                   void* outputValues,
                   Extent keyNum,
                   aclrtStream stream) const;
```

| Parameter | Location | Description |
|------|------|------|
| `keys` | Device | `Key[keyNum]` query array |
| `outputValues` | Device | `bool[keyNum]` output array |
| `keyNum` | Host | Number of queries |
| `stream` | Host | Stream on which the kernel runs |

`Contains` synchronizes the stream before returning; `ContainsAsync` only submits the kernel. When `keyNum == 0`, `keys` and `outputValues` may be `nullptr`.

## State Interfaces

```cpp
uint64_t Size() const noexcept;
bool Empty() const noexcept;
uint8_t const* Data() const noexcept;
uint64_t SizeBytes() const noexcept;
Allocator GetAllocator() const;
RoaringBitmapRef<Key> Ref() const noexcept;
```

- `Size()`: The number of keys in the bitmap.
- `Empty()`: Whether the bitmap contains no keys.
- `Data()`: Start address of the serialized bytes on the device side.
- `SizeBytes()`: Length of the serialized bytes, excluding the internal query metadata.
- `Ref()`: A non-owning device query view that supports single-key `Contains`.

## Usage Example

```cpp
#include <acl/acl.h>

#include <cstdint>
#include <fstream>
#include <vector>

#include "roaring_bitmap.h"

int main()
{
    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    {
        std::ifstream file("bitmapwithruns.bin", std::ios::binary | std::ios::ate);
        size_t bitmapBytes = static_cast<size_t>(file.tellg());
        std::vector<uint8_t> serialized(bitmapBytes);
        file.seekg(0);
        file.read(reinterpret_cast<char*>(serialized.data()), bitmapBytes);

        aclco::RoaringBitmap<uint32_t> bitmap(
            serialized.data(), serialized.size(), {}, stream);

        std::vector<uint32_t> hostKeys{0, 1000, 12345};
        uint32_t* deviceKeys = nullptr;
        bool* deviceOutput = nullptr;
        aclrtMalloc(reinterpret_cast<void**>(&deviceKeys),
                    hostKeys.size() * sizeof(uint32_t), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(reinterpret_cast<void**>(&deviceOutput),
                    hostKeys.size() * sizeof(bool), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMemcpyAsync(deviceKeys, hostKeys.size() * sizeof(uint32_t),
                         hostKeys.data(), hostKeys.size() * sizeof(uint32_t),
                         ACL_MEMCPY_HOST_TO_DEVICE, stream);

        bitmap.Contains(deviceKeys, deviceOutput,
                        aclco::Extent<size_t>{hostKeys.size()}, stream);

        std::vector<uint8_t> hostOutput(hostKeys.size());
        aclrtMemcpy(hostOutput.data(), hostOutput.size(),
                    deviceOutput, hostOutput.size(), ACL_MEMCPY_DEVICE_TO_HOST);

        aclrtFree(deviceOutput);
        aclrtFree(deviceKeys);
    } // Destroy the bitmap before tearing down the ACL runtime.

    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
}
```

## Functional Tests

Build and run the self-generated format cases:

```sh
bash scripts/build.sh -b
bash scripts/build.sh -r --test-name roaring_bitmap
```

The build automatically generates RoaringFormatSpec compatibility test data and compiles the data directory into the test program. No environment variables need to be set manually before running:

```sh
./build_cmake/ccec_build/tests/collection_tests_roaring_bitmap_contains_test
```

The directory requires:

- `bitmapwithoutruns.bin`
- `bitmapwithruns.bin`
- `portable_bitmap64.bin`

`bitmapwithruns.bin` is used for U32 data, and `portable_bitmap64.bin` is used for U64 data. The binary test data is not committed to the code repository; it is generated by the build process into `tests/testdata`, and the test program loads it automatically.

## Performance Tests

The RoaringBitmap performance cases are integrated in the same way as DynamicMap, StaticMap, and StaticSet under `tests/performance/*/perf_*.cpp`. With `BUILD_PERFORMANCE` enabled, CMake generates three executables:
`roaring_bitmap_perf_create`, `roaring_bitmap_perf_destroy`, and `roaring_bitmap_perf_contains`:

```sh
bash scripts/build.sh -p
./build/performance/roaring_bitmap/roaring_bitmap_perf_contains
```

The performance cases read the official Roaring portable data files and cover construction, destruction, and Contains. The directory requires:

- `bitmapwithruns.bin`
- `portable_bitmap64.bin`

Performance results follow the performance framework output; construction, destruction, and Contains run as separate cases. The binary test data is generated automatically during the performance build and loaded automatically by the executables.
