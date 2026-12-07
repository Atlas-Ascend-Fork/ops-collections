# HyperLogLog API and Usage Examples

`aclco::HyperLogLog<Key>` is a cardinality estimation container that holds a device sketch. `Key` supports `int32_t` and `int64_t`.

## Usage Examples

```cpp
#include "hyperloglog.h"

auto hll = aclco::HyperLogLog<int64_t>::CreateWithSketchSizeKB(32, stream);
hll.Add(deviceKeys, aclco::Extent<std::size_t>(count), stream);
uint64_t cardinality = hll.Estimate(stream);
hll.Merge(other, stream);
hll.Clear(stream);
```

## Interface Constraints

- `CreateWithSketchSizeKB` accepts 8, 16, 32, 64, 128, and 256 KiB.
- `CreateWithPrecision` accepts 13–18.
- `CreateWithStandardDeviation` selects the smallest supported precision that satisfies `1.04/sqrt(2^p) <= standardDeviation`; the parameter must be a positive finite number and must not exceed the capacity of a 256 KiB sketch.
- `Add` accepts the first address of a device array and the element count. Non-empty input must be aligned to `Key`, belong to a single ACL allocation block on the current device, and contain at least the specified number of valid elements of the same type.
- `Merge` requires both containers to have the same `Key`, precision, and device. The source container remains unchanged.
- `Clear`, `Add`, `Merge`, and `Estimate` complete the operations on the specified stream before returning. The caller is responsible for establishing dependencies between different streams and serializing operations on the same container.
- The container cannot be copied but supports moving. A moved-from object no longer holds a sketch.

Each register occupies 8 bits. `Add` uses xxhash64 with a seed of 0 to select the register and update the rank; `Merge` takes the maximum of the corresponding registers; `Estimate` applies the HLL++ correction and returns `uint64_t`. Except for the sketch, histogram, and fixed workspace, the implementation does not create device copies that scale with the input size.

`HyperLogLogRef<Key>` is a device reference that does not own storage. The caller must provide device storage that is aligned to `uint32_t`, zeroed, and contains at least `2^p` bytes, and must ensure that its lifetime covers all kernels that use the reference.

## Build and Test

After loading the target CANN environment, run:

```bash
bash scripts/build.sh -b
bash scripts/build.sh -r --test-name hyperloglog
bash scripts/build.sh -p
bash scripts/build.sh -rp
```

The functional tests consist of the six case groups required by the task attachment: Create, Destroy, Clear, Add, Merge, and Estimate. The performance tests use the 72 parameter combinations from the task attachment; the output unit is microseconds, which is converted to milliseconds for acceptance, and `measured latency <= benchmark latency / 0.4` is checked.
