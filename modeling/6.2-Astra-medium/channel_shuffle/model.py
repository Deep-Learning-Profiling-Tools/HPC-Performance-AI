#!/usr/bin/env python3
"""Wall-time model for one registered channel_shuffle CUDA ROI.

Source paths below are relative to level1/channel_shuffle. CMakeLists.txt
links cuda/main.cu and cuda/impl/default.cu into channel_shuffle_cuda.
inputs.yaml selects one layout and (N,C) per process. cuda/impl/impl.h
defines the host-to-host impl_run interface.

In main(), host malloc, X generation, Y poisoning and cudaFree(0) (context
setup) precede HPCPERF_ROI_BEGIN_SYNC. The timed while loop completes one
successful impl_run. The device-error check, impl_release, golden capture,
optional CPU reference and memcmp follow HPCPERF_ROI_END_SYNC.

In impl_run the default stream orders upload, repeat shuffles of unchanged
X, and download. The synchronous download waits for Y and returns it to the
host before either cudaFree. Sum the dependent stages once; that wait is
already represented by kernel time. Approximate exposed launch overhead as
additive (repeat=1 throughout the registry). host_us covers residual scalar
driver/wrapper work and any in-window marker overhead. No CPU tensor loop is
timed. End-to-end pageable copy slopes include host staging and its internal
overlap with DMA. Their intercept is separate. Device allocation/free times
are warm-context effective costs per call at the selected allocation size.

For small inputs fixed CUDA API costs can dominate. As area grows, compare
the two copy slopes with the slowest kernel resource below. Slow host links
favor transfer-bound execution; faster links expose the many short NHWC
blocks or streaming bandwidth in NCHW. Effective bandwidth can change when
tensors fit in cache. Calibrate slopes at the relevant size and use
uncontended rates for each resource. All defaults are illustrative.
"""

import argparse
import json
import math
from typing import NamedTuple


class Workload(NamedTuple):
    layout: str
    batch: int       # images
    channels: int    # channels per image
    group: int       # channel groups
    width: int       # pixels
    height: int      # pixels
    repeat: int      # launches


INPUTS = {
    f"{layout}-n1-c32-g2-w{side}-h{side}-rep1":
        Workload(layout, 1, 32, 2, side, side, 1)
    for layout in ("nhwc", "nchw")
    for side in (224, 512, 888)
}
DEFAULT_INPUT = "nhwc-n1-c32-g2-w224-h224-rep1"


def kernel_seconds(w, hw):
    """One launch, excluding startup. Counts follow cuda/impl/default.cu.

    E elements imply E FP32 loads and E FP32 stores, zero FP arithmetic.
    K=C/G. Output channel c reads channel (c%G)*K+c/G (integer division).
    Work and addresses are independent of the values in X. Use useful bytes
    and effective bandwidth (cache/transaction effects folded into rate).

    ChannelShuffleNHWCKernel<float,32>: each block has 256 threads, with
    just 32 performing each loop body. One shared store and load per element,
    one __syncthreads per block. Each active output index needs a quotient,
    remainder, multiply and add. ChannelShuffleNCHWKernel<float,false>:
    each block spans up to 256 contiguous pixels of one output plane. The
    quotient and remainder use blockIdx.z and are uniform within the block;
    only in-range lanes copy. Both layouts have contiguous global accesses.

    Model a steady-state kernel as max(resource demand / resource rate).
    Layout-specific block throughput aggregates scheduling, address and
    control instructions, and (NHWC) barrier cost for these block shapes.
    Calibrate in millions of completed blocks/s under compute/issue limits;
    it avoids assuming a particular compiler expansion of div/mod. The max
    approximates pipelining across blocks; it assumes a saturated grid.
    """
    area = w.width * w.height
    elements = w.batch * w.channels * area
    traffic = 2 * 4 * elements
    global_seconds = traffic / hw.device_gbps * 1e-9
    if w.layout == "nhwc":
        blocks = w.batch * area
        shared_seconds = traffic / hw.shared_gbps * 1e-9
        return max(global_seconds, shared_seconds,
                   blocks / hw.nhwc_mblocks_s * 1e-6)
    blocks = w.batch * w.channels * ((area + 255) // 256)
    return max(global_seconds, blocks / hw.nchw_mblocks_s * 1e-6)


def predict_seconds(w, hw):
    """Two device buffers of B bytes, one B-byte transfer each way."""
    size = 4 * w.batch * w.channels * w.width * w.height
    upload = hw.copy_us * 1e-6 + size / hw.h2d_gbps * 1e-9
    download = hw.copy_us * 1e-6 + size / hw.d2h_gbps * 1e-9
    allocation = 2 * hw.malloc_us * 1e-6
    release = 2 * hw.free_us * 1e-6
    shuffle = w.repeat * (hw.launch_us * 1e-6 + kernel_seconds(w, hw))
    return hw.host_us * 1e-6 + allocation + upload + shuffle + download + release


def main():
    parser = argparse.ArgumentParser(
        description="Predict CUDA ROI seconds. Hardware defaults are illustrative, unmeasured.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default=DEFAULT_INPUT,
                        help="registered workload")
    parser.add_argument("--variant", choices=("default",), default="default",
                        help="CUDA implementation")
    rates = [
        ("h2d-gbps", 20, "pageable upload throughput in decimal GB/s"),
        ("d2h-gbps", 18, "pageable download throughput in decimal GB/s"),
        ("device-gbps", 1000, "aggregate useful global load/store GB/s"),
        ("shared-gbps", 5000, "aggregate useful shared load/store GB/s"),
        ("nhwc-mblocks-s", 500, "NHWC issue-limited throughput in million blocks/s"),
        ("nchw-mblocks-s", 500, "NCHW issue-limited throughput in million blocks/s"),
    ]
    costs = [
        ("malloc-us", 12, "microseconds per device allocation"),
        ("free-us", 8, "microseconds per device free"),
        ("copy-us", 4, "fixed microseconds per cudaMemcpy"),
        ("launch-us", 5, "exposed submission and startup microseconds per kernel"),
        ("host-us", 1, "residual microseconds per timed host loop/configuration"),
    ]
    for name, default, help_text in rates + costs:
        parser.add_argument("--" + name, type=float, default=default, help=help_text)
    args = parser.parse_args()
    for name, _, _ in rates + costs:
        value = getattr(args, name.replace("-", "_"))
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{name} requires a finite nonnegative number")
    for name, _, _ in rates:
        if getattr(args, name.replace("-", "_")) == 0:
            parser.error(f"--{name} requires a positive rate")
    seconds = predict_seconds(INPUTS[args.input], args)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("hardware parameters exceed the numeric range of the model")
    print(json.dumps(dict(input=args.input, variant=args.variant,
                          predicted_seconds=seconds), allow_nan=False))


if __name__ == "__main__":
    main()
