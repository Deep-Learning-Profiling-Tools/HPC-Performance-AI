"""histogram: CUB histogram example, shared- vs global-memory atomics, three pixel genres
(level1/histogram/cuda/histogram_compare.cu, histogram_{smem,gmem}_atomics.h; params: width = W,
height = H, iterations = it; default 1920 x 1080 at histogram_compare.cu:629-630).

TestGenres (:547-599) runs TestMethods for uchar1 (1 active channel), uchar4 and float4 (3 active
channels, the same <1024, 3, 256> accum instantiation). ROI (Level 1 rule): per genre three BEGIN_SYNC ..
END_SYNC entries, nine in all.
  set-up (TestMethods :494-510)   cudaMalloc d_pixels (:498), the image uploaded (:499), cudaMalloc d_hist
                                  (:508)
  smem, gmem (RunTest :438-448, called at :519-522)   `it` calls of run_*_atomics (:439-442), then the
                                  C x 256-bin histogram copied back (:447)
The golden poison of d_hist (cudaMemset + cudaDeviceSynchronize, :434-435) precedes each variant entry, the
cudaFrees of d_pixels / d_hist (:538-539) follow the genre. Each run_*_atomics call
(histogram_smem_atomics.h:115-161, histogram_gmem_atomics.h:104-150) does cudaGetDeviceProperties, cudaMalloc
of the 256 x 1024-int partial histograms (smem :136 / gmem :125), and launches
  histogram_*_atomics <<<(16, 16), (32, 4)>>>  256 blocks; x strides 512 columns, y 64 rows, so every pixel
                                             is visited exactly once per launch
  histogram_*_accum   <<<ceil(256 C / 128), 128>>>  2 (C = 1) or 6 (C = 3) blocks, one bin per thread
                                             summing the 256 partial histograms (n = 256 blocks)
then a GpuTimer whose ElapsedMillis calls cudaEventSynchronize (test_util.h:742-747; smem :156 / gmem :145)
and cudaFree of the partial histograms (smem :158 / gmem :147).
The template instantiations of one kernel name are summed (features.launch_shapes keys by name).

FLOPs: only the float4 decode (histogram_compare.cu:40-52) multiplies each of the 3 active samples by
256.0f (3 FMUL per pixel in the SASS, nvcc 13.2 sm_100); the integer division of the loop bounds
(MUFU.RCP, F2I) is not a FLOP.

Footprint (2026-11-03 counters): the *_atomics kernels read the genre's image once per launch (W H x 1, 4, 16
bytes; 1.0004 x) and write the C x 256 bins of each block's partial histogram (the gmem variant zeroes them
and adds with global atomics, which allocate the zeroed lines in the L2: no DRAM read); the *_accum kernels
read the 256 x 256 C partial counts (1.007 x) and write the C x 256 bins of d_hist.
"""

GENRES = ((1, 1), (3, 4), (3, 16))     # (active channels, 32-byte sectors per warp-level pixel load)
PARTS = 1024
BLOCKS = 256                           # (16, 16) grid


def it(p):
    return p["iterations"]


# device buffers (bytes): per genre the image (histogram_compare.cu:498) and its C x 256-bin histogram (:508);
# the 256 x 1024-int partial histograms cudaMalloc'd and cudaFree'd in every run_*_atomics call
ARRAYS = {"pixels.uchar1": lambda p: 1 * pixels(p), "pixels.uchar4": lambda p: 4 * pixels(p),
          "pixels.float4": lambda p: 16 * pixels(p),
          "hist.uchar1": lambda p: 4 * 256, "hist.uchar4": lambda p: 4 * 3 * 256, "hist.float4": lambda p: 4 * 3 * 256,
          "part_hist": lambda p: 4 * BLOCKS * PARTS}
ALLOCS = {"pixels.uchar1": lambda p: 1, "pixels.uchar4": lambda p: 1, "pixels.float4": lambda p: 1,
          "hist.uchar1": lambda p: 1, "hist.uchar4": lambda p: 1, "hist.float4": lambda p: 1,
          "part_hist": lambda p: 2 * 3 * it(p)}                # smem :136 / gmem :125, once per call
FREES = {"part_hist": lambda p: 2 * 3 * it(p)}                  # the partial histograms, smem :158 / gmem :147


def image_B(p):
    """The three genres' images, W H x (1 + 4 + 16) bytes: what one launch per genre reads."""
    return sum(s for _, s in GENRES) * pixels(p)          # 32 B sectors per 32-pixel load = bytes per pixel


def partial_B(p):
    """The C x 256 bins of the 256 blocks' partial histograms, over the three genres (C = 1, 3, 3)."""
    return sum(4 * BLOCKS * 256 * c for c, _ in GENRES)


def pixels(p):
    return p["width"] * p["height"]


def atomics_load_sectors(p):
    """Per launch over the three genres: every warp (32 consecutive columns of one row, base 32-pixel
    aligned when W is a multiple of 32) loads 32 pixels of 1, 4 or 16 bytes."""
    assert p["width"] % 32 == 0, "warps straddle image rows: the load sector count assumes they do not"
    return sum(pixels(p) // 32 * s for _, s in GENRES)


def accum_sectors_per_launch(c):
    """8 C warps (all active: the grid covers exactly 256 C bins) each load in[i + 1024 j] for j < 256
    (32 consecutive ints, 4 sectors) and store out[i] (4 sectors)."""
    return 8 * c * (256 * 4 + 4)


def accum(name, lines, launch_line):
    return {
        "where": f"level1/histogram/cuda/histogram_{name}_atomics.h:{lines}, launched at :{launch_line}",
        "launches": lambda p: 3 * it(p),
        "blocks": lambda p: it(p) * sum(-(-256 * c // 128) for c, _ in GENRES),
        "ops": {},                                  # unsigned int adds
        "global_B": lambda p: it(p) * 32 * sum(accum_sectors_per_launch(c) for c, _ in GENRES),
        "read_B": lambda p: it(p) * partial_B(p),            # in[i + 1024 j], i < 256 C, j < 256
        "write_B": lambda p: it(p) * sum(4 * 256 * c for c, _ in GENRES),
    }


KERNELS = {
    "histogram_smem_atomics": {
        "where": "level1/histogram/cuda/histogram_smem_atomics.h:30-89, launched at :144",
        "launches": lambda p: 3 * it(p),
        "blocks": lambda p: 3 * it(p) * BLOCKS,
        # 256 blocks loop over W H / 256 pixels each: the pixel is the unit of work
        "units": lambda p: 3 * it(p) * pixels(p),
        # a fixed cost per block (bin zeroing, the partial-histogram store) plus the pixel loop, 32 pixels per
        # warp-iteration
        "inst_terms": {"blocks": lambda p: 3 * it(p) * BLOCKS, "pixel_warps": lambda p: 3 * it(p) * pixels(p) / 32},
        "ops": {"mul32": lambda p: it(p) * 3 * pixels(p)},           # float4 genre only
        # the pixel loads, and per block the C x 256 bins stored to the block's partial histogram
        # (out + 1024 g, 32 consecutive ints per warp store: 32 C sectors per block); smem atomics are not
        # global accesses
        "global_B": lambda p: it(p) * 32 * (atomics_load_sectors(p)
                                            + BLOCKS * sum(32 * c for c, _ in GENRES)),
        "read_B": lambda p: it(p) * image_B(p),
        "write_B": lambda p: it(p) * partial_B(p),
    },
    "histogram_smem_accum": accum("smem", "92-107", 150),
    "histogram_gmem_atomics": {
        "where": "level1/histogram/cuda/histogram_gmem_atomics.h:30-75, launched at :133",
        "launches": lambda p: 3 * it(p),
        "blocks": lambda p: 3 * it(p) * BLOCKS,
        "units": lambda p: 3 * it(p) * pixels(p),
        # a fixed cost per block (bin zeroing, the partial-histogram store) plus the pixel loop, 32 pixels per
        # warp-iteration
        "inst_terms": {"blocks": lambda p: 3 * it(p) * BLOCKS, "pixel_warps": lambda p: 3 * it(p) * pixels(p) / 32},
        "ops": {"mul32": lambda p: it(p) * 3 * pixels(p)},           # float4 genre only
        # no global_B: the pixel loads and the zeroing stores are exact, but each pixel's C atomicAdds go to
        # global memory (REDG) at bins set by the random image (RandomBits, test_util.h:480): the distinct
        # sectors per warp-level atomic follow the data
        "read_B": lambda p: it(p) * image_B(p),
        "write_B": lambda p: it(p) * partial_B(p),
    },
    "histogram_gmem_accum": accum("gmem", "78-95", 139),
}

ROI = {"sync_calls": lambda p: 3 * (1 + 2 * (it(p) + 1)),   # per genre the set-up END_SYNC (:510); per variant one
                                                          # cudaEventSynchronize per call + END_SYNC (:448)
       "memcpy_calls": lambda p: 3 * (1 + 2),              # per genre the image up (:499), the histogram back twice (:447)
       "copy_h2d_count": lambda p: 3, "copy_h2d_B": image_B,
       "copy_d2h_count": lambda p: 6, "copy_d2h_B": lambda p: 2 * sum(4 * 256 * c for c, _ in GENRES),
       "free_calls": lambda p: 2 * 3 * it(p)}              # the partial histograms, once per call (smem :158 / gmem :147)
