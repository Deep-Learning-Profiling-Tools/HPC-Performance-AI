"""backprop: Rodinia back-propagation, one training step of a 3-layer perceptron (level1/backprop/cuda;
params: input_layer_size = in; the hidden and output layers are fixed at hid = 16, out = 1:
facetrain.c:74 bpnn_create(layer_size, 16, 1), "16, 1 can not be changed"). WIDTH = HEIGHT = 16
(backprop.h:7-8), ETA = MOMENTUM = 0.3 are double literals (backprop.h:10-11).

ROI backprop_cuda.cu:86-190 (BEGIN_SYNC .. END_SYNC), all inside bpnn_train_cuda:
  host: three host buffers malloc'd, the (in+1) x (hid+1) input weights and previous weights flattened
        from the 2-D net (:87-98)
  cudaMalloc input_cuda, output_hidden_cuda, input_hidden_cuda, hidden_partial_sum (:100-103)
  upload input units, input weights (:121-122)
  bpnn_layerforward_CUDA <<<(1, in / 16), (16, 16)>>> (:126), cudaDeviceSynchronize (:133)
  partial sums (in / 16 x 16 floats) copied back (:141); host: the hidden units from the partial sums
        (hid x in / 16 adds, 16 exp, :143-150), the output layer, the errors and the hidden->output weight
        update (:153-156, backprop.c: all over the 17 hidden units and 1 output)
  cudaMalloc hidden_delta_cuda, input_prev_weights_cuda (:167-168)
  upload hidden delta, previous weights, input weights again (:170-172)
  bpnn_adjust_weights_cuda <<<(1, in / 16), (16, 16)>>> (:175)
  copy back input units, input weights (:188-189); END_SYNC (:190)
The device buffers are freed after the window (:201-206).

Kernels (backprop_cuda_kernel.cu): thread (tx, ty) of block by owns the weight w[r][tx + 1] of input row
r = 16 by + ty + 1, flat index 17 r + tx + 1 (:24 / :95; rows of 17 floats = 68 bytes, so the 16-float
row segments are not sector-aligned; 1088 bytes per block = 34 sectors: every block has the same
alignment). layerforward: tx == 0 loads input[r] (:33), every thread its weight (:37), one FMUL by the
input (:41), a 4-level tree over ty (FADD where ty % 2^i == 0: 8 + 4 + 2 + 1 rows of 16, :45-54), stores
its weight (:58), tx == 0 stores the partial sum (:74-76). adjust_weights (:101-102) in FP64 (the double
literals; SASS per thread: F2F, 2 DMUL + DFMA + DADD for w, then delta, ly, oldw RELOADED (they may alias
w) and 2 DMUL + DFMA for oldw), plus the 16 threads ty == 0 of block 0 for the bias row (:107-110: DMUL +
DFMA + DADD, then DMUL + DFMA).
"""
from workloads import contiguous_sectors

HID = 16           # facetrain.c:74
OUT = 1
W = 17             # hid + 1 floats per weight row


def n_in(p):
    return p["input_layer_size"]


def blocks(p):
    return n_in(p) // 16                       # num_blocks = in / 16, backprop_cuda.cu:81


def _sectors(elems):
    """Distinct 32-byte sectors of a set of float indices (cudaMalloc base: 256-byte aligned)."""
    return len({4 * e // 32 for e in elems})


def _block_sectors():
    """Per block (all blocks align alike: 16 rows x 68 bytes = 34 sectors), per warp w = rows ty = 2w, 2w+1:
    (row-weight sectors, input / ly sectors). Block 0 is taken: r = ty + 1."""
    out = []
    for w in range(8):
        rows = (2 * w + 1, 2 * w + 2)
        wt = _sectors([W * r + tx + 1 for r in rows for tx in range(16)])
        inp = _sectors(list(rows))
        out.append((wt, inp))
    return out


BLOCK = _block_sectors()
# layerforward per block: input (tx == 0 lanes), weight load + store, partial-sum store (2 adjacent floats
# per warp, never straddling: by * 16 + ty with ty even first)
FWD_SECTORS = sum(inp + 2 * wt + 1 for wt, inp in BLOCK)
# adjust per block: delta[tx + 1] (bytes 4 .. 67: 3 sectors) twice, ly twice, oldw twice + store, w once + store
ADJ_SECTORS = sum(2 * 3 + 2 * inp + 5 * wt for wt, inp in BLOCK)
BIAS_SECTORS = 7 * contiguous_sectors(16, 4, 4)   # :108-109 (SASS): delta, oldw loaded twice, w once, w and oldw
#                                                   stored: 7 accesses of floats 1 .. 16 (bytes 4 .. 67, 3 sectors)

# device buffers, backprop_cuda.cu:100-103 and :167-168
ARRAYS = {
    "input": lambda p: 4 * (n_in(p) + 1),                 # input_cuda; ly of adjust_weights
    "output_hidden": lambda p: 4 * (HID + 1),             # allocated, passed, never touched by a kernel
    "weights": lambda p: 4 * (n_in(p) + 1) * W,           # input_hidden_cuda
    "partial_sum": lambda p: 4 * blocks(p) * 16,          # hidden_partial_sum
    "hidden_delta": lambda p: 4 * (HID + 1),
    "prev_weights": lambda p: 4 * (n_in(p) + 1) * W,      # input_prev_weights_cuda
}
ALLOCS = ["input", "output_hidden", "weights", "partial_sum", "hidden_delta", "prev_weights"]

KERNELS = {
    "bpnn_layerforward_CUDA": {
        "where": "level1/backprop/cuda/backprop_cuda_kernel.cu:12-78, launched at backprop_cuda.cu:126",
        "launches": lambda p: 1,
        "blocks": blocks,
        "ops": {"mul32": lambda p: 256 * blocks(p),                 # :41, every thread
                "add32": lambda p: 16 * (8 + 4 + 2 + 1) * blocks(p)},  # :49-50, the predicated tree FADDs
        "global_B": lambda p: 32 * FWD_SECTORS * blocks(p),
        "reads": ["input", "weights"],          # rows 1 .. in of both (row 0 / column 0 skipped: 68 bytes / row)
        "writes": ["weights", "partial_sum"],
    },
    "bpnn_adjust_weights_cuda": {
        "where": "level1/backprop/cuda/backprop_cuda_kernel.cu:81-113, launched at backprop_cuda.cu:175",
        "launches": lambda p: 1,
        "blocks": blocks,
        # per thread 4 DMUL + 2 DFMA + 1 DADD (:101-102); the 16 bias threads 2 DMUL + 2 DFMA + 1 DADD
        "ops": {"mul64": lambda p: 256 * blocks(p) * 4 + 16 * 2,
                "fma64": lambda p: 256 * blocks(p) * 2 + 16 * 2,
                "add64": lambda p: 256 * blocks(p) + 16},
        "global_B": lambda p: 32 * (ADJ_SECTORS * blocks(p) + BIAS_SECTORS),
        "reads": ["hidden_delta", "input", "weights", "prev_weights"],
        "writes": ["weights", "prev_weights"],
    },
}

ROI = {
    "sync_calls": lambda p: 2,           # :133 cudaDeviceSynchronize, the END_SYNC marker (:190)
    "memcpy_calls": lambda p: 8,
    # :121 input, :122 weights, :170 hidden delta, :171 previous weights, :172 weights
    "copy_h2d_count": lambda p: 5,
    "copy_h2d_B": lambda p: 4 * ((n_in(p) + 1) * (1 + 3 * W) + (HID + 1)),
    # :141 partial sums, :188 input units, :189 weights
    "copy_d2h_count": lambda p: 3,
    "copy_d2h_B": lambda p: 4 * (blocks(p) * 16 + (n_in(p) + 1) * (1 + W)),
    "copy_d2h_first_touch": lambda p: [4 * blocks(p) * 16],   # partial_sum malloc'd in the ROI (backprop_cuda.cu:89), never written before :141
    "free_calls": lambda p: 0,           # cudaFree at :201-206, after the window
}

# Host work inside the window outside the CUDA calls (nsys: 57 - 64 % of the ROI). With hid = 16 fixed every
# host loop scales with in alone, so one term carries them all (two terms over in would be collinear).
HOST = {"weights_flattened": lambda p: (n_in(p) + 1) * W}
HOST_WHERE = {
    "weights_flattened": "backprop_cuda.cu:92-98: (in + 1) x (hid + 1) iterations, each copying a weight and a "
                         "previous weight from the 2-D net rows (alloc_2d_dbl, backprop.c:80-97: one malloc per "
                         "row) into the two fresh host buffers of :87-88 (96 % of the host time); the same term "
                         "absorbs the partial-sum reduction (:143-150: hid x in / 16 adds, also ~in) and the "
                         "constant work of :153-156 (17 hidden units, 1 output)",
}
