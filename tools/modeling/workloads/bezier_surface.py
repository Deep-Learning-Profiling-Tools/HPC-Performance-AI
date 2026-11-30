"""bezier_surface: Bezier surface of (NI + 1) x (NJ + 1) control points evaluated on an n x n grid, one
thread per output row (level1/bezier_surface/cuda/main.cu, FLOAT = float; params: n. Defaults the
registered inputs do not change: work-group size 256 and input size NI = NJ = 3 (main.cu:86-88; the
inputs pass only -f and -n)).

ROI (Level 1 rule, main.cu:308-335, BEGIN_SYNC .. END_SYNC): cudaMalloc d_in, d_out (:316-317), the 16
control points uploaded (:319), cudaDeviceSynchronize (:324), one launch of BezierGPU on ceil(n / 256)
blocks of 256 threads (:321-322, :327), cudaDeviceSynchronize (:329), the surface copied back (:334),
END_SYNC (:335); the cudaFrees (:355-356) follow the window.
Thread i < n (:271) loops over the n points j of its row (:274): mu = j / (n - 1), then for every
(ki, kj) the blend factors (BezierBlend, :213-237: loops of multiplications and divisions and two
pow() calls) and out += inp[ki][kj] * bi * bj on x, y, z (:283-285); one XYZ store per point (:288).

FLOPs: pow (float overload, library code), IEEE divisions and the blend loops: "compiled", per unit =
one output point (n^2 per launch).

Global sectors, from the SASS of build/bezier_surface/cuda/bezier_surface_cuda (cuobjdump, nvcc 13.2,
sm_100): the only loads are three LDG.E (x, y, z) inside the kj loop, at the warp-uniform address
inp + 12 (ki (NJ + 1) + kj): 1 sector each, 3 (NI + 1)(NJ + 1) per point and active warp (a warp whose
lanes all have i >= n has exited). The stores are three STG.E per point (x, y, z of outp[i n + j]);
lanes are rows 12 n bytes apart, so every active lane touches its own sector.

Footprint: the launch reads only the 192-byte control-point array. Its flushed DRAM reads are 18.7 KB at
n = 300 (the kernel's 11.9 KB of SASS fetched after the flush, plus parameters) and 12.8 MB at n = 8192, where
the 805 MB surface streams through the L2 in 4-byte partial-sector stores (each lane writes 12 B per point into
its own row); the 12.8 MB (1.6 % of the surface) are not derived here (unverified: fills of sectors evicted
while partially written).
"""
from workloads import ceil_div

WG = 256      # work_group_size, main.cu:86
NI = NJ = 3   # in_size_i, in_size_j, main.cu:88


def n(p):
    return p["n"]


# device buffers (bytes), main.cu:313-317
ARRAYS = {"inp": lambda p: 12 * (NI + 1) * (NJ + 1), "outp": lambda p: 12 * n(p) * n(p)}
ALLOCS = ["inp", "outp"]


def loads_sectors(p):
    return ceil_div(n(p), 32) * n(p) * 3 * (NI + 1) * (NJ + 1)


def store_sectors(p):
    assert 12 * n(p) >= 32, "lanes in distinct sectors needs rows at least one sector apart"
    return 3 * n(p) * n(p)


KERNELS = {
    "BezierGPU": {
        "where": "level1/bezier_surface/cuda/main.cu:262-291, launched at :327",
        "launches": lambda p: 1,
        "blocks": lambda p: ceil_div(n(p), WG),
        # FLOPs are thread-level and scale with n^2 points; warp-level instructions with the active warps
        # x points (ceil(n / 32) n): at n = 300 the last warp of the row has 12 of 32 lanes
        "units": lambda p: n(p) * n(p),
        "warp_units": lambda p: ceil_div(n(p), 32) * n(p),
        "ops": "compiled",
        "global_B": lambda p: 32 * (loads_sectors(p) + store_sectors(p)),
        "reads": ["inp"],
        "writes": ["outp"],
        "footprint_note": "the launch reads only the 192-byte control points; flushed DRAM reads are the kernel's "
                          "11.9 KB of SASS + parameters at n = 300 (18.7 KB) and 12.8 MB at n = 8192, where the 805 MB "
                          "surface streams through the L2 in partial-sector stores (not derived)",
    },
}

ROI = {"sync_calls": lambda p: 3,      # cudaDeviceSynchronize (:324, :329) and END_SYNC's (:335)
       "memcpy_calls": lambda p: 2,    # control points up (:319), surface back (:334)
       "copy_h2d_count": lambda p: 1, "copy_h2d_B": lambda p: 12 * (NI + 1) * (NJ + 1),
       "copy_d2h_count": lambda p: 1, "copy_d2h_B": lambda p: 12 * n(p) * n(p),
       "copy_d2h_first_touch": lambda p: [12 * n(p) * n(p)],   # gpu_out malloc'd (main.cu:296), never written
       "free_calls": lambda p: 0}      # cudaFree (:355-356) after the window
