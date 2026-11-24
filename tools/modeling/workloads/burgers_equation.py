"""burgers_equation: HeCBench 2-D viscous Burgers equation, explicit FTCS stencil on doubles
(level1/burgers_equation/cuda/main.cu, kernels in common/kernels.h; params: dim_x = x, dim_y = y, steps).
Row-major grid, idx(i, j) = i x + j (kernels.h:1), i the row (y), j the column (x); four device arrays
of x y doubles from cudaMalloc (256-byte aligned).

ROI (Level 1 rule, main.cu:109-160, BEGIN_SYNC .. END_SYNC): cudaMalloc u_new, v_new, u, v (:111-120), the
four initial fields uploaded (:122-125), cudaDeviceSynchronize (:137), per step (:140-151)
  core    <<<(ceil((x-2)/16), ceil((y-2)/16)), (16, 16)>>>   interior points 1 <= i <= y-2, 1 <= j <= x-2
  bound_h <<<ceil(x / 256), 256>>>                           rows 0 and y-1 of u_new, v_new
  bound_v <<<ceil(y / 256), 256>>>                           columns 0 and x-1 of u_new, v_new
  update  <<<ceil(x y / 256), 256>>>                         u = u_new, v = v_new
(grids main.cu:128-135), cudaDeviceSynchronize (:153), u and v copied back (:158-159), END_SYNC (:160); the
cudaFrees (:251-254) follow the window.

FLOPs, core (kernels.h:19-29), per interior point, all FP64: the coefficients nu dt / dx^2, nu dt / dy^2,
dt / dx, dt / dy (3 multiplies, 4 divisions) and the products (dt/dx) u and (dt/dy) v appear in both
statements and are computed once (the pointers are __restrict__; the SASS of the CUDA 13.2 sm_100 build has
exactly 4 MUFU.RCP64H division sequences on the main path); per statement 2 * u (compiled as u + u), 6 adds /
subtracts and 4 multiply-adds: 7 mul + 12 add + 8 fma + 4 div per point (SASS: 5 DMUL + 14 DADD + 8 DFMA
outside the divisions). The FP64 division is a reciprocal-and-refinement sequence whose FLOPs are the
compiler's (SASS fast path: 7 DFMA + 1 DMUL = 15 FP64, plus 2 FP32 of the fast-path test: workloads.COMPILER
div64 / div64_fp32, measured on this kernel). bound_h, bound_v, update: no floating point.

global_B (32 B x distinct sectors per warp-level access, read from the SASS: core 10 loads + 2 stores, update
2 + 2, bound_* 4 stores). A core warp is two half-rows of 16 threads (lane = tx + 16 ty); per active half-row
the access of row r = i + di, columns j0 + dj .. (j0 = 16 bx + 1) touches the sectors of its active doubles;
two half-rows never share a sector (rows are 8 x >= 256 bytes apart).

Footprint (2026-11-03 counters): core reads u and v whole (the interior and its one-point halo cover every
sector) and writes the interior of u_new, v_new: 1.001 x; update reads u_new, v_new and writes u, v: 1.000 x.
bound_h and bound_v read no array: their flushed DRAM reads are the code fetch (~3 KB per launch, bound_h)
and, for bound_v's 8-byte stores into 4 y distinct sectors per launch, 12 KB (y = 8100) / 74 KB (y = 16200)
per launch that the footprint does not derive (fills of partially written sectors, unverified).
"""
from workloads import ceil_div, contiguous_sectors


def X(p):
    return p["dim_x"]


def Y(p):
    return p["dim_y"]


def st(p):
    return p["steps"]


def grouped_sectors(count, group, elem, start_byte):
    """Sectors of `count` consecutive elements of `elem` bytes starting at `start_byte`, accessed by warp-level
    instructions of `group` consecutive elements each (the last one partial)."""
    full, tail = divmod(count, group)
    step = group * elem
    period = 1
    while (period * step) % 32:
        period += 1
    per = [contiguous_sectors(group, elem, (start_byte + k * step) % 32) for k in range(period)]
    q, r = divmod(full, period)
    tot = q * sum(per) + sum(per[:r])
    if tail:
        tot += contiguous_sectors(tail, elem, (start_byte + full * step) % 32)
    return tot


# device buffers (bytes), main.cu:111-120: four x y-double fields
ARRAYS = {a: (lambda p: 8 * X(p) * Y(p)) for a in ("u_new", "v_new", "u", "v")}
ALLOCS = ["u_new", "v_new", "u", "v"]


def interior(p):
    return (X(p) - 2) * (Y(p) - 2)


def core_grid(p):
    return ceil_div(X(p) - 2, 16) * ceil_div(Y(p) - 2, 16)


# core's accesses (di, dj, count): u, v at the point (2 loads) and u_new, v_new (2 stores); u, v at j+1,
# j-1, i+1, i-1 (2 loads each), kernels.h:19-29
CORE_ACCESSES = ((0, 0, 4), (0, 1, 2), (0, -1, 2), (1, 0, 2), (-1, 0, 2))


def core_sectors(p):
    """One launch: per interior row i, the half-rows of 16 threads (the last block column partial) of every
    access."""
    x, y = X(p), Y(p)
    assert x >= 32, "half-rows of different rows assumed to touch disjoint sectors"
    tot = 0
    for i in range(1, y - 1):
        for di, dj, cnt in CORE_ACCESSES:
            tot += cnt * grouped_sectors(x - 2, 16, 8, 8 * ((i + di) * x + 1 + dj))
    return tot


def bound_h_sectors(p):
    """Per thread i < x: u_new and v_new stored in rows 0 and y-1, 32 consecutive doubles per warp."""
    x, y = X(p), Y(p)
    return 2 * (grouped_sectors(x, 32, 8, 0) + grouped_sectors(x, 32, 8, 8 * (y - 1) * x))


KERNELS = {
    "core": {
        "where": "level1/burgers_equation/common/kernels.h:3-31, launched at cuda/main.cu:142",
        "launches": st,
        "blocks": lambda p: st(p) * core_grid(p),
        "units": lambda p: st(p) * interior(p),          # one interior point per active thread
        "ops": {"mul64": lambda p: 7 * st(p) * interior(p),
                "add64": lambda p: 12 * st(p) * interior(p),
                "fma64": lambda p: 8 * st(p) * interior(p),
                "div64": lambda p: 4 * st(p) * interior(p)},
        "global_B": lambda p: st(p) * 32 * core_sectors(p),
        "reads": ["u", "v"],
        "writes": {"u_new": lambda p: 8 * interior(p), "v_new": lambda p: 8 * interior(p)},
    },
    "bound_h": {
        "where": "level1/burgers_equation/common/kernels.h:33-47, launched at cuda/main.cu:145",
        "launches": st,
        "blocks": lambda p: st(p) * ceil_div(X(p), 256),
        "ops": {},
        "global_B": lambda p: st(p) * 32 * bound_h_sectors(p),
        "reads": [],
        "writes": {"u_new": lambda p: 16 * X(p), "v_new": lambda p: 16 * X(p)},     # rows 0 and y-1
        "footprint_note": "reads no array: the flushed DRAM reads (~3 KB per launch) are the kernel's code fetch",
    },
    "bound_v": {
        "where": "level1/burgers_equation/common/kernels.h:49-63, launched at cuda/main.cu:147",
        "launches": st,
        "blocks": lambda p: st(p) * ceil_div(Y(p), 256),
        "ops": {},
        # per thread j < y four stores to columns 0 and x-1 of row j: rows are 8 x bytes apart, so every
        # thread's double is a sector of its own (x >= 4)
        "global_B": lambda p: st(p) * 32 * 4 * Y(p),
        "reads": [],
        "writes": {"u_new": lambda p: 16 * Y(p), "v_new": lambda p: 16 * Y(p)},     # columns 0 and x-1
        "footprint_note": "reads no array: the flushed DRAM reads (12 KB per launch at y = 8100, 74 KB at y = 16200) "
                          "are the code fetch plus traffic of the 8-byte stores into 4 y partially written sectors",
    },
    "update": {
        "where": "level1/burgers_equation/common/kernels.h:65-78, launched at cuda/main.cu:150",
        "launches": st,
        "blocks": lambda p: st(p) * ceil_div(X(p) * Y(p), 256),
        "ops": {},
        # u_new, v_new loaded and u, v stored, 32 consecutive doubles per warp
        "global_B": lambda p: st(p) * 32 * 4 * grouped_sectors(X(p) * Y(p), 32, 8, 0),
        "reads": ["u_new", "v_new"],
        "writes": ["u", "v"],
    },
}

ROI = {"sync_calls": lambda p: 3,        # cudaDeviceSynchronize (main.cu:137, :153) and END_SYNC's (:160)
       "memcpy_calls": lambda p: 6,      # uploads :122-125, u and v back :158-159
       "copy_h2d_count": lambda p: 4, "copy_h2d_B": lambda p: 4 * 8 * X(p) * Y(p),
       "copy_d2h_count": lambda p: 2, "copy_d2h_B": lambda p: 2 * 8 * X(p) * Y(p),
       "copy_d2h_first_touch": lambda p: [8 * X(p) * Y(p)] * 2,   # du, dv malloc'd (main.cu:75-76), never written
       "free_calls": lambda p: 0}        # cudaFree (:251-254) after the window
