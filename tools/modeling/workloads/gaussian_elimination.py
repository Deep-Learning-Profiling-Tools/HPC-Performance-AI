"""gaussian_elimination: Rodinia Gaussian elimination without pivoting, FP32, one Fan1 + Fan2 launch pair
per column (level1/gaussian_elimination/cuda/gaussian.cu; params: n = Size). MAXBLOCKSIZE 512 and
BLOCK_SIZE_XY 4 (gaussian.cu:23-42, no RD_WG_SIZE defined by the build). Row-major n x n matrices a, m and
the vector b from cudaMalloc.

ROI (Level 1 rule) gaussian.cu:161-188, three windows: BEGIN_SYNC (:161) .. EXCLUDE_BEGIN_SYNC (:386),
EXCLUDE_END (:390) .. EXCLUDE_BEGIN (:175), EXCLUDE_END (:186) .. END_SYNC (:188):
  host InitPerRun: m = 0 (n^2 stores, :162 -> :280-285)
  ForwardSub (:332-391): cudaMalloc m, a, b (:338-342), upload m, a, b (:345-347), then for t = 0 .. n-2
  (:370-376)
    Fan1 <<<ceil(n / 512), 512>>>          threads g < R = n-1-t: m[t+1+g][t] = a[t+1+g][t] / a[t][t]
    cudaDeviceSynchronize
    Fan2 <<<(n/4, n/4), (4, 4)>>>          (grid ceil(n/4) per axis, :362) threads x < R, y < C = n-t:
                                           a[t+1+x][t+y] -= m[t+1+x][t] a[t][t+y]; the threads with y == 0
                                           also b[t+1+x] -= m[t+1+x][t] b[t]
    cudaDeviceSynchronize
  then m, a, b copied back (:383-385); the cudaFree calls are excluded (:386-390, EXCLUDE_BEGIN_SYNC's
  synchronize is inside the window)
  host BackSub: back substitution, n (n-1) / 2 fmas (:188 -> :398-412)
FLOPs: Fan1 one FP32 division per active thread (sum over t: n(n-1)/2); Fan2 one fma per active thread
(sum_t R C = sum_{k=1}^{n-1} k (k+1)) plus one per row for b (n(n-1)/2). The division's FLOPs are
COMPILER["div32"] (the SASS has the same 5-FFMA fast path as lud) as long as the operands keep the FCHK
fast path (normal, not extreme magnitudes: data, holds for the registered matrices).

global_B (SASS: Fan1 2 LDG + 1 STG; Fan2 3 LDG + 1 STG, then for y == 0 another 3 LDG + 1 STG, m reloaded):
Fan1: a[t][t] is one sector per active warp, a[t+1+g][t] and m[t+1+g][t] one sector per thread (rows 4 n
>= 32 bytes apart). Fan2: a 4 x 4 block is one warp of 16 lanes (lane = tx + 4 ty), tx the row, ty the
column; with n a multiple of 8 every row starts 32-byte aligned, so a row's run of active columns touches
S(by) sectors whatever the row: a[row][col] load + store R x S, a[t][t+y] once per warp (the 4 rows share
the address) ceil(R/4) x S, m[row][t] one sector per active row and block column (R x ceil(C/4)); the y == 0
lanes (block column 0) reload m (R), load b[t] (1 per warp) and load + store b[t+1+x] (runs of 4).

Footprint (flushed DRAM reads, counted in whole 128-byte lines: after the flush a 4-byte read of a matrix
row costs 128 bytes of DRAM, as Fan1's one element per row shows): Fan1 reads a[t][t] and one element of
each of the R rows below it, R + 1 lines; Fan2 reads the trailing rows t .. n-1 of a from column t on,
the R elements m[t+1 ..][t] (one line each) and b[t ..]. Both kernels also fetch a constant few KB per
launch beyond the data (the code and constant bank after the flush; Fan1: 4.72 - 4.79 KB per launch at
all three inputs, Fan2: 2.2 - 4.2 KB): within 5 % for Fan2, but 36 % / 7 % / 1.8 % of Fan1's data at
n = 208 / 1024 / 4096 (footprint_note).

Per-unit instructions: Fan2's unit is a warp with work (ceil(R/4) ceil(C/4) per launch; the other blocks
exit after the bounds checks). Fan1's unit is a warp with work (ceil(R/32) per launch), but its launches
also run 16 ceil(n/512) - ceil(R/32) idle warps (10 SASS instructions against 42 for a working warp), a
share that is large at n = 208 (one block, at most 7 working warps of 16) and small at 1024 / 4096: its
instructions per unit are not expected to be constant across the inputs (no single unit of this registry
format makes them so).
"""
from workloads import ceil_div, contiguous_sectors, sum_squares

TB1 = 512          # MAXBLOCKSIZE, gaussian.cu:30
B2 = 4             # BLOCK_SIZE_XY, gaussian.cu:41


def n(p):
    return p["n"]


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


def fan1_sectors(p):
    return sum(ceil_div(R, 32) + 2 * R for R in range(1, n(p)))


def fan2_sectors(p):
    N = n(p)
    assert N % 8 == 0, "rows assumed to start 32-byte aligned (4 n a multiple of 32)"
    tot = 0
    for t in range(N - 1):
        R, C = N - 1 - t, N - t
        nbx, nby = ceil_div(R, B2), ceil_div(C, B2)
        S = grouped_sectors(C, B2, 4, 4 * t)          # a row's columns t .. n-1 in runs of 4 per block column
        tot += 2 * R * S + nbx * S + R * nby          # a[row][col] load + store, a[t][col], m[row][t]
        tot += R + nbx + 2 * grouped_sectors(R, B2, 4, 4 * (t + 1))   # y == 0: m reload, b[t], b[t+1+x]
    return tot


def fan2_active_blocks(p):
    N = n(p)
    return sum(ceil_div(N - 1 - t, B2) * ceil_div(N - t, B2) for t in range(N - 1))


LINE = 128         # DRAM bytes per touched line after the flush (module docstring)


def lines(start, end):
    """128-byte lines touched by the byte range [start, end) (cudaMalloc bases are line-aligned)."""
    return -(-end // LINE) - start // LINE


def fan1_read_lines(p):
    return sum(R + 1 for R in range(1, n(p)))                 # a[t][t] + one line per row below


def fan2_read_lines(p):
    N = n(p)
    tot = 0
    for t in range(N - 1):
        R = N - 1 - t
        if N % 32 == 0:                                       # every row starts line-aligned
            rows = (R + 1) * (N // 32 - t // 32)
        else:
            rows = sum(lines(4 * (N * r + t), 4 * (N * r + N)) for r in range(t, N))
        tot += rows + R + lines(4 * t, 4 * N)                 # a rows t .. n-1, m[t+1 ..][t], b[t ..]
    return tot


# device buffers, gaussian.cu:338-342, all cudaMalloc'd inside the ROI
ARRAYS = {"m": lambda p: 4 * n(p) ** 2, "a": lambda p: 4 * n(p) ** 2, "b": lambda p: 4 * n(p)}
ALLOCS = ["m", "a", "b"]

KERNELS = {
    "Fan1": {
        "where": "level1/gaussian_elimination/cuda/gaussian.cu:295-302, launched at :371",
        "launches": lambda p: n(p) - 1,
        "blocks": lambda p: (n(p) - 1) * ceil_div(n(p), TB1),
        "units": lambda p: sum(ceil_div(R, 32) for R in range(1, n(p))),     # warps with an active thread
        # every launched warp pays the index computation and bound check; warps with an active thread add
        # the division and the loads / store (gaussian.cu:295-302)
        "inst_terms": {"warps_launched": lambda p: (n(p) - 1) * ceil_div(n(p), TB1) * (TB1 // 32),
                       "active_warps": lambda p: sum(ceil_div(R, 32) for R in range(1, n(p)))},
        "ops": {"div32": lambda p: n(p) * (n(p) - 1) // 2},
        "global_B": lambda p: 32 * fan1_sectors(p),
        "read_B": lambda p: LINE * fan1_read_lines(p),
        "write_B": lambda p: LINE * sum(range(1, n(p))),           # m[t+1 ..][t], one line per row
        "footprint_note": "a constant 4.72 - 4.79 KB per launch beyond the R + 1 data lines (code and "
                          "constant bank after the flush, 160 SASS instructions): 36 % of the data at n = 208, "
                          "7 % at 1024, 1.8 % at 4096",
    },
    "Fan2": {
        "where": "level1/gaussian_elimination/cuda/gaussian.cu:309-325, launched at :373",
        "launches": lambda p: n(p) - 1,
        "blocks": lambda p: (n(p) - 1) * ceil_div(n(p), B2) ** 2,
        "units": fan2_active_blocks,                                         # blocks (= warps) with work
        "ops": {"fma32": lambda p: sum_squares(n(p) - 1) + n(p) * (n(p) - 1)},
        "global_B": lambda p: 32 * fan2_sectors(p),
        "read_B": lambda p: LINE * fan2_read_lines(p),
    },
}

ROI = {"sync_calls": lambda p: 2 * (n(p) - 1) + 2,     # :372 and :374 per column, EXCLUDE_BEGIN_SYNC (:386), END_SYNC (:188)
       "memcpy_calls": lambda p: 6,
       "copy_h2d_count": lambda p: 3, "copy_h2d_B": lambda p: 4 * (2 * n(p) ** 2 + n(p)),   # :345-347 m, a, b
       "copy_d2h_count": lambda p: 3, "copy_d2h_B": lambda p: 4 * (2 * n(p) ** 2 + n(p)),   # :383-385
       "free_calls": lambda p: 0}                         # cudaFree :387-389 inside the EXCLUDE block
