"""ft: NPB-GPU 3-D FFT PDE solver, radix-2 Stockham FFTs on a NX x NY x NZ grid of dcomplex
(two doubles, common/npb-CPP.hpp:80) (level1/ft/cuda/ft.cu; params from the class header: NX, NY, NZ,
NTOTAL = NX NY NZ, MAXDIM, NITER_DEFAULT = niter, ft.cu:1449).

ROI (Level 1 rule, ft.cu:353-399; NPB FT times all of its operations, the input is the class): setup_gpu
(:354, :1457-1624: 8 cudaMalloc at :1614-1621), then the OpenMP section (:381-390, OMP_THREADS 3, :134,
:1623) whose three host threads run concurrently
  compute_indexmap_gpu (:384, :1143-1152)              the twiddle exponentials, one launch (:1147)
  compute_initial_conditions_gpu (:386, :1176-1203)    NZ seeds by host randlc (:1185-1192), uploaded
                                                       (:1195), one launch (:1197)
  fft_init_gpu (:388, :1268-1297)                      the cos / sin table on the host, uploaded (:1293)
and a cudaDeviceSynchronize (:390); one forward fft_gpu (:391), niter x (evolve_gpu, inverse fft_gpu,
checksum_gpu) (:392-396), the sums copied back (:398), HPCPERF_ROI_END_SYNC (:399). NPB's untimed
start-up pass over the whole problem (init_ui, index map, initial conditions, tables, one forward FFT) is
removed (:348-350): init_ui_gpu_kernel no longer runs at all. The arrays are freed after the window
(release_gpu :509, :1437-1446).
fft_gpu (ft.cu:1246-1266) runs cffts1, cffts2, cffts3 (forward) or 3, 2, 1 (inverse); each cfftsN
launches kernel_1 (copy / transpose into y0), kernel_2 (one thread per line: all log2(n) stages of the
line, then a copy back when log2(n) is odd) and kernel_3 (copy / transpose out), each followed by a
cudaDeviceSynchronize (ft.cu:526-550, 721-745, 912-936); evolve_gpu also synchronizes (:1227),
checksum_gpu does not.

Launch shapes (FT_THREADS_PER_BLOCK_ON_* of npbparams.hpp, the same in every class header; setup_gpu
ft.cu:1589-1602): cffts1 kernel_1 1024 threads, ceil(N / 1024) blocks; kernel_2 32, ceil(NY NZ / 32);
kernel_3 256, ceil(N / 256); cffts2 and cffts3 32 threads everywhere, kernel_2 over NX NZ resp. NX NY
lines; evolve ceil(N / 32) x 32; checksum ceil(1024 / 32) = 32 blocks of 32 (CHECKSUM_TASKS, :154);
compute_indexmap ceil(NTOTAL / 32) x 32; compute_initial_conditions ceil(NZ / 32) x 32 (one thread per
z plane).

FLOPs (exact, FP64). A line of n points has log2(n) stages of n/2 butterflies. cffts1 / cffts2 kernel_2
(ft.cu:581-687, 773-881): x11 +- x21 (4 adds), is * u.imag (1 mul: u is reloaded for every butterfly,
the stores may alias it), the complex product (2 mul + 2 fma). cffts3 kernel_2 (ft.cu:992-1038) negates
u.imag per i outside the butterfly loop (folded into the fma operands), so 4 adds, 2 mul, 2 fma. These
per-butterfly counts are also what cuobjdump -sass shows in the class A, B and C builds: every unrolled
butterfly body of cffts1 / cffts2 kernel_2 has 4 DADD, 3 DMUL, 2 DFMA, of cffts3 kernel_2 4, 2, 2.
evolve (:1233-1244): 2 mul per point. checksum (:1112-1141): a 31-step complex tree per block of 32
(62 adds), then thread 0 divides both sums by NTOTAL, which nvcc compiles to a multiply by 2^-k
(NTOTAL is a power of two in every class); the double atomicAdd is not an FP instruction.
compute_initial_conditions (:1205-1215): each thread runs vranlc_device (:1822-1845) for 2 NX numbers on
each of the NY rows of its plane, 6 mul + 5 fma per number (SASS of the A, B and C builds: the loop body
makes 4 numbers with 24 DMUL, 20 DFMA; the multiplier's split a1 / a2 is folded at compile time), so
12 mul + 10 fma per point. compute_indexmap (:1154-1174): exp(AP (ii^2 + kj2)) per point, the library exp:
"compiled" (SASS: 1 DMUL for AP x, then the fast path of exp with 1 DADD + 14 DFMA = 30 FP64 FLOPs per
point; the slow path is for |x| > ~708, while |AP (ii^2 + kj2)| <= 4e-5 x 3 (N/2)^2 < 8 here).

global_B is not given for the FFT kernels, evolve and checksum: every dcomplex access is two 8-byte
accesses (.real, .imag) 16 bytes apart and the cffts1 copies are strided transposes; not derived. It is
given for the two set-up kernels: compute_indexmap stores one double per thread, 32 consecutive per warp
(8 sectors); compute_initial_conditions loads its seed (32 consecutive doubles per warp, 8 sectors) and
stores every number with an STG.64 whose 32 lanes lie in 32 different planes (32 sectors per warp
store, 2 NTOTAL thread stores).
units: butterflies for the kernel_2 launches (a block does 32 lines whose length differs by class);
random numbers (2 NTOTAL) for compute_initial_conditions (a thread does a whole plane); blocks (default)
for the copies, evolve, checksum and compute_indexmap.

Footprint: the copies, evolve and compute_initial_conditions read their arrays once (match within 0.1 %).
kernel_2 reads y0 and the table, but every stage passes over the line data again through global memory
and the 2 x NTOTAL x 16 B of y0 / y1 exceed the L2 in every class, so its DRAM reads are log2(n) (+ 1 for
the copy back when log2(n) is odd) passes (footprint_note). checksum gathers 1024 elements (256 / 512
distinct), compute_indexmap reads nothing: their footprints are smaller than the ~3 KB each launch reads
after the flush, and every isolated miss fetches a whole 128-byte line (footprint_note).
"""
from functools import lru_cache

from workloads import ceil_div

CHECKSUM_TASKS = 1024           # ft.cu:154
T = 32                          # FT_THREADS_PER_BLOCK_ON_{COMPUTE_INDEXMAP, COMPUTE_INITIAL_CONDITIONS, CHECKSUM, ...}


def N(p):
    return p["NX"] * p["NY"] * p["NZ"]


def niter(p):
    return p["NITER_DEFAULT"]


def ffts(p):
    """fft_gpu calls in the ROI: the forward one and one inverse per iteration."""
    return 1 + niter(p)


def log2(n):
    assert n > 0 and n & (n - 1) == 0, "the Stockham FFT here needs a power of two"
    return n.bit_length() - 1


def butterflies(p, axis):
    """Butterflies of one cfftsN kernel_2 launch: lines x log2(n) stages x n/2."""
    n = p[axis]
    lines = N(p) // n
    return lines * log2(n) * (n // 2)


def cplx_B(p):
    return 16 * p["NTOTAL"]


# device buffers (bytes), ft.cu:1604-1611
ARRAYS = {"sums": lambda p: 16 * (niter(p) + 1), "starts": lambda p: 8 * p["NZ"], "twiddle": lambda p: 8 * p["NTOTAL"],
          "u": lambda p: 16 * p["MAXDIM"], "u0": cplx_B, "u1": cplx_B, "y0": cplx_B, "y1": cplx_B}
ALLOCS = ["sums", "starts", "twiddle", "u", "u0", "u1", "y0", "y1"]     # cudaMalloc'd in setup_gpu (:1614-1621)


def passes_note(axis):
    return ("every stage of a line passes over y0 / y1 in global memory, and the 2 x NTOTAL x 16 B ping-pong "
            "exceeds the 126.5 MiB L2 in every class: the flushed DRAM reads are log2(" + axis + ") passes "
            "over the data, + 1 for the copy back when log2(" + axis + ") is odd (class A cffts1: 8 x 134 MB "
            "= 1.06 GB per launch)")


def copy(threads, src):
    """A copy / transpose of the whole grid: reads src once, writes NTOTAL dcomplex (y0, or u1 / u0)."""
    return {"launches": ffts, "blocks": lambda p: ffts(p) * ceil_div(N(p), threads), "ops": {},
            "reads": [src], "write_B": lambda p: ffts(p) * cplx_B(p)}


def fft_line(axis, lines_of, mul):
    return {"launches": ffts,
            "blocks": lambda p: ffts(p) * ceil_div(lines_of(p), 32),
            "units": lambda p: ffts(p) * butterflies(p, axis),
            "ops": {"add64": lambda p: ffts(p) * 4 * butterflies(p, axis),
                    "mul64": lambda p: ffts(p) * mul * butterflies(p, axis),
                    "fma64": lambda p: ffts(p) * 2 * butterflies(p, axis)},
            # y0 and the twiddle table entries 1 .. n-1 of the axis (u[ku + i], ku = 2^(m-l), i < ku)
            "reads": {"y0": "all", "u": lambda p: 16 * p[axis]}, "writes": ["y0", "y1"],
            "footprint_note": passes_note(axis)}


def checksum_mul(p):
    log2(p["NTOTAL"])                    # a power of two: the division compiles to one DMUL
    return niter(p) * 32 * 2


@lru_cache(maxsize=None)
def _checksum_sectors(nx, ny, nz):
    """32-byte sectors of the u1 elements q + r NX + s NX NY, q = j % NX, r = 3 j % NY, s = 5 j % NZ,
    j = 1 .. 1024 (ft.cu:1116-1122); a dcomplex is 16-byte aligned, inside one sector."""
    return len({((j % nx) + (3 * j % ny) * nx + (5 * j % nz) * nx * ny) * 16 // 32
                for j in range(1, CHECKSUM_TASKS + 1)})


W = "level1/ft/cuda/ft.cu:"
KERNELS = {
    "cffts1_gpu_kernel_1": dict(copy(1024, "u1"), where=W + "563-574, launched at :523"),
    "cffts1_gpu_kernel_2": dict(fft_line("NX", lambda p: p["NY"] * p["NZ"], 3), where=W + "581-687, launched at :534"),
    "cffts1_gpu_kernel_3": dict(copy(256, "y0"), where=W + "696-707, launched at :547"),
    "cffts2_gpu_kernel_1": dict(copy(32, "u1"), where=W + "758-766, launched at :718"),
    "cffts2_gpu_kernel_2": dict(fft_line("NY", lambda p: p["NX"] * p["NZ"], 3), where=W + "773-881, launched at :729"),
    "cffts2_gpu_kernel_3": dict(copy(32, "y0"), where=W + "890-898, launched at :742"),
    "cffts3_gpu_kernel_1": dict(copy(32, "u1"), where=W + "1047-1055, launched at :909"),
    "cffts3_gpu_kernel_2": dict(fft_line("NZ", lambda p: p["NX"] * p["NY"], 2),
                                where=W + "1062-1078 (cfftz / fftz2 :951-1038), launched at :920"),
    # kernel_3 of the forward cffts3 writes u0 (fft_gpu(1, u1, u0)), of the inverse ones u1
    "cffts3_gpu_kernel_3": dict(copy(32, "y0"), where=W + "1087-1095, launched at :933"),
    "evolve_gpu_kernel": {
        "where": W + "1233-1244, launched at :1223",
        "launches": niter, "blocks": lambda p: niter(p) * ceil_div(p["NTOTAL"], 32),
        "ops": {"mul64": lambda p: niter(p) * 2 * p["NTOTAL"]},
        "reads": ["u0", "twiddle"], "writes": ["u0", "u1"],
    },
    "checksum_gpu_kernel": {
        "where": W + "1112-1141, launched at :1102",
        "launches": niter, "blocks": lambda p: niter(p) * ceil_div(CHECKSUM_TASKS, 32),
        "ops": {"add64": lambda p: niter(p) * 32 * 2 * 31, "mul64": checksum_mul},
        # the gathered u1 elements; sums[iteration] (one sector) through the atomics
        "reads": {"u1": lambda p: 32 * _checksum_sectors(p["NX"], p["NY"], p["NZ"]), "sums": lambda p: 32},
        "writes": {"sums": lambda p: 32},
        "footprint_note": "1024 gathered elements, 256 (A) / 512 (B, C) distinct, one sector each: after the "
                          "flush every miss fetches its whole 128-byte line and the launch reads ~3 KB of its "
                          "own, 36 / 69 KB measured against 8 / 16 KB of sectors (= 128 B per element + 3 KB)",
    },
    "compute_indexmap_gpu_kernel": {
        "where": W + "1154-1174, launched at :1147 (compute_indexmap_gpu, :384)",
        "launches": lambda p: 1, "blocks": lambda p: ceil_div(p["NTOTAL"], T),
        "ops": "compiled",                           # exp (library): 30 FP64 FLOPs per point in the SASS
        "global_B": lambda p: 8 * p["NTOTAL"],       # one STG.64 per thread, 8 sectors per warp
        "reads": [], "writes": ["twiddle"],
        "footprint_note": "reads no array: the DRAM reads after the flush are the launch's own (code, "
                          "parameters), 2.6-2.9 KB per launch for the kernels that read no array in is "
                          "(rank_gpu_kernel_2) and mg (zero3_gpu_kernel); not yet measured here",
    },
    "compute_initial_conditions_gpu_kernel": {
        "where": W + "1205-1215 (vranlc_device :1822-1845), launched at :1197 (compute_initial_conditions_gpu, :386)",
        "launches": lambda p: 1, "blocks": lambda p: ceil_div(p["NZ"], T),
        "units": lambda p: 2 * p["NTOTAL"],          # random numbers, 2 NX per row, NY rows per thread
        "ops": {"mul64": lambda p: 12 * p["NTOTAL"], "fma64": lambda p: 10 * p["NTOTAL"]},
        # the seeds (8 sectors per warp) + every number stored by an STG.64 to its own sector (lanes = planes)
        "global_B": lambda p: 8 * p["NZ"] + 32 * 2 * p["NTOTAL"],
        "reads": ["starts"], "writes": ["u1"],
        "footprint_note": "reads only the NZ seeds (1 / 2 / 4 KB), comparable to the 2.6-2.9 KB a launch reads "
                          "of its own after the flush (code, parameters: is rank_gpu_kernel_2, mg zero3_gpu_kernel); "
                          "not yet measured here",
    },
}

ROI = {"sync_calls": lambda p: 9 * ffts(p) + niter(p) + 2,   # 9 per fft_gpu, evolve, :390, the END_SYNC (:399)
       "memcpy_calls": lambda p: 3,                          # starts (:1195), the table (:1293), the sums (:398)
       "copy_h2d_count": lambda p: 2, "copy_h2d_B": lambda p: 8 * p["NZ"] + 16 * p["MAXDIM"],
       "copy_d2h_count": lambda p: 1, "copy_d2h_B": lambda p: 16 * (niter(p) + 1),
       "free_calls": lambda p: 0}                            # release_gpu (:509) runs after the window
