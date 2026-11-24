"""ep: NPB EP (embarrassingly parallel), NPB-GPU CUDA port (level1/ep/cuda/ep.cu; params: M from the class
header npbparams.hpp: A 28, B 30, C 32). MK = 16, NN = 2^(M-16) threads, NK = 2^16 pairs per thread
(ep.cu:66-69), RECOMPUTATION 128 (:75), NQ 10 (:70); EP_THREADS_PER_BLOCK 32 in all three class headers (a
launch configuration #define, not in the params) -> blocks_per_grid = ceil(NN / 32) (:438).

ROI (Level 1 rule, ep.cu:147-191; EP has no input data): the multiplier an (17 host randlc calls, :148-154),
setup_gpu (:163, :383-451: cudaMalloc q, sx, sy at :448-450), one launch of gpu_kernel <<<NN / 32, 32>>>
(:168), timer_stop (:174, whose cudaDeviceSynchronize at common/c_timers.cu:90 waits for the kernel), the
three partial-sum arrays copied back (:177-179) and reduced on the host (:181-190), HPCPERF_ROI_END_SYNC
(:191). The arrays are freed after the window (release_gpu, :275, :377-381).

Each thread (:280-357): the seed search for its index kk (:311-317, about log2(kk) + 1 iterations of
randlc_device), then 512 chunks (:320) of vranlc_device for 256 uniform numbers (:322, x_local in local
memory) and 128 pairs (:329-342): x1 = 2 u - 1, x2 = 2 v - 1, t1 = x1^2 + x2^2; an accepted pair (t1 <= 1)
takes sqrt(-2 log(t1) / t1), two products, q_local[l] += 1 (local memory, dynamic index) and the two sums;
at the end 12 double atomicAdds (REDG) into the block's slots (:345-356). 2^M pairs over the grid.

FLOPs: FP64 log, sqrt and division (library / refinement sequences): "compiled", per pair (2^M). Per pair
the source has 2 x 16 FLOPs of vranlc (6 mul + 5 fma per number, ep.cu:463-473) and 7 of the test (3 fma
+ 1 mul); the accepted pairs (fixed by the seed, not a formula of M: ACCEPTED below, printed as "No.
Gaussian Pairs") add log + division + sqrt + 3 mul + 3 add each. The acceptance ratio is pi/4 within
3e-5 in all three classes and the seed search is ~1e-4 of the work, so the FLOPs per pair are the same
constant to well within the per-unit tolerance.

global_B omitted: x_local (256 doubles) and q_local live in local memory (the SASS has STL.128 / LDL.128 /
LDL.64 / STL.64), which l1tex__t_bytes counts with the global traffic; the per-warp sector count of local
accesses follows the hardware's local-memory interleaving, not the source.

Footprint: the only device arrays are q, sx, sy; the atomics read-modify-write every slot in the L2, so a
launch reads all three (12 doubles per block). The flushed DRAM reads are dominated by the local memory
instead (footprint_note).
"""
from workloads import ceil_div

MK = 16
NQ = 10               # ep.cu:70
EP_TPB = 32           # EP_THREADS_PER_BLOCK, cuda/npbparams.hpp and inputs/npbparams.{A,C}.hpp
# accepted Gaussian pairs per class (M), as the runs print them ("No. Gaussian Pairs", the NPB reference
# counts); data of the generator, documented here, not used by a formula
ACCEPTED = {28: 210832767, 30: 843345606, 32: 3373275903}


def NN(p):
    return 2 ** (p["M"] - MK)


def blocks(p):
    return ceil_div(NN(p), EP_TPB)


# device buffers (bytes), ep.cu:440-442
ARRAYS = {"q": lambda p: 8 * NQ * blocks(p), "sx": lambda p: 8 * blocks(p), "sy": lambda p: 8 * blocks(p)}
ALLOCS = ["q", "sx", "sy"]                            # cudaMalloc'd inside the ROI (:448-450)

KERNELS = {
    "gpu_kernel": {
        "where": "level1/ep/cuda/ep.cu:280-357 (randlc_device :359-375, vranlc_device :453-476), launched at :168",
        "launches": lambda p: 1,
        "blocks": blocks,
        "units": lambda p: 2 ** p["M"],              # Gaussian pair candidates
        "ops": "compiled",
        "reads": ["q", "sx", "sy"],                  # the 12 atomicAdds per block (:345-356) read every slot
        "writes": ["q", "sx", "sy"],
        "footprint_note": "the flushed DRAM reads are local memory, not the 12 x 8 B x blocks of q / sx / sy: "
                          "x_local (2 KB per thread, rewritten and reread 512 times, :284, :322) and q_local "
                          "(:285, dynamic index) are NN x 2 KB = 8 / 32 / 128 MB of local memory; class C "
                          "(128 MB > the 126.5 MiB L2) reads 43.8 GB from DRAM, B 0.46 MB, A 27 KB against "
                          "footprints of 12 / 49 / 197 KB",
    },
}

ROI = {"sync_calls": lambda p: 2,       # timer_stop's cudaDeviceSynchronize (:174 -> common/c_timers.cu:90) + END_SYNC (:191)
       "memcpy_calls": lambda p: 3,     # q, sx, sy copied back (:177-179)
       "copy_h2d_count": lambda p: 0, "copy_h2d_B": lambda p: 0,
       "copy_d2h_count": lambda p: 3, "copy_d2h_B": lambda p: 8 * (NQ + 2) * blocks(p),
       "free_calls": lambda p: 0}       # release_gpu (:275) runs after the window
