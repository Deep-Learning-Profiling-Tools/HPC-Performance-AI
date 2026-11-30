"""nbody: HeCBench / oneAPI all-pairs gravity, FP32 (level1/nbody/cuda/GSimulation.cu, kernels in
common/GSimulationKernels.hpp; params: particles = n, steps). Particle = {pos[3], vel[3], acc[3], mass},
40 bytes, array of structs from cudaMalloc (cuda/Particle.hpp:7-14).

ROI (Level 1 rule, GSimulation.cu:94-154, BEGIN_SYNC .. END_SYNC): cudaMalloc + cudaMemcpyAsync of the
particles (:110-111) and of the energy array (:114-115), then per step s = 1 .. steps (:123-153)
  accelerate_particles <<<ceil(n / 256), 256>>>   thread i < n sums the pull of all n particles j (j = i too)
  update_particles     <<<ceil(n / 256), 256>>>   leapfrog update and the per-particle kinetic energy e[i]
  accumulate_energy    <<<1, 1>>>                 e[0] += e[i], i = 1 .. n-1, one thread
(:126-128), cudaDeviceSynchronize (:130) and a 4-byte cudaMemcpy of e[0] to the host (:133); END_SYNC (:154).
The cudaFrees (:177-178) follow the window.

FLOPs: accelerate_particles calls rsqrtf (GSimulationKernels.hpp:23): "compiled", counted per pair (n^2 per
step). In the CUDA 13.2 sm_100 SASS a pair is 4 FADD + 5 FMUL + 5 FFMA = 19 FLOPs (dx, dy, dz; dx^2 + dy^2
+ dz^2 + soft; kG m inv^3; three acc fmas) plus MUFU.RSQ, which is no FLOP; the two denormal-scaling FMULs
around it are predicated off because distance_sqr >= kSofteningSquared = 1e-3 (GSimulation.cu:100).
update_particles (:47-61): 6 fmas (vel, pos) + e[i] = m (vx^2 + vy^2 + vz^2): 2 fmas + 2 muls per particle.
accumulate_energy (:69): n - 1 adds.

global_B: accelerate_particles loads pos[0..2] and acc[0..2] of particle i and stores acc[0..2] (the
compiler drops the stores of unchanged fields: 6 LDG + 3 STG per thread, 40-byte stride, so every active
lane's float is a sector of its own), and per j loads pos[0..2] and mass of particle j at an address
uniform across the warp (4 LDG of 1 sector each per warp and j). update_particles loads all 10 fields and
stores 9 (mass is not written back) at the 40-byte stride and stores e[i] (32 consecutive floats per warp).
accumulate_energy, one thread: e[0] loaded once, e[1 .. n-1] loaded, e[0] stored once (the sum stays in a
register, SASS), one sector each.

Footprint (2026-11-03 counters): accelerate_particles and update_particles read the whole particle array
(40 n bytes: pos, acc and mass are spread over every sector of the 40-byte structs; 1.009 / 1.005 x);
accumulate_energy reads e (4 n bytes) plus a fixed ~4.2 KB per launch (its 2 KB of SASS fetched after the
flush, parameters): 1.067 / 1.033 / 1.024 x at n = 16000 / 32000 / 64000.
"""
from workloads import ceil_div, contiguous_sectors


def n(p):
    return p["particles"]


def st(p):
    return p["steps"]


def grid(p):
    return ceil_div(n(p), 256)


# device buffers (bytes), GSimulation.cu:110, :114 (sizeof(Particle) = 40, cuda/Particle.hpp:7-14)
ARRAYS = {"particles": lambda p: 40 * n(p), "e": lambda p: 4 * n(p)}
ALLOCS = ["particles", "e"]


def stream_sectors(count, elem=4):
    """count consecutive elements, 32 per warp, base aligned."""
    full, tail = divmod(count, 32)
    return full * contiguous_sectors(32, elem) + (contiguous_sectors(tail, elem) if tail else 0)


KERNELS = {
    "accelerate_particles": {
        "where": "level1/nbody/common/GSimulationKernels.hpp:1-35, launched at cuda/GSimulation.cu:126",
        "launches": st,
        "blocks": lambda p: st(p) * grid(p),
        "units": lambda p: st(p) * n(p) ** 2,              # particle pairs
        "ops": "compiled",
        "global_B": lambda p: st(p) * 32 * (9 * n(p) + 4 * n(p) * ceil_div(n(p), 32)),
        "reads": ["particles"],
        "writes": ["particles"],                          # acc[0..2] of every particle
    },
    "update_particles": {
        "where": "level1/nbody/common/GSimulationKernels.hpp:37-64, launched at cuda/GSimulation.cu:127",
        "launches": st,
        "blocks": lambda p: st(p) * grid(p),
        "units": lambda p: st(p) * n(p),                   # one particle per active thread
        "ops": {"fma32": lambda p: 8 * st(p) * n(p), "mul32": lambda p: 2 * st(p) * n(p)},
        "global_B": lambda p: st(p) * 32 * (19 * n(p) + stream_sectors(n(p))),
        "reads": ["particles"],
        "writes": ["particles", "e"],
    },
    "accumulate_energy": {
        "where": "level1/nbody/common/GSimulationKernels.hpp:66-70, launched at cuda/GSimulation.cu:128",
        "launches": st,
        "blocks": st,
        "units": lambda p: st(p) * (n(p) - 1),             # the single thread loops over n - 1 elements
        "ops": {"add32": lambda p: st(p) * (n(p) - 1)},
        "global_B": lambda p: st(p) * 32 * (n(p) + 1),
        "reads": ["e"],
        "writes": {"e": lambda p: 4},                     # e[0]
        "footprint_note": "e (4 n B) plus a fixed ~4.2 KB of flushed DRAM reads per launch (the kernel's 2 KB of SASS "
                          "fetched after every flush, parameters): 1.067 / 1.033 / 1.024 x at n = 16000 / 32000 / 64000",
    },
}

ROI = {"sync_calls": lambda p: st(p) + 1,      # cudaDeviceSynchronize per step (:130) + END_SYNC's (:154)
       "memcpy_calls": lambda p: 2 + st(p),     # the two uploads (:111, :115), e[0] to the host per step (:133)
       "copy_h2d_count": lambda p: 2, "copy_h2d_B": lambda p: 44 * n(p),
       "copy_d2h_count": st, "copy_d2h_B": lambda p: 4 * st(p),
       "free_calls": lambda p: 0}               # cudaFree (:177-178) after the window
