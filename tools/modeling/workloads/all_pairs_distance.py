"""all_pairs_distance: Hamming distance of all pairs of 224 instances x 4096 char attributes, three
kernel variants (level1/all_pairs_distance/cuda/main.cu; params: iterations; the data size is a
compile-time constant: INSTANCES 224, ATTRIBUTES 4096, THREADS 128 at main.cu:28-30).

ROI (Level 1 rule): four BEGIN_SYNC .. END_SYNC entries.
  set-up (:233-253)   cudaMalloc data_char_device (:236) and distance_device (:239), the char data
                      uploaded (:242-244)
  k1 (:268-280), k2 (:293-305), k3 (:318-330)   `iterations` x (cudaMemset of the distance matrix + one
                      launch) (:269-273, :294-298, :319-323), cudaDeviceSynchronize (:274, :299, :324), the
                      distance matrix copied back (:278, :303, :328)
The golden poison (hpcperf_poison_distance, :266, :291, :316) runs between the entries; the cudaFrees
(:345-346) after the last. Kernels on a 224 x 224 grid of 128 threads (:247-250). One block per pair
(gx, gy); each thread compares char4 words at i = 4 tid, 4 tid + 512, ... < 4096: 8 iterations (:55,
:101, :156).
  k1 (:50-75)   per iteration an atomicAdd to distance[224 gx + gy] (:73)
  k2 (:79-142)  per-thread sum in shared memory, tree reduction, thread 0 stores (:140)
  k3 (:146-178) per-thread register sum, cub::BlockReduce, thread 0 stores (:176)
No floating point: char xor / compare and int adds only.

Global sectors per block, from the SASS of build/all_pairs_distance/cuda/all_pairs_distance_cuda
(cuobjdump, nvcc 13.2, sm_100; loop not unrolled, one LDG.E per char4 load): every iteration of a
warp loads two char4 runs of 32 consecutive words (128 B at 128 B-aligned offsets 4 tid + 512 it +
4096 gx: 4 sectors each). k1's atomicAdd to one address is warp-aggregated by nvcc (VOTEU.ANY,
REDUX.SUM, one elected REDG.E.ADD per warp and iteration: 1 sector). k2 / k3: one 4-byte store by
thread 0 (1 sector).

Footprint: every launch reads the whole char data (917504 B); k1's atomics also read the distance matrix
the cudaMemset before the launch left (the L2 performs the adds: 200704 B), k2 and k3 only store it.
"""

INSTANCES, ATTRIBUTES, THREADS = 224, 4096, 128
WARPS = THREADS // 32
ITERS = ATTRIBUTES // (4 * THREADS)          # 8 char4 iterations per thread
LOAD_SECTORS = WARPS * ITERS * 2 * 4         # 256 per block

# device buffers (bytes), main.cu:236-240
ARRAYS = {"data": lambda p: INSTANCES * ATTRIBUTES, "distance": lambda p: 4 * INSTANCES * INSTANCES}
ALLOCS = ["data", "distance"]                # both cudaMalloc'd in the set-up entry


def it(p):
    return p["iterations"]


def blocks(p):
    return it(p) * INSTANCES * INSTANCES


KERNELS = {
    "k1": {
        "where": "level1/all_pairs_distance/cuda/main.cu:50-75, launched at :272",
        "launches": it, "blocks": blocks,
        "ops": {},
        "global_B": lambda p: blocks(p) * 32 * (LOAD_SECTORS + WARPS * ITERS),
        "reads": ["data", "distance"],       # atomicAdd: read-modify-write of every distance word at the L2
        "writes": ["distance"],
    },
    "k2": {
        "where": "level1/all_pairs_distance/cuda/main.cu:79-142, launched at :297",
        "launches": it, "blocks": blocks,
        "ops": {},
        "global_B": lambda p: blocks(p) * 32 * (LOAD_SECTORS + 1),
        "reads": ["data"],
        "writes": ["distance"],
    },
    "k3": {
        "where": "level1/all_pairs_distance/cuda/main.cu:146-178, launched at :322",
        "launches": it, "blocks": blocks,
        "ops": {},
        "global_B": lambda p: blocks(p) * 32 * (LOAD_SECTORS + 1),
        "reads": ["data"],
        "writes": ["distance"],
    },
}

ROI = {"sync_calls": lambda p: 1 + 3 * 2,      # set-up END_SYNC (:253); per variant cudaDeviceSynchronize
                                               # (:274, :299, :324) and END_SYNC (:280, :305, :330)
       "memcpy_calls": lambda p: 4,            # upload :242, copy-backs :278, :303, :328 (the cudaMemsets are
                                               # memsets, not copies)
       "copy_h2d_count": lambda p: 1, "copy_h2d_B": lambda p: INSTANCES * ATTRIBUTES,
       "copy_d2h_count": lambda p: 3, "copy_d2h_B": lambda p: 3 * 4 * INSTANCES * INSTANCES,
       "free_calls": lambda p: 0}              # cudaFree (:345-346) after the last entry
