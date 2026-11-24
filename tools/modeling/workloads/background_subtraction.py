"""background_subtraction: HeCBench background subtraction of a synthetic 8-bit video, one thread per
pixel (level1/background_subtraction/cuda/main.cu; params: width, height, merged, repeat, seed (123, fixed in
the source :125)). imgSize = width x height bytes per image.

ROI (Level 1 rule, main.cu:114-194, BEGIN_SYNC .. END_SYNC): cudaMalloc of the six images d_Img, d_Img1,
d_Img2, d_Bn, d_Mp, d_Tn (:117-122); the initial background / threshold generation (:125-131, mt19937(123))
carved out by EXCLUDE_BEGIN_SYNC (:124, its device sync inside the window) .. EXCLUDE_END (:132); Bn and Tn
uploaded (:134-135); then `repeat` frames (:142-187): the frame generation (:145-147) excluded (:144-148), the
frame uploaded into d_Img (:150), the three frame pointers rotated (:155-158), and from frame 2 on
(:165) either one merge launch (merged = 1, :168) or findMovingPixels, updateBackground, updateThreshold
(:175-177), each on ceil(imgSize / 256) blocks of 256 threads (:137-138), followed by cudaDeviceSynchronize
(:169 / :178); the CPU reference (:182-185) is excluded. After the loop Tn and Bn are copied back (:192-193)
and END_SYNC (:194). The cudaFrees (:225-230) follow the window.
  findMovingPixels (:24-39)   Mp = 255 where |Img - Img1| > Tn or |Img - Img2| > Tn, else 0
  updateBackground (:42-51)   where Mp == 0: Bn = 0.92 Bn + 0.08 Img (double literals)
  updateThreshold  (:54-67)   where Mp == 0: Tn = max(0.92 Tn + 0.24 (Img - Bn), 20)
  merge            (:72-90)   the three fused: where both differences are <= Tn, Bn then Tn updated

FLOPs (SASS of build/background_subtraction/cuda/background_subtraction_cuda, cuobjdump, nvcc 13.2,
sm_100): per still pixel (Mp == 0) updateBackground and updateThreshold each execute one DMUL + one DFMA
(3 FP64 FLOPs; the I2F / F2I / F2F conversions and FMNMX are no FLOPs), merge two of each (6); moving pixels
skip them. findMovingPixels is integer only. The still-pixel count is a property of the mt19937 frames and
the evolving Tn, not of the params: "compiled", per unit = one pixel of one launch, a statistical constant of
the frame sequence: 19.4 % of the pixels are still on average over the 100 launched frames of the r102 inputs
(0.583 FP64 FLOPs per pixel and launch at both frame sizes, merge 1.165; every launch profiled, 2026-11-10),
58.6 % in frame 2 alone (the single profiled launch of r1002). Over r1002's 1000 frames the average can
differ from the r102 inputs' 100.

Global sectors per warp (32 consecutive bytes = 1 sector per array access; imgSize is a multiple of 32 and
cudaMalloc aligns), from the same SASS: findMovingPixels loads Img, Img1, Tn, then Img2 (skipped when every
lane already failed the first test) and stores Mp on two paths (255 / 0): 6 sectors when the warp holds both
moving and still pixels; updateBackground loads Mp, then Img, Bn and stores Bn: 4; updateThreshold loads
Mp, Img, Bn, Tn and stores Tn: 5; merge loads Img, Img1, Tn, Img2, Bn and stores Bn, Tn: 7. A warp whose 32
pixels are all moving (or all still) skips a path, which depends on the frame: the counts below, every path
in every warp, are an upper bound (global_B_bound). The profiled launch of r1002 meets it exactly, that of
w4096-h2048-merged0-r102 is 0.4 / 1.6 % below it (findMovingPixels / updateBackground).

Footprint: findMovingPixels reads the three frames and Tn, updateBackground Mp, Img and Bn, updateThreshold
Mp, Img, Bn and Tn, merge the three frames, Tn and Bn -- whole arrays, as every 32-pixel sector holds still
pixels (measured 1.0001 x for the three kernels, w4096-h2048-merged0-r1002). The frame buffers rotate (:155-158):
"Img" is the newest frame, whichever buffer holds it.

Copies: the trace counts repeat - 1 of the repeat + 2 uploads: a cudaMemcpy from pageable memory returns
once the data is staged, and the DMA of the Tn upload (:135) and of frames 0 and 1 (:150, no launch or sync
follows them before the next EXCLUDE_BEGIN :144) ends inside the excluded frame generation, so the activity is
not wholly inside the window (verified in the trace of w4096-h2048-merged0-r102).

Counters (2026-11-10): the r102 inputs profile every launch; w4096-h2048-merged0-r1002 one launch per shape
(frame 2, whose still-pixel count is far from the mean: weighted instructions 7 % off the range pass), so it
fails counters.py's sampling check and its counter checks are skipped (SAMPLING) until collected with
--sampling all.
"""
from workloads import ceil_div

T = 256   # BLOCK_SIZE, main.cu:22


def img(p):
    return p["width"] * p["height"]


def frames(p):
    """Frames with launches: i >= 2 of the repeat frames (main.cu:142, :165)."""
    return max(p["repeat"] - 2, 0)


def launches(merged):
    return lambda p: frames(p) if p["merged"] == merged else 0


def warps(p):
    assert img(p) % 32 == 0, "warp sector counts assume whole warps"
    return img(p) // 32


# device buffers (bytes), main.cu:117-122
ARRAYS = {a: img for a in ("Img", "Img1", "Img2", "Bn", "Mp", "Tn")}
ALLOCS = ["Img", "Img1", "Img2", "Bn", "Mp", "Tn"]


def kernel(lines, launch_line, merged, sectors, reads, writes, ops):
    spec = {
        "where": f"level1/background_subtraction/cuda/main.cu:{lines}, launched at :{launch_line}",
        "launches": launches(merged),
        "blocks": lambda p: launches(merged)(p) * ceil_div(img(p), T),
        "ops": ops,
        "global_B": lambda p: launches(merged)(p) * 32 * sectors * warps(p),
        "global_B_bound": "upper",                  # every path in every warp (see the docstring)
        "reads": reads,
        "writes": writes,
    }
    if ops == "compiled":
        spec["units"] = lambda p: launches(merged)(p) * img(p)          # pixels
    return spec


KERNELS = {
    "findMovingPixels": kernel("24-39", 175, 0, 6, ["Img", "Img1", "Img2", "Tn"], ["Mp"], {}),
    "updateBackground": kernel("42-51", 176, 0, 4, ["Mp", "Img", "Bn"], ["Bn"], "compiled"),
    "updateThreshold": kernel("54-67", 177, 0, 5, ["Mp", "Img", "Bn", "Tn"], ["Tn"], "compiled"),
    "merge": kernel("72-90", 168, 1, 7, ["Img", "Img1", "Img2", "Tn", "Bn"], ["Bn", "Tn"], "compiled"),
}

ROI = {"sync_calls": lambda p: 1 + frames(p) + 1,   # EXCLUDE_BEGIN_SYNC's device sync (:124), one
                                                    # cudaDeviceSynchronize per launched frame (:169 / :178), END_SYNC (:194)
       "memcpy_calls": lambda p: 2 + p["repeat"] + 2,   # Bn, Tn up (:134-135), one frame per iteration (:150),
                                                        # Tn, Bn back (:192-193)
       # of the 2 + repeat uploads, the Tn upload and frames 0 and 1 end their DMA inside an excluded range
       # (see the docstring)
       "copy_h2d_count": lambda p: 2 + p["repeat"] - 3, "copy_h2d_B": lambda p: (2 + p["repeat"] - 3) * img(p),
       "copy_d2h_count": lambda p: 2, "copy_d2h_B": lambda p: 2 * img(p),
       "free_calls": lambda p: 0}                   # cudaFree (:225-230) after the window
