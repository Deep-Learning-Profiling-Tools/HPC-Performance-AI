// background_subtraction: the interface between the frozen driver (cuda/main.cu) and one implementation
// (cuda/impl/<version>.cu). One executable per version, background_subtraction_<version>_cuda = main.cu +
// impl/<version>.cu; the version is chosen by which implementation is linked (versions: inputs.yaml): `split`
// (findMovingPixels + updateBackground + updateThreshold per frame, upstream's merge = 0) and `merged` (the fused
// kernel merge per frame, upstream's merge = 1) -- the same task and the same result.
//
// The task of one run (HeCBench background-subtract): background subtraction over a synthetic video of `repeat`
// 8-bit frames of imgSize pixels. The driver generates the initial background Bn0 and threshold Tn0 and then every
// frame in host memory, creates the device context, and then times exactly one call impl_run(in, out) as the region
// of interest (tools/timing/roi/README.md, Level 1 rule); the device-error check, the golden capture of Tn and Bn, the
// optional CPU reference and the prints come afterwards. An implementation does the whole task in between: device
// allocation, the uploads, the frame sequence and the copy of the final threshold and background into out.
//
// The frame sequence (upstream's rotation of three frame buffers): frames 0 and 1 only fill the history; for every
// frame i >= 2, with Img = frame i-2, Img1 = frame i and Img2 = frame i-1, a pixel is static when
// |Img - Img1| <= Tn and |Img - Img2| <= Tn, and only static pixels are updated -- Bn = 0.92 Bn + 0.08 Img, then
// Tn = max(0.92 Tn + 0.24 (Img - Bn), 20) with the new Bn (both stored as unsigned char; common/reference.h merge_ref).
#ifndef HPCPERF_BACKGROUND_SUBTRACTION_IMPL_H
#define HPCPERF_BACKGROUND_SUBTRACTION_IMPL_H

struct Input {
  const unsigned char *frames;  // repeat x imgSize pixels, frame-major (frame i at frames + i * imgSize), host memory
  const unsigned char *Bn0;     // the initial background, imgSize pixels
  const unsigned char *Tn0;     // the initial threshold, imgSize pixels
  int imgSize;                  // width x height
  int repeat;                   // number of frames (registered input parameter; frames 0 and 1 only fill the history)
                                // (upstream's run-time `merge` switch between its two implementations is the version
                                // since 2026-11-24, no longer an input field)
};

struct Output {
  unsigned char *Tn;            // the final threshold, imgSize pixels, host memory
  unsigned char *Bn;            // the final background, imgSize pixels, host memory
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();
// the version id (split, merged), printed by the driver
extern const char impl_version[];

#endif
