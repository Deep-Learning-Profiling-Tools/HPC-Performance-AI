// all_pairs_distance: the interface between the frozen driver (cuda/main.cu) and one implementation
// (cuda/impl/<version>.cu). One executable per version, all_pairs_distance_<version>_cuda = main.cu +
// impl/<version>.cu; the version is chosen by which implementation is linked (versions: inputs.yaml).
//
// The driver generates the input in host memory, creates the device context, and then times exactly one call
// impl_run(in, out) as the region of interest (tools/timing/roi/README.md, Level 1 rule); it checks, captures
// and prints the result afterwards. An implementation does the whole task in between: device allocation, the
// upload, every one of the `iterations` repetitions and the copy of the distance matrix into out.distance.
#ifndef HPCPERF_ALL_PAIRS_DISTANCE_IMPL_H
#define HPCPERF_ALL_PAIRS_DISTANCE_IMPL_H

#define INSTANCES 224   /* # of instances: upstream's compile-time constant, the driver's default of Input.instances */
#define ATTRIBUTES 4096 /* # of attributes */

struct Input {
  const char *data;     // instances x ATTRIBUTES attribute values (0, 1 or 2), instance i at data + i * ATTRIBUTES
  int instances;        // number of instances, 1..46340 (registered input parameter since 2026-11-24, the size tiers;
                        // upstream: the compile-time constant INSTANCES = 224, the driver's default)
  int iterations;       // how often the distance matrix is computed (registered input parameter; each repetition
                        // starts from a cleared matrix, the result is the last one)
};

struct Output {
  int *distance;        // instances x instances distances (number of differing attributes), host memory
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();
// the version id (k1, k2, k3): the driver captures out.distance as distance.<impl_version>
extern const char impl_version[];

#endif
