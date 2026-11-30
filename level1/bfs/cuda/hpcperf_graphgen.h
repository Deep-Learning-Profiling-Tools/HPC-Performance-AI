// HPC-Performance-AI (Level 1 size tiers, 2026-11-24): Rodinia's BFS graph generator in the driver.
//
// A port of data/bfs/inputGen/graphgen.cpp (HPC-FAIR/rodinia_3.1@366b283, by Sam Kauffman, University of Virginia):
// the generator of the graph<N>.txt inputs, here producing in host memory what BFSGraph (cuda/bfs.cu) reads from such
// a file -- the node list (starting edge, edge count), the edge list (destination ids) -- before the device context
// and the ROI. Per node i in order: numEdges = rand() % 3 + 2 (MIN_EDGES 2 .. MAX_INIT_EDGES 4); per edge a
// destination randNode(gen) and a weight rand() % 10 + 1, the edge appended to node i's list and its reverse to the
// destination's list (so the graph is undirected, ~6 entries per node on average; loops and multiple edges can
// occur, as upstream says). Each node's list is in the order of the appends; the edge list is the node lists in node
// order -- exactly the order graphgen writes the file in. The weights are drawn (they advance rand()) and dropped, as
// BFSGraph drops the file's weights; the source node graphgen writes is not drawn (BFSGraph uses node 0).
//
// Upstream seeds both of its generators with time(NULL); here both get the given seed (deterministic). To make the
// result the same on every platform, the two generators are implemented here instead of taken from the C/C++ library:
//  * rand(): glibc's rand() = random() (TYPE_3: the additive feedback generator r[i] = r[i-31] + r[i-3] seeded by
//    srandom's 16807 LCG with the first 310 outputs discarded; glibc stdlib/random_r.c), seeded like srand(seed);
//  * gen: linear_congruential<ulong, 48271, 0, ULONG_MAX> with a 64-bit unsigned long (x = 48271 x mod 2^64 - 1;
//    seed 0 becomes 1), and randNode = uniform_int<ulong>(0, numNodes - 1) as libstdc++ implements it for an engine
//    whose range is not a power of two (the TR1 uniform_int and the C++11 uniform_int_distribution give the same
//    values): scaling = (max - min) / numNodes, draw x - min until it is < numNodes * scaling, return it / scaling.
// So a generated graph equals the file graphgen writes on x86-64 Linux (glibc, libstdc++) when time(NULL) returns the
// seed. The two vendored files data/graph4096.txt / graph65536.txt are older Rodinia files with another content model
// (exactly 3 random edges per node: 6 entries per node, no loops) -- not reproducible by this generator.
#ifndef HPCPERF_GRAPHGEN_H
#define HPCPERF_GRAPHGEN_H

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

// glibc rand() after srand(seed) (TYPE_3, degree 31, separation 3)
class HpcperfGlibcRand {
 public:
  explicit HpcperfGlibcRand(uint32_t seed) {
    int32_t r[34];
    r[0] = static_cast<int32_t>(seed == 0 ? 1 : seed);  // srandom_r: "we must make sure the seed is not 0"
    for (int i = 1; i < 31; i++) {                      // srandom_r: word = 16807 * word % 2147483647 (Schrage)
      const int64_t word = r[i - 1];
      const int64_t hi = word / 127773, lo = word % 127773;
      int64_t next = 16807 * lo - 2836 * hi;
      if (next < 0) next += 2147483647;
      r[i] = static_cast<int32_t>(next);
    }
    for (int i = 0; i < 31; i++) state_[i] = static_cast<uint32_t>(r[i]);
    f_ = 3;  // fptr = &state[SEP_3], rptr = &state[0]
    r_ = 0;
    for (int i = 0; i < 310; i++) next();  // srandom_r discards 10 * 31 outputs
  }
  // random_r: *fptr += *rptr; result = (uint32) *fptr >> 1; both pointers advance cyclically
  int next() {
    state_[f_] += state_[r_];
    const int result = static_cast<int>(state_[f_] >> 1);
    f_ = (f_ + 1) % 31;
    r_ = (r_ + 1) % 31;
    return result;
  }

 private:
  uint32_t state_[31];
  int f_, r_;
};

// graphgen's destination generator: linear_congruential<ulong, 48271, 0, 2^64 - 1> + uniform_int<ulong>(0, n - 1)
class HpcperfGraphgenNodes {
 public:
  HpcperfGraphgenNodes(uint64_t seed, uint64_t num_nodes) : x_(seed % kM == 0 ? 1 : seed % kM) {
    const uint64_t urng_range = (kM - 1) - 1;  // max() - min() of the engine: [1, m - 1]
    scaling_ = urng_range / num_nodes;         // uerange = (n - 1) - 0 + 1
    past_ = num_nodes * scaling_;
  }
  uint64_t next() {
    uint64_t ret;
    do {
      x_ = static_cast<uint64_t>((static_cast<unsigned __int128>(x_) * 48271u) % kM);
      ret = x_ - 1;  // - min()
    } while (ret >= past_);
    return ret / scaling_;
  }

 private:
  static constexpr uint64_t kM = UINT64_MAX;  // ULONG_MAX of LP64
  uint64_t x_, scaling_, past_;
};

// The graph of `graphgen <num_nodes>` for the seed, in BFSGraph's arrays: starting[i] / no_of_edges[i] of every node
// and the edge list (destinations). Returns false (with a message) if the edge count exceeds the driver's int.
inline bool hpcperf_graphgen(int num_nodes, uint32_t seed, std::vector<int> &starting, std::vector<int> &no_of_edges,
                             std::vector<int> &edges) {
  const int kMinEdges = 2, kMaxInitEdges = 4, kMinWeight = 1, kMaxWeight = 10;
  HpcperfGlibcRand crand(seed);
  HpcperfGraphgenNodes rand_node(seed, static_cast<uint64_t>(num_nodes));
  std::vector<uint8_t> own(num_nodes);   // numEdges of every node
  std::vector<int> dest;                 // the destinations, node after node, in draw order
  dest.reserve(static_cast<size_t>(num_nodes) * 3);
  no_of_edges.assign(num_nodes, 0);
  for (int i = 0; i < num_nodes; i++) {
    const int num_edges = crand.next() % (kMaxInitEdges - kMinEdges + 1) + kMinEdges;
    own[i] = static_cast<uint8_t>(num_edges);
    for (int j = 0; j < num_edges; j++) {
      const int node_id = static_cast<int>(rand_node.next());
      (void)(crand.next() % (kMaxWeight - kMinWeight + 1) + kMinWeight);  // the weight: drawn, not used by BFS
      dest.push_back(node_id);
      no_of_edges[i]++;
      no_of_edges[node_id]++;
    }
  }
  starting.assign(num_nodes, 0);
  int64_t total = 0;
  for (int i = 0; i < num_nodes; i++) {
    starting[i] = static_cast<int>(total);
    total += no_of_edges[i];
    if (total > INT32_MAX) {
      fprintf(stderr, "error: the generated graph has more than %d edge entries (the driver's int)\n", INT32_MAX);
      return false;
    }
  }
  edges.assign(static_cast<size_t>(total), 0);
  std::vector<int> cursor(starting);
  size_t k = 0;
  for (int i = 0; i < num_nodes; i++) {  // the appends in upstream's order: i -> node_id, then node_id -> i
    for (int j = 0; j < own[i]; j++, k++) {
      const int node_id = dest[k];
      edges[cursor[i]++] = node_id;
      edges[cursor[node_id]++] = i;
    }
  }
  return true;
}

#endif  // HPCPERF_GRAPHGEN_H
