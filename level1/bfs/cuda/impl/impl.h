// bfs: the interface between the frozen driver (cuda/bfs.cu) and the implementation (cuda/impl/default.cu);
// bfs_cuda = bfs.cu + impl/default.cu.
//
// The driver reads the graph file into host memory (the node list, the edge list, the frontier flags with the source
// node set), creates the device context, and then times exactly one call impl_run(in, out) as the region of interest
// (tools/timing/roi/README.md, Level 1 rule); the golden capture and result.txt come afterwards. The implementation
// does the whole task in between: device allocation, the uploads, the hop-count initialization, the breadth-first
// frontier loop until no node is added and the copy of every node's hop count into out.cost.
#ifndef HPCPERF_BFS_IMPL_H
#define HPCPERF_BFS_IMPL_H

//Structure to hold a node information
struct Node
{
	int starting;
	int no_of_edges;
};

struct Input {
  const Node *graph_nodes;           // no_of_nodes nodes: index of the first edge in graph_edges, number of edges
  const int *graph_edges;            // edge_list_size destination node ids (the graph file's edge list)
  const bool *graph_mask;            // no_of_nodes flags: the frontier (only the source node set)
  const bool *updating_graph_mask;   // no_of_nodes flags: the next frontier (all false)
  const bool *graph_visited;         // no_of_nodes flags: visited (only the source node set)
  int no_of_nodes;
  int edge_list_size;
  int source;                        // the source node (upstream: always 0)
};

struct Output {
  int *cost;   // no_of_nodes hop counts from the source (-1: not reachable), host memory
  int k;       // the number of frontier steps until no node is added (upstream: iterations of the Kernel + Kernel2
               // loop, i.e. the depth of the search + 1); the driver prints it ("Kernel Executed k times")
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
