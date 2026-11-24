// bfs, the implementation (Rodinia cuda/bfs): the whole task between the driver's ROI markers (cuda/bfs.cu) -- device
// allocation and upload of the graph and the frontier flags, the host hop-count initialization and its upload, the
// frontier loop (per step: the stop flag uploaded, Kernel, Kernel2, the stop flag copied back) and the copy of the hop
// counts back to the host. Kernels (kernel.cu, kernel2.cu, unchanged), launch configuration (one thread per node,
// MAX_THREADS_PER_BLOCK = 512 threads per block) and the order of the device calls are upstream's.
#include "impl.h"
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <cuda.h>

#define MAX_THREADS_PER_BLOCK 512

#include "kernel.cu"
#include "kernel2.cu"

static Node* d_graph_nodes;
static int* d_graph_edges;
static bool* d_graph_mask;
static bool* d_updating_graph_mask;
static bool* d_graph_visited;
static int* d_cost;
static bool *d_over;
static int* h_cost;

void impl_run(const Input &in, Output &out)
{
	int no_of_nodes = in.no_of_nodes;
	int edge_list_size = in.edge_list_size;
	int source = in.source;

	int num_of_blocks = 1;
	int num_of_threads_per_block = no_of_nodes;

	//Make execution Parameters according to the number of nodes
	//Distribute threads across multiple Blocks if necessary
	if(no_of_nodes>MAX_THREADS_PER_BLOCK)
	{
		num_of_blocks = (int)ceil(no_of_nodes/(double)MAX_THREADS_PER_BLOCK);
		num_of_threads_per_block = MAX_THREADS_PER_BLOCK;
	}

	//Copy the Node list to device memory
	cudaMalloc( (void**) &d_graph_nodes, sizeof(Node)*no_of_nodes) ;
	cudaMemcpy( d_graph_nodes, in.graph_nodes, sizeof(Node)*no_of_nodes, cudaMemcpyHostToDevice) ;

	//Copy the Edge List to device Memory
	cudaMalloc( (void**) &d_graph_edges, sizeof(int)*edge_list_size) ;
	cudaMemcpy( d_graph_edges, in.graph_edges, sizeof(int)*edge_list_size, cudaMemcpyHostToDevice) ;

	//Copy the Mask to device memory
	cudaMalloc( (void**) &d_graph_mask, sizeof(bool)*no_of_nodes) ;
	cudaMemcpy( d_graph_mask, in.graph_mask, sizeof(bool)*no_of_nodes, cudaMemcpyHostToDevice) ;

	cudaMalloc( (void**) &d_updating_graph_mask, sizeof(bool)*no_of_nodes) ;
	cudaMemcpy( d_updating_graph_mask, in.updating_graph_mask, sizeof(bool)*no_of_nodes, cudaMemcpyHostToDevice) ;

	//Copy the Visited nodes array to device memory
	cudaMalloc( (void**) &d_graph_visited, sizeof(bool)*no_of_nodes) ;
	cudaMemcpy( d_graph_visited, in.graph_visited, sizeof(bool)*no_of_nodes, cudaMemcpyHostToDevice) ;

	// allocate mem for the initial costs on host side (upstream's h_cost, which also received the result)
	h_cost = (int*) malloc( sizeof(int)*no_of_nodes);
	for(int i=0;i<no_of_nodes;i++)
		h_cost[i]=-1;
	h_cost[source]=0;

	// allocate device memory for result
	cudaMalloc( (void**) &d_cost, sizeof(int)*no_of_nodes);
	cudaMemcpy( d_cost, h_cost, sizeof(int)*no_of_nodes, cudaMemcpyHostToDevice) ;

	//make a bool to check if the execution is over
	cudaMalloc( (void**) &d_over, sizeof(bool));

	// setup execution parameters
	dim3  grid( num_of_blocks, 1, 1);
	dim3  threads( num_of_threads_per_block, 1, 1);

	int k=0;
	bool stop;
	//Call the Kernel untill all the elements of Frontier are not false
	do
	{
		//if no thread changes this value then the loop stops
		stop=false;
		cudaMemcpy( d_over, &stop, sizeof(bool), cudaMemcpyHostToDevice) ;
		Kernel<<< grid, threads, 0 >>>( d_graph_nodes, d_graph_edges, d_graph_mask, d_updating_graph_mask, d_graph_visited, d_cost, no_of_nodes);
		// check if kernel execution generated and error


		Kernel2<<< grid, threads, 0 >>>( d_graph_mask, d_updating_graph_mask, d_graph_visited, d_over, no_of_nodes);
		// check if kernel execution generated and error


		cudaMemcpy( &stop, d_over, sizeof(bool), cudaMemcpyDeviceToHost) ;
		k++;
	}
	while(stop);
	out.k = k;

	// copy result from device to host
	cudaMemcpy( out.cost, d_cost, sizeof(int)*no_of_nodes, cudaMemcpyDeviceToHost) ;
}

void impl_release()
{
	free( h_cost);
	cudaFree(d_graph_nodes);
	cudaFree(d_graph_edges);
	cudaFree(d_graph_mask);
	cudaFree(d_updating_graph_mask);
	cudaFree(d_graph_visited);
	cudaFree(d_cost);
	cudaFree(d_over);
}
