/***********************************************************************************
  Implementing Breadth first search on CUDA using algorithm given in HiPC'07
  paper "Accelerating Large Graph Algorithms on the GPU using CUDA"

  Copyright (c) 2008 International Institute of Information Technology - Hyderabad. 
  All rights reserved.

  Permission to use, copy, modify and distribute this software and its documentation for 
  educational purpose is hereby granted without fee, provided that the above copyright 
  notice and this permission notice appear in all copies of this software and that you do 
  not sell the software.

  THE SOFTWARE IS PROVIDED "AS IS" AND WITHOUT WARRANTY OF ANY KIND,EXPRESS, IMPLIED OR 
  OTHERWISE.

  Created by Pawan Harish.
 ************************************************************************************/
// bfs: the frozen DRIVER (Rodinia cuda/bfs). It reads the graph file into host memory, creates the device context and
// times one call of the implementation (cuda/impl/default.cu, interface cuda/impl/impl.h) as the region of interest;
// then the device-error check, the golden capture and result.txt.
#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <cuda.h>
#include "impl/impl.h"

int no_of_nodes;
int edge_list_size;
FILE *fp;

void BFSGraph(int argc, char** argv);

////////////////////////////////////////////////////////////////////////////////
// Main Program
////////////////////////////////////////////////////////////////////////////////
int main( int argc, char** argv) 
{
	no_of_nodes=0;
	edge_list_size=0;
	BFSGraph( argc, argv);
}

void Usage(int argc, char**argv){

fprintf(stderr,"Usage: %s <input_file>\n", argv[0]);

}
////////////////////////////////////////////////////////////////////////////////
//Apply BFS on a Graph using CUDA
////////////////////////////////////////////////////////////////////////////////
void BFSGraph( int argc, char** argv) 
{

    char *input_f;
	if(argc!=2){
	Usage(argc, argv);
	exit(0);
	}
	
	input_f = argv[1];
	printf("Reading File\n");
	//Read in Graph from a file
	fp = fopen(input_f,"r");
	if(!fp)
	{
		printf("Error Reading graph file\n");
		return;
	}

	int source = 0;

	fscanf(fp,"%d",&no_of_nodes);


	// allocate host memory
	Node* h_graph_nodes = (Node*) malloc(sizeof(Node)*no_of_nodes);
	bool *h_graph_mask = (bool*) malloc(sizeof(bool)*no_of_nodes);
	bool *h_updating_graph_mask = (bool*) malloc(sizeof(bool)*no_of_nodes);
	bool *h_graph_visited = (bool*) malloc(sizeof(bool)*no_of_nodes);

	int start, edgeno;   
	// initalize the memory
	for( unsigned int i = 0; i < no_of_nodes; i++) 
	{
		fscanf(fp,"%d %d",&start,&edgeno);
		h_graph_nodes[i].starting = start;
		h_graph_nodes[i].no_of_edges = edgeno;
		h_graph_mask[i]=false;
		h_updating_graph_mask[i]=false;
		h_graph_visited[i]=false;
	}

	//read the source node from the file
	fscanf(fp,"%d",&source);
	source=0;

	//set the source node as true in the mask
	h_graph_mask[source]=true;
	h_graph_visited[source]=true;

	fscanf(fp,"%d",&edge_list_size);

	int id,cost;
	int* h_graph_edges = (int*) malloc(sizeof(int)*edge_list_size);
	for(int i=0; i < edge_list_size ; i++)
	{
		fscanf(fp,"%d",&id);
		fscanf(fp,"%d",&cost);
		h_graph_edges[i] = id;
	}

	if(fp)
		fclose(fp);    

	printf("Read File\n");

	// allocate mem for the result on host side
	// tools/golden: the result is poisoned (all-ones bytes: -1 = "not reachable" in every int, which the source node never
	// is) before the ROI, so an implementation that does not write it fails the check instead of passing on stale memory
	int* h_cost = (int*) malloc( sizeof(int)*no_of_nodes);
	memset(h_cost, 0xFF, sizeof(int)*no_of_nodes);
	Input in = {h_graph_nodes, h_graph_edges, h_graph_mask, h_updating_graph_mask, h_graph_visited,
	            no_of_nodes, edge_list_size, source};
	Output out = {h_cost, 0};

	printf("Start traversing the tree\n");
	cudaFree(0);  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
	HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the implementation
	impl_run(in, out);
	HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the checked result (the hop counts) is in host memory
	// [HPC-Performance-AI fix] a failed run must not exit 0: the device calls of the implementation need not be checked
	// (upstream's are not), so an allocation, launch or copy error may still be pending here
	{ cudaError_t hpcperf_err = cudaDeviceSynchronize();
	  if (hpcperf_err == cudaSuccess) hpcperf_err = cudaGetLastError();
	  if (hpcperf_err != cudaSuccess) { fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(hpcperf_err)); exit(1); } }
	impl_release();

	printf("Kernel Executed %d times\n",out.k);

	hpcperf_golden_output("cost", h_cost, no_of_nodes, "i32");   // tools/golden: the checked output (the hop counts written to result.txt)

	//Store the result into a file
	// [HPC-Performance-AI] tools/timing: a measurement run (HPCPERF_SKIP_OUTPUT=1) skips this per-node dump -- it lies
	// after the ROI and only lengthens the run (tools/timing/roi/hpcperf_roi.h, hpcperf_skip_output)
	if (!hpcperf_skip_output()) {
	FILE *fpo = fopen("result.txt","w");
	for(int i=0;i<no_of_nodes;i++)
		fprintf(fpo,"%d) cost:%d\n",i,h_cost[i]);
	fclose(fpo);
	printf("Result stored in result.txt\n");
	} else {
	printf("result.txt not written (HPCPERF_SKIP_OUTPUT: a measurement run)\n");
	}


	// cleanup memory
	free( h_graph_nodes);
	free( h_graph_edges);
	free( h_graph_mask);
	free( h_updating_graph_mask);
	free( h_graph_visited);
	free( h_cost);
}
