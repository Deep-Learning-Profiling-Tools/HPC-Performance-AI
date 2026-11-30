// needleman_wunsch: the interface between the frozen driver (cuda/needle.cu) and the implementation
// (cuda/impl/default.cu); needleman_wunsch_cuda = needle.cu + impl/default.cu.
//
// The driver generates the two sequences (srand(7), rand() % 10 + 1) into row 0 and column 0 of a max_rows x max_cols
// score matrix in host memory, creates the device context, and then times exactly one call impl_run(in, out) as the
// region of interest (tools/timing/roi/README.md, Level 1 rule); the golden capture of the score and the traceback and
// result.txt come afterwards. The implementation does the whole task in between: the global alignment of the two
// sequences (Needleman-Wunsch with BLOSUM62 substitution scores and a linear gap penalty), its score, and upstream's
// traceback from the cell (max_rows - 2, max_cols - 2) to (0, 0), whose values it writes into out.traceback.
#ifndef HPCPERF_NEEDLEMAN_WUNSCH_IMPL_H
#define HPCPERF_NEEDLEMAN_WUNSCH_IMPL_H

struct Input {
  int *itemsets;     // max_rows x max_cols ints, row-major: the first sequence in column 0 (rows 1 ..), the second in
                     // row 0 (columns 1 ..), symbols 1..10, 0 elsewhere. The driver does not read it after impl_run: the
                     // implementation may use it as working memory (the default one writes the gap-penalty boundary
                     // into row 0 and column 0 and uploads it as the initial score matrix, as upstream)
  int max_rows;      // sequence length + 1 (the registered dimension, a multiple of 16, + 1)
  int max_cols;      // the same
  int penalty;       // the gap penalty (registered input parameter)
};

struct Output {      // host memory
  int score;         // the global alignment score: the score matrix's cell (max_rows - 1, max_cols - 1)
  int *traceback;    // upstream's traceback values (its result.txt), in order: the score matrix along the path from
                     // (max_rows - 2, max_cols - 2) to (0, 0) chosen with upstream's tie rule (diagonal, left, up)
  int traceback_cap; // capacity of traceback (2 * max_rows; the path has at most 2 * max_rows - 3 values)
  int traceback_n;   // the number of values written
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
