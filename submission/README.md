# Graph t-SNE

One gradient evaluation at the supplied Y0, using a custom CSC attraction kernel and a Barnes–Hut quadtree. The same C source builds the serial, OpenMP, Pthreads, and OpenCilk implementations. Run the commands below from the repository root. The official MAT input files and loader are in data/ and starter/.

## Reproduce the measurements

    OUT=.tsne-results REPEATS=3 bash submission/bench/graph-tsne-bench.sh submission/src/graph-tsne.c
    awk -f submission/bench/predict.awk .tsne-results/phases.csv > .tsne-results/prediction.csv
    bash submission/bench/measure-large.sh
    awk -f submission/bench/compare-large.awk .tsne-results/prediction-before-measurement.csv .tsne-results/large.csv > .tsne-results/prediction-vs-measured.csv

The benchmark script builds all four versions with warnings treated as errors, runs the reference checks, and records raw per-phase times in seconds. It requires a C compiler with OpenMP, the OpenCilk clang on PATH, and libmatio. The large-graph script checks that a prediction exists and saves a copy before running coPapersDBLP.

    cc -std=c11 -O2 -Wall -Wextra -Werror -fopenmp -Istarter submission/bench/graph-tsne-crossover.c submission/src/graph-tsne.c starter/data.c -lmatio -lm -o .tsne-results/crossover
    OMP_DYNAMIC=FALSE OMP_NUM_THREADS=2 .tsne-results/crossover data/k49_norm_10NN

results/ contains the machine configuration, 63 raw per-phase timings, the exact-repulsion run, the crossover samples, and the saved prediction and comparison. The scripts above reproduce the tables in the report. Timing excludes MAT loading and reference checks.

## Numeric outputs

The archived serial reference-check outputs contain beta, attraction, repulsion, Z, P and gradient for each input. Join and decompress the parts in filename order:

    mkdir -p decoded
    for graph in k49_norm_10NN com-Amazon coPapersDBLP; do
        cat submission/numeric/$graph.bin.gz.part-* | gzip -dc > decoded/$graph.bin
    done
    (cd decoded && sha256sum -c ../submission/numeric/SHA256SUMS)

The files use little-endian signed 64-bit integers and binary64 doubles. In order: n and nnz, Z, P[nnz], beta[n], attraction[2n], repulsion[2n], gradient[2n]. Each two-dimensional array interleaves x and y per point. P uses the input CSC ordering. The source can regenerate a dump by setting TSNE_CHECK_DUMP to the output filename and running the serial build on data/GRAPH.

Implementation and benchmarks were developed with OpenAI Codex assistance. Mathematical references are listed in the official assignment README.
