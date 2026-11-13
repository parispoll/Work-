#!/usr/bin/env bash
set -euo pipefail
out=.tsne-results
test -s "$out/prediction.csv"
cp "$out/prediction.csv" "$out/prediction-before-measurement.csv"
head -1 "$out/phases.csv" > "$out/large.csv"
for backend in serial openmp pthreads cilk; do
    for p in 1 2; do
        if [[ $backend == serial && $p == 2 ]]; then continue; fi
        for r in 1 2 3; do
            log="$out/coPapersDBLP-$backend-$p-$r.log"
            TSNE_BENCHMARK=1 OMP_DYNAMIC=FALSE OMP_NUM_THREADS=$p TSNE_THREADS=$p CILK_NWORKERS=$p "$out/$backend" data/coPapersDBLP > "$log" 2>&1
            line=$(grep '^TIMING,' "$log")
            echo "coPapersDBLP,$backend,$p,$r,${line#TIMING,}" >> "$out/large.csv"
        done
    done
done
echo LARGE_PASSED
