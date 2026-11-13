#!/usr/bin/env bash
set -euo pipefail

# Run from the official template root. Pass the implementation path if
# it is not in the root, e.g. starter/graph-tsne-timing.c.
src=${1:-graph-tsne-probabilities.c}
repeats=${REPEATS:-3}
out=${OUT:-bench-first-two}
mkdir -p "$out"
flags=(-std=c11 -O2 -Wall -Wextra -Werror -DTSNE_CHECK_REFERENCE -Istarter)
cc "${flags[@]}" "$src" starter/data.c -lmatio -lm -o "$out/serial"
cc "${flags[@]}" -fopenmp "$src" starter/data.c -lmatio -lm -o "$out/openmp"
cc "${flags[@]}" -pthread -DTSNE_PTHREADS "$src" starter/data.c -lmatio -lm -o "$out/pthreads"
clang "${flags[@]}" -fopencilk -pthread -DTSNE_CILK "$src" starter/data.c -lmatio -lm -o "$out/cilk"

{
    uname -sm
    lscpu
    free -h
    cc --version
    clang --version
    printf 'Flags: %s\n' "${flags[*]}"
} > "$out/machine.txt"

echo 'graph,backend,workers,repeat,P_s,attraction_s,tree_s,centers_s,walk_s,normalize_s,gradient_s' > "$out/phases.csv"
for graph in k49_norm_10NN com-Amazon; do
    for backend in serial openmp pthreads cilk; do
        workers=(1 2)
        if [[ $backend == serial ]]; then workers=(1); fi
        for p in "${workers[@]}"; do
            for ((r=1; r<=repeats; ++r)); do
                log="$out/$graph-$backend-$p-$r.log"
                TSNE_BENCHMARK=1 OMP_DYNAMIC=FALSE OMP_NUM_THREADS=$p \
                    TSNE_THREADS=$p CILK_NWORKERS=$p \
                    "$out/$backend" "data/$graph" > "$log"
                line=$(grep '^TIMING,' "$log")
                echo "$graph,$backend,$p,$r,${line#TIMING,}" >> "$out/phases.csv"
            done
        done
    done
done

TSNE_BENCHMARK=1 TSNE_BENCH_EXACT=1 OMP_DYNAMIC=FALSE OMP_NUM_THREADS=2 \
    "$out/openmp" data/k49_norm_10NN > "$out/exact-k49-openmp-2.log"
grep '^EXACT,' "$out/exact-k49-openmp-2.log"
echo BENCHMARKS_PASSED
