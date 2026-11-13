#define _POSIX_C_SOURCE 200809L
#include "data.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

double tsne_repulsion_exact(int64_t n, const double *y, double *force);
int tsne_repulsion_bh(int64_t n, const double *y, double theta,
                      double *force, double *z_out);

static double now(void)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t))
        abort();
    return (double)t.tv_sec + 1e-9*(double)t.tv_nsec;
}

static int ascending(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s data/GRAPH\n", argv[0]);
        return 2;
    }
    state_t state = {0};
    if (read_state(argv[1], &state))
        return 1;
    const int sizes[] = {32, 64, 96, 128, 192, 256, 384, 512, 768,
                         1024, 1536, 2048, 3072, 4096, 8192};
    enum { MAX = 8192, REPS = 9 };
    double *y = malloc(2*MAX*sizeof *y);
    double *exact = malloc(2*MAX*sizeof *exact);
    double *bh = malloc(2*MAX*sizeof *bh);
    int rc = 1;
    if (!y || !exact || !bh || state.n < 2)
        goto done;
    puts("n,exact_median_s,bh_median_s,exact_over_bh,Z_relative_error,repulsion_normalized_error");
    for (size_t s = 0; s < sizeof sizes/sizeof *sizes; ++s) {
        int64_t n = sizes[s];
        if (n > state.n)
            break;
        for (int64_t i = 0; i < n; ++i) {
            /* Evenly spaced indices: both methods receive the same points. */
            int64_t j = i*(state.n/n) + i*(state.n%n)/n;
            y[2*i] = state.Y0[2*j];
            y[2*i+1] = state.Y0[2*j+1];
        }
        double te[REPS], tb[REPS], ze = 0, zb = 0;
        for (int r = -1; r < REPS; ++r) {
            for (int k = 0; k < 2; ++k) {
                double start = now();
                if ((r+k+1)%2 == 0) {
                    ze = tsne_repulsion_exact(n, y, exact);
                    if (r >= 0) te[r] = now()-start;
                } else {
                    if (tsne_repulsion_bh(n, y, state.theta, bh, &zb))
                        goto done;
                    if (r >= 0) tb[r] = now()-start;
                }
            }
        }
        double err = 0, scale = 0;
        for (int64_t k = 0; k < 2*n; ++k) {
            err = fmax(err, fabs(exact[k]-bh[k]));
            scale = fmax(scale, fabs(exact[k]));
        }
        qsort(te, REPS, sizeof *te, ascending);
        qsort(tb, REPS, sizeof *tb, ascending);
        printf("%lld,%.9f,%.9f,%.6f,%.8g,%.8g\n", (long long)n,
               te[REPS/2], tb[REPS/2], te[REPS/2]/tb[REPS/2],
               fabs(ze-zb)/ze, scale ? err/scale : err);
    }
    rc = 0;
done:
    free(state.Y0); free(y); free(exact); free(bh);
    return rc;
}
