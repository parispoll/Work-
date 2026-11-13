#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>
#ifdef TSNE_CILK
#include <cilk/cilk.h>
#define TSNE_FOR cilk_for
static void zero_double(void *p) { *(double *)p = 0.0; }
static void add_double(void *a, void *b) { *(double *)a += *(double *)b; }
static void zero_i64(void *p) { *(int64_t *)p = 0; }
static void add_i64(void *a, void *b) { *(int64_t *)a += *(int64_t *)b; }
#else
#define TSNE_FOR for
#endif
#if defined(TSNE_PTHREADS) || defined(TSNE_CILK)
#include <pthread.h>
#define TSNE_TREE_MUTEX
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef TSNE_PTHREADS
static unsigned pthread_override;
static unsigned pthread_count(void);

typedef int64_t (*IndexWork)(void *, int64_t);
typedef struct {
    IndexWork work;
    void *context;
    int64_t begin, end, total;
} IndexJob;

static void *index_worker(void *arg)
{
    IndexJob *job = arg;
    for (int64_t i = job->begin; i < job->end; ++i) {
        int64_t result = job->work(job->context, i);
        if (result < 0) {
            job->total = -1;
            break;
        }
        job->total += result;
    }
    return NULL;
}

static int64_t pthread_indices(int64_t n, IndexWork work, void *context)
{
    if (n <= 0)
        return 0;
    unsigned threads = pthread_count();
    if (threads > (uint64_t)n)
        threads = (unsigned)n;
    pthread_t *ids = threads > 1 ? calloc(threads, sizeof *ids) : NULL;
    IndexJob *jobs = threads > 1 ? calloc(threads, sizeof *jobs) : NULL;
    if (!ids || !jobs) {
        free(ids);
        free(jobs);
        IndexJob all = {work, context, 0, n, 0};
        index_worker(&all);
        return all.total;
    }
    int64_t begin = 0;
    for (unsigned k = 0; k < threads; ++k) {
        int64_t end = begin + n/threads + (k < n%threads);
        jobs[k] = (IndexJob){work, context, begin, end, 0};
        begin = end;
    }
    unsigned started = 0;
    for (; started + 1 < threads; ++started)
        if (pthread_create(&ids[started], NULL, index_worker, &jobs[started]))
            break;
    for (unsigned k = started; k < threads; ++k)
        index_worker(&jobs[k]);
    for (unsigned k = 0; k < started; ++k)
        if (pthread_join(ids[k], NULL))
            abort();
    int64_t total = 0;
    for (unsigned k = 0; k < threads; ++k) {
        if (jobs[k].total < 0) {
            total = -1;
            break;
        }
        total += jobs[k].total;
    }
    free(ids);
    free(jobs);
    return total;
}
#endif

/* One vertex: w contains only positive edge weights. p is a separate
   array of degree elements, and beta receives the fitted exponent. */
static double distribution(const double *w, size_t degree, double max,
                           double beta, double *p)
{
    double total = 0.0;
    for (size_t j = 0; j < degree; ++j) {
        double ratio = w[j] / max;
        double log_ratio = ratio > 0.0 ? log(ratio) : log(w[j]) - log(max);
        p[j] = exp(beta * log_ratio);
        total += p[j];
    }
    double entropy = 0.0;
    for (size_t j = 0; j < degree; ++j) {
        p[j] /= total;
        if (p[j] > 0.0)
            entropy -= p[j] * log(p[j]);
    }
    return entropy;
}

/* Returns -1 for invalid inputs, 0 if within tolerance (or uniform per
   assignment), and 1 if the target is unreachable to that tolerance. */
int tsne_conditional(const double *w, size_t degree, double u,
                     double *p, double *beta)
{
    const double tolerance = 1e-5;
    if (!beta || !isfinite(u) || u < 1.0 || (degree && (!w || !p)))
        return -1;
    *beta = 0.0;
    if (!degree)
        return 0;

    double min = w[0], max = w[0];
    for (size_t j = 0; j < degree; ++j) {
        if (!isfinite(w[j]) || w[j] <= 0.0)
            return -1;
        if (w[j] < min) min = w[j];
        if (w[j] > max) max = w[j];
    }
    if (min == max || u >= (double)degree) {
        for (size_t j = 0; j < degree; ++j)
            p[j] = 1.0 / (double)degree;
        return 0;
    }

    const double target = log(u);
    double lo = 0.0, hi = 1.0;
    double entropy = distribution(w, degree, max, hi, p);
    for (unsigned k = 0; entropy - target > tolerance && k < 64; ++k) {
        lo = hi;
        hi *= 2.0;
        entropy = distribution(w, degree, max, hi, p);
    }
    *beta = hi;
    if (fabs(entropy - target) <= tolerance)
        return 0;
    if (entropy > target)
        return 1; /* e.g. tied maximum weights impose a lower entropy bound */

    for (unsigned k = 0; k < 64; ++k) {
        *beta = lo + (hi - lo) * 0.5;
        entropy = distribution(w, degree, max, *beta, p);
        if (fabs(entropy - target) <= tolerance)
            return 0;
        if (entropy > target)
            lo = *beta;
        else
            hi = *beta;
    }
    return 1;
}

typedef struct {
    int64_t n, nnz;
    const int64_t *colptr, *row;
    const double *weights;
    double u, *p, *beta;
} ProbabilityJob;

static int64_t conditional_row(void *arg, int64_t i)
{
    const ProbabilityJob *g = arg;
    int64_t begin = g->colptr[i], end = g->colptr[i+1];
    if (begin < 0 || begin > end || end > g->nnz)
        return -1;
    for (int64_t k = begin; k < end; ++k)
        if (g->row[k] < 0 || g->row[k] >= g->n || g->row[k] == i ||
            (k > begin && g->row[k] <= g->row[k-1]))
            return -1;
    return tsne_conditional(end > begin ? g->weights + begin : NULL,
                            (size_t)(end-begin), g->u,
                            end > begin ? g->p + begin : NULL, &g->beta[i]);
}

static int64_t symmetric_row(void *arg, int64_t i)
{
    const ProbabilityJob *g = arg;
    const int64_t *colptr = g->colptr, *row = g->row;
    for (int64_t k = colptr[i]; k < colptr[i+1]; ++k) {
        int64_t j = row[k];
        int64_t lo = colptr[j], hi = colptr[j+1];
        while (lo < hi) {
            int64_t mid = lo + (hi-lo)/2;
            if (row[mid] < i) lo = mid+1;
            else hi = mid;
        }
        if (lo == colptr[j+1] || row[lo] != i || g->weights[k] != g->weights[lo])
            return -1;
        if (i < j) {
            double value = (g->p[k] + g->p[lo]) / (2.0*(double)g->n);
            g->p[k] = g->p[lo] = value;
        }
    }
    return 0;
}

/* Build P in the same CSC layout as W. Each column is also the
   corresponding neighbor list because W is symmetric. */
int tsne_probabilities(int64_t n, int64_t nnz, const int64_t *colptr,
                       const int64_t *row, const double *weights, double u,
                       double *p, double *beta, int64_t *unconverged)
{
    if (n <= 0 || nnz < 0 || !colptr || !beta || !unconverged ||
        (nnz && (!row || !weights || !p)) ||
        colptr[0] != 0 || colptr[n] != nnz)
        return -1;
    ProbabilityJob job = {n, nnz, colptr, row, weights, u, p, beta};
#ifdef TSNE_PTHREADS
    int64_t missed = pthread_indices(n, conditional_row, &job);
    if (missed < 0)
        return -1;
    *unconverged = missed;
    return (int)pthread_indices(n, symmetric_row, &job);
#else
#ifdef TSNE_CILK
    int64_t cilk_reducer(zero_i64, add_i64) missed = 0;
    int64_t cilk_reducer(zero_i64, add_i64) invalid = 0;
#else
    int64_t missed = 0;
    int invalid = 0;
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64) reduction(+:missed,invalid)
#endif
    TSNE_FOR (int64_t i = 0; i < n; ++i) {
        int64_t status = conditional_row(&job, i);
        if (status < 0)
            invalid += 1;
        else
            missed += status;
    }
    if (invalid)
        return -1;
    *unconverged = missed;
    /* One owner per undirected edge; no other iteration reads or writes
       its two probability entries. The preceding loop has finished. */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64) reduction(+:invalid)
#endif
    TSNE_FOR (int64_t i = 0; i < n; ++i)
        if (symmetric_row(&job, i) < 0)
            invalid += 1;
    return invalid ? -1 : 0;
#endif
}

/* P is symmetric, so CSC column i lists the neighbors of vertex i.
   Y and force store two adjacent coordinates per vertex. */
typedef struct {
    const int64_t *colptr, *row;
    const double *p, *y;
    double *force;
} AttractionJob;

static int64_t attraction_row(void *arg, int64_t i)
{
    const AttractionJob *job = arg;
    const int64_t *colptr = job->colptr, *row = job->row;
    const double *p = job->p, *y = job->y;
    double fx = 0.0, fy = 0.0;
    for (int64_t k = colptr[i]; k < colptr[i + 1]; ++k) {
        int64_t j = row[k];
        double dx = y[2*i] - y[2*j], dy = y[2*i+1] - y[2*j+1];
        double a = p[k] / (1.0 + dx*dx + dy*dy);
        fx += a * dx;
        fy += a * dy;
    }
    job->force[2*i] = fx;
    job->force[2*i+1] = fy;
    return 0;
}

void tsne_attraction(int64_t n, const int64_t *colptr, const int64_t *row,
                     const double *p, const double *y, double *force)
{
    AttractionJob job = {colptr, row, p, y, force};
#ifdef TSNE_PTHREADS
    (void)pthread_indices(n, attraction_row, &job);
#else
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64)
#endif
    TSNE_FOR (int64_t i = 0; i < n; ++i)
        attraction_row(&job, i);
#endif
}

/* Exact baseline: Z counts ordered pairs. Each vertex accumulates its
   own numerator; the common normalization is applied after the loop. */
double tsne_repulsion_exact(int64_t n, const double *y, double *force)
{
#ifdef TSNE_CILK
    double cilk_reducer(zero_double, add_double) z = 0.0;
#else
    double z = 0.0;
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:z)
#endif
    TSNE_FOR (int64_t i = 0; i < n; ++i) {
        double zi = 0.0, fx = 0.0, fy = 0.0;
        for (int64_t j = 0; j < n; ++j) {
            if (i == j)
                continue;
            double dx = y[2*i] - y[2*j], dy = y[2*i+1] - y[2*j+1];
            double q = 1.0 / (1.0 + dx*dx + dy*dy);
            zi += q;
            fx += q*q*dx;
            fy += q*q*dy;
        }
        z += zi;
        force[2*i] = fx;
        force[2*i+1] = fy;
    }
    double normalization = z;
    if (normalization > 0.0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        TSNE_FOR (int64_t i = 0; i < 2*n; ++i)
            force[i] /= normalization;
    }
    return normalization;
}

typedef struct {
    int64_t begin, end;
    size_t child[4]; /* zero means absent; the root itself has index zero */
    double cx, cy, half, mx, my;
} Quad;

typedef struct {
    const double *y;
    int64_t *order, *scratch;
    Quad *cells;
    size_t count, capacity;
#ifdef TSNE_TREE_MUTEX
    pthread_mutex_t cells_lock;
#endif
} Tree;

typedef struct { double tree, centers, walk, normalize; } PhaseTimes;

static double phase_now(void)
{
    struct timespec t;
#ifdef CLOCK_MONOTONIC
    if (clock_gettime(CLOCK_MONOTONIC, &t))
        abort();
#else
    if (!timespec_get(&t, TIME_UTC))
        abort();
#endif
    return (double)t.tv_sec + 1e-9*(double)t.tv_nsec;
}

static int64_t center_one(void *arg, int64_t index)
{
    Tree *t = arg;
    Quad *c = &t->cells[index];
    double sx = 0.0, sy = 0.0;
    for (int64_t k = c->begin; k < c->end; ++k) {
        int64_t i = t->order[k];
        sx += t->y[2*i];
        sy += t->y[2*i+1];
    }
    c->mx = sx/(double)(c->end-c->begin);
    c->my = sy/(double)(c->end-c->begin);
    return 0;
}

static unsigned quadrant(double x, double y, double cx, double cy)
{
    return (unsigned)(x >= cx) + 2u*(unsigned)(y >= cy);
}

/* Cells can move during realloc, so builders retain only indices.
   Reserve and publish use the same lock; the walk starts after the build. */
static int reserve_quad(Tree *t, size_t *index)
{
    int failed = 0;
#ifdef TSNE_TREE_MUTEX
    if (pthread_mutex_lock(&t->cells_lock))
        return -1;
#endif
#ifdef _OPENMP
#pragma omp critical(tsne_cells)
#endif
    {
        if (t->count == t->capacity) {
            if (t->capacity > SIZE_MAX / sizeof(Quad) / 2)
                failed = 1;
            else {
                size_t capacity = t->capacity ? 2*t->capacity : 64;
                Quad *cells = realloc(t->cells, capacity * sizeof *cells);
                if (!cells)
                    failed = 1;
                else {
                    t->cells = cells;
                    t->capacity = capacity;
                }
            }
        }
        if (!failed)
            *index = t->count++;
    }
#ifdef TSNE_TREE_MUTEX
    if (pthread_mutex_unlock(&t->cells_lock))
        abort();
#endif
    return failed ? -1 : 0;
}

static int build_quad(Tree *t, int64_t begin, int64_t end,
                      double cx, double cy, double half, unsigned depth,
                      size_t *out);

#ifdef TSNE_PTHREADS
typedef struct {
    Tree *tree;
    Quad *parent;
    const int64_t *offsets;
    double half;
    unsigned quadrants[4];
} BuildJob;

static int64_t build_root_child(void *arg, int64_t i)
{
    BuildJob *job = arg;
    unsigned q = job->quadrants[i];
    double h = job->half;
    Quad *p = job->parent;
    return build_quad(job->tree, job->offsets[q], job->offsets[q+1],
                      p->cx + ((q & 1) ? h : -h),
                      p->cy + ((q & 2) ? h : -h), h, 1, &p->child[q]);
}

typedef struct { double *force, z; } NormalizeJob;

static int64_t normalize_coordinate(void *arg, int64_t i)
{
    NormalizeJob *job = arg;
    job->force[i] /= job->z;
    return 0;
}
#endif

static int build_quad(Tree *t, int64_t begin, int64_t end,
                      double cx, double cy, double half, unsigned depth,
                      size_t *out)
{
    size_t index;
    if (reserve_quad(t, &index))
        return -1;
    *out = index;
    Quad node = {.begin=begin, .end=end, .cx=cx, .cy=cy, .half=half};
    int64_t counts[4] = {0};
    for (int64_t k = begin; k < end; ++k) {
        int64_t i = t->order[k];
        double x = t->y[2*i], y = t->y[2*i+1];
        ++counts[quadrant(x, y, cx, cy)];
    }
    if (end-begin > 16 && depth < 32 && half > 0.0) {
        int64_t offsets[5] = {begin};
        for (unsigned q = 0; q < 4; ++q)
            offsets[q+1] = offsets[q] + counts[q];
        int64_t next[4] = {offsets[0], offsets[1], offsets[2], offsets[3]};
        for (int64_t k = begin; k < end; ++k) {
            int64_t i = t->order[k];
            unsigned q = quadrant(t->y[2*i], t->y[2*i+1], cx, cy);
            t->scratch[next[q]++] = i;
        }
        for (int64_t k = begin; k < end; ++k)
            t->order[k] = t->scratch[k];
        double h = half * 0.5;
#ifdef TSNE_CILK
        if (depth < 5 && end-begin >= 4096) {
            int failed[4] = {0};
            cilk_for (unsigned q = 0; q < 4; ++q)
                if (counts[q])
                    failed[q] = build_quad(t, offsets[q], offsets[q+1],
                        cx + ((q & 1) ? h : -h), cy + ((q & 2) ? h : -h),
                        h, depth+1, &node.child[q]);
            for (unsigned q = 0; q < 4; ++q)
                if (failed[q])
                    return -1;
        } else
#endif
#ifdef TSNE_PTHREADS
        if (depth == 0 && end-begin >= 4096 && pthread_count() > 1) {
            BuildJob job = {.tree=t, .parent=&node, .offsets=offsets, .half=h};
            int64_t active = 0;
            for (unsigned q = 0; q < 4; ++q)
                if (counts[q])
                    job.quadrants[active++] = q;
            if (pthread_indices(active, build_root_child, &job) < 0)
                return -1;
        } else
#endif
#ifdef _OPENMP
        if (omp_get_num_threads() > 1 && depth < 5 && end-begin >= 4096) {
            int failed[4] = {0};
            /* Sibling tasks use disjoint ranges of order and scratch. */
#pragma omp taskgroup
            {
                for (unsigned q = 0; q < 4; ++q) {
                    if (!counts[q])
                        continue;
                    int64_t first = offsets[q], last = offsets[q+1];
                    double child_x = cx + ((q & 1) ? h : -h);
                    double child_y = cy + ((q & 2) ? h : -h);
#pragma omp task firstprivate(t, q, first, last, child_x, child_y, h, depth) shared(node, failed)
                    {
                        failed[q] = build_quad(t, first, last, child_x, child_y,
                                               h, depth+1, &node.child[q]);
                    }
                }
            }
            for (unsigned q = 0; q < 4; ++q)
                if (failed[q])
                    return -1;
        } else
#endif
        {
        for (unsigned q = 0; q < 4; ++q)
            if (counts[q] && build_quad(t, offsets[q], offsets[q+1],
                  cx + ((q & 1) ? h : -h), cy + ((q & 2) ? h : -h),
                  h, depth+1, &node.child[q]))
                return -1;
        }
    }
#ifdef TSNE_TREE_MUTEX
    if (pthread_mutex_lock(&t->cells_lock))
        return -1;
#endif
#ifdef _OPENMP
#pragma omp critical(tsne_cells)
#endif
    {
        t->cells[index] = node;
    }
#ifdef TSNE_TREE_MUTEX
    if (pthread_mutex_unlock(&t->cells_lock))
        abort();
#endif
    return 0;
}

static void add_repulsion(double dx, double dy, double count,
                          double *z, double *fx, double *fy)
{
    double q = 1.0 / (1.0 + dx*dx + dy*dy);
    *z += count*q;
    *fx += count*q*q*dx;
    *fy += count*q*q*dy;
}

static void walk_quad(const Tree *t, size_t index, int64_t i, int contains,
                      double theta, double *z, double *fx, double *fy)
{
    const Quad *c = &t->cells[index];
    double x = t->y[2*i], y = t->y[2*i+1];
    int has_children = c->child[0] || c->child[1] || c->child[2] || c->child[3];
    if (!has_children) {
        for (int64_t k = c->begin; k < c->end; ++k) {
            int64_t j = t->order[k];
            if (j != i)
                add_repulsion(x-t->y[2*j], y-t->y[2*j+1], 1.0, z, fx, fy);
        }
        return;
    }
    double dx = x-c->mx, dy = y-c->my;
    double diagonal = 2.8284271247461901*c->half;
    if (!contains && diagonal*diagonal < theta*theta*(dx*dx + dy*dy)) {
        add_repulsion(dx, dy, (double)(c->end-c->begin), z, fx, fy);
        return;
    }
    unsigned own = quadrant(x, y, c->cx, c->cy);
    for (unsigned q = 0; q < 4; ++q)
        if (c->child[q])
            walk_quad(t, c->child[q], i, contains && q == own, theta, z, fx, fy);
}

#ifdef TSNE_PTHREADS
typedef struct {
    const Tree *tree;
    size_t root;
    int64_t begin, end;
    double theta, *force, z;
} WalkJob;

static void *walk_worker(void *arg)
{
    WalkJob *job = arg;
    double z = 0.0;
    for (int64_t i = job->begin; i < job->end; ++i) {
        double zi = 0.0, fx = 0.0, fy = 0.0;
        walk_quad(job->tree, job->root, i, 1, job->theta, &zi, &fx, &fy);
        job->force[2*i] = fx;
        job->force[2*i+1] = fy;
        z += zi;
    }
    job->z = z;
    return NULL;
}

static int pthread_walk(const Tree *t, size_t root, int64_t n, double theta,
                        double *force, double *z, unsigned threads)
{
    if (threads > (uint64_t)n)
        threads = (unsigned)n;
    if (!threads)
        return -1;
    pthread_t *ids = calloc(threads, sizeof *ids);
    WalkJob *jobs = calloc(threads, sizeof *jobs);
    if (!ids || !jobs) {
        free(ids);
        free(jobs);
        return -1;
    }
    int64_t begin = 0, chunk = n/threads, extra = n%threads;
    unsigned started = 0;
    for (unsigned k = 0; k < threads; ++k) {
        int64_t end = begin + chunk + (k < extra);
        jobs[k] = (WalkJob){.tree=t, .root=root, .begin=begin, .end=end,
                            .theta=theta, .force=force};
        if (pthread_create(&ids[k], NULL, walk_worker, &jobs[k]))
            break;
        ++started;
        begin = end;
    }
    *z = 0.0;
    for (unsigned k = 0; k < started; ++k) {
        /* These are joinable threads owned exclusively by this caller. */
        if (pthread_join(ids[k], NULL))
            abort();
        *z += jobs[k].z;
    }
    free(ids);
    free(jobs);
    return started == threads ? 0 : -1;
}

static unsigned pthread_count(void)
{
    if (pthread_override)
        return pthread_override;
    const char *value = getenv("TSNE_THREADS");
    if (!value)
        return 2;
    char *end;
    unsigned long count = strtoul(value, &end, 10);
    return end != value && !*end && count >= 1 && count <= 1024
           ? (unsigned)count : 0;
}
#endif

static int repulsion_bh(int64_t n, const double *y, double theta,
                        double *force, double *z_out, unsigned threads,
                        PhaseTimes *times)
{
#ifndef TSNE_PTHREADS
    (void)threads;
#endif
    if (n < 0 || !z_out || !isfinite(theta) || theta < 0 ||
        (n && (!y || !force)) || (uint64_t)n > SIZE_MAX / (2*sizeof(double)))
        return -1;
    *z_out = 0.0;
    if (times)
        *times = (PhaseTimes){0};
    if (!n)
        return 0;
    double start = times ? phase_now() : 0.0;
    double xmin=y[0], xmax=y[0], ymin=y[1], ymax=y[1];
    for (int64_t i = 0; i < n; ++i) {
        double x=y[2*i], yy=y[2*i+1];
        if (!isfinite(x) || !isfinite(yy))
            return -1;
        xmin=fmin(xmin,x); xmax=fmax(xmax,x);
        ymin=fmin(ymin,yy); ymax=fmax(ymax,yy);
    }
    double half = fmax(xmax-xmin, ymax-ymin)*0.5;
    if (!isfinite(half))
        return -1;
    Tree t = {.y=y};
#ifdef TSNE_TREE_MUTEX
    if (pthread_mutex_init(&t.cells_lock, NULL))
        return -1;
#endif
    t.order = malloc((size_t)n * sizeof *t.order);
    t.scratch = malloc((size_t)n * sizeof *t.scratch);
    int result = -1;
#ifdef TSNE_CILK
    double cilk_reducer(zero_double, add_double) z = 0.0;
#else
    double z = 0.0;
#endif
    if (!t.order || !t.scratch)
        goto done;
    for (int64_t i = 0; i < n; ++i)
        t.order[i] = i;
    size_t root;
    int build_status;
#ifdef _OPENMP
#pragma omp parallel
    {
#pragma omp single
#endif
        build_status = build_quad(&t, 0, n, xmin+(xmax-xmin)*0.5,
                                  ymin+(ymax-ymin)*0.5, half, 0, &root);
#ifdef _OPENMP
    }
#endif
    if (build_status)
        goto done;
    if (times) {
        double now = phase_now();
        times->tree = now-start;
        start = now;
    }
    int64_t cells = (int64_t)t.count;
#ifdef TSNE_PTHREADS
    (void)pthread_indices(cells, center_one, &t);
#else
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64)
#endif
    TSNE_FOR (int64_t k = 0; k < cells; ++k)
        center_one(&t, k);
#endif
    if (times) {
        double now = phase_now();
        times->centers = now-start;
        start = now;
    }
#ifdef TSNE_PTHREADS
    if (threads != 1) {
        if (pthread_walk(&t, root, n, theta, force, &z, threads))
            goto done;
    } else
#endif
    {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64) reduction(+:z)
#endif
    TSNE_FOR (int64_t i = 0; i < n; ++i) {
        double zi=0.0, fx=0.0, fy=0.0;
        walk_quad(&t, root, i, 1, theta, &zi, &fx, &fy);
        z += zi;
        force[2*i]=fx;
        force[2*i+1]=fy;
    }
    }
    double normalization = z;
    if (times) {
        double now = phase_now();
        times->walk = now-start;
        start = now;
    }
    if (normalization > 0.0) {
#ifdef TSNE_PTHREADS
        NormalizeJob job = {force, normalization};
        (void)pthread_indices(2*n, normalize_coordinate, &job);
#else
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        TSNE_FOR (int64_t i = 0; i < 2*n; ++i)
            force[i] /= normalization;
#endif
    }
    *z_out = normalization;
    if (times)
        times->normalize = phase_now()-start;
    result = 0;
done:
#ifdef TSNE_TREE_MUTEX
    pthread_mutex_destroy(&t.cells_lock);
#endif
    free(t.order);
    free(t.scratch);
    free(t.cells);
    return result;
}

int tsne_repulsion_bh(int64_t n, const double *y, double theta,
                      double *force, double *z_out)
{
#ifdef TSNE_PTHREADS
    return repulsion_bh(n, y, theta, force, z_out, pthread_count(), NULL);
#else
    return repulsion_bh(n, y, theta, force, z_out, 1, NULL);
#endif
}

#ifdef TSNE_PTHREADS
typedef struct {
    const double *attraction, *repulsion;
    double *gradient;
} GradientJob;

static int64_t gradient_coordinate(void *arg, int64_t i)
{
    const GradientJob *g = arg;
    g->gradient[i] = 4.0*(g->attraction[i] - g->repulsion[i]);
    return 0;
}
#endif

/* Output may alias attraction or repulsion for in-place assembly. */
void tsne_gradient(int64_t n, const double *attraction,
                   const double *repulsion, double *gradient)
{
#ifdef TSNE_PTHREADS
    GradientJob job = {attraction, repulsion, gradient};
    (void)pthread_indices(2*n, gradient_coordinate, &job);
#else
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    TSNE_FOR (int64_t i = 0; i < 2*n; ++i)
        gradient[i] = 4.0 * (attraction[i] - repulsion[i]);
#endif
}

#if defined(TSNE_SELF_TEST)
#include <stdio.h>

int main(void)
{
    double p[3], beta;
    const double equal[] = {3, 3, 3};
    const double weighted[] = {1, 2, 4};
    const double tied[] = {1, 4, 4};
    if (tsne_conditional(equal, 3, 2, p, &beta) || beta != 0 ||
        fabs(p[0] - 1.0 / 3.0) > 1e-12 || p[0] != p[1] || p[1] != p[2])
        return 1;
    if (tsne_conditional(weighted, 3, 10, p, &beta) || beta != 0 ||
        fabs(p[0] + p[1] + p[2] - 1.0) > 1e-12 ||
        p[0] != p[1] || p[1] != p[2])
        return 1;
    if (tsne_conditional(weighted, 3, 2, p, &beta) || beta <= 0 ||
        !(p[0] > 0 && p[0] < p[1] && p[1] < p[2]) ||
        fabs(p[0] + p[1] + p[2] - 1.0) > 1e-12)
        return 1;
    double entropy = -p[0]*log(p[0]) - p[1]*log(p[1]) - p[2]*log(p[2]);
    if (fabs(entropy - log(2.0)) > 1e-5)
        return 1;
    if (tsne_conditional(tied, 3, 1.5, p, &beta) != 1 ||
        fabs(p[1] - 0.5) > 1e-12 || p[1] != p[2])
        return 1;
    /* Three vertices in a path. Middle vertex sends half to each end. */
    const int64_t colptr[] = {0, 1, 3, 4}, row[] = {1, 0, 2, 1};
    const double w[] = {1, 1, 1, 1};
    double symmetric[4], exponents[3];
    int64_t unconverged;
    if (tsne_probabilities(3, 4, colptr, row, w, 10, symmetric, exponents,
                           &unconverged) || unconverged)
        return 1;
    for (size_t k = 0; k < 4; ++k)
        if (fabs(symmetric[k] - 0.25) > 1e-12)
            return 1;
    const double y[] = {0, 0, 1, 1, 1, 3};
    const double expected[] = {-1.0/12, -1.0/12, 1.0/12, -1.0/60, 0, 0.1};
    double force[6];
    tsne_attraction(3, colptr, row, symmetric, y, force);
    for (size_t i = 0; i < 6; ++i)
        if (fabs(force[i] - expected[i]) > 1e-12)
            return 1;
    const double pair[] = {0, 0, 1, 1};
    double z = tsne_repulsion_exact(2, pair, force);
    if (fabs(z - 2.0/3) > 1e-12)
        return 1;
    for (size_t i = 0; i < 4; ++i)
        if (fabs(force[i] - (i < 2 ? -1.0/6 : 1.0/6)) > 1e-12)
            return 1;
    /* Coincident vertices still count as a pair; self-interactions don't. */
    const double coincident[] = {1, 2, 1, 2};
    if (tsne_repulsion_exact(2, coincident, force) != 2.0)
        return 1;
    for (size_t i = 0; i < 4; ++i)
        if (force[i] != 0.0)
            return 1;
    if (tsne_repulsion_exact(1, pair, force) != 0.0 ||
        force[0] != 0.0 || force[1] != 0.0)
        return 1;
    double points[192], exact[192], approx[192], bh_z;
    for (int64_t i = 0; i < 96; ++i) {
        points[2*i] = (double)(i % 8);
        points[2*i+1] = (double)(i / 8);
    }
    z = tsne_repulsion_exact(96, points, exact);
    if (tsne_repulsion_bh(96, points, 0, approx, &bh_z) ||
        fabs(z-bh_z) > 1e-12*z)
        return 1;
    for (size_t i = 0; i < 192; ++i)
        if (fabs(exact[i]-approx[i]) > 1e-12)
            return 1;
    for (size_t i = 0; i < 192; ++i)
        points[i] = 1.0;
    if (tsne_repulsion_bh(96, points, 0.5, approx, &bh_z) || bh_z != 96*95)
        return 1;
    for (size_t i = 0; i < 192; ++i)
        if (approx[i] != 0.0)
            return 1;
    const double attr[] = {0.25, -0.5, -0.25, 0.5};
    const double rep[] = {0.125, -0.25, -0.125, 0.25};
    const double expected_gradient[] = {0.5, -1.0, -0.5, 1.0};
    tsne_gradient(2, attr, rep, force);
    for (size_t i = 0; i < 4; ++i)
        if (force[i] != expected_gradient[i])
            return 1;
    puts("probabilities, attraction, exact repulsion, Barnes-Hut and gradient: toy checks passed");
    return 0;
}
#elif defined(TSNE_CHECK_REFERENCE)
#include "data.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#if defined(_OPENMP) || defined(TSNE_PTHREADS)
#include <string.h>

static int check_parallel(const graph_t *w, const state_t *s, const double *p,
                        const double *beta, const double *attr,
                        const double *rep, double z, int64_t missed)
{
    double *p1 = malloc((size_t)w->nnz * sizeof *p1);
    double *b1 = malloc((size_t)w->n * sizeof *b1);
    double *a1 = malloc(2 * (size_t)w->n * sizeof *a1);
    double *r1 = malloc(2 * (size_t)w->n * sizeof *r1);
#ifdef TSNE_PTHREADS
    int threads = (int)pthread_count();
    const char *backend = "Pthreads";
#else
    int threads = omp_get_max_threads();
    const char *backend = "OpenMP";
#endif
    int failed = 1;
    int64_t m1;
    double z1;
    if (!p1 || !b1 || !a1 || !r1)
        goto done;
#ifdef TSNE_PTHREADS
    pthread_override = 1;
#else
    omp_set_num_threads(1);
#endif
    if (tsne_probabilities(w->n, w->nnz, w->colptr, w->row, w->val, s->u,
                           p1, b1, &m1) ||
        tsne_repulsion_bh(w->n, s->Y0, s->theta, r1, &z1))
        goto done;
    tsne_attraction(w->n, w->colptr, w->row, p1, s->Y0, a1);
    int identical = m1 == missed &&
        !memcmp(p, p1, (size_t)w->nnz * sizeof *p1) &&
        !memcmp(beta, b1, (size_t)w->n * sizeof *b1) &&
        !memcmp(attr, a1, 2 * (size_t)w->n * sizeof *a1);
    double error = 0.0, scale = 0.0;
    for (int64_t i = 0; i < 2*w->n; ++i) {
        error = fmax(error, fabs(rep[i]-r1[i]));
        scale = fmax(scale, fabs(r1[i]));
    }
    double z_error = fabs(z-z1)/fmax(1.0, fabs(z1));
    tsne_gradient(w->n, a1, r1, a1);
#ifdef TSNE_PTHREADS
    pthread_override = 0;
#else
    omp_set_num_threads(threads);
#endif
    tsne_gradient(w->n, attr, rep, r1);
    double grad_error = 0.0, grad_scale = 0.0;
    for (int64_t i = 0; i < 2*w->n; ++i) {
        grad_error = fmax(grad_error, fabs(r1[i]-a1[i]));
        grad_scale = fmax(grad_scale, fabs(a1[i]));
    }
    printf("%s %d vs 1: P, beta, attraction identical=%s; Z relative difference=%.8g; repulsion normalized difference=%.8g; gradient normalized difference=%.8g\n",
           backend, threads, identical ? "yes" : "no", z_error, scale ? error/scale : error,
           grad_scale ? grad_error/grad_scale : grad_error);
    failed = !identical || z_error > 1e-11 || error > 1e-11*scale ||
             grad_error > 1e-11*fmax(grad_scale, 4.0*scale);
done:
#ifdef TSNE_PTHREADS
    pthread_override = 0;
#else
    omp_set_num_threads(threads);
#endif
    free(p1); free(b1); free(a1); free(r1);
    return failed;
}
#endif

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s data/GRAPH (without .mat)\n", argv[0]);
        return 2;
    }
    graph_t w = {0};
    state_t state = {0};
    ref_t reference = {0};
    double *p = NULL, *beta = NULL, *force = NULL, *repulsion = NULL;
    FILE *dump = NULL;
    int status = 1;
    if (read_graph(argv[1], &w) || read_state(argv[1], &state) ||
        read_ref(argv[1], &reference) || w.n != state.n || w.n != reference.n) {
        fprintf(stderr, "could not load consistent graph, state and reference\n");
        goto done;
    }
    p = malloc((size_t)w.nnz * sizeof *p);
    beta = malloc((size_t)w.n * sizeof *beta);
    force = malloc(2 * (size_t)w.n * sizeof *force);
    repulsion = malloc(2 * (size_t)w.n * sizeof *repulsion);
    int64_t unconverged;
    const int benchmark = getenv("TSNE_BENCHMARK") != NULL;
    double start = phase_now();
    if ((w.nnz && !p) || !beta || !force || !repulsion ||
        tsne_probabilities(w.n, w.nnz, w.colptr, w.row, w.val, state.u,
                           p, beta, &unconverged)) {
        fprintf(stderr, "could not build P from the symmetric graph\n");
        goto done;
    }
    double prob_seconds = phase_now()-start;
    long double mass = 0;
    double max_error = 0, max_reference = 0;
    for (int64_t k = 0; k < w.nnz; ++k)
        mass += p[k];
    for (int64_t i = 0; i < w.n; ++i) {
        max_error = fmax(max_error, fabs(beta[i] - reference.beta[i]));
        max_reference = fmax(max_reference, fabs(reference.beta[i]));
    }
    printf("nodes=%" PRId64 " nnz=%" PRId64 " u=%.6g\n", w.n, w.nnz, state.u);
    printf("P mass=%.12f unconverged=%" PRId64 "\n", (double)mass, unconverged);
    printf("beta max absolute error=%.8g; max reference magnitude=%.8g\n",
           max_error, max_reference);
    if (max_reference > 0)
        printf("beta max absolute error / max reference magnitude=%.8g\n",
               max_error / max_reference);
    start = phase_now();
    tsne_attraction(w.n, w.colptr, w.row, p, state.Y0, force);
    double attr_seconds = phase_now()-start;
    double force_error = 0.0, force_scale = 0.0;
    for (int64_t i = 0; i < 2*w.n; ++i) {
        if (!isfinite(force[i]) || !isfinite(reference.Fattr[i])) {
            fprintf(stderr, "non-finite attraction at index %" PRId64 "\n", i);
            goto done;
        }
        force_error = fmax(force_error, fabs(force[i] - reference.Fattr[i]));
        force_scale = fmax(force_scale, fabs(reference.Fattr[i]));
    }
    printf("attraction max absolute error=%.8g; normalized error=%.8g\n",
           force_error, force_scale > 0.0 ? force_error / force_scale : force_error);
    status = fabs((double)mass - 1.0) > 1e-9 ||
             max_error > 1e-4 * fmax(1.0, max_reference) ||
             force_error > 1e-4 * force_scale;
    double z;
    PhaseTimes phases;
#ifdef TSNE_PTHREADS
    unsigned threads = pthread_count();
#else
    unsigned threads = 1;
#endif
    if (repulsion_bh(w.n, state.Y0, state.theta, repulsion, &z, threads, &phases)) {
        fprintf(stderr, "Barnes-Hut failed\n");
        status = 1;
        goto done;
    }
    double rep_error = 0.0, rep_scale = 0.0;
    for (int64_t i = 0; i < 2*w.n; ++i) {
        if (!isfinite(repulsion[i]) || !isfinite(reference.Frep[i])) {
            status = 1;
            goto done;
        }
        rep_error = fmax(rep_error, fabs(repulsion[i] - reference.Frep[i]));
        rep_scale = fmax(rep_scale, fabs(reference.Frep[i]));
    }
    double z_error = fabs(z-reference.Z) / fabs(reference.Z);
    printf("Barnes-Hut theta=%.6g Z=%.12g Z relative error=%.8g; repulsion normalized error=%.8g\n",
           state.theta, z, z_error, rep_scale > 0.0 ? rep_error/rep_scale : rep_error);
    status = status || !isfinite(z_error) || z_error > 1e-2 ||
             rep_error > 1e-2 * rep_scale;
#if defined(_OPENMP) || defined(TSNE_PTHREADS)
    if (!benchmark && check_parallel(&w, &state, p, beta, force, repulsion, z, unconverged))
        status = 1;
#endif
    const char *dump_path = getenv("TSNE_CHECK_DUMP");
    if (dump_path) {
        size_t n = (size_t)w.n, nnz = (size_t)w.nnz;
        dump = fopen(dump_path, "wb");
        if (!dump || fwrite(&w.n, sizeof w.n, 1, dump) != 1 ||
            fwrite(&w.nnz, sizeof w.nnz, 1, dump) != 1 ||
            fwrite(&z, sizeof z, 1, dump) != 1 ||
            fwrite(p, sizeof *p, nnz, dump) != nnz ||
            fwrite(beta, sizeof *beta, n, dump) != n ||
            fwrite(force, sizeof *force, 2*n, dump) != 2*n ||
            fwrite(repulsion, sizeof *repulsion, 2*n, dump) != 2*n) {
            fprintf(stderr, "could not write comparison dump\n");
            status = 1;
            goto done;
        }
    }
    start = phase_now();
    tsne_gradient(w.n, force, repulsion, force);
    double grad_seconds = phase_now()-start;
    double grad_error = 0.0, grad_scale = 0.0;
    for (int64_t i = 0; i < 2*w.n; ++i) {
        double expected = 4.0 * (reference.Fattr[i] - reference.Frep[i]);
        if (!isfinite(force[i]) || !isfinite(expected)) {
            status = 1;
            goto done;
        }
        grad_error = fmax(grad_error, fabs(force[i] - expected));
        grad_scale = fmax(grad_scale, fabs(expected));
    }
    printf("gradient max absolute error=%.8g; normalized error=%.8g\n",
           grad_error, grad_scale > 0.0 ? grad_error/grad_scale : grad_error);
    status = status || grad_error > 4.0*(force_error + rep_error)
                                    + 1e-14*(force_scale + rep_scale);
    if (dump && fwrite(force, sizeof *force, 2*(size_t)w.n, dump) != 2*(size_t)w.n)
        status = 1;
    if (benchmark)
        printf("TIMING,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f\n",
               prob_seconds, attr_seconds, phases.tree, phases.centers,
               phases.walk, phases.normalize, grad_seconds);
    if (getenv("TSNE_BENCH_EXACT")) {
        if (w.n > 40000) {
            fprintf(stderr, "exact benchmark is limited to 40000 nodes\n");
            status = 1;
            goto done;
        }
        start = phase_now();
        double exact_z = tsne_repulsion_exact(w.n, state.Y0, force);
        double exact_seconds = phase_now()-start;
        double err = 0.0, scale = 0.0;
        for (int64_t i = 0; i < 2*w.n; ++i) {
            err = fmax(err, fabs(repulsion[i]-force[i]));
            scale = fmax(scale, fabs(force[i]));
        }
        double bh_seconds = phases.tree+phases.centers+phases.walk+phases.normalize;
        printf("EXACT,%.9f,%.9f,%.8g,%.8g,%.8g\n", exact_seconds, bh_seconds,
               exact_seconds/bh_seconds, fabs(z-exact_z)/exact_z,
               scale ? err/scale : err);
    }
done:
    if (dump && fclose(dump))
        status = 1;
    free(p);
    free(beta);
    free(force);
    free(repulsion);
    free_graph(&w);
    free(state.Y0);
    free(reference.beta);
    free(reference.Fattr);
    free(reference.Frep);
    return status;
}
#endif
