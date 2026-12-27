#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif

#include "ma_internal.h"

#include <stdlib.h>
#ifndef _WIN32
#include <unistd.h>
#endif

typedef struct {
    MaWorkerPool *pool;
    int tid;
} WorkerArg;

struct MaWorkerPool {
    int nthreads;
    ma_thread_t *threads;
    WorkerArg *args;

    ma_mutex_t mu;
    ma_cond_t cv_work;
    ma_cond_t cv_done;

    uint64_t gen;
    int pending;
    bool stop;
    bool use_steal;

    MaWorkFn fn;
    void *ctx;
    int count;
    int chunk;
    char pad_a[64];
    ma_atomic_int next_idx;
    char pad_b[64];
};

static void slice_range(int count, int nthreads, int tid, int *out_s, int *out_e) {
    int base = count / nthreads;
    int rem = count % nthreads;
    int s = tid * base + (tid < rem ? tid : rem);
    int e = s + base + (tid < rem ? 1 : 0);
    *out_s = s;
    *out_e = e;
}

static void *worker_entry(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    MaWorkerPool *p = wa->pool;
    int tid = wa->tid;
    uint64_t seen_gen = 0;

    for (;;) {
        ma_mutex_lock(&p->mu);
        while (!p->stop && p->gen == seen_gen) {
            ma_cond_wait(&p->cv_work, &p->mu);
        }
        if (p->stop) {
            ma_mutex_unlock(&p->mu);
            break;
        }
        seen_gen = p->gen;
        MaWorkFn fn = p->fn;
        void *ctx = p->ctx;
        int count = p->count;
        int chunk = p->chunk;
        int nt = p->nthreads;
        bool steal = p->use_steal;
        ma_mutex_unlock(&p->mu);

        if (fn) {
            if (steal) {
                for (;;) {
                    int s = ma_atomic_fetch_add(&p->next_idx, chunk);
                    if (s >= count) break;
                    int e = s + chunk;
                    if (e > count) e = count;
                    fn(ctx, s, e, tid);
                }
            } else {
                int s = 0, e = 0;
                slice_range(count, nt, tid, &s, &e);
                if (s < e) fn(ctx, s, e, tid);
            }
        }

        ma_mutex_lock(&p->mu);
        p->pending--;
        if (p->pending == 0) {
            ma_cond_signal(&p->cv_done);
        }
        ma_mutex_unlock(&p->mu);
    }
    return NULL;
}

static int detect_cpu_count(void) {
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return (si.dwNumberOfProcessors > 0) ? (int)si.dwNumberOfProcessors : 4;
#elif defined(_SC_NPROCESSORS_ONLN)
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    return (cpus > 0) ? (int)cpus : 4;
#else
    return 4;
#endif
}

MaWorkerPool *ma_pool_create(int nthreads) {
    if (nthreads <= 0) {
        nthreads = detect_cpu_count();
    }
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 32) nthreads = 32;

    MaWorkerPool *p = calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->nthreads = nthreads;
    ma_mutex_init(&p->mu);
    ma_cond_init(&p->cv_work);
    ma_cond_init(&p->cv_done);

    if (nthreads > 1) {
        p->threads = calloc((size_t)(nthreads - 1), sizeof(ma_thread_t));
        p->args = calloc((size_t)(nthreads - 1), sizeof(WorkerArg));
        if (!p->threads || !p->args) {
            free(p->threads);
            free(p->args);
            p->threads = NULL;
            p->args = NULL;
            p->nthreads = 1;
            return p;
        }
        for (int i = 1; i < nthreads; i++) {
            p->args[i - 1].pool = p;
            p->args[i - 1].tid = i;
            if (ma_thread_create(&p->threads[i - 1], worker_entry, &p->args[i - 1]) != 0) {
                p->nthreads = i;
                break;
            }
        }
    }
    return p;
}

void ma_pool_destroy(MaWorkerPool *p) {
    if (!p) return;
    if (p->nthreads > 1 && p->threads) {
        ma_mutex_lock(&p->mu);
        p->stop = true;
        ma_cond_broadcast(&p->cv_work);
        ma_mutex_unlock(&p->mu);
        for (int i = 1; i < p->nthreads; i++) {
            ma_thread_join(p->threads[i - 1]);
        }
    }
    free(p->threads);
    free(p->args);
    ma_mutex_destroy(&p->mu);
    ma_cond_destroy(&p->cv_work);
    ma_cond_destroy(&p->cv_done);
    free(p);
}

int ma_pool_threads(const MaWorkerPool *p) {
    return p ? p->nthreads : 1;
}

static void pool_dispatch(MaWorkerPool *p, int count, int chunk, bool steal, MaWorkFn fn, void *ctx) {
    if (count <= 0 || !fn) return;
    if (!p || p->nthreads <= 1 || count < (steal ? 2 : p->nthreads)) {
        fn(ctx, 0, count, 0);
        return;
    }

    ma_mutex_lock(&p->mu);
    p->fn = fn;
    p->ctx = ctx;
    p->count = count;
    p->chunk = (chunk >= 1) ? chunk : 1;
    p->use_steal = steal;
    ma_atomic_store_release(&p->next_idx, 0);
    p->pending = p->nthreads - 1;
    p->gen++;
    ma_cond_broadcast(&p->cv_work);
    ma_mutex_unlock(&p->mu);

    if (steal) {
        for (;;) {
            int s = ma_atomic_fetch_add(&p->next_idx, p->chunk);
            if (s >= count) break;
            int e = s + p->chunk;
            if (e > count) e = count;
            fn(ctx, s, e, 0);
        }
    } else {
        int s = 0, e = 0;
        slice_range(count, p->nthreads, 0, &s, &e);
        if (s < e) fn(ctx, s, e, 0);
    }

    ma_mutex_lock(&p->mu);
    while (p->pending > 0) {
        ma_cond_wait(&p->cv_done, &p->mu);
    }
    ma_mutex_unlock(&p->mu);
}

void ma_pool_run(MaWorkerPool *p, int count, MaWorkFn fn, void *ctx) {
    pool_dispatch(p, count, count, false, fn, ctx);
}

void ma_pool_run_steal(MaWorkerPool *p, int count, int chunk, MaWorkFn fn, void *ctx) {
    pool_dispatch(p, count, chunk, true, fn, ctx);
}
