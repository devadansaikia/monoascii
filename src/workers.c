#include "ma_internal.h"

#include <stdlib.h>
#include <unistd.h>

typedef struct {
    MaWorkerPool *pool;
    int tid;
} WorkerArg;

struct MaWorkerPool {
    int nthreads;
    pthread_t *threads;
    WorkerArg *args;

    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;

    uint64_t gen;
    int pending;
    bool stop;
    bool use_steal;

    MaWorkFn fn;
    void *ctx;
    int count;
    int chunk;
    char pad_a[64];
    int next_idx;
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
        pthread_mutex_lock(&p->mu);
        while (!p->stop && p->gen == seen_gen) {
            pthread_cond_wait(&p->cv_work, &p->mu);
        }
        if (p->stop) {
            pthread_mutex_unlock(&p->mu);
            break;
        }
        seen_gen = p->gen;
        MaWorkFn fn = p->fn;
        void *ctx = p->ctx;
        int count = p->count;
        int chunk = p->chunk;
        int nt = p->nthreads;
        bool steal = p->use_steal;
        pthread_mutex_unlock(&p->mu);

        if (fn) {
            if (steal) {
                for (;;) {
                    int s = __atomic_fetch_add(&p->next_idx, chunk, __ATOMIC_RELAXED);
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

        pthread_mutex_lock(&p->mu);
        p->pending--;
        if (p->pending == 0) {
            pthread_cond_signal(&p->cv_done);
        }
        pthread_mutex_unlock(&p->mu);
    }
    return NULL;
}

MaWorkerPool *ma_pool_create(int nthreads) {
    if (nthreads <= 0) {
        long cpus = sysconf(_SC_NPROCESSORS_ONLN);
        nthreads = (cpus > 0) ? (int)cpus : 4;
    }
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 32) nthreads = 32;

    MaWorkerPool *p = calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->nthreads = nthreads;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_work, NULL);
    pthread_cond_init(&p->cv_done, NULL);

    if (nthreads > 1) {
        p->threads = calloc((size_t)(nthreads - 1), sizeof(pthread_t));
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
            if (pthread_create(&p->threads[i - 1], NULL, worker_entry, &p->args[i - 1]) != 0) {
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
        pthread_mutex_lock(&p->mu);
        p->stop = true;
        pthread_cond_broadcast(&p->cv_work);
        pthread_mutex_unlock(&p->mu);
        for (int i = 1; i < p->nthreads; i++) {
            pthread_join(p->threads[i - 1], NULL);
        }
    }
    free(p->threads);
    free(p->args);
    pthread_mutex_destroy(&p->mu);
    pthread_cond_destroy(&p->cv_work);
    pthread_cond_destroy(&p->cv_done);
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

    pthread_mutex_lock(&p->mu);
    p->fn = fn;
    p->ctx = ctx;
    p->count = count;
    p->chunk = (chunk >= 1) ? chunk : 1;
    p->use_steal = steal;
    __atomic_store_n(&p->next_idx, 0, __ATOMIC_RELEASE);
    p->pending = p->nthreads - 1;
    p->gen++;
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->mu);

    if (steal) {
        for (;;) {
            int s = __atomic_fetch_add(&p->next_idx, p->chunk, __ATOMIC_RELAXED);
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

    pthread_mutex_lock(&p->mu);
    while (p->pending > 0) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    pthread_mutex_unlock(&p->mu);
}

void ma_pool_run(MaWorkerPool *p, int count, MaWorkFn fn, void *ctx) {
    pool_dispatch(p, count, count, false, fn, ctx);
}

void ma_pool_run_steal(MaWorkerPool *p, int count, int chunk, MaWorkFn fn, void *ctx) {
    pool_dispatch(p, count, chunk, true, fn, ctx);
}
