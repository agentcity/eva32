// VTM — CUDA-бэкенд, КАРКАС (задача 0244).
//
// Зачем. На Mac считает Metal (ADR 0021), на ПК с NVIDIA — ничего: 27B dense
// на CPU даёт 5–7 ток/с. Здесь — та же поверхность, что у Metal: GEMV kind 6/7
// (Q4_K/Q6_K) и kind 4 (int8), батчевый GEMM prefill (0214/0216), attention,
// декод-сессия (defer), граф токена (0204) и статистика. Ядра ещё не написаны:
// каждая операция честно возвращает «не взялся» (1/-1), вызывающий идёт
// прежним CPU-путём, прогон не падает и числа не меняет.
//
// Сборка. Makefile: WITH_CUDA=auto|0|1. При найденном nvcc этот TU компилируется
// в backend_cuda.o и линкуется -lcudart; иначе backend_scalar.c даёт заглушки
// тех же символов (VTM_WITH_CUDA=0). macOS/Linux без CUDA собираются как
// раньше; VTM_BACKEND=cuda без CUDA печатает понятную строку и откатывается на
// simd/scalar.
//
// Память. В отличие от Apple unified memory, у дискретной NVIDIA нет дешёвого
// zero-copy: mmap-регион контейнера лежит в host RAM, и доступ к нему с GPU
// пойдёт по PCIe. План — один раз скопировать веса в VRAM (кэш по
// (ptr, bytes), как кэш привязок Metal) и дальше читать их оттуда; арена пачки
// (0214) — один буфер на прогон, растущий по мере надобности. В каркасе
// device-памяти нет: vtm_cuda_batch_arena() возвращает -1, веса не копируются.
//
// Порядок работ и карта ядер — docs/cuda.md.

#include <cuda_runtime.h>

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vtm_backend.h"

// --- состояние --------------------------------------------------------------

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_avail = -1;                    // -1 — не проверяли, 0/1
static int g_mode = VTM_CUDA_OFF;           // OFF / FULL / BATCH
static vtm_cuda_stats g_stats;              // обнуляется статически

// Инициализация контекста CUDA сейчас — только запрос числа устройств:
// ядер нет, поэтому ни модуля, ни потоков, ни буферов не создаём. Ошибки
// (нет драйвера, нет устройства) — это не авария, а «CUDA недоступна»: ядро
// вернёт -1, вызывающий пойдёт CPU-путём.
static int cuda_probe(void) {
    int n = 0;
    cudaError_t err;

    if (g_avail >= 0) return g_avail;
    err = cudaGetDeviceCount(&n);
    if (err != cudaSuccess) {
        // cudaGetDeviceCount оставляет ошибку в last-error; гасим её, чтобы
        // она не «всплыла» на следующем вызове CUDA API.
        (void)cudaGetLastError();
        n = 0;
    }
    g_avail = n > 0 ? 1 : 0;
    g_stats.available = g_avail;
    return g_avail;
}

int vtm_cuda_available(void) {
    int r;
    pthread_mutex_lock(&g_lock);
    r = cuda_probe();
    pthread_mutex_unlock(&g_lock);
    return r;
}

int vtm_cuda_compiled(void) {
    return 1;
}

// Ядра ещё не реализованы (см. docs/cuda.md). Диспетчер не выбирает CUDA в
// auto, пока это 0; явный VTM_BACKEND=cuda работает как CPU-путь с честным
// сообщением. Когда ядра появятся — вернуть 1 (одна константа).
int vtm_cuda_ready(void) {
    return 0;
}

int vtm_cuda_active(void) {
    return __atomic_load_n(&g_mode, __ATOMIC_RELAXED) != VTM_CUDA_OFF;
}

int vtm_cuda_gemv_active(void) {
    return __atomic_load_n(&g_mode, __ATOMIC_RELAXED) == VTM_CUDA_FULL;
}

int vtm_cuda_mode(void) {
    return __atomic_load_n(&g_mode, __ATOMIC_RELAXED);
}

void vtm_cuda_set_mode(int mode) {
    if (mode < VTM_CUDA_OFF || mode > VTM_CUDA_BATCH) mode = VTM_CUDA_OFF;
    __atomic_store_n(&g_mode, mode, __ATOMIC_RELAXED);
}

void vtm_cuda_set_active(int on) {
    vtm_cuda_set_mode(on ? VTM_CUDA_FULL : VTM_CUDA_OFF);
}

// В каркасе device-буферов нет; функция нужна, чтобы будущий кэш весов/арены
// можно было закрыть из vtm_free() до munmap/free исходной памяти (как
// vtm_metal_forget_all). Сейчас — no-op, но атомарность состояния сохраняем.
void vtm_cuda_forget_all(void) {
    pthread_mutex_lock(&g_lock);
    g_stats.buffers = 0;
    g_stats.device_bytes = 0;
    pthread_mutex_unlock(&g_lock);
}

// Описатель бэкенда. Ядра — simd (на CUDA-машине это CPU-путь до появления
// CUDA-ядер), имя "cuda" — чтобы выбор бэкенда и логи были честными.
// Вызывается из vtm_backend_by_name() при выборе; гонок с потоками нет
// (выбор бэкенда — однопоточная инициализация загрузчика).
const vtm_backend *vtm_backend_cuda(void) {
    static vtm_backend b;
    static int ready = 0;

    if (!ready) {
        b = vtm_backend_simd;
        b.name = "cuda";
        ready = 1;
    }
    return &b;
}

// --- GEMV (декод) -----------------------------------------------------------
//
// Контракт — как у vtm_metal_*_gemv: 0 — посчитано, -1 — отказ. В каркасе
// всегда -1: диспетчер backend_scalar.c/interp.c идёт CPU-ядром.

int vtm_cuda_q4k_gemv(float *y, const uint8_t *blocks, const float *x,
                      int rows, int cols) {
    (void)y; (void)blocks; (void)x; (void)rows; (void)cols;
    return -1;
}

int vtm_cuda_q6k_gemv(float *y, const uint8_t *blocks, const float *x,
                      int rows, int cols) {
    (void)y; (void)blocks; (void)x; (void)rows; (void)cols;
    return -1;
}

int vtm_cuda_i8_gemv(float *y, const int8_t *q, const float *scales,
                     const float *x, int rows, int cols) {
    (void)y; (void)q; (void)scales; (void)x; (void)rows; (void)cols;
    return -1;
}

// --- GEMM prefill -----------------------------------------------------------

int vtm_cuda_qk_gemm(int kind, float *y, const void *w, const float *scales,
                     const float *x, int rows, int cols, int n_tokens) {
    (void)kind; (void)y; (void)w; (void)scales; (void)x;
    (void)rows; (void)cols; (void)n_tokens;
    return -1;
}

int vtm_cuda_qk_gemm_arena(int kind, const void *w, const float *scales,
                           int rows, int cols, int n_tokens,
                           const float *x, int x_stride,
                           float *y, int y_stride) {
    (void)kind; (void)w; (void)scales; (void)rows; (void)cols;
    (void)n_tokens; (void)x; (void)x_stride; (void)y; (void)y_stride;
    return 1;  // «не взял» — считаем CPU-путём
}

int vtm_cuda_gemm_flush(void) {
    // Очередь пуста: ждать нечего. Как vtm_metal_gemm_flush() без Metal.
    return 0;
}

int vtm_cuda_attn_prefill(float *out, const float *q, const float *kc,
                          const float *vc, int n_heads, int n_kv_heads,
                          int head_dim, int kv_dim, int win, int n_tokens,
                          int pos0, int q_stride, int out_stride) {
    (void)out; (void)q; (void)kc; (void)vc; (void)n_heads; (void)n_kv_heads;
    (void)head_dim; (void)kv_dim; (void)win; (void)n_tokens; (void)pos0;
    (void)q_stride; (void)out_stride;
    return 1;  // «не взял» — attention пачки остаётся на CPU
}

int vtm_cuda_gemm_pad(void) {
    // 0214: тайловое ядро пишет ровно NT токенов. Пока ядра нет, хвост не
    // нужен: 1 — как у заглушки Metal (не 0, чтобы не менять размер арены).
    return 1;
}

int vtm_cuda_batch_arena(const void *ptr, size_t bytes) {
    (void)ptr; (void)bytes;
    return -1;  // арена пойдёт CPU-путём
}

void vtm_cuda_batch_arena_drop(const void *ptr) {
    (void)ptr;
}

// --- декод-сессия (defer) ---------------------------------------------------

int vtm_cuda_defer_begin(void) {
    return -1;  // сессии нет — вызывающий идёт синхронным CPU-путём
}

int vtm_cuda_defer_active(void) {
    return 0;
}

int vtm_cuda_defer_gemv(int kind, float *y, const void *w,
                        const float *scales, const float *x, int rows,
                        int cols) {
    (void)kind; (void)y; (void)w; (void)scales; (void)x; (void)rows; (void)cols;
    return 1;  // не отложено — считайте CPU
}

int vtm_cuda_defer_submit(void) {
    return -1;
}

int vtm_cuda_defer_wait(void) {
    return -1;
}

int vtm_cuda_defer_end(void) {
    return -1;
}

// --- граф одного токена -----------------------------------------------------

int vtm_cuda_graph_available(void) {
    return 0;
}

int vtm_cuda_graph_active(void) {
    return 0;
}

int vtm_cuda_graph_begin(void) {
    return -1;
}

int vtm_cuda_graph_end(void) {
    return -1;
}

int vtm_cuda_graph_gemv(int kind, float *y, const void *w,
                        const float *scales, const float *x, int rows,
                        int cols) {
    (void)kind; (void)y; (void)w; (void)scales; (void)x; (void)rows; (void)cols;
    return -1;
}

int vtm_cuda_graph_norm(float *y, const float *x, const float *w, int dim,
                        int rows, float eps) {
    (void)y; (void)x; (void)w; (void)dim; (void)rows; (void)eps;
    return -1;
}

int vtm_cuda_graph_rope(float *y, const float *x, int heads, int head_dim,
                        int interleaved, int pos, double theta) {
    (void)y; (void)x; (void)heads; (void)head_dim; (void)interleaved;
    (void)pos; (void)theta;
    return -1;
}

int vtm_cuda_graph_silu(float *y, const float *x, int n) {
    (void)y; (void)x; (void)n;
    return -1;
}

int vtm_cuda_graph_copy(float *y, const float *x, int n) {
    (void)y; (void)x; (void)n;
    return -1;
}

int vtm_cuda_graph_mul(float *y, const float *a, const float *b, int n) {
    (void)y; (void)a; (void)b; (void)n;
    return -1;
}

int vtm_cuda_graph_add(float *y, const float *a, const float *b, int n) {
    (void)y; (void)a; (void)b; (void)n;
    return -1;
}

int vtm_cuda_graph_kvw(float *kc, const float *k, float *vc, const float *v,
                       int kv_dim, int slot) {
    (void)kc; (void)k; (void)vc; (void)v; (void)kv_dim; (void)slot;
    return -1;
}

int vtm_cuda_graph_attn(float *out, const float *q, const float *kc,
                        const float *vc, int n_heads, int n_kv_heads,
                        int head_dim, int kv_dim, int win, int n_keys,
                        int slot0) {
    (void)out; (void)q; (void)kc; (void)vc; (void)n_heads; (void)n_kv_heads;
    (void)head_dim; (void)kv_dim; (void)win; (void)n_keys; (void)slot0;
    return -1;
}

// --- статистика -------------------------------------------------------------

void vtm_cuda_stats_get(vtm_cuda_stats *out) {
    if (!out) return;
    pthread_mutex_lock(&g_lock);
    *out = g_stats;
    out->available = cuda_probe();
    out->compiled = 1;
    out->active = vtm_cuda_active();
    out->mode = vtm_cuda_mode();
    out->last_error[sizeof out->last_error - 1] = '\0';
    pthread_mutex_unlock(&g_lock);
}

double vtm_cuda_min_mac(void) {
    static double cached = -1.0;

    if (cached < 0.0) {
        const char *e = getenv("VTM_CUDA_MIN_MAC");
        if (e && *e) {
            char *end = NULL;
            double v = strtod(e, &end);
            cached = (end && *end == '\0' && v >= 0.0) ? v : 1048576.0;
        } else {
            cached = 1048576.0;
        }
    }
    return cached;
}
