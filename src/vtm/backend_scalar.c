// Скалярные ядра VTM. Два варианта TMV:
//   * LUT243  — слово pack20 делится на 4 группы по 5 тритов, группа
//               декодируется таблицей на 243 записи (1,2 КБ, живёт в L1);
//   * direct  — триты достаются делением слова на 3.
// Оба варианта считают одно и то же; разница только в скорости. Замер —
// `./vtm bench` и таблица в src/vtm/README.md.
//
// Здесь же — пул потоков (pthread) для строчных ядер TMV/MM/RMSN: этот TU
// собирается в любом варианте сборки, поэтому пул живёт в нём, а ядра
// SIMD-бэкендов зовут те же vtm_threads()/vtm_parallel_rows().
//
// _DARWIN_C_SOURCE нужен до первого include: на macOS sysconf(_SC_NPROCESSORS_ONLN)
// спрятан за __DARWIN_C_FULL, а Makefile задаёт строгий _POSIX_C_SOURCE.
// Константа нужна только для «по умолчанию — число ядер».
// Linux/glibc: madvise() и MADV_WILLNEED объявлены только при _DEFAULT_SOURCE,
// а Makefile задаёт строгий _POSIX_C_SOURCE=200809L. Без этого CI ubuntu
// падал на «implicit declaration of madvise» и «MADV_WILLNEED undeclared».
#if !defined(__APPLE__) && !defined(_DEFAULT_SOURCE)
#define _DEFAULT_SOURCE 1
#endif

#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#include "vtm.h"
#include "vtm_backend.h"
#include <string.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>   // hw.perflevel0.physicalcpu — число P-ядер (0201)
#endif

// Metal-бэкенд (0192) собирается только на Darwin; см. src/vtm/Makefile.
#ifndef VTM_WITH_METAL
#define VTM_WITH_METAL 0
#endif

// CUDA-бэкенд (0244) собирается только при найденном nvcc; Makefile задаёт
// VTM_WITH_CUDA=1 и добавляет backend_cuda.o. Иначе — заглушки ниже, чтобы
// символы vtm_cuda_* были в libvtm.a на любой платформе без CUDA.
#ifndef VTM_WITH_CUDA
#define VTM_WITH_CUDA 0
#endif

// Заглушки Metal-API для сборки без Metal (WITH_METAL=0, не-Darwin): тесты и
// bench_backend ссылаются на эти символы независимо от наличия бэкенда.
#if !VTM_WITH_METAL
int vtm_metal_available(void) { return 0; }
int vtm_metal_compiled(void) { return 0; }
int vtm_metal_active(void) { return 0; }
int vtm_metal_gemv_active(void) { return 0; }
int vtm_metal_mode(void) { return VTM_METAL_OFF; }
void vtm_metal_set_mode(int mode) { (void)mode; }
void vtm_metal_set_active(int on) { (void)on; }
void vtm_metal_forget_all(void) { }
double vtm_metal_min_mac(void) { return 0.0; }
const vtm_backend *vtm_backend_metal(void) { return NULL; }
const vtm_backend *vtm_backend_hybrid(void) { return NULL; }
int vtm_metal_q4k_gemv(float *y, const uint8_t *b, const float *x, int r,
                       int c) {
    (void)y; (void)b; (void)x; (void)r; (void)c;
    return -1;
}
int vtm_metal_q6k_gemv(float *y, const uint8_t *b, const float *x, int r,
                       int c) {
    (void)y; (void)b; (void)x; (void)r; (void)c;
    return -1;
}
int vtm_metal_i8_gemv(float *y, const int8_t *q, const float *sc,
                      const float *x, int r, int c) {
    (void)y; (void)q; (void)sc; (void)x; (void)r; (void)c;
    return -1;
}
int vtm_metal_qk_gemm(int kind, float *y, const void *w, const float *sc,
                      const float *x, int rows, int cols, int ntok) {
    (void)kind; (void)y; (void)w; (void)sc; (void)x; (void)rows; (void)cols;
    (void)ntok;
    return -1;
}
int vtm_metal_defer_begin(void) { return -1; }
int vtm_metal_defer_active(void) { return 0; }
int vtm_metal_defer_gemv(int kind, float *y, const void *w, const float *sc,
                         const float *x, int r, int c) {
    (void)kind; (void)y; (void)w; (void)sc; (void)x; (void)r; (void)c;
    return 1;
}
int vtm_metal_defer_submit(void) { return -1; }
int vtm_metal_defer_wait(void) { return -1; }
int vtm_metal_defer_end(void) { return -1; }
int vtm_metal_graph_available(void) { return 0; }
int vtm_metal_graph_active(void) { return 0; }
int vtm_metal_graph_begin(void) { return -1; }
int vtm_metal_graph_end(void) { return -1; }
int vtm_metal_graph_gemv(int kind, float *y, const void *w, const float *sc,
                         const float *x, int r, int c) {
    (void)kind; (void)y; (void)w; (void)sc; (void)x; (void)r; (void)c;
    return -1;
}
int vtm_metal_graph_norm(float *y, const float *x, const float *w, int dim,
                         int rows, float eps) {
    (void)y; (void)x; (void)w; (void)dim; (void)rows; (void)eps;
    return -1;
}
int vtm_metal_graph_rope(float *y, const float *x, int heads, int head_dim,
                         int interleaved, int pos, double theta) {
    (void)y; (void)x; (void)heads; (void)head_dim; (void)interleaved;
    (void)pos; (void)theta;
    return -1;
}
int vtm_metal_graph_silu(float *y, const float *x, int n) {
    (void)y; (void)x; (void)n;
    return -1;
}
int vtm_metal_graph_copy(float *y, const float *x, int n) {
    (void)y; (void)x; (void)n;
    return -1;
}
int vtm_metal_graph_mul(float *y, const float *a, const float *b, int n) {
    (void)y; (void)a; (void)b; (void)n;
    return -1;
}
int vtm_metal_graph_add(float *y, const float *a, const float *b, int n) {
    (void)y; (void)a; (void)b; (void)n;
    return -1;
}
int vtm_metal_graph_kvw(float *kc, const float *k, float *vc, const float *v,
                        int kv_dim, int slot) {
    (void)kc; (void)k; (void)vc; (void)v; (void)kv_dim; (void)slot;
    return -1;
}
int vtm_metal_graph_attn(float *out, const float *q, const float *kc,
                         const float *vc, int n_heads, int n_kv_heads,
                         int head_dim, int kv_dim, int win, int n_keys,
                         int slot0) {
    (void)out; (void)q; (void)kc; (void)vc; (void)n_heads; (void)n_kv_heads;
    (void)head_dim; (void)kv_dim; (void)win; (void)n_keys; (void)slot0;
    return -1;
}
void vtm_metal_stats_get(vtm_metal_stats *out) {
    if (out) memset(out, 0, sizeof *out);
}
// Арена пачки и батчевый GEMM без Metal: bench_backend.c зовёт эти функции
// всегда, поэтому без заглушек сборка на Linux падала «undefined reference».
int vtm_metal_qk_gemm_arena(int kind, const void *w, const float *scales,
                            int rows, int cols, int n_tokens,
                            const float *x, int x_stride,
                            float *y, int y_stride) {
    (void)kind; (void)w; (void)scales; (void)rows; (void)cols; (void)n_tokens;
    (void)x; (void)x_stride; (void)y; (void)y_stride;
    return 1;  // «не взял» — считаем CPU-путём
}
int vtm_metal_gemm_flush(void) { return 0; }
int vtm_metal_batch_arena(const void *ptr, size_t bytes) {
    (void)ptr; (void)bytes;
    return -1;
}
void vtm_metal_batch_arena_drop(const void *ptr) { (void)ptr; }
int vtm_metal_attn_prefill(float *out, const float *q, const float *kc,
                           const float *vc, int n_heads, int n_kv_heads,
                           int head_dim, int kv_dim, int win, int n_tokens,
                           int pos0, int q_stride, int out_stride) {
    (void)out; (void)q; (void)kc; (void)vc; (void)n_heads; (void)n_kv_heads;
    (void)head_dim; (void)kv_dim; (void)win; (void)n_tokens; (void)pos0;
    (void)q_stride; (void)out_stride;
    return 1;
}
int vtm_metal_gemm_pad(void) { return 1; }
#endif

// Заглушки CUDA-API (задача 0244) для сборки без nvcc (VTM_WITH_CUDA=0).
// Контракт — как у заглушек Metal: всё, что «не взялся», возвращает 1/-1, и
// вызывающий идёт CPU-путём. vtm_cuda_available()==0 и vtm_cuda_compiled()==0
// — честный ответ «CUDA в этой сборке нет»; vtm_backend_by_name("cuda")
// обрабатывает это отдельно и печатает понятную строку (backend_neon.c).
#if !VTM_WITH_CUDA
int vtm_cuda_available(void) { return 0; }
int vtm_cuda_compiled(void) { return 0; }
int vtm_cuda_ready(void) { return 0; }
int vtm_cuda_active(void) { return 0; }
int vtm_cuda_gemv_active(void) { return 0; }
int vtm_cuda_mode(void) { return VTM_CUDA_OFF; }
void vtm_cuda_set_mode(int mode) { (void)mode; }
void vtm_cuda_set_active(int on) { (void)on; }
void vtm_cuda_forget_all(void) { }
double vtm_cuda_min_mac(void) { return 0.0; }
const vtm_backend *vtm_backend_cuda(void) { return NULL; }
int vtm_cuda_q4k_gemv(float *y, const uint8_t *b, const float *x, int r,
                      int c) {
    (void)y; (void)b; (void)x; (void)r; (void)c;
    return -1;
}
int vtm_cuda_q6k_gemv(float *y, const uint8_t *b, const float *x, int r,
                      int c) {
    (void)y; (void)b; (void)x; (void)r; (void)c;
    return -1;
}
int vtm_cuda_i8_gemv(float *y, const int8_t *q, const float *sc,
                     const float *x, int r, int c) {
    (void)y; (void)q; (void)sc; (void)x; (void)r; (void)c;
    return -1;
}
int vtm_cuda_qk_gemm(int kind, float *y, const void *w, const float *sc,
                     const float *x, int rows, int cols, int ntok) {
    (void)kind; (void)y; (void)w; (void)sc; (void)x; (void)rows; (void)cols;
    (void)ntok;
    return -1;
}
int vtm_cuda_qk_gemm_arena(int kind, const void *w, const float *scales,
                           int rows, int cols, int n_tokens,
                           const float *x, int x_stride,
                           float *y, int y_stride) {
    (void)kind; (void)w; (void)scales; (void)rows; (void)cols; (void)n_tokens;
    (void)x; (void)x_stride; (void)y; (void)y_stride;
    return 1;  // «не взял» — считаем CPU-путём
}
int vtm_cuda_gemm_flush(void) { return 0; }
int vtm_cuda_attn_prefill(float *out, const float *q, const float *kc,
                          const float *vc, int n_heads, int n_kv_heads,
                          int head_dim, int kv_dim, int win, int n_tokens,
                          int pos0, int q_stride, int out_stride) {
    (void)out; (void)q; (void)kc; (void)vc; (void)n_heads; (void)n_kv_heads;
    (void)head_dim; (void)kv_dim; (void)win; (void)n_tokens; (void)pos0;
    (void)q_stride; (void)out_stride;
    return 1;
}
int vtm_cuda_gemm_pad(void) { return 1; }
int vtm_cuda_batch_arena(const void *ptr, size_t bytes) {
    (void)ptr; (void)bytes;
    return -1;
}
void vtm_cuda_batch_arena_drop(const void *ptr) { (void)ptr; }
int vtm_cuda_defer_begin(void) { return -1; }
int vtm_cuda_defer_active(void) { return 0; }
int vtm_cuda_defer_gemv(int kind, float *y, const void *w, const float *sc,
                        const float *x, int r, int c) {
    (void)kind; (void)y; (void)w; (void)sc; (void)x; (void)r; (void)c;
    return 1;
}
int vtm_cuda_defer_submit(void) { return -1; }
int vtm_cuda_defer_wait(void) { return -1; }
int vtm_cuda_defer_end(void) { return -1; }
int vtm_cuda_graph_available(void) { return 0; }
int vtm_cuda_graph_active(void) { return 0; }
int vtm_cuda_graph_begin(void) { return -1; }
int vtm_cuda_graph_end(void) { return -1; }
int vtm_cuda_graph_gemv(int kind, float *y, const void *w, const float *sc,
                        const float *x, int r, int c) {
    (void)kind; (void)y; (void)w; (void)sc; (void)x; (void)r; (void)c;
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
void vtm_cuda_stats_get(vtm_cuda_stats *out) {
    if (out) memset(out, 0, sizeof *out);
}
#endif

#include <math.h>

#if !defined(_WIN32) && !defined(VTM_NO_THREADS)
#define VTM_HAVE_PTHREAD 1
#include <pthread.h>
#include <unistd.h>
#else
#define VTM_HAVE_PTHREAD 0
#endif

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

// --- пул потоков (задача 0077) --------------------------------------------
//
// Постоянные воркеры создаются лениво при первом задании выше порога и живут
// до конца процесса (detached). Строки [0, n) делятся на N непрерывных
// диапазонов (статическое деление): строка TMV/MM/RMSN стоит одинаково,
// поэтому балансировка не нужна, а мьютекс на каждую строку не нужен тем
// более. Строки независимы, и каждая считается тем же кодом в том же
// порядке, что и при одном потоке, поэтому результат побитово не зависит ни
// от числа потоков, ни от того, кому достался диапазон.
//
// Вызовы из разных потоков сериализуются: задание одно на пул, и вход в
// pool_run() закрыт мьютексом submit_mu (задача 0121: без него два
// отправителя одновременно проходили wait_prev_done(), писали одни и те же
// total/chunk/cmd и получали один и тот же gen — TSan показывал гонки, а
// workers_left уходил в underflow). Вложенный вызов из колбэка (сейчас таких
// нет) привёл бы к взаимной блокировке — поэтому в ядрах ровно один уровень
// параллелизма.

#if VTM_HAVE_PTHREAD

// Горячий путь задания — без мьютекса. Раньше воркер на каждое задание
// брал мьютекс дважды (прочитать параметры, сообщить о готовности), а
// вызвавший после своего диапазона ждал, пока последний воркер под тем же
// мьютексом выставит job = 0. На мелких заданиях (TMV k_proj: 0,39 MMAC,
// ~55 мкс) это стоило дороже самого счёта: `bench_backend --pool` на
// прежнем пуле даёт 4,95 мкс на задание при 4 потоках и 51,7 мкс при 8
// (теперь 1,1 и 1,4 мкс). На 1.5B-форме это была половина времени 8
// потоков. Теперь параметры задания публикуются одним release-сохранением
// gen, а «задание досчитано» — отдельным счётчиком done, который двигает
// только тот, чей декремент workers_left дал ноль.
//
// Мьютекс остался только на медленном пути — заснуть, когда работы нет, и
// проснуться, когда её опубликовали. В обычном цикле ядер модель зовёт
// TMV/MM подряд, и воркеры успевают поймать gen на спине.
//
// У каждого воркера свой слот команды (g_cmd[tid]) с номером задания.
// Общий на всех слот параметров читать нельзя: воркер, не участвовавший в
// задании (tid >= nthreads), может прочитать поле уже следующего задания и
// лишний раз декрементировать workers_left — счётчик «съедет», и вызвавший
// зависнет в ожидании нуля (такой редкий дедлок ловился на 1.5B-форме).
// Слот свой у каждого, номер задания строго растёт, поэтому совпадение
// g_cmd[tid].gen == gen означает ровно «этот поток — участник этого
// задания», а писатель слота (вызвавший) не тронет его, пока воркер не
// декрементировал workers_left.

typedef struct {
    vtm_rows_fn fn;      // ядро строк
    void *ctx;           // его контекст
    unsigned gen;        // номер задания (0 — не участник)
} vtm_cmd;

typedef struct {
    pthread_mutex_t submit_mu; // один отправитель задания (см. pool_run)
    pthread_mutex_t mu;
    pthread_cond_t work_cv;   // воркеры ждут новое задание
    pthread_cond_t done_cv;   // вызвавший ждёт, пока досчитают диапазоны
    int workers;              // сколько воркеров создано (без вызвавшего)
    int create_failed;        // pthread_create отказал — больше не пробуем
    unsigned gen;             // номер опубликованного задания (атомарно)
    unsigned sub;             // заданий выдано (атомарно)
    unsigned done;            // заданий досчитано (атомарно, монотонно)
    unsigned workers_left;    // сколько потоков ещё не закончили задание
    unsigned sleep_work;      // воркеров в cond_wait(work_cv)
    unsigned sleep_done;      // вызвавших в cond_wait(done_cv)
    unsigned next_row;        // первая невзятая строка (динамическая раздача)
    int total;                // строк в задании
    int chunk;                // строк в одной порции
    vtm_cmd cmd[VTM_THREADS_MAX];   // по слоту на tid
} vtm_pool;

static vtm_pool g_pool = {
    PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER,
    PTHREAD_COND_INITIALIZER, PTHREAD_COND_INITIALIZER,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    {{0, NULL, 0}}
};

// Спин перед сном. Ядра вызываются подряд (слой модели — десятки вызовов),
// а пробуждение спящего на cond_wait потока на macOS стоит десятки
// микросекунд — для матрицы 1024x1024 SIMD это половина выигрыша. Спин
// ограничен VTM_POOL_SPIN_NS, чтобы в простое поток засыпал и не жёг ядро.
#define VTM_POOL_SPIN_NS 100000L   // 100 мкс

#if defined(__GNUC__) || defined(__clang__)
#define VTM_GEN_LOAD() __atomic_load_n(&g_pool.gen, __ATOMIC_ACQUIRE)
#define VTM_GEN_STORE(v) __atomic_store_n(&g_pool.gen, (v), __ATOMIC_RELEASE)
#define VTM_SUB_LOAD() __atomic_load_n(&g_pool.sub, __ATOMIC_ACQUIRE)
#define VTM_SUB_STORE(v) __atomic_store_n(&g_pool.sub, (v), __ATOMIC_RELEASE)
#define VTM_DONE_LOAD() __atomic_load_n(&g_pool.done, __ATOMIC_ACQUIRE)
#define VTM_DONE_STORE(v) \
    __atomic_store_n(&g_pool.done, (unsigned)(v), __ATOMIC_RELEASE)
#define VTM_LEFT_LOAD() __atomic_load_n(&g_pool.workers_left, __ATOMIC_ACQUIRE)
#define VTM_LEFT_STORE(v) \
    __atomic_store_n(&g_pool.workers_left, (unsigned)(v), __ATOMIC_RELEASE)
#define VTM_LEFT_DEC() \
    __atomic_sub_fetch(&g_pool.workers_left, 1u, __ATOMIC_ACQ_REL)
#define VTM_SLEEP_WORK_LOAD() \
    __atomic_load_n(&g_pool.sleep_work, __ATOMIC_ACQUIRE)
#define VTM_SLEEP_WORK_ADD(d) \
    __atomic_add_fetch(&g_pool.sleep_work, (unsigned)(d), __ATOMIC_ACQ_REL)
#define VTM_SLEEP_DONE_LOAD() \
    __atomic_load_n(&g_pool.sleep_done, __ATOMIC_ACQUIRE)
#define VTM_SLEEP_DONE_ADD(d) \
    __atomic_add_fetch(&g_pool.sleep_done, (unsigned)(d), __ATOMIC_ACQ_REL)
#define VTM_NEXT_ROW() \
    __atomic_fetch_add(&g_pool.next_row, (unsigned)g_pool.chunk, \
                       __ATOMIC_RELAXED)
#define VTM_CMD_GEN_LOAD(i) \
    __atomic_load_n(&g_pool.cmd[(i)].gen, __ATOMIC_ACQUIRE)
#define VTM_CMD_GEN_STORE(i, v) \
    __atomic_store_n(&g_pool.cmd[(i)].gen, (v), __ATOMIC_RELEASE)
#else
#define VTM_GEN_LOAD() (g_pool.gen)
#define VTM_GEN_STORE(v) (g_pool.gen = (v))
#define VTM_SUB_LOAD() (g_pool.sub)
#define VTM_SUB_STORE(v) (g_pool.sub = (v))
#define VTM_DONE_LOAD() (g_pool.done)
#define VTM_DONE_STORE(v) (g_pool.done = (unsigned)(v))
#define VTM_LEFT_LOAD() (g_pool.workers_left)
#define VTM_LEFT_STORE(v) (g_pool.workers_left = (unsigned)(v))
#define VTM_LEFT_DEC() (--g_pool.workers_left)
#define VTM_SLEEP_WORK_LOAD() (g_pool.sleep_work)
#define VTM_SLEEP_WORK_ADD(d) (g_pool.sleep_work += (unsigned)(d))
#define VTM_SLEEP_DONE_LOAD() (g_pool.sleep_done)
#define VTM_SLEEP_DONE_ADD(d) (g_pool.sleep_done += (unsigned)(d))
#define VTM_NEXT_ROW() (g_pool.next_row += (unsigned)g_pool.chunk)
#define VTM_CMD_GEN_LOAD(i) (g_pool.cmd[(i)].gen)
#define VTM_CMD_GEN_STORE(i, v) (g_pool.cmd[(i)].gen = (v))
#endif

static void cpu_relax(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("yield");
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause");
#else
    __asm__ __volatile__("");
#endif
}

static long ns_between(const struct timespec *a, const struct timespec *b) {
    return (long)(b->tv_sec - a->tv_sec) * 1000000000L
         + (long)(b->tv_nsec - a->tv_nsec);
}

/* Дождаться, пока все диапазоны досчитают, коротким спином по счётчику.
   Пробуждение из cond_wait на критическом пути замера стоит десятки мкс.
   1 — дождались, 0 — истёк спин (дальше — cond_wait). */
static int wait_left_zero(void) {
    struct timespec t0, t;
    long spins = 0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    while (VTM_LEFT_LOAD() != 0) {
        if ((++spins & 127) == 0) {
            clock_gettime(CLOCK_MONOTONIC, &t);
            if (ns_between(&t0, &t) >= VTM_POOL_SPIN_NS) return 0;
        }
        cpu_relax();
    }
    return 1;
}

/* Задание досчитано: done двигается только вперёд (номера заданий растут),
   поэтому запоздавший воркер не может откатить счётчик следующего задания.
   Если кто-то спит в ожидании done — будим. */
static void set_done(unsigned g) {
    pthread_mutex_lock(&g_pool.mu);
    VTM_DONE_STORE(g);   // done только растёт: g — номер закрытого задания
    if (VTM_SLEEP_DONE_LOAD())
        pthread_cond_broadcast(&g_pool.done_cv);
    pthread_mutex_unlock(&g_pool.mu);
}

// Аргумент воркера: (gen на момент создания) << 8 | tid. Номер задания
// важен: новый воркер создаётся, когда предыдущее задание уже закрыто, и
// без него он принял бы in-flight gen за новое задание и посчитал бы
// чужой диапазон по старым параметрам.
static void *pool_worker(void *arg) {
    const uintptr_t packed = (uintptr_t)arg;
    const int tid = (int)(packed & 0xffu);
    unsigned seen = (unsigned)(packed >> 8);

    for (;;) {
        struct timespec t0;
        long spins = 0;
        unsigned g;

        // Спин на gen: пока задание не опубликовано, не трогаем мьютекс.
        clock_gettime(CLOCK_MONOTONIC, &t0);
        while (VTM_GEN_LOAD() == seen) {
            struct timespec t;
            if ((++spins & 127) == 0) {
                clock_gettime(CLOCK_MONOTONIC, &t);
                if (ns_between(&t0, &t) >= VTM_POOL_SPIN_NS) break;
            }
            cpu_relax();
        }
        g = VTM_GEN_LOAD();
        if (g == seen) {
            // Спин истёк — засыпаем до публикации следующего задания.
            pthread_mutex_lock(&g_pool.mu);
            VTM_SLEEP_WORK_ADD(1);
            while (VTM_GEN_LOAD() == seen)
                pthread_cond_wait(&g_pool.work_cv, &g_pool.mu);
            VTM_SLEEP_WORK_ADD(-1);
            g = VTM_GEN_LOAD();
            pthread_mutex_unlock(&g_pool.mu);
        }
        /* Свой слот: gen в нём равен g только у участника задания. Гонки с
           писателем нет — вызвавший пишет слот, только когда workers_left
           уже ноль, то есть этот воркер давно декрементировал. */
        if (VTM_CMD_GEN_LOAD(tid) == g) {
            vtm_rows_fn fn = g_pool.cmd[tid].fn;
            void *ctx = g_pool.cmd[tid].ctx;
            const int total = g_pool.total;
            const int chunk = g_pool.chunk;
            for (;;) {
                int r0 = (int)VTM_NEXT_ROW();
                int r1;
                if (r0 >= total) break;   // порции кончились
                r1 = r0 + chunk;
                if (r1 > total) r1 = total;
                fn(ctx, tid, r0, r1);
            }
            if (VTM_LEFT_DEC() == 0) set_done(g);
        }
        seen = g;
    }
    return NULL;
}

/* Ждать, пока предыдущее задание закроется. В норме (один отправитель —
   модель считает слой за слоем в одном потоке) done уже равен sub, и это
   одна атомарная загрузка; спин и сон — для чужого отправителя и для
   окна в пару наносекунд между декрементом и set_done. */
static void wait_prev_done(void) {
    unsigned spins = 0;
    while (VTM_DONE_LOAD() != VTM_SUB_LOAD()) {
        if (++spins > 4096) {
            pthread_mutex_lock(&g_pool.mu);
            VTM_SLEEP_DONE_ADD(1);
            while (VTM_DONE_LOAD() != VTM_SUB_LOAD())
                pthread_cond_wait(&g_pool.done_cv, &g_pool.mu);
            VTM_SLEEP_DONE_ADD(-1);
            pthread_mutex_unlock(&g_pool.mu);
            return;
        }
        cpu_relax();
    }
}

// Выполнить задание в пуле: N диапазонов строк, вызвавший — диапазон 0
// (tid 0), остальные — воркеры 1..N-1. Создаёт недостающих воркеров (до
// nthreads-1) под мьютексом; если создать не удалось — считает тем, что
// есть, вплоть до одного потока.
static void pool_run_locked(int n, int nthreads, vtm_rows_fn fn, void *ctx);

// Вход держит submit_mu всё задание: поля total/chunk/next_row и слоты
// cmd[] — общие для пула, и второй отправитель не должен их трогать, пока
// первый не закрыл задание. Раньше здесь была только проверка done == sub,
// но она не резервирует задание: два потока одновременно видели её
// выполненной и оба публиковали gen = sub + 1 (гонки и underflow
// workers_left; ловится tests/vtm/tsan_pool.c под TSan).
static void pool_run(int n, int nthreads, vtm_rows_fn fn, void *ctx) {
    pthread_mutex_lock(&g_pool.submit_mu);
    pool_run_locked(n, nthreads, fn, ctx);
    pthread_mutex_unlock(&g_pool.submit_mu);
}

static void pool_run_locked(int n, int nthreads, vtm_rows_fn fn, void *ctx) {
    unsigned mygen;
    int i, chunk;

    wait_prev_done();
    if (!g_pool.create_failed && g_pool.workers < nthreads - 1) {
        pthread_mutex_lock(&g_pool.mu);
        while (!g_pool.create_failed && g_pool.workers < nthreads - 1) {
            pthread_t th;
            uintptr_t arg = ((uintptr_t)VTM_GEN_LOAD() << 8)
                          | (uintptr_t)(g_pool.workers + 1);
            if (pthread_create(&th, NULL, pool_worker, (void *)arg) != 0) {
                g_pool.create_failed = 1;
                break;
            }
            pthread_detach(th);
            g_pool.workers++;
        }
        pthread_mutex_unlock(&g_pool.mu);
    }
    if (g_pool.workers < nthreads - 1) nthreads = g_pool.workers + 1;
    if (nthreads > n) nthreads = n;   // строк меньше потоков — лишние не нужны
    if (nthreads < 2) {
        fn(ctx, 0, 0, n);
        return;
    }
    /* Порция раздачи: каждый поток берёт ~8 порций, чтобы медленный (чужой
       поток планировщика, E-ядро) не задерживал барьер. Строки независимы,
       поэтому порядок и число порций на результат не влияют. */
    chunk = n / (nthreads * 8);
    if (chunk < 1) chunk = 1;
    mygen = VTM_SUB_LOAD() + 1;
    /* Слоты участников пишутся до публикации gen; слоты остальных не
       трогаем — у них там gen прошлых заданий, а номера не повторяются. */
    g_pool.total = n;
    g_pool.chunk = chunk;
    g_pool.next_row = 0;
    for (i = 0; i < nthreads; i++) {
        g_pool.cmd[i].fn = fn;
        g_pool.cmd[i].ctx = ctx;
        VTM_CMD_GEN_STORE(i, mygen);
    }
    VTM_LEFT_STORE(nthreads);
    VTM_SUB_STORE(mygen);
    /* Публикация под мьютексом, хотя быстрые пути его не берут. Иначе
       теряется пробуждение: воркер успевает прочитать старый gen, решить
       «работы нет» и заснуть, а вызвавший в это же время видит
       sleep_work == 0 и не будит — оба спят (дедлок ловился на 1.5B).
       Мьютекс сериализует store gen с проверкой gen в воркере. */
    pthread_mutex_lock(&g_pool.mu);
    VTM_GEN_STORE(mygen);   // release: слоты участников опубликованы
    if (VTM_SLEEP_WORK_LOAD())
        pthread_cond_broadcast(&g_pool.work_cv);
    pthread_mutex_unlock(&g_pool.mu);

    // Вызвавший — тоже участник: берёт порции из общей раздачи.
    for (;;) {
        int r0 = (int)VTM_NEXT_ROW();
        int r1;
        if (r0 >= n) break;
        r1 = r0 + chunk;
        if (r1 > n) r1 = n;
        fn(ctx, 0, r0, r1);
    }

    if (VTM_LEFT_DEC() == 0) {
        set_done(mygen);
        return;
    }
    if (wait_left_zero()) {
        // Диапазоны досчитаны; done выставит тот, чей декремент дал ноль.
        // Если он ещё не успел — следующее задание подождёт его в
        // wait_prev_done (окно в пару наносекунд, без мьютекса).
        return;
    }
    pthread_mutex_lock(&g_pool.mu);
    VTM_SLEEP_DONE_ADD(1);
    while (VTM_DONE_LOAD() < mygen)
        pthread_cond_wait(&g_pool.done_cv, &g_pool.mu);
    VTM_SLEEP_DONE_ADD(-1);
    pthread_mutex_unlock(&g_pool.mu);
}

#endif // VTM_HAVE_PTHREAD

// --- число потоков ---------------------------------------------------------

#if VTM_HAVE_PTHREAD
static pthread_once_t g_cfg_once = PTHREAD_ONCE_INIT;
static int g_cfg_threads = 1;    // из VTM_THREADS или по числу ядер
static int g_cfg_cores = 1;      // онлайн-ядер (потолок параллелизма, 0201)
static int g_cfg_override;       // 0 — переопределения нет (тест-хук)

// Переопределение читает каждое задание (vtm_parallel_rows), а пишет тест-хук
// vtm_threads_set(). Контракт API просит не звать их одновременно, но гонка
// на простом int — это UB, и TSan её видит (tests/vtm/tsan_pool.c): держим
// поле атомарным. Значение — только снимок «сколько потоков хотят сейчас»;
// задание всё равно использует одно число на весь вызов.
static int cfg_override_get(void) {
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(&g_cfg_override, __ATOMIC_ACQUIRE);
#else
    return g_cfg_override;
#endif
}

static void cfg_override_set(int n) {
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(&g_cfg_override, n, __ATOMIC_RELEASE);
#else
    g_cfg_override = n;
#endif
}

/* Сколько потоков брать по умолчанию (0201). На Apple Silicon ядра разные:
   P-ядра быстрые, E-ядра примерно втрое медленнее. Пул делит работу по строкам
   динамически, но барьер задания ждёт САМЫЙ медленный поток, поэтому два
   E-ядра, взявшие по порции, задерживают конец задания на свою (тройную)
   порцию: замер 0201 на 3B Q4_K — 10 потоков (8P+2E) дали 60 мс/токен против
   34 мс на 8 потоках (P-ядра), и 72 против 62 в другом окне. Поэтому по
   умолчанию берём число P-ядер, а E-ядра остаются доступны явно:
   VTM_THREADS=10. hw.perflevel0.physicalcpu есть с macOS 12; нет — берём
   онлайн-ядра, как раньше. */
static int vtm_cfg_cores(void) {
    long cores = 0;
#if defined(__APPLE__)
    {
        int v = 0;
        size_t sz = sizeof v;
        if (sysctlbyname("hw.perflevel0.physicalcpu", &v, &sz, NULL, 0) == 0
            && v > 0)
            cores = v;
    }
#endif
    if (cores <= 0) {
#if defined(_SC_NPROCESSORS_ONLN)
        cores = sysconf(_SC_NPROCESSORS_ONLN);
#else
        cores = 4;   // константа недоступна (не POSIX-система) — дефолт
#endif
    }
    if (cores < 1) cores = 1;
    return (int)cores;
}

static void cfg_init(void) {
    const char *env = getenv("VTM_THREADS");
    long n = 0, cores;

    if (env && *env) {
        char *end = NULL;
        n = strtol(env, &end, 10);
        if (!end || *end != '\0' || n <= 0 || n > 1000000L) {
            fprintf(stderr, "vtm: VTM_THREADS='%s' — не число из 1..%d, "
                            "беру по числу ядер\n", env, VTM_THREADS_MAX);
            n = 0;
        }
    }
    cores = vtm_cfg_cores();
    if (cores > VTM_THREADS_MAX) cores = VTM_THREADS_MAX;
    g_cfg_cores = (int)cores;
    if (n <= 0) n = cores;
    if (n > VTM_THREADS_MAX) n = VTM_THREADS_MAX;
    g_cfg_threads = (int)n;
}

int vtm_threads(void) {
    int ov;
    pthread_once(&g_cfg_once, cfg_init);
    ov = cfg_override_get();
    return ov > 0 ? ov : g_cfg_threads;
}

int vtm_threads_set(int n) {
    pthread_once(&g_cfg_once, cfg_init);
    if (n <= 0) n = g_cfg_threads;
    if (n > VTM_THREADS_MAX) n = VTM_THREADS_MAX;
    cfg_override_set(n);
    return n;
}

// Минимум работы на поток. Меньше ~65 тыс. MAC (десяток микросекунд) —
// барьер пула дороже выигрыша от лишнего потока.
#define VTM_PAR_CHUNK 65536.0

// Потолок параллелизма одного задания. Раньше он был зашит шестёркой по
// замеру на 1.5B-форме, и VTM_THREADS=8 всё равно давал 6 потоков. Замер 0201
// (3B Q4_K, GEMV декода kind 6/7): пропускная способность на поток ~8,8 ГБ/с,
// и она держится линейно до 6 потоков (226 / 115 / 59 / 42 мс на токен при
// 1/2/4/6 потоках), то есть ядро упирается в счёт на поток, а не в полосу
// памяти. Потолок «сколько ядер есть» (vtm_threads(), а он по умолчанию —
// число P-ядер, см. vtm_cfg_cores) используем целиком; ограничение снизу
// остаётся по работе (want ниже), чтобы короткие задания не платили за
// барьер.
void vtm_parallel_rows(int n, double work, vtm_rows_fn fn, void *ctx) {
    int vt, want;
    if (!fn || n <= 0) return;
    vt = vtm_threads();
    /* !(work >= порога) — заодно отсекает NaN. */
    if (vt < 2 || n < 2 || !(work >= VTM_PAR_MIN_WORK)) {
        fn(ctx, 0, 0, n);
        return;
    }
    /* Сколько потоков оправдано: не больше запрошенного (VTM_THREADS) и не
       больше, чем work / VTM_PAR_CHUNK (каждому потоку — не меньше порции
       работы). */
    want = (int)(work / VTM_PAR_CHUNK);
    if (want > vt) want = vt;
    if (want > n) want = n;
    if (want < 2) {
        fn(ctx, 0, 0, n);
        return;
    }
    pool_run(n, want, fn, ctx);
}

#else // !VTM_HAVE_PTHREAD: откат — прежнее однопоточное поведение

int vtm_threads(void) { return 1; }

int vtm_threads_set(int n) {
    (void)n;
    return 1;
}

void vtm_parallel_rows(int n, double work, vtm_rows_fn fn, void *ctx) {
    (void)work;
    if (!fn || n <= 0) return;
    fn(ctx, 0, 0, n);
}

#endif // VTM_HAVE_PTHREAD

// --- LUT на 5 тритов -------------------------------------------------------

static int8_t  LUT243[243][5];

static void lut_fill(void) {
    unsigned v;
    for (v = 0; v < 243; v++) {
        unsigned t = v;
        int k;
        for (k = 0; k < 5; k++) {
            unsigned d = t % 3u;
            t /= 3u;
            LUT243[v][k] = (int8_t)(d == 2u ? 1 : (d == 0u ? -1 : 0));
        }
    }
}

// Таблицу читают и воркеры, и любой вызвавший tmv_lut(); заполнять её надо
// ровно один раз и до чтения, иначе два потока одновременно пишут LUT243
// (гонка, TSan; tests/vtm/tsan_pool.c). pthread_once даёт и единственность,
// и синхронизацию «заполнено → видно всем». Без pthread потоков нет.
static void lut_init(void) {
#if VTM_HAVE_PTHREAD
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, lut_fill);
#else
    static int filled;
    if (filled) return;
    lut_fill();
    filled = 1;
#endif
}

// --- TMV -------------------------------------------------------------------

static int tmv_check(const float *y, const uint8_t *w, const float *scales,
                     const float *x, int rows, int cols) {
    if (!y || !w || !scales || !x) return -1;
    if (rows < 0 || cols < 0) return -1;
    return 0;
}

// Слова pack20 и масштабы лежат в TRT1-сегментах контейнера со смещением
// 2 mod 4 (задача 0060): разыменование uint32_t*/float* по такому адресу —
// UB, даже если CPU его терпит. Читаем через memcpy: компилятор сворачивает
// байтовое копирование в одну обычную загрузку.
static inline uint32_t load_u32_unaligned(const uint32_t *words, int64_t i) {
    uint32_t v;
    memcpy(&v, (const uint8_t *)words + (size_t)i * sizeof v, sizeof v);
    return v;
}

static inline float load_f32_unaligned(const float *scales, int64_t i) {
    float v;
    memcpy(&v, (const uint8_t *)scales + (size_t)i * sizeof v, sizeof v);
    return v;
}

// Прямая распаковка: 20 делений на 3 на слово, зато без таблицы.
// scale_block — 128 (канон Python) или 160 (docs/trit-format). Если блок
// кратен 20, все 20 тритов слова лежат в одном блоке масштаба; иначе
// (128) граница может проходить внутри слова, и масштаб применяется к
// частичной сумме блока поэлементно.
// Строки [r0, r1) одного варианта ядра. Разбиение по строкам не меняет
// порядок сложения внутри строки: base по-прежнему r*cols, поэтому
// результат не зависит от числа потоков (побитово).
static void tmv_direct_rows(float *y, const uint8_t *w, const float *scales,
                            const float *x, int cols, int scale_block,
                            int r0, int r1) {
    const uint32_t *words = (const uint32_t *)w;
    int r;

    for (r = r0; r < r1; r++) {
        int64_t base = (int64_t)r * (int64_t)cols;
        int64_t end = base + (int64_t)cols;
        int64_t wi = base / (int64_t)VTM_TRITS_PER_WORD;
        int64_t wi_end = (end + VTM_TRITS_PER_WORD - 1) / VTM_TRITS_PER_WORD;
        double acc = 0.0;

        if (scale_block % VTM_TRITS_PER_WORD == 0) {
            for (; wi < wi_end; wi++) {
                uint32_t v = load_u32_unaligned(words, wi);
                int64_t wbase = wi * (int64_t)VTM_TRITS_PER_WORD;
                double block_acc = 0.0;
                int k;
                for (k = 0; k < VTM_TRITS_PER_WORD; k++) {
                    unsigned d = v % 3u;
                    int64_t idx = wbase + k;
                    v /= 3u;
                    if (idx < base) continue;
                    if (idx >= end) break;
                    if (d == 2u)      block_acc += (double)x[idx - base];
                    else if (d == 0u) block_acc -= (double)x[idx - base];
                }
                acc += block_acc
                     * (double)load_f32_unaligned(
                           scales, (wi * VTM_TRITS_PER_WORD) / scale_block);
            }
        } else {
            int64_t cur_block = -1;
            double block_acc = 0.0;
            for (; wi < wi_end; wi++) {
                uint32_t v = load_u32_unaligned(words, wi);
                int64_t wbase = wi * (int64_t)VTM_TRITS_PER_WORD;
                int k;
                for (k = 0; k < VTM_TRITS_PER_WORD; k++) {
                    unsigned d = v % 3u;
                    int64_t idx = wbase + k;
                    int64_t blk;
                    v /= 3u;
                    if (idx < base) continue;
                    if (idx >= end) break;
                    blk = idx / (int64_t)scale_block;
                    if (blk != cur_block) {
                        if (cur_block >= 0)
                            acc += block_acc
                                 * (double)load_f32_unaligned(scales,
                                                              cur_block);
                        cur_block = blk;
                        block_acc = 0.0;
                    }
                    if (d == 2u)      block_acc += (double)x[idx - base];
                    else if (d == 0u) block_acc -= (double)x[idx - base];
                }
            }
            if (cur_block >= 0)
                acc += block_acc
                     * (double)load_f32_unaligned(scales, cur_block);
        }
        y[r] = (float)acc;
    }
}

// Общий контекст задания TMV: ядро строк и параметры.
typedef struct {
    float *y;
    const uint8_t *w;
    const float *scales;
    const float *x;
    int cols;
    int scale_block;
} tmv_job;

static void tmv_direct_worker(void *p, int tid, int r0, int r1) {
    tmv_job *j = (tmv_job *)p;
    (void)tid;
    tmv_direct_rows(j->y, j->w, j->scales, j->x, j->cols, j->scale_block,
                    r0, r1);
}

static int tmv_direct_blocks(float *y, const uint8_t *w, const float *scales,
                             const float *x, int rows, int cols,
                             int scale_block) {
    tmv_job job;
    if (tmv_check(y, w, scales, x, rows, cols) != 0) return -1;
    if (scale_block != 128 && scale_block != 160) return -1;
    if (rows == 0 || cols == 0) return 0;
    job.y = y;
    job.w = w;
    job.scales = scales;
    job.x = x;
    job.cols = cols;
    job.scale_block = scale_block;
    vtm_parallel_rows(rows, (double)rows * (double)cols, tmv_direct_worker,
                      &job);
    return 0;
}

static int tmv_direct(float *y, const uint8_t *w, const float *scales,
                      const float *x, int rows, int cols) {
    return tmv_direct_blocks(y, w, scales, x, rows, cols,
                             (int)VTM_SCALE_BLOCK_160);
}

// LUT243: 4 выборки из таблицы на слово вместо 20 делений.
static void tmv_lut_rows(float *y, const uint8_t *w, const float *scales,
                         const float *x, int cols, int scale_block,
                         int r0, int r1) {
    const uint32_t *words = (const uint32_t *)w;
    int r;

    for (r = r0; r < r1; r++) {
        int64_t base = (int64_t)r * (int64_t)cols;
        int64_t end = base + (int64_t)cols;
        int64_t wi = base / (int64_t)VTM_TRITS_PER_WORD;
        int64_t wi_end = (end + VTM_TRITS_PER_WORD - 1) / VTM_TRITS_PER_WORD;
        double acc = 0.0;

        if (scale_block % VTM_TRITS_PER_WORD == 0) {
            for (; wi < wi_end; wi++) {
                uint32_t v = load_u32_unaligned(words, wi);
                int64_t wbase = wi * (int64_t)VTM_TRITS_PER_WORD;
                double block_acc = 0.0;
                int g;
                double scale = (double)load_f32_unaligned(
                    scales, (wi * VTM_TRITS_PER_WORD) / scale_block);
                for (g = 0; g < 4; g++) {
                    unsigned code = v % 243u;
                    const int8_t *trit = LUT243[code];
                    int64_t idx0 = wbase + (int64_t)g * 5;
                    int k;
                    v /= 243u;
                    for (k = 0; k < 5; k++) {
                        int64_t idx = idx0 + k;
                        if (idx < base) continue;
                        if (idx >= end) break;
                        block_acc += (double)trit[k] * (double)x[idx - base];
                    }
                }
                acc += block_acc * scale;
            }
        } else {
            int64_t cur_block = -1;
            double block_acc = 0.0;
            for (; wi < wi_end; wi++) {
                uint32_t v = load_u32_unaligned(words, wi);
                int64_t wbase = wi * (int64_t)VTM_TRITS_PER_WORD;
                int g;
                for (g = 0; g < 4; g++) {
                    unsigned code = v % 243u;
                    const int8_t *trit = LUT243[code];
                    int64_t idx0 = wbase + (int64_t)g * 5;
                    int k;
                    v /= 243u;
                    for (k = 0; k < 5; k++) {
                        int64_t idx = idx0 + k;
                        int64_t blk;
                        if (idx < base) continue;
                        if (idx >= end) break;
                        blk = idx / (int64_t)scale_block;
                        if (blk != cur_block) {
                            if (cur_block >= 0)
                                acc += block_acc
                                     * (double)load_f32_unaligned(scales,
                                                                  cur_block);
                            cur_block = blk;
                            block_acc = 0.0;
                        }
                        block_acc += (double)trit[k] * (double)x[idx - base];
                    }
                }
            }
            if (cur_block >= 0)
                acc += block_acc
                     * (double)load_f32_unaligned(scales, cur_block);
        }
        y[r] = (float)acc;
    }
}

static void tmv_lut_worker(void *p, int tid, int r0, int r1) {
    tmv_job *j = (tmv_job *)p;
    (void)tid;
    tmv_lut_rows(j->y, j->w, j->scales, j->x, j->cols, j->scale_block,
                 r0, r1);
}

static int tmv_lut_blocks(float *y, const uint8_t *w, const float *scales,
                          const float *x, int rows, int cols,
                          int scale_block) {
    tmv_job job;
    if (tmv_check(y, w, scales, x, rows, cols) != 0) return -1;
    if (scale_block != 128 && scale_block != 160) return -1;
    if (rows == 0 || cols == 0) return 0;
    lut_init();   // до потоков: таблица пишется один раз, не в воркерах
    job.y = y;
    job.w = w;
    job.scales = scales;
    job.x = x;
    job.cols = cols;
    job.scale_block = scale_block;
    vtm_parallel_rows(rows, (double)rows * (double)cols, tmv_lut_worker,
                      &job);
    return 0;
}

static int tmv_lut(float *y, const uint8_t *w, const float *scales,
                   const float *x, int rows, int cols) {
    return tmv_lut_blocks(y, w, scales, x, rows, cols,
                          (int)VTM_SCALE_BLOCK_160);
}

// --- плотный GEMV и батчевый плотный TMV/MM: переносимый откат (0159) ------
//
// Этот TU собирается всегда и без SIMD, поэтому здесь — эталон и откат для
// ядер, которые живут в backend_neon.c/backend_avx2.c:
//
//   * vtm_scalar_gemv_f32 — откат vtm_simd_gemv_f32, когда SIMD в сборке нет
//     или CPU его не умеет. Вместо одной цепи FMA — 4 независимых double-
//     аккумулятора (снимает задержку сложения, ~2,5x на длинной строке).
//     Порядок сложений иной, чем у одного double-цикла, но расхождение —
//     единицы ulp double, а не «похожий результат».
//   * vtm_scalar_dense_batch — прежний батчевый цикл interp.c (batch_tmv_
//     dense_rows/batch_mm_dense_rows), перенесённый в бэкенд без изменения
//     арифметики: сумма по t копится в double, порядок сложений — по t.
//     interp.c зовёт его для скалярных бэкендов, где побитовое совпадение с
//     прогоном по токену — контракт (см. tests/vtm/test_vtm.c, batch_case).
//
// Раскладка активаций батча — как у всех батчевых ядер: x[t*N + j], y[r*N + j],
// токен j — младший индекс. transposed != 0 — W хранится как [cols, rows].

typedef struct {
    float       *y;
    const float *w;
    const float *x;
    int          rows;
    int          cols;
    int          transposed;
} gemv_scalar_job;

// a·b в double с четырьмя независимыми аккумуляторами.
static double gemv_dot_scalar(const float *a, const float *b, int n) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    int i = 0;

    for (; i + 4 <= n; i += 4) {
        s0 += (double)a[i] * (double)b[i];
        s1 += (double)a[i + 1] * (double)b[i + 1];
        s2 += (double)a[i + 2] * (double)b[i + 2];
        s3 += (double)a[i + 3] * (double)b[i + 3];
    }
    for (; i < n; i++) s0 += (double)a[i] * (double)b[i];
    return (s0 + s1) + (s2 + s3);
}

static void gemv_scalar_rows(gemv_scalar_job *j, int r0, int r1) {
    int r, t;

    for (r = r0; r < r1; r++) {
        double sum = 0.0;
        if (j->transposed) {
            for (t = 0; t < j->cols; t++)
                sum += (double)j->w[(size_t)t * (size_t)j->rows + (size_t)r]
                     * (double)j->x[t];
        } else {
            sum = gemv_dot_scalar(j->w + (size_t)r * (size_t)j->cols, j->x,
                                  j->cols);
        }
        j->y[r] = (float)sum;
    }
}

static void gemv_scalar_worker(void *p, int tid, int r0, int r1) {
    (void)tid;
    gemv_scalar_rows((gemv_scalar_job *)p, r0, r1);
}

int vtm_scalar_gemv_f32(float *y, const float *w, const float *x,
                        int rows, int cols, int transposed) {
    gemv_scalar_job job;

    if (!y || !w || !x) return -1;
    if (rows < 0 || cols < 0) return -1;
    if (rows == 0) return 0;
    if (cols == 0) {
        memset(y, 0, (size_t)rows * sizeof(float));
        return 0;
    }
    job.y = y;
    job.w = w;
    job.x = x;
    job.rows = rows;
    job.cols = cols;
    job.transposed = transposed;
    vtm_parallel_rows(rows, (double)rows * (double)cols, gemv_scalar_worker,
                      &job);
    return 0;
}

typedef struct {
    float       *y;
    const float *w;
    const float *x;
    int          rows;
    int          cols;
    int          ntok;
    int          transposed;
    double      *acc_all;   // vt * ntok
} dense_batch_scalar_job;

// y[r*N+j] = sum_t W[r,t] · x[t*N+j]; сумма по t — в double, как в прежнем
// цикле interp.c (поэтому результат побитово равен скалярному прогону по
// токену).
static void dense_batch_scalar_rows(dense_batch_scalar_job *j, int tid,
                                    int r0, int r1) {
    const int cols = j->cols;
    const int ntok = j->ntok;
    const int rows = j->rows;
    const float *w = j->w;
    const float *x = j->x;
    double *acc = j->acc_all + (size_t)tid * (size_t)ntok;
    int r, t, jj;

    for (r = r0; r < r1; r++) {
        memset(acc, 0, (size_t)ntok * sizeof(double));
        for (t = 0; t < cols; t++) {
            double wv = j->transposed
                      ? (double)w[(size_t)t * (size_t)rows + (size_t)r]
                      : (double)w[(size_t)r * (size_t)cols + (size_t)t];
            const float *xp = x + (size_t)t * (size_t)ntok;
            for (jj = 0; jj < ntok; jj++)
                acc[jj] += wv * (double)xp[jj];
        }
        for (jj = 0; jj < ntok; jj++)
            j->y[(size_t)r * (size_t)ntok + (size_t)jj] = (float)acc[jj];
    }
}

static void dense_batch_scalar_worker(void *p, int tid, int r0, int r1) {
    dense_batch_scalar_rows((dense_batch_scalar_job *)p, tid, r0, r1);
}

int vtm_scalar_dense_batch(float *y, const float *w, const float *x,
                           int rows, int cols, int n_tokens, int transposed) {
    dense_batch_scalar_job job;
    int vt;

    if (!y || !w || !x) return -1;
    if (rows < 0 || cols < 0 || n_tokens < 0) return -1;
    if (rows == 0 || cols == 0 || n_tokens == 0) return 0;
    vt = vtm_threads();
    job.acc_all = (double *)calloc((size_t)vt * (size_t)n_tokens,
                                   sizeof(double));
    if (!job.acc_all) return -1;
    job.y = y;
    job.w = w;
    job.x = x;
    job.rows = rows;
    job.cols = cols;
    job.ntok = n_tokens;
    job.transposed = transposed;
    vtm_parallel_rows(rows, (double)rows * (double)cols * (double)n_tokens,
                      dense_batch_scalar_worker, &job);
    free(job.acc_all);
    return 0;
}

// --- Q4 (kind 5): ленивая деквантизация на лету (задача 0152) --------------
//
// 7B в Q4 — это 4,4 ГБ файла; материализация в fp32 дала бы ~28,7 ГБ, то есть
// не влезает в RAM. Поэтому Q4-путь не разворачивает матрицу ни в арену, ни в
// отдельную fp32-копию: строка читается упакованно, группа из 32 значений
// деквантизуется в стековый буфер (256 Б double) и сразу умножается на
// активации. Пиковая память ядра — 256 Б scratch на поток, независимо от
// rows/cols.
//
// Контракт представления — в vtm_backend.h (VTM_Q4_GROUP_SIZE): 32 значения
// в 16 байтах, раскладка как в GGML Q4_0 — байт j группы хранит значение j
// (младший ниббл) и j+16 (старший), чтобы импорт GGUF был копированием;
// группа 32 по сплющенной матрице, масштаб fp32 на группу; Q4_0
// (q-8)*scale, Q4_1 q*scale+min. Деквантизация и накопление — в
// double, как в эталоне; float-округления веса нет, поэтому расхождение с
// эталонной деквантизацией в double — только порядок сложения (тот же, что у
// scalar).
//
// Границы строк: группа считается по глобальному индексу r*cols+j. Если cols
// не кратен 32, группа может пересекать границу строк — это согласуется с
// плоской раскладкой тензора и проверено тестом на cols=37/1031.
//
// Память: строка НЕ разворачивается целиком (для lm_head 151936 значений это
// 1,2 МБ на строку в double). Деквантизуется группа из 32 значений, она же
// умножается и выбрасывается; scratch — 256 Б на стеке вызова, без malloc на
// строку/токен и без кэша в контексте.

typedef struct {
    float *y;
    const uint8_t *q;
    const float *scales;
    const float *mins;
    const float *x;
    int cols;
    int asym;
} q4_tmv_job;

typedef struct {
    float *y;
    const uint8_t *q;
    const float *scales;
    const float *mins;
    const float *b;
    int k;
    int n;
    int asym;
    double *rowbuf;   // vt*k double: скалярный путь n>1 (строка в double)
    float *wbuf;      // vt*k f32: NEON-путь (строка в точных целых f32)
} q4_mm_job;

// --- Q4: упреждающая подкачка (задача 0161) --------------------------------
//
// Q4-веса живут в mmap контейнера, и холодная страница отдаётся по одному
// 16-КиБ фолту. Замер на 7B (4,1 ГБ весов): фолты дают 0,26 ГБ/с, т. е.
// 15–33 с на токен; madvise(MADV_WILLNEED) кластерами и в несколько потоков —
// 2,6 ГБ/с на свободной машине и ~1,2 ГБ/с под нагрузкой (16 ГиБ, рядом идут
// другие модели). Ядро на тёплых страницах считает 4,5 ток/с, поэтому
// подкачка не заменяет вычисление, а убирает обрыв 33× на холодном проходе:
// замер под нагрузкой — 17,5 → 6,5 с на токен 7B (1 поток), 10–13 → 0,6–1,5 с
// на 3B.
//
// Окно: дойдя до Q4-тензора за пределами уже запрошенного окна, просим
// подтянуть Q4_PF_WINDOW байт вперёд. Тензоры одного прохода идут по
// возрастанию адреса (как и в файле), поэтому «падение» адреса означает
// новый проход (новый токен) — окно сбрасывается, и на машине, где кэш не
// держит 4 ГиБ, подкачка повторяется на каждом токене; на машине, где
// страницы остаются в кэше, madvise по ним стоит доли миллисекунды.
// Повторный вызов того же тензора окно не двигает: страницы уже запрошены.
// VTM_Q4_PREFETCH=0 отключает (A/B и машины, где madvise мешает).
#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#define VTM_Q4_PF 1
#else
#define VTM_Q4_PF 0
#endif

#if VTM_Q4_PF
#define Q4_PF_CHUNKS 32                    // кусков в окне: пул режет по потокам
#define Q4_PF_WINDOW ((size_t)256u << 20)  // байт вперёд за один запрос

typedef struct {
    const uint8_t *p;
    size_t bytes;
} q4_pf_job;

static void q4_pf_worker(void *ctx, int tid, int r0, int r1) {
    q4_pf_job *j = (q4_pf_job *)ctx;
    int i;
    (void)tid;
    for (i = r0; i < r1; i++) {
        size_t lo = (size_t)i * j->bytes / Q4_PF_CHUNKS;
        size_t hi = (size_t)(i + 1) * j->bytes / Q4_PF_CHUNKS;
        uintptr_t a = ((uintptr_t)j->p + lo) & ~(uintptr_t)4095u;
        uintptr_t b = ((uintptr_t)j->p + hi + 4095u) & ~(uintptr_t)4095u;
#if VTM_Q4_PF && defined(MADV_WILLNEED)
        (void)madvise((void *)a, (size_t)(b - a), MADV_WILLNEED);
#else
        (void)a;
        (void)b;
#endif
    }
}
#endif  /* VTM_Q4_PF */

// p — начало Q4-тензора, bytes — его упакованные байты (не меньше окна, если
// тензор больше окна). Окно запрашивается один раз, а дальше все тензоры
// внутри него считаются по уже подтянутым страницам.
static void q4_prefetch(const void *p, size_t bytes) {
#if VTM_Q4_PF
    // Состояние окна — на поток: vtm_q4_* может звать разные модели из разных
    // потоков (у каждой свой vtm_t), и общий указатель дал бы гонку.
#if defined(__GNUC__) || defined(__clang__)
    static __thread const uint8_t *last_p;
    static __thread const uint8_t *win_end;
#else
    static const uint8_t *last_p;
    static const uint8_t *win_end;
#endif
#if defined(__GNUC__) || defined(__clang__)
    static __thread int enabled = -1;
#else
    static int enabled = -1;
#endif
    const uint8_t *b = (const uint8_t *)p;
    q4_pf_job job;
    size_t len;

    if (enabled < 0) {
        const char *e = getenv("VTM_Q4_PREFETCH");
        enabled = !(e && *e && *e == '0');
    }
    if (!enabled || !b) return;
    if (b < last_p) win_end = NULL;      // новый проход по программе
    last_p = b;
    if (win_end && b < win_end) return;  // окно уже запрошено
    len = bytes > Q4_PF_WINDOW ? bytes : Q4_PF_WINDOW;
    job.p = b;
    job.bytes = len;
    win_end = b + len;
    // work — байты: пул сам выберет число потоков по объёму, а «строки» здесь
    // — куски байтов, не строки матрицы.
    vtm_parallel_rows(Q4_PF_CHUNKS, (double)len, q4_pf_worker, &job);
#else
    (void)p;
    (void)bytes;
#endif
}

// --- выбор Q4-ядра: NEON, если TU собран с NEON (задача 0157) --------------
//
// Публичный контракт vtm_q4_* остаётся здесь, и здесь же — скалярный эталон
// (в double). NEON-ядра живут в backend_neon.c; на сборке без NEON ссылок на
// них нет, и всегда работает только скаляр. VTM_Q4_SCALAR=1 принудительно
// возвращает скалярный путь: A/B-замер и воспроизводимость (bench_backend
// --q4 в двух процессах даёт «NEON против скаляра»).
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
extern int vtm_neon_q4_tmv_rows(float *y, const uint8_t *q,
                                const float *scales, const float *mins,
                                const float *x, int r0, int r1, int cols,
                                int asym);
extern int vtm_neon_q4_mm_rows(float *y, const uint8_t *q, const float *scales,
                               const float *mins, const float *b, int r0,
                               int r1, int k, int n, int asym, float *wrow);
extern int vtm_neon_q4_dequant_row(float *y, const uint8_t *q,
                                   const float *scales, const float *mins,
                                   int64_t base, int cols, int asym);
// kind 6 (Q4_K): блоки GGML (144 байта на 256 значений), задача 0165.
extern int vtm_neon_q4k_tmv_rows(float *y, const uint8_t *blocks,
                                 const float *x, int r0, int r1, int cols);
extern int vtm_neon_q6k_tmv_rows(float *y, const uint8_t *blocks,
                                 const float *x, int r0, int r1, int cols);
// Батчевые Q4_K/Q6_K (задача 0167): x[t*ntok + j], y[r*ntok + j].
extern int vtm_neon_q4k_batch(float *y, const uint8_t *blocks, const float *x,
                              int rows, int cols, int ntok);
extern int vtm_neon_q6k_batch(float *y, const uint8_t *blocks, const float *x,
                              int rows, int cols, int ntok);
// int8-dot GEMV для декода (задача 0169): n == 1, int8-плоскости активаций.
extern int vtm_neon_qk_gemv_i8(float *y, const uint8_t *blocks, const float *x,
                               int rows, int cols, int q6, int planes);
#define VTM_Q4_NEON 1
#else
#define VTM_Q4_NEON 0
#endif

// На не-NEON сборках функция не нужна (все вызовы под #if VTM_Q4_NEON), но
// остаётся определённой — иначе clang с -Werror падает на unused-function.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((unused))
#endif
static int q4_simd_enabled(void) {
#if VTM_Q4_NEON
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("VTM_Q4_SCALAR");
        cached = !(e && *e && *e != '0');
    }
    return cached;
#else
    return 0;
#endif
}

// Развернуть группу (или её хвост) в buf. buf — scratch на стеке, не арена.
// off — смещение внутри группы (0..31): строка может начинаться не с границы
// группы, если cols не кратен 32. Для полной группы (off == 0, n == 32) нет
// ни делений, ни ветки на каждый элемент: один байт даёт сразу пару
// (j, j+16), как в GGML Q4_0.
static void q4_dequant_group(double *buf, const uint8_t *q,
                             const float *scales, const float *mins,
                             uint64_t g, unsigned off, int n, int asym) {
    const uint8_t *gp = q + (size_t)g * (VTM_Q4_GROUP_SIZE / 2);
    // Масштабы/минимумы из загрузчика могут лежать в mmap по смещению
    // 2 mod 4 (сегмент Q4 — 18/22 байта заголовка, как TRT1), поэтому читаем
    // их через memcpy, а не разыменованием float* (иначе UB).
    double scale = (double)load_f32_unaligned(scales, (int64_t)g);
    double minv = asym
                ? (double)load_f32_unaligned(mins, (int64_t)g) : 0.0;
    int k;

    if (off == 0 && n == VTM_Q4_GROUP_SIZE) {
        int j;
        for (j = 0; j < VTM_Q4_GROUP_SIZE / 2; j++) {
            unsigned byte = gp[j];
            double lo = (double)(byte & 0x0fu);
            double hi = (double)(byte >> 4);
            if (asym) {
                buf[j] = lo * scale + minv;
                buf[j + VTM_Q4_GROUP_SIZE / 2] = hi * scale + minv;
            } else {
                buf[j] = (lo - 8.0) * scale;
                buf[j + VTM_Q4_GROUP_SIZE / 2] = (hi - 8.0) * scale;
            }
        }
        return;
    }
    for (k = 0; k < n; k++) {
        unsigned within = off + (unsigned)k;
        unsigned byte = gp[within & 15u];
        unsigned v = (within < 16u) ? (byte & 0x0fu) : (byte >> 4);
        if (asym)
            buf[k] = (double)v * scale + minv;
        else
            buf[k] = ((double)v - 8.0) * scale;
    }
}

// Скалярное произведение строки Q4 на вектор v с шагом stride. Строка
// деквантизуется по 32 значения (scratch 256 Б на стеке), поэтому память
// ядра не зависит ни от cols, ни от rows. v — x (stride 1) или столбец B
// (stride n).
static double q4_dot_row(const uint8_t *q, const float *scales,
                         const float *mins, int64_t base, int k,
                         const float *v, int stride, int asym) {
    double buf[VTM_Q4_GROUP_SIZE];
    double acc = 0.0;
    int j0 = 0;

    while (j0 < k) {
        int64_t idx = base + (int64_t)j0;
        uint64_t g = (uint64_t)idx >> 5;
        unsigned off = (unsigned)idx & 31u;
        int n = VTM_Q4_GROUP_SIZE - (int)off;
        int t;
        if (n > k - j0) n = k - j0;
        q4_dequant_group(buf, q, scales, mins, g, off, n, asym);
        for (t = 0; t < n; t++)
            acc += buf[t] * (double)v[(size_t)(j0 + t) * (size_t)stride];
        j0 += n;
    }
    return acc;
}

// Одна строка Q4 -> y (EMB). Таблица словаря остаётся упакованной: в fp32
// разворачивается только выбранная строка, и только на время EMB.
int vtm_q4_dequant_row(float *y, const uint8_t *q, const float *scales,
                       const float *mins, int64_t base, int cols, int asym) {
    double buf[VTM_Q4_GROUP_SIZE];
    int j0 = 0;

    if (!y || !q || !scales || cols < 0 || base < 0) return -1;
    if (asym && !mins) return -1;
#if VTM_Q4_NEON
    if (q4_simd_enabled())
        return vtm_neon_q4_dequant_row(y, q, scales, mins, base, cols, asym);
#endif
    while (j0 < cols) {
        int64_t idx = base + (int64_t)j0;
        uint64_t g = (uint64_t)idx >> 5;
        unsigned off = (unsigned)idx & 31u;
        int n = VTM_Q4_GROUP_SIZE - (int)off;
        int t;
        if (n > cols - j0) n = cols - j0;
        q4_dequant_group(buf, q, scales, mins, g, off, n, asym);
        for (t = 0; t < n; t++) y[j0 + t] = (float)buf[t];
        j0 += n;
    }
    return 0;
}

// Одна строка Q4 -> dst (k значений в double). Нужен скалярному MM при n > 1:
// строка разворачивается один раз на все столбцы (задача 0157, п.2). Значения
// те же, что даёт q4_dequant_group, поэтому результат MM не меняется побитово.
static void q4_row_double(double *dst, const uint8_t *q, const float *scales,
                          const float *mins, int64_t base, int k, int asym) {
    double buf[VTM_Q4_GROUP_SIZE];
    int j0 = 0;

    while (j0 < k) {
        int64_t idx = base + (int64_t)j0;
        uint64_t g = (uint64_t)idx >> 5;
        unsigned off = (unsigned)idx & 31u;
        int n = VTM_Q4_GROUP_SIZE - (int)off;
        int t;
        if (n > k - j0) n = k - j0;
        q4_dequant_group(buf, q, scales, mins, g, off, n, asym);
        for (t = 0; t < n; t++) dst[j0 + t] = buf[t];
        j0 += n;
    }
}

static void q4_tmv_rows(q4_tmv_job *j, int r0, int r1) {
    int r;

    for (r = r0; r < r1; r++) {
        int64_t base = (int64_t)r * (int64_t)j->cols;
        j->y[r] = (float)q4_dot_row(j->q, j->scales, j->mins, base, j->cols,
                                    j->x, 1, j->asym);
    }
}

static void q4_tmv_worker(void *p, int tid, int r0, int r1) {
    q4_tmv_job *j = (q4_tmv_job *)p;
    (void)tid;
    q4_tmv_rows(j, r0, r1);
}

#if VTM_Q4_NEON
// NEON-путь: ошибку ядра не превращаем в отказ (контракт vtm_q4_* — «не
// роняет прогон»), а откатываем строки на скалярный эталон.
static void q4_tmv_neon_worker(void *p, int tid, int r0, int r1) {
    q4_tmv_job *j = (q4_tmv_job *)p;
    (void)tid;
    if (vtm_neon_q4_tmv_rows(j->y, j->q, j->scales, j->mins, j->x, r0, r1,
                             j->cols, j->asym) != 0)
        q4_tmv_rows(j, r0, r1);
}
#endif

int vtm_q4_tmv(float *y, const uint8_t *q, const float *scales,
               const float *mins, const float *x, int rows, int cols,
               int asym) {
    q4_tmv_job job;
    vtm_rows_fn fn = q4_tmv_worker;

    if (!y || !q || !scales || !x) return -1;
    if (rows < 0 || cols < 0) return -1;
    if (asym && !mins) return -1;
    if (rows == 0 || cols == 0) return 0;
    {
        // Окно подкачки нибблов (см. «Q4: упреждающая подкачка» выше): без
        // него 4,1 ГБ 7B читаются по 16-КиБ фолтам со скоростью ~0,26 ГБ/с.
        uint64_t groups = ((uint64_t)rows * (uint64_t)cols + 31u) / 32u;
        q4_prefetch(q, (size_t)groups * (VTM_Q4_GROUP_SIZE / 2));
    }
    job.y = y;
    job.q = q;
    job.scales = scales;
    job.mins = mins;
    job.x = x;
    job.cols = cols;
    job.asym = asym;
#if VTM_Q4_NEON
    if (q4_simd_enabled() && vtm_simd_available()) fn = q4_tmv_neon_worker;
#endif
    vtm_parallel_rows(rows, (double)rows * (double)cols, fn, &job);
    return 0;
}

// MM: Y[r,c] = sum_t W[r,t] * B[t,c]. Строка W деквантизуется ОДИН раз на
// строку (в double), а не заново на каждый столбец: при n > 1 это убирает
// n-кратную лишнюю распаковку (задача 0157, п.2). Значения в буфере — те же,
// что даёт q4_dequant_group, порядок сложения по t прежний, поэтому результат
// побитово совпадает с прежним скалярным путём. Память — k double на поток
// (для 3B: 3072 * 8 Б = 24 КБ), выделяется один раз на вызов; если выделить
// не удалось, работает прежний путь «строка на каждый столбец».
static void q4_mm_rows(q4_mm_job *j, int tid, int r0, int r1) {
    int r, c;

    if (!j->rowbuf) {
        for (r = r0; r < r1; r++) {
            int64_t base = (int64_t)r * (int64_t)j->k;
            for (c = 0; c < j->n; c++)
                j->y[(size_t)r * (size_t)j->n + (size_t)c]
                    = (float)q4_dot_row(j->q, j->scales, j->mins, base, j->k,
                                        j->b + c, j->n, j->asym);
        }
        return;
    }
    {
        double *wrow = j->rowbuf + (size_t)tid * (size_t)j->k;
        for (r = r0; r < r1; r++) {
            int64_t base = (int64_t)r * (int64_t)j->k;
            float *yrow = j->y + (size_t)r * (size_t)j->n;
            q4_row_double(wrow, j->q, j->scales, j->mins, base, j->k,
                          j->asym);
            for (c = 0; c < j->n; c++) {
                double acc = 0.0;
                int t;
                for (t = 0; t < j->k; t++)
                    acc += wrow[t] * (double)j->b[(size_t)t * (size_t)j->n
                                                  + (size_t)c];
                yrow[c] = (float)acc;
            }
        }
    }
}

static void q4_mm_worker(void *p, int tid, int r0, int r1) {
    q4_mm_job *j = (q4_mm_job *)p;
    q4_mm_rows(j, tid, r0, r1);
}

#if VTM_Q4_NEON
static void q4_mm_neon_worker(void *p, int tid, int r0, int r1) {
    q4_mm_job *j = (q4_mm_job *)p;
    float *wrow = j->wbuf + (size_t)tid * (size_t)j->k;
    if (vtm_neon_q4_mm_rows(j->y, j->q, j->scales, j->mins, j->b, r0, r1,
                            j->k, j->n, j->asym, wrow) != 0)
        q4_mm_rows(j, tid, r0, r1);
}
#endif

int vtm_q4_mm(float *y, const uint8_t *q, const float *scales,
              const float *mins, const float *b, int m, int k, int n,
              int asym) {
    q4_mm_job job;
    int vt;

    if (!y || !q || !scales || !b) return -1;
    if (m < 0 || k < 0 || n < 0) return -1;
    if (asym && !mins) return -1;
    if (m == 0 || k == 0 || n == 0) return 0;
    // n == 1 — это TMV по строке (tied lm_head): общий путь, без буфера строки.
    if (n == 1) return vtm_q4_tmv(y, q, scales, mins, b, m, k, asym);
    {
        uint64_t groups = ((uint64_t)m * (uint64_t)k + 31u) / 32u;
        q4_prefetch(q, (size_t)groups * (VTM_Q4_GROUP_SIZE / 2));
    }
    job.y = y;
    job.q = q;
    job.scales = scales;
    job.mins = mins;
    job.b = b;
    job.k = k;
    job.n = n;
    job.asym = asym;
    job.rowbuf = NULL;
    job.wbuf = NULL;
    vt = vtm_threads();
#if VTM_Q4_NEON
    if (q4_simd_enabled() && vtm_simd_available()) {
        job.wbuf = (float *)malloc((size_t)vt * (size_t)k * sizeof(float));
        if (job.wbuf) {
            vtm_parallel_rows(m, (double)m * (double)k * (double)n,
                              q4_mm_neon_worker, &job);
            free(job.wbuf);
            return 0;
        }
    }
#endif
    job.rowbuf = (double *)malloc((size_t)vt * (size_t)k * sizeof(double));
    vtm_parallel_rows(m, (double)m * (double)k * (double)n, q4_mm_worker,
                      &job);
    free(job.rowbuf);
    return 0;
}

// --- Q4: батчевый prefill (задача 0162) ------------------------------------
//
// y[r*N + j] = sum_t W[r,t] * x[t*N + j] — N токенов против одной упакованной
// матрицы. Раскладка — как у батчевых ядер 0122/0159 (токен — младший индекс),
// см. vtm_backend.h.
//
// Смысл: поштучный prefill прогоняет по строке W на каждый токен, то есть
// N раз читает и распаковывает одни и те же нибблы. Здесь строка
// разворачивается в double ОДИН раз на пачку (q4_row_double) и умножается на
// N столбцов активаций. Порядок сложений для каждого (r,j) — тот же, что у
// q4_dot_row (по t, в double), поэтому скалярный результат побитово равен N
// вызовам vtm_q4_tmv/vtm_q4_mm; NEON-ядро (backend_neon.c) считает группу в
// f32 и сворачивает в double, как одноколоночные ядра 0157.
//
// Память — одна строка в double на поток (для 3B: 2048*8 = 16 КБ, для
// down_proj 11008*8 = 88 КБ); копии матрицы нет. Нет памяти — -1, и
// вызывающий (interp.c) идёт поштучным путём, как и раньше.
typedef struct {
    float *y;
    const uint8_t *q;
    const float *scales;
    const float *mins;
    const float *x;
    int rows;
    int cols;
    int ntok;
    int asym;
    double *rowbuf;   // vt * cols
} q4_batch_job;

static void q4_batch_rows(q4_batch_job *j, int tid, int r0, int r1) {
    double *wrow = j->rowbuf + (size_t)tid * (size_t)j->cols;
    int r, t, c;

    for (r = r0; r < r1; r++) {
        const int64_t base = (int64_t)r * (int64_t)j->cols;
        float *yrow = j->y + (size_t)r * (size_t)j->ntok;

        q4_row_double(wrow, j->q, j->scales, j->mins, base, j->cols, j->asym);
        for (c = 0; c < j->ntok; c++) {
            double acc = 0.0;
            for (t = 0; t < j->cols; t++)
                acc += wrow[t] * (double)j->x[(size_t)t * (size_t)j->ntok
                                             + (size_t)c];
            yrow[c] = (float)acc;
        }
    }
}

static void q4_batch_worker(void *p, int tid, int r0, int r1) {
    q4_batch_rows((q4_batch_job *)p, tid, r0, r1);
}

static int q4_batch_impl(float *y, const uint8_t *q, const float *scales,
                         const float *mins, const float *x, int rows,
                         int cols, int ntok, int asym) {
    q4_batch_job job;
    int vt;

    if (!y || !q || !scales || !x) return -1;
    if (rows < 0 || cols < 0 || ntok < 0) return -1;
    if (asym && !mins) return -1;
    if (rows == 0 || cols == 0 || ntok == 0) return 0;
    {
        // То же окно упреждающей подкачки, что у поштучных ядер: батч читает
        // тензор один раз, поэтому окно (256 МиБ вперёд) покрывает больше
        // строк за тот же madvise.
        uint64_t groups = ((uint64_t)rows * (uint64_t)cols + 31u) / 32u;
        q4_prefetch(q, (size_t)groups * (VTM_Q4_GROUP_SIZE / 2));
    }
    vt = vtm_threads();
    job.y = y;
    job.q = q;
    job.scales = scales;
    job.mins = mins;
    job.x = x;
    job.rows = rows;
    job.cols = cols;
    job.ntok = ntok;
    job.asym = asym;
    job.rowbuf = (double *)malloc((size_t)vt * (size_t)cols * sizeof(double));
    if (!job.rowbuf) return -1;   // вызывающий уйдёт на поштучный путь
    vtm_parallel_rows(rows, (double)rows * (double)cols * (double)ntok,
                      q4_batch_worker, &job);
    free(job.rowbuf);
    return 0;
}

#if VTM_Q4_NEON
// NEON-ядро (backend_neon.c). Отказ (-1) — не ошибка прогона: как и у
// одноколоночных ядер 0157, ниже работает скалярный эталон.
extern int vtm_neon_q4_batch(float *y, const uint8_t *q,
                                 const float *scales, const float *mins,
                                 const float *x, int rows, int cols,
                                 int ntok, int asym);
// int8-dot (SDOT) батчевое ядро 0163: те же аргументы + режим (1/2).
// Отказ (-1) — CPU без FEAT_DotProd, cols не кратен 32, нет памяти: тогда
// работает f32-ядро 0162, а не скаляр.
extern int vtm_neon_q4_batch_i8(float *y, const uint8_t *q,
                                const float *scales, const float *mins,
                                const float *x, int rows, int cols,
                                int ntok, int asym, int mode);
#define VTM_Q4_I8_NEON 1
#else
#define VTM_Q4_I8_NEON 0
#endif

// VNNI (AVX-512, int8-dot) для x86-64: ядро в backend_avx2.c, там же
// рантайм-детект `__builtin_cpu_supports("avx512vnni")`. На этой машине
// (arm64) не собирается и не проверялось — см. отчёт 0163.
#if defined(__x86_64__) && !defined(VTM_NO_AVX2)
extern int vtm_avx2_q4_batch_vnni(float *y, const uint8_t *q,
                                  const float *scales, const float *mins,
                                  const float *x, int rows, int cols,
                                  int ntok, int asym, int mode);
#define VTM_Q4_I8_X86 1
#else
#define VTM_Q4_I8_X86 0
#endif

// Есть ли int8-dot на этом CPU/в этой сборке (без учёта VTM_Q4_I8).
// Определена в backend_neon.c (там же — где ядра).
extern int vtm_q4_i8_hw(void);

// Режим int8-dot. VTM_Q4_I8 (общий для обоих int8-путей, задача 0169):
//   0/off — выключить int8-dot целиком (f32-путь, откат);
//   1     — один проход int8 (грубая точность, только для A/B);
//   2     — два прохода: int8 + остаток (по умолчанию);
//   3     — три плоскости: у декода остаток второй плоскости (шаг sx/127²),
//           у батчевого Q4 — то же, что 2 (там третьей плоскости нет).
// Не задано: декод kind 6/7 — VTM_Q4_I8_DECODE_DEFAULT плоскостей (0169),
// батчевый Q4 — выключен (как решено в 0163: порог 1e-4 там не достигнут).
// Почему по умолчанию 3, а не 2: на golden 20/20 обе дают argmax 20/20 и
// top-5 100%, но у 2 плоскостей max|Δlogits| = 2,2e-2 (порог 1e-2 в двух
// промптах из 20), у 3 — 1,7e-4. Третья плоскость стоит ~10% скорости ядра
// (1,38x против 1,58x на 2048x2048) и покупает 130-кратный запас точности.
// Значение запоминается при первом обращении (горячий путь): env читается
// один раз, как и раньше.
#define VTM_Q4_I8_DECODE_DEFAULT 3
static int g_q4_i8_mode = -2;      // батчевый Q4 (prefill), -2 — env не читали
static int g_q4k_i8_dec = -2;      // декод kind 6/7
#define VTM_Q4_I8_UNSET (-2)

// Значение VTM_Q4_I8: -1 — не задано, иначе 0..3 (мусор — 0, как в 0163).
static int q4_i8_env_value(void) {
    const char *e = getenv("VTM_Q4_I8");

    if (!e || !*e) return -1;
    if (*e >= '0' && *e <= '3') return *e - '0';
    return 0;
}

// Режим int8-dot батчевого Q4 (задача 0163): 0 — выкл., 1 — один проход,
// 2 — два (третьей плоскости у этого ядра нет).
int vtm_q4_i8_mode(void) {
    int m, v;

    if (g_q4_i8_mode != VTM_Q4_I8_UNSET) return g_q4_i8_mode;
    v = q4_i8_env_value();
    m = (v < 0) ? 0 : (v >= 2 ? 2 : v);
    if (!vtm_q4_i8_hw()) m = 0;   // CPU/сборка не умеют int8-dot
    g_q4_i8_mode = m;
    return m;
}

// Режим int8-dot декода kind 6/7 (задача 0169): число int8-плоскостей 0..3.
// Декодный GEMV на int8 есть только в NEON-сборке (backend_neon.c); на x86
// ядра нет, поэтому режим там всегда 0 — иначе имя "vnni3" обещало бы путь,
// которого в сборке не существует (VNNI-ядро 0163 — батчевое, не декодное).
int vtm_q4k_i8_mode(void) {
    int m, v;

#if !VTM_Q4_I8_NEON
    return 0;
#endif
    if (g_q4k_i8_dec != VTM_Q4_I8_UNSET) return g_q4k_i8_dec;
    v = q4_i8_env_value();
    m = (v < 0) ? VTM_Q4_I8_DECODE_DEFAULT : v;
    if (!vtm_q4_i8_hw()) m = 0;
    g_q4k_i8_dec = m;
    return m;
}

int vtm_q4_i8_set_mode(int mode) {
    int v;

    if (mode < 0) {
        g_q4_i8_mode = VTM_Q4_I8_UNSET;
        return vtm_q4_i8_mode();
    }
    v = mode > 3 ? 3 : mode;
    g_q4_i8_mode = vtm_q4_i8_hw() ? (v >= 2 ? 2 : v) : 0;
    return g_q4_i8_mode;
}

int vtm_q4k_i8_set_mode(int mode) {
    if (mode < 0) g_q4k_i8_dec = VTM_Q4_I8_UNSET;
    else g_q4k_i8_dec = vtm_q4_i8_hw() ? (mode > 3 ? 3 : mode) : 0;
    return vtm_q4k_i8_mode();
}

const char *vtm_q4_i8_name(void) {
    const int m = vtm_q4_i8_mode();

    if (m == 0) return "off";
#if VTM_Q4_I8_NEON
    return m == 2 ? "sdot2" : "sdot";
#elif VTM_Q4_I8_X86
    return m == 2 ? "vnni2" : "vnni";
#else
    return "off";
#endif
}

const char *vtm_q4k_i8_name(void) {
    const int m = vtm_q4k_i8_mode();

    if (m == 0) return "off";
#if VTM_Q4_I8_NEON
    return m == 3 ? "sdot3" : (m == 2 ? "sdot2" : "sdot");
#elif VTM_Q4_I8_X86
    return m == 3 ? "vnni3" : (m == 2 ? "vnni2" : "vnni");
#else
    return "off";
#endif
}

// Батчевое Q4-ядро: int8-dot (0163), иначе f32-пачка (0162), иначе скаляр.
// Порядок — по ожидаемой скорости; любой отказ ядра (-1) переводит на
// следующую ступень, прогон не падает.
static int q4_batch_simd(float *y, const uint8_t *q, const float *scales,
                         const float *mins, const float *x, int rows,
                         int cols, int ntok, int asym) {
    const int mode = vtm_q4_i8_mode();

    if (mode != 0) {
#if VTM_Q4_I8_NEON
        if (vtm_neon_q4_batch_i8(y, q, scales, mins, x, rows, cols, ntok,
                                 asym, mode) == 0)
            return 0;
#elif VTM_Q4_I8_X86
        if (vtm_avx2_q4_batch_vnni(y, q, scales, mins, x, rows, cols, ntok,
                                   asym, mode) == 0)
            return 0;
#endif
    }
#if VTM_Q4_NEON
    return vtm_neon_q4_batch(y, q, scales, mins, x, rows, cols, ntok, asym);
#else
    // На платформе без NEON/AVX2 ядра нет: параметры нужны только для
    // сигнатуры, иначе gcc с -Werror=unused-parameter ругается (CI ubuntu).
    (void)y; (void)q; (void)scales; (void)mins; (void)x;
    (void)rows; (void)cols; (void)ntok; (void)asym;
    return -1;
#endif
}

int vtm_q4_tmv_batch(float *y, const uint8_t *q, const float *scales,
                     const float *mins, const float *x, int rows, int cols,
                     int n_tokens, int asym) {
    if (rows < 0 || cols < 0 || n_tokens < 0) return -1;
    if (n_tokens == 1)   // одна колонка — прежнее одноколоночное ядро
        return vtm_q4_tmv(y, q, scales, mins, x, rows, cols, asym);
    if (q4_simd_enabled() && vtm_simd_available()
        && q4_batch_simd(y, q, scales, mins, x, rows, cols, n_tokens,
                         asym) == 0)
        return 0;
    return q4_batch_impl(y, q, scales, mins, x, rows, cols, n_tokens, asym);
}

int vtm_q4_mm_batch(float *y, const uint8_t *q, const float *scales,
                    const float *mins, const float *b, int m, int k,
                    int n_tokens, int asym) {
    if (m < 0 || k < 0 || n_tokens < 0) return -1;
    // Арифметика та же, что у TMV: Q4-матрица [m,k] против N столбцов.
    if (n_tokens == 1) return vtm_q4_mm(y, q, scales, mins, b, m, k, 1, asym);
    if (q4_simd_enabled() && vtm_simd_available()
        && q4_batch_simd(y, q, scales, mins, b, m, k, n_tokens,
                         asym) == 0)
        return 0;
    return q4_batch_impl(y, q, scales, mins, b, m, k, n_tokens, asym);
}

// --- остальные ядра --------------------------------------------------------

// Однопоточный RMSN — прежний код без изменений: при VTM_THREADS=1 и на
// малых n выполняется ровно он.
static int rmsnorm_scalar_serial(float *y, const float *x, const float *w,
                                 int n, float eps) {
    double sum = 0.0, mean, rms;
    int i;
    if (!y || !x || !w || n < 0) return -1;
    if (n == 0) return 0;
    for (i = 0; i < n; i++) sum += (double)x[i] * (double)x[i];
    mean = sum / (double)n;
    rms = sqrt(mean + (double)eps);
    if (rms == 0.0) {
        // x == 0 и eps == 0: предел 0/0 доопределяем нулём, чтобы не тащить NaN.
        memset(y, 0, (size_t)n * sizeof(float));
        return 0;
    }
    for (i = 0; i < n; i++)
        y[i] = (float)((double)x[i] / rms * (double)w[i]);
    return 0;
}

// --- RMSN по блокам для больших n -----------------------------------------
//
// Сумма квадратов режется на фиксированные блоки VTM_RMSN_BLOCK: каждый блок
// считается одним потоком целиком (порядок внутри блока прежний), затем
// частичные суммы складываются по возрастанию номера блока. Поэтому
// результат один и тот же при 2/4/8 потоках (побитово), а от
// VTM_THREADS=1 отличается только порядком сложения double — на уровне
// ~1e-16 относительной ошибки (в f32-выходе обычно не видно).
//
// Поэлементная часть — та же формула, что в serial-версии, и каждый элемент
// независим, поэтому тут совпадение побитовое при любом числе потоков.

#define VTM_RMSN_BLOCK 4096

typedef struct {
    const float *x;
    const float *w;
    float *y;
    double *sums;      // частичные суммы по блокам
    int n;
    double rms;
} rmsn_job;

static void rmsnorm_sum_worker(void *p, int tid, int b0, int b1) {
    rmsn_job *j = (rmsn_job *)p;
    int b, i;
    (void)tid;
    for (b = b0; b < b1; b++) {
        int i0 = b * VTM_RMSN_BLOCK;
        int i1 = i0 + VTM_RMSN_BLOCK;
        double sum = 0.0;
        if (i1 > j->n) i1 = j->n;
        for (i = i0; i < i1; i++) sum += (double)j->x[i] * (double)j->x[i];
        j->sums[b] = sum;
    }
}

static void rmsnorm_scale_worker(void *p, int tid, int b0, int b1) {
    rmsn_job *j = (rmsn_job *)p;
    int b, i;
    (void)tid;
    for (b = b0; b < b1; b++) {
        int i0 = b * VTM_RMSN_BLOCK;
        int i1 = i0 + VTM_RMSN_BLOCK;
        if (i1 > j->n) i1 = j->n;
        for (i = i0; i < i1; i++)
            j->y[i] = (float)((double)j->x[i] / j->rms * (double)j->w[i]);
    }
}

static int rmsnorm_scalar(float *y, const float *x, const float *w,
                          int n, float eps) {
    rmsn_job job;
    double sum = 0.0, mean, rms;
    int nblocks, b;

    if (!y || !x || !w || n < 0) return -1;
    if (n == 0) return 0;
    if (vtm_threads() < 2 || n < VTM_PAR_RMSN_MIN)
        return rmsnorm_scalar_serial(y, x, w, n, eps);

    nblocks = (n + VTM_RMSN_BLOCK - 1) / VTM_RMSN_BLOCK;
    job.x = x;
    job.w = w;
    job.y = y;
    job.n = n;
    job.sums = (double *)calloc((size_t)nblocks, sizeof(double));
    if (!job.sums)   // нет памяти — считаем как раньше
        return rmsnorm_scalar_serial(y, x, w, n, eps);

    vtm_parallel_rows(nblocks, 2.0 * (double)n, rmsnorm_sum_worker, &job);
    for (b = 0; b < nblocks; b++) sum += job.sums[b];
    free(job.sums);

    mean = sum / (double)n;
    rms = sqrt(mean + (double)eps);
    if (rms == 0.0) {
        memset(y, 0, (size_t)n * sizeof(float));
        return 0;
    }
    job.rms = rms;
    vtm_parallel_rows(nblocks, (double)n, rmsnorm_scale_worker, &job);
    return 0;
}

static int silu_scalar(float *y, const float *x, int n) {
    int i;
    if (!y || !x || n < 0) return -1;
    for (i = 0; i < n; i++) {
        double v = (double)x[i];
        if (v < -700.0) y[i] = 0.0f; // как в Python: без переполнения exp
        else y[i] = (float)(v / (1.0 + exp(-v)));
    }
    return 0;
}

static int mul_scalar(float *y, const float *a, const float *b, int n) {
    int i;
    if (!y || !a || !b || n < 0) return -1;
    for (i = 0; i < n; i++) y[i] = a[i] * b[i];
    return 0;
}

static int add_scalar(float *y, const float *a, const float *b, int n) {
    int i;
    if (!y || !a || !b || n < 0) return -1;
    for (i = 0; i < n; i++) y[i] = a[i] + b[i];
    return 0;
}

static int scal_scalar(float *y, const float *x, float k, int n) {
    int i;
    if (!y || !x || n < 0) return -1;
    for (i = 0; i < n; i++) y[i] = x[i] * k;
    return 0;
}

static int copy_scalar(float *y, const float *x, int n) {
    if (!y || !x || n < 0) return -1;
    if (n == 0) return 0;
    memmove(y, x, (size_t)n * sizeof(float));
    return 0;
}

static int emb_scalar(float *y, const float *e, int dim, int token) {
    if (!y || !e || dim <= 0 || token < 0) return -1;
    memmove(y, e + (size_t)token * (size_t)dim, (size_t)dim * sizeof(float));
    return 0;
}

// offset — сколько позиций уже прошло: маска оставляет j <= r + offset.
static int softmax_scalar(float *y, const float *x, int rows, int cols,
                          int causal, int offset) {
    int r, j;
    if (!y || !x || rows < 0 || cols < 0) return -1;
    if (rows == 0 || cols == 0) return 0;

    for (r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * (size_t)cols;
        float *yr = y + (size_t)r * (size_t)cols;
        long long limit = (long long)r + (long long)offset;
        double max = -INFINITY;
        double sum = 0.0;
        int any = 0;

        for (j = 0; j < cols; j++) {
            double v;
            if (causal && (long long)j > limit) continue;
            v = (double)xr[j];
            if (isnan(v)) continue;
            any = 1;
            if (v > max) max = v;
        }
        if (!any) {
            for (j = 0; j < cols; j++) yr[j] = 0.0f;
            continue;
        }
        for (j = 0; j < cols; j++) {
            double v;
            if (causal && (long long)j > limit) continue;
            v = (double)xr[j];
            if (isnan(v)) continue;
            sum += exp(v - max);
        }
        if (!(sum > 0.0) || !isfinite(sum)) {
            for (j = 0; j < cols; j++) yr[j] = 0.0f;
            continue;
        }
        for (j = 0; j < cols; j++) {
            double v;
            if (causal && (long long)j > limit) {
                yr[j] = 0.0f;
                continue;
            }
            v = (double)xr[j];
            if (isnan(v)) {
                yr[j] = 0.0f;
                continue;
            }
            yr[j] = (float)(exp(v - max) / sum);
        }
    }
    return 0;
}

// --- Q4_K/Q6_K (kind 6/7): блоки GGML на лету (задача 0165) ----------------
//
// Контракт — ADR 0018: сегмент несёт блоки GGML байт-в-байт (Q4_K — 144 байта
// на 256 значений, Q6_K — 210), fp32-материализации нет. Ядро деквантизует
// один под-блок (32 значения у Q4_K, 16 у Q6_K) в стековый буфер и сразу
// умножает на активации — пиковая память 256 Б на поток.
//
// Арифметика — double, как у kind 5: weight = d*sc*q - dmin*m (Q4_K) или
// d*sc*(q-32) (Q6_K) считается в double, произведение с активацией — тоже.
// Это эталон: NEON-путь (backend_neon.c) даёт расхождение порядка 1e-7 на
// строку, как и у Q4.
//
// Раскладка Q4_K: 32-байтовый кусок qs[32k:32k+32] — два под-блока: младшие
// нибблы дают под-блок 2k (32 значения подряд), старшие — 2k+1.
// Раскладка Q6_K: 16 под-блоков по 16 значений; для под-блока sub
// chunk = sub/8, quad = (sub%8)/2 (номер ниббла и сдвиг 2 бит из qh),
// half = sub%2.

static uint64_t qk_block_bytes(int kind) {
    return kind == VTM_TENSOR_Q4K ? (uint64_t)VTM_Q4K_BLOCK_BYTES
                                  : (uint64_t)VTM_Q6K_BLOCK_BYTES;
}

static double qk_load_f16(const uint8_t *p) {
    uint16_t h;
    memcpy(&h, p, sizeof h);
    return (double)vtm_half_to_float(h);
}

// 6-битные (scale, min) под-блока Q4_K — get_scale_min_k4 из ggml.
static void q4k_scale_min(const uint8_t *scales, unsigned j,
                          unsigned *sc, unsigned *mn) {
    if (j < 4u) {
        *sc = (unsigned)scales[j] & 0x3Fu;
        *mn = (unsigned)scales[j + 4u] & 0x3Fu;
    } else {
        *sc = ((unsigned)scales[j + 4u] & 0x0Fu)
            | (((unsigned)scales[j - 4u] >> 6) << 4);
        *mn = ((unsigned)scales[j + 4u] >> 4)
            | (((unsigned)scales[j] >> 6) << 4);
    }
}

// Под-блок -> buf (n значений, начиная с off внутри под-блока).
static void qk_dequant_sub(double *buf, const uint8_t *block, unsigned sub,
                           unsigned off, int n, int kind) {
    if (kind == VTM_TENSOR_Q4K) {
        double d = qk_load_f16(block);
        double dmin = qk_load_f16(block + 2u);
        const uint8_t *scales = block + 4u;
        const uint8_t *qs = block + 16u + (size_t)(sub >> 1) * 32u;
        unsigned sc, mn;
        double scale, mnv;
        int j;
        q4k_scale_min(scales, sub, &sc, &mn);
        scale = d * (double)sc;
        mnv = -(dmin * (double)mn);
        if (off == 0u && n == 32) {
            for (j = 0; j < n; j++) {
                unsigned byte = qs[j];
                unsigned q = (sub & 1u) ? (byte >> 4) : (byte & 0x0Fu);
                buf[j] = scale * (double)q + mnv;
            }
            return;
        }
        for (j = 0; j < n; j++) {
            unsigned within = off + (unsigned)j;
            unsigned byte = qs[within];
            unsigned q = (sub & 1u) ? (byte >> 4) : (byte & 0x0Fu);
            buf[j] = scale * (double)q + mnv;
        }
        return;
    }
    {
        unsigned chunk = sub >> 3, in = sub & 7u;
        unsigned quad = in >> 1, half = in & 1u;
        const uint8_t *ql = block + (size_t)chunk * 64u
                          + (size_t)(quad & 1u) * 32u + (size_t)half * 16u;
        const uint8_t *qh = block + 128u + (size_t)chunk * 32u
                          + (size_t)half * 16u;
        int sc = (int)(int8_t)block[192u + sub];
        double mult = qk_load_f16(block + 208u) * (double)sc;
        unsigned shift = quad * 2u;
        int j;
        for (j = 0; j < n; j++) {
            unsigned within = off + (unsigned)j;
            unsigned byte = ql[within];
            unsigned nib = (quad >= 2u) ? (byte >> 4) : (byte & 0x0Fu);
            unsigned q = nib | (((((unsigned)qh[within]) >> shift) & 3u) << 4);
            buf[j] = mult * ((double)q - 32.0);
        }
    }
}

static double qk_dot_row(const uint8_t *blocks, int64_t base, int k,
                         const float *v, int stride, int kind) {
    double buf[32];
    double acc = 0.0;
    int j0 = 0, sub_values = (kind == VTM_TENSOR_Q4K) ? 32 : 16;

    while (j0 < k) {
        int64_t idx = base + (int64_t)j0;
        uint64_t blk = (uint64_t)idx >> 8;
        unsigned within = (unsigned)idx & 255u;
        unsigned sub = within / (unsigned)sub_values;
        unsigned off = within % (unsigned)sub_values;
        int n = sub_values - (int)off;
        const uint8_t *block = blocks + (size_t)blk * (size_t)qk_block_bytes(kind);
        int t;
        if (n > k - j0) n = k - j0;
        qk_dequant_sub(buf, block, sub, off, n, kind);
        for (t = 0; t < n; t++)
            acc += buf[t] * (double)v[(size_t)(j0 + t) * (size_t)stride];
        j0 += n;
    }
    return acc;
}

static void qk_row_double(double *dst, const uint8_t *blocks, int64_t base,
                          int k, int kind) {
    double buf[32];
    int j0 = 0, sub_values = (kind == VTM_TENSOR_Q4K) ? 32 : 16;

    while (j0 < k) {
        int64_t idx = base + (int64_t)j0;
        uint64_t blk = (uint64_t)idx >> 8;
        unsigned within = (unsigned)idx & 255u;
        unsigned sub = within / (unsigned)sub_values;
        unsigned off = within % (unsigned)sub_values;
        int n = sub_values - (int)off;
        const uint8_t *block = blocks + (size_t)blk * (size_t)qk_block_bytes(kind);
        int t;
        if (n > k - j0) n = k - j0;
        qk_dequant_sub(buf, block, sub, off, n, kind);
        for (t = 0; t < n; t++) dst[j0 + t] = buf[t];
        j0 += n;
    }
}

// Одна строка kind 6/7 -> y (EMB): у таблицы словаря разворачивается только
// выбранная строка, в арене fp32-копии нет.
static int qk_dequant_row_impl(float *y, const uint8_t *blocks, int64_t base,
                               int cols, int kind) {
    double buf[32];
    int j0 = 0, sub_values = (kind == VTM_TENSOR_Q4K) ? 32 : 16;

    if (!y || !blocks || cols < 0 || base < 0) return -1;
    while (j0 < cols) {
        int64_t idx = base + (int64_t)j0;
        uint64_t blk = (uint64_t)idx >> 8;
        unsigned within = (unsigned)idx & 255u;
        unsigned sub = within / (unsigned)sub_values;
        unsigned off = within % (unsigned)sub_values;
        int n = sub_values - (int)off;
        const uint8_t *block = blocks + (size_t)blk * (size_t)qk_block_bytes(kind);
        int t;
        if (n > cols - j0) n = cols - j0;
        qk_dequant_sub(buf, block, sub, off, n, kind);
        for (t = 0; t < n; t++) y[j0 + t] = (float)buf[t];
        j0 += n;
    }
    return 0;
}

typedef struct {
    float *y;
    const uint8_t *blocks;
    const float *x;
    int cols;
    int kind;
} qk_tmv_job;

typedef struct {
    float *y;
    const uint8_t *blocks;
    const float *b;
    int k;
    int n;
    int kind;
    double *rowbuf;
} qk_mm_job;

static void qk_tmv_rows(qk_tmv_job *j, int tid, int r0, int r1) {
    int r;
    (void)tid;
    for (r = r0; r < r1; r++) {
        int64_t base = (int64_t)r * (int64_t)j->cols;
        j->y[r] = (float)qk_dot_row(j->blocks, base, j->cols, j->x, 1, j->kind);
    }
}

static void qk_tmv_worker(void *p, int tid, int r0, int r1) {
    qk_tmv_rows((qk_tmv_job *)p, tid, r0, r1);
}

static void qk_mm_rows(qk_mm_job *j, int tid, int r0, int r1) {
    int r, c;
    double *wrow = j->rowbuf + (size_t)tid * (size_t)j->k;

    for (r = r0; r < r1; r++) {
        int64_t base = (int64_t)r * (int64_t)j->k;
        float *yrow = j->y + (size_t)r * (size_t)j->n;
        qk_row_double(wrow, j->blocks, base, j->k, j->kind);
        for (c = 0; c < j->n; c++) {
            double acc = 0.0;
            int t;
            for (t = 0; t < j->k; t++)
                acc += wrow[t] * (double)j->b[(size_t)t * (size_t)j->n
                                              + (size_t)c];
            yrow[c] = (float)acc;
        }
    }
}

static void qk_mm_worker(void *p, int tid, int r0, int r1) {
    qk_mm_rows((qk_mm_job *)p, tid, r0, r1);
}

#if VTM_Q4_NEON
// NEON-откат при ошибке ядра — тот же скалярный эталон.
static void qk_tmv_neon_worker(void *p, int tid, int r0, int r1) {
    qk_tmv_job *j = (qk_tmv_job *)p;
    if (j->kind == VTM_TENSOR_Q4K) {
        if (vtm_neon_q4k_tmv_rows(j->y, j->blocks, j->x, r0, r1, j->cols) == 0)
            return;
    } else if (vtm_neon_q6k_tmv_rows(j->y, j->blocks, j->x, r0, r1,
                                     j->cols) == 0) {
        return;
    }
    qk_tmv_rows(j, tid, r0, r1);
}
#endif

// VTM_Q4K_STRICT=1 (см. backend_neon.c) — эталонное f64-накопление: int8-путь
// декода и батчевое ядро выключаются, всё идёт через qk_mm (double).
static int VTM_MAYBE_UNUSED q4k_strict_env(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *st = getenv("VTM_Q4K_STRICT");
        cached = (st && *st && *st != '0') ? 1 : 0;
    }
    return cached;
}

static int qk_tmv(float *y, const uint8_t *blocks, const float *x, int rows,
                  int cols, int kind) {
    qk_tmv_job job;
    vtm_rows_fn fn = qk_tmv_worker;

    if (!y || !blocks || !x || rows < 0 || cols < 0) return -1;
    if (rows == 0 || cols == 0) return 0;
    job.y = y;
    job.blocks = blocks;
    job.x = x;
    job.cols = cols;
    job.kind = kind;
#if VTM_WITH_METAL
    // GPU-путь декода (0192): те же GEMV, но на Metal. В hybrid (0198)
    // vtm_metal_gemv_active() ложно — поштучный GEMV остаётся на NEON, а на
    // GPU идут только батчевые GEMM prefill. Отказ (-1: нет
    // устройства/шейдера/буфера, форма не кратна блоку) — прежний CPU-путь
    // ниже, прогон не падает. VTM_Q4K_STRICT=1 — эталонное f64-накопление,
    // GPU его не повторяет, поэтому strict всегда идёт мимо Metal.
    if (!q4k_strict_env() && vtm_metal_gemv_active()
        && (double)rows * (double)cols >= vtm_metal_min_mac()) {
        const int rc = kind == VTM_TENSOR_Q6K
                     ? vtm_metal_q6k_gemv(y, blocks, x, rows, cols)
                     : vtm_metal_q4k_gemv(y, blocks, x, rows, cols);
        if (rc == 0) return 0;
    }
#endif
#if VTM_Q4_NEON
    if (q4_simd_enabled() && vtm_simd_available()) {
        // int8-dot декод (0169): активации квантуются один раз на токен,
        // строка — SDOT по под-блокам. Любой отказ ядра (-1: CPU без
        // FEAT_DotProd, cols не кратен 256, нет памяти) — f32-ядро 0167.
        const int planes = q4k_strict_env() ? 0 : vtm_q4k_i8_mode();

        if (planes > 0
            && vtm_neon_qk_gemv_i8(y, blocks, x, rows, cols,
                                   kind == VTM_TENSOR_Q6K, planes) == 0)
            return 0;
        fn = qk_tmv_neon_worker;
    }
#endif
    vtm_parallel_rows(rows, (double)rows * (double)cols, fn, &job);
    return 0;
}

static int qk_mm(float *y, const uint8_t *blocks, const float *b, int m, int k,
                 int n, int kind) {
    qk_mm_job job;
    int vt;

    if (!y || !blocks || !b || m < 0 || k < 0 || n < 0) return -1;
    if (m == 0 || k == 0 || n == 0) return 0;
    if (n == 1) return qk_tmv(y, blocks, b, m, k, kind);
    vt = vtm_threads();
    job.y = y;
    job.blocks = blocks;
    job.b = b;
    job.k = k;
    job.n = n;
    job.kind = kind;
    job.rowbuf = (double *)malloc((size_t)vt * (size_t)k * sizeof(double));
    if (!job.rowbuf) return -1;
    vtm_parallel_rows(m, (double)m * (double)k * (double)n, qk_mm_worker, &job);
    free(job.rowbuf);
    return 0;
}

int vtm_q4k_tmv(float *y, const uint8_t *blocks, const float *x, int rows,
                int cols) {
    return qk_tmv(y, blocks, x, rows, cols, VTM_TENSOR_Q4K);
}

int vtm_q4k_mm(float *y, const uint8_t *blocks, const float *b, int m, int k,
               int n) {
    return qk_mm(y, blocks, b, m, k, n, VTM_TENSOR_Q4K);
}

int vtm_q4k_dequant_row(float *y, const uint8_t *blocks, int64_t base,
                        int cols) {
    return qk_dequant_row_impl(y, blocks, base, cols, VTM_TENSOR_Q4K);
}

int vtm_q6k_tmv(float *y, const uint8_t *blocks, const float *x, int rows,
                int cols) {
    return qk_tmv(y, blocks, x, rows, cols, VTM_TENSOR_Q6K);
}

int vtm_q6k_mm(float *y, const uint8_t *blocks, const float *b, int m, int k,
               int n) {
    return qk_mm(y, blocks, b, m, k, n, VTM_TENSOR_Q6K);
}

int vtm_q6k_dequant_row(float *y, const uint8_t *blocks, int64_t base,
                        int cols) {
    return qk_dequant_row_impl(y, blocks, base, cols, VTM_TENSOR_Q6K);
}

// --- батчевые kind 6/7 (задача 0167) --------------------------------------
//
// Контракт — как у vtm_q4_*_batch (vtm_backend.h): x[t*N + j], y[r*N + j],
// строка W разворачивается один раз на пачку. С 0189 первым работает
// int8-dot GEMM (vtm_neon_qk_batch_i8, backend_neon.c): строка весов
// разворачивается в int8 ТОЧНО (как у декода 0169) и умножается на 4 токена
// пачки за SDOT, поэтому пачка не только читает вес один раз, но и делает
// 16 MAC за инструкцию вместо 4 у FMA. Арифметика ядра повторяет поштучный
// int8-GEMV бит в бит, поэтому пачка на SIMD больше не «в пределах 1e-5».
//
// Порядок ступеней: int8-dot (плоскости — как у декода, VTM_Q4K_BATCH_I8 может
// переопределить) -> f32-ядро 0167 (вес в f32, 4 MAC/FMA) -> скалярный qk_mm
// (double, побитово как поштучный скалярный путь). Любой отказ (-1: нет
// памяти, cols не кратен 256, CPU без FEAT_DotProd) переводит на следующую
// ступень, прогон не падает.
//
// VTM_Q4K_BATCH=0 — выключить батчевые ядра kind 6/7 целиком (A/B и откат).
// VTM_Q4K_STRICT=1 — эталонное f64-накопление: ни int8, ни f32-пачка не
// включаются, пачка идёт через qk_mm (double).
static int VTM_MAYBE_UNUSED q4k_batch_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("VTM_Q4K_BATCH");
        const char *st = getenv("VTM_Q4K_STRICT");
        int strict = (st && *st && *st != '0') ? 1 : 0;
        cached = (e && *e && *e == '0') || strict ? 0 : 1;
    }
    return cached;
}

// Число int8-плоскостей у батчевого GEMM kind 6/7 (задача 0189).
// VTM_Q4K_BATCH_I8=0 — f32-ядро 0167; 1/2/3 — int8 с явным числом плоскостей;
// не задано — как у поштучного декода (vtm_q4k_i8_mode()), тогда пачка
// побитово равна поштучному пути. Мусор в переменной — 0 (выключить int8).
static int VTM_MAYBE_UNUSED q4k_batch_i8_planes(void) {
    static int env = -2;

    if (env == -2) {
        const char *e = getenv("VTM_Q4K_BATCH_I8");
        int v = -1;

        if (e && *e >= '0' && *e <= '3' && e[1] == '\0') v = *e - '0';
        else if (e && *e) v = 0;
        env = v;
    }
    if (env >= 0) return env;
    return vtm_q4k_i8_mode();
}

#if VTM_Q4_NEON
// Два int8-ядра (0189): точное (побитово как поштучный декод) и быстрое
// (4 токена в дорожках SDOT, но иной порядок f32-сложения — Δlogits 1e-4).
extern int vtm_neon_qk_batch_i8(float *y, const uint8_t *blocks,
                                const float *x, int rows, int cols, int ntok,
                                int q6, int planes);
extern int vtm_neon_qk_batch_i8_fast(float *y, const uint8_t *blocks,
                                     const float *x, int rows, int cols,
                                     int ntok, int q6, int planes);
#define VTM_QK_BATCH_I8_NEON 1
#else
#define VTM_QK_BATCH_I8_NEON 0
#endif

// Какое int8-ядро зовёт батчевый путь: 0 — точное (по умолчанию), 1 — быстрое.
// VTM_Q4K_BATCH_KERNEL=fast — быстрое (A/B-замер и машины, где важнее
// скорость: точность тогда как у f32-ядра 0167, Δlogits ~1e-4 к поштучному).
static int VTM_MAYBE_UNUSED q4k_batch_kernel_fast(void) {
    static int cached = -1;

    if (cached < 0) {
        const char *e = getenv("VTM_Q4K_BATCH_KERNEL");

        cached = (e && e[0] == 'f' && e[1] == 'a' && e[2] == 's' && e[3] == 't'
                  && e[4] == '\0') ? 1 : 0;
    }
    return cached;
}

static int qk_tmv_batch(float *y, const uint8_t *blocks, const float *x,
                        int rows, int cols, int ntok, int kind) {
    if (!y || !blocks || !x || rows < 0 || cols < 0 || ntok < 0) return -1;
    if (rows == 0 || cols == 0 || ntok == 0) return 0;
    if (ntok == 1) return qk_tmv(y, blocks, x, rows, cols, kind);
#if VTM_Q4_NEON
    if (q4k_batch_enabled() && q4_simd_enabled() && vtm_simd_available()) {
        int rc;

#if VTM_QK_BATCH_I8_NEON
        // int8-dot GEMM (0189): первый выбор — он и быстрее f32-ядра, и
        // побитово равен поштучному int8-GEMV.
        {
            const int planes = q4k_strict_env() ? 0 : q4k_batch_i8_planes();

            if (planes > 0) {
                const int fast = q4k_batch_kernel_fast();

                rc = fast
                   ? vtm_neon_qk_batch_i8_fast(y, blocks, x, rows, cols, ntok,
                                               kind == VTM_TENSOR_Q6K, planes)
                   : vtm_neon_qk_batch_i8(y, blocks, x, rows, cols, ntok,
                                          kind == VTM_TENSOR_Q6K, planes);
                if (rc == 0) return 0;
            }
        }
#endif
        if (kind == VTM_TENSOR_Q4K)
            rc = vtm_neon_q4k_batch(y, blocks, x, rows, cols, ntok);
        else
            rc = vtm_neon_q6k_batch(y, blocks, x, rows, cols, ntok);
        if (rc == 0) return 0;
    }
#endif
    return qk_mm(y, blocks, x, rows, cols, ntok, kind);
}

int vtm_q4k_tmv_batch(float *y, const uint8_t *blocks, const float *x,
                      int rows, int cols, int n_tokens) {
    return qk_tmv_batch(y, blocks, x, rows, cols, n_tokens, VTM_TENSOR_Q4K);
}

int vtm_q4k_mm_batch(float *y, const uint8_t *blocks, const float *b, int m,
                     int k, int n_tokens) {
    // Раскладка и арифметика те же, что у TMV: A[m,k] против N столбцов.
    return qk_tmv_batch(y, blocks, b, m, k, n_tokens, VTM_TENSOR_Q4K);
}

int vtm_q6k_tmv_batch(float *y, const uint8_t *blocks, const float *x,
                      int rows, int cols, int n_tokens) {
    return qk_tmv_batch(y, blocks, x, rows, cols, n_tokens, VTM_TENSOR_Q6K);
}

int vtm_q6k_mm_batch(float *y, const uint8_t *blocks, const float *b, int m,
                     int k, int n_tokens) {
    return qk_tmv_batch(y, blocks, b, m, k, n_tokens, VTM_TENSOR_Q6K);
}

// --- int8 (kind 4): упакованная таблица словаря, задача 0170 ----------------
//
// Таблица 151936×2048 в fp32 — 1,24 ГиБ, и декод читал её целиком каждый
// токен (36,6 мс при 34 ГБ/с — полоса памяти, потолок ~27 ток/с). Формат
// kind 4 хранит её int8 (блок 128): загрузчик с 0170 оставляет байты q в
// отображении, а в арену кладёт только fp32-масштабы (9,7 МиБ у 3B).
//
// Ядра этой секции:
//   * vtm_i8_tmv / vtm_i8_mm — эталон в double (n == 1 и произвольное n),
//     ровно по определению w = q·scale: сумма по блоку 128 копится в double
//     и умножается на масштаб блока;
//   * vtm_i8_dequant_row — одна строка таблицы (EMB; в fp32 не разворачиваем
//     ничего, кроме неё);
//   * vtm_i8_gemv — рабочий GEMV декода: NEON int8-dot (SDOT) с квантованными
//     активациями (0169), иначе переносимый f32-путь по блокам 128.

typedef struct {
    float *y;
    const int8_t *q;
    const float *scales;
    const float *x;
    int rows;
    int cols;
} i8_tmv_job;

// Строка int8 (row — указатель на её начало, base — её глобальный индекс):
// сумма по блоку 128 в double, умножение на масштаб блока. v — x (stride 1)
// либо столбец B (stride n).
static double i8_dot_row(const int8_t *row, const float *scales, int64_t base,
                         int k, const float *v, int stride) {
    double acc = 0.0;
    int j0 = 0;

    while (j0 < k) {
        int64_t idx = base + (int64_t)j0;
        int block = (int)(idx / (int64_t)VTM_SCALE_BLOCK_128);
        int n = (int)((int64_t)VTM_SCALE_BLOCK_128
                      - idx % (int64_t)VTM_SCALE_BLOCK_128);
        double sum = 0.0;
        int t;

        if (n > k - j0) n = k - j0;
        for (t = 0; t < n; t++)
            sum += (double)row[j0 + t]
                 * (double)v[(size_t)(j0 + t) * (size_t)stride];
        acc += sum * (double)load_f32_unaligned(scales, block);
        j0 += n;
    }
    return acc;
}

int vtm_i8_tmv(float *y, const int8_t *q, const float *scales,
               const float *x, int rows, int cols) {
    int r;

    if (!y || !q || !scales || !x || rows < 0 || cols < 0) return -1;
    for (r = 0; r < rows; r++)
        y[r] = (float)i8_dot_row(q + (size_t)r * (size_t)cols, scales,
                                 (int64_t)r * (int64_t)cols, cols, x, 1);
    return 0;
}

int vtm_i8_mm(float *y, const int8_t *q, const float *scales,
              const float *b, int m, int k, int n) {
    int r, c;

    if (!y || !q || !scales || !b || m < 0 || k < 0 || n < 0) return -1;
    if (!m || !k || !n) return 0;
    for (r = 0; r < m; r++) {
        const int8_t *row = q + (size_t)r * (size_t)k;
        for (c = 0; c < n; c++)
            y[(size_t)r * (size_t)n + (size_t)c] = (float)i8_dot_row(
                row, scales, (int64_t)r * (int64_t)k, k, b + (size_t)c, n);
    }
    return 0;
}

// Одна строка int8 -> y (EMB). Таблица остаётся упакованной: разворачивается
// только выбранная строка и только на время EMB.
int vtm_i8_dequant_row(float *y, const int8_t *q, const float *scales,
                       int64_t base, int cols) {
    int j, block = -1;
    double scale = 0.0;

    if (!y || !q || !scales || cols < 0 || base < 0) return -1;
    for (j = 0; j < cols; j++) {
        int b = (int)((base + (int64_t)j) / (int64_t)VTM_SCALE_BLOCK_128);
        if (b != block) {
            block = b;
            scale = (double)load_f32_unaligned(scales, b);
        }
        y[j] = (float)((double)q[base + (int64_t)j] * scale);
    }
    return 0;
}

// Переносимый рабочий путь (без SIMD): блок 128 значений деquantится на лету
// и умножается на активации, сумма по блоки — в double. Память — O(1) от
// размера таблицы; это же ядро считает на платформах без int8-dot.
static void i8_tmv_rows_f32(i8_tmv_job *j, int r0, int r1) {
    const int cols = j->cols;
    int r;

    for (r = r0; r < r1; r++) {
        const int8_t *row = j->q + (size_t)r * (size_t)cols;
        const int64_t base = (int64_t)r * (int64_t)cols;
        double total = 0.0;
        int j0 = 0;

        while (j0 < cols) {
            int64_t idx = base + (int64_t)j0;
            int block = (int)(idx / (int64_t)VTM_SCALE_BLOCK_128);
            int n = (int)((int64_t)VTM_SCALE_BLOCK_128
                          - idx % (int64_t)VTM_SCALE_BLOCK_128);
            double scale = (double)load_f32_unaligned(j->scales, block);
            float sum = 0.0f;
            int t;

            if (n > cols - j0) n = cols - j0;
            for (t = 0; t < n; t++)
                sum += (float)row[j0 + t] * j->x[j0 + t];
            total += (double)sum * scale;
            j0 += n;
        }
        j->y[r] = (float)total;
    }
}

static void i8_tmv_worker(void *p, int tid, int r0, int r1) {
    (void)tid;
    i8_tmv_rows_f32((i8_tmv_job *)p, r0, r1);
}

#if VTM_Q4_NEON
// NEON-ядро int8-dot GEMV (backend_neon.c). Отказ (-1) — CPU без FEAT_DotProd,
// cols не кратен 128 или нет памяти: тогда работает переносимый f32-путь.
extern int vtm_neon_i8_gemv(float *y, const int8_t *q, const float *scales,
                            const float *x, int rows, int cols, int planes);
#endif

// GEMV по упакованной int8-таблице: y[r] = Σ_j q[r,j]·sc[j/128]·x[j].
// Режим int8-точен как у декода (VTM_Q4_I8, число плоскостей): 0 — активации
// точно в f32 (переносимый путь), 1..3 — SDOT с int8-плоскостями.
// 0 — успех, -1 — неверные аргументы.
int vtm_i8_gemv(float *y, const int8_t *q, const float *scales,
                const float *x, int rows, int cols) {
    i8_tmv_job job;

    if (!y || !q || !scales || !x) return -1;
    if (rows < 0 || cols < 0) return -1;
    if (!rows || !cols) return 0;
#if VTM_WITH_METAL
    // int8-таблица словаря (kind 4) на GPU (0192). GPU считает f32-аккумулятор,
    // а не int8-плоскости; точность выше, argmax/Δ укладываются в 1e-2.
    // В hybrid (0198) lm_head декода остаётся на NEON: gemv_active ложно.
    if (!q4k_strict_env() && vtm_metal_gemv_active()
        && (double)rows * (double)cols >= vtm_metal_min_mac()) {
        if (vtm_metal_i8_gemv(y, q, scales, x, rows, cols) == 0)
            return 0;
    }
#endif
#if VTM_Q4_NEON
    if (q4_simd_enabled() && vtm_simd_available()) {
        const int planes = q4k_strict_env() ? 0 : vtm_q4k_i8_mode();

        if (planes > 0
            && vtm_neon_i8_gemv(y, q, scales, x, rows, cols, planes) == 0)
            return 0;
    }
#endif
    job.y = y;
    job.q = q;
    job.scales = scales;
    job.x = x;
    job.rows = rows;
    job.cols = cols;
    vtm_parallel_rows(rows, (double)rows * (double)cols, i8_tmv_worker, &job);
    return 0;
}

// --- GDELTA: шаг gated delta rule (задачи 0176, 0243, 0245) ----------------
//
// Математика и раскладка состояния — в vtm_backend.h. Здесь два ядра:
//
//   * vtm_scalar_gdelta_step — эталон (double, состояние в f32 на каждом
//     шаге). Это прежний цикл op_gdelta из interp.c, перенесённый в бэкенд
//     без изменения арифметики: паритет с tools/vtm_ref.py держится на нём.
//   * vtm_gdelta_step_f32 — переносимый быстрый путь. Свёртки u = k̂ᵀS и
//     o = S_tᵀq̂ (это два из трёх проходов по состоянию) копятся в f32:
//     4 независимые ленты по Dv сбрасывают частичную сумму в double каждые
//     GD_BLOCK (8) строк dk. Ошибка такой свёртки ~B·εf32 от Σ|слагаемых|
//     (≈1e-7 отн. при Dk=128), а не sqrt(Dk)·εf32 у одной f32-цепи.
//     Обновление состояния остаётся в double и округляется в f32 на каждом
//     шаге — это контракт ABI (state после каждого токена — ровно f32, как в
//     эталоне), на нём стоит длинный прогон. Замер 0245: f32-арифметика в
//     обновлении (2,26x вместо 1,53x) ломает паритет —
//     tests/vtm/test_gated_delta_parity.py даёт max|Δy| = 1,19e-6 при пороге
//     1e-6 (относительная ошибка усиливается сокращением в o).
//
// Порядок голов (kh снаружи, value-головы внутри) — тот же, что был в
// interp.c, поэтому double-эталон побитово повторяет прежнее поведение.

#define GD_BLOCK 8   // строк dk на одну f32-порцию свёртки

double vtm_gdelta_sigmoid(double value) {
    if (value >= 0.0) return 1.0 / (1.0 + exp(-value));
    {
        double scaled = exp(value);
        return scaled / (1.0 + scaled);
    }
}

double vtm_gdelta_silu(double value) {
    if (value < -700.0) return 0.0;
    return value / (1.0 + exp(-value));
}

// Строка x[0..dim) в x/sqrt(x·x + eps), всё в double (как в эталоне).
// Нулевая строка остаётся нулевой: при eps = 0 деление на ноль дало бы NaN.
void vtm_gdelta_l2_row(const float *row, int dim, double eps, double *out) {
    double square = 0.0, denominator, norm;
    int i;

    for (i = 0; i < dim; i++)
        square += (double)row[i] * (double)row[i];
    denominator = square + eps;
    if (denominator <= 0.0) {
        for (i = 0; i < dim; i++) out[i] = 0.0;
        return;
    }
    norm = sqrt(denominator);
    for (i = 0; i < dim; i++) out[i] = (double)row[i] / norm;
}

// Проверка аргументов, общая для трёх ядер.
static int gdelta_check(const vtm_gdelta_args *a) {
    if (!a || !a->state || !a->q || !a->k || !a->v || !a->beta || !a->g
        || !a->z || !a->norm_w || !a->y)
        return -1;
    if (a->n_k_heads <= 0 || a->key_dim <= 0 || a->n_v_heads <= 0
        || a->value_dim <= 0)
        return -1;
    if (a->n_v_heads % a->n_k_heads != 0) return -1;
    if (!(a->eps >= 0.0)) return -1;   // NaN тоже отказ
    return 0;
}

int vtm_scalar_gdelta_step(const vtm_gdelta_args *a) {
    double *scratch = NULL, *qhat, *khat, *u, *gamma;
    size_t state_base, scratch_len;
    int kh, gidx, h, dk, dv, group;
    double eps, alpha, beta_head, inverse;
    const int Dk = a->key_dim, Dv = a->value_dim;

    if (gdelta_check(a) != 0) return -1;
    group = a->n_v_heads / a->n_k_heads;

    scratch_len = (size_t)2u
                * ((size_t)(a->n_k_heads * Dk) + (size_t)Dv);
    scratch = (double *)malloc(scratch_len * sizeof(double));
    if (!scratch) return -1;
    qhat = scratch;
    khat = qhat + (size_t)a->n_k_heads * (size_t)Dk;
    u = khat + (size_t)a->n_k_heads * (size_t)Dk;
    gamma = u + Dv;

    eps = (double)a->eps;
    for (kh = 0; kh < a->n_k_heads; kh++) {
        size_t key_base = (size_t)kh * (size_t)Dk;

        vtm_gdelta_l2_row(a->q + key_base, Dk, eps, qhat + key_base);
        vtm_gdelta_l2_row(a->k + key_base, Dk, eps, khat + key_base);
        if (a->scale_q) {
            double qs = 1.0 / sqrt((double)Dk);

            for (dk = 0; dk < Dk; dk++) qhat[key_base + (size_t)dk] *= qs;
        }
    }
    for (kh = 0; kh < a->n_k_heads; kh++) {
        const double *qrow = qhat + (size_t)kh * (size_t)Dk;
        const double *krow = khat + (size_t)kh * (size_t)Dk;

        for (gidx = 0; gidx < group; gidx++) {
            h = a->group_major ? (gidx * a->n_k_heads + kh)
                               : (kh * group + gidx);
            alpha = exp((double)a->g[h]);
            beta_head = vtm_gdelta_sigmoid((double)a->beta[h]);
            state_base = (size_t)h * (size_t)Dk * (size_t)Dv;

            // u[dv] = Σ_dk S[dk,dv]·k̂[dk]
            for (dv = 0; dv < Dv; dv++) u[dv] = 0.0;
            for (dk = 0; dk < Dk; dk++) {
                double k_value = krow[dk];
                const float *row;

                if (k_value == 0.0) continue;
                row = a->state + state_base + (size_t)dk * (size_t)Dv;
                for (dv = 0; dv < Dv; dv++)
                    u[dv] += (double)row[dv] * k_value;
            }
            for (dv = 0; dv < Dv; dv++)
                gamma[dv] = (double)a->v[(size_t)h * (size_t)Dv + dv]
                          - alpha * u[dv];
            // S_t = α·S_{t-1} + β·γ·k̂ᵀ; состояние — f32 сразу, как в эталоне.
            for (dk = 0; dk < Dk; dk++) {
                double k_value = krow[dk];
                float *row = a->state + state_base + (size_t)dk * (size_t)Dv;

                for (dv = 0; dv < Dv; dv++)
                    row[dv] = (float)(alpha * (double)row[dv]
                                      + beta_head * gamma[dv] * k_value);
            }
            // o = S_t·q̂ — уже по обновлённому состоянию.
            for (dv = 0; dv < Dv; dv++) u[dv] = 0.0;
            for (dk = 0; dk < Dk; dk++) {
                double q_value = qrow[dk];
                const float *row;

                if (q_value == 0.0) continue;
                row = a->state + state_base + (size_t)dk * (size_t)Dv;
                for (dv = 0; dv < Dv; dv++)
                    u[dv] += (double)row[dv] * q_value;
            }
            {
                double mean_square = 0.0, denominator;

                for (dv = 0; dv < Dv; dv++)
                    mean_square += u[dv] * u[dv];
                mean_square /= (double)Dv;
                denominator = mean_square + eps;
                inverse = (denominator <= 0.0)
                        ? 0.0 : 1.0 / sqrt(denominator);
            }
            for (dv = 0; dv < Dv; dv++)
                a->y[(size_t)h * (size_t)Dv + dv] = (float)(
                    u[dv] * inverse * (double)a->norm_w[dv]
                    * vtm_gdelta_silu((double)a->z[(size_t)h * (size_t)Dv + dv]));
        }
    }
    free(scratch);
    return 0;
}

int vtm_gdelta_step_f32(const vtm_gdelta_args *a) {
    double *scratch = NULL, *qhat, *khat, *u, *gamma, *o;
    size_t scratch_len;
    int kh, gidx, h, dk, dv, dv0, dk0, group;
    double eps, alpha, beta_head, inverse;
    const int Hk = a->n_k_heads, Dk = a->key_dim;
    const int Hv = a->n_v_heads, Dv = a->value_dim;

    if (gdelta_check(a) != 0) return -1;
    group = Hv / Hk;
    scratch_len = (size_t)2u * ((size_t)Hk * (size_t)Dk)
                + 3u * (size_t)Dv;
    scratch = (double *)malloc(scratch_len * sizeof(double));
    if (!scratch) return -1;
    qhat = scratch;
    khat = qhat + (size_t)Hk * (size_t)Dk;
    u = khat + (size_t)Hk * (size_t)Dk;
    gamma = u + Dv;
    o = gamma + Dv;

    eps = (double)a->eps;
    for (kh = 0; kh < Hk; kh++) {
        size_t key_base = (size_t)kh * (size_t)Dk;

        vtm_gdelta_l2_row(a->q + key_base, Dk, eps, qhat + key_base);
        vtm_gdelta_l2_row(a->k + key_base, Dk, eps, khat + key_base);
        if (a->scale_q) {
            double qs = 1.0 / sqrt((double)Dk);

            for (dk = 0; dk < Dk; dk++) qhat[key_base + (size_t)dk] *= qs;
        }
    }
    for (kh = 0; kh < Hk; kh++) {
        const double *qrow = qhat + (size_t)kh * (size_t)Dk;
        const double *krow = khat + (size_t)kh * (size_t)Dk;

        for (gidx = 0; gidx < group; gidx++) {
            const float *base;
            const float *vrow;

            h = a->group_major ? (gidx * Hk + kh) : (kh * group + gidx);
            alpha = exp((double)a->g[h]);
            beta_head = vtm_gdelta_sigmoid((double)a->beta[h]);
            base = a->state
                 + (size_t)h * (size_t)Dk * (size_t)Dv;
            vrow = a->v + (size_t)h * (size_t)Dv;

            // u[dv] = Σ_dk S[dk,dv]·k̂[dk], четыре ленты, сброс в double.
            for (dv = 0; dv < Dv; dv++) u[dv] = 0.0;
            for (dv0 = 0; dv0 + 4 <= Dv; dv0 += 4) {
                double t0 = 0.0, t1 = 0.0, t2 = 0.0, t3 = 0.0;

                for (dk0 = 0; dk0 < Dk; dk0 += GD_BLOCK) {
                    int dk1 = dk0 + GD_BLOCK;
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

                    if (dk1 > Dk) dk1 = Dk;
                    for (dk = dk0; dk < dk1; dk++) {
                        const float *row = base + (size_t)dk * (size_t)Dv
                                         + (size_t)dv0;
                        float kv = (float)krow[dk];

                        s0 += row[0] * kv;
                        s1 += row[1] * kv;
                        s2 += row[2] * kv;
                        s3 += row[3] * kv;
                    }
                    t0 += (double)s0;
                    t1 += (double)s1;
                    t2 += (double)s2;
                    t3 += (double)s3;
                }
                u[dv0] = t0;
                u[dv0 + 1] = t1;
                u[dv0 + 2] = t2;
                u[dv0 + 3] = t3;
            }
            // Хвост Dv % 4 — короткая double-свёртка (её и так немного).
            for (dv = dv0; dv < Dv; dv++) {
                double t = 0.0;

                for (dk = 0; dk < Dk; dk++)
                    t += (double)base[(size_t)dk * (size_t)Dv + (size_t)dv]
                       * krow[dk];
                u[dv] = t;
            }
            for (dv = 0; dv < Dv; dv++) gamma[dv] = (double)vrow[dv] - alpha * u[dv];

            // S_t = α·S + β·γ·k̂ᵀ (double, в f32 на каждом элементе) и сразу
            // o[dv] += S_t[dk,dv]·q̂[dk] — по уже округлённому состоянию.
            for (dv = 0; dv < Dv; dv++) o[dv] = 0.0;
            for (dv0 = 0; dv0 + 4 <= Dv; dv0 += 4) {
                double t0 = 0.0, t1 = 0.0, t2 = 0.0, t3 = 0.0;

                for (dk0 = 0; dk0 < Dk; dk0 += GD_BLOCK) {
                    int dk1 = dk0 + GD_BLOCK;
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

                    if (dk1 > Dk) dk1 = Dk;
                    for (dk = dk0; dk < dk1; dk++) {
                        float *row = (float *)base + (size_t)dk * (size_t)Dv
                                   + (size_t)dv0;
                        double bk = beta_head * krow[dk];
                        float qv = (float)qrow[dk];
                        float n0, n1, n2, n3;

                        n0 = (float)(alpha * (double)row[0]
                                     + bk * gamma[dv0]);
                        n1 = (float)(alpha * (double)row[1]
                                     + bk * gamma[dv0 + 1]);
                        n2 = (float)(alpha * (double)row[2]
                                     + bk * gamma[dv0 + 2]);
                        n3 = (float)(alpha * (double)row[3]
                                     + bk * gamma[dv0 + 3]);
                        row[0] = n0;
                        row[1] = n1;
                        row[2] = n2;
                        row[3] = n3;
                        s0 += n0 * qv;
                        s1 += n1 * qv;
                        s2 += n2 * qv;
                        s3 += n3 * qv;
                    }
                    t0 += (double)s0;
                    t1 += (double)s1;
                    t2 += (double)s2;
                    t3 += (double)s3;
                }
                o[dv0] = t0;
                o[dv0 + 1] = t1;
                o[dv0 + 2] = t2;
                o[dv0 + 3] = t3;
            }
            for (dv = dv0; dv < Dv; dv++) {
                double t = 0.0;

                for (dk = 0; dk < Dk; dk++) {
                    size_t idx = (size_t)dk * (size_t)Dv + (size_t)dv;
                    float sv = (float)(alpha * (double)base[idx]
                                       + beta_head * krow[dk]
                                         * gamma[dv]);

                    ((float *)base)[idx] = sv;
                    t += (double)sv * qrow[dk];
                }
                o[dv] = t;
            }
            {
                double mean_square = 0.0, denominator;

                for (dv = 0; dv < Dv; dv++)
                    mean_square += o[dv] * o[dv];
                mean_square /= (double)Dv;
                denominator = mean_square + eps;
                inverse = (denominator <= 0.0)
                        ? 0.0 : 1.0 / sqrt(denominator);
            }
            for (dv = 0; dv < Dv; dv++)
                a->y[(size_t)h * (size_t)Dv + dv] = (float)(
                    o[dv] * inverse * (double)a->norm_w[dv]
                    * vtm_gdelta_silu((double)a->z[(size_t)h * (size_t)Dv + dv]));
        }
    }
    free(scratch);
    return 0;
}

// Сообщить диспетчеру, какой бэкенд сейчас у машины: vtm_set_backend() может
// сменить metal на simd/scalar уже после выбора из env, и GEMV kind 4/6/7 не
// должны остаться на GPU. Зовётся из loader.c (одна строка) и из выбора.
// Закрыть Metal-кэш перед освобождением модели (no-copy буферы держат VA).
void vtm_backend_forget_metal(void) {
#if VTM_WITH_METAL
    vtm_metal_forget_all();
#endif
}

void vtm_backend_note_active(const vtm_backend *b) {
    // Имя — единственный источник правды: vtm_set_backend() не получает
    // отдельного режима, а benchmark/CLI меняют бэкенд на лету.
    const char *n = (b && b->name) ? b->name : "";
#if VTM_WITH_METAL
    if (strcmp(n, "metal") == 0)
        vtm_metal_set_mode(VTM_METAL_FULL);
    else if (strcmp(n, "hybrid") == 0)
        vtm_metal_set_mode(VTM_METAL_BATCH);
    else
        vtm_metal_set_mode(VTM_METAL_OFF);
#else
    (void)n;
#endif
#if VTM_WITH_CUDA
    // В каркасе у CUDA ядер нет; флаг всё равно держим честным, чтобы будущие
    // call-сайты не остались включёнными после смены бэкенда на scalar/simd.
    if (strcmp(n, "cuda") == 0)
        vtm_cuda_set_mode(VTM_CUDA_FULL);
    else
        vtm_cuda_set_mode(VTM_CUDA_OFF);
#endif
}

// --- публичные описатели бэкендов -----------------------------------------

const vtm_backend vtm_backend_scalar_lut = {
    .name = "scalar-lut243",
    .tmv = tmv_lut,
    .tmv_blocks = tmv_lut_blocks,
    .rmsnorm = rmsnorm_scalar,
    .silu = silu_scalar,
    .mul = mul_scalar,
    .add = add_scalar,
    .scal = scal_scalar,
    .softmax = softmax_scalar,
    .emb = emb_scalar,
    .copy = copy_scalar
};

const vtm_backend vtm_backend_scalar_direct = {
    .name = "scalar-direct",
    .tmv = tmv_direct,
    .tmv_blocks = tmv_direct_blocks,
    .rmsnorm = rmsnorm_scalar,
    .silu = silu_scalar,
    .mul = mul_scalar,
    .add = add_scalar,
    .scal = scal_scalar,
    .softmax = softmax_scalar,
    .emb = emb_scalar,
    .copy = copy_scalar
};
