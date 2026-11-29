// Исполнитель байткода VTM v0.1.
//
// Позиция. ROPE/KVW/ATTN/SM считают рабочую позицию как
//     pos = m->position + imm,
// где m->position задаёт хост (vtm_set_position), а imm — смещение из
// инструкции. Для одиночного вызова с position == 0 это ровно imm, как в
// спеке. Такая схема позволяет гонять один и тот же байткод по токенам:
// хост перед каждым vtm_run() ставит position, а компилятор пишет imm = 0.
//
// Соглашения по полям инструкции (подробно — src/vtm/README.md):
//   dst — приёмник, a/b/c — источники; imm — параметр операции.
//   MUL/ADD, несмотря на запись «c = a·b» в спеке, пишут в dst: буква c
//   там означает результат, а не поле инструкции.
// На macOS struct stat под _POSIX_C_SOURCE не отдаёт st_mtimespec, а ключу
// pread-кэша нужны наносекунды mtime: иначе переиспользованный inode (файл
// удалили и создали за ту же секунду) мог бы отдать чужие веса. Макрос —
// только для этого TU и только до первого системного заголовка.
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif

#include "vtm_internal.h"
#include "vtm_backend.h"
#include "trit.h"
#include "sha256.h"

#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if !defined(_WIN32)
#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

// --- диагностика -----------------------------------------------------------

static vtm_status fail(vtm_t *m, uint32_t idx, vtm_status st,
                       const char *fmt, ...) {
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    vtm_set_error(m, st, "инструкция %u (%s): %s", idx,
                  vtm_op_name(m->instr[idx].opcode), buf);
    return st;
}

static const vtm_tensor *need(vtm_t *m, uint32_t idx, uint32_t ins,
                              const char *role, vtm_status *st) {
    if (idx == VTM_NO_TENSOR) {
        *st = fail(m, ins, VTM_E_TENSOR, "поле %s не задано", role);
        return NULL;
    }
    if (idx >= m->n_tensors) {
        *st = fail(m, ins, VTM_E_TENSOR, "поле %s: индекс %u вне таблицы",
                   role, idx);
        return NULL;
    }
    *st = VTM_OK;
    return &m->tensors[idx];
}

static vtm_status req_f32(vtm_t *m, const vtm_tensor *t, uint32_t ins,
                          const char *role) {
    if (!t || t->kind < VTM_TENSOR_F32 || t->kind > VTM_TENSOR_BF16 || !t->f32)
        return fail(m, ins, VTM_E_TENSOR,
                    "%s: нужен fp32/fp16/bf16-тензор", role);
    return VTM_OK;
}

static vtm_status req_trit(vtm_t *m, const vtm_tensor *t, uint32_t ins,
                           const char *role) {
    if (!t || t->kind != VTM_TENSOR_TRIT || !t->words || !t->scales)
        return fail(m, ins, VTM_E_TENSOR, "%s: нужен тритный тензор", role);
    return VTM_OK;
}

// --- kind 5 (Q4), задача 0152 ----------------------------------------------
//
// Контракт — kind 5 (VTM_TENSOR_Q4), 4 бита, группы 32, масштаб fp32 на
// группу. Раскладка нибблов — GGML Q4_0 (см. vtm_backend.h), указатель на
// байты — t->words; fallback на t->f32 оставлен на случай, если загрузчик
// положит упакованные данные туда.
static const uint8_t *q4_bytes(const vtm_tensor *t) {
    if (t->words) return (const uint8_t *)t->words;
    return (const uint8_t *)t->f32;
}

static vtm_status req_q4(vtm_t *m, const vtm_tensor *t, uint32_t ins,
                         const char *role) {
    uint64_t groups;
    if (!t || t->kind != VTM_TENSOR_Q4 || !t->scales || !q4_bytes(t))
        return fail(m, ins, VTM_E_TENSOR,
                    "%s: нужен Q4-тензор (kind 5): байты и масштабы", role);
    // Q4_1 без минимумов — испорченный формат. Считать его симметрично
    // нельзя: логиты разойдутся молча (задача 0152).
    if (t->q4_is_asym && !t->q4_mins)
        return fail(m, ins, VTM_E_FORMAT,
                    "%s: Q4_1 без минимумов (q4_is_asym=1, q4_mins=NULL)",
                    role);
    if (t->scale_block != 32)
        return fail(m, ins, VTM_E_FORMAT,
                    "%s: Q4: блок масштаба %u, ожидали 32", role,
                    (unsigned)t->scale_block);
    groups = ((uint64_t)t->n_elements + 31u) / 32u;
    if ((uint64_t)t->n_scales < groups)
        return fail(m, ins, VTM_E_FORMAT,
                    "%s: Q4: масштабов %u, нужно %llu (групп по 32)", role,
                    (unsigned)t->n_scales, (unsigned long long)groups);
    return VTM_OK;
}

// --- Metal: отложенные GEMV декода (задача 0196, ADR 0021 §4) ---------------
//
// Синхронный командный буфер на каждый тензор стоил 0,15–0,25 мс при 181
// GEMV на токен (диагноз 0196). Здесь подряд идущие TMV/MM kind 4/6/7
// ставятся в очередь Metal-бэкенда: один MTLCommandBuffer на пачку, ожидание —
// только когда CPU реально читает результат (attn/RMSN/softmax/сэмплинг).
//
// Зависимости. Перед инструкцией, которая читает или пишет тензор из очереди
// (dst отложенного GEMV), очередь синхронизируется. Всё остальное считается
// на CPU, пока GPU работает (ping-pong: interp кодирует следующую сцену, GPU
// считает предыдущую). Активности отложенного GEMV копируются в staging при
// постановке, поэтому CPU-запись тензора после этого безопасна.
//
// Откат. Если командный буфер не завершился, Metal выключается, а все
// отложенные операции пересчитываются CPU-ядрами (vtm_q4k_tmv/vtm_q6k_tmv/
// vtm_i8_gemv) — прогон не падает и не врёт.
#if VTM_WITH_METAL
#define VTM_METAL_PEND 96

typedef struct {
    int kind;              // 0 — Q4_K, 1 — Q6_K, 2 — int8
    float *y;
    const void *w;
    const float *scales;
    const float *x;
    int rows, cols;
} metal_pend_op;

typedef struct {
    int active;
    int n;
    uint16_t dst[VTM_METAL_PEND];
    metal_pend_op ops[VTM_METAL_PEND];
} metal_defer_ctx;

static __thread metal_defer_ctx *g_md;

static void metal_defer_replay(void) {
    int i;
    for (i = 0; i < g_md->n; i++) {
        const metal_pend_op *o = &g_md->ops[i];
        if (o->kind == 0)
            (void)vtm_q4k_tmv(o->y, (const uint8_t *)o->w, o->x, o->rows,
                              o->cols);
        else if (o->kind == 1)
            (void)vtm_q6k_tmv(o->y, (const uint8_t *)o->w, o->x, o->rows,
                              o->cols);
        else
            (void)vtm_i8_gemv(o->y, (const int8_t *)o->w, o->scales, o->x,
                              o->rows, o->cols);
    }
    g_md->n = 0;
}

// Дождаться GPU и разнести результаты. -1 — Metal ошибся: выключаем его и
// пересчитываем очередь на CPU (откат на NEON/scalar).
static int metal_defer_sync(void) {
    int rc;

    if (!g_md) return 0;
    rc = vtm_metal_defer_wait();
    if (rc != 0) {
        vtm_metal_set_active(0);
        metal_defer_replay();
        return -1;
    }
    g_md->n = 0;
    return 0;
}

// 1 — инструкция читает/пишет тензор, который ещё не досчитан GPU.
static int metal_defer_conflicts(const vtm_instr *in) {
    int i;
    uint32_t k;

    if (!g_md || g_md->n == 0) return 0;
    for (i = 0; i < g_md->n; i++) {
        uint16_t d = g_md->dst[i];
        if (in->dst == d || in->a == d || in->b == d || in->c == d)
            return 1;
        // GDELTA читает банк c..c+5 (состояние, v, beta, g, z, norm_w).
        // Без этой проверки beta/g/z, только что поставленные в очередь
        // Metal, читались бы нулями: TMV ещё не дописан, а GDELTA уже на
        // CPU — на реальном Qwen3.5-4B это давало ровно нулевой выход (0243).
        if (in->opcode == VTM_OP_GDELTA && in->c != VTM_NO_TENSOR) {
            for (k = 1; k <= VTM_GDELTA_BANK_SIZE - 1u; k++) {
                if ((uint32_t)in->c + k == (uint32_t)d) return 1;
            }
        }
    }
    return 0;
}

// Поставить GEMV в очередь. 1 — поставлен, 0 — считать прежним путём.
static int metal_defer_try(int kind, float *y, const void *w,
                           const float *scales, const float *x, int rows,
                           int cols, uint16_t dst) {
    if (!g_md || !g_md->active) return 0;
    if (g_md->n >= VTM_METAL_PEND - 1) (void)metal_defer_sync();
    if (vtm_metal_defer_gemv(kind, y, w, scales, x, rows, cols) != 0) {
        // Ошибка Metal: доводим уже поставленное и идём CPU-путём.
        if (vtm_metal_defer_active()) (void)metal_defer_sync();
        return 0;
    }
    g_md->ops[g_md->n].kind = kind;
    g_md->ops[g_md->n].y = y;
    g_md->ops[g_md->n].w = w;
    g_md->ops[g_md->n].scales = scales;
    g_md->ops[g_md->n].x = x;
    g_md->ops[g_md->n].rows = rows;
    g_md->ops[g_md->n].cols = cols;
    g_md->dst[g_md->n] = dst;
    g_md->n++;
    return 1;
}

// --- фаза 3: граф токена (задача 0204, ADR 0021) ---------------------------
//
// Когда режим FULL и программа токена состоит только из поддержанных
// операций, весь токен кодируется в один MTLCommandBuffer: RMSNorm/RoPE/SiLU/
// MUL/ADD/KVW/attention — MSL-ядрами, матрицы — теми же GEMV. CPU между
// слоями не ждёт; единственная синхронизация — перед SAMP.
//
// Откат. Любая ошибка (нет zero-copy буфера, командный буфер не завершился)
// выбрасывает НЕзакоммиченный граф и перезапускает программу токена с нуля
// CPU-путём: KVW/KV-кэш идемпотентны, EMB перезаписывает x, сэмплинг ещё не
// исполнялся. Поэтому же преflight проверяет все инструкции ДО начала: если
// что-то не поддержано, токен идёт прежним путём (defer/CPU) без отката.
static __thread int g_graph_try;
static int g_graph_trace = -1;

// Определения ниже по файлу (нужны преflight'у и постановке операций).
static double meta_number(const vtm_t *m, const char *key, double fallback);
static uint32_t kv_window(vtm_t *m, uint32_t ctx);

static int tensor_ok(const vtm_t *m, uint32_t idx) {
    return m && idx != VTM_NO_TENSOR && idx < m->n_tensors;
}

// Поддержана ли инструкция графом. Формы проверяются здесь же — ошибки формы
// остаются за обычным путём (там свой текст).
static int metal_graph_eligible(vtm_t *m) {
    uint32_t i;
    int has_matrix = 0;

    if (!m || m->trace_cb != NULL) return 0;
    if (!vtm_metal_gemv_active()) return 0;
    // Граф имеет смысл только если в программе есть матрицы kind 4/6/7:
    // иначе не будим Metal (компиляция MSL стоит сотни миллисекунд, а
    // тритовые/плотные модели и так считаются CPU-ядрами).
    for (i = 0; i < m->n_instr; i++) {
        const vtm_instr *in = &m->instr[i];
        const vtm_tensor *w;

        if (in->opcode != VTM_OP_TMV && in->opcode != VTM_OP_MM) continue;
        if (!tensor_ok(m, in->a)) { has_matrix = -1; break; }
        w = &m->tensors[in->a];
        if (w->kind == VTM_TENSOR_Q4K || w->kind == VTM_TENSOR_Q6K
            || w->kind == VTM_TENSOR_INT8)
            has_matrix = 1;
    }
    if (has_matrix != 1) return 0;
    if (!vtm_metal_graph_available()) return 0;
    for (i = 0; i < m->n_instr; i++) {
        const vtm_instr *in = &m->instr[i];

        switch (in->opcode) {
        case VTM_OP_EMB:
            // Только в самом начале: дальше граф уже мог читать x.
            if (i != 0) return 0;
            break;
        case VTM_OP_TMV: {
            const vtm_tensor *w;
            if (!tensor_ok(m, in->a) || !tensor_ok(m, in->b)
                || !tensor_ok(m, in->dst))
                return 0;
            if ((in->flags & VTM_FLAG_TMV_TRANSPOSED) != 0) return 0;
            w = &m->tensors[in->a];
            if (w->ndim != 2) return 0;
            if (w->kind == VTM_TENSOR_Q4K || w->kind == VTM_TENSOR_Q6K) {
                if (!w->qblocks || w->dims[1] % 256u != 0) return 0;
            } else if (w->kind == VTM_TENSOR_INT8) {
                if (!w->i8 || !w->scales) return 0;
            } else {
                return 0;
            }
            if (m->tensors[in->b].n_elements != w->dims[1]
                || m->tensors[in->dst].n_elements != w->dims[0])
                return 0;
            break;
        }
        case VTM_OP_MM: {
            const vtm_tensor *a;
            if (!tensor_ok(m, in->a) || !tensor_ok(m, in->b)
                || !tensor_ok(m, in->dst))
                return 0;
            a = &m->tensors[in->a];
            if (a->ndim != 2 || m->tensors[in->b].ndim != 2
                || m->tensors[in->dst].ndim != 2)
                return 0;
            if (m->tensors[in->b].dims[1] != 1u
                || m->tensors[in->dst].dims[1] != 1u)
                return 0;
            if (a->kind == VTM_TENSOR_Q4K || a->kind == VTM_TENSOR_Q6K) {
                if (!a->qblocks || a->dims[1] % 256u != 0) return 0;
            } else if (a->kind == VTM_TENSOR_INT8) {
                if (!a->i8 || !a->scales) return 0;
            } else {
                return 0;
            }
            if (m->tensors[in->b].n_elements != a->dims[1]
                || m->tensors[in->dst].n_elements != a->dims[0])
                return 0;
            break;
        }
        case VTM_OP_RMSN: {
            if (!tensor_ok(m, in->a) || !tensor_ok(m, in->b)
                || !tensor_ok(m, in->dst))
                return 0;
            if (m->tensors[in->a].n_elements == 0
                || m->tensors[in->a].n_elements
                   != m->tensors[in->b].n_elements)
                return 0;
            break;
        }
        case VTM_OP_RMSH: {
            const vtm_tensor *x;
            uint32_t dim;
            if (!tensor_ok(m, in->a) || !tensor_ok(m, in->b)
                || !tensor_ok(m, in->dst))
                return 0;
            x = &m->tensors[in->a];
            if (x->ndim < 1) return 0;
            dim = x->dims[x->ndim - 1];
            if (dim == 0 || m->tensors[in->b].n_elements != dim) return 0;
            break;
        }
        case VTM_OP_ROPE: {
            const vtm_tensor *x;
            int heads = (int)in->b;
            uint32_t hd;
            if (!tensor_ok(m, in->a) || !tensor_ok(m, in->dst)) return 0;
            x = &m->tensors[in->a];
            if (heads <= 0 || x->n_elements % (uint32_t)heads != 0) return 0;
            hd = x->n_elements / (uint32_t)heads;
            if (hd < 2u || (hd & 1u) || hd > 256u) return 0;
            if (m->tensors[in->dst].n_elements != x->n_elements) return 0;
            // Частичное RoPE (0243) Metal-ядра не знают — CPU-путь.
            if (in->flags & VTM_FLAG_ROPE_PARTIAL) return 0;
            break;
        }
        case VTM_OP_CPY:
            if (!tensor_ok(m, in->a) || !tensor_ok(m, in->dst)) return 0;
            if (m->tensors[in->a].n_elements
                != m->tensors[in->dst].n_elements)
                return 0;
            break;
        case VTM_OP_SILU:
            if (!tensor_ok(m, in->a) || !tensor_ok(m, in->dst)) return 0;
            if (m->tensors[in->a].n_elements
                != m->tensors[in->dst].n_elements)
                return 0;
            break;
        case VTM_OP_MUL:
        case VTM_OP_ADD:
        case VTM_OP_KVW:
        case VTM_OP_ATTN:
            if (!tensor_ok(m, in->a) || !tensor_ok(m, in->b)
                || !tensor_ok(m, in->c) || !tensor_ok(m, in->dst))
                return 0;
            if (in->opcode == VTM_OP_ATTN) {
                const vtm_tensor *q = &m->tensors[in->a];
                const vtm_tensor *k = &m->tensors[in->b];
                const vtm_tensor *v = &m->tensors[in->c];
                const vtm_tensor *o = &m->tensors[in->dst];
                int n_heads, head_dim, kv_dim, n_kv_heads;
                if (q->ndim != 3 || o->ndim != 3 || k->ndim != 2
                    || v->ndim != 2)
                    return 0;
                if (!(in->flags & VTM_FLAG_CAUSAL)) return 0; // q_len>1/странное
                n_heads = (int)q->dims[0];
                head_dim = (int)q->dims[2];
                kv_dim = (int)k->dims[1];
                if (q->dims[1] != 1u || n_heads <= 0) return 0;
                if (head_dim <= 0 || head_dim > 256) return 0;
                if (k->dims[0] != v->dims[0] || kv_dim != (int)v->dims[1])
                    return 0;
                if (kv_dim % head_dim != 0) return 0;
                n_kv_heads = kv_dim / head_dim;
                if (n_kv_heads <= 0 || n_heads % n_kv_heads != 0) return 0;
            } else if (in->opcode == VTM_OP_KVW) {
                const vtm_tensor *kc = &m->tensors[in->dst];
                if (kc->ndim != 2) return 0;
                if (m->tensors[in->b].ndim != 2) return 0;
                if (m->tensors[in->a].n_elements != kc->dims[1]
                    || m->tensors[in->c].n_elements != kc->dims[1])
                    return 0;
            } else {
                if (m->tensors[in->a].n_elements
                        != m->tensors[in->b].n_elements
                    || m->tensors[in->a].n_elements
                        != m->tensors[in->dst].n_elements)
                    return 0;
            }
            break;
        case VTM_OP_SAMP:
        case VTM_OP_HALT:
            break;
        default:
            return 0;
        }
    }
    return 1;
}

// Поставить инструкцию в граф. 1 — поставлена, 0 — оставить CPU (EMB),
// -1 — граф не может (вызывающий выбрасывает его и пересчитывает токен).
static int metal_graph_op(vtm_t *m, const vtm_instr *in, int *handled) {
    const vtm_tensor *t;
    int rc = 0;

    *handled = 1;
    switch (in->opcode) {
    case VTM_OP_EMB:
        *handled = 0;   // дешёвая распаковка строки — на CPU, граф ещё пуст
        return 0;
    case VTM_OP_TMV: {
        const vtm_tensor *w = &m->tensors[in->a];
        const vtm_tensor *x = &m->tensors[in->b];
        const vtm_tensor *y = &m->tensors[in->dst];
        int kind = w->kind == VTM_TENSOR_Q4K ? 0
                 : (w->kind == VTM_TENSOR_Q6K ? 1 : 2);
        rc = vtm_metal_graph_gemv(kind, y->f32,
                                  kind == 2 ? (const void *)w->i8
                                            : (const void *)w->qblocks,
                                  kind == 2 ? w->scales : NULL, x->f32,
                                  (int)w->dims[0], (int)w->dims[1]);
        return rc == 0 ? 0 : -1;
    }
    case VTM_OP_MM: {
        const vtm_tensor *w = &m->tensors[in->a];
        const vtm_tensor *x = &m->tensors[in->b];
        const vtm_tensor *y = &m->tensors[in->dst];
        int kind = w->kind == VTM_TENSOR_Q4K ? 0
                 : (w->kind == VTM_TENSOR_Q6K ? 1 : 2);
        rc = vtm_metal_graph_gemv(kind, y->f32,
                                  kind == 2 ? (const void *)w->i8
                                            : (const void *)w->qblocks,
                                  kind == 2 ? w->scales : NULL, x->f32,
                                  (int)w->dims[0], (int)w->dims[1]);
        return rc == 0 ? 0 : -1;
    }
    case VTM_OP_RMSN: {
        const vtm_tensor *x = &m->tensors[in->a];
        const vtm_tensor *w = &m->tensors[in->b];
        const vtm_tensor *y = &m->tensors[in->dst];
        float eps = (float)meta_number(m, "rms_norm_eps",
                                       (double)in->imm / 1000.0);
        rc = vtm_metal_graph_norm(y->f32, x->f32, w->f32,
                                  (int)x->n_elements, 1, eps);
        return rc == 0 ? 0 : -1;
    }
    case VTM_OP_RMSH: {
        const vtm_tensor *x = &m->tensors[in->a];
        const vtm_tensor *w = &m->tensors[in->b];
        const vtm_tensor *y = &m->tensors[in->dst];
        uint32_t dim = x->dims[x->ndim - 1];
        float eps = (float)meta_number(m, "rms_norm_eps",
                                       (double)in->imm / 1000.0);
        rc = vtm_metal_graph_norm(y->f32, x->f32, w->f32, (int)dim,
                                  (int)(x->n_elements / dim), eps);
        return rc == 0 ? 0 : -1;
    }
    case VTM_OP_ROPE: {
        const vtm_tensor *x = &m->tensors[in->a];
        const vtm_tensor *y = &m->tensors[in->dst];
        int heads = (int)in->b;
        int hd = (int)(x->n_elements / (uint32_t)heads);
        int pos = m->position + in->imm;
        int interleaved = ((in->flags & VTM_FLAG_ROPE_INTERLEAVED) != 0)
            || (vtm_meta_rope_layout(m) == VTM_ROPE_LAYOUT_INTERLEAVED);
        double theta = vtm_meta_rope_theta(m);
        if (!(theta > 0.0) || !isfinite(theta)) theta = VTM_DEFAULT_ROPE_THETA;
        rc = vtm_metal_graph_rope(y->f32, x->f32, heads, hd, interleaved, pos,
                                  theta);
        return rc == 0 ? 0 : -1;
    }
    case VTM_OP_SILU: {
        const vtm_tensor *x = &m->tensors[in->a];
        const vtm_tensor *y = &m->tensors[in->dst];
        rc = vtm_metal_graph_silu(y->f32, x->f32, (int)x->n_elements);
        return rc == 0 ? 0 : -1;
    }
    case VTM_OP_CPY: {
        const vtm_tensor *x = &m->tensors[in->a];
        const vtm_tensor *y = &m->tensors[in->dst];
        rc = vtm_metal_graph_copy(y->f32, x->f32, (int)x->n_elements);
        return rc == 0 ? 0 : -1;
    }
    case VTM_OP_MUL:
    case VTM_OP_ADD: {
        const vtm_tensor *a = &m->tensors[in->a];
        const vtm_tensor *b = &m->tensors[in->b];
        const vtm_tensor *y = &m->tensors[in->dst];
        int n = (int)a->n_elements;
        rc = in->opcode == VTM_OP_MUL
               ? vtm_metal_graph_mul(y->f32, a->f32, b->f32, n)
               : vtm_metal_graph_add(y->f32, a->f32, b->f32, n);
        return rc == 0 ? 0 : -1;
    }
    case VTM_OP_KVW: {
        const vtm_tensor *kc = &m->tensors[in->dst];
        const vtm_tensor *k = &m->tensors[in->a];
        const vtm_tensor *vc = &m->tensors[in->b];
        const vtm_tensor *v = &m->tensors[in->c];
        uint32_t ctx = kc->dims[0], kv_dim = kc->dims[1];
        uint32_t win = kv_window(m, ctx);
        long long pos = (long long)m->position + (long long)in->imm;
        if (pos < 0 || pos > (long long)INT_MAX) return -1;
        if (m->cache_valid
            && ((long long)pos < (long long)m->cache_len
                || (unsigned long long)pos >= (unsigned long long)win))
            m->cache_valid = 0;
        rc = vtm_metal_graph_kvw(kc->f32, k->f32, vc->f32, v->f32,
                                 (int)kv_dim,
                                 (int)(pos % (long long)win));
        return rc == 0 ? 0 : -1;
    }
    case VTM_OP_ATTN: {
        const vtm_tensor *q = &m->tensors[in->a];
        const vtm_tensor *kc = &m->tensors[in->b];
        const vtm_tensor *vc = &m->tensors[in->c];
        const vtm_tensor *o = &m->tensors[in->dst];
        int n_heads = (int)q->dims[0];
        int head_dim = (int)q->dims[2];
        int kv_dim = (int)kc->dims[1];
        int n_kv_heads = kv_dim / head_dim;
        uint32_t ctx = kc->dims[0];
        int win = (int)kv_window(m, ctx);
        long long qs = (long long)m->position + (long long)in->imm;
        int hi, lo, n_keys, slot0;

        if (qs < 0 || qs > (long long)INT_MAX) return -1;
        hi = (int)(qs);   // q_len == 1: key_count - 1
        lo = hi - win + 1;
        if (lo < 0) lo = 0;
        n_keys = hi - lo + 1;
        if (n_keys > win) { lo = hi - win + 1; n_keys = win; }
        slot0 = lo % win;
        (void)t;
        rc = vtm_metal_graph_attn(o->f32, q->f32, kc->f32, vc->f32, n_heads,
                                  n_kv_heads, head_dim, kv_dim, win, n_keys,
                                  slot0);
        return rc == 0 ? 0 : -1;
    }
    case VTM_OP_SAMP:
    case VTM_OP_HALT:
        *handled = 0;
        return 0;
    default:
        return -1;
    }
}
#endif // VTM_WITH_METAL

// --- kind 6/7 (Q4_K/Q6_K), задача 0165 -------------------------------------
//
// Контракт — ADR 0018: блоки GGML как есть (144/210 байт на 256 значений),
// fp32-копии нет; указатель — t->qblocks, число блоков — t->n_qblocks.
// Масштабы и min живут внутри блока, поэтому отдельных массивов нет.
static const uint8_t *qk_blocks(const vtm_tensor *t) {
    return t->qblocks;
}

static vtm_status req_q4k(vtm_t *m, const vtm_tensor *t, uint32_t ins,
                          const char *role) {
    uint64_t blocks;
    if (!t || (t->kind != VTM_TENSOR_Q4K && t->kind != VTM_TENSOR_Q6K)
        || !qk_blocks(t))
        return fail(m, ins, VTM_E_TENSOR,
                    "%s: нужен Q4_K/Q6_K-тензор (kind 6/7): блоки GGML", role);
    blocks = ((uint64_t)t->n_elements + VTM_Q4K_BLOCK_VALUES - 1u)
           / VTM_Q4K_BLOCK_VALUES;
    if ((uint64_t)t->n_qblocks != blocks)
        return fail(m, ins, VTM_E_FORMAT,
                    "%s: %s: блоков %u, нужно %llu (по %u значений)", role,
                    t->kind == VTM_TENSOR_Q4K ? "Q4_K" : "Q6_K",
                    (unsigned)t->n_qblocks, (unsigned long long)blocks,
                    (unsigned)VTM_Q4K_BLOCK_VALUES);
    if (t->scale_block != VTM_Q4K_BLOCK_VALUES)
        return fail(m, ins, VTM_E_FORMAT,
                    "%s: Q4_K: блок масштаба %u, ожидали %u", role,
                    (unsigned)t->scale_block,
                    (unsigned)VTM_Q4K_BLOCK_VALUES);
    return VTM_OK;
}

static int qk_tmv_kernel(const vtm_tensor *w, const float *x, int rows,
                         int cols, float *y, uint16_t dst) {
#if VTM_WITH_METAL
    // Декод: GEMV kind 6/7 — в общий командный буфер (задача 0196).
    if (metal_defer_try(w->kind == VTM_TENSOR_Q4K ? 0 : 1, y,
                        qk_blocks(w), NULL, x, rows, cols, dst))
        return 0;
#else
    (void)dst;
#endif
    if (w->kind == VTM_TENSOR_Q4K)
        return vtm_q4k_tmv(y, qk_blocks(w), x, rows, cols);
    return vtm_q6k_tmv(y, qk_blocks(w), x, rows, cols);
}

// --- kind 4 (int8), упакованная таблица словаря, задача 0170 ---------------
//
// Таблица словаря (tied lm_head) остаётся int8: байты q — в отображении
// файла, fp32-масштабы по блоку 128 — в арене. EMB разворачивает одну строку,
// MM/TMV идут GEMV по упакованной таблице (vtm_i8_*). VTM_I8_EMB=0 отдаёт
// сюда fp32-тензор (kind 1) — тогда работают прежние пути.
static vtm_status req_i8(vtm_t *m, const vtm_tensor *t, uint32_t ins,
                         const char *role) {
    uint64_t blocks;

    if (!t || t->kind != VTM_TENSOR_INT8 || !t->scales || !t->i8)
        return fail(m, ins, VTM_E_TENSOR,
                    "%s: нужен int8-тензор (kind 4): байты и масштабы", role);
    if (t->scale_block != VTM_SCALE_BLOCK_128)
        return fail(m, ins, VTM_E_FORMAT,
                    "%s: int8: блок масштаба %u, ожидали %u", role,
                    (unsigned)t->scale_block,
                    (unsigned)VTM_SCALE_BLOCK_128);
    blocks = ((uint64_t)t->n_elements + VTM_SCALE_BLOCK_128 - 1u)
           / VTM_SCALE_BLOCK_128;
    if ((uint64_t)t->n_scales != blocks)
        return fail(m, ins, VTM_E_FORMAT,
                    "%s: int8: масштабов %u, нужно %llu (по %u значений)",
                    role, (unsigned)t->n_scales, (unsigned long long)blocks,
                    (unsigned)VTM_SCALE_BLOCK_128);
    return VTM_OK;
}

static vtm_status same_count(vtm_t *m, const vtm_tensor *x, const vtm_tensor *y,
                             uint32_t ins, const char *role) {
    if (x->n_elements != y->n_elements)
        return fail(m, ins, VTM_E_SHAPE,
                    "%s: элементов %u, ожидали %u",
                    role, y->n_elements, x->n_elements);
    return VTM_OK;
}

// --- LUT243: чтение тритов без делений на 3 --------------------------------
//
// Слово pack20 — 20 тритов; оно делится на 4 группы по 5 тритов, каждая
// группа — число 0..242 (база 3). Таблица даёт сразу пять тритов группы.
// Те же 243 записи, что в backend_scalar.c, но там она static и наружу не
// отдаётся, а EMB/MM живут здесь: держим свою копию (1,2 КБ) и инициализируем
// лениво при первом тритовом EMB/MM.
static int8_t g_lut243[243][5];
static int g_lut243_ready;

static void lut243_init(void) {
    unsigned v;
    int k;
    if (g_lut243_ready) return;
    for (v = 0; v < 243u; v++) {
        unsigned x = v;
        for (k = 0; k < 5; k++) {
            unsigned d = x % 3u;  // 0 -> -1, 1 -> 0, 2 -> +1
            g_lut243[v][k] = (int8_t)(d == 2u ? 1 : (d == 0u ? -1 : 0));
            x /= 3u;
        }
    }
    g_lut243_ready = 1;
}

// Трит номер index из потока слов тритового тензора.
static int trit_at(const vtm_tensor *t, size_t index) {
    size_t local = index % (size_t)VTM_TRITS_PER_WORD;
    uint32_t word = t->words[index / (size_t)VTM_TRITS_PER_WORD];
    unsigned group = (unsigned)(local / 5u);
    unsigned g;
    for (g = 0; g < group; g++) word /= 243u;
    return (int)g_lut243[word % 243u][local % 5u];
}

// w = trit * scale блока. 0 — успех, -1 — индекс или масштаб вне тензора.
static int trit_weight_at(const vtm_tensor *t, size_t index, float *out) {
    size_t scale_index;
    if (!t->words || !t->scales || t->scale_block == 0) return -1;
    if (index >= (size_t)t->n_elements) return -1;
    scale_index = index / (size_t)t->scale_block;
    if (scale_index >= (size_t)t->n_scales) return -1;
    *out = (float)trit_at(t, index) * t->scales[scale_index];
    return 0;
}

// --- плотность: плотный GEMV (n == 1) считает бэкенд, задача 0159 --------
//
// Раньше один столбец (tied lm_head: A = emb.w [vocab, hidden], B = [hidden,1];
// на 3B Q4 это 311М MAC и ~треть времени декода) считался здесь, intrinsics
// NEON жили в этом файле — слой был нарушен. Теперь ядро (NEON/AVX2, с
// переносимым откатом в backend_scalar.c) — vtm_simd_gemv_f32() в
// vtm_backend.h: interp.c про ISA не знает.
//
// simd_mm_enabled() — прежнее условие подключения SIMD-ядер: бэкенд `simd` и
// доступный SIMD. На скалярном бэкенде ниже остаётся прежний double-цикл,
// побитовый прогону по токену.
static int simd_mm_enabled(const vtm_t *m) {
    const char *n = (m && m->backend) ? m->backend->name : NULL;
    // metal (0192) отдаёт на GPU только GEMV kind 4/6/7, а плотные MM/TMV
    // считает теми же NEON-ядрами, что simd: иначе на metal-бэкенде плотный
    // lm_head падал бы в скалярный double-цикл.
    return n && (strncmp(n, "simd", 4) == 0 || strcmp(n, "metal") == 0)
        && vtm_simd_available();
}


// --- TMV -------------------------------------------------------------------

static vtm_status op_tmv(vtm_t *m, uint32_t ins, const vtm_instr *in) {
    vtm_status st;
    const vtm_tensor *w = need(m, in->a, ins, "a (W)", &st);
    const vtm_tensor *x;
    const vtm_tensor *y;
    int rows, cols, r, t;
    int (*fn)(float *, const uint8_t *, const float *, const float *, int, int);
    int (*fn_blocks)(float *, const uint8_t *, const float *, const float *,
                     int, int, int);
    int rc;

    if (!w) return st;
    x = need(m, in->b, ins, "b (x)", &st);
    if (!x) return st;
    y = need(m, in->dst, ins, "dst (y)", &st);
    if (!y) return st;
    if ((st = req_f32(m, x, ins, "b (x)")) != VTM_OK) return st;
    if ((st = req_f32(m, y, ins, "dst (y)")) != VTM_OK) return st;
    if (w->ndim != 2)
        return fail(m, ins, VTM_E_SHAPE, "W: нужна матрица [rows, cols]");
    if (x == y)
        return fail(m, ins, VTM_E_SHAPE,
                    "dst и x — один тензор; TMV не умеет in-place");

    // Q4 (kind 5): веса остаются упакованными. Ни арены, ни fp32-копии —
    // ядро читает строку по 16 байт на 32 значения, деквантизует в scratch
    // и сразу умножает (задача 0152).
    if (w->kind == VTM_TENSOR_Q4) {
        if ((in->flags & VTM_FLAG_TMV_TRANSPOSED) != 0)
            return fail(m, ins, VTM_E_UNSUPPORTED,
                        "TMV: Q4 с VTM_FLAG_TMV_TRANSPOSED не поддержан");
        if ((st = req_q4(m, w, ins, "a (W)")) != VTM_OK) return st;
        rows = (int)w->dims[0];
        cols = (int)w->dims[1];
        if (x->n_elements != (uint32_t)cols)
            return fail(m, ins, VTM_E_SHAPE,
                        "x: элементов %u, у W cols=%d", x->n_elements, cols);
        if (y->n_elements != (uint32_t)rows)
            return fail(m, ins, VTM_E_SHAPE,
                        "y: элементов %u, у W rows=%d", y->n_elements, rows);
        if (vtm_q4_tmv(y->f32, q4_bytes(w), w->scales,
                       w->q4_is_asym ? w->q4_mins : NULL, x->f32, rows, cols,
                       w->q4_is_asym ? 1 : 0) != 0)
            return fail(m, ins, VTM_E_TENSOR, "ядро Q4 TMV вернуло ошибку");
        return VTM_OK;
    }

    // Q4_K/Q6_K (kind 6/7): блоки GGML читаются на лету, fp32-копии нет.
    if (w->kind == VTM_TENSOR_Q4K || w->kind == VTM_TENSOR_Q6K) {
        if ((in->flags & VTM_FLAG_TMV_TRANSPOSED) != 0)
            return fail(m, ins, VTM_E_UNSUPPORTED,
                        "TMV: Q4_K/Q6_K с VTM_FLAG_TMV_TRANSPOSED не поддержан");
        if ((st = req_q4k(m, w, ins, "a (W)")) != VTM_OK) return st;
        rows = (int)w->dims[0];
        cols = (int)w->dims[1];
        if (x->n_elements != (uint32_t)cols)
            return fail(m, ins, VTM_E_SHAPE,
                        "x: элементов %u, у W cols=%d", x->n_elements, cols);
        if (y->n_elements != (uint32_t)rows)
            return fail(m, ins, VTM_E_SHAPE,
                        "y: элементов %u, у W rows=%d", y->n_elements, rows);
        if (qk_tmv_kernel(w, x->f32, rows, cols, y->f32, in->dst) != 0)
            return fail(m, ins, VTM_E_TENSOR,
                        "ядро Q4_K/Q6_K TMV вернуло ошибку");
        return VTM_OK;
    }

    // int8 (kind 4, задача 0170): таблица упакована, GEMV по ней — как у
    // Q4_K/Q6_K, только деквантизация на лету (веса q·sc, блок 128).
    // Транспонирование не поддержано так же, как у kind 5/6/7: tied lm_head
    // читает таблицу в её «выходной» ориентации [vocab, hidden].
    if (w->kind == VTM_TENSOR_INT8) {
        if ((in->flags & VTM_FLAG_TMV_TRANSPOSED) != 0)
            return fail(m, ins, VTM_E_UNSUPPORTED,
                        "TMV: int8 (kind 4) с VTM_FLAG_TMV_TRANSPOSED "
                        "не поддержан");
        if ((st = req_i8(m, w, ins, "a (W)")) != VTM_OK) return st;
        rows = (int)w->dims[0];
        cols = (int)w->dims[1];
        if (x->n_elements != (uint32_t)cols)
            return fail(m, ins, VTM_E_SHAPE,
                        "x: элементов %u, у W cols=%d", x->n_elements, cols);
        if (y->n_elements != (uint32_t)rows)
            return fail(m, ins, VTM_E_SHAPE,
                        "y: элементов %u, у W rows=%d", y->n_elements, rows);
        if (vtm_i8_gemv(y->f32, w->i8, w->scales, x->f32, rows, cols) != 0)
            return fail(m, ins, VTM_E_TENSOR,
                        "ядро int8 TMV вернуло ошибку");
        return VTM_OK;
    }

    // Плотный TMV: y = W·x. Нужен для нетернарных весов (эмбеддинги,
    // lm_head при tied_embeddings), которым в тритной матрице места нет.
    // VTM_FLAG_TMV_TRANSPOSED читает a как [cols, rows] и считает Wᵀ·x —
    // так tied lm_head может ссылаться на таблицу эмбеддингов в её
    // «выходной» ориентации.
    if (w->kind != VTM_TENSOR_TRIT) {
        int transposed = (in->flags & VTM_FLAG_TMV_TRANSPOSED) != 0;
        if (w->kind < VTM_TENSOR_F32 || w->kind > VTM_TENSOR_BF16 || !w->f32)
            return fail(m, ins, VTM_E_TENSOR,
                        "a (W): нужен тритный или fp32/fp16/bf16-тензор");
        rows = transposed ? (int)w->dims[1] : (int)w->dims[0];
        cols = transposed ? (int)w->dims[0] : (int)w->dims[1];
        if (x->n_elements != (uint32_t)cols)
            return fail(m, ins, VTM_E_SHAPE,
                        "x: элементов %u, у W cols=%d", x->n_elements, cols);
        if (y->n_elements != (uint32_t)rows)
            return fail(m, ins, VTM_E_SHAPE,
                        "y: элементов %u, у W rows=%d", y->n_elements, rows);

        // SIMD-бэкенд: одно-столбцовый GEMV (vtm_simd_gemv_f32, backend_neon.c/
        // backend_avx2.c). Точность — не побитовая, ≤2e-6 на logits 3B Q4; на
        // скалярном бэкенде ниже остаётся прежний double-цикл.
        if (simd_mm_enabled(m) &&
            vtm_simd_gemv_f32(y->f32, w->f32, x->f32, rows, cols,
                              transposed) == 0)
            return VTM_OK;

        for (r = 0; r < rows; r++) {
            double sum = 0.0;
            for (t = 0; t < cols; t++) {
                double wv = transposed
                          ? (double)w->f32[(size_t)t * (size_t)rows + (size_t)r]
                          : (double)w->f32[(size_t)r * (size_t)cols + (size_t)t];
                sum += wv * (double)x->f32[t];
            }
            y->f32[r] = (float)sum;
        }
        return VTM_OK;
    }

    if ((st = req_trit(m, w, ins, "a (W)")) != VTM_OK) return st;
    rows = (int)w->dims[0];
    cols = (int)w->dims[1];
    if (x->n_elements != (uint32_t)cols)
        return fail(m, ins, VTM_E_SHAPE,
                    "x: элементов %u, у W cols=%d", x->n_elements, cols);
    if (y->n_elements != (uint32_t)rows)
        return fail(m, ins, VTM_E_SHAPE,
                    "y: элементов %u, у W rows=%d", y->n_elements, rows);

    if (w->scale_block != VTM_SCALE_BLOCK_128 &&
        w->scale_block != VTM_SCALE_BLOCK_160)
        return fail(m, ins, VTM_E_FORMAT,
                    "TMV: неизвестный блок масштаба %u", w->scale_block);
    fn_blocks = m->backend ? m->backend->tmv_blocks : NULL;
    fn = m->backend ? m->backend->tmv : NULL;
    if (fn_blocks) {
        rc = fn_blocks(y->f32, (const uint8_t *)w->words, w->scales, x->f32,
                       rows, cols, (int)w->scale_block);
    } else if (fn && w->scale_block == VTM_SCALE_BLOCK_160) {
        rc = fn(y->f32, (const uint8_t *)w->words, w->scales, x->f32,
                rows, cols);
    } else {
        // Кастомный бэкенд без tmv_blocks умеет только 160; для 128 берём
        // скалярный LUT, иначе результат молча разойдётся.
        fn_blocks = vtm_backend_scalar_lut.tmv_blocks;
        rc = fn_blocks(y->f32, (const uint8_t *)w->words, w->scales, x->f32,
                       rows, cols, (int)w->scale_block);
    }
    if (rc != 0)
        return fail(m, ins, VTM_E_TENSOR, "ядро TMV вернуло ошибку");
    return VTM_OK;
}

// --- MM --------------------------------------------------------------------
//
// Y = A·B. A может быть тритовой матрицей (tied lm_head: A = emb.w,
// B = [hidden, 1]): триты расквантовываются при чтении (LUT243), копии
// матрицы в fp32 не делаем — у словаря Qwen это 233 М элементов.
// SIMD-ядра MM подключаются, только если выбран SIMD-бэкенд и он доступен:
// результат тот же (порядок сложения иной, расхождение ~1e-7), но в 6–15 раз быстрее.
// Для n == 1 (tied lm_head) зовём vtm_simd_gemv_f32(): у vtm_simd_mm_f32 на
// одном столбце векторизации нет (см. vtm_backend.h).
static vtm_status op_mm(vtm_t *m, uint32_t ins, const vtm_instr *in) {
    vtm_status st;
    const vtm_tensor *a = need(m, in->a, ins, "a (A)", &st);
    const vtm_tensor *b;
    const vtm_tensor *y;
    int mm, kk, nn, r, c, t;
    int a_trit, a_q4, a_qk, a_i8;

    if (!a) return st;
    b = need(m, in->b, ins, "b (B)", &st);
    if (!b) return st;
    y = need(m, in->dst, ins, "dst (Y)", &st);
    if (!y) return st;
    a_trit = a->kind == VTM_TENSOR_TRIT;
    a_q4 = a->kind == VTM_TENSOR_Q4;
    a_qk = a->kind == VTM_TENSOR_Q4K || a->kind == VTM_TENSOR_Q6K;
    a_i8 = a->kind == VTM_TENSOR_INT8;
    if (a_q4) {
        if ((st = req_q4(m, a, ins, "a (A)")) != VTM_OK) return st;
    } else if (a_qk) {
        if ((st = req_q4k(m, a, ins, "a (A)")) != VTM_OK) return st;
    } else if (a_i8) {
        if ((st = req_i8(m, a, ins, "a (A)")) != VTM_OK) return st;
    } else if (a_trit) {
        if (!a->words || !a->scales)
            return fail(m, ins, VTM_E_TENSOR,
                        "a (A): тритовая матрица без слов/масштабов");
        if (a->scale_block != VTM_SCALE_BLOCK_128 &&
            a->scale_block != VTM_SCALE_BLOCK_160)
            return fail(m, ins, VTM_E_FORMAT,
                        "MM: неизвестный блок масштаба %u", a->scale_block);
    } else if ((st = req_f32(m, a, ins, "a (A)")) != VTM_OK) {
        return st;
    }
    if ((st = req_f32(m, b, ins, "b (B)")) != VTM_OK) return st;
    if ((st = req_f32(m, y, ins, "dst (Y)")) != VTM_OK) return st;
    if (a->ndim != 2 || b->ndim != 2 || y->ndim != 2)
        return fail(m, ins, VTM_E_SHAPE, "MM: нужны матрицы 2D");
    mm = (int)a->dims[0];
    kk = (int)a->dims[1];
    nn = (int)b->dims[1];
    if (b->dims[0] != (uint32_t)kk)
        return fail(m, ins, VTM_E_SHAPE,
                    "MM: A=[%d,%d], B=[%u,%u]", mm, kk,
                    (unsigned)b->dims[0], (unsigned)b->dims[1]);
    if (y->dims[0] != (uint32_t)mm || y->dims[1] != (uint32_t)nn)
        return fail(m, ins, VTM_E_SHAPE,
                    "MM: Y=[%u,%u], ожидали [%d,%d]",
                    (unsigned)y->dims[0], (unsigned)y->dims[1], mm, nn);
    if (y == a || y == b)
        return fail(m, ins, VTM_E_SHAPE, "MM: dst совпадает с входом");

    if (a_i8) {
        // kind 4 (0170): tied lm_head по упакованной int8-таблице. n == 1 —
        // типовой случай: GEMV-ядро (int8-dot на NEON, иначе f32 по блокам).
        // Общий n — эталон в double, строки таблицы по-прежнему не
        // разворачиваются в fp32-копию матрицы.
        int rc;
#if VTM_WITH_METAL
        // Декод: int8 lm_head — тот же общий командный буфер (0196).
        if (nn == 1
            && metal_defer_try(2, y->f32, a->i8, a->scales, b->f32, mm, kk,
                               in->dst))
            return VTM_OK;
#endif
        rc = (nn == 1)
               ? vtm_i8_gemv(y->f32, a->i8, a->scales, b->f32, mm, kk)
               : vtm_i8_mm(y->f32, a->i8, a->scales, b->f32, mm, kk, nn);
        if (rc != 0)
            return fail(m, ins, VTM_E_TENSOR, "ядро int8 MM вернуло ошибку");
        return VTM_OK;
    }

    if (a_q4) {
        // Q4 A (kind 5): не разворачиваем матрицу в fp32 — ядро деквантизует
        // строку кусками и сразу считает. n == 1 (tied lm_head) — типовой
        // случай; общий n тоже поддержан (дороже по распаковке).
        if (vtm_q4_mm(y->f32, q4_bytes(a), a->scales,
                      a->q4_is_asym ? a->q4_mins : NULL, b->f32, mm, kk, nn,
                      a->q4_is_asym ? 1 : 0) != 0)
            return fail(m, ins, VTM_E_TENSOR, "ядро Q4 MM вернуло ошибку");
        return VTM_OK;
    }
    if (a_qk) {
        // kind 6/7: та же ленивая деквантизация блоков, fp32-копии нет.
        int rc = a->kind == VTM_TENSOR_Q4K
               ? vtm_q4k_mm(y->f32, qk_blocks(a), b->f32, mm, kk, nn)
               : vtm_q6k_mm(y->f32, qk_blocks(a), b->f32, mm, kk, nn);
        if (rc != 0)
            return fail(m, ins, VTM_E_TENSOR,
                        "ядро Q4_K/Q6_K MM вернуло ошибку");
        return VTM_OK;
    }

    if (a_trit) {
        if (simd_mm_enabled(m) &&
            vtm_simd_mm_trit(y->f32, (const uint8_t *)a->words, a->scales,
                             b->f32, mm, kk, nn, (int)a->scale_block) == 0)
            return VTM_OK;
        lut243_init();
        for (r = 0; r < mm; r++) {
            for (c = 0; c < nn; c++) {
                double sum = 0.0;
                for (t = 0; t < kk; t++) {
                    size_t index = (size_t)r * (size_t)kk + (size_t)t;
                    float wv;
                    if (trit_weight_at(a, index, &wv) != 0)
                        return fail(m, ins, VTM_E_BOUNDS,
                                    "MM: элемент %zu матрицы A вне "
                                    "таблицы/масштабов", index);
                    sum += (double)wv
                         * (double)b->f32[(size_t)t * (size_t)nn + (size_t)c];
                }
                y->f32[(size_t)r * (size_t)nn + (size_t)c] = (float)sum;
            }
        }
        return VTM_OK;
    }

    if (simd_mm_enabled(m)) {
        if (nn == 1) {
            // tied lm_head: один столбец — отдельное GEMV-ядро (0159).
            if (vtm_simd_gemv_f32(y->f32, a->f32, b->f32, mm, kk, 0) == 0)
                return VTM_OK;
        } else if (vtm_simd_mm_f32(y->f32, a->f32, b->f32, mm, kk, nn) == 0) {
            return VTM_OK;
        }
    }

    for (r = 0; r < mm; r++) {
        for (c = 0; c < nn; c++) {
            double sum = 0.0;
            for (t = 0; t < kk; t++) {
                sum += (double)a->f32[(size_t)r * (size_t)kk + (size_t)t]
                     * (double)b->f32[(size_t)t * (size_t)nn + (size_t)c];
            }
            y->f32[(size_t)r * (size_t)nn + (size_t)c] = (float)sum;
        }
    }
    return VTM_OK;
}

// --- RMSN ------------------------------------------------------------------

// Число из меты контейнера. Метa — плоский JSON, ключи наших настроек уникальны,
// достаточно первого вхождения. Нужно, чтобы eps нормализации доходил точно:
// imm инструкции хранит eps/1000, и Qwen-овский 1e-6 так округляется в ноль.
static double meta_number(const vtm_t *m, const char *key, double fallback) {
    const char *json = vtm_meta_json(m);
    const char *hit;
    char needle[64];
    size_t klen = strlen(key);

    if (!json || klen + 3u >= sizeof needle) return fallback;
    needle[0] = '"';
    memcpy(needle + 1, key, klen);
    needle[klen + 1u] = '"';
    needle[klen + 2u] = '\0';
    hit = strstr(json, needle);
    if (!hit) return fallback;
    hit += klen + 2u;
    while (*hit == ' ' || *hit == '\t' || *hit == '\n' || *hit == '\r') hit++;
    if (*hit != ':') return fallback;
    hit++;
    while (*hit == ' ' || *hit == '\t' || *hit == '\n' || *hit == '\r') hit++;
    {
        char *end = NULL;
        double value = strtod(hit, &end);
        if (end == hit) return fallback;
        return value;
    }
}

static vtm_status op_rmsn(vtm_t *m, uint32_t ins, const vtm_instr *in) {
    vtm_status st;
    const vtm_tensor *x = need(m, in->a, ins, "a (x)", &st);
    const vtm_tensor *w;
    const vtm_tensor *y;
    int n;
    float eps;
    int (*fn)(float *, const float *, const float *, int, float);

    if (!x) return st;
    w = need(m, in->b, ins, "b (w)", &st);
    if (!w) return st;
    y = need(m, in->dst, ins, "dst (y)", &st);
    if (!y) return st;
    if ((st = req_f32(m, x, ins, "a (x)")) != VTM_OK) return st;
    if ((st = req_f32(m, w, ins, "b (w)")) != VTM_OK) return st;
    if ((st = req_f32(m, y, ins, "dst (y)")) != VTM_OK) return st;
    if ((st = same_count(m, x, w, ins, "b (w)")) != VTM_OK) return st;
    if ((st = same_count(m, x, y, ins, "dst (y)")) != VTM_OK) return st;
    if (in->imm < 0)
        return fail(m, ins, VTM_E_ARG, "RMSN: eps не может быть отрицательным");
    n = (int)x->n_elements;
    // Приоритет у меты: компилятор кладёт туда точный eps (1e-6). imm/1000 —
    // совместимость со старыми контейнерами, где 1e-6 округлялось в 0.
    eps = (float)meta_number(m, "rms_norm_eps", (double)in->imm / 1000.0);
    fn = m->backend && m->backend->rmsnorm ? m->backend->rmsnorm
                                           : vtm_backend_scalar_lut.rmsnorm;
    if (!fn) return fail(m, ins, VTM_E_UNSUPPORTED, "нет ядра RMSN");
    if (fn(y->f32, x->f32, w->f32, n, eps) != 0)
        return fail(m, ins, VTM_E_TENSOR, "ядро RMSN вернуло ошибку");
    return VTM_OK;
}

// --- RMSH: RMSN по последней оси (QK-norm Qwen3), задача 0172 ---------------
//
// Qwen3 (и dense, и MoE) нормирует каждую голову Q/K отдельно: для головы h
// и вектора длины head_dim
//     y[i] = x[i] / sqrt(mean(x²) + eps) · w[i],
// где w задан на head_dim и повторяется по головам. RMSN этого не умеет: он
// нормирует весь тензор (n = произведение dims) — на 32 головах это дало бы
// один общий масштаб вместо 32 и логиты, не имеющие отношения к модели.
// Поэтому отдельный опкод, а не «RMSN с другой формой».
//
// Арифметика — та же, что у backend_scalar rmsnorm: сумма квадратов в double,
// деление в double, округление в float на выходе. eps берётся из меты
// (rms_norm_eps приоритетнее imm/1000), как у RMSN.
static vtm_status op_rmsh(vtm_t *m, uint32_t ins, const vtm_instr *in) {
    vtm_status st;
    const vtm_tensor *x = need(m, in->a, ins, "a (x)", &st);
    const vtm_tensor *w;
    const vtm_tensor *y;
    uint32_t dim, rows, r, i;
    float eps;

    if (!x) return st;
    w = need(m, in->b, ins, "b (w)", &st);
    if (!w) return st;
    y = need(m, in->dst, ins, "dst (y)", &st);
    if (!y) return st;
    if ((st = req_f32(m, x, ins, "a (x)")) != VTM_OK) return st;
    if ((st = req_f32(m, w, ins, "b (w)")) != VTM_OK) return st;
    if ((st = req_f32(m, y, ins, "dst (y)")) != VTM_OK) return st;
    if ((st = same_count(m, x, y, ins, "dst (y)")) != VTM_OK) return st;
    if (in->imm < 0)
        return fail(m, ins, VTM_E_ARG, "RMSH: eps не может быть отрицательным");
    if (x->ndim < 1 || x->dims[x->ndim - 1] == 0)
        return fail(m, ins, VTM_E_SHAPE, "RMSH: последняя ось пустая");
    dim = x->dims[x->ndim - 1];
    if (w->n_elements != dim)
        return fail(m, ins, VTM_E_SHAPE,
                    "RMSH: w длиной %u, а последняя ось %u", w->n_elements,
                    dim);
    rows = x->n_elements / dim;
    eps = (float)meta_number(m, "rms_norm_eps", (double)in->imm / 1000.0);
    for (r = 0; r < rows; r++) {
        const float *xr = x->f32 + (size_t)r * dim;
        float *yr = y->f32 + (size_t)r * dim;
        double sum = 0.0, mean, rms;
        for (i = 0; i < dim; i++) sum += (double)xr[i] * (double)xr[i];
        mean = sum / (double)dim;
        rms = sqrt(mean + (double)eps);
        if (rms == 0.0) {
            memset(yr, 0, (size_t)dim * sizeof(float));
            continue;
        }
        for (i = 0; i < dim; i++)
            yr[i] = (float)((double)xr[i] / rms * (double)w->f32[i]);
    }
    return VTM_OK;
}

// --- MOE: разреженный MoE-слой (задача 0172) -------------------------------
//
// Одна инструкция = полный MoE-блок Qwen3: роутер, softmax, top-k, эксперты,
// взвешенная сумма. Так сделано не ради «меньше опкодов», а потому что
// эксперты выбираются на лету: граф из TMV их не выражает (TMV берёт матрицу
// по индексу из инструкции, а индекс зависит от данных).
//
// Раскладка (ABI, см. vtm.h и docs/moe.md):
//   dst — выход (hidden, fp32), прибавляется к текущему значению;
//   a   — роутер [n_experts, hidden] (fp32);
//   b   — вход x (hidden, fp32);
//   c   — банк gate; c+1 — банк up; c+2 — банк down;
//   imm — top_k (1..n_experts); flags & VTM_MOE_FLAG_NO_RENORM — не
//         нормировать веса выбранных экспертов.
//   Банк — kind 6/7, dims [n_experts, rows, cols]: у gate/up rows=inter,
//   cols=hidden, у down rows=hidden, cols=inter.
//
// Разреженная загрузка. Банки лежат блоками GGML в mmap-отображении
// контейнера; op_moe трогает только выбранные эксперты. Перед счётом по всем
// выбранным выдаётся madvise(MADV_WILLNEED) на их диапазоны — ядро читает
// 8×3 диапазона параллельно, пока считается первый (образец — упреждающая
// подкачка 0161). VTM_MOE_MADVISE=0 отключает.
//
// Кэш экспертов (LRU, pread). Файл модели 18,55 ГБ не влезает в 16 ГиБ RAM, и
// каждое касание выбранного эксперта через mmap — это page fault на каждые
// 16 КБ: 355 984 отказа и 10 с sys на 4 токена (замер 0174). Здесь эксперты
// читаются явным pread целым куском (эксперт 0,84-1,29 МБ) в свою память:
// отображение не трогается, отказов на экспертах нет. Дескриптор для pread
// помечен F_NOCACHE, чтобы прочитанное не оседало в page cache и не вытесняло
// attention/lm_head (те 0,84 ГБ как раз помещаются в RAM и после первого
// токена читаются из памяти).
//
// Бюджет — VTM_MOE_CACHE_MB, по умолчанию 3072 МиБ; 0 выключает кэш, и
// работает прежний mmap-путь с madvise. LRU по (файл, банк, эксперт), слоты
// выровнены на 4 КБ и переиспользуются: после прогрева на токен не приходится
// ни одного malloc. Ключ включает st_dev/st_ino/mtime файла, а не адрес
// отображения: две машины одного файла делят кэш, а переиспользованный адрес
// mmap не может отдать чужие веса.
//
// --- потоки (prefetch) ------------------------------------------------------
// I/O экспертов — единственная часть MOE, которая уже умеет ждать: pread на
// локальном SSD отдаёт ~0,8 ГБ/с одним потоком и ~2,5 ГБ/с четырьмя (замер
// 0177 на этом же контейнере). Поэтому чтение вынесено в отдельные потоки:
// главный считает эксперта k, а воркеры читают k+1..top_k. Без pthread
// (VTM_NO_THREADS/_WIN32) остаётся прежний последовательный путь — поведение
// и результат те же, только медленнее.
#if !defined(_WIN32) && !defined(VTM_NO_THREADS)
#define VTM_MOE_HAVE_PTHREAD 1
#include <pthread.h>
#else
#define VTM_MOE_HAVE_PTHREAD 0
#endif

// Замок кэша — отдельный статический объект, а не поле в moe_cache: кэш
// обнуляется memset'ом (moe_cache_drop), и мьютекс внутри структуры после
// этого оказался бы неинициализированным. Статический инициализатор
// PTHREAD_MUTEX_INITIALIZER этого не боится.
#if VTM_MOE_HAVE_PTHREAD
static pthread_mutex_t g_moe_cache_mu = PTHREAD_MUTEX_INITIALIZER;
#define MOE_CACHE_LOCK() pthread_mutex_lock(&g_moe_cache_mu)
#define MOE_CACHE_UNLOCK() pthread_mutex_unlock(&g_moe_cache_mu)
#else
#define MOE_CACHE_LOCK() ((void)0)
#define MOE_CACHE_UNLOCK() ((void)0)
#endif

#define VTM_MOE_MAX_EXPERTS 65535
#define VTM_MOE_TRACE_DEFAULT 0
// 1792 МиБ — оптимум на 16 ГиБ под давлением памяти (0175: 3072 вызывал
// компрессию, 1792 проходит ниже порога). Задача 0177 фиксирует это умолчание.
#define VTM_MOE_CACHE_DEFAULT_MB 1792
#define VTM_MOE_SLOT_ALIGN 4096u
#define VTM_MOE_HASH_BUCKETS 4096u
#define VTM_MOE_MAX_CLASSES 16
// Сколько освобождённых слотов держать на размерный класс. Больше не нужно:
// при смене рабочего набора (модель перестала просить down) буферы другого
// класса должны освободиться, иначе кэш занимает заметно больше бюджета.
#define VTM_MOE_FREE_KEEP 64
// Потолок очереди prefetch. За одну инструкцию MOE туда кладётся 3·top_k
// заданий (24 при top-8); батчевый MOE (0179) ставит 3 задания на каждого
// уникального эксперта пачки, то есть до 3·n_experts (384 при 128) — отсюда
// 512, иначе moe_pf_push ждал бы опустошения очереди посреди слоя.
#define VTM_MOE_PF_MAX 512
#define VTM_MOE_PF_THREADS_MAX 8

typedef struct moe_cache_entry {
    struct moe_cache_entry *lru_prev, *lru_next; // LRU (только в кэше)
    struct moe_cache_entry *hash_next;           // цепочка бакета
    struct moe_cache_entry *free_next;           // список свободных слотов
    uint64_t dev, ino, mtime;  // файл — часть ключа
    uint64_t bank_off;         // смещение банка в файле
    uint32_t expert;
    uint32_t bucket;
    uint32_t cls;              // размерный класс (индекс в cls[])
    uint32_t pin;              // >0 — главный поток считает по этим байтам
    size_t   nbytes;           // полезных байт
    size_t   cap;              // выровненная ёмкость слота
    uint8_t *data;
} moe_cache_entry;

typedef struct {
    size_t cap;
    moe_cache_entry *free;
    size_t nfree;
} moe_size_class;

typedef struct {
    moe_cache_entry *head, *tail;              // head — самый свежий
    moe_cache_entry *hash[VTM_MOE_HASH_BUCKETS];
    moe_size_class cls[VTM_MOE_MAX_CLASSES];
    int n_classes;
    size_t bytes, cap;
    int ready;
    int disabled;
} moe_cache;

// Откуда берутся эксперты в текущем прогоне. Один fstat на инструкцию MOE,
// а не на эксперта: 48 слоёв × 8 экспертов × 3 банка — это 1152 fstat'а на
// токен, если проверять файл в каждом обращении.
typedef struct {
    int use;
    int fd;
    uint64_t dev, ino, mtime;
    size_t file_size;
} moe_source;

static moe_cache g_moe_cache;
static uint64_t g_moe_hits, g_moe_misses, g_moe_advised;
static uint64_t g_moe_pread_bytes, g_moe_pread_calls, g_moe_alloc_count;
static uint64_t g_moe_evicted, g_moe_fallbacks;
// Диагностика VTM_MOE_TRACE: сколько времени ушло в pread и сколько в ядра.
// Без этих двух чисел нельзя отличить «кэш читает быстро, но редко попадает»
// от «ядро считает медленно»: раньше время MOE в --trace-summary было чёрным
// ящиком. Счётчики на процесс, как и остальные счётчики MOE.
static uint64_t g_moe_pread_ns, g_moe_compute_ns, g_moe_fetch_ns;
// Счётчики prefetch: заданий поставлено, ожиданий «дочитай этот ключ»,
// из них успешных (эксперт был нужен главному потоку и уже читался).
static uint64_t g_moe_pf_jobs, g_moe_pf_waits, g_moe_pf_useful;

static uint64_t moe_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
static int g_moe_cache_registered;
static int g_moe_atexit;

// --- prefetch-очередь -------------------------------------------------------
// Задание — «прочитать ключ (банк, эксперт) в кэш». Состояния: 0 свободно,
// 1 ждёт воркера, 2 читается, 3 готово, 4 ошибка. Пока задание в очереди,
// главный поток на этом ключе не читает сам, а ждёт (moe_pf_wait): иначе
// получилось бы два pread одного эксперта.
typedef struct {
    uint64_t bank_off;
    size_t   nbytes;
    uint32_t expert;
    uint32_t state;
} moe_pf_job;

typedef struct {
    moe_pf_job jobs[VTM_MOE_PF_MAX];
    int n_jobs, next;      // очередь: jobs[next..n_jobs) ещё не взяты
    int outstanding;       // сколько заданий не завершено
    moe_source src;        // дескриптор и ключ файла на время очереди
    int ready, stop, n_io;
#if VTM_MOE_HAVE_PTHREAD
    pthread_t tid[VTM_MOE_PF_THREADS_MAX];
#else
    int tid[VTM_MOE_PF_THREADS_MAX];
#endif
} moe_prefetch;

static moe_prefetch g_moe_pf;

static void moe_cache_entry_free(moe_cache_entry *e) {
    free(e->data);
    free(e);
}

static void moe_pf_stop(void);

static void moe_cache_drop(void) {
    moe_cache_entry *e = g_moe_cache.head;
    int i;

    // Сначала останавливаем воркеров: они пишут в слоты, которые здесь
    // освобождаются. Только после join можно трогать список.
    moe_pf_stop();
    MOE_CACHE_LOCK();
    e = g_moe_cache.head;
    while (e) {
        moe_cache_entry *next = e->lru_next;
        moe_cache_entry_free(e);
        e = next;
    }
    for (i = 0; i < g_moe_cache.n_classes; i++) {
        e = g_moe_cache.cls[i].free;
        while (e) {
            moe_cache_entry *next = e->free_next;
            moe_cache_entry_free(e);
            e = next;
        }
    }
    MOE_CACHE_UNLOCK();
    memset(&g_moe_cache, 0, sizeof g_moe_cache);
}

static void moe_cache_init(void) {
    const char *env;
    long mb = VTM_MOE_CACHE_DEFAULT_MB;
    uint64_t bytes;

    if (g_moe_cache_registered) return;
    g_moe_cache_registered = 1;
    memset(&g_moe_cache, 0, sizeof g_moe_cache);
    env = getenv("VTM_MOE_CACHE_MB");
    if (env && *env) {
        char *end = NULL;
        long value = strtol(env, &end, 10);
        // Мусор в env — не повод выключать кэш молча: остаёмся на дефолте.
        if (end != env && end && *end == '\0') mb = value;
    }
    if (mb <= 0) return;
    bytes = (uint64_t)mb << 20;
    if (bytes > (uint64_t)SIZE_MAX) bytes = (uint64_t)SIZE_MAX;
    g_moe_cache.cap = (size_t)bytes;
    g_moe_cache.ready = 1;
    if (!g_moe_atexit) {
        atexit(moe_cache_drop);
        g_moe_atexit = 1;
    }
}

void vtm_internal_moe_cache_reset(void) {
    moe_cache_drop();
    g_moe_cache_registered = 0;
    g_moe_hits = g_moe_misses = g_moe_advised = 0;
    g_moe_pread_bytes = g_moe_pread_calls = g_moe_alloc_count = 0;
    g_moe_evicted = g_moe_fallbacks = 0;
    g_moe_pread_ns = g_moe_compute_ns = g_moe_fetch_ns = 0;
    g_moe_pf_jobs = g_moe_pf_waits = g_moe_pf_useful = 0;
}

void vtm_internal_moe_cache_stats(uint64_t *hits, uint64_t *misses,
                                  size_t *bytes, uint64_t *allocs) {
    if (hits) *hits = g_moe_hits;
    if (misses) *misses = g_moe_misses;
    if (bytes) *bytes = g_moe_cache.bytes;
    if (allocs) *allocs = g_moe_alloc_count;
}

void vtm_internal_moe_prefetch_stats(uint64_t *jobs, uint64_t *waits,
                                     uint64_t *useful, int *threads) {
    if (jobs) *jobs = g_moe_pf_jobs;
    if (waits) *waits = g_moe_pf_waits;
    if (useful) *useful = g_moe_pf_useful;
    if (threads) *threads = g_moe_pf.ready ? g_moe_pf.n_io : 0;
}

static size_t moe_align_up(size_t value, size_t align) {
    return (value + align - 1u) & ~(align - 1u);
}

static uint32_t moe_hash_bucket(uint64_t dev, uint64_t ino, uint64_t mtime,
                                uint64_t bank_off, uint32_t expert,
                                size_t nbytes) {
    uint64_t h = bank_off * 0x9E3779B97F4A7C15ull;
    h ^= (uint64_t)expert * 0xC2B2AE3D27D4EB4Full;
    h ^= dev * 0xBF58476D1CE4E5B9ull;
    h ^= ino * 0x94D049BB133111EBull;
    h ^= mtime * 0xD6E8FEB86659FD93ull;
    h ^= (uint64_t)nbytes;
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDull;
    h ^= h >> 29;
    return (uint32_t)h & (VTM_MOE_HASH_BUCKETS - 1u);
}

static int moe_class_for(size_t cap) {
    int i;
    for (i = 0; i < g_moe_cache.n_classes; i++)
        if (g_moe_cache.cls[i].cap == cap) return i;
    if (g_moe_cache.n_classes >= VTM_MOE_MAX_CLASSES) return -1;
    g_moe_cache.cls[g_moe_cache.n_classes].cap = cap;
    return g_moe_cache.n_classes++;
}

static void moe_lru_unlink(moe_cache_entry *e) {
    if (e->lru_prev) e->lru_prev->lru_next = e->lru_next;
    else g_moe_cache.head = e->lru_next;
    if (e->lru_next) e->lru_next->lru_prev = e->lru_prev;
    else g_moe_cache.tail = e->lru_prev;
    e->lru_prev = e->lru_next = NULL;
}

static void moe_lru_push(moe_cache_entry *e) {
    e->lru_next = g_moe_cache.head;
    e->lru_prev = NULL;
    if (g_moe_cache.head) g_moe_cache.head->lru_prev = e;
    g_moe_cache.head = e;
    if (!g_moe_cache.tail) g_moe_cache.tail = e;
}

static void moe_hash_add(moe_cache_entry *e) {
    e->bucket = moe_hash_bucket(e->dev, e->ino, e->mtime, e->bank_off,
                                e->expert, e->nbytes);
    e->hash_next = g_moe_cache.hash[e->bucket];
    g_moe_cache.hash[e->bucket] = e;
}

static void moe_hash_remove(moe_cache_entry *e) {
    moe_cache_entry **slot = &g_moe_cache.hash[e->bucket];
    while (*slot) {
        if (*slot == e) {
            *slot = e->hash_next;
            e->hash_next = NULL;
            return;
        }
        slot = &(*slot)->hash_next;
    }
}

// Вернуть слот в свой размерный класс или освободить, если их уже достаточно.
static void moe_cache_dispose(moe_cache_entry *e) {
    moe_size_class *c = &g_moe_cache.cls[e->cls];
    if (c->nfree < VTM_MOE_FREE_KEEP) {
        e->free_next = c->free;
        c->free = e;
        c->nfree++;
    } else {
        moe_cache_entry_free(e);
    }
}

// Вытеснить самый старый незакреплённый слот. Закреплённые (pin>0) — это те,
// по чьим байтам прямо сейчас считается эксперт; их освобождать нельзя, иначе
// ядро прочитает освобождённую память. Возврат 0 — вытеснять нечего.
static int moe_cache_evict_one(void) {
    moe_cache_entry *e = g_moe_cache.tail;
    while (e && e->pin) e = e->lru_prev;
    if (!e) return 0;
    moe_lru_unlink(e);
    moe_hash_remove(e);
    g_moe_cache.bytes -= e->cap;
    g_moe_evicted++;
    moe_cache_dispose(e);
    return 1;
}

static moe_cache_entry *moe_cache_claim(size_t nbytes) {
    size_t cap = moe_align_up(nbytes, VTM_MOE_SLOT_ALIGN);
    moe_size_class *c;
    moe_cache_entry *e;
    int ci;

    if (cap < nbytes) return NULL; // переполнение выравнивания
    ci = moe_class_for(cap);
    if (ci < 0) return NULL;
    while (g_moe_cache.bytes + cap > g_moe_cache.cap) {
        if (!moe_cache_evict_one()) break;
    }
    if (g_moe_cache.bytes + cap > g_moe_cache.cap) return NULL;
    c = &g_moe_cache.cls[ci];
    e = c->free;
    if (e) {
        c->free = e->free_next;
        c->nfree--;
        e->free_next = NULL;
        e->pin = 0;
    } else {
        e = (moe_cache_entry *)calloc(1u, sizeof *e);
        if (!e) return NULL;
        if (posix_memalign((void **)&e->data, VTM_MOE_SLOT_ALIGN, cap) != 0) {
            free(e);
            return NULL;
        }
        g_moe_alloc_count++;
    }
    e->cls = (uint32_t)ci;
    e->nbytes = nbytes;
    e->cap = cap;
    g_moe_cache.bytes += cap;
    return e;
}

static void moe_cache_release(moe_cache_entry *e) {
    g_moe_cache.bytes -= e->cap;
    moe_cache_dispose(e);
}

// Поиск без счётчиков и без LRU-обновления: вызывающий сам решает, попадание
// это или промах (промах может стать попаданием после ожидания prefetch).
// Требует MOE_CACHE_LOCK.
static moe_cache_entry *moe_cache_lookup_locked(const moe_source *src,
                                                uint64_t bank_off,
                                                uint32_t expert, size_t nbytes) {
    uint32_t bucket = moe_hash_bucket(src->dev, src->ino, src->mtime, bank_off,
                                      expert, nbytes);
    moe_cache_entry *e;

    for (e = g_moe_cache.hash[bucket]; e; e = e->hash_next) {
        if (e->dev != src->dev || e->ino != src->ino ||
            e->mtime != src->mtime || e->bank_off != bank_off ||
            e->expert != expert || e->nbytes != nbytes)
            continue;
        return e;
    }
    return NULL;
}

static int moe_pread_full(int fd, uint8_t *dst, size_t n, off_t off) {
    while (n > 0) {
        ssize_t got = pread(fd, dst, n, off);
        if (got < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (got == 0) return -1; // файл короче, чем обещал fstat
        dst += (size_t)got;
        off += (off_t)got;
        n -= (size_t)got;
    }
    return 0;
}

// Прочитать ключ в кэш, если его там нет. Один pread на матрицу эксперта.
// Слот захватывается под замком, сам pread идёт без замка (иначе воркеры
// ждали бы друг друга), вставка в хеш/LRU — снова под замком. Слот, ещё не
// вставленный в LRU, вытеснить нельзя: moe_cache_evict_one ходит по списку.
// Возврат 0 — кэш выключен, нет слота или чтение не удалось.
static int moe_cache_load(const moe_source *src, uint64_t bank_off,
                          uint32_t expert, size_t nbytes) {
    moe_cache_entry *e;
    uint64_t off, t0;
    int rc;

    if (!g_moe_cache.ready || g_moe_cache.disabled || !src->use ||
        nbytes == 0)
        return 0;
    off = bank_off + (uint64_t)expert * (uint64_t)nbytes;
    MOE_CACHE_LOCK();
    e = moe_cache_lookup_locked(src, bank_off, expert, nbytes);
    if (e) {
        moe_lru_unlink(e);
        moe_lru_push(e);
        MOE_CACHE_UNLOCK();
        return 1;
    }
    if (off > (uint64_t)src->file_size ||
        (uint64_t)nbytes > (uint64_t)src->file_size - off) {
        g_moe_fallbacks++;
        MOE_CACHE_UNLOCK();
        return 0;
    }
    e = moe_cache_claim(nbytes);
    MOE_CACHE_UNLOCK();
    if (!e) return 0;

    t0 = moe_now_ns();
    rc = moe_pread_full(src->fd, e->data, nbytes, (off_t)off);
    MOE_CACHE_LOCK();
    g_moe_pread_ns += moe_now_ns() - t0;
    if (rc != 0) {
        g_moe_fallbacks++;
        moe_cache_release(e);
        MOE_CACHE_UNLOCK();
        return 0;
    }
    e->dev = src->dev;
    e->ino = src->ino;
    e->mtime = src->mtime;
    e->bank_off = bank_off;
    e->expert = expert;
    e->nbytes = nbytes;
    moe_hash_add(e);
    moe_lru_push(e);
    g_moe_pread_bytes += (uint64_t)nbytes;
    g_moe_pread_calls++;
    MOE_CACHE_UNLOCK();
    return 1;
}

// --- prefetch: очередь заданий и воркеры ------------------------------------
//
// Зачем потоки. pread 860-КиБ эксперта одним потоком даёт ~0,8 ГБ/с, четырьмя
// — ~2,5 ГБ/с (замер iobench по этому же контейнеру, 0177). Внутри одного
// слоя выбранные эксперты известны все сразу после роутера, поэтому чтение
// остальных можно вести параллельно со счётом текущего. Главный поток
// «требует» ключ: если он уже в кэше — попадание, если его читает воркер —
// ждём именно этот ключ, иначе читаем сами.
#define VTM_MOE_IO_THREADS_DEFAULT 6

// Читается один раз на жизнь кэша (moe_pf_start), а не кэшируется в static:
// тесты сбрасывают кэш и меняют env между прогонами одной модели.
static int moe_io_threads_cfg(void) {
    const char *env = getenv("VTM_MOE_IO_THREADS");
    long n = VTM_MOE_IO_THREADS_DEFAULT;

    if (env && *env) {
        char *end = NULL;
        long v = strtol(env, &end, 10);
        if (end != env && end && *end == '\0') n = v;
    }
    if (n < 0) n = 0;
    if (n > VTM_MOE_PF_THREADS_MAX) n = VTM_MOE_PF_THREADS_MAX;
    return (int)n;
}

#if VTM_MOE_HAVE_PTHREAD
static pthread_mutex_t g_moe_pf_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_moe_pf_work_cv = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_moe_pf_done_cv = PTHREAD_COND_INITIALIZER;

static void *moe_pf_worker(void *arg) {
    (void)arg;
    for (;;) {
        moe_pf_job job;
        moe_source src;
        int idx, ok;

        pthread_mutex_lock(&g_moe_pf_mu);
        while (!g_moe_pf.stop && g_moe_pf.next >= g_moe_pf.n_jobs)
            pthread_cond_wait(&g_moe_pf_work_cv, &g_moe_pf_mu);
        if (g_moe_pf.stop) {
            pthread_mutex_unlock(&g_moe_pf_mu);
            break;
        }
        idx = g_moe_pf.next++;
        g_moe_pf.jobs[idx].state = 2; // читается
        job = g_moe_pf.jobs[idx];
        src = g_moe_pf.src;
        pthread_mutex_unlock(&g_moe_pf_mu);

        ok = moe_cache_load(&src, job.bank_off, job.expert, job.nbytes);

        pthread_mutex_lock(&g_moe_pf_mu);
        g_moe_pf.jobs[idx].state = ok ? 3u : 4u;
        if (g_moe_pf.outstanding > 0) g_moe_pf.outstanding--;
        if (g_moe_pf.outstanding == 0)
            pthread_cond_broadcast(&g_moe_pf_done_cv);
        pthread_mutex_unlock(&g_moe_pf_mu);
    }
    return NULL;
}
#endif

static void moe_pf_stop(void) {
#if VTM_MOE_HAVE_PTHREAD
    int i;
    if (!g_moe_pf.ready) return;
    pthread_mutex_lock(&g_moe_pf_mu);
    g_moe_pf.stop = 1;
    g_moe_pf.n_jobs = g_moe_pf.next = 0;
    g_moe_pf.outstanding = 0;
    pthread_cond_broadcast(&g_moe_pf_work_cv);
    pthread_cond_broadcast(&g_moe_pf_done_cv);
    pthread_mutex_unlock(&g_moe_pf_mu);
    for (i = 0; i < g_moe_pf.n_io; i++)
        pthread_join(g_moe_pf.tid[i], NULL);
    g_moe_pf.n_io = 0;
    g_moe_pf.ready = 0;
#else
    g_moe_pf.ready = 0;
    g_moe_pf.n_jobs = g_moe_pf.next = g_moe_pf.outstanding = 0;
#endif
}

static void moe_pf_start(void) {
    int n, i;
    if (g_moe_pf.ready) return;
    memset(&g_moe_pf, 0, sizeof g_moe_pf);
    g_moe_pf.ready = 1;
    n = VTM_MOE_HAVE_PTHREAD ? moe_io_threads_cfg() : 0;
    g_moe_pf.n_io = 0;
#if VTM_MOE_HAVE_PTHREAD
    for (i = 0; i < n; i++) {
        if (pthread_create(&g_moe_pf.tid[i], NULL, moe_pf_worker, NULL) != 0)
            break;
        g_moe_pf.n_io++;
    }
#else
    (void)i;
    (void)n;
#endif
}

// Поставить в очередь чтение ключа. Ключи, которые уже стоят в очереди,
// пропускаются: два pread одного эксперта не нужны. Если очередь переполнена
// (не бывает при 48 заданиях на слой и потолке 256), ждём её опустошения.
static void moe_pf_push(uint64_t bank_off, uint32_t expert, size_t nbytes) {
    int i;
    if (!g_moe_pf.ready || g_moe_pf.n_io <= 0) return;
#if VTM_MOE_HAVE_PTHREAD
    pthread_mutex_lock(&g_moe_pf_mu);
    for (i = g_moe_pf.next; i < g_moe_pf.n_jobs; i++) {
        if (g_moe_pf.jobs[i].bank_off == bank_off &&
            g_moe_pf.jobs[i].expert == expert &&
            g_moe_pf.jobs[i].nbytes == nbytes) {
            pthread_mutex_unlock(&g_moe_pf_mu);
            return;
        }
    }
    if (g_moe_pf.n_jobs >= VTM_MOE_PF_MAX) {
        while (g_moe_pf.outstanding > 0)
            pthread_cond_wait(&g_moe_pf_done_cv, &g_moe_pf_mu);
        g_moe_pf.n_jobs = g_moe_pf.next = 0;
    }
    i = g_moe_pf.n_jobs++;
    g_moe_pf.jobs[i].bank_off = bank_off;
    g_moe_pf.jobs[i].expert = expert;
    g_moe_pf.jobs[i].nbytes = nbytes;
    g_moe_pf.jobs[i].state = 1; // ждёт
    g_moe_pf.outstanding++;
    g_moe_pf_jobs++;
    pthread_cond_signal(&g_moe_pf_work_cv);
    pthread_mutex_unlock(&g_moe_pf_mu);
#else
    (void)i;
    (void)bank_off;
    (void)expert;
    (void)nbytes;
#endif
}

// Ждать, пока воркер дочитает именно этот ключ. Возврат 1 — задание было и
// завершилось успешно (ключ теперь в кэше), 0 — задания не было или ошибка.
static int moe_pf_wait(uint64_t bank_off, uint32_t expert, size_t nbytes) {
    int i, found = 0;
    uint32_t state = 0;
    if (!g_moe_pf.ready || g_moe_pf.n_io <= 0) return 0;
#if VTM_MOE_HAVE_PTHREAD
    pthread_mutex_lock(&g_moe_pf_mu);
    // Ищем во всей очереди: задание могло быть ещё не выдано воркеру
    // (state 1). Раньше поиск шёл только по выданным, и главный поток на
    // «ещё не начатом» ключе читал его сам — то есть терял перекрытие.
    for (i = g_moe_pf.n_jobs - 1; i >= 0; i--) {
        if (g_moe_pf.jobs[i].bank_off == bank_off &&
            g_moe_pf.jobs[i].expert == expert &&
            g_moe_pf.jobs[i].nbytes == nbytes) {
            found = 1;
            break;
        }
    }
    if (found) {
        while (g_moe_pf.jobs[i].state == 1 || g_moe_pf.jobs[i].state == 2)
            pthread_cond_wait(&g_moe_pf_done_cv, &g_moe_pf_mu);
        state = g_moe_pf.jobs[i].state;
        g_moe_pf_waits++;
    }
    pthread_mutex_unlock(&g_moe_pf_mu);
    if (found && state == 3) {
        g_moe_pf_useful++;
        return 1;
    }
#else
    (void)i;
    (void)state;
#endif
    return 0;
}

// Поставить чтение списка экспертов (поштучно — top_k выбранных, батчево —
// объединение по пачке). Порядок — как их спросит главный поток: gate/up/down
// эксперта 0, потом 1 и т.д. Так первый эксперт готов раньше остальных, и
// главный ждёт меньше.
static void moe_pf_prefetch_list(const moe_source *src, const int *experts,
                                 int n, uint64_t gate_off, uint64_t up_off,
                                 uint64_t down_off, size_t gate_bytes,
                                 size_t down_bytes) {
    int k;
    if (!g_moe_pf.ready || g_moe_pf.n_io <= 0) return;
#if VTM_MOE_HAVE_PTHREAD
    // Под замком: воркеры читают g_moe_pf.src из-под него же. Дескриптор живёт
    // до vtm_free, так что воркеру всегда достаётся один и тот же файл.
    pthread_mutex_lock(&g_moe_pf_mu);
    g_moe_pf.src = *src;
    pthread_mutex_unlock(&g_moe_pf_mu);
#endif
    for (k = 0; k < n; k++) {
        moe_pf_push(gate_off, (uint32_t)experts[k], gate_bytes);
        moe_pf_push(up_off, (uint32_t)experts[k], gate_bytes);
        moe_pf_push(down_off, (uint32_t)experts[k], down_bytes);
    }
}

static void moe_pf_prefetch_experts(const moe_source *src, const int *chosen,
                                    int top_k, uint64_t gate_off,
                                    uint64_t up_off, uint64_t down_off,
                                    size_t gate_bytes, size_t down_bytes) {
    moe_pf_prefetch_list(src, chosen, top_k, gate_off, up_off, down_off,
                         gate_bytes, down_bytes);
}

// Взять байты эксперта: попадание — сразу, промах — дождаться prefetch или
// прочитать самому. Выставляемый entry закреплён: пока по нему считается,
// вытеснение его не тронет; освобождать — moe_cache_unpin().
static const uint8_t *moe_cache_acquire(const moe_source *src,
                                        uint64_t bank_off, uint32_t expert,
                                        size_t nbytes, moe_cache_entry **out) {
    moe_cache_entry *e;

    if (out) *out = NULL;
    if (!g_moe_cache.ready || g_moe_cache.disabled || !src->use ||
        nbytes == 0)
        return NULL;
    MOE_CACHE_LOCK();
    e = moe_cache_lookup_locked(src, bank_off, expert, nbytes);
    if (e) {
        e->pin++;
        moe_lru_unlink(e);
        moe_lru_push(e);
        g_moe_hits++;
        MOE_CACHE_UNLOCK();
        if (out) *out = e;
        return e->data;
    }
    g_moe_misses++;
    MOE_CACHE_UNLOCK();

    if (moe_pf_wait(bank_off, expert, nbytes)) {
        MOE_CACHE_LOCK();
        e = moe_cache_lookup_locked(src, bank_off, expert, nbytes);
        if (e) {
            e->pin++;
            moe_lru_unlink(e);
            moe_lru_push(e);
            MOE_CACHE_UNLOCK();
            if (out) *out = e;
            return e->data;
        }
        MOE_CACHE_UNLOCK();
    }
    if (!moe_cache_load(src, bank_off, expert, nbytes)) return NULL;
    MOE_CACHE_LOCK();
    e = moe_cache_lookup_locked(src, bank_off, expert, nbytes);
    if (e) {
        e->pin++;
        moe_lru_unlink(e);
        moe_lru_push(e);
        MOE_CACHE_UNLOCK();
        if (out) *out = e;
        return e->data;
    }
    MOE_CACHE_UNLOCK();
    return NULL;
}

static void moe_cache_unpin(moe_cache_entry *e) {
    if (!e) return;
    MOE_CACHE_LOCK();
    if (e->pin) e->pin--;
    MOE_CACHE_UNLOCK();
}

#if defined(F_GETPATH)
// Один и тот же файл? Дескриптор для pread открывается по пути, а банки
// адресуются смещениями из mmap-отображения. Если файл по пути успели
// заменить, открылся бы другой inode, и pread вернул бы чужие веса — лучше
// остаться на mmap-пути.
//
// Только для платформ с F_GETPATH (macOS): на Linux путь к файлу так не
// получить, там используется dup(), и функция не нужна — без этого #if
// сборка Linux падала на -Werror=unused-function (CI).
static int moe_same_file(int a, int b) {
    struct stat sa, sb;
    if (fstat(a, &sa) != 0 || fstat(b, &sb) != 0) return 0;
    return sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
}
#endif  /* F_GETPATH */

// Дескриптор для pread: свой, чтобы F_NOCACHE не влиял на mmap-отображение.
// Путь берём у оригинала через F_GETPATH (macOS); если так нельзя — dup:
// тогда данные кэшируются и в page cache, но корректность та же.
static void moe_source_init(vtm_t *m, moe_source *src) {
    struct stat st;

    src->use = 0;
    src->fd = 0;
    src->dev = src->ino = src->mtime = 0;
    src->file_size = 0;
    if (!g_moe_cache.ready || g_moe_cache.disabled) return;
    if (!m->mapped || !m->map || m->fd < 0) return;
    if (m->moe_fd == 0) {
        m->moe_fd = -1;
#if defined(F_GETPATH)
        {
            char path[PATH_MAX];
            if (fcntl(m->fd, F_GETPATH, path) == 0) {
                int fd = open(path, O_RDONLY);
                if (fd >= 0) {
                    if (moe_same_file(m->fd, fd)) {
#if defined(F_NOCACHE)
                        // VTM_MOE_NOCACHE=0 — пускать чтение экспертов в
                        // page cache (A/B-замер 0177: на 16 ГиБ под давлением
                        // памяти это проигрывает, потому что вытесняет dense).
                        {
                            const char *nc = getenv("VTM_MOE_NOCACHE");
                            if (!nc || !*nc || strcmp(nc, "0") != 0)
                                (void)fcntl(fd, F_NOCACHE, 1);
                        }
#endif
                        m->moe_fd = fd;
                    } else {
                        close(fd);
                    }
                }
            }
        }
#endif
        if (m->moe_fd <= 0) {
            int fd = dup(m->fd);
            if (fd > 0) m->moe_fd = fd;
        }
    }
    if (m->moe_fd <= 0) return;
    if (fstat(m->moe_fd, &st) != 0) return;
    if (st.st_size < 0 ||
        (uint64_t)st.st_size > (uint64_t)SIZE_MAX) return;
    src->use = 1;
    src->fd = m->moe_fd;
    src->dev = (uint64_t)st.st_dev;
    src->ino = (uint64_t)st.st_ino;
#if defined(__APPLE__)
    src->mtime = (uint64_t)st.st_mtimespec.tv_sec * 1000000000ull
               + (uint64_t)st.st_mtimespec.tv_nsec;
#else
    src->mtime = (uint64_t)st.st_mtim.tv_sec * 1000000000ull
               + (uint64_t)st.st_mtim.tv_nsec;
#endif
    src->file_size = (size_t)st.st_size;
}

// Упреждающая подкачка диапазона из отображения: madvise требует выровненный
// на страницу адрес, а блоки GGML лежат с шагом 144/210 байт — поэтому
// расширяем диапазон до страниц (лишние страницы и так читаются рядом).
static void moe_advise(const void *p, size_t len) {
#if !defined(_WIN32) && defined(MADV_WILLNEED)
    long ps = sysconf(_SC_PAGESIZE);
    uintptr_t lo, hi;
    if (!p || !len) return;
    if (ps <= 0) ps = 4096;
    lo = (uintptr_t)p & ~((uintptr_t)ps - 1u);
    hi = ((uintptr_t)p + len + (uintptr_t)ps - 1u) & ~((uintptr_t)ps - 1u);
    if (madvise((void *)lo, (size_t)(hi - lo), MADV_WILLNEED) == 0)
        g_moe_advised++;
#else
    (void)p;
    (void)len;
#endif
}

static int moe_madvise_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("VTM_MOE_MADVISE");
        cached = (env && *env && strcmp(env, "0") == 0) ? 0 : 1;
    }
    return cached;
}

// Диагностика: VTM_MOE_TRACE=1 печатает в stderr счётчики на HALT (одна
// строка на прогон). Счётчики — на процесс, а не на машину: это диагностика
// одного прогона, а не часть ABI.
static int moe_trace_level(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("VTM_MOE_TRACE");
        if (!env || !*env) {
            cached = VTM_MOE_TRACE_DEFAULT;
        } else {
            long level = strtol(env, NULL, 10);
            cached = (level > 0) ? (int)level : 0;
        }
    }
    return cached;
}

static int moe_trace_enabled(void) {
    return moe_trace_level() > 0;
}

// Страничные отказы считает не C, а хост: на macOS struct rusage под
// _POSIX_C_SOURCE не отдаёт ru_minflt/ru_majflt, а тащить сюда task_info
// ради диагностики незачем. Хост читает getrusage(RUSAGE_SELF) до/после
// прогона (tools/moe_program.py) — там счётчики есть.
static void moe_trace_report(void) {
    if (!moe_trace_enabled()) return;
    fprintf(stderr,
            "VTM MOE: hits=%llu misses=%llu cache=%zu КиБ advised=%llu "
            "pread=%llu КиБ calls=%llu allocs=%llu evicted=%llu "
            "fallbacks=%llu fetch_ms=%llu pread_ms=%llu compute_ms=%llu "
            "io=%d pf_jobs=%llu pf_waits=%llu pf_useful=%llu\n",
            (unsigned long long)g_moe_hits,
            (unsigned long long)g_moe_misses,
            (size_t)(g_moe_cache.bytes >> 10),
            (unsigned long long)g_moe_advised,
            (unsigned long long)(g_moe_pread_bytes >> 10),
            (unsigned long long)g_moe_pread_calls,
            (unsigned long long)g_moe_alloc_count,
            (unsigned long long)g_moe_evicted,
            (unsigned long long)g_moe_fallbacks,
            (unsigned long long)(g_moe_fetch_ns / 1000000ull),
            (unsigned long long)(g_moe_pread_ns / 1000000ull),
            (unsigned long long)(g_moe_compute_ns / 1000000ull),
            g_moe_pf.ready ? g_moe_pf.n_io : 0,
            (unsigned long long)g_moe_pf_jobs,
            (unsigned long long)g_moe_pf_waits,
            (unsigned long long)g_moe_pf_useful);
}

// Банк экспертов: kind 6/7, dims [n_experts, rows, cols], блоки GGML.
static vtm_status moe_check_bank(vtm_t *m, uint32_t ins, const vtm_tensor *t,
                                 const char *role, int n_experts, int rows,
                                 int cols) {
    if (!t || (t->kind != VTM_TENSOR_Q4K && t->kind != VTM_TENSOR_Q6K) ||
        !t->qblocks)
        return fail(m, ins, VTM_E_TENSOR,
                    "MOE: %s — нужен банк kind 6/7 (Q4_K/Q6_K) с блоками GGML",
                    role);
    if (t->ndim != 3)
        return fail(m, ins, VTM_E_SHAPE,
                    "MOE: %s — банк должен быть 3-D [n_experts, rows, cols], "
                    "а dims=%u", role, (unsigned)t->ndim);
    if ((int)t->dims[0] != n_experts)
        return fail(m, ins, VTM_E_SHAPE,
                    "MOE: %s — экспертов %u, у роутера %d", role,
                    (unsigned)t->dims[0], n_experts);
    if ((int)t->dims[1] != rows || (int)t->dims[2] != cols)
        return fail(m, ins, VTM_E_SHAPE,
                    "MOE: %s — матрица эксперта [%u, %u], ожидалась [%d, %d]",
                    role, (unsigned)t->dims[1], (unsigned)t->dims[2], rows,
                    cols);
    if (((uint64_t)rows * (uint64_t)cols) % VTM_Q4K_BLOCK_VALUES)
        return fail(m, ins, VTM_E_FORMAT,
                    "MOE: %s — %d×%d не кратно блоку GGML %u", role, rows, cols,
                    (unsigned)VTM_Q4K_BLOCK_VALUES);
    return VTM_OK;
}

// Геометрия инструкции MOE и роутер — общие для поштучного (op_moe) и
// батчевого (batch_moe_apply, 0179) путей.
//
// Почему вынесено. Выбор экспертов — дискретное решение: если бы батчевый путь
// считал роутер своей копией кода (или в другом порядке сложений), top-k у
// части токенов разошёлся бы на границе, и argmax поехал бы не «на 1e-5», а на
// целого эксперта. Поэтому арифметика роутера, softmax, top-k и нормировки
// ровно одна — здесь, а оба пути только читают результат.
typedef struct {
    const vtm_tensor *router;
    const vtm_tensor *y;
    const vtm_tensor *gate_bank;
    const vtm_tensor *up_bank;
    const vtm_tensor *down_bank;
    int n_experts, hidden, inter, top_k, renorm;
    int64_t expert_blocks;
    size_t gate_block_bytes, down_block_bytes;
    uint64_t gate_off, up_off, down_off; // файловые смещения банков (pread)
} moe_geom;

static vtm_status moe_geom_init(vtm_t *m, uint32_t ins, const vtm_instr *in,
                                moe_geom *g) {
    vtm_status st;
    const vtm_tensor *x;

    memset(g, 0, sizeof *g);
    g->router = need(m, in->a, ins, "a (router)", &st);
    if (!g->router) return st;
    x = need(m, in->b, ins, "b (x)", &st);
    if (!x) return st;
    g->y = need(m, in->dst, ins, "dst (y)", &st);
    if (!g->y) return st;
    if ((st = req_f32(m, g->router, ins, "a (router)")) != VTM_OK) return st;
    if ((st = req_f32(m, x, ins, "b (x)")) != VTM_OK) return st;
    if ((st = req_f32(m, g->y, ins, "dst (y)")) != VTM_OK) return st;
    if (g->router->ndim != 2)
        return fail(m, ins, VTM_E_SHAPE,
                    "MOE: роутер должен быть [n_experts, hidden]");
    g->n_experts = (int)g->router->dims[0];
    g->hidden = (int)g->router->dims[1];
    if (g->n_experts <= 0 || g->n_experts > VTM_MOE_MAX_EXPERTS)
        return fail(m, ins, VTM_E_SHAPE, "MOE: экспертов %d", g->n_experts);
    if ((int)x->n_elements != g->hidden || (int)g->y->n_elements != g->hidden)
        return fail(m, ins, VTM_E_SHAPE,
                    "MOE: x/y длиной %u/%u, у роутера hidden=%d",
                    x->n_elements, g->y->n_elements, g->hidden);
    g->top_k = (int)in->imm;
    if (g->top_k <= 0 || g->top_k > g->n_experts)
        return fail(m, ins, VTM_E_ARG,
                    "MOE: top_k (imm) = %d, допустимо 1..%d", g->top_k,
                    g->n_experts);
    g->renorm = (in->flags & VTM_MOE_FLAG_NO_RENORM) == 0;

    // Банки: c, c+1, c+2 — смежность в таблице тензоров (ABI, vtm.h).
    if (in->c == VTM_NO_TENSOR || (uint32_t)in->c + 2u >= m->n_tensors)
        return fail(m, ins, VTM_E_TENSOR,
                    "MOE: банки экспертов — три подряд идущих тензора "
                    "(c, c+1, c+2), c=%u вне таблицы (%u)",
                    (unsigned)in->c, m->n_tensors);
    g->gate_bank = &m->tensors[in->c];
    g->up_bank = &m->tensors[(uint32_t)in->c + 1u];
    g->down_bank = &m->tensors[(uint32_t)in->c + 2u];
    if (g->gate_bank->kind != g->up_bank->kind)
        return fail(m, ins, VTM_E_FORMAT,
                    "MOE: gate (%s) и up (%s) разного вида; ожидались "
                    "одинаковые банки",
                    g->gate_bank->kind == VTM_TENSOR_Q4K ? "Q4_K" : "Q6_K",
                    g->up_bank->kind == VTM_TENSOR_Q4K ? "Q4_K" : "Q6_K");
    if (g->gate_bank->ndim == 3 && g->gate_bank->dims[1]
        && g->gate_bank->dims[2])
        g->inter = (int)g->gate_bank->dims[1];
    else
        return fail(m, ins, VTM_E_SHAPE, "MOE: у банка gate нет dims");
    if ((st = moe_check_bank(m, ins, g->gate_bank, "gate", g->n_experts,
                             g->inter, g->hidden)) != VTM_OK)
        return st;
    if ((st = moe_check_bank(m, ins, g->up_bank, "up", g->n_experts, g->inter,
                             g->hidden)) != VTM_OK)
        return st;
    if ((st = moe_check_bank(m, ins, g->down_bank, "down", g->n_experts,
                             g->hidden, g->inter)) != VTM_OK)
        return st;
    if (g->inter <= 0 || g->hidden <= 0)
        return fail(m, ins, VTM_E_SHAPE, "MOE: inter=%d hidden=%d", g->inter,
                    g->hidden);

    // Размер блока у gate/up и у down может быть разным: в Q4_K_M gate/up —
    // Q4_K (144 байта на 256 значений), down — Q6_K (210). Один общий
    // block_bytes здесь означал бы чтение down со сдвигом на чужой размер
    // блока — правдоподобный мусор вместо весов.
    g->gate_block_bytes = g->gate_bank->kind == VTM_TENSOR_Q4K
                        ? VTM_Q4K_BLOCK_BYTES : VTM_Q6K_BLOCK_BYTES;
    g->down_block_bytes = g->down_bank->kind == VTM_TENSOR_Q4K
                        ? VTM_Q4K_BLOCK_BYTES : VTM_Q6K_BLOCK_BYTES;
    g->expert_blocks = ((int64_t)g->inter * g->hidden) / VTM_Q4K_BLOCK_VALUES;

    // Смещение банка в файле: отображение начинается с нуля файла, поэтому
    // «указатель блока минус база отображения» и есть file offset. Если
    // арифметика даст мусор, границы проверит moe_cache_load().
    g->gate_off = (uint64_t)(uintptr_t)g->gate_bank->qblocks
                - (uint64_t)(uintptr_t)m->map;
    g->up_off = (uint64_t)(uintptr_t)g->up_bank->qblocks
              - (uint64_t)(uintptr_t)m->map;
    g->down_off = (uint64_t)(uintptr_t)g->down_bank->qblocks
                - (uint64_t)(uintptr_t)m->map;
    return VTM_OK;
}

// logits[e] = router[e]·x, накопление в double. Порядок сложений (по i) —
// часть контракта: батчевый путь зовёт ровно эту функцию, поэтому выбор
// экспертов у него совпадает с поштучным побитово.
static void moe_route_logits(const moe_geom *g, const float *x, double *logits) {
    int n_experts = g->n_experts, hidden = g->hidden;
    int e, i;

    for (e = 0; e < n_experts; e++) {
        const float *row = g->router->f32 + (size_t)e * hidden;
        double dot = 0.0;
        for (i = 0; i < hidden; i++)
            dot += (double)row[i] * (double)x[i];
        logits[e] = dot;
    }
}

// softmax/top-k/нормировка по готовым логитам; logits переписываются на месте.
// chosen/weights — top_k элементов.
static void moe_route_pick(const moe_geom *g, uint32_t ins, double *logits,
                           int *chosen, double *weights) {
    int n_experts = g->n_experts, top_k = g->top_k;
    double peak = -INFINITY, sum = 0.0;
    int e, j, k;

    for (e = 0; e < n_experts; e++)
        if (logits[e] > peak) peak = logits[e];
    for (e = 0; e < n_experts; e++) {
        logits[e] = exp(logits[e] - peak);
        sum += logits[e];
    }
    if (sum > 0.0)
        for (e = 0; e < n_experts; e++) logits[e] /= sum;

    // top-k: выбор k старших (порядок — по убыванию вероятности).
    for (k = 0; k < top_k; k++) {
        int best = -1;
        double best_p = -INFINITY;
        for (e = 0; e < n_experts; e++) {
            int used = 0;
            for (j = 0; j < k; j++)
                if (chosen[j] == e) { used = 1; break; }
            if (used) continue;
            if (logits[e] > best_p) { best_p = logits[e]; best = e; }
        }
        chosen[k] = best < 0 ? 0 : best;
        weights[k] = best < 0 ? 0.0 : best_p;
    }

    // Нормировка весов выбранных (Qwen3 norm_topk_prob=true) — но только
    // когда флаг NO_RENORM не выставлен.
    if (g->renorm) {
        sum = 0.0;
        for (k = 0; k < top_k; k++) sum += weights[k];
        if (sum > 0.0)
            for (k = 0; k < top_k; k++) weights[k] /= sum;
    }

    // VTM_MOE_TRACE=2 — не только счётчики на HALT, но и выбор экспертов
    // (id:вес) по каждой инструкции: по нему видно, какие эксперты считаются
    // и где роутер оказался на границе top-k.
    if (moe_trace_level() >= 2) {
        fprintf(stderr, "MOE ins=%u top=%d:", (unsigned)ins, top_k);
        for (k = 0; k < top_k; k++)
            fprintf(stderr, " %d:%.6f", chosen[k], weights[k]);
        fprintf(stderr, "\n");
    }
}

// Роутер одного токена: логиты, затем выбор. op_moe зовёт это целиком.
static void moe_route(const moe_geom *g, uint32_t ins, const float *x,
                      double *logits, int *chosen, double *weights) {
    moe_route_logits(g, x, logits);
    moe_route_pick(g, ins, logits, chosen, weights);
}

static vtm_status op_moe(vtm_t *m, uint32_t ins, const vtm_instr *in) {
    vtm_status st;
    moe_geom g;
    const vtm_tensor *x;
    int i, k;
    double *logits = NULL, *acc = NULL;
    int *chosen = NULL;
    double *weights = NULL;
    float *scratch = NULL;
    moe_source src;
    int use_pread;

    if ((st = moe_geom_init(m, ins, in, &g)) != VTM_OK) return st;
    x = need(m, in->b, ins, "b (x)", &st);
    if (!x) return st;

    logits = (double *)calloc((size_t)g.n_experts, sizeof *logits);
    chosen = (int *)calloc((size_t)g.top_k, sizeof *chosen);
    weights = (double *)calloc((size_t)g.top_k, sizeof *weights);
    acc = (double *)calloc((size_t)g.hidden, sizeof *acc);
    scratch = (float *)calloc((size_t)g.inter * 3u + (size_t)g.hidden,
                              sizeof *scratch);
    if (!logits || !chosen || !weights || !acc || !scratch) {
        free(logits); free(chosen); free(weights); free(acc); free(scratch);
        return fail(m, ins, VTM_E_NOMEM, "MOE: нет памяти под рабочие буферы");
    }

    moe_cache_init();
    moe_source_init(m, &src);
    use_pread = src.use && g_moe_cache.ready && !g_moe_cache.disabled;
    if (use_pread) moe_pf_start();

    moe_route(&g, ins, x->f32, logits, chosen, weights);

    // 3b. Prefetch: пока главный поток считает эксперта 0, воркеры читают
    //     остальных. Порядок очереди — порядок спроса (gate/up/down на
    //     эксперта), поэтому ожидание на первом эксперте минимально.
    if (use_pread && g.top_k > 0)
        moe_pf_prefetch_experts(&src, chosen, g.top_k, g.gate_off, g.up_off,
                                g.down_off,
                                (size_t)(g.expert_blocks
                                         * (int64_t)g.gate_block_bytes),
                                (size_t)(g.expert_blocks
                                         * (int64_t)g.down_block_bytes));

    // 4. madvise — только когда pread-кэш не работает (выключен или нет
    //    дескриптора). С кэшем упреждение вредно: оно втягивает в page cache
    //    ровно те страницы, которые pread и так читает мимо отображения.
    if (!use_pread && moe_madvise_enabled()) {
        for (k = 0; k < g.top_k; k++) {
            int64_t off_gate = (int64_t)chosen[k] * g.expert_blocks
                             * (int64_t)g.gate_block_bytes;
            int64_t off_down = (int64_t)chosen[k] * g.expert_blocks
                             * (int64_t)g.down_block_bytes;
            moe_advise((const uint8_t *)g.gate_bank->qblocks + off_gate,
                       (size_t)(g.expert_blocks
                                * (int64_t)g.gate_block_bytes));
            moe_advise((const uint8_t *)g.up_bank->qblocks + off_gate,
                       (size_t)(g.expert_blocks
                                * (int64_t)g.gate_block_bytes));
            moe_advise((const uint8_t *)g.down_bank->qblocks + off_down,
                       (size_t)(g.expert_blocks
                                * (int64_t)g.down_block_bytes));
        }
    }

    // 5. Эксперты: gate/up → silu(gate)*up → down → acc += w·out.
    {
        float *gate = scratch;
        float *up = gate + g.inter;
        float *mul = up + g.inter;
        float *out = mul + g.inter;
        int (*silu)(float *, const float *, int) =
            (m->backend && m->backend->silu) ? m->backend->silu
                                             : vtm_backend_scalar_lut.silu;
        moe_cache_entry *gpin = NULL, *upin = NULL, *dpin = NULL;
        for (k = 0; k < g.top_k; k++) {
            int ex = chosen[k];
            const uint8_t *gb = (const uint8_t *)g.gate_bank->qblocks +
                                (int64_t)ex * g.expert_blocks
                                * (int64_t)g.gate_block_bytes;
            const uint8_t *ub = (const uint8_t *)g.up_bank->qblocks +
                                (int64_t)ex * g.expert_blocks
                                * (int64_t)g.gate_block_bytes;
            const uint8_t *db = (const uint8_t *)g.down_bank->qblocks +
                                (int64_t)ex * g.expert_blocks
                                * (int64_t)g.down_block_bytes;
            size_t expert_bytes = (size_t)(g.expert_blocks
                                           * (int64_t)g.gate_block_bytes);
            size_t down_bytes = (size_t)(g.expert_blocks
                                         * (int64_t)g.down_block_bytes);
            int (*kernel)(float *, const uint8_t *, const float *, int, int) =
                g.gate_bank->kind == VTM_TENSOR_Q4K ? vtm_q4k_tmv : vtm_q6k_tmv;
            int (*kernel_down)(float *, const uint8_t *, const float *, int,
                               int) =
                g.down_bank->kind == VTM_TENSOR_Q4K ? vtm_q4k_tmv : vtm_q6k_tmv;

            // pread в свой кэш: попадание — готовые байты, промах — ожидание
            // prefetch (или один крупный pread на всю матрицу эксперта).
            // NULL — кэш выключен или чтение не удалось, тогда остаётся
            // mmap-указатель. Взятые слоты закреплены до конца счёта: воркеры
            // вытесняют только незакреплённые.
            if (use_pread) {
                const uint8_t *cached;
                uint64_t t_fetch = moe_now_ns();
                cached = moe_cache_acquire(&src, g.gate_off, (uint32_t)ex,
                                           expert_bytes, &gpin);
                if (cached) gb = cached;
                cached = moe_cache_acquire(&src, g.up_off, (uint32_t)ex,
                                           expert_bytes, &upin);
                if (cached) ub = cached;
                cached = moe_cache_acquire(&src, g.down_off, (uint32_t)ex,
                                           down_bytes, &dpin);
                if (cached) db = cached;
                g_moe_fetch_ns += moe_now_ns() - t_fetch;
            }

            {
            uint64_t t_c = moe_now_ns();
            if (kernel(gate, gb, x->f32, g.inter, g.hidden) != 0 ||
                kernel(up, ub, x->f32, g.inter, g.hidden) != 0) {
                free(logits); free(chosen); free(weights); free(acc);
                free(scratch);
                // Ошибка ядра прерывает прогон, но закреплённые слоты
                // вернуть надо: иначе запись навсегда останется pin>0 и её
                // нельзя будет вытеснить.
                moe_cache_unpin(gpin); moe_cache_unpin(upin);
                moe_cache_unpin(dpin);
                return fail(m, ins, VTM_E_TENSOR,
                            "MOE: ядро gate/up вернуло ошибку (эксперт %d)",
                            ex);
            }
            if (silu(gate, gate, g.inter) != 0) {
                free(logits); free(chosen); free(weights); free(acc);
                free(scratch);
                // Ошибка ядра прерывает прогон, но закреплённые слоты
                // вернуть надо: иначе запись навсегда останется pin>0 и её
                // нельзя будет вытеснить.
                moe_cache_unpin(gpin); moe_cache_unpin(upin);
                moe_cache_unpin(dpin);
                return fail(m, ins, VTM_E_TENSOR,
                            "MOE: ядро SILU вернуло ошибку (эксперт %d)", ex);
            }
            for (i = 0; i < g.inter; i++) mul[i] = gate[i] * up[i];
            if (kernel_down(out, db, mul, g.hidden, g.inter) != 0) {
                free(logits); free(chosen); free(weights); free(acc);
                free(scratch);
                // Ошибка ядра прерывает прогон, но закреплённые слоты
                // вернуть надо: иначе запись навсегда останется pin>0 и её
                // нельзя будет вытеснить.
                moe_cache_unpin(gpin); moe_cache_unpin(upin);
                moe_cache_unpin(dpin);
                return fail(m, ins, VTM_E_TENSOR,
                            "MOE: ядро down вернуло ошибку (эксперт %d)", ex);
            }
            for (i = 0; i < g.hidden; i++)
                acc[i] += weights[k] * (double)out[i];
            g_moe_compute_ns += moe_now_ns() - t_c;
            }
            if (use_pread) {
                moe_cache_unpin(gpin);
                moe_cache_unpin(upin);
                moe_cache_unpin(dpin);
            }
        }
    }

    for (i = 0; i < g.hidden; i++)
        g.y->f32[i] = (float)((double)g.y->f32[i] + acc[i]);

    free(logits);
    free(chosen);
    free(weights);
    free(acc);
    free(scratch);
    return VTM_OK;
}

// --- ROPE ------------------------------------------------------------------
//
// Стандартный RoPE из Llama/HF (rotate_half): для головы h и пары
// (i, i + head_dim/2)
//     theta = pos · base^(-2i/head_dim)
//     y[i]          = x[i]·cos - x[i+half]·sin
//     y[i+half]     = x[i+half]·cos + x[i]·sin.
// base (rope_theta) берётся из меты контейнера: у Qwen2.5 это 1e6, у
// Llama-классики — 1e4. Без меты/с битой метой — 10000, как в v0.1.
// Раскладку задаёт мета `rope_layout` ("half" по умолчанию, "interleaved" —
// GPT-NeoX); флаг VTM_FLAG_ROPE_INTERLEAVED тоже включает интерливинг и
// перекрывает мету для конкретной инструкции.
static vtm_status op_rope(vtm_t *m, uint32_t ins, const vtm_instr *in) {
    vtm_status st;
    const vtm_tensor *x = need(m, in->a, ins, "a (x)", &st);
    const vtm_tensor *y;
    int heads, head_dim, half, h, p, rotary;
    long long pos;
    int interleaved;
    double theta;

    if (!x) return st;
    y = need(m, in->dst, ins, "dst (y)", &st);
    if (!y) return st;
    if ((st = req_f32(m, x, ins, "a (x)")) != VTM_OK) return st;
    if ((st = req_f32(m, y, ins, "dst (y)")) != VTM_OK) return st;
    if ((st = same_count(m, x, y, ins, "dst (y)")) != VTM_OK) return st;
    heads = (int)in->b;
    if (heads <= 0)
        return fail(m, ins, VTM_E_ARG, "ROPE: heads (поле b) должно быть > 0");
    if ((x->n_elements % (uint32_t)heads) != 0)
        return fail(m, ins, VTM_E_SHAPE,
                    "ROPE: %u элементов не делятся на %d голов",
                    x->n_elements, heads);
    head_dim = (int)(x->n_elements / (uint32_t)heads);
    if (head_dim < 2 || (head_dim & 1))
        return fail(m, ins, VTM_E_SHAPE,
                    "ROPE: head_dim=%d должен быть чётным и >= 2", head_dim);
    // Частичное RoPE (Qwen3.5, 0243): поворачиваем первые `rotary_dim` dim
    // головы, остальные копируем. Число берём из меты, а не из поля c:
    // c — индекс тензора, и загрузчик вправе его проверять.
    rotary = head_dim;
    if ((in->flags & VTM_FLAG_ROPE_PARTIAL) != 0) {
        rotary = (int)meta_number(m, "rotary_dim", (double)head_dim);
        if (rotary < 2 || rotary > head_dim || (rotary & 1))
            return fail(m, ins, VTM_E_ARG,
                        "ROPE: rotary_dim=%d при head_dim=%d — нужно чётное "
                        "2..head_dim", rotary, head_dim);
    }
    half = rotary / 2;
    pos = (long long)m->position + (long long)in->imm;
    theta = vtm_meta_rope_theta(m);
    if (!(theta > 0.0) || !isfinite(theta)) theta = VTM_DEFAULT_ROPE_THETA;
    interleaved = ((in->flags & VTM_FLAG_ROPE_INTERLEAVED) != 0)
               || (vtm_meta_rope_layout(m) == VTM_ROPE_LAYOUT_INTERLEAVED);

    if (rotary < head_dim) {
        // Неповёрнутый хвост головы — обычная копия (y может быть == x,
        // тогда копировать нечего, но присваивание безопасно).
        for (h = 0; h < heads; h++) {
            size_t base = (size_t)h * (size_t)head_dim;

            for (p = rotary; p < head_dim; p++)
                y->f32[base + (size_t)p] = x->f32[base + (size_t)p];
        }
    }
    for (p = 0; p < half; p++) {
        // HF считает частоты по rotary_dim (dim = head_dim·partial_factor),
        // а не по полному head_dim: inv_freq = theta^(-2k/dim).
        double inv = pow(theta, -2.0 * (double)p / (double)rotary);
        double angle = (double)pos * inv;
        double co = cos(angle);
        double si = sin(angle);
        for (h = 0; h < heads; h++) {
            size_t base = (size_t)h * (size_t)head_dim;
            size_t i0 = base + (interleaved ? (size_t)(2 * p) : (size_t)p);
            size_t i1 = base + (interleaved ? (size_t)(2 * p + 1)
                                            : (size_t)(p + half));
            double x0 = (double)x->f32[i0];
            double x1 = (double)x->f32[i1];
            y->f32[i0] = (float)(x0 * co - x1 * si);
            y->f32[i1] = (float)(x1 * co + x0 * si);
        }
    }
    return VTM_OK;
}

// SIGM (0x14, 0243): поэлементный sigmoid; dst==a допустим.
static vtm_status op_sigm(vtm_t *m, uint32_t ins, const vtm_instr *in) {
    vtm_status st;
    const vtm_tensor *x = need(m, in->a, ins, "a (x)", &st);
    const vtm_tensor *y;
    uint32_t i;

    if (!x) return st;
    y = need(m, in->dst, ins, "dst (y)", &st);
    if (!y) return st;
    if ((st = req_f32(m, x, ins, "a (x)")) != VTM_OK) return st;
    if ((st = req_f32(m, y, ins, "dst (y)")) != VTM_OK) return st;
    if ((st = same_count(m, x, y, ins, "dst (y)")) != VTM_OK) return st;
    for (i = 0; i < x->n_elements; i++) {
        double value = (double)x->f32[i];

        // Стабильная форма: при больших |x| exp переполняется, но предел
        // сигмоиды очевиден — не отдаём inf/nan.
        if (value >= 0.0)
            y->f32[i] = (float)(1.0 / (1.0 + exp(-value)));
        else {
            double e = exp(value);

            y->f32[i] = (float)(e / (1.0 + e));
        }
    }
    return VTM_OK;
}

// DTGT (0x15, 0243): g = A·softplus(a + dt_bias) — лог затухания Gated Delta
// Net (Qwen3-Next/Qwen3.5). `A` — коэффициент затухания (≤ 0); в GGUF Qwen3.5
// тензор `ssm_a` уже хранит −exp(A_log), так что формула из HF
// (`-A_log.exp() * softplus(a + dt_bias)`) сводится к одному умножению:
// повторная exp() здесь была бы ошибкой на реальных весах (проверено на
// ssm_a Qwen3.5-4B: все 768 значений отрицательны, до −74.6).
// a, b, c и dst — векторы длины Hv.
static vtm_status op_dtgt(vtm_t *m, uint32_t ins, const vtm_instr *in) {
    vtm_status st;
    const vtm_tensor *a = need(m, in->a, ins, "a (a)", &st);
    const vtm_tensor *alog;
    const vtm_tensor *dt;
    const vtm_tensor *y;
    uint32_t i;

    if (!a) return st;
    alog = need(m, in->b, ins, "b (A_log)", &st);
    if (!alog) return st;
    dt = need(m, in->c, ins, "c (dt_bias)", &st);
    if (!dt) return st;
    y = need(m, in->dst, ins, "dst (g)", &st);
    if (!y) return st;
    if ((st = req_f32(m, a, ins, "a (a)")) != VTM_OK) return st;
    if ((st = req_f32(m, alog, ins, "b (A_log)")) != VTM_OK) return st;
    if ((st = req_f32(m, dt, ins, "c (dt_bias)")) != VTM_OK) return st;
    if ((st = req_f32(m, y, ins, "dst (g)")) != VTM_OK) return st;
    if ((st = same_count(m, a, alog, ins, "b (A_log)")) != VTM_OK) return st;
    if ((st = same_count(m, a, dt, ins, "c (dt_bias)")) != VTM_OK) return st;
    if ((st = same_count(m, a, y, ins, "dst (g)")) != VTM_OK) return st;
    for (i = 0; i < a->n_elements; i++) {
        double z = (double)a->f32[i] + (double)dt->f32[i];
        double sp;

        // softplus(z) = log1p(exp(z)); при z > 30 exp(z) огромен, но
        // softplus(z) ≈ z + exp(−z) — считаем устойчиво.
        if (z > 30.0) sp = z + exp(-z);
        else if (z < -30.0) sp = exp(z);
        else sp = log1p(exp(z));
        y->f32[i] = (float)((double)alog->f32[i] * sp);
    }
    return VTM_OK;
}

// --- SM --------------------------------------------------------------------
//
// Softmax по последней оси. CAUSAL оставляет в строке r элементы
// j <= r + (m->position + imm); остальные обнуляются после softmax.
// Для обычной полной последовательности position=0, imm=0 — маска j <= r.
static vtm_status op_sm(vtm_t *m, uint32_t ins, const vtm_instr *in) {
    vtm_status st;
    const vtm_tensor *x = need(m, in->a, ins, "a (x)", &st);
    const vtm_tensor *y;
    int rows, cols, causal, offset;
    int (*fn)(float *, const float *, int, int, int, int);

    if (!x) return st;
    y = need(m, in->dst, ins, "dst (y)", &st);
    if (!y) return st;
    if ((st = req_f32(m, x, ins, "a (x)")) != VTM_OK) return st;
    if ((st = req_f32(m, y, ins, "dst (y)")) != VTM_OK) return st;
    if ((st = same_count(m, x, y, ins, "dst (y)")) != VTM_OK) return st;
    cols = (int)x->dims[x->ndim - 1];
    if (cols <= 0)
        return fail(m, ins, VTM_E_SHAPE, "SM: последняя ось пустая");
    rows = (int)(x->n_elements / (uint32_t)cols);
    if ((uint32_t)rows * (uint32_t)cols != x->n_elements)
        return fail(m, ins, VTM_E_SHAPE, "SM: размер не делится на cols");
    causal = (in->flags & VTM_FLAG_CAUSAL) != 0;
    offset = m->position + in->imm;
    fn = m->backend && m->backend->softmax ? m->backend->softmax
                                           : vtm_backend_scalar_lut.softmax;
    if (!fn) return fail(m, ins, VTM_E_UNSUPPORTED, "нет ядра SM");
    if (fn(y->f32, x->f32, rows, cols, causal, offset) != 0)
        return fail(m, ins, VTM_E_TENSOR, "ядро SM вернуло ошибку");
    return VTM_OK;
}

// --- поэлементные ----------------------------------------------------------

static vtm_status op_silu(vtm_t *m, uint32_t ins, const vtm_instr *in) {
    vtm_status st;
    const vtm_tensor *x = need(m, in->a, ins, "a (x)", &st);
    const vtm_tensor *y;
    int (*fn)(float *, const float *, int);
    if (!x) return st;
    y = need(m, in->dst, ins, "dst (y)", &st);
    if (!y) return st;
    if ((st = req_f32(m, x, ins, "a (x)")) != VTM_OK) return st;
    if ((st = req_f32(m, y, ins, "dst (y)")) != VTM_OK) return st;
    if ((st = same_count(m, x, y, ins, "dst (y)")) != VTM_OK) return st;
    fn = m->backend && m->backend->silu ? m->backend->silu
                                        : vtm_backend_scalar_lut.silu;
    if (!fn) return fail(m, ins, VTM_E_UNSUPPORTED, "нет ядра SILU");
    if (fn(y->f32, x->f32, (int)x->n_elements) != 0)
        return fail(m, ins, VTM_E_TENSOR, "ядро SILU вернуло ошибку");
    return VTM_OK;
}

static vtm_status op_binary(vtm_t *m, uint32_t ins, const vtm_instr *in,
                            int is_add) {
    vtm_status st;
    const vtm_tensor *a = need(m, in->a, ins, "a", &st);
    const vtm_tensor *b;
    const vtm_tensor *y;
    int (*fn)(float *, const float *, const float *, int);
    if (!a) return st;
    b = need(m, in->b, ins, "b", &st);
    if (!b) return st;
    y = need(m, in->dst, ins, "dst", &st);
    if (!y) return st;
    if ((st = req_f32(m, a, ins, "a")) != VTM_OK) return st;
    if ((st = req_f32(m, b, ins, "b")) != VTM_OK) return st;
    if ((st = req_f32(m, y, ins, "dst")) != VTM_OK) return st;
    if ((st = same_count(m, a, b, ins, "b")) != VTM_OK) return st;
    if ((st = same_count(m, a, y, ins, "dst")) != VTM_OK) return st;
    fn = is_add ? (m->backend && m->backend->add ? m->backend->add
                                                 : vtm_backend_scalar_lut.add)
                : (m->backend && m->backend->mul ? m->backend->mul
                                                 : vtm_backend_scalar_lut.mul);
    if (!fn) return fail(m, ins, VTM_E_UNSUPPORTED, "нет ядра ADD/MUL");
    if (fn(y->f32, a->f32, b->f32, (int)a->n_elements) != 0)
        return fail(m, ins, VTM_E_TENSOR, "ядро ADD/MUL вернуло ошибку");
    return VTM_OK;
}

static vtm_status op_scal(vtm_t *m, uint32_t ins, const vtm_instr *in) {
    vtm_status st;
    const vtm_tensor *x = need(m, in->a, ins, "a (x)", &st);
    const vtm_tensor *y;
    int (*fn)(float *, const float *, float, int);
    if (!x) return st;
    y = need(m, in->dst, ins, "dst (y)", &st);
    if (!y) return st;
    if ((st = req_f32(m, x, ins, "a (x)")) != VTM_OK) return st;
    if ((st = req_f32(m, y, ins, "dst (y)")) != VTM_OK) return st;
    if ((st = same_count(m, x, y, ins, "dst (y)")) != VTM_OK) return st;
    fn = m->backend && m->backend->scal ? m->backend->scal
                                        : vtm_backend_scalar_lut.scal;
    if (!fn) return fail(m, ins, VTM_E_UNSUPPORTED, "нет ядра SCAL");
    if (fn(y->f32, x->f32, (float)in->imm / 1000.0f,
           (int)x->n_elements) != 0)
        return fail(m, ins, VTM_E_TENSOR, "ядро SCAL вернуло ошибку");
    return VTM_OK;
}

static vtm_status op_cpy(vtm_t *m, uint32_t ins, const vtm_instr *in) {
    vtm_status st;
    const vtm_tensor *x = need(m, in->a, ins, "a (x)", &st);
    const vtm_tensor *y;
    int (*fn)(float *, const float *, int);
    if (!x) return st;
    y = need(m, in->dst, ins, "dst (y)", &st);
    if (!y) return st;
    if ((st = req_f32(m, x, ins, "a (x)")) != VTM_OK) return st;
    if ((st = req_f32(m, y, ins, "dst (y)")) != VTM_OK) return st;
    if ((st = same_count(m, x, y, ins, "dst (y)")) != VTM_OK) return st;
    fn = m->backend && m->backend->copy ? m->backend->copy
                                        : vtm_backend_scalar_lut.copy;
    if (!fn) return fail(m, ins, VTM_E_UNSUPPORTED, "нет ядра CPY");
    if (fn(y->f32, x->f32, (int)x->n_elements) != 0)
        return fail(m, ins, VTM_E_TENSOR, "ядро CPY вернуло ошибку");
    return VTM_OK;
}

// --- EMB -------------------------------------------------------------------
//
// imm >= 0 — статический token id из программы. С флагом VTM_FLAG_EMB_INPUT
// токен берётся из vtm_set_token(); это точка входа для хоста.
//
// Таблица может быть тритовой (quantize_embeddings: trit у экспорта):
// строка расквантовывается на месте через LUT243, y[i] = trit * scale.
// В fp32 таблицу не разворачиваем: у Qwen таблица словаря — сотни мегабайт.
static vtm_status op_emb(vtm_t *m, uint32_t ins, const vtm_instr *in) {
    vtm_status st;
    const vtm_tensor *e = need(m, in->a, ins, "a (E)", &st);
    const vtm_tensor *y;
    int token, dim;
    int (*fn)(float *, const float *, int, int);

    if (!e) return st;
    y = need(m, in->dst, ins, "dst (y)", &st);
    if (!y) return st;
    if ((st = req_f32(m, y, ins, "dst (y)")) != VTM_OK) return st;
    if (e->ndim != 2)
        return fail(m, ins, VTM_E_SHAPE, "EMB: E должен быть [vocab, dim]");
    token = (in->flags & VTM_FLAG_EMB_INPUT) ? m->input_token : in->imm;
    if (token < 0)
        return fail(m, ins, VTM_E_ARG,
                    "EMB: входной токен не задан (vtm_set_token)");
    if (token >= (int)e->dims[0])
        return fail(m, ins, VTM_E_SHAPE,
                    "EMB: token=%d вне vocab=%u", token,
                    (unsigned)e->dims[0]);
    dim = (int)e->dims[1];
    if (y->n_elements != (uint32_t)dim)
        return fail(m, ins, VTM_E_SHAPE,
                    "EMB: y=%u элементов, dim=%d", y->n_elements, dim);

    if (e->kind == VTM_TENSOR_INT8) {
        // kind 4 (0170): таблица упакована, разворачивается только строка
        // токена — как у kind 5/6/7. fp32-копии таблицы в арене больше нет.
        size_t base;
        if ((st = req_i8(m, e, ins, "a (E)")) != VTM_OK) return st;
        base = (size_t)token * (size_t)dim;
        if (vtm_i8_dequant_row(y->f32, e->i8, e->scales, (int64_t)base, dim)
            != 0)
            return fail(m, ins, VTM_E_TENSOR,
                        "EMB: ядро int8 вернуло ошибку");
        return VTM_OK;
    }

    if (e->kind == VTM_TENSOR_Q4) {
        // Q4-таблица словаря остаётся упакованной: разворачиваем одну строку
        // в y (EMB и так копирует строку), в арену fp32-копии нет.
        size_t base;
        if ((st = req_q4(m, e, ins, "a (E)")) != VTM_OK) return st;
        base = (size_t)token * (size_t)dim;
        if (vtm_q4_dequant_row(y->f32, q4_bytes(e), e->scales,
                               e->q4_is_asym ? e->q4_mins : NULL,
                               (int64_t)base, dim,
                               e->q4_is_asym ? 1 : 0) != 0)
            return fail(m, ins, VTM_E_TENSOR,
                        "EMB: ядро Q4 вернуло ошибку");
        return VTM_OK;
    }

    if (e->kind == VTM_TENSOR_Q4K || e->kind == VTM_TENSOR_Q6K) {
        // kind 6/7: таблица словаря остаётся блоками GGML, разворачивается
        // только выбранная строка — как у kind 5.
        size_t base;
        int rc;
        if ((st = req_q4k(m, e, ins, "a (E)")) != VTM_OK) return st;
        base = (size_t)token * (size_t)dim;
        rc = e->kind == VTM_TENSOR_Q4K
           ? vtm_q4k_dequant_row(y->f32, qk_blocks(e), (int64_t)base, dim)
           : vtm_q6k_dequant_row(y->f32, qk_blocks(e), (int64_t)base, dim);
        if (rc != 0)
            return fail(m, ins, VTM_E_TENSOR,
                        "EMB: ядро Q4_K/Q6_K вернуло ошибку");
        return VTM_OK;
    }

    if (e->kind == VTM_TENSOR_TRIT) {
        size_t base, i;
        if (!e->words || !e->scales)
            return fail(m, ins, VTM_E_TENSOR,
                        "EMB: тритовая таблица без слов/масштабов");
        if (e->scale_block != VTM_SCALE_BLOCK_128 &&
            e->scale_block != VTM_SCALE_BLOCK_160)
            return fail(m, ins, VTM_E_FORMAT,
                        "EMB: неизвестный блок масштаба %u", e->scale_block);
        lut243_init();
        base = (size_t)token * (size_t)dim;
        for (i = 0; i < (size_t)dim; i++) {
            float value;
            if (trit_weight_at(e, base + i, &value) != 0)
                return fail(m, ins, VTM_E_BOUNDS,
                            "EMB: элемент %zu вне таблицы/масштабов",
                            base + i);
            y->f32[i] = value;
        }
        return VTM_OK;
    }

    if ((st = req_f32(m, e, ins, "a (E)")) != VTM_OK) return st;
    fn = m->backend && m->backend->emb ? m->backend->emb
                                       : vtm_backend_scalar_lut.emb;
    if (!fn) return fail(m, ins, VTM_E_UNSUPPORTED, "нет ядра EMB");
    if (fn(y->f32, e->f32, dim, token) != 0)
        return fail(m, ins, VTM_E_TENSOR, "ядро EMB вернуло ошибку");
    return VTM_OK;
}

// --- окно KV-кэша ----------------------------------------------------------
//
// Эффективное окно attention — min(длина кэша, meta["context_window"]).
// Ключ context_window читается лениво при первом KVW/ATTN и запоминается в
// машине (m->ctx_window), чтобы не разбирать JSON в горячем цикле. Значение
// битое/<=0/больше длины кэша — окно равно длине кэша (прежнее поведение).
static uint32_t kv_window(vtm_t *m, uint32_t ctx) {
    if (m->ctx_window == 0) {
        double v = meta_number(m, "context_window", 0.0);
        if (isfinite(v) && v >= 1.0 && v <= (double)INT_MAX)
            m->ctx_window = (int)v;
        else
            m->ctx_window = -1;
    }
    if (m->ctx_window > 0 && (uint32_t)m->ctx_window < ctx)
        return (uint32_t)m->ctx_window;
    return ctx;
}

// --- KVW -------------------------------------------------------------------
//
// dst — K-кэш [ctx, kv_dim], a — K-вектор [kv_dim],
// b   — V-кэш [ctx, kv_dim], c — V-вектор [kv_dim], imm — позиция.
// Слой задаётся самими тензорами (у каждого слоя свой кэш), поэтому
// отдельного поля layer нет.
//
// Кэш — кольцо (задача 0076): токен глобальной позиции p пишется в слот
// p % win. Позиция >= win больше не ошибка — она затирает самый старый слот,
// а ATTN читает последние win ключей в хронологическом порядке. ROPE
// применяется к K/V до KVW по глобальной позиции, поэтому ротация его не
// портит: повёрнутые векторы просто переезжают в другой слот.
static vtm_status op_kvw(vtm_t *m, uint32_t ins, const vtm_instr *in) {
    vtm_status st;
    const vtm_tensor *kc = need(m, in->dst, ins, "dst (K-кэш)", &st);
    const vtm_tensor *kv;
    const vtm_tensor *vc;
    const vtm_tensor *vv;
    long long pos;
    size_t slot;
    uint32_t ctx, kv_dim, win;

    if (!kc) return st;
    kv = need(m, in->a, ins, "a (K)", &st);
    if (!kv) return st;
    vc = need(m, in->b, ins, "b (V-кэш)", &st);
    if (!vc) return st;
    vv = need(m, in->c, ins, "c (V)", &st);
    if (!vv) return st;
    if ((st = req_f32(m, kc, ins, "dst (K-кэш)")) != VTM_OK) return st;
    if ((st = req_f32(m, kv, ins, "a (K)")) != VTM_OK) return st;
    if ((st = req_f32(m, vc, ins, "b (V-кэш)")) != VTM_OK) return st;
    if ((st = req_f32(m, vv, ins, "c (V)")) != VTM_OK) return st;
    if (kc->ndim != 2 || vc->ndim != 2)
        return fail(m, ins, VTM_E_SHAPE, "KVW: кэши должны быть [ctx, kv_dim]");
    ctx = kc->dims[0];
    kv_dim = kc->dims[1];
    if (vc->dims[0] != ctx || vc->dims[1] != kv_dim)
        return fail(m, ins, VTM_E_SHAPE, "KVW: K- и V-кэш разной формы");
    if (kv->n_elements != kv_dim || vv->n_elements != kv_dim)
        return fail(m, ins, VTM_E_SHAPE,
                    "KVW: K/V должны быть длины %u", kv_dim);
    win = kv_window(m, ctx);
    pos = (long long)m->position + (long long)in->imm;
    if (pos < 0 || pos > (long long)INT_MAX)
        return fail(m, ins, VTM_E_BOUNDS,
                    "KVW: позиция %lld вне диапазона", pos);
    // Кэш префикса (задача 0081) живёт в этих же тензорах: запись на позицию
    // меньше длины префикса затирает его K/V, а запись за пределами окна
    // запускает кольцо, которое начнёт переиспользовать слоты префикса. В
    // обоих случаях снимок перестаёт описывать KV, и следующий
    // vtm_run_cached() обязан считать заново. Запись позиции >= len(prefix)
    // в пределах окна безопасна: она кладёт K/V продолжения, а нужные ATTN
    // ключи префикса лежат в других слотах (позиция < win не пересекается).
    if (m->cache_valid
        && (pos < (long long)m->cache_len
            || (unsigned long long)pos >= (unsigned long long)win))
        m->cache_valid = 0;
    slot = (size_t)(pos % (long long)win);
    memmove(kc->f32 + slot * kv_dim, kv->f32,
            (size_t)kv_dim * sizeof(float));
    memmove(vc->f32 + slot * kv_dim, vv->f32,
            (size_t)kv_dim * sizeof(float));
    return VTM_OK;
}

// --- ATTN ------------------------------------------------------------------
//
// Два раскладки:
//   1) обычная (b, c — 3D): Q [h, q_len, d], K/V [kv_h, kv_len, d],
//      out [h, q_len, d]; q_start = kv_len - q_len. CAUSAL: j <= q_start+i.
//   2) с кэшем (b, c — 2D): Q/out — 3D, K/V — [ctx, kv_h*d];
//      imm — смещение начала запроса, q_start = m->position + imm,
//      валидны ключи 0..q_start+q_len-1. GQA: голова h идёт в kv-голову
//      h / (h / kv_h).
//
// Окно (задача 0076). 2D-кэш — кольцо: KVW кладёт токен глобальной позиции p
// в слот p % win, а ATTN читает последние win ключей хронологически, начиная
// с max(0, hi - win + 1) для каждого запроса. Поэтому q_start >= ctx — не
// ошибка: диалог длиннее кэша продолжается, старейшие ключи вытесняются.
// win = min(ctx, context_window); без ключа — ctx.
//
// Масштаб — 1/sqrt(d). Softmax — онлайн, блоками по ATTN_KEY_BLOCK ключей:
// running max m, running sum l, накопитель acc[head_dim] в double. Память
// O(head_dim + блок), а не O(ctx): массива scores на весь ключевой диапазон
// нет. exp на ключ считается один раз; при росте максимума acc и l
// домножаются на exp(m_old - m_new).
#define ATTN_KEY_BLOCK 64

static vtm_status op_attn(vtm_t *m, uint32_t ins, const vtm_instr *in) {
    vtm_status st;
    const vtm_tensor *q = need(m, in->a, ins, "a (Q)", &st);
    const vtm_tensor *k;
    const vtm_tensor *v;
    const vtm_tensor *out;
    int plain, n_heads, n_kv_heads, q_len, head_dim, kv_len, ctx;
    int q_start, key_count, h, qi, b, d, dd, rep, causal, kv_dim;
    int win, lo, hi, jb, n;
    double scale, mrun, lrun;
    double sbuf[ATTN_KEY_BLOCK];
    double *scratch, *qv, *acc;
    const float *kbase, *vbase;
    size_t kstride, slot;

    if (!q) return st;
    k = need(m, in->b, ins, "b (K)", &st);
    if (!k) return st;
    v = need(m, in->c, ins, "c (V)", &st);
    if (!v) return st;
    out = need(m, in->dst, ins, "dst (out)", &st);
    if (!out) return st;
    if ((st = req_f32(m, q, ins, "a (Q)")) != VTM_OK) return st;
    if ((st = req_f32(m, k, ins, "b (K)")) != VTM_OK) return st;
    if ((st = req_f32(m, v, ins, "c (V)")) != VTM_OK) return st;
    if ((st = req_f32(m, out, ins, "dst (out)")) != VTM_OK) return st;
    if (q->ndim != 3 || out->ndim != 3)
        return fail(m, ins, VTM_E_SHAPE,
                    "ATTN: Q и out должны быть [heads, len, head_dim]");
    n_heads = (int)q->dims[0];
    q_len = (int)q->dims[1];
    head_dim = (int)q->dims[2];
    if (head_dim <= 0 || q_len <= 0 || n_heads <= 0)
        return fail(m, ins, VTM_E_SHAPE, "ATTN: пустая размерность Q");
    if (out->dims[0] != q->dims[0] || out->dims[1] != q->dims[1] ||
        out->dims[2] != q->dims[2])
        return fail(m, ins, VTM_E_SHAPE,
                    "ATTN: out должен совпадать по форме с Q");

    if (k->ndim == 3 && v->ndim == 3) {
        plain = 1;
        n_kv_heads = (int)k->dims[0];
        kv_len = (int)k->dims[1];
        if ((int)k->dims[2] != head_dim || (int)v->dims[2] != head_dim)
            return fail(m, ins, VTM_E_SHAPE,
                        "ATTN: head_dim K/V не совпадает с Q");
        if ((int)v->dims[0] != n_kv_heads || (int)v->dims[1] != kv_len)
            return fail(m, ins, VTM_E_SHAPE, "ATTN: K и V разной формы");
        if (q_len > kv_len)
            return fail(m, ins, VTM_E_SHAPE,
                        "ATTN: q_len=%d больше kv_len=%d", q_len, kv_len);
        q_start = kv_len - q_len;
        key_count = kv_len;
        kv_dim = n_kv_heads * head_dim;
        ctx = 0;
        win = 0;
    } else if (k->ndim == 2 && v->ndim == 2) {
        plain = 0;
        ctx = (int)k->dims[0];
        kv_dim = (int)k->dims[1];
        if ((int)v->dims[0] != ctx || (int)v->dims[1] != kv_dim)
            return fail(m, ins, VTM_E_SHAPE, "ATTN: K- и V-кэш разной формы");
        if (head_dim <= 0 || kv_dim % head_dim != 0)
            return fail(m, ins, VTM_E_SHAPE,
                        "ATTN: kv_dim=%d не делится на head_dim=%d",
                        kv_dim, head_dim);
        n_kv_heads = kv_dim / head_dim;
        if (n_kv_heads <= 0)
            return fail(m, ins, VTM_E_SHAPE, "ATTN: kv_heads=0");
        // Считаем в long long: malformed-контейнер с imm=INT_MAX раньше давал
        // signed overflow (q_start+q_len < 0), проверка "больше ctx" его пропускала,
        // и malloc получал отрицательную длину — SIGBUS. Фаззинг 0069 нашёл это.
        // Проверка q_start > INT_MAX - q_len закрывает и переполнение, и
        // заведомо битый imm; верхней границы "меньше ctx" больше нет — кэш
        // стал кольцом (0076), длинный диалог законен.
        {
            long long qs = (long long)m->position + (long long)in->imm;
            long long keys;

            if (qs < 0 || qs > (long long)INT_MAX - (long long)q_len)
                return fail(m, ins, VTM_E_BOUNDS,
                            "ATTN: q_start=%lld вне диапазона (q_len=%d)",
                            qs, q_len);
            keys = qs + (long long)q_len;
            q_start = (int)qs;
            key_count = (int)keys;
        }
        kv_len = ctx;
        win = (int)kv_window(m, (uint32_t)ctx);
    } else {
        return fail(m, ins, VTM_E_SHAPE,
                    "ATTN: K/V должны быть оба 3D (без кэша) или оба 2D (кэш)");
    }

    if (n_kv_heads <= 0 || n_heads % n_kv_heads != 0)
        return fail(m, ins, VTM_E_SHAPE,
                    "ATTN: heads=%d не делится на kv_heads=%d",
                    n_heads, n_kv_heads);
    rep = n_heads / n_kv_heads;
    if (out == q || out == k || out == v)
        return fail(m, ins, VTM_E_SHAPE, "ATTN: dst совпадает с входом");

    causal = (in->flags & VTM_FLAG_CAUSAL) != 0;
    scale = 1.0 / sqrt((double)head_dim);
    // Один буфер на вызов: q-строка в double (переиспользуется для всех
    // ключей) и накопитель выхода. Размер зависит от head_dim, не от ctx.
    scratch = (double *)malloc(2u * (size_t)head_dim * sizeof(double));
    if (!scratch)
        return fail(m, ins, VTM_E_NOMEM, "ATTN: нет памяти под аккумулятор");
    qv = scratch;
    acc = scratch + (size_t)head_dim;

    for (h = 0; h < n_heads; h++) {
        int kvh = h / rep;

        // База строк K/V своей kv-головы: при plain-раскладке строки лежат
        // подряд, в 2D-кэше между ними kv_dim чисел.
        if (plain) {
            kbase = k->f32 + (size_t)kvh * (size_t)kv_len * (size_t)head_dim;
            vbase = v->f32 + (size_t)kvh * (size_t)kv_len * (size_t)head_dim;
            kstride = (size_t)head_dim;
        } else {
            kbase = k->f32 + (size_t)kvh * (size_t)head_dim;
            vbase = v->f32 + (size_t)kvh * (size_t)head_dim;
            kstride = (size_t)kv_dim;
        }

        for (qi = 0; qi < q_len; qi++) {
            const float *qrow = q->f32
                + ((size_t)h * (size_t)q_len + (size_t)qi) * (size_t)head_dim;
            float *orow = out->f32
                + ((size_t)h * (size_t)q_len + (size_t)qi) * (size_t)head_dim;

            for (d = 0; d < head_dim; d++) qv[d] = (double)qrow[d];

            // Видимые ключи запроса qi: [lo, hi] в глобальных позициях.
            // plain — прежние границы; 2D-кэш дополнительно обрезается
            // окном win (causal-граница hi = q_start + qi).
            if (plain) {
                lo = 0;
                hi = key_count - 1;
                if (causal && q_start + qi < hi) hi = q_start + qi;
            } else {
                hi = causal ? q_start + qi : key_count - 1;
                if (hi > key_count - 1) hi = key_count - 1;
                lo = hi - win + 1;
                if (lo < 0) lo = 0;
            }
            if (hi < lo) {
                memset(orow, 0, (size_t)head_dim * sizeof(float));
                continue;
            }

            for (d = 0; d < head_dim; d++) acc[d] = 0.0;
            mrun = -INFINITY;
            lrun = 0.0;
            slot = plain ? 0u : (size_t)lo % (size_t)win;

            jb = lo;
            while (jb <= hi) {
                size_t bslot = slot;
                double bmax = -INFINITY;

                n = hi - jb + 1;
                if (n > ATTN_KEY_BLOCK) n = ATTN_KEY_BLOCK;

                // 1) Оценки Q·Kᵀ/√d блока и его максимум. Четыре независимых
                // аккумулятора — короче цепочка зависимостей. Порядок сложения
                // double другой, чем у прежнего скаляра; разница ~1e-16.
                for (b = 0; b < n; b++) {
                    const float *krow = kbase
                        + (size_t)(plain ? jb + b : (int)slot) * kstride;
                    double dot, d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;

                    for (dd = 0; dd + 4 <= head_dim; dd += 4) {
                        d0 += qv[dd] * (double)krow[dd];
                        d1 += qv[dd + 1] * (double)krow[dd + 1];
                        d2 += qv[dd + 2] * (double)krow[dd + 2];
                        d3 += qv[dd + 3] * (double)krow[dd + 3];
                    }
                    dot = (d0 + d1) + (d2 + d3);
                    for (; dd < head_dim; dd++)
                        dot += qv[dd] * (double)krow[dd];
                    sbuf[b] = dot * scale;
                    if (sbuf[b] > bmax) bmax = sbuf[b];
                    if (!plain && ++slot == (size_t)win) slot = 0;
                }

                // 2) Онлайн-softmax: новый максимум блока — тянем acc и l.
                if (bmax > mrun) {
                    double corr = (mrun == -INFINITY) ? 0.0 : exp(mrun - bmax);
                    if (corr != 1.0) {
                        for (d = 0; d < head_dim; d++) acc[d] *= corr;
                        lrun *= corr;
                    }
                    mrun = bmax;
                }

                // 3) Веса блока и накопление V (снова с начала блока).
                if (!plain) slot = bslot;
                for (b = 0; b < n; b++) {
                    double p = exp(sbuf[b] - mrun);
                    const float *vrow = vbase
                        + (size_t)(plain ? jb + b : (int)slot) * kstride;

                    lrun += p;
                    if (p != 0.0) {
                        for (d = 0; d < head_dim; d++)
                            acc[d] += p * (double)vrow[d];
                    }
                    if (!plain && ++slot == (size_t)win) slot = 0;
                }

                jb += n;
            }

            if (!(lrun > 0.0) || !isfinite(lrun)) {
                memset(orow, 0, (size_t)head_dim * sizeof(float));
                continue;
            }
            for (d = 0; d < head_dim; d++) orow[d] = (float)(acc[d] / lrun);
        }
    }
    free(scratch);
    return VTM_OK;
}

// --- CONV4/GDELTA (задача 0176) --------------------------------------------
//
// Эталон — `tools/vtm_ref.py` (op CONV4/GDELTA). C повторяет его порядок
// действий и округлений: считает в double, а в f32 пишет только выход и
// состояние. Состояние округляется на КАЖДОМ шаге — иначе длинный прогон
// разойдётся с эталоном (в Qwen3.5 состояние и так `float32`).
//
// Гейт `silu`, стабильная сигмоида и `exp` для лога затухания — ровно те же
// формулы, что `_silu`/`_sigmoid`/`_exp_decay` в эталоне: на переполнении
// `exp` даёт `inf`, а не исключение (C ведёт себя так же).

static double gd_sigmoid(double value) {
    if (value >= 0.0) return 1.0 / (1.0 + exp(-value));
    {
        double scaled = exp(value);
        return scaled / (1.0 + scaled);
    }
}

static double gd_silu(double value) {
    if (value < -700.0) return 0.0;
    return value / (1.0 + exp(-value));
}

// Построчная L2-нормировка `x / sqrt(x·x + eps)` в double-буфер. Нулевая
// строка остаётся нулевой (как `_l2_normalize_rows`): при eps = 0 деление на
// ноль дало бы NaN, которого во входе нет.
static void gd_l2_row(const float *row, int dim, double eps, double *out) {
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

// Состояние — тензор с флагом STATE: буфер в арене, который обнуляет
// vtm_reset(). Без флага писать в него нельзя (тензор мог остаться в mmap).
static vtm_status gd_need_state(vtm_t *m, uint32_t ins, const vtm_tensor *t,
                                const char *role) {
    if (!(t->flags & VTM_TENSOR_FLAG_STATE))
        return fail(m, ins, VTM_E_TENSOR,
                    "%s: тензор без флага STATE (VTM_TENSOR_FLAG_STATE)", role);
    return VTM_OK;
}

static vtm_status op_conv4(vtm_t *m, uint32_t ins, const vtm_instr *in) {
    vtm_status st;
    const vtm_tensor *x = need(m, in->a, ins, "a (x)", &st);
    const vtm_tensor *w;
    const vtm_tensor *state;
    const vtm_tensor *out;
    const float *xp, *wp;
    float *sp, *yp;
    uint32_t width, channel;
    size_t base;

    if (!x) return st;
    w = need(m, in->b, ins, "b (w)", &st);
    if (!w) return st;
    state = need(m, in->c, ins, "c (состояние)", &st);
    if (!state) return st;
    out = need(m, in->dst, ins, "dst (y)", &st);
    if (!out) return st;
    if ((st = req_f32(m, x, ins, "a (x)")) != VTM_OK) return st;
    if ((st = req_f32(m, w, ins, "b (w)")) != VTM_OK) return st;
    if ((st = req_f32(m, state, ins, "c (состояние)")) != VTM_OK) return st;
    if ((st = req_f32(m, out, ins, "dst (y)")) != VTM_OK) return st;
    if (w->ndim != 2 || w->dims[1] != VTM_CONV4_KERNEL)
        return fail(m, ins, VTM_E_SHAPE,
                    "CONV4: w должен быть [width, %u], dims=[%u, %u]",
                    (unsigned)VTM_CONV4_KERNEL,
                    w->ndim > 0 ? w->dims[0] : 0,
                    w->ndim > 1 ? w->dims[1] : 0);
    width = w->dims[0];
    if (width == 0)
        return fail(m, ins, VTM_E_SHAPE, "CONV4: width = 0");
    if (x->n_elements != width)
        return fail(m, ins, VTM_E_SHAPE,
                    "CONV4: x длиной %u, а w ждёт width=%u", x->n_elements,
                    width);
    if (state->ndim != 2 || state->dims[0] != VTM_CONV4_KERNEL - 1u
        || state->dims[1] != width)
        return fail(m, ins, VTM_E_SHAPE,
                    "CONV4: состояние должно быть [%u, %u], dims=[%u, %u]",
                    (unsigned)(VTM_CONV4_KERNEL - 1u), width,
                    state->ndim > 0 ? state->dims[0] : 0,
                    state->ndim > 1 ? state->dims[1] : 0);
    if ((st = gd_need_state(m, ins, state, "CONV4: c (состояние)")) != VTM_OK)
        return st;
    if (out->n_elements != width)
        return fail(m, ins, VTM_E_SHAPE,
                    "CONV4: y длиной %u, ожидалось %u", out->n_elements,
                    width);
    // dst == state не поддерживается: у y длина width, у состояния 3·width,
    // и запись затёрла бы состояние, из которого только что считали. dst == x
    // (in-place, как подсказка INPLACE) — законен: канал читает только свой
    // x[c], поэтому сначала сдвигаем состояние, затем пишем y по каналам.
    if (out == state)
        return fail(m, ins, VTM_E_SHAPE,
                    "CONV4: dst совпадает с c (состояние)");

    xp = x->f32;
    wp = w->f32;
    sp = state->f32;
    yp = out->f32;
    // Один канал за итерацию: посчитать y по старым state/x, сдвинуть
    // состояние (f32 на каждом шаге) и только потом записать y. Так x можно
    // писать на месте: y[c] и сдвиг читают x[c] до записи yp[c].
    for (channel = 0; channel < width; channel++) {
        double value;

        base = (size_t)channel * (size_t)VTM_CONV4_KERNEL;
        value = (double)wp[base] * (double)sp[channel]
              + (double)wp[base + 1] * (double)sp[(size_t)width + channel]
              + (double)wp[base + 2]
                * (double)sp[2u * (size_t)width + channel]
              + (double)wp[base + 3] * (double)xp[channel];
        sp[channel] = sp[(size_t)width + channel];
        sp[(size_t)width + channel] = sp[2u * (size_t)width + channel];
        sp[2u * (size_t)width + channel] = xp[channel];
        yp[channel] = (float)value;
    }
    return VTM_OK;
}

static vtm_status op_gdelta(vtm_t *m, uint32_t ins, const vtm_instr *in) {
    vtm_status st;
    uint32_t bank = in->c;
    const vtm_tensor *state, *v, *beta_t, *g_t, *z_t, *norm_t, *q, *k, *out;
    int n_k_heads, key_dim, n_v_heads, value_dim, group, kh, h, gidx, dk, dv;
    double eps, alpha, beta_head, inverse;
    int group_major, scale_q;
    size_t state_base, scratch_len;
    double *scratch = NULL, *qhat, *khat, *u, *gamma;

    if (in->c == VTM_NO_TENSOR
        || (uint64_t)bank + VTM_GDELTA_BANK_SIZE > (uint64_t)m->n_tensors)
        return fail(m, ins, VTM_E_TENSOR,
                    "GDELTA: банк — %u подряд идущих тензоров (c..c+%u), c=%u "
                    "вне таблицы (%u записей)",
                    (unsigned)VTM_GDELTA_BANK_SIZE,
                    (unsigned)(VTM_GDELTA_BANK_SIZE - 1u), (unsigned)bank,
                    (unsigned)m->n_tensors);
    state = &m->tensors[bank];
    v = &m->tensors[bank + 1u];
    beta_t = &m->tensors[bank + 2u];
    g_t = &m->tensors[bank + 3u];
    z_t = &m->tensors[bank + 4u];
    norm_t = &m->tensors[bank + 5u];
    q = need(m, in->a, ins, "a (q)", &st);
    if (!q) return st;
    k = need(m, in->b, ins, "b (k)", &st);
    if (!k) return st;
    out = need(m, in->dst, ins, "dst (y)", &st);
    if (!out) return st;
    if (q->ndim != 2)
        return fail(m, ins, VTM_E_SHAPE,
                    "GDELTA: q должен быть [Hk, Dk], dims=%uD", q->ndim);
    n_k_heads = (int)q->dims[0];
    key_dim = (int)q->dims[1];
    if (n_k_heads <= 0 || key_dim <= 0)
        return fail(m, ins, VTM_E_SHAPE, "GDELTA: пустая форма q");
    if (k->ndim != 2 || (int)k->dims[0] != n_k_heads
        || (int)k->dims[1] != key_dim)
        return fail(m, ins, VTM_E_SHAPE,
                    "GDELTA: k dims=[%u, %u], ожидались [%d, %d]",
                    k->ndim > 0 ? k->dims[0] : 0,
                    k->ndim > 1 ? k->dims[1] : 0, n_k_heads, key_dim);
    if (v->ndim != 2)
        return fail(m, ins, VTM_E_SHAPE,
                    "GDELTA: v должен быть [Hv, Dv], dims=%uD", v->ndim);
    n_v_heads = (int)v->dims[0];
    value_dim = (int)v->dims[1];
    if (n_v_heads <= 0 || value_dim <= 0)
        return fail(m, ins, VTM_E_SHAPE, "GDELTA: пустая форма v");
    if (n_v_heads % n_k_heads != 0)
        return fail(m, ins, VTM_E_SHAPE,
                    "GDELTA: %d value-голов не делятся на %d key-голов",
                    n_v_heads, n_k_heads);
    if (state->ndim != 3 || (int)state->dims[0] != n_v_heads
        || (int)state->dims[1] != key_dim
        || (int)state->dims[2] != value_dim)
        return fail(m, ins, VTM_E_SHAPE,
                    "GDELTA: состояние dims=[%u, %u, %u], ожидалось "
                    "[%d, %d, %d]",
                    state->ndim > 0 ? state->dims[0] : 0,
                    state->ndim > 1 ? state->dims[1] : 0,
                    state->ndim > 2 ? state->dims[2] : 0,
                    n_v_heads, key_dim, value_dim);
    if (beta_t->ndim != 1 || (int)beta_t->dims[0] != n_v_heads)
        return fail(m, ins, VTM_E_SHAPE,
                    "GDELTA: beta dims=[%u], ожидалось [%d]",
                    beta_t->ndim > 0 ? beta_t->dims[0] : 0, n_v_heads);
    if (g_t->ndim != 1 || (int)g_t->dims[0] != n_v_heads)
        return fail(m, ins, VTM_E_SHAPE,
                    "GDELTA: g dims=[%u], ожидалось [%d]",
                    g_t->ndim > 0 ? g_t->dims[0] : 0, n_v_heads);
    if (z_t->ndim != 2 || (int)z_t->dims[0] != n_v_heads
        || (int)z_t->dims[1] != value_dim)
        return fail(m, ins, VTM_E_SHAPE,
                    "GDELTA: z dims=[%u, %u], ожидалось [%d, %d]",
                    z_t->ndim > 0 ? z_t->dims[0] : 0,
                    z_t->ndim > 1 ? z_t->dims[1] : 0, n_v_heads, value_dim);
    if (norm_t->ndim != 1 || (int)norm_t->dims[0] != value_dim)
        return fail(m, ins, VTM_E_SHAPE,
                    "GDELTA: norm_w dims=[%u], ожидалось [%d]",
                    norm_t->ndim > 0 ? norm_t->dims[0] : 0, value_dim);
    if ((st = req_f32(m, q, ins, "a (q)")) != VTM_OK) return st;
    if ((st = req_f32(m, k, ins, "b (k)")) != VTM_OK) return st;
    if ((st = req_f32(m, state, ins, "c (состояние)")) != VTM_OK) return st;
    if ((st = req_f32(m, v, ins, "c+1 (v)")) != VTM_OK) return st;
    if ((st = req_f32(m, beta_t, ins, "c+2 (beta)")) != VTM_OK) return st;
    if ((st = req_f32(m, g_t, ins, "c+3 (g)")) != VTM_OK) return st;
    if ((st = req_f32(m, z_t, ins, "c+4 (z)")) != VTM_OK) return st;
    if ((st = req_f32(m, norm_t, ins, "c+5 (norm_w)")) != VTM_OK) return st;
    if ((st = req_f32(m, out, ins, "dst (y)")) != VTM_OK) return st;
    if ((st = gd_need_state(m, ins, state, "GDELTA: c (состояние)")) != VTM_OK)
        return st;
    if (in->imm < 0)
        return fail(m, ins, VTM_E_ARG,
                    "GDELTA: eps (imm) не может быть отрицательным: %d",
                    (int)in->imm);
    if (out->ndim != 2 || (int)out->dims[0] != n_v_heads
        || (int)out->dims[1] != value_dim)
        return fail(m, ins, VTM_E_SHAPE,
                    "GDELTA: dst dims=[%u, %u], ожидалось [%d, %d]",
                    out->ndim > 0 ? out->dims[0] : 0,
                    out->ndim > 1 ? out->dims[1] : 0, n_v_heads, value_dim);
    // Состояние обновляется до записи выхода; совпадение dst с любым входом
    // или состоянием дало бы не «почти то же», а другой тензор в таблице.
    if (out == q || out == k || out == state || out == v || out == beta_t
        || out == g_t || out == z_t || out == norm_t)
        return fail(m, ins, VTM_E_SHAPE,
                    "GDELTA: dst совпадает с входом операции");

    scratch_len = (size_t)2u * ((size_t)key_dim + (size_t)value_dim);
    if (scratch_len > SIZE_MAX / sizeof(double))
        return fail(m, ins, VTM_E_NOMEM, "GDELTA: размер аккумулятора");
    scratch = (double *)malloc(scratch_len * sizeof(double));
    if (!scratch)
        return fail(m, ins, VTM_E_NOMEM,
                    "GDELTA: нет памяти под аккумулятор (%.1f КиБ)",
                    (double)(scratch_len * sizeof(double)) / 1024.0);
    qhat = scratch;
    khat = qhat + key_dim;
    u = khat + key_dim;
    gamma = u + value_dim;

    eps = (double)in->imm / 1e6;
    group = n_v_heads / n_k_heads;
    // Раскладка value-голов: HF (0176) — head-major, h = kh·group + g;
    // GGUF Qwen3.5 (0243) — group-major, h = g·Hk + kh (флаг 0x01).
    group_major = (in->flags & VTM_GDELTA_FLAG_GROUP_MAJOR) != 0;
    scale_q = (in->flags & VTM_GDELTA_FLAG_SCALE_Q) != 0;
    for (kh = 0; kh < n_k_heads; kh++) {
        size_t key_base = (size_t)kh * (size_t)key_dim;

        // Нормировка одна на key-голову: все её value-головы видят тот же k̂.
        gd_l2_row(q->f32 + key_base, key_dim, eps, qhat);
        if (scale_q) {
            double qs = 1.0 / sqrt((double)key_dim);

            for (dk = 0; dk < key_dim; dk++) qhat[dk] *= qs;
        }
        gd_l2_row(k->f32 + key_base, key_dim, eps, khat);
        for (gidx = 0; gidx < group; gidx++) {
            h = group_major ? (gidx * n_k_heads + kh) : (kh * group + gidx);
            alpha = exp((double)g_t->f32[h]);
            beta_head = gd_sigmoid((double)beta_t->f32[h]);
            state_base = (size_t)h * (size_t)key_dim * (size_t)value_dim;

            // u[dv] = Σ_dk S[dk,dv]·k̂[dk]   (u = k̂ᵀS)
            for (dv = 0; dv < value_dim; dv++) u[dv] = 0.0;
            for (dk = 0; dk < key_dim; dk++) {
                double k_value = khat[dk];
                const float *row;

                if (k_value == 0.0) continue;
                row = state->f32 + state_base
                    + (size_t)dk * (size_t)value_dim;
                for (dv = 0; dv < value_dim; dv++)
                    u[dv] += (double)row[dv] * k_value;
            }
            // γ = v − α·u
            for (dv = 0; dv < value_dim; dv++)
                gamma[dv] = (double)v->f32[(size_t)h * (size_t)value_dim + dv]
                          - alpha * u[dv];
            // S_t = α·S_{t-1} + β·γ·k̂ᵀ; состояние — f32 сразу, как в эталоне.
            for (dk = 0; dk < key_dim; dk++) {
                double k_value = khat[dk];
                float *row = state->f32 + state_base
                           + (size_t)dk * (size_t)value_dim;

                for (dv = 0; dv < value_dim; dv++)
                    row[dv] = (float)(alpha * (double)row[dv]
                                      + beta_head * gamma[dv] * k_value);
            }
            // o = S_t·q̂ — уже по обновлённому состоянию.
            for (dv = 0; dv < value_dim; dv++) u[dv] = 0.0;
            for (dk = 0; dk < key_dim; dk++) {
                double q_value = qhat[dk];
                const float *row;

                if (q_value == 0.0) continue;
                row = state->f32 + state_base
                    + (size_t)dk * (size_t)value_dim;
                for (dv = 0; dv < value_dim; dv++)
                    u[dv] += (double)row[dv] * q_value;
            }
            // Выходной RMS-гейт: y = o/rms(o)·norm_w·silu(z), rms по Dv.
            {
                double mean_square = 0.0, denominator;

                for (dv = 0; dv < value_dim; dv++)
                    mean_square += u[dv] * u[dv];
                mean_square /= (double)value_dim;
                denominator = mean_square + eps;
                inverse = (denominator <= 0.0)
                        ? 0.0 : 1.0 / sqrt(denominator);
            }
            for (dv = 0; dv < value_dim; dv++)
                out->f32[(size_t)h * (size_t)value_dim + dv] = (float)(
                    u[dv] * inverse * (double)norm_t->f32[dv]
                    * gd_silu((double)z_t->f32[(size_t)h * (size_t)value_dim
                                               + dv]));
        }
    }
    free(scratch);
    return VTM_OK;
}

// --- SAMP ------------------------------------------------------------------
//
// imm — номер стратегии (см. vtm.h):
//   0 VTM_SAMP_ARGMAX      — жадный argmax, ровно как в v0.1;
//   1 VTM_SAMP_TEMPERATURE — p = softmax(logits / temperature);
//   2 VTM_SAMP_TOPK        — температура, затем top_k старших;
//   3 VTM_SAMP_TOPP        — температура, затем ядро с суммой >= top_p.
// imm вне 0..3 — VTM_E_UNSUPPORTED (конвенция «imm/1000 = температура» из
// старого Python-эталона не поддерживается, см. docs/vtm.md).
//
// Параметры — из меты контейнера: temperature, top_k, top_p,
// repetition_penalty, repetition_window, sample_seed (vtm.h). Штраф за
// повторы действует во всех стратегиях и применяется до температуры: если
// токен встретился среди последних repetition_window сгенерированных, его
// логит делится на penalty (>0) или умножается на неё (<=0); повтор внутри
// окна штрафуется один раз — как в CTRL.
//
// ГПСЧ — xorshift64* с засевом splitmix64. Алгоритм зафиксирован в
// docs/vtm.md и повторён в tools/vtm_ref.py побитово: один сэмпл без
// перехода в argmax потребляет ровно одно 64-битное число, поэтому C и
// Python при одном seed дают одну и ту же последовательность токенов.
// Всё, от чего зависит выбор, считается в double — как в Python-эталоне.

// Кандидат: логит после штрафа и его токен. Порядок — по значению (убывание),
// при равенстве — по индексу (возрастание). Это ровно тот порядок, который
// задавал прежний qsort-компаратор: он виден снаружи, потому что сумма весов
// накапливается по убыванию, а от порядка сложений зависят последние биты
// (паритет C↔Python с tools/vtm_ref.py, задача 0051).
typedef struct {
    double   value;     // логит после штрафа (-0.0 приведён к +0.0)
    uint32_t index;     // токен
} samp_cand;

// x стоит в отсортированном массиве раньше y?
static int samp_before(const samp_cand *x, const samp_cand *y) {
    if (x->value > y->value) return 1;
    if (x->value < y->value) return 0;
    return x->index < y->index;
}

// Ключ сортировки: uint64, числовой порядок double становится лексикографи-
// ческим. Для убывания ключ инвертирован, поэтому обычный LSD-radix даёт
// «по убыванию значения»; равенство значений сохраняет исходный порядок
// индексов (radix устойчив, массив заполняется по возрастанию индекса).
static uint64_t samp_sort_key(double value) {
    uint64_t bits;
    memcpy(&bits, &value, sizeof bits);
    if (bits & 0x8000000000000000ull) bits = ~bits;
    else bits |= 0x8000000000000000ull;
    return ~bits;
}

// Сортировка вставками — для малых n и малого top-k: там она дешевле
// radix (у того на каждый проход приходится обнуление таблицы счётчиков).
static void samp_insertion_sort(samp_cand *a, uint32_t n) {
    uint32_t i;
    for (i = 1; i < n; i++) {
        samp_cand cur = a[i];
        uint32_t j = i;
        while (j > 0 && samp_before(&cur, &a[j - 1])) {
            a[j] = a[j - 1];
            j--;
        }
        a[j] = cur;
    }
}

// LSD-radix: линейное время вместо n·log n у qsort — это и есть основной
// выигрыш задачи 0059 на словаре 150k. Компаратор не нужен вовсе, а
// устойчивость проходов сохраняет порядок индексов внутри равных значений.
// Разрядность — параметр: 16 бит (4 прохода, счётчики 256 КБ из буфера
// машины) для больших словарей и 11 бит (6 проходов, 8 КБ на стеке) для
// маленьких, где 256 КБ на каждую машину были бы дороже самой сортировки.
// by_index: устойчивая сортировка по возрастанию индекса (нужна только
// префиксу top-k, см. samp_radix_sort_prefix); иначе — по значению.
static void samp_radix_sort_bits(samp_cand *a, samp_cand *tmp, uint32_t n,
                                 uint32_t *count, unsigned bits,
                                 int by_index) {
    const uint32_t size = 1u << bits;
    const uint32_t mask = size - 1u;
    const unsigned width = by_index ? 32u : 64u;
    const unsigned passes = (width + bits - 1u) / bits;
    unsigned pass;
    uint32_t i;
    samp_cand *src = a, *dst = tmp;

    for (pass = 0; pass < passes; pass++) {
        unsigned shift = pass * bits;
        memset(count, 0, (size_t)size * sizeof *count);
        for (i = 0; i < n; i++) {
            uint64_t key = by_index ? (uint64_t)src[i].index
                                    : samp_sort_key(src[i].value);
            count[(key >> shift) & mask]++;
        }
        {
            uint32_t sum = 0;
            for (i = 0; i < size; i++) {
                uint32_t c = count[i];
                count[i] = sum;
                sum += c;
            }
        }
        for (i = 0; i < n; i++) {
            uint64_t key = by_index ? (uint64_t)src[i].index
                                    : samp_sort_key(src[i].value);
            dst[count[(key >> shift) & mask]++] = src[i];
        }
        {
            samp_cand *t = src;
            src = dst;
            dst = t;
        }
    }
    if (src != a) memcpy(a, src, (size_t)n * sizeof *a);
}

#define SAMP_RADIX_SMALL_BITS 11u
#define SAMP_RADIX_SMALL_SIZE (1u << SAMP_RADIX_SMALL_BITS)

// Полный порядок: значение по убыванию, равные — по возрастанию индекса.
// Массив заполняется в порядке индексов, поэтому устойчивый radix по
// значению сразу даёт нужный порядок равных.
static void samp_radix_sort(vtm_t *m, samp_cand *a, samp_cand *tmp, uint32_t n) {
    if (n < 2) return;
    if (m->samp_count) {
        samp_radix_sort_bits(a, tmp, n, m->samp_count, 16u, 0);
    } else {
        uint32_t count[SAMP_RADIX_SMALL_SIZE];
        samp_radix_sort_bits(a, tmp, n, count, SAMP_RADIX_SMALL_BITS, 0);
    }
}

// Порядок префикса, отобранного quickselect: тот же (значение по убыванию,
// равные — по возрастанию индекса). Quickselect перемешивает равные
// значения, поэтому сначала устойчиво сортируем по индексу, а затем
// устойчиво по значению — сложение двух устойчивых сортировок даёт
// (значение, индекс). Без первой фазы равные логиты встали бы произвольно.
static void samp_radix_sort_prefix(vtm_t *m, samp_cand *a, samp_cand *tmp,
                                   uint32_t n) {
    if (n < 2) return;
    if (m->samp_count) {
        samp_radix_sort_bits(a, tmp, n, m->samp_count, 16u, 1);
        samp_radix_sort_bits(a, tmp, n, m->samp_count, 16u, 0);
    } else {
        uint32_t count[SAMP_RADIX_SMALL_SIZE];
        samp_radix_sort_bits(a, tmp, n, count, SAMP_RADIX_SMALL_BITS, 1);
        samp_radix_sort_bits(a, tmp, n, count, SAMP_RADIX_SMALL_BITS, 0);
    }
}

// Разбиение Ломуто: a[p] встаёт на своё место в полном порядке, слева —
// меньшие, справа — большие. Медиана из трёх снимает худший случай на
// отсортированных данных.
static uint32_t samp_partition(samp_cand *a, uint32_t lo, uint32_t hi) {
    uint32_t mid = lo + (hi - lo) / 2u, i, p = lo;
    samp_cand pv, t;

    if (samp_before(&a[mid], &a[lo])) { t = a[mid]; a[mid] = a[lo]; a[lo] = t; }
    if (samp_before(&a[hi - 1], &a[mid])) {
        t = a[hi - 1]; a[hi - 1] = a[mid]; a[mid] = t;
    }
    if (samp_before(&a[mid], &a[lo])) { t = a[mid]; a[mid] = a[lo]; a[lo] = t; }
    pv = a[lo];
    for (i = lo + 1; i < hi; i++) {
        if (samp_before(&a[i], &pv)) {
            p++;
            if (p != i) { t = a[p]; a[p] = a[i]; a[i] = t; }
        }
    }
    if (p != lo) { t = a[lo]; a[lo] = a[p]; a[p] = t; }
    return p;
}

// Частичный отбор: в a[0..k) — k старших кандидатов (порядок внутри любой).
// Число раундов ограничено: на патологии уходим в полную radix-сортировку,
// чтобы не поймать квадратичное время.
static void samp_select_prefix(vtm_t *m, samp_cand *a, samp_cand *tmp,
                               uint32_t n, uint32_t k) {
    uint32_t lo = 0, hi = n, rounds = 0, max_rounds = 64;

    while (lo < k && hi - lo > 1) {
        uint32_t p;
        if (++rounds > max_rounds) {
            samp_radix_sort(m, a, tmp, n);
            return;
        }
        p = samp_partition(a, lo, hi);
        if (p >= k) hi = p;
        else lo = p + 1;
    }
}

// splitmix64 — только для засева xorshift64*.
static uint64_t samp_mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

static uint64_t samp_rng_next(vtm_t *m) {
    uint64_t x = m->samp_rng;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    m->samp_rng = x;
    return x * 0x2545F4914F6CDD1Dull;
}

// Равномерное [0,1): 53 старших бита (как double(random())).
static double samp_uniform(vtm_t *m) {
    return (double)(samp_rng_next(m) >> 11) * (1.0 / 9007199254740992.0);
}

// --- параметры из меты -----------------------------------------------------
//
// Свой маленький сканер, а не загрузчик: loader.c вне зоны задачи, а мета —
// тот же JSON, что уже лежит в машине. Ключ ищется на любом уровне
// вложенности, при нескольких вхождениях побеждает минимальная глубина
// (как у rope_theta в загрузчике). Числа читает strtod; мусор — дефолт.

static size_t samp_skip_ws(const char *s, size_t i, size_t n) {
    while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n'
                     || s[i] == '\r'))
        i++;
    return i;
}

static int samp_meta_number(const char *json, const char *key, double *out) {
    size_t n, i = 0, klen = strlen(key);
    int depth = 0, best_depth = 0, found = 0;
    double best = 0.0;

    if (!json || !json[0]) return 0;
    n = strlen(json);
    while (i < n) {
        char c = json[i];
        if (c == '"') {
            size_t start = i + 1;
            int esc = 0, closed = 0;
            i = start;
            while (i < n) {
                if (esc) { esc = 0; i++; continue; }
                if (json[i] == '\\') { esc = 1; i++; continue; }
                if (json[i] == '"') { closed = 1; break; }
                i++;
            }
            if (closed && i - start == klen
                && memcmp(json + start, key, klen) == 0) {
                size_t j = samp_skip_ws(json, i + 1, n);
                if (j < n && json[j] == ':') {
                    char *end = NULL;
                    double v;
                    j = samp_skip_ws(json, j + 1, n);
                    v = strtod(json + j, &end);
                    if (end && end != json + j
                        && (!found || depth < best_depth)) {
                        best = v;
                        best_depth = depth;
                        found = 1;
                    }
                }
            }
            i = closed ? i + 1 : n;
            continue;
        }
        if (c == '{' || c == '[') depth++;
        else if ((c == '}' || c == ']') && depth > 0) depth--;
        i++;
    }
    if (found && out) *out = best;
    return found;
}

static void samp_params_from_meta(const vtm_t *m, vtm_sampling *p) {
    const char *json = vtm_meta_json(m);
    double v;

    p->temperature = VTM_DEFAULT_TEMPERATURE;
    p->top_k = 0;
    p->top_p = VTM_DEFAULT_TOP_P;
    p->repetition_penalty = VTM_DEFAULT_REPETITION_PENALTY;
    p->repetition_window = VTM_DEFAULT_REPETITION_WINDOW;
    p->sample_seed = 0;
    p->has_seed = 0;

    if (samp_meta_number(json, "temperature", &v)) {
        if (isnan(v) || v < 0.0) p->temperature = 0.0;   // мусор/минус — жадно
        else if (v > 1e6) p->temperature = 1e6;
        else p->temperature = v;
    }
    if (samp_meta_number(json, "top_k", &v)) {
        if (!(v > 0.0)) p->top_k = 0;
        else if (v > 1e9) p->top_k = 1000000000;
        else p->top_k = (int)v;
    }
    if (samp_meta_number(json, "top_p", &v)) {
        if (isnan(v)) p->top_p = VTM_DEFAULT_TOP_P;
        else if (v <= 0.0) p->top_p = 0.0;
        else if (v >= 1.0) p->top_p = 1.0;
        else p->top_p = v;
    }
    if (samp_meta_number(json, "repetition_penalty", &v)) {
        if (isnan(v) || v <= 0.0)
            p->repetition_penalty = VTM_DEFAULT_REPETITION_PENALTY;
        else if (v > 1e6) p->repetition_penalty = 1e6;
        else p->repetition_penalty = v;
    }
    if (samp_meta_number(json, "repetition_window", &v)) {
        if (!(v > 0.0)) p->repetition_window = 0;
        else if (v > (double)VTM_MAX_REPETITION_WINDOW)
            p->repetition_window = VTM_MAX_REPETITION_WINDOW;
        else p->repetition_window = (int)v;
    }
    if (samp_meta_number(json, "sample_seed", &v) && isfinite(v)
        && v >= 0.0 && v < 9007199254740992.0) {
        p->sample_seed = (uint64_t)v;
        p->has_seed = 1;
    }
}

int vtm_sampling_params(const vtm_t *m, vtm_sampling *out) {
    vtm_sampling p;
    if (!m) return 0;
    samp_params_from_meta(m, &p);
    if (out) *out = p;
    return vtm_meta_present(m) ? 1 : 0;
}

// --- состояние сэмплера ----------------------------------------------------

static void samp_state_seed(vtm_t *m) {
    m->samp_rng = samp_mix64(m->samp_seed ^ 0x9E3779B97F4A7C15ull);
    if (m->samp_rng == 0) m->samp_rng = 0x2545F4914F6CDD1Dull;
    m->samp_hist_len = 0;
    m->samp_hist_head = 0;
}

// Следующее поколение меток окна повторов. Ноль зарезервирован под «метки
// недействительны» (блок только выделен или освобождён), поэтому живое
// поколение всегда >= 1. Метки с меньшим поколением безопасны: сравнение с
// текущим их не узнаёт. Переполнение счётчика чистит метки — иначе старое
// значение снова стало бы «своим».
static uint32_t samp_stamp_next_gen(vtm_t *m) {
    uint32_t gen = m->samp_stamp_gen + 1u;

    if (gen == 0u || m->samp_stamp_gen == 0u) {
        if (m->samp_stamp)
            memset(m->samp_stamp, 0,
                   (size_t)m->samp_buf_cap * sizeof *m->samp_stamp);
        gen = 1u;
    }
    m->samp_stamp_gen = gen;
    return gen;
}

// Явный сброс состояния SAMP; вызывать из vtm_reset() (loader.c).
// Пока загрузчик этого не делает, op_samp() замечает сброс сам — по
// счётчику vtm_generated(), поэтому поведение одинаково в обоих случаях.
void vtm_samp_reset(vtm_t *m) {
    if (!m) return;
    m->samp_prev_generated = 0;
    if (m->samp_ready) samp_state_seed(m);
    // Метки окна не должны пережить сброс: сдвигаем поколение.
    if (m->samp_stamp) (void)samp_stamp_next_gen(m);
}

// Вызывается в начале каждого SAMP: ленивая инициализация параметров и
// распознавание vtm_reset() по счётчику сгенерированных токенов.
static void samp_state_begin(vtm_t *m) {
    vtm_sampling p;

    if (m->samp_ready) {
        if (m->samp_prev_generated > m->generated) samp_state_seed(m);
        return;
    }
    samp_params_from_meta(m, &p);
    // Рантайм-переопределение сэмплинга: параметры обычно зашиты в мету при
    // компиляции, но для экспериментов с температурой пересобирать 3B-контейнер
    // (2,2 ГиБ) каждой попыткой — минуты. Переменные окружения дают ручку без
    // пересборки: VTM_TEMPERATURE, VTM_TOP_P, VTM_REP_PENALTY, VTM_TOP_K.
    {
        const char *env = getenv("VTM_TEMPERATURE");
        if (env && *env) p.temperature = atof(env);
        env = getenv("VTM_TOP_P");
        if (env && *env) p.top_p = atof(env);
        env = getenv("VTM_TOP_K");
        if (env && *env) p.top_k = atoi(env);
        env = getenv("VTM_REP_PENALTY");
        if (env && *env) p.repetition_penalty = atof(env);
    }
    m->samp_temperature = p.temperature;
    m->samp_top_k = p.top_k;
    m->samp_top_p = p.top_p;
    m->samp_repetition_penalty = p.repetition_penalty;
    m->samp_repetition_window = p.repetition_window;
    m->samp_seed = p.sample_seed;
    m->samp_ready = 1;
    samp_state_seed(m);
}

static void samp_hist_push(vtm_t *m, int token) {
    m->samp_hist[m->samp_hist_head] = token;
    m->samp_hist_head = (m->samp_hist_head + 1) % VTM_MAX_REPETITION_WINDOW;
    if (m->samp_hist_len < VTM_MAX_REPETITION_WINDOW) m->samp_hist_len++;
}

static int samp_hist_has(const vtm_t *m, uint32_t token) {
    int k, lim = m->samp_repetition_window;
    if (lim > m->samp_hist_len) lim = m->samp_hist_len;
    for (k = 0; k < lim; k++) {
        int idx = m->samp_hist_head - 1 - k;
        if (idx < 0) idx += VTM_MAX_REPETITION_WINDOW;
        if (m->samp_hist[idx] == (int)token) return 1;
    }
    return 0;
}

static int samp_penalty_active(const vtm_t *m) {
    return m->samp_repetition_penalty != VTM_DEFAULT_REPETITION_PENALTY
        && m->samp_repetition_window > 0
        && m->samp_hist_len > 0;
}

static double samp_penalized(const vtm_t *m, uint32_t token, double value) {
    if (!samp_penalty_active(m) || !samp_hist_has(m, token)) return value;
    return value > 0.0 ? value / m->samp_repetition_penalty
                       : value * m->samp_repetition_penalty;
}

// --- буфер кандидатов (задача 0059) ---------------------------------------
//
// Прежний код на каждый SAMP делал malloc под весь словарь (для Qwen 150k —
// ~3,6 МБ) и free в конце. Теперь блок живёт в машине: первое выделение,
// дальше только переиспользование; растём, если словарь оказался больше.
// Раскладка блока (выравнивание сохраняется, malloc даёт ≥16 байт):
//     [cand n × 16][tmp n × 16][stamp n × 4][счётчики radix 256 КБ]
// tmp нужен radix-сортировке, а после неё играет роль массива весов w
// (8n ≤ 16n), поэтому отдельного массива весов нет.
//
// Счётчики radix для большого словаря 16-битные (256 КБ): на 150k это четыре
// прохода вместо шести и вдвое меньше времени. Мелкому словарю они были бы
// дороже самой сортировки — там radix работает на 11 битах со стеком, а блок
// машины остаётся маленьким.
#define SAMP_BIG_VOCAB 4096u
#define SAMP_RADIX_COUNT 65536u

static int samp_buf_ensure(vtm_t *m, uint32_t n, uint32_t ins, vtm_status *st) {
    size_t base, bytes;
    void *p;

    if (m->samp_buf && m->samp_buf_cap >= n) return 1;
    base = (size_t)n * (2u * sizeof(samp_cand) + sizeof(uint32_t));
    bytes = base + (n >= SAMP_BIG_VOCAB
                    ? (size_t)SAMP_RADIX_COUNT * sizeof(uint32_t) : 0u);
    p = realloc(m->samp_buf, bytes);
    if (!p) {
        *st = fail(m, ins, VTM_E_NOMEM,
                   "SAMP: нет памяти под %u логитов (%lu байт)",
                   (unsigned)n, (unsigned long)bytes);
        return 0;
    }
    m->samp_buf = p;
    m->samp_buf_cap = n;
    m->samp_buf_bytes = bytes;
    m->samp_buf_allocs++;
    m->samp_w = (double *)(void *)((samp_cand *)p + n);
    m->samp_stamp = (uint32_t *)(void *)((uint8_t *)p
                                         + (size_t)n * 2u * sizeof(samp_cand));
    m->samp_count = (n >= SAMP_BIG_VOCAB)
        ? (uint32_t *)(void *)((uint8_t *)p + base) : NULL;
    // Блок приходит из malloc/realloc, а не из calloc, и после vtm_samp_free()
    // (его зовёт vtm_free()) та же память может достаться следующей машине с
    // метками прошлой. Обнуляем метки один раз на выделение: O(n), зато
    // дальше проверка — одно сравнение. Поколение стартует с 1: ноль — это
    // «метки недействительны», иначе нулевые метки выглядели бы как свои.
    memset(m->samp_stamp, 0, (size_t)n * sizeof *m->samp_stamp);
    m->samp_stamp_gen = 1;
    return 1;
}

void vtm_samp_free(vtm_t *m) {
    if (!m) return;
    free(m->samp_buf);
    m->samp_buf = NULL;
    m->samp_w = NULL;
    m->samp_stamp = NULL;
    m->samp_count = NULL;
    m->samp_buf_cap = 0;
    m->samp_buf_bytes = 0;
    m->samp_stamp_gen = 0;
}

size_t vtm_samp_alloc_count(const vtm_t *m) {
    return m ? m->samp_buf_allocs : 0;
}

size_t vtm_samp_buffer_bytes(const vtm_t *m) {
    return m ? m->samp_buf_bytes : 0;
}

// Тест-хук (задача 0051): сымитировать блок, доставшийся от прошлой машины.
// Заполняет все метки значением gen и сбрасывает счётчик поколений в 0 —
// ровно то состояние, в котором оказывается свежая машина на грязной памяти
// (malloc после vtm_samp_free). Норма: первый же SAMP метки чистит, поэтому
// ни один «чужой» токен не получает штраф.
void vtm_samp_poison_stamps(vtm_t *m, uint32_t gen) {
    uint32_t i;

    if (!m || !m->samp_stamp) return;
    for (i = 0; i < m->samp_buf_cap; i++) m->samp_stamp[i] = gen;
    m->samp_stamp_gen = 0;
}

// Метки окна повторов: поколение вместо линейного поиска по кольцу.
// Прежний samp_hist_has() на каждый токен пробегал до 256 записей истории —
// на словаре 150k это 38 млн сравнений на токен. Теперь окно один раз
// помечается в stamp[], а проверка — одно сравнение.
// Возвращает 1, если метки проставлены (штраф активен и буфер есть).
static int samp_stamp_fill(vtm_t *m, uint32_t n) {
    uint32_t gen;
    int k, lim;

    if (!samp_penalty_active(m)) return 0;
    if (!m->samp_buf || m->samp_buf_cap < n || !m->samp_stamp) return 0;
    // Метки обязаны быть чистыми перед первым использованием: блок приходит
    // из malloc/realloc, и в «мусоре» может лежать значение, равное новому
    // поколению, — тогда невинный токен получил бы штраф. samp_buf_ensure()
    // чистит их при выделении, helper страхует состояния «поколение 0»
    // (переиспользованная/испорченная память) и переполнение счётчика.
    gen = samp_stamp_next_gen(m);
    lim = m->samp_repetition_window;
    if (lim > m->samp_hist_len) lim = m->samp_hist_len;
    for (k = 0; k < lim; k++) {
        int idx = m->samp_hist_head - 1 - k;
        int token;
        if (idx < 0) idx += VTM_MAX_REPETITION_WINDOW;
        token = m->samp_hist[idx];
        // Токен из прошлого словаря может быть >= n: он не может совпасть
        // ни с одним j < n, поэтому просто не помечаем.
        if (token >= 0 && (uint32_t)token < n) m->samp_stamp[token] = gen;
    }
    return 1;
}

// Штраф по готовым меткам (samp_stamp_fill); token < n ≤ samp_buf_cap.
static double samp_penalized_stamped(const vtm_t *m, uint32_t token,
                                     double value) {
    if (m->samp_stamp[token] != m->samp_stamp_gen) return value;
    return value > 0.0 ? value / m->samp_repetition_penalty
                       : value * m->samp_repetition_penalty;
}

// Жадный argmax — байт-в-байт как в v0.1, если штраф выключен.
// stamped: метки окна уже проставлены (тогда штраф ищется за O(1)).
static int samp_greedy(const vtm_t *m, const float *v, uint32_t n, int stamped) {
    int best_i = 0;
    double best = (double)v[0];
    uint32_t j;

    if (samp_penalty_active(m)) {
        best = stamped ? samp_penalized_stamped(m, 0, best)
                       : samp_penalized(m, 0, best);
    }
    for (j = 1; j < n; j++) {
        double value = (double)v[j];
        if (samp_penalty_active(m)) {
            value = stamped ? samp_penalized_stamped(m, j, value)
                            : samp_penalized(m, j, value);
        }
        if (value > best) {
            best = value;
            best_i = (int)j;
        }
    }
    return best_i;
}

// Температура/top-k/top-p и одно случайное число.
//
// Порядок кандидатов — по убыванию логита (при равенстве по возрастанию
// индекса), потому что веса накапливаются именно в нём, и от порядка
// сложений зависят последние биты. Полная сортировка нужна только там, где
// сумма идёт по всему словарю (temperature и top-p); для top-k достаточно
// отобрать k старших. Поэтому вместо qsort: quickselect (+ вставки на малом
// k) для top-k и линейная LSD-radix — там, где порядок нужен целиком.
static vtm_status samp_sample(vtm_t *m, uint32_t ins, const float *v, uint32_t n,
                              int strategy, int *token) {
    samp_cand *cand, *tmp;
    double *w;
    uint32_t j, kept = n;
    double top = -INFINITY, total = 0.0, upto, acc, u;
    double temperature = m->samp_temperature;
    int penalty = samp_penalty_active(m);
    int stamped, best_i = 0;
    vtm_status st;

    if (!samp_buf_ensure(m, n, ins, &st)) return st;
    cand = (samp_cand *)m->samp_buf;
    tmp = cand + n;
    w = m->samp_w;
    stamped = samp_stamp_fill(m, n);

    for (j = 0; j < n; j++) {
        double value = (double)v[j];
        if (isnan(value)) value = -INFINITY;
        if (penalty) {
            value = stamped ? samp_penalized_stamped(m, j, value)
                            : samp_penalized(m, j, value);
        }
        // -0.0 и +0.0 численно равны, а ключ radix у них разный: приводим к
        // +0.0, чтобы равные значения упорядочивались по индексу, как в
        // прежнем компараторе.
        if (value == 0.0) value = 0.0;
        cand[j].value = value;
        cand[j].index = j;
        if (value > top) {
            top = value;
            best_i = (int)j;
        }
    }
    *token = best_i;
    if (!isfinite(top)) {          // все логиты -inf/NaN — как argmax по ним
        return VTM_OK;
    }

    if (strategy == VTM_SAMP_TOPK && m->samp_top_k > 0
        && (uint32_t)m->samp_top_k < kept) {
        kept = (uint32_t)m->samp_top_k;
        samp_select_prefix(m, cand, tmp, n, kept);
        if (kept <= 64) samp_insertion_sort(cand, kept);
        else samp_radix_sort_prefix(m, cand, tmp, kept);
    } else if (n <= 64) {
        samp_insertion_sort(cand, n);
    } else {
        samp_radix_sort(m, cand, tmp, n);
    }
    for (j = 0; j < kept; j++) {
        w[j] = exp((cand[j].value - top) / temperature);
        total += w[j];
    }
    if (strategy == VTM_SAMP_TOPP && m->samp_top_p < 1.0 && total > 0.0) {
        double need = m->samp_top_p * total;
        upto = 0.0;
        for (j = 0; j < kept; j++) {
            upto += w[j];
            if (upto >= need) { kept = j + 1; break; }
        }
        total = 0.0;
        for (j = 0; j < kept; j++) total += w[j];
    }
    if (total > 0.0 && isfinite(total)) {
        u = samp_uniform(m) * total;
        acc = 0.0;
        for (j = 0; j < kept; j++) {
            acc += w[j];
            if (acc >= u) { *token = (int)cand[j].index; break; }
        }
        if (j >= kept) *token = (int)cand[kept - 1].index;
    }
    return VTM_OK;
}

static vtm_status op_samp(vtm_t *m, uint32_t ins, const vtm_instr *in,
                          vtm_emit_fn emit, void *user, int *stop) {
    vtm_status st;
    const vtm_tensor *logits;
    const vtm_tensor *tok = NULL;
    uint32_t n;
    // token инициализируем явно: gcc с -Wmaybe-uninitialized не видит запись
    // через указатель внутри samp_sample и валит сборку. Значение перезапишется
    // на любом успешном пути; ноль — безопасный «первый токен» для страховки.
    int strategy, token = 0, greedy;

    *stop = 0;
    logits = need(m, in->a, ins, "a (logits)", &st);
    if (!logits) return st;
    if ((st = req_f32(m, logits, ins, "a (logits)")) != VTM_OK) return st;
    if (in->imm < VTM_SAMP_ARGMAX || in->imm > VTM_SAMP_TOPP)
        return fail(m, ins, VTM_E_UNSUPPORTED,
                    "SAMP: стратегия imm=%d не реализована (0..3)",
                    (int)in->imm);
    n = logits->n_elements;
    if (n == 0)
        return fail(m, ins, VTM_E_SHAPE, "SAMP: пустые логиты");
    if (getenv("VTM_GRAPH_DUMP")) {
        uint32_t i, best = 0;
        float mx = logits->f32[0];
        for (i = 1; i < n; i++)
            if (logits->f32[i] > mx) { mx = logits->f32[i]; best = i; }
        fprintf(stderr, "VTM: samp dump: n=%u max=%g argmax=%u первый: "
                "%g %g %g %g %g\n", n, (double)mx, best,
                (double)logits->f32[0], (double)logits->f32[1],
                (double)logits->f32[2], (double)logits->f32[3],
                (double)logits->f32[4]);
        {
            uint32_t ti, shown = 0;
            for (ti = 0; ti < m->n_tensors && shown < 8; ti++) {
                const vtm_tensor *t = &m->tensors[ti];
                uint32_t k;
                if (t->kind != VTM_TENSOR_F32 || !t->f32
                    || t->n_elements == 0)
                    continue;
                for (k = 0; k < t->n_elements; k++) {
                    if (isnan(t->f32[k]) || isinf(t->f32[k])) {
                        uint32_t q;
                        fprintf(stderr, "VTM: dump tensor %u (n=%u):",
                                ti, (unsigned)t->n_elements);
                        for (q = 0; q < t->n_elements && q < 4; q++)
                            fprintf(stderr, " %g", (double)t->f32[q]);
                        fprintf(stderr, "\n");
                        shown++;
                        break;
                    }
                }
            }
        }
    }
    if (in->dst != VTM_NO_TENSOR) {
        tok = need(m, in->dst, ins, "dst (token)", &st);
        if (!tok) return st;
        if ((st = req_f32(m, tok, ins, "dst (token)")) != VTM_OK) return st;
        if (tok->n_elements < 1)
            return fail(m, ins, VTM_E_SHAPE,
                        "SAMP: dst должен содержать хотя бы 1 элемент");
    }

    strategy = (int)in->imm;
    samp_state_begin(m);

    // Переходы в детерминированный argmax: стратегия 0, температура 0,
    // top-k == 1, top-p <= 0. Именно они дают побитовый детерминизм.
    greedy = strategy == VTM_SAMP_ARGMAX
          || (strategy == VTM_SAMP_TEMPERATURE && m->samp_temperature <= 0.0)
          || (strategy == VTM_SAMP_TOPK
              && (m->samp_temperature <= 0.0 || m->samp_top_k == 1))
          || (strategy == VTM_SAMP_TOPP
              && (m->samp_temperature <= 0.0 || m->samp_top_p <= 0.0));
    if (greedy) {
        // Метки окна нужны и argmax'у со штрафом: иначе на каждый токен
        // пробегается вся история. Буфер выделяется только при активном
        // штрафе — чистый argmax остаётся без выделений вовсе.
        int stamped = 0;
        if (samp_penalty_active(m)) {
            vtm_status bst = VTM_OK;
            if (samp_buf_ensure(m, n, ins, &bst)) stamped = samp_stamp_fill(m, n);
        }
        token = samp_greedy(m, logits->f32, n, stamped);
    } else if ((st = samp_sample(m, ins, logits->f32, n, strategy,
                                 &token)) != VTM_OK) {
        return st;
    }

    if (tok) tok->f32[0] = (float)token;
    samp_hist_push(m, token);
    m->generated++;
    m->samp_prev_generated = m->generated;
    if (emit && emit(user, token, m->position) != 0) *stop = 1;
    return VTM_OK;
}

// --- кэш префикса (задача 0081) --------------------------------------------
//
// Зачем не копия K/V. K/V префикса и так лежат в KV-тензорах машины (их пишет
// KVW), поэтому копировать их незачем: достаточно знать, что текущее
// состояние соответствует прогону ids[0..len). Всё остальное, что переживает
// vtm_run(), — позиция, счётчик сгенерированных и состояние сэмплера —
// снимается в поля машины и восстанавливается при попадании. Так запрос с тем
// же префиксом (системный промпт) и другим хвостом не пересчитывает префикс,
// а результат остаётся побитово тем же, что у полного прогона.
//
// Почему хеш, а не копия ids. Копия ids потребовала бы либо фиксированного
// предела длины префикса, либо malloc, который vtm_free() (loader.c, вне зоны
// задачи) не освободит. SHA-256 от ids — 32 байта в машине и полная гарантия:
// совпадение двух разных префиксов по 256-битному хешу это 2^-256, а цена
// (один проход по n·4 байтам) на фоне прогона модели не видна.
//
// Совместимость по состоянию. Попадание восстанавливает снимок, поэтому после
// vtm_run_cached() машина находится ровно в том же состоянии, что и после
// полного прогона тех же ids по одному токену: та же позиция, тот же счётчик,
// та же история и ГПСЧ сэмплера. На это опирается тест (побитовое сравнение).
static void cache_store(vtm_t *m, const int32_t *ids, int n) {
    vtm_sha256_ctx ctx;

    if (n <= 0) {
        m->cache_valid = 0;
        m->cache_len = 0;
        return;
    }
    vtm_sha256_init(&ctx);
    vtm_sha256_update(&ctx, ids, (size_t)n * sizeof *ids);
    vtm_sha256_final(&ctx, m->cache_digest);
    m->cache_len = n;
    m->cache_backend = m->backend;
    m->cache_generated = m->generated;
    m->cache_position = m->position;
    m->cache_input = m->input_token;
    m->cache_samp_ready = m->samp_ready;
    m->cache_samp_rng = m->samp_rng;
    m->cache_samp_seed = m->samp_seed;
    m->cache_samp_temperature = m->samp_temperature;
    m->cache_samp_top_k = m->samp_top_k;
    m->cache_samp_top_p = m->samp_top_p;
    m->cache_samp_repetition_penalty = m->samp_repetition_penalty;
    m->cache_samp_repetition_window = m->samp_repetition_window;
    m->cache_samp_prev_generated = m->samp_prev_generated;
    m->cache_samp_hist_len = m->samp_hist_len;
    m->cache_samp_hist_head = m->samp_hist_head;
    memcpy(m->cache_samp_hist, m->samp_hist, sizeof m->samp_hist);
    m->cache_valid = 1;
}

static void cache_restore(vtm_t *m) {
    m->position = m->cache_position;
    m->input_token = m->cache_input;
    m->generated = m->cache_generated;
    m->samp_ready = m->cache_samp_ready;
    m->samp_rng = m->cache_samp_rng;
    m->samp_seed = m->cache_samp_seed;
    m->samp_temperature = m->cache_samp_temperature;
    m->samp_top_k = m->cache_samp_top_k;
    m->samp_top_p = m->cache_samp_top_p;
    m->samp_repetition_penalty = m->cache_samp_repetition_penalty;
    m->samp_repetition_window = m->cache_samp_repetition_window;
    m->samp_prev_generated = m->cache_samp_prev_generated;
    m->samp_hist_len = m->cache_samp_hist_len;
    m->samp_hist_head = m->cache_samp_hist_head;
    memcpy(m->samp_hist, m->cache_samp_hist, sizeof m->samp_hist);
}

// Годен ли снимок для текущего состояния машины.
//
// Снимок кэша префикса (0081) хранит K/V в самих тензорах, а позицию,
// счётчик и сэмплер — в машине. Состояния CONV4/GDELTA (0176) в снимок не
// входят, а восстановить их из K/V нельзя. Поэтому для графа с такими
// операциями кэш префикса выключен: лучше посчитать заново, чем отдать
// неверное состояние. Полноценный снимок состояний — отдельная задача.
static int program_has_state(const vtm_t *m) {
    uint32_t i;

    for (i = 0; i < m->n_instr; i++) {
        uint8_t op = m->instr[i].opcode;

        if (op == VTM_OP_CONV4 || op == VTM_OP_GDELTA) return 1;
    }
    return 0;
}

static int cache_usable(const vtm_t *m) {
    if (!m->cache_valid || m->cache_len <= 0) return 0;
    if (program_has_state(m)) return 0;
    // Смена бэкенда (vtm_set_backend) — другой численный путь, K/V префикса
    // посчитаны не им. Модель сменить в одной машине нельзя: загрузка даёт
    // новую vtm_t, а у неё кэш пуст.
    if (m->backend != m->cache_backend) return 0;
    // vtm_reset() ставит input_token = -1; после прогона префикса он всегда
    // равен последнему токену (>= 0), поэтому -1 — надёжный признак сброса
    // даже для префикса из одного токена.
    if (m->input_token < 0 && m->cache_input >= 0) return 0;
    // Состояние ушло назад (vtm_reset, vtm_set_position): снимок относится к
    // более поздней точке, и восстанавливать его значило бы проигнорировать
    // сброс.
    if (m->generated < m->cache_generated) return 0;
    if (m->position < m->cache_position) return 0;
    return 1;
}

// Начинается ли ids[0..n) с кэшированного префикса.
static int cache_hit(vtm_t *m, const int32_t *ids, int n) {
    vtm_sha256_ctx ctx;
    uint8_t digest[32];

    if (!cache_usable(m)) return 0;
    if (m->cache_len > n) return 0;
    vtm_sha256_init(&ctx);
    vtm_sha256_update(&ctx, ids, (size_t)m->cache_len * sizeof *ids);
    vtm_sha256_final(&ctx, digest);
    return memcmp(digest, m->cache_digest, sizeof digest) == 0;
}

int vtm_cache_prefix_len(const vtm_t *m) {
    return (m && cache_usable(m)) ? m->cache_len : 0;
}

void vtm_cache_stats(const vtm_t *m, uint64_t *hits, uint64_t *misses) {
    if (hits) *hits = m ? m->cache_hits : 0;
    if (misses) *misses = m ? m->cache_misses : 0;
}

// Кэш префикса (0081) требует, чтобы снимок состояния совпадал с прогоном
// по токену побитово. Скалярные батчевые ядра этому соответствуют, а
// SIMD-ядра 0122 — нет (у них другой порядок f32-сложения, расхождение
// ≤1e-5), поэтому на SIMD кэш по умолчанию идёт прежним путём по токену. Это
// и обещает контракт vtm_run_batch в vtm.h («на SIMD — прежний путь по
// токену»).
//
// batch (задача 0180) — явный выбор хоста:
//   * 0 — прежний выбор: скаляр — пачка, SIMD — по токену (побитовый кэш);
//   * N > 0 — считать некэшированный хвост пачками не длиннее N на любом
//     бэкенде, включая SIMD и MoE-пачку 0179. На SIMD это осознанно
//     отступает от побитовости (≤1e-5): снимок кэша создаётся и
//     восстанавливается тем же батчевым путём, поэтому кэш остаётся
//     самосогласованным, а argmax и последовательность совпадают с
//     поштучным путём. Ровно это использует C-ABI: chat ходит с
//     cache_prefix == 1, и без пачки SIMD считал бы промпт по токену.
static vtm_status batch_sequential(vtm_t *m, const int32_t *ids, int n,
                                   int pos0);
static int batch_use_simd(const vtm_t *m);

// Окупается ли пачка в кэш-пути на этом графе и бэкенде (0180, 0189).
//
// У MoE — всегда: эксперт читается один раз на всех, кому он нужен (0179), и
// это главный выигрыш.
//
// У плотного графа на SIMD с весами Q4_K/Q6_K до 0189 пачка была не выгодна:
// батчевое ядро kind 6/7 разворачивало вес в f32 на пачку, а поштучный
// int8-dot на этой машине оказывался быстрее (замер: TTFT 9,3 с по токену
// против 11,4 с пачкой 128). С 0189 у пачки есть int8-dot GEMM
// (vtm_neon_qk_batch_i8): строка весов читается и распаковывается один раз на
// пачку, а арифметика побитово повторяет поштучный путь. Поэтому гейт «12
// токенов» снят для всех плотных графов: чем длиннее пачка, тем реже 2 ГиБ
// блоков читаются из файла (на машине с занятым page cache это разница в
// разы: 6,8 с на токен по токену против 0,8 с у пачки 16, 3B Q4_K), а
// фиксированный размер пачки теперь задаёт бюджет активаций (ниже).
//
// VTM_BATCH_DENSE=0 — вернуть прежнее поведение (по токену на SIMD),
// A/B-замер «до/после» на одном бинарнике.
static int dense_batch_enabled(void) {
    static int cached = -1;

    if (cached < 0) {
        const char *e = getenv("VTM_BATCH_DENSE");

        cached = !(e && *e && *e == '0');
    }
    return cached;
}

static int cache_batch_worthwhile(const vtm_t *m) {
    if (!batch_use_simd(m)) return 1;
    return dense_batch_enabled();
}

static vtm_status cache_run_tokens(vtm_t *m, const int32_t *ids, int n,
                                   int pos0, int batch) {
    if (batch <= 0 || !cache_batch_worthwhile(m)) {
        if (batch_use_simd(m)) return batch_sequential(m, ids, n, pos0);
        return vtm_run_batch(m, ids, n);
    }
    // Пачка из одного токена всё равно уходит в поштучный путь: у
    // vtm_run_batch на n == 1 накладные расходы на разметку пачки.
    if (batch == 1) return batch_sequential(m, ids, n, pos0);
    while (n > 0) {
        const int len = n < batch ? n : batch;
        const int pos = vtm_position(m);
        vtm_status st;

        // vtm_run_batch() оставляет позицию на последнем токене пачки;
        // следующая пачка начинается со следующей позиции (как если бы хост
        // выставлял её перед каждым вызовом).
        if (len == 1) return batch_sequential(m, ids, 1, pos);
        st = vtm_run_batch(m, ids, len);
        if (st != VTM_OK) return st;
        ids += len;
        n -= len;
        if (n > 0) vtm_set_position(m, vtm_position(m) + 1);
    }
    return VTM_OK;
}

// То же, что vtm_cache_prefix(), но с явным размером пачки (0180).
// В vtm.h не объявляется: это внутренняя точка входа C-ABI (api.c), а
// публичный заголовок ядра этой задачей не меняется. batch == 0 — прежнее
// поведение; batch > 0 — пачки и на SIMD (см. cache_run_tokens).
vtm_status vtm_cache_prefix_ex(vtm_t *m, const int32_t *ids, int n, int batch) {
    vtm_status st;

    if (!m) return VTM_E_ARG;
    if (n < 0 || (n > 0 && !ids)) return VTM_E_ARG;
    if (batch < 0) return VTM_E_ARG;
    if (!m->backend) m->backend = &vtm_backend_scalar_lut;
    // Префикс считается с чистого состояния: vtm_reset() обнуляет позицию,
    // счётчик и сбрасывает сэмплер (лениво, на первом SAMP), поэтому прогон
    // префикса здесь побитово равен прогону тех же ids у хоста.
    vtm_reset(m);
    m->cache_valid = 0;
    // Прогон префикса пачкой (0112, 0180).
    st = cache_run_tokens(m, ids, n, 0, batch);
    if (st != VTM_OK) return st;
    cache_store(m, ids, n);
    return VTM_OK;
}

vtm_status vtm_cache_prefix(vtm_t *m, const int32_t *ids, int n) {
    return vtm_cache_prefix_ex(m, ids, n, 0);
}

// То же, что vtm_run_cached(), но с явным размером пачки (0180): на промахе
// весь промпт, на попадании — только хвост после кэшированного префикса.
vtm_status vtm_run_cached_ex(vtm_t *m, const int32_t *ids, int n, int batch) {
    vtm_status st = VTM_OK;
    int start, hit;

    if (!m) return VTM_E_ARG;
    if (n < 0 || (n > 0 && !ids)) return VTM_E_ARG;
    if (batch < 0) return VTM_E_ARG;
    if (!m->backend) m->backend = &vtm_backend_scalar_lut;

    hit = cache_hit(m, ids, n);
    if (hit) {
        cache_restore(m);
        start = m->cache_len;
        m->cache_hits++;
    } else {
        // Несовпадающий префикс — честный полный прогон с чистого состояния;
        // кэшем становится вся последовательность, чтобы следующий запрос с
        // тем же промптом (и другим продолжением) уже не считал его заново.
        vtm_reset(m);
        m->cache_valid = 0;
        start = 0;
        m->cache_misses++;
    }
    // Хвост после префикса (или весь прогон при промахе) — пачками (0112);
    // на SIMD при batch == 0 — по токену, чтобы снимок кэша остался побитовым.
    if (start < n) {
        vtm_set_position(m, start);
        st = cache_run_tokens(m, ids + start, n - start, start, batch);
        if (st != VTM_OK) return st;
    }
    // При попадании кэш остаётся префиксом: запросы с тем же префиксом и
    // разными хвостами переиспользуют его повторно.
    if (!hit) cache_store(m, ids, n);
    return VTM_OK;
}

vtm_status vtm_run_cached(vtm_t *m, const int32_t *ids, int n) {
    return vtm_run_cached_ex(m, ids, n, 0);
}

// 0211: продлить снимок кэша до n токенов, которые уже посчитаны в машине
// (K/V лежат в тензорах, позиция/счётчик/сэмплер — в машине). Нужна C-ABI:
// vtm_run_cached_ex() на попадании намеренно оставляет СТАРЫЙ короткий
// префикс, чтобы запросы «тот же префикс, другой хвост» переиспользовали его
// повторно. Для чата с растущей историей это патология: следующий запрос
// пересчитывал бы всё после первого вопроса. Поэтому хост после прогона
// префикса продлевает снимок; ветвление не ломается — снимок всё равно
// начинается с токена 0, просто он длиннее.
void vtm_cache_prefix_extend(vtm_t *m, const int32_t *ids, int n) {
    if (!m || !ids || n <= 0) return;
    if (n <= m->cache_len) return;
    cache_store(m, ids, n);
}

// --- батчевый prefill (задача 0112) ----------------------------------------
//
// Граф считает один токен за вызов, поэтому промпт из N токенов — это N
// полных проходов по всем слоям, и каждый проход заново читает и
// расквантовывает одни и те же веса. vtm_run_batch() прогоняет пачку из C
// токенов так: инструкция исполняется один раз для всех токенов пачки.
//
// Раскладка. Активации (тензоры, в которые пишет программа) перестают быть
// одним вектором: на время пачки каждому токену даётся своя копия, а
// инструкции видят её через подмену указателя f32 (batch_bind). Веса и
// KV-кэш общие: веса не пишутся, а KV-кэш адресуется глобальной позицией
// (KVW ниже), поэтому копий не требует.
//
// Порядок исполнения — по инструкциям, внутри инструкции по токенам. Это
// допустимо, потому что единственная зависимость между токенами — через
// KV-кэш: KVW пишет слоты всех токенов пачки до ATTN, а ATTN для строки
// позиции p читает ключи 0..p (causal) или 0..p (без маски, key_count =
// q_start+1), т.е. ровно те, что были бы записаны при прогоне по токену.
// Кольцо KV — исключение: если пачка переходит через границу окна, поздние
// KVW затрут слот, нужный ранней строке ATTN. Поэтому пачка режется так,
// чтобы все её позиции были < win (batch_kv_window), а за границей окна
// токены считаются по одному — результат тот же.
//
// Что ускоряется. Только TMV и MM — они и есть 98% времени на форме 1.5B.
// На скалярном бэкенде их батчевые ядра повторяют арифметику скалярных
// (double, накопитель block_acc на блок масштаба), поэтому равенство с n
// прогонами vtm_run побитовое. На SIMD ту же работу делают батчевые ядра
// 0122 (vtm_simd_tmv_blocks_batch/vtm_simd_mm_batch, backend_neon.c/
// backend_avx2.c): вес читается и распаковывается один раз на пачку,
// расхождение с батчевым скаляром ≤1e-5 (проверяет bench_backend --check).
// Плотные (fp32) матрицы идут туда же — в ядра 0159 vtm_simd_*_f32_batch
// (вектор по токенам пачки), а на скалярном бэкенде — в
// vtm_scalar_dense_batch: тот повторяет double-цикл скалярного пути, поэтому
// побитовость там сохраняется.
// Q4 (kind 5) — в батчевое ядро 0162 vtm_q4_tmv_batch/vtm_q4_mm_batch: оно
// разворачивает строку из нибблов один раз на пачку и умножает на N токенов,
// поэтому поштучный prefill 3B Q4 перестаёт читать и распаковывать одни и те
// же 2,2 ГиБ весов на каждый токен промпта. Скалярный эталон ядра битово
// равен N вызовам vtm_q4_*, NEON — доли 1e-6 (проверяет bench_backend
// --check и --prefill-check). Отказ ядра (нет памяти) — на поштучный путь.
// Остальные операции (EMB/ROPE/KVW/ATTN/RMSN/RMSH/SAMP/...) дешёвые и
// считаются по токену прежними функциями: это сохраняет их семантику (позиция,
// окно, эмбеддинг) без дублирования кода.
//
// Если батчевых ядер 0122 в сборке нет (или бэкенд кастомный), SIMD идёт
// прежним путём по токену: побитово то же состояние, без выигрыша. Так же
// поступает трассировка: записи vtm_set_trace остаются «инструкция на токен».

// Потолок пачки. До 0211 здесь стояло 32, а фактический размер у 3B Q4_K
// резал бюджет 96 МиБ до 12 токенов: промпт 250 токенов считался 21 пачкой,
// и каждая заново читала 2 ГиБ весов. Это и был «провал» prefill. С 0211
// бюджет считается от RAM (см. batch_scratch_budget), а потолок — 256
// (VTM_BATCH_TOKENS_MAX): 250 токенов — одна пачка, 500 — две. Активации
// пачки упакованы по интервалам жизни (0181), поэтому 256 токенов 3B — это
// ~156 МиБ, а не 1,7 ГиБ.
//
// L1-обрыв, из-за которого в 0168 выбрали 12, относился к f32-батчевому ядру
// (рабочее множество cols*C*4); у int8-ядра 0189 рабочее множество — строка
// весов и квантованные активации, и повторный замер 0211 (C=4..128 на 64
// токенах) не показал роста времени на токен, только шум.
#define VTM_BATCH_TOKENS        256
// Верхняя граница пачки вообще (её, а не VTM_BATCH_TOKENS, хватает стековым
// буферам батчевых ядер). У MoE-графов потолок свой (см. VTM_MOE_BATCH_TOKENS):
// там смысл пачки не в L1, а в том, чтобы эксперт читался один раз на много
// токенов, поэтому 32 — слишком мало (см. «батчевый MOE»).
#define VTM_BATCH_TOKENS_MAX    256

// Батчевый MOE (задачи 0179, 0181): потолок пачки и бюджет активаций на неё.
//
// Потолок — не про L1, как у плотных графов (VTM_BATCH_TOKENS = 32), а про
// смысл группировки: эксперт читается один раз на всех, кому он нужен в этой
// пачке, и число чтений в слое падает до числа уникальных экспертов. На 30B
// (128 экспертов, top-8) уже при C=32 уникальных ~112 из 256 обращений, при
// C=77 — 127 из 616, а при C=256 в слое читаются все 128 экспертов (или
// меньше, если у модели есть «горячие») — то есть вся секция по одному разу за
// промпт вместо раза на пачку.
//
// До 0181 потолок был 128, и это было следствием бюджета, а не смыслом: слот
// токена считался как сумма ВСЕХ активаций графа (30B: 3,57 МБ — 48 слоёв
// h1/q/k/v/attn/o/h2 + logits), и 384 МиБ давали 104 токена. С 0181 слот
// упакован по интервалам жизни (одновременно живут единицы тензоров: 0,60 МБ
// на токен, из них 607 КБ — одни logits), поэтому 256 токенов занимают ~154 МБ
// и потолок 256 (VTM_BATCH_TOKENS_MAX — предел стековых буферов ядер) работает
// при бюджете 384 МиБ. Промпт 256 токенов — одна пачка, эксперты читаются один
// раз. Практический предел пачки теперь — 256, а не бюджет.
#define VTM_MOE_BATCH_TOKENS 256
#define VTM_MOE_BATCH_MB 384

// Ядра kind 6/7 внутри группы.
//
// По умолчанию (VTM_MOE_BATCH_KERNEL не задан) группа считает **поштучными**
// ядрами по своим членам: эксперт всё равно прочитан один раз (это и есть
// выигрыш), а арифметика при этом побитово та же, что у поштучного пути, —
// значит argmax и последовательность совпадают не «в пределах 1e-5», а точно.
// Замер на этой машине (arm64, int8-dot) вдобавок показал, что поштучное ядро
// kind 6/7 быстрее батчевого: int8-dot даёт ~60 G MAC/s против ~25 G MAC/s у
// f32-батчевого (bench_backend --q4k), и на 77 токенах MOE считался 7,7 с
// против 12,9 с. ~139 G MAC на 77 токенов никуда не деваются: батчевый путь
// экономит байты с диска, а не FLOP.
//
// VTM_MOE_BATCH_KERNEL=1 — батчевое ядро (вес разворачивается один раз на
// группу, f32-дорожки по токенам). Оставлено для машин, где f32-батчевое ядро
// быстрее (x86 без VNNI / без int8-dot), и как A/B: на этой машине оно
// медленнее, поэтому умолчание — поштучные ядра.
static int moe_batch_kernel_enabled(void) {
    const char *e = getenv("VTM_MOE_BATCH_KERNEL");
    return e && *e && *e != '0';
}

// Батчевый MOE включается по умолчанию; VTM_MOE_BATCH=0 — поштучный путь
// (A/B-замер «до/после» на одном бинарнике).
static int moe_batch_enabled(void) {
    const char *e = getenv("VTM_MOE_BATCH");
    return !(e && *e && *e == '0');
}

static long moe_env_long(const char *name, long def, long lo, long hi) {
    const char *env = getenv(name);
    long v = def;

    if (env && *env) {
        char *end = NULL;
        long t = strtol(env, &end, 10);
        if (end != env && end && *end == '\0') v = t;
    }
    if (v < lo) v = lo;
    if (v > hi) v = hi;
    return v;
}

// Бюджет активаций пачки «по машине»: VTM_MOE_BATCH_MB=auto (задача 0181).
//
// Смысл бюджета — верхняя граница памяти под активации пачки, а не размер,
// который выделяется всегда: выделяется C·slot, и после упаковки слота по
// интервалам (0,60 МБ на токен у 30B вместо 3,41) бюджет 384–512 МиБ перестаёт
// быть ограничением для пачки 256 токенов. Поэтому auto можно выбирать по
// объёму RAM без риска: 16 ГиБ — 512 МиБ, 32 ГиБ — 1024 (RAM/32), но не больше
// четверти доступной сейчас памяти и не меньше 256 МиБ (иначе на 16 ГиБ под
// давлением пачка 256 не поместится в слот совсем).
//
// Свободная память. _SC_AVPHYS_PAGES есть в Linux и не выставлен в macOS SDK
// (там он вернул бы «free» без inactive, то есть 60 МБ на занятой машине, —
// это не оценка доступного, а мусор). Поэтому на macOS база — объём RAM, а
// свободная память сужает бюджет там, где её вообще можно спросить. Для auto
// этого достаточно: бюджет — верхняя граница, а выделяется C·slot.
static size_t moe_batch_mb_auto(void) {
    long pages = sysconf(_SC_PHYS_PAGES);
    long ps = sysconf(_SC_PAGESIZE);
    size_t mb, total_mb;
    long apages = 0;

    if (pages <= 0 || ps <= 0) return (size_t)VTM_MOE_BATCH_MB;
    total_mb = ((size_t)pages * (size_t)ps) >> 20;
    mb = total_mb / 32u;
    if (mb < 384u) mb = 384u;
    if (mb > 1024u) mb = 1024u;
#if defined(_SC_AVPHYS_PAGES)
    apages = sysconf(_SC_AVPHYS_PAGES);
#endif
    if (apages > 0) {
        size_t avail_mb = ((size_t)apages * (size_t)ps) >> 20;
        size_t by_avail = avail_mb / 4u;
        if (by_avail < 256u) by_avail = 256u;
        if (mb > by_avail) mb = by_avail;
    }
    return mb;
}

static int moe_env_is_auto(const char *v) {
    return v && (v[0] == 'a' || v[0] == 'A')
        && (v[1] == 'u' || v[1] == 'U')
        && (v[2] == 't' || v[2] == 'T')
        && (v[3] == 'o' || v[3] == 'O') && v[4] == '\0';
}

// Потолок пачки и бюджет активаций для MoE-графа.
static void moe_batch_limits(int *cap, size_t *bytes) {
    const char *env = getenv("VTM_MOE_BATCH_MB");
    size_t mb;

    if (moe_env_is_auto(env)) {
        mb = moe_batch_mb_auto();
        if (moe_trace_enabled()) {
            static int warned;
            if (!warned) {
                fprintf(stderr, "VTM MOE: VTM_MOE_BATCH_MB=auto -> %zu МиБ\n",
                        mb);
                warned = 1;
            }
        }
    } else {
        mb = (size_t)moe_env_long("VTM_MOE_BATCH_MB", VTM_MOE_BATCH_MB, 1,
                                  16384);
    }
    *cap = (int)moe_env_long("VTM_MOE_BATCH_TOKENS", VTM_MOE_BATCH_TOKENS, 4,
                             VTM_BATCH_TOKENS_MAX);
    *bytes = mb << 20;
}

// Потолок пачки для плотного графа: VTM_BATCH_TOKENS (4..VTM_BATCH_TOKENS_MAX),
// по умолчанию VTM_BATCH_TOKENS (256, задача 0211). Размер выбран замером 0189 (свип
// 8/16/32/64 на 3B Q4_K: 4,18 / 4,05 / 3,72 / 3,83 с на 64 токена): время на
// токен падает, пока вес на токен читается реже (2 ГиБ блоков на пачку, а не
// на каждые C токенов), и после 32 не меняется — L1-обрыва, как у f32-ядра в
// 0168 (оптимум 8–12), у int8-ядра нет: его рабочее множество — строка весов
// и квантованные активации, а не f32-копия активаций пачки (cols·C·4).
// Память под активации при этом растёт линейно, её и ограничивает бюджет.
static int dense_batch_tokens(void) {
    return (int)moe_env_long("VTM_BATCH_TOKENS", VTM_BATCH_TOKENS, 4,
                             VTM_BATCH_TOKENS_MAX);
}

// Минимальная пачка для батчевого плотного (fp32) TMV/MM: ядро 0159
// векторизует по токенам, и меньше 4 токенов четвёрка лент не набирается.
// Такие пачки считаются по токену через vtm_simd_gemv_f32 — это быстрее
// скалярного double-цикла и не требует отдельной ветки в ядре.
#define VTM_DENSE_BATCH_MIN     4
// Лимит памяти пачки: C копий активаций. До 0211 он был 96 МиБ, и у 3B Q4_K
// (609 КиБ упакованного слота на токен) это давало C = 12. Тогда промпт 250
// токенов резался на 21 пачку, и каждая заново читала 2 ГиБ весов — отсюда
// провал prefill. С 0211 бюджет по умолчанию растёт вместе с RAM (16 ГиБ ->
// 1 ГиБ, VTM_BATCH_MB переопределяет), а фактический C задаёт
// VTM_BATCH_TOKENS: 250 токенов — одна пачка, 500 — две. L1-обрыв, из-за которого в 0168 выбрали 12,
// относится к f32-ядру (рабочее множество cols*C*4); у int8-ядра 0189 строка
// весов и квантованные активации, поэтому пачка режется памятью, а не L1.
#define VTM_BATCH_SCRATCH_MIN ((size_t)96u << 20)
#define VTM_BATCH_SCRATCH_MAX ((size_t)1024u << 20)

// Бюджет активаций пачки, МиБ: VTM_BATCH_MB=N (32..4096) или RAM/16, но не
// меньше 96 МиБ (прежнее поведение на малой машине) и не больше 1 ГиБ.
// Читается один раз: размер — свойство машины, а не запроса.
static size_t batch_scratch_budget(void) {
    static size_t cached;
    static int ready;

    if (!ready) {
        const char *env = getenv("VTM_BATCH_MB");
        long pages = sysconf(_SC_PHYS_PAGES);
        long ps = sysconf(_SC_PAGESIZE);
        size_t mb;

        if (env && *env) {
            char *end = NULL;
            long v = strtol(env, &end, 10);
            if (end && *end == '\0' && v > 0) {
                mb = (size_t)v;
                if (mb < 32u) mb = 32u;
                if (mb > 4096u) mb = 4096u;
                cached = mb << 20;
                ready = 1;
                return cached;
            }
        }
        if (pages <= 0 || ps <= 0) {
            cached = (size_t)96u << 20;
        } else {
            mb = (((size_t)pages * (size_t)ps) >> 20) / 16u;
            if (mb < (VTM_BATCH_SCRATCH_MIN >> 20))
                mb = VTM_BATCH_SCRATCH_MIN >> 20;
            if (mb > (VTM_BATCH_SCRATCH_MAX >> 20))
                mb = VTM_BATCH_SCRATCH_MAX >> 20;
            cached = mb << 20;
        }
        ready = 1;
    }
    return cached;
}

// Слова/масштабы в TRT1 лежат со смещением 2 mod 4 (см. backend_scalar.c):
// читаем через memcpy, иначе разыменование float* по невыровненному адресу — UB.
static uint32_t batch_load_u32(const uint32_t *words, size_t i) {
    uint32_t v;
    memcpy(&v, (const uint8_t *)words + i * sizeof v, sizeof v);
    return v;
}

static float batch_load_f32(const float *scales, size_t i) {
    float v;
    memcpy(&v, (const uint8_t *)scales + i * sizeof v, sizeof v);
    return v;
}

// Рабочие буферы батчевого MOE (задача 0181).
//
// До 0181 они выделялись calloc'ом на КАЖДУЮ инструкцию MOE, то есть на каждый
// слой каждой пачки: part — C·top_k·hidden, на 30B при C=256 это 33 МБ, и
// 48 слоёв × 3 пачки давали 144 выделения и 144 освобождения посреди прогона,
// где каждое освобождение возвращает в систему десятки мегабайт. Теперь они
// живут в batch_scratch: одно выделение на прогон (рост — только если
// встретилась пачка длиннее или другая геометрия MOE), дальше переиспользуются
// между пачками и слоями.
//
// part — float, а не double. В него кладётся выход эксперта, который и так
// float (out ядра); в double он переводится точно, поэтому вклады складываются
// теми же числами в том же порядке — побитовое равенство с поштучным путём
// сохраняется, а буфер вдвое меньше (16 МБ против 33 на 256 токенах).
typedef struct {
    int      top_k, hidden, inter, n_experts; // геометрия, под которую выделено
    int      cap_C;                            // на сколько токенов хватает
    float   *part;        // [C * top_k * hidden]
    double  *all_logits;  // [C * n_experts]
    double  *logits;      // [n_experts]
    double  *weights;     // [C * top_k]
    double  *acc1;        // [hidden]
    int     *chosen;      // [C * top_k]
    int     *list;        // [C * top_k]
    int     *count;       // [n_experts]
    int     *start;       // [n_experts]
    int     *pos;         // [n_experts]
    int     *uniq;        // [n_experts]
    float   *work;        // [C * (2*hidden + 3*inter)]
} batch_moe_ws;

typedef struct {
    int       C;          // токенов в текущей пачке
    int       has_moe;    // в программе есть MOE (свой потолок пачки, 0179)
    uint32_t  n_tensors;
    uint32_t  n_local;    // сколько тензоров-активаций
    uint8_t  *local;      // [n_tensors] 1 — у токена своя копия
    uint32_t *idx;        // [n_local] индексы этих тензоров
    size_t   *off;        // [n_tensors] смещение в слоте токена, float
    size_t    slot;       // float на токен
    // Интервалы жизни активаций (0181). Без них slot — сумма ВСЕХ активаций
    // графа (30B: 3,41 МБ на токен), хотя одновременно живут единицы: h1/q/k/v/
    // attn/o/h2 текущего слоя, остаток x и logits. Упаковка по интервалам даёт
    // 0,60 МБ на токен (потолок — logits, 607 КБ), то есть пачка 256 токенов
    // занимает 154 МБ вместо 873.
    uint32_t *first;      // [n_tensors] pc первого касания (чтение или запись)
    uint32_t *last;       // [n_tensors] pc последнего касания
    uint8_t  *live_in;    // [n_tensors] 1 — читается до первой записи
    size_t    livein_slot;// float: зона live-in в начале слота
    // Сумма ВСЕХ активаций на токен — столько слот стоил бы без упаковки. Для
    // плотных графов по ней по-прежнему считается предел пачки: 96 МиБ / 6,9 МБ
    // = 13 → пачка 12 (замер 0168: при C > 12 пачка упирается в L1 и стоит на
    // токен дороже на 24 %). Упаковка уменьшила память, но менять из-за этого
    // выбранный в 0168 размер пачки — значит менять числа плотных моделей,
    // которых эта задача не касается.
    size_t    sum_slot;
    float    *mem;        // C * slot
    float   **real;       // [n_tensors] настоящие указатели f32
    float    *xt;         // [cols * C] транспонированный вход батчевого ядра
    float    *yt;         // [rows * C] транспонированный выход
    size_t    xcap, ycap; // ёмкости xt/yt, float
    batch_moe_ws moe_ws;  // рабочие буферы MOE, переживают пачки (0181)
    // 0214: арена — mmap, а не calloc: Metal берёт её zero-copy буфером только
    // со страничного выравнивания, и тогда батчевые GEMM пишут прямо сюда.
    size_t    mem_bytes;  // байт арены (с запасом на хвост пачки)
    int       gpu_npend;  // 0214: сколько dst ждут GPU-очередь
    int       gpu_failed; // 0214: группа GEMM не досчиталась (ошибка Metal)
    uint32_t  gpu_pend[8];// их индексы (не больше восьми без сброса)
    // 0215: lm_head только для последнего токена пачки. mm_last_only[dst] —
    // MM с таким dst читается в программе только SAMP'ом (и ничего после
    // SAMP'а логиты не трогает), поэтому остальные C-1 токенов посчитаны быть
    // не обязаны: в машину всё равно попадёт слот последнего (batch_store_one).
    uint8_t  *mm_last_only;   // [n_tensors]
    uint32_t  samp_logits;    // тензор, посчитанный только для последнего токена
    int       samp_skip;      // 1 — такой SAMP выполняется только на последнем
} batch_scratch;

// Прямоугольник упакованного слота: [off, off+sz) занят тензором до pc end.
typedef struct {
    size_t   off, sz;
    uint32_t end;
} batch_live_blk;

static void batch_moe_ws_drop(batch_moe_ws *w) {
    free(w->part);
    free(w->all_logits);
    free(w->logits);
    free(w->weights);
    free(w->acc1);
    free(w->chosen);
    free(w->list);
    free(w->count);
    free(w->start);
    free(w->pos);
    free(w->uniq);
    free(w->work);
    memset(w, 0, sizeof *w);
}

static void batch_free(batch_scratch *b) {
    free(b->local);
    free(b->idx);
    free(b->off);
    free(b->first);
    free(b->last);
    free(b->live_in);
    free(b->mm_last_only);
#if VTM_WITH_METAL
    // 0214: арену отпускаем до free: no-copy буфер не должен пережить память.
    if (b->mem) vtm_metal_batch_arena_drop(b->mem);
#endif
    free(b->mem);
    free(b->real);
    free(b->xt);
    free(b->yt);
    batch_moe_ws_drop(&b->moe_ws);
    memset(b, 0, sizeof *b);
}

// Отметить касание тензора в текущей инструкции. Чтения можно отмечать с
// запасом (лишнее чтение только удлиняет интервал, то есть слот становится
// больше, а не меньше), а вот пропущенное чтение сломало бы упаковку — поэтому
// сюда попадают все поля-операнды инструкции, а не только те, что читает
// конкретный opcode.
static void batch_touch(uint32_t pc, uint32_t t, int rd, int wr, uint32_t n,
                        uint32_t *first_rd, uint32_t *first_wr, uint32_t *first,
                        uint32_t *last) {
    if (t == VTM_NO_TENSOR || t >= n) return;
    if (rd && first_rd[t] == UINT32_MAX) first_rd[t] = pc;
    if (wr && first_wr[t] == UINT32_MAX) first_wr[t] = pc;
    if (first[t] == UINT32_MAX) first[t] = pc;
    last[t] = pc;   // pc идут по возрастанию, поэтому это и есть максимум
}

static size_t batch_align8(size_t n) {
    return (n + 7u) & ~(size_t)7u;   // выравнивание под 4-lane
}

// Разметить тензоры: какие получают копию на токена, сколько float на токен и
// какие тензоры живут одновременно. 1 — размечено (n_local > 0), 0 — батчить
// нечего/нет памяти.
static int batch_classify(vtm_t *m, batch_scratch *b) {
    uint32_t i, t, k, n = m->n_tensors;
    uint32_t *first_rd = NULL, *first_wr = NULL;
    uint8_t *accum = NULL;
    int ok = 0;

    memset(b, 0, sizeof *b);
    b->n_tensors = n;
    b->local = (uint8_t *)calloc(n ? n : 1u, 1u);
    b->off = (size_t *)calloc(n ? n : 1u, sizeof *b->off);
    b->idx = (uint32_t *)calloc(n ? n : 1u, sizeof *b->idx);
    b->real = (float **)calloc(n ? n : 1u, sizeof *b->real);
    b->first = (uint32_t *)malloc((n ? n : 1u) * sizeof *b->first);
    b->last = (uint32_t *)malloc((n ? n : 1u) * sizeof *b->last);
    b->live_in = (uint8_t *)calloc(n ? n : 1u, 1u);
    first_rd = (uint32_t *)malloc((n ? n : 1u) * sizeof *first_rd);
    first_wr = (uint32_t *)malloc((n ? n : 1u) * sizeof *first_wr);
    accum = (uint8_t *)calloc(n ? n : 1u, 1u);
    if (!b->local || !b->off || !b->idx || !b->real || !b->first || !b->last
        || !b->live_in || !first_rd || !first_wr || !accum)
        goto done;
    for (i = 0; i < n; i++) {
        b->first[i] = b->last[i] = UINT32_MAX;
        first_rd[i] = first_wr[i] = UINT32_MAX;
    }

    // Есть ли в программе MOE. У MoE-графов свой потолок пачки и свой бюджет
    // активаций (moe_batch_limits): смысл пачки там не в L1, а в том, чтобы
    // эксперт читался один раз на всех, кому он нужен.
    for (i = 0; i < m->n_instr; i++)
        if (m->instr[i].opcode == VTM_OP_MOE) {
            b->has_moe = 1;
            break;
        }
    // VTM_MOE_BATCH=0 — прежний путь целиком: пачки нет вовсе (так же, как до
    // 0179, когда MOE выключал батчевый prefill). Смешанный вариант «TMV
    // пачкой, MOE по токену» не нужен ни для замера, ни для смысла.
    if (b->has_moe && !moe_batch_enabled()) goto done;

    // Один проход: локальные тензоры (dst), интервалы их жизни и «входные»
    // тензоры (читаются раньше, чем пишутся, — их значение в начале пачки
    // надо скопировать в слот).
    for (i = 0; i < m->n_instr; i++) {
        const vtm_instr *in = &m->instr[i];
        uint32_t d = in->dst;
        // RMSH (QK-norm, Qwen3) батчевых ядер не имеет, но он дешёвый и
        // считается по токену в batch_token_op — ровно как EMB/ROPE/ATTN.
        // До 0215 RMSH выключал пачку целиком у плотных графов (у MoE его
        // сняли ещё в 0179), и Qwen3-4B — единственная плотная модель с
        // QK-norm — шла поштучным prefill'ом: 250 токенов читали 2,5 ГиБ
        // весов 250 раз вместо одного. Отсюда 4,4× против 3B при 1,3×
        // параметров. В пачке RMSH корректен по построению: инструкция не
        // читает глобальную позицию и не пишет KV, а работает по последней
        // оси своего тензора, поэтому её результат для токена не зависит от
        // того, вместе с другими токенами её считают или по одной.
        // Паритет с поштучным путём проверяет bench_backend --prefill-check.
        // У HALT dst — мусор из байткода (как в trace_out_elems): он ничего
        // не пишет, и «приёмником» его считать нельзя, иначе в активации
        // попадёт случайный тензор (в demo это emb.w в read-only mmap).
        if (in->opcode == VTM_OP_HALT) continue;
        // KV-кэш — общий: его строки адресуются глобальной позицией, а не
        // токеном пачки. KVW пишет в него напрямую (см. op_kvw).
        if (in->opcode == VTM_OP_KVW) {
            if (d != VTM_NO_TENSOR && d < n) b->local[d] = 0;
            if (in->b != VTM_NO_TENSOR && in->b < n) b->local[in->b] = 0;
        } else if (d != VTM_NO_TENSOR && d < n
                   && m->tensors[d].kind != VTM_TENSOR_TRIT
                   && !(m->tensors[d].flags & VTM_TENSOR_FLAG_KV_CACHE)) {
            b->local[d] = 1;
        }
        // Чтения: a, b, c (и банки MOE/GDELTA, если в них активации). У ROPE
        // b — число голов, а не тензор: лишнее «чтение» безвредно.
        batch_touch(i, in->a, 1, 0, n, first_rd, first_wr, b->first, b->last);
        batch_touch(i, in->b, 1, 0, n, first_rd, first_wr, b->first, b->last);
        batch_touch(i, in->c, 1, 0, n, first_rd, first_wr, b->first, b->last);
        if (in->opcode == VTM_OP_MOE) {
            batch_touch(i, (uint32_t)in->c + 1u, 1, 0, n, first_rd, first_wr,
                        b->first, b->last);
            batch_touch(i, (uint32_t)in->c + 2u, 1, 0, n, first_rd, first_wr,
                        b->first, b->last);
            // MOE копит в dst (y += acc), поэтому его значение до первой
            // записи нужно так же, как у прочитанного тензора.
            if (d != VTM_NO_TENSOR && d < n && first_wr[d] == UINT32_MAX)
                accum[d] = 1;
            batch_touch(i, d, 1, 1, n, first_rd, first_wr, b->first, b->last);
        } else if (in->opcode == VTM_OP_GDELTA) {
            // c — первый из шести подряд идущих тензоров банка (0176):
            // состояние, v, beta, g, z, norm_w. Состояние и norm_w не
            // активации, но v/beta/g/z пишутся инструкциями графа.
            for (k = 1; k <= 5u; k++)
                batch_touch(i, (uint32_t)in->c + k, 1, 0, n, first_rd, first_wr,
                            b->first, b->last);
            batch_touch(i, d, 0, 1, n, first_rd, first_wr, b->first, b->last);
        } else {
            batch_touch(i, d, 0, 1, n, first_rd, first_wr, b->first, b->last);
        }
    }

    // 0215: какие MM читаются только SAMP'ом (tied lm_head).
    //
    // Prefill-граф кончается CPY -> MM (lm_head) -> SAMP -> HALT, и логиты
    // всех токенов пачки, кроме последнего, никто не читает: в машину попадает
    // слот последнего (batch_store_one), а SAMP во время prefill'а ничего не
    // отдаёт хосту. Считать lm_head для всех 250 токенов (у 4B это 97 ГMAC, у
    // 3B — 78) — чистые потери; 0214 так уже делал для Metal-пути, но условие
    // «dst больше никто не тронет» (last[dst] == pc) для этой формы не
    // выполняется: логиты читает SAMP, и last[dst] — его pc.
    //
    // Здесь отмечаются MM, чей dst читают ТОЛЬКО SAMP'ы, причём сами SAMP'ы
    // своего токена дальше по графу не отдают (токена не читает ни одна
    // инструкция). Тогда C-1 пропущенных SAMP'ов не меняют ничего, кроме
    // счётчика сгенерированных, — его batch_samp_last() ведёт так же. Если
    // сэмплер не детерминированный (температура/top-p) или включён штраф за
    // повторы, оптимизация не включается вовсе: там пропуск SAMP'а изменил бы
    // поток ГПСЧ/историю и, значит, ответ.
    const int hist_all = getenv("VTM_SAMP_HIST_ALL") != NULL;
    b->mm_last_only = (uint8_t *)calloc(n ? n : 1u, 1u);
    if (b->mm_last_only) {
        uint8_t *rd_other = (uint8_t *)calloc(n ? n : 1u, 1u);
        uint8_t *rd_samp = (uint8_t *)calloc(n ? n : 1u, 1u);
        uint8_t *tok_dst = (uint8_t *)calloc(n ? n : 1u, 1u);

        if (rd_other && rd_samp && tok_dst) {
            for (i = 0; i < m->n_instr; i++) {
                const vtm_instr *in = &m->instr[i];
                // У HALT dst/операнды — мусор из байткода (как в
                // trace_out_elems), «чтением» его считать нельзя.
                if (in->opcode == VTM_OP_HALT) continue;
                if (in->opcode == VTM_OP_SAMP) {
                    if (in->a < n) rd_samp[in->a] = 1;
                    if (in->dst < n) tok_dst[in->dst] = 1;
                } else {
                    if (in->a < n) rd_other[in->a] = 1;
                    if (in->b < n) rd_other[in->b] = 1;
                    if (in->c < n) rd_other[in->c] = 1;
                }
            }
            for (i = 0; i < m->n_instr; i++) {
                const vtm_instr *in = &m->instr[i];
                uint32_t d = in->dst, tk;
                int ok = 1;

                if (in->opcode != VTM_OP_MM) continue;
                if (d >= n || !b->local[d]) continue;
                if (!rd_samp[d] || rd_other[d] || tok_dst[d]) continue;
                for (k = 0; k < m->n_instr && ok; k++) {
                    const vtm_instr *s = &m->instr[k];
                    if (s->opcode != VTM_OP_SAMP || s->a != d) continue;
                    // Только чистый argmax: он не трогает ГПСЧ и не зависит от
                    // температуры/top-p, поэтому пропущенный SAMP ничего не
                    // сдвигает. Остальные стратегии (даже когда они вырождены
                    // в argmax настройками) оставляем полному пути.
                    if (s->imm != VTM_SAMP_ARGMAX) ok = 0;
                    tk = s->dst;
                    if (tk >= n || rd_other[tk] || rd_samp[tk]) ok = 0;
                }
                // Спец-путь (спекулятивный декод, 0203) читает samp_hist по
                // КАЖДОМУ токену пачки: ускорение «только последний» ломает
                // его контракт. VTM_SAMP_HIST_ALL=1 возвращает полный путь.
                if (ok && !hist_all) b->mm_last_only[d] = 1;
            }
        }
        free(rd_other);
        free(rd_samp);
        free(tok_dst);
    }

    b->n_local = 0;
    b->slot = 0;
    b->sum_slot = 0;
    for (i = 0; i < n; i++) {
        size_t sz;
        if (!b->local[i]) continue;
        if (b->first[i] == UINT32_MAX) continue;   // ни разу не тронут
        b->live_in[i] = (uint8_t)(accum[i]
            || (first_rd[i] != UINT32_MAX
                && (first_wr[i] == UINT32_MAX || first_rd[i] < first_wr[i])));
        sz = batch_align8(m->tensors[i].n_elements);
        if (b->sum_slot > SIZE_MAX - sz) goto done;
        b->sum_slot += sz;
        b->idx[b->n_local++] = i;
    }
    if (b->n_local == 0) goto done;

    // Слот: live-in — отдельная зона в начале (она нужна весь прогон и ни с
    // чем не пересекается, иначе первая же запись затрёт вход), остальные
    // тензоры упаковываются по интервалам жизни: тензор получает область,
    // свободную на всём своём [first, last].
    {
        int *ord = (int *)malloc((size_t)b->n_local * sizeof *ord);
        batch_live_blk *act = (batch_live_blk *)calloc(b->n_local, sizeof *act);
        size_t peak;
        int nact = 0, j;

        if (!ord || !act) {
            free(ord);
            free(act);
            goto done;
        }
        for (k = 0; k < b->n_local; k++) {
            t = b->idx[k];
            if (!b->live_in[t]) continue;
            b->off[t] = b->livein_slot;
            b->livein_slot += batch_align8(m->tensors[t].n_elements);
        }
        peak = b->livein_slot;
        // Порядок — по первому касанию (вставками: n_local — сотни).
        for (k = 0; k < b->n_local; k++) {
            int v = (int)k, q;
            ord[v] = v;
            for (q = v; q > 0; q--) {
                int a = ord[q - 1], c = ord[q];
                if (b->first[b->idx[a]] <= b->first[b->idx[c]]) break;
                ord[q - 1] = c;
                ord[q] = a;
            }
        }
        for (k = 0; k < b->n_local; k++) {
            size_t sz, off;
            int hit;

            t = b->idx[ord[k]];
            if (b->live_in[t]) continue;
            sz = batch_align8(m->tensors[t].n_elements);
            // Освободить области, чей тензор уже мёртв.
            for (j = 0; j < nact; ) {
                if (act[j].end < b->first[t]) {
                    act[j] = act[--nact];
                } else {
                    j++;
                }
            }
            off = b->livein_slot;
            for (;;) {
                int q;
                size_t aoff = batch_align8(off);
                hit = 0;
                for (q = 0; q < nact; q++) {
                    if (aoff < act[q].off + act[q].sz
                        && act[q].off < aoff + sz) {
                        off = act[q].off + act[q].sz;
                        hit = 1;
                        break;
                    }
                }
                if (!hit) {
                    off = aoff;
                    break;
                }
            }
            b->off[t] = off;
            act[nact].off = off;
            act[nact].sz = sz;
            act[nact].end = b->last[t];
            nact++;
            if (off + sz > peak) peak = off + sz;
        }
        free(ord);
        free(act);
        // Слот умножается на C и sizeof(float) — не даём переполнить.
        if (peak > batch_scratch_budget() / sizeof(float)) goto done;
        b->slot = peak;
        // Диагностика 0181: сколько активаций пачки стоит токен и сколько
        // стоило бы без упаковки по интервалам (сумма всех тензоров).
        if (moe_trace_enabled()) {
            fprintf(stderr, "VTM BATCH: слот активаций %zu КиБ/токен "
                            "(без упаковки %zu КиБ, live-in %zu КиБ)\n",
                    (peak * sizeof(float)) >> 10,
                    (b->sum_slot * sizeof(float)) >> 10,
                    (b->livein_slot * sizeof(float)) >> 10);
        }
    }
    ok = (b->n_local > 0 && b->slot > 0);
done:
    free(first_rd);
    free(first_wr);
    free(accum);
    return ok;
}

// 0214: память пачки — странично-выровненная. Только так Metal берёт её
// zero-copy буфером, а значит батчевый GEMM может писать результат прямо в
// активации пачки. До 0214 хост транспонировал вход в b->xt и разносил выход
// по слотам токенов — это была примерно половина «хостового» времени prefill
// (3,62 с из 8,65 на 250 токенах). calloc для этого не годится: выравнивание
// у него только 16 байт.
static float *batch_arena_alloc(size_t bytes) {
    void *p = NULL;
    long page = sysconf(_SC_PAGESIZE);
    size_t rounded;

    if (page <= 0) page = 4096;
    rounded = (bytes + (size_t)page - 1u) & ~((size_t)page - 1u);
    if (rounded == 0) rounded = (size_t)page;
    if (posix_memalign(&p, (size_t)page, rounded) != 0 || !p)
        return (float *)calloc(bytes ? bytes : sizeof(float), 1);
    // Арена обязана быть нулевой, как был calloc: на «непрочитанных до записи»
    // тензорах это не важно, но так поведение пачки не зависит от классификации
    // (и запасные токены хвоста читаются ядром как нули).
    memset(p, 0, rounded);
    return (float *)p;
}

// Выделить память пачки и разложить по копиям текущее состояние активаций
// (каждый токен начинает проход с того, чем закончил предыдущий).
static int batch_scratch_alloc(vtm_t *m, batch_scratch *b, int C) {
    size_t n_tok = (size_t)C;
    size_t bytes;
    uint32_t k;

    b->C = C;
#if VTM_WITH_METAL
    n_tok += (size_t)vtm_metal_gemm_pad();
#endif
    if (b->slot > SIZE_MAX / sizeof(float) / (n_tok ? n_tok : 1u)) return 0;
    bytes = n_tok * b->slot * sizeof(float);
    b->mem_bytes = bytes;
    b->mem = batch_arena_alloc(bytes);
    if (!b->mem) return 0;
#if VTM_WITH_METAL
    // 0214: одна zero-copy привязка арены на пачку — дальше батчевые GEMM
    // передают только смещения тензоров в ней. Отказ не смертелен: матрицы
    // уйдут CPU-путём (vtm_metal_qk_gemm_arena вернёт 1).
    (void)vtm_metal_batch_arena(b->mem, bytes);
#endif
    for (k = 0; k < b->n_local; k++) {
        uint32_t t = b->idx[k];
        b->real[t] = m->tensors[t].f32;
    }
    return 1;
}

// Каждый токен пачки начинает проход с состояния, которое оставил
// предыдущий прогон (так же, как n вызовов vtm_run: активации в машине
// сохраняются между прогонами). После пачки это состояние — значения
// последнего токена (batch_store_*), поэтому одного и того же копирования
// достаточно и на первый, и на все следующие пачки.
//
// Копируются только live-in тензоры: у остальных первое касание в программе —
// запись, поэтому их содержимое на входе пачки не читается (batch_classify
// проверил это по интервалам). Без этого пришлось бы на каждую пачку писать в
// слот весь граф (30B: 3,41 МБ × C), хотя нужны единицы.
static void batch_reinit(vtm_t *m, const batch_scratch *b) {
    uint32_t k;
    int j;
    for (k = 0; k < b->n_local; k++) {
        uint32_t t = b->idx[k];
        const float *src = b->real[t];
        size_t n_el = (size_t)m->tensors[t].n_elements;
        if (!b->live_in[t]) continue;
        if (!src || n_el == 0) continue;
        for (j = 0; j < b->C; j++)
            memcpy(b->mem + (size_t)j * b->slot + b->off[t], src,
                   n_el * sizeof(float));
    }
}

// Подменить указатели активаций на копию токена j / вернуть настоящие.
// Веса и KV-кэш не трогаются: они общие.
static void batch_bind(vtm_t *m, const batch_scratch *b, int j) {
    uint32_t k;
    for (k = 0; k < b->n_local; k++) {
        uint32_t t = b->idx[k];
        m->tensors[t].f32 = b->mem + (size_t)j * b->slot + b->off[t];
    }
}

static void batch_unbind(vtm_t *m, const batch_scratch *b) {
    uint32_t k;
    for (k = 0; k < b->n_local; k++) {
        uint32_t t = b->idx[k];
        m->tensors[t].f32 = b->real[t];
    }
}

// Отдать в настоящий тензор значение последнего токена пачки.
static void batch_store_one(vtm_t *m, const batch_scratch *b, uint32_t t) {
    float *dst = b->real[t];
    size_t n_el = (size_t)m->tensors[t].n_elements;
    if (!dst || n_el == 0) return;
    memcpy(dst, b->mem + (size_t)(b->C - 1) * b->slot + b->off[t],
           n_el * sizeof(float));
}

// Тензор, чей интервал кончился на этом pc, дальше в слоте не живёт: его
// область переиспользует следующий тензор. Поэтому «мёртвые» тензоры
// сохраняются в момент последнего касания — тогда состояние машины после
// vtm_run_batch побитово равно n вызовам vtm_run, включая промежуточные
// активации (это проверяет batch_check_same в тестах).
static void batch_store_ended(vtm_t *m, const batch_scratch *b, uint32_t pc) {
    uint32_t k;
    for (k = 0; k < b->n_local; k++) {
        uint32_t t = b->idx[k];
        if (b->last[t] == pc) batch_store_one(m, b, t);
    }
}

// Батчевый путь включается для скалярных бэкендов (батчевые ядра interp.c
// повторяют их арифметику побитово) и для SIMD, если собраны батчевые ядра
// 0122 (vtm_simd_tmv_blocks_batch/vtm_simd_mm_batch): там арифметика та же
// по смыслу, расхождение с батчевым скаляром ≤1e-5. Кастомный бэкенд, для
// которого неизвестно, чему равны его ядра, идёт прежним путём по токену —
// это консервативно и ничего не ломает.
static int batch_backend_enabled(const vtm_t *m) {
    const vtm_backend *be = m->backend;
    if (!be) return 1;
    if (be == &vtm_backend_scalar_lut || be == &vtm_backend_scalar_direct)
        return 1;
    if (be->name && strncmp(be->name, "scalar", 6) == 0) return 1;
    if (be->name && (strncmp(be->name, "simd", 4) == 0
                     || strcmp(be->name, "metal") == 0
                     || strcmp(be->name, "hybrid") == 0))
        return vtm_simd_available();
    return 0;
}

// 1 — TMV/MM в пачке считает SIMD-ядро 0122 (триты) или 0159 (плотные), 0 —
// батчевые ядра interp.c (скалярный бэкенд) или путь по токену. Решение
// принимается на каждую инструкцию: если тритовое ядро вернёт -1 (неверные
// аргументы), batch_tmv_kernel/batch_mm_kernel тихо уходят в батчевые
// скалярные строки ниже; у плотных отказ невозможен (аргументы проверены в
// ready), поэтому они уходят в скалярный эталон только при use_simd == 0.
static int batch_use_simd(const vtm_t *m) {
    const vtm_backend *be = m->backend;
    const char *n = (be && be->name) ? be->name : NULL;
    // metal (0192) и hybrid (0198) для батча — те же SIMD-ядра: в hybrid на
    // GPU уходят только батчевые GEMM kind 6/7 и int8-таблица (см.
    // batch_tmv_kernel/batch_mm_kernel), остальное остаётся на CPU.
    return n && (strncmp(n, "simd", 4) == 0 || strcmp(n, "metal") == 0
                 || strcmp(n, "hybrid") == 0)
        && vtm_simd_available();
}

// Наименьшее окно KV-кэша (INT_MAX — 2-D кэшей нет). Пачка не должна
// перейти через границу окна: слот позиции p занимает p % win, и KVW
// позднего токена пачки затёр бы ключ, который ещё нужен ранней строке ATTN.
static int batch_kv_window(vtm_t *m) {
    int win = INT_MAX;
    uint32_t i;
    for (i = 0; i < m->n_instr; i++) {
        const vtm_instr *in = &m->instr[i];
        const vtm_tensor *kc;
        int w;
        if (in->opcode != VTM_OP_KVW) continue;
        if (in->dst == VTM_NO_TENSOR || in->dst >= m->n_tensors) continue;
        kc = &m->tensors[in->dst];
        if (kc->ndim != 2) continue;
        w = (int)kv_window(m, kc->dims[0]);
        if (w > 0 && w < win) win = w;
    }
    return win;
}

// Батчевый TMV: y[r][j] = sum_t W[r,t] * x[j][t]. Порядок сложений для
// каждого (r,j) — тот же, что у tmv_lut_rows/tmv_direct_rows, поэтому
// результат побитово равен скалярному ядру, вызванному C раз. Строки делятся
// между потоками пулом бэкенда: каждая строка считается тем же кодом и в том
// же порядке, поэтому от числа потоков результат не зависит (побитово).
typedef struct {
    const vtm_tensor *w;
    const float      *xt;
    int               C;
    int               rows;
    int               cols;
    int               transposed;
    float            *yt;
} batch_mm_job;   // общее для TMV (n == C столбцов) и MM

static void batch_tmv_trit_rows(const vtm_tensor *w, const float *xt, int C,
                                int rows, int cols, float *yt,
                                int r0, int r1) {
    const uint32_t *words = w->words;
    const int sb = (int)w->scale_block;
    const int block20 = (sb % VTM_TRITS_PER_WORD) == 0;
    int r, j, g, k;

    lut243_init();   // op_emb зовёт её только для тритовых таблиц; батч — всегда
    (void)rows;

    for (r = r0; r < r1; r++) {
        double acc[VTM_BATCH_TOKENS_MAX], ba[VTM_BATCH_TOKENS_MAX];
        int64_t base = (int64_t)r * cols;
        int64_t end = base + cols;
        int64_t wi = base / VTM_TRITS_PER_WORD;
        int64_t wi_end = (end + VTM_TRITS_PER_WORD - 1) / VTM_TRITS_PER_WORD;
        int64_t cur = -1;

        for (j = 0; j < C; j++) { acc[j] = 0.0; ba[j] = 0.0; }

        for (; wi < wi_end; wi++) {
            uint32_t v = batch_load_u32(words, (size_t)wi);
            int64_t wbase = wi * VTM_TRITS_PER_WORD;

            for (g = 0; g < 4; g++) {
                unsigned code = v % 243u;
                const int8_t *tr = g_lut243[code];
                int64_t idx0 = wbase + (int64_t)g * 5;

                v /= 243u;
                for (k = 0; k < 5; k++) {
                    int64_t idx = idx0 + k;
                    double tv;
                    const float *xp;

                    if (idx < base) continue;
                    if (idx >= end) break;
                    if (!block20) {
                        int64_t blk = idx / sb;
                        if (blk != cur) {
                            if (cur >= 0) {
                                double sc = (double)batch_load_f32(
                                    w->scales, (size_t)cur);
                                for (j = 0; j < C; j++) {
                                    acc[j] += ba[j] * sc;
                                    ba[j] = 0.0;
                                }
                            }
                            cur = blk;
                        }
                    }
                    tv = (double)tr[k];
                    xp = xt + (size_t)(idx - base) * (size_t)C;
                    for (j = 0; j < C; j++) ba[j] += tv * (double)xp[j];
                }
            }
            if (block20) {
                double sc = (double)batch_load_f32(
                    w->scales, (size_t)(wbase / sb));
                for (j = 0; j < C; j++) { acc[j] += ba[j] * sc; ba[j] = 0.0; }
            }
        }
        if (!block20 && cur >= 0) {
            double sc = (double)batch_load_f32(w->scales, (size_t)cur);
            for (j = 0; j < C; j++) acc[j] += ba[j] * sc;
        }
        for (j = 0; j < C; j++) yt[(size_t)r * C + j] = (float)acc[j];
    }
}

// Батчевый MM: Y[r][j] = sum_t A[r,t] * B[j][t] (n == 1, как в графе
// tied lm_head). Порядок сложений — как у скалярного op_mm.
static void batch_mm_trit_rows(const vtm_tensor *a, const float *bt, int C,
                               int mm, int kk, float *yt, int r0, int r1) {
    int r, t, j;

    lut243_init();
    (void)mm;
    for (r = r0; r < r1; r++) {
        double acc[VTM_BATCH_TOKENS_MAX];
        for (j = 0; j < C; j++) acc[j] = 0.0;
        for (t = 0; t < kk; t++) {
            float wv;
            const float *bp;
            if (trit_weight_at(a, (size_t)r * (size_t)kk + (size_t)t, &wv)
                != 0)
                wv = 0.0f;   // недостижимо: границы проверены в ready
            bp = bt + (size_t)t * (size_t)C;
            for (j = 0; j < C; j++) acc[j] += (double)wv * (double)bp[j];
        }
        for (j = 0; j < C; j++) yt[(size_t)r * C + j] = (float)acc[j];
    }
}

static void batch_tmv_worker(void *p, int tid, int r0, int r1) {
    batch_mm_job *j = (batch_mm_job *)p;
    (void)tid;
    batch_tmv_trit_rows(j->w, j->xt, j->C, j->rows, j->cols, j->yt, r0, r1);
}

static void batch_mm_worker(void *p, int tid, int r0, int r1) {
    batch_mm_job *j = (batch_mm_job *)p;
    (void)tid;
    batch_mm_trit_rows(j->w, j->xt, j->C, j->rows, j->cols, j->yt, r0, r1);
}

// Батчевый TMV. Тритовые веса на SIMD — ядро 0122 (вес читается и
// распаковывается один раз на пачку), иначе — батчевые скалярные строки.
// Q4 (kind 5) — ядро 0162 vtm_q4_tmv_batch (строка разворачивается один раз
// на пачку): 0 — посчитано, -1 — нет памяти/форма не та, и вызывающий
// уходит на поштучный путь (batch_token_op → op_tmv). Плотные (fp32) — ядро
// 0159 vtm_simd_tmv_f32_batch (вектор по токенам пачки), а на скалярном
// бэкенде — vtm_scalar_dense_batch: там побитовость с прогоном по токену —
// контракт, и это прежний double-цикл interp.c, перенесённый в бэкенд.
// Аргументы уже проверены batch_tmv_ready(), поэтому отказ ядер тритов/
// плотных здесь — только NULL/отрицательные размеры, которых нет.
static int batch_tmv_kernel(const vtm_tensor *w, const float *xt, int C,
                            int rows, int cols, int transposed, float *yt,
                            int use_simd) {
    batch_mm_job job;

    if (w->kind == VTM_TENSOR_Q4) {
        if (vtm_q4_tmv_batch(yt, q4_bytes(w), w->scales,
                             w->q4_is_asym ? w->q4_mins : NULL, xt, rows, cols,
                             C, w->q4_is_asym ? 1 : 0) != 0)
            return -1;
        return 0;
    }
    if (w->kind == VTM_TENSOR_Q4K || w->kind == VTM_TENSOR_Q6K) {
#if VTM_WITH_METAL
        // Prefill (0196): все токены пачки — один dispatch на матрицу.
        // Отказ (-1: нет Metal/шейдера/формы) — прежнее CPU-ядро 0189.
        if (vtm_metal_active()
            && vtm_metal_qk_gemm(w->kind == VTM_TENSOR_Q4K ? 0 : 1, yt,
                                 qk_blocks(w), NULL, xt, rows, cols,
                                 C) == 0)
            return 0;
#endif
        // kind 6/7 (задача 0167): строка блоков GGML разворачивается один раз
        // на пачку. Отказ ядра (-1) — на поштучный путь (batch_token_op).
        {
            int rc = (w->kind == VTM_TENSOR_Q4K)
                ? vtm_q4k_tmv_batch(yt, qk_blocks(w), xt, rows, cols, C)
                : vtm_q6k_tmv_batch(yt, qk_blocks(w), xt, rows, cols, C);
            return rc == 0 ? 0 : -1;
        }
    }
    if (w->kind == VTM_TENSOR_TRIT) {
        if (use_simd && vtm_simd_tmv_blocks_batch(yt,
                                                  (const uint8_t *)w->words,
                                                  w->scales, xt, rows, cols,
                                                  C, (int)w->scale_block) == 0)
            return 0;
        job.w = w;
        job.xt = xt;
        job.C = C;
        job.rows = rows;
        job.cols = cols;
        job.transposed = transposed;
        job.yt = yt;
        vtm_parallel_rows(rows, (double)rows * (double)cols * (double)C,
                          batch_tmv_worker, &job);
        return 0;
    }
    if (use_simd
        && vtm_simd_tmv_f32_batch(yt, w->f32, xt, rows, cols, C,
                                  transposed) == 0)
        return 0;
    // Сюда попадаем и при нехватке памяти в SIMD-ядре: скалярный эталон
    // даёт тот же результат по смыслу (double-порядок) и доводит пачку.
    (void)vtm_scalar_dense_batch(yt, w->f32, xt, rows, cols, C, transposed);
    return 0;
}

// Батчевый MM: тритовая A — ядро 0122 или батчевые скалярные строки;
// Q4 A — ядро 0162 (0/-1, отказ — на поштучный путь); плотная A — ядро 0159
// (vtm_simd_mm_f32_batch) или скалярный эталон.
static int batch_mm_kernel(const vtm_tensor *a, const float *bt, int C,
                           int mm, int kk, float *yt, int use_simd) {
    batch_mm_job job;

    if (a->kind == VTM_TENSOR_Q4) {
        if (vtm_q4_mm_batch(yt, q4_bytes(a), a->scales,
                            a->q4_is_asym ? a->q4_mins : NULL, bt, mm, kk, C,
                            a->q4_is_asym ? 1 : 0) != 0)
            return -1;
        return 0;
    }
    if (a->kind == VTM_TENSOR_Q4K || a->kind == VTM_TENSOR_Q6K) {
        int rc;
#if VTM_WITH_METAL
        if (vtm_metal_active()
            && vtm_metal_qk_gemm(a->kind == VTM_TENSOR_Q4K ? 0 : 1, yt,
                                 qk_blocks(a), NULL, bt, mm, kk, C) == 0)
            return 0;
#endif
        rc = (a->kind == VTM_TENSOR_Q4K)
            ? vtm_q4k_mm_batch(yt, qk_blocks(a), bt, mm, kk, C)
            : vtm_q6k_mm_batch(yt, qk_blocks(a), bt, mm, kk, C);
        return rc == 0 ? 0 : -1;
    }
#if VTM_WITH_METAL
    if (a->kind == VTM_TENSOR_INT8) {
        // Пришло только при vtm_metal_active() (batch_mm_ready): int8-таблица
        // пачкой считается одним GEMM. Отказ — поштучный CPU-путь.
        if (vtm_metal_qk_gemm(2, yt, a->i8, a->scales, bt, mm, kk, C) == 0)
            return 0;
        return -1;
    }
#endif
    if (a->kind == VTM_TENSOR_TRIT) {
        if (use_simd && vtm_simd_mm_batch(yt, (const uint8_t *)a->words,
                                          a->scales, bt, mm, kk, C,
                                          (int)a->scale_block) == 0)
            return 0;
        job.w = a;
        job.xt = bt;
        job.C = C;
        job.rows = mm;
        job.cols = kk;
        job.transposed = 0;
        job.yt = yt;
        vtm_parallel_rows(mm, (double)mm * (double)kk * (double)C,
                          batch_mm_worker, &job);
        return 0;
    }
    if (use_simd
        && vtm_simd_mm_f32_batch(yt, a->f32, bt, mm, kk, C) == 0)
        return 0;
    (void)vtm_scalar_dense_batch(yt, a->f32, bt, mm, kk, C, 0);
    return 0;
}

static int batch_buf(float **p, size_t *cap, size_t need) {
    float *q;
    if (*cap >= need) return 1;
    q = (float *)realloc(*p, (need ? need : 1u) * sizeof(float));
    if (!q) return 0;
    *p = q;
    *cap = need;
    return 1;
}

// Указатель на данные тензора для токена j: у активации — своя копия,
// у общего (вес, KV-кэш) — сам тензор.
static const float *batch_src(const vtm_t *m, const batch_scratch *b,
                              uint32_t idx, int j) {
    if (b->local[idx]) return b->mem + (size_t)j * b->slot + b->off[idx];
    return m->tensors[idx].f32;
}

// Готов ли TMV к батчеву ядру. Консервативно: всё нестандартное уходит в
// путь по токену, где сообщение об ошибке даёт сам op_tmv.
static int batch_tmv_ready(vtm_t *m, const vtm_instr *in,
                           const batch_scratch *b, int *rows, int *cols,
                           int *transposed) {
    const vtm_tensor *w, *x, *y;
    int tr = 0;

    if (!batch_backend_enabled(m)) return 0;
    if (in->a == VTM_NO_TENSOR || in->b == VTM_NO_TENSOR
        || in->dst == VTM_NO_TENSOR)
        return 0;
    if (in->a >= m->n_tensors || in->b >= m->n_tensors
        || in->dst >= m->n_tensors)
        return 0;
    if (in->dst == in->b) return 0;           // op_tmv такое отвергает
    if (b->local[in->a] || !b->local[in->dst]) return 0;
    w = &m->tensors[in->a];
    x = &m->tensors[in->b];
    y = &m->tensors[in->dst];
    if (w->ndim != 2) return 0;
    if (!x->f32 || !y->f32) return 0;
    if (w->kind == VTM_TENSOR_Q4) {
        uint64_t ng;
        // Q4 (kind 5) остаётся упакованным и в пачке: ядро 0162 разворачивает
        // строку один раз на пачку. Условия — те же, что у поштучного op_tmv:
        // транспонирование не поддержано, нужны байты, масштабы и (для Q4_1)
        // минимумы; блок масштаба — 32.
        if ((in->flags & VTM_FLAG_TMV_TRANSPOSED) != 0) return 0;
        if (!w->scales || !q4_bytes(w)) return 0;
        if (w->q4_is_asym && !w->q4_mins) return 0;
        if (w->scale_block != VTM_Q4_GROUP_SIZE) return 0;
        ng = ((uint64_t)w->n_elements + VTM_Q4_GROUP_SIZE - 1u)
           / VTM_Q4_GROUP_SIZE;
        if ((uint64_t)w->n_scales < ng) return 0;
        *rows = (int)w->dims[0];
        *cols = (int)w->dims[1];
    } else if (w->kind == VTM_TENSOR_Q4K || w->kind == VTM_TENSOR_Q6K) {
        uint64_t nb;
        // kind 6/7 (задача 0167): блоки GGML, ядро vtm_q4k/q6k_*_batch
        // деквантизует строку один раз на пачку. Условия — как у поштучного
        // req_q4k, плюс кратность cols блоку 256: иначе строка начинается не
        // с границы блока, и ядро отказывает (поштучный путь умеет).
        //
        // Пачка меньше 4 токенов — по токену: батчевое ядро kind 6/7 считает
        // токены четвёрками, а остаток 1-3 идёт скалярным double-циклом по
        // всей строке, и на 3 токенах это дороже трёх поштучных GEMV (замер
        // 0179: промпт 3 токена — пачка 3,9 с против 3,0 с по токену).
        // У MOE-графа потолок пачки свой, но короткий промпт остаётся
        // коротким: без этого правила батчевый prefill 3-токенного промпта
        // был бы медленнее прежнего пути.
        if (b->C < VTM_DENSE_BATCH_MIN) return 0;
        if ((in->flags & VTM_FLAG_TMV_TRANSPOSED) != 0) return 0;
        if (!w->qblocks || w->scale_block != VTM_Q4K_BLOCK_VALUES) return 0;
        nb = ((uint64_t)w->n_elements + VTM_Q4K_BLOCK_VALUES - 1u)
           / VTM_Q4K_BLOCK_VALUES;
        if ((uint64_t)w->n_qblocks != nb) return 0;
        *rows = (int)w->dims[0];
        *cols = (int)w->dims[1];
        if (*cols % (int)VTM_Q4K_BLOCK_VALUES != 0) return 0;
    } else if (w->kind == VTM_TENSOR_TRIT) {
        if (!w->words || !w->scales) return 0;
        if (w->scale_block != VTM_SCALE_BLOCK_128
            && w->scale_block != VTM_SCALE_BLOCK_160)
            return 0;
        *rows = (int)w->dims[0];
        *cols = (int)w->dims[1];
    } else {
        if (w->kind < VTM_TENSOR_F32 || w->kind > VTM_TENSOR_BF16
            || !w->f32)
            return 0;
        // Мелкая пачка плотных весов: ядро 0159 векторизует по токенам
        // (минимум 4 ленты). На 2-3 токенах выгоднее GEMV по токену —
        // поэтому не берём инструкцию в батч, и batch_token_op посчитает её
        // через op_tmv/vtm_simd_gemv_f32 (вес читается N раз, но SIMD).
        if (b->C < VTM_DENSE_BATCH_MIN) return 0;
        tr = (in->flags & VTM_FLAG_TMV_TRANSPOSED) != 0;
        *rows = tr ? (int)w->dims[1] : (int)w->dims[0];
        *cols = tr ? (int)w->dims[0] : (int)w->dims[1];
    }
    if (*rows <= 0 || *cols <= 0) return 0;
    if (x->n_elements != (uint32_t)*cols || y->n_elements != (uint32_t)*rows)
        return 0;
    *transposed = tr;
    return 1;
}

// --- 0214: очередь GPU-матриц пачки ----------------------------------------
//
// Подряд идущие матрицы слоя (q/k/v, gate/up) кодируются в ОДИН командный
// буфер: CPU ставит dispatch'и и ждёт GPU только когда числа правда нужны —
// перед первой не-GEMM инструкцией (она читает активации на хосте), перед
// копированием «умершего» тензора в машину и в конце пачки. До 0214 каждая
// матрица была отдельным командным буфером с ожиданием.
//
// Диагностика: сколько времени ушло на ожидание — vtm_metal_stats.wait_ns;
// сколько суммарно занял GPU — там же gpu_ns (см. bench_backend --metal).
#if VTM_WITH_METAL
static int batch_gpu_flush(batch_scratch *b) {
    int rc;

    if (b->gpu_failed) return -1;
    if (b->gpu_npend == 0) return 0;
    b->gpu_npend = 0;
    rc = vtm_metal_gemm_flush();
    if (rc != 0) b->gpu_failed = 1;
    return rc;
}

static void batch_gpu_track(batch_scratch *b, uint32_t t) {
    if (b->gpu_npend >= (int)(sizeof b->gpu_pend / sizeof b->gpu_pend[0]))
        (void)batch_gpu_flush(b);
    if (b->gpu_npend < (int)(sizeof b->gpu_pend / sizeof b->gpu_pend[0]))
        b->gpu_pend[b->gpu_npend++] = t;
}

// Правда ли, что на этом pc в машину копируется тензор, который ещё пишет GPU:
// только тогда ждать обязательно (у «умер на чтении» тензора значение уже
// готово — его писал кто-то раньше).
static int batch_gpu_store_hazard(const batch_scratch *b, uint32_t pc) {
    int q;
    uint32_t k;

    if (b->gpu_npend == 0) return 0;
    for (k = 0; k < b->n_local; k++) {
        uint32_t t = b->idx[k];

        if (b->last[t] != pc) continue;
        for (q = 0; q < b->gpu_npend; q++)
            if (b->gpu_pend[q] == t) return 1;
    }
    return 0;
}
#else
// Сборка без Metal (в т.ч. харнессы в тестах): макросы-заглушки, чтобы
// -Werror не ругался на неиспользуемые функции.
#define batch_gpu_flush(b)           ((void)(b), 0)
#define batch_gpu_store_hazard(b, pc) ((void)(b), (void)(pc), 0)
#define batch_gpu_track(b, t)        ((void)(b), (void)(t))
#endif

static vtm_status batch_tmv_apply(vtm_t *m, uint32_t pc,
                                  const vtm_instr *in,
                                  batch_scratch *b, int *handled) {
    const vtm_tensor *w;
    int rows, cols, tr, j, r, t;
    size_t xn, yn;

    *handled = 0;
    if (!batch_tmv_ready(m, in, b, &rows, &cols, &tr)) return VTM_OK;
    w = &m->tensors[in->a];
#if VTM_WITH_METAL
    // 0214: нулевые копии. Ядро само читает вход пачки по шагу слота и пишет
    // выход туда же — ни транспонирования входа, ни разноски выхода на хосте
    // (до 0214 это была примерно половина «хостового» времени prefill).
    if (vtm_metal_active() && !tr
        && (w->kind == VTM_TENSOR_Q4K || w->kind == VTM_TENSOR_Q6K)
        && w->qblocks) {
        const float *x0 = batch_src(m, b, in->b, 0);
        float *y0 = b->mem + b->off[in->dst];
        int xs = b->local[in->b] ? (int)b->slot : 0;

        if (vtm_metal_qk_gemm_arena(w->kind == VTM_TENSOR_Q4K ? 0 : 1,
                                    qk_blocks(w), NULL, rows, cols, b->C, x0,
                                    xs, y0, (int)b->slot) == 0) {
            batch_gpu_track(b, in->dst);
            *handled = 1;
            return VTM_OK;
        }
        // Не взялось (старый metallib, выравнивание, буфер не zero-copy):
        // ниже — прежний путь с копиями. Ошибка Metal тоже здесь: он уже
        // выключил режим, а vtm_metal_active() выше это отсечёт на следующей.
    }
#endif
    // CPU-путь читает и пишет активации пачки: незакрытая группа обязана быть
    // посчитана, иначе она затрёт те же места арены из-под CPU.
    if (batch_gpu_flush(b) != 0) return VTM_E_UNSUPPORTED;
    xn = (size_t)cols * (size_t)b->C;
    yn = (size_t)rows * (size_t)b->C;
    if (!batch_buf(&b->xt, &b->xcap, xn) || !batch_buf(&b->yt, &b->ycap, yn))
        return fail(m, pc, VTM_E_NOMEM, "батчевый TMV: нет памяти");

    for (j = 0; j < b->C; j++) {
        const float *xs = batch_src(m, b, in->b, j);
        for (t = 0; t < cols; t++) b->xt[(size_t)t * b->C + j] = xs[t];
    }
    if (batch_tmv_kernel(w, b->xt, b->C, rows, cols, tr, b->yt,
                         batch_use_simd(m)) != 0)
        return VTM_OK;   // handled == 0: batch_token_op пойдёт по токену

    for (j = 0; j < b->C; j++) {
        float *ys = b->mem + (size_t)j * b->slot + b->off[in->dst];
        for (r = 0; r < rows; r++)
            ys[r] = b->yt[(size_t)r * b->C + j];
    }
    *handled = 1;
    return VTM_OK;
}

// MM с n == 1 (граф tied lm_head). A общая, B и Y — на токен.
static int batch_mm_ready(vtm_t *m, const vtm_instr *in,
                          const batch_scratch *b, int *mm, int *kk) {
    const vtm_tensor *a, *bv, *y;

    if (!batch_backend_enabled(m)) return 0;
    if (in->a == VTM_NO_TENSOR || in->b == VTM_NO_TENSOR
        || in->dst == VTM_NO_TENSOR)
        return 0;
    if (in->a >= m->n_tensors || in->b >= m->n_tensors
        || in->dst >= m->n_tensors)
        return 0;
    if (b->local[in->a] || !b->local[in->dst]) return 0;
    if (in->dst == in->a || in->dst == in->b) return 0;
    a = &m->tensors[in->a];
    bv = &m->tensors[in->b];
    y = &m->tensors[in->dst];
    if (a->ndim != 2 || bv->ndim != 2 || y->ndim != 2) return 0;
    if (bv->dims[1] != 1 || y->dims[1] != 1) return 0;
    *mm = (int)a->dims[0];
    *kk = (int)a->dims[1];
    if (*mm <= 0 || *kk <= 0) return 0;
    if (bv->dims[0] != (uint32_t)*kk || y->dims[0] != (uint32_t)*mm)
        return 0;
    if (!bv->f32 || !y->f32) return 0;
    if (a->kind == VTM_TENSOR_Q4) {
        uint64_t n = (uint64_t)*mm * (uint64_t)*kk;
        // Q4 A в пачке — ядро 0162; условия те же, что у op_mm: упакованные
        // байты, масштабы, минимумы для Q4_1, блок 32.
        if (!a->scales || !q4_bytes(a)) return 0;
        if (a->q4_is_asym && !a->q4_mins) return 0;
        if (a->scale_block != VTM_Q4_GROUP_SIZE) return 0;
        if ((uint64_t)a->n_elements < n) return 0;
        if ((uint64_t)a->n_scales
            < (n + VTM_Q4_GROUP_SIZE - 1u) / VTM_Q4_GROUP_SIZE) return 0;
    } else if (a->kind == VTM_TENSOR_Q4K || a->kind == VTM_TENSOR_Q6K) {
        uint64_t n = (uint64_t)*mm * (uint64_t)*kk;
        uint64_t nb = ((uint64_t)a->n_elements + VTM_Q4K_BLOCK_VALUES - 1u)
                    / VTM_Q4K_BLOCK_VALUES;
        // Как у TMV kind 6/7: пачка меньше 4 токенов — по токену (я бatчевого
        // ядра считает четвёрками, хвост 1-3 — скалярным double-циклом).
        if (b->C < VTM_DENSE_BATCH_MIN) return 0;
        if (!a->qblocks || a->scale_block != VTM_Q4K_BLOCK_VALUES) return 0;
        if ((uint64_t)a->n_qblocks != nb) return 0;
        if ((uint64_t)a->n_elements < n) return 0;
        if (*kk % (int)VTM_Q4K_BLOCK_VALUES != 0) return 0;
    } else if (a->kind == VTM_TENSOR_INT8) {
#if VTM_WITH_METAL
        // int8 lm_head пачкой — только GPU-ядро (0196); без Metal — прежний
        // поштучный путь через batch_token_op.
        if (!vtm_metal_active()) return 0;
        if (!a->i8 || !a->scales) return 0;
        if (a->scale_block != VTM_SCALE_BLOCK_128) return 0;
        if (b->C < VTM_DENSE_BATCH_MIN) return 0;
        if ((uint64_t)a->n_elements < (uint64_t)*mm * (uint64_t)*kk) return 0;
        return 1;
#else
        return 0;
#endif
    } else if (a->kind == VTM_TENSOR_TRIT) {
        uint64_t n = (uint64_t)*mm * (uint64_t)*kk;
        if (!a->words || !a->scales) return 0;
        if (a->scale_block != VTM_SCALE_BLOCK_128
            && a->scale_block != VTM_SCALE_BLOCK_160)
            return 0;
        if (a->n_elements < n) return 0;
        if ((uint64_t)a->n_scales < (n + a->scale_block - 1u) / a->scale_block)
            return 0;
    } else if (a->kind < VTM_TENSOR_F32 || a->kind > VTM_TENSOR_BF16
               || !a->f32) {
        return 0;
    } else if (b->C < VTM_DENSE_BATCH_MIN) {
        // Мелкая пачка плотной A — по токену через GEMV: батчевое ядро 0159
        // векторизует по токенам (4 ленты), на 2-3 токенах это дороже.
        return 0;
    }
    return 1;
}

// 0214: attention пачки на GPU. Граф модели — декодный (q_len == 1 на токен),
// поэтому пачка = C независимых «декодных» вниманий: у токена i видимы ключи
// [max(0, pos+imm+1-win), pos+imm], что ядро vtm_attn_prefill и считает.
// K/V всех токенов пачки уже в кольце (KVW идёт раньше по графу).
static vtm_status batch_attn_apply(vtm_t *m, uint32_t pc, const vtm_instr *in,
                                   batch_scratch *b, int pos0, int *handled) {
#if VTM_WITH_METAL
    const vtm_tensor *q, *k, *v, *out;
    int heads, hd, kv_dim, n_kv, ctx, win;
    long long first;

    *handled = 0;
    if (!vtm_metal_active()) return VTM_OK;
    if (in->a == VTM_NO_TENSOR || in->b == VTM_NO_TENSOR
        || in->c == VTM_NO_TENSOR || in->dst == VTM_NO_TENSOR)
        return VTM_OK;
    if (in->a >= m->n_tensors || in->b >= m->n_tensors
        || in->c >= m->n_tensors || in->dst >= m->n_tensors)
        return VTM_OK;
    if (!b->local[in->dst] || !b->local[in->a] || b->local[in->b]
        || b->local[in->c])
        return VTM_OK;
    q = &m->tensors[in->a];
    k = &m->tensors[in->b];
    v = &m->tensors[in->c];
    out = &m->tensors[in->dst];
    if (q->ndim != 3 || out->ndim != 3 || k->ndim != 2 || v->ndim != 2)
        return VTM_OK;
    // Только декодная форма: одна строка Q на токен (иначе длина Q — пачка).
    if (q->dims[1] != 1 || out->dims[1] != 1) return VTM_OK;
    if (out->dims[0] != q->dims[0] || out->dims[2] != q->dims[2])
        return VTM_OK;
    heads = (int)q->dims[0];
    hd = (int)q->dims[2];
    ctx = (int)k->dims[0];
    kv_dim = (int)k->dims[1];
    if (!q->f32 || !out->f32 || !k->f32 || !v->f32) return VTM_OK;
    if ((int)v->dims[0] != ctx || (int)v->dims[1] != kv_dim) return VTM_OK;
    if (hd <= 0 || hd > 256 || kv_dim <= 0 || kv_dim % hd != 0) return VTM_OK;
    n_kv = kv_dim / hd;
    if (n_kv <= 0 || heads % n_kv != 0) return VTM_OK;
    win = (int)kv_window(m, (uint32_t)ctx);
    if (win <= 0) return VTM_OK;
    first = (long long)pos0 + (long long)in->imm;
    if (first < 0) return VTM_OK;
    {
        float *o0 = b->mem + b->off[in->dst];
        const float *q0 = b->mem + b->off[in->a];

        if (vtm_metal_attn_prefill(o0, q0, k->f32, v->f32, heads, n_kv, hd,
                                   kv_dim, win, b->C, (int)first,
                                   (int)b->slot, (int)b->slot) == 0) {
            batch_gpu_track(b, in->dst);
            *handled = 1;
        }
    }
    (void)pc;
    return VTM_OK;
#else
    (void)m; (void)pc; (void)in; (void)b; (void)pos0; (void)handled;
    return VTM_OK;
#endif
}

// Диагностика (VTM_BATCH_TRACE=1): нужна и счётчикам 0215 ниже.
static int batch_trace_enabled(void) {
    const char *e = getenv("VTM_BATCH_TRACE");
    return e && *e && *e != '0';
}

// 0215: сколько раз сработал lm_head-last / SAMP-last (диагностика в отчёте
// VTM_BATCH_TRACE: иначе «SAMP 0,4 с» не отличить от «оптимизация не
// включилась и логиты по-прежнему считаются для всех токенов»).
static uint64_t g_bt_lmhead_last, g_bt_samp_last;

// 0215: можно ли в этой пачке посчитать lm_head только для последнего токена.
//
// Пропуск SAMP'ов у C-1 токенов ничего не меняет в ответе, только если SAMP
// детерминирован (чистый argmax — ни одного обращения к ГПСЧ; это проверяет
// batch_classify по imm инструкции) и штраф за повторы выключен (историю
// сэмплера тогда никто не читает).
//
// Параметры сэмплера ленивые — их выставляет первый SAMP; здесь зовём тот же
// samp_state_begin(), что и он, поэтому штраф проверяется по тем же числам
// (включая VTM_REP_PENALTY из окружения), а не по нулям.
//
// Почему нельзя пропускать SAMP при стохастической стратегии: каждый SAMP
// тянет из ГПСЧ число, и C-1 пропущенных сдвинули бы поток — декод разошёлся
// бы с поштучным путём. Поэтому там оптимизация не включается.
static int batch_samp_skip_ok(vtm_t *m, batch_scratch *b) {
    if (b->samp_skip < 0) {
        const char *e = getenv("VTM_BATCH_LAST");   // A/B: 0 — как до 0215
        int ok = 1;

        if (e && *e && *e == '0') {
            b->samp_skip = 0;
            return 0;
        }
        samp_state_begin(m);
        ok = m->samp_repetition_penalty == VTM_DEFAULT_REPETITION_PENALTY
          || m->samp_repetition_window <= 0;
        b->samp_skip = ok ? 1 : 0;
    }
    return b->samp_skip == 1;
}

static vtm_status batch_mm_apply(vtm_t *m, uint32_t pc,
                                 const vtm_instr *in,
                                 batch_scratch *b, int *handled) {
    const vtm_tensor *a;
    int mm, kk, j, r, t;
    int C;                    // сколько токенов реально считается
    int last_only = 0;        // 0215: считаем только последний токен пачки
    size_t bn, yn;

    *handled = 0;
    if (!batch_mm_ready(m, in, b, &mm, &kk)) return VTM_OK;
    a = &m->tensors[in->a];
    C = b->C;
    // 0215: lm_head только для последнего токена пачки. Признак (dst читают
    // только SAMP'ы, а их токен никому дальше не нужен) посчитан в
    // batch_classify; здесь проверяется ещё и сэмплер (см. batch_samp_skip_ok).
    if (C > 1 && b->mm_last_only && b->mm_last_only[in->dst]
        && batch_samp_skip_ok(m, b)) {
        last_only = 1;
        C = 1;
        b->samp_logits = in->dst;
        g_bt_lmhead_last += (batch_trace_enabled() ? 1u : 0u);
    }
#if VTM_WITH_METAL
    // 0214: то же для tied lm_head — Q4_K/Q6_K/int8 прямо в арену.
    if (vtm_metal_active()
        && (a->kind == VTM_TENSOR_Q4K || a->kind == VTM_TENSOR_Q6K
            || a->kind == VTM_TENSOR_INT8)
        && (a->kind == VTM_TENSOR_INT8 ? (a->i8 && a->scales)
                                       : a->qblocks != NULL)) {
        const float *x0 = batch_src(m, b, in->b, last_only ? b->C - 1 : 0);
        float *y0 = last_only
                  ? b->mem + (size_t)(b->C - 1) * b->slot + b->off[in->dst]
                  : b->mem + b->off[in->dst];
        int xs = (b->local[in->b] && !last_only) ? (int)b->slot : 0;
        int kind = a->kind == VTM_TENSOR_Q4K ? 0
                 : (a->kind == VTM_TENSOR_Q6K ? 1 : 2);
        const void *wb = kind == 2 ? (const void *)a->i8 : qk_blocks(a);

        // 0214: если dst этой MM больше никто не тронет (в графе это tied
        // lm_head — после него только HALT/сэмплинг), в машину попадёт лишь
        // слот ПОСЛЕДНЕГО токена пачки (batch_store_one). 0215 добавил случай,
        // когда логиты читает ещё и SAMP: тогда условие last[dst] == pc не
        // выполняется, и решение принимает last_only выше.
        if (!last_only && b->last[in->dst] == pc && b->local[in->dst]) {
            last_only = 1;
            C = 1;
            b->samp_logits = VTM_NO_TENSOR;   // это не lm_head, SAMP не при чём
            x0 = batch_src(m, b, in->b, b->C - 1);
            y0 = b->mem + (size_t)(b->C - 1) * b->slot + b->off[in->dst];
            xs = 0;             // один вектор на все токены (их один)
        }
        if (vtm_metal_qk_gemm_arena(kind, wb,
                                    kind == 2 ? a->scales : NULL, mm, kk,
                                    C, x0, xs, y0, (int)b->slot) == 0) {
            batch_gpu_track(b, in->dst);
            *handled = 1;
            return VTM_OK;
        }
        // Ядро отказало — дочитываем CPU-путём все C токенов: last_only
        // сбрасываем, иначе в слотах остальных токенов не будет логитов.
        if (last_only) {
            last_only = 0;
            C = b->C;
            b->samp_logits = VTM_NO_TENSOR;
        }
    }
#endif
    if (batch_gpu_flush(b) != 0) return VTM_E_UNSUPPORTED;
    // 0215: lm_head-last считает один вектор, но батчевые ядра kind 5/6/7
    // разворачивают токены четвёрками и хвост 1-3 добивают скалярным
    // double-циклом по всей строке — на 151 936 строках это в разы дороже
    // самой работы (замер: C=1 — 230 мс, C=4 — 20 мс). Поэтому один нужный
    // токен дублируется до четвёрки, а читается/пишется только его столбец.
    {
        int Ck = last_only ? VTM_DENSE_BATCH_MIN : C;

        bn = (size_t)kk * (size_t)Ck;
        yn = (size_t)mm * (size_t)Ck;
        if (!batch_buf(&b->xt, &b->xcap, bn)
            || !batch_buf(&b->yt, &b->ycap, yn))
            return fail(m, pc, VTM_E_NOMEM, "батчевый MM: нет памяти");

        for (j = 0; j < Ck; j++) {
            const float *bs = batch_src(m, b, in->b, last_only ? b->C - 1 : j);
            for (t = 0; t < kk; t++)
                b->xt[(size_t)t * (size_t)Ck + j] = bs[t];
        }
        if (batch_mm_kernel(a, b->xt, Ck, mm, kk, b->yt,
                            batch_use_simd(m)) != 0) {
            // Ядро отказало — MM пойдёт по токену (batch_token_op), а значит
            // логиты будут у всех токенов. Признак lm_head-last снимаем: SAMP
            // обязан исполняться по всем токенам, как раньше.
            b->samp_logits = VTM_NO_TENSOR;
            return VTM_OK;   // handled == 0: batch_token_op пойдёт по токену
        }
        // Столбцы дубля — те же числа, поэтому годится любой; берём последний.
        j = last_only ? Ck - 1 : 0;
        for (; j < Ck; j++) {
            float *ys = b->mem + (size_t)(last_only ? b->C - 1 : j) * b->slot
                      + b->off[in->dst];
            for (r = 0; r < mm; r++)
                ys[r] = b->yt[(size_t)r * (size_t)Ck + j];
        }
    }
    *handled = 1;
    return VTM_OK;
}

// Диагностика батчевого пути (VTM_BATCH_TRACE=1). --trace-summary для него не
// работает: она включает поштучный путь (трасса — «инструкция на токен»),
// поэтому без этого счётчика «пачка идёт 19 с» было бы чёрным ящиком: не видно,
// сколько из них MOE, сколько TMV и сколько ожидания I/O.
#define VTM_BATCH_OP_MAX 32
static uint64_t g_bt_ns[VTM_BATCH_OP_MAX], g_bt_calls[VTM_BATCH_OP_MAX];

static void batch_trace_report(int ntok) {
    uint64_t total = 0;
    int i;

    for (i = 0; i < VTM_BATCH_OP_MAX; i++) total += g_bt_ns[i];
    fprintf(stderr, "VTM BATCH: токенов=%d, всего=%.3f с (по инструкциям)\n",
            ntok, (double)total / 1e9);
    for (i = 0; i < VTM_BATCH_OP_MAX; i++) {
        if (!g_bt_calls[i]) continue;
        fprintf(stderr, "  op=0x%02x вызовов=%llu время=%.3f с (%.1f%%)\n", i,
                (unsigned long long)g_bt_calls[i],
                (double)g_bt_ns[i] / 1e9,
                total ? 100.0 * (double)g_bt_ns[i] / (double)total : 0.0);
    }
    if (g_bt_lmhead_last || g_bt_samp_last)
        fprintf(stderr, "  lm_head-last: %llu пачек, SAMP-last: %llu\n",
                (unsigned long long)g_bt_lmhead_last,
                (unsigned long long)g_bt_samp_last);
}

// Роутер пачки по токенам параллельно (по одному токену на строку). Счёт
// идёт той же функцией и в том же порядке (double, по i), что и поштучно,
// поэтому это только скорость: на 30B роутер — 128 экспертов × 2048 на токен,
// то есть ~1 с на 77 токенов одним потоком; в MOE это видно как «лишние»
// секунды сверх fetch/compute.
typedef struct {
    const vtm_t *m;
    const moe_geom *g;
    const batch_scratch *b;
    uint32_t x_idx;
    double *logits;   // [C][n_experts]
} moe_route_job;

static void moe_route_rows(void *p, int tid, int r0, int r1) {
    moe_route_job *job = (moe_route_job *)p;
    int ne = job->g->n_experts;
    int j;

    (void)tid;
    for (j = r0; j < r1; j++) {
        const float *xj = batch_src(job->m, job->b, job->x_idx, j);
        if (!xj) continue;
        moe_route_logits(job->g, xj, job->logits + (size_t)j * (size_t)ne);
    }
}

// Выделить (или переиспользовать) рабочие буферы батчевого MOE. Растут только
// при увеличении пачки или смене геометрии MOE — у 30B она одна на все 48
// слоёв, поэтому на прогон приходится одно выделение вместо 144 (по одному на
// слой и пачку в 0179). Возвращает 0, если памяти нет: вызывающий уходит в
// поштучный путь, как и при непригодной геометрии.
static int batch_moe_ws_reserve(batch_moe_ws *w, int C, int top_k, int hidden,
                                int inter, int n_experts) {
    size_t nsel = (size_t)C * (size_t)top_k;
    size_t part_n = nsel * (size_t)hidden;
    size_t log_n = (size_t)C * (size_t)n_experts;
    size_t work_n = (size_t)C * ((size_t)hidden * 2u + (size_t)inter * 3u);
    float *part = NULL, *work = NULL;
    double *all_logits = NULL, *logits = NULL, *weights = NULL, *acc1 = NULL;
    int *chosen = NULL, *list = NULL, *count = NULL, *start = NULL, *pos = NULL;
    int *uniq = NULL;

    if (w->part && w->cap_C >= C && w->top_k == top_k && w->hidden == hidden
        && w->inter == inter && w->n_experts == n_experts)
        return 1;
    batch_moe_ws_drop(w);
    part = (float *)calloc(part_n ? part_n : 1u, sizeof *part);
    work = (float *)calloc(work_n ? work_n : 1u, sizeof *work);
    all_logits = (double *)calloc(log_n ? log_n : 1u, sizeof *all_logits);
    logits = (double *)calloc((size_t)n_experts, sizeof *logits);
    weights = (double *)calloc(nsel ? nsel : 1u, sizeof *weights);
    acc1 = (double *)calloc((size_t)hidden, sizeof *acc1);
    chosen = (int *)calloc(nsel ? nsel : 1u, sizeof *chosen);
    list = (int *)calloc(nsel ? nsel : 1u, sizeof *list);
    count = (int *)calloc((size_t)n_experts, sizeof *count);
    start = (int *)calloc((size_t)n_experts, sizeof *start);
    pos = (int *)calloc((size_t)n_experts, sizeof *pos);
    uniq = (int *)calloc((size_t)n_experts, sizeof *uniq);
    if (!part || !work || !all_logits || !logits || !weights || !acc1
        || !chosen || !list || !count || !start || !pos || !uniq) {
        free(part); free(work); free(all_logits); free(logits);
        free(weights); free(acc1); free(chosen); free(list); free(count);
        free(start); free(pos); free(uniq);
        return 0;
    }
    w->top_k = top_k;
    w->hidden = hidden;
    w->inter = inter;
    w->n_experts = n_experts;
    w->cap_C = C;
    w->part = part;
    w->work = work;
    w->all_logits = all_logits;
    w->logits = logits;
    w->weights = weights;
    w->acc1 = acc1;
    w->chosen = chosen;
    w->list = list;
    w->count = count;
    w->start = start;
    w->pos = pos;
    w->uniq = uniq;
    return 1;
}

// --- батчевый MOE (задача 0179) --------------------------------------------
//
// Зачем. Поштучный prefill считает каждый токен отдельным проходом, поэтому
// банк эксперта читается заново для каждого выбравшего его токена: на 77
// токенах это 77·8 = 616 обращений к экспертам на слой (по 3 банка каждое) при
// 128 существующих экспертах. При C=32 уникальных ~112, при C=77 — 127, то
// есть 4,8× меньше байт: ~18,5 ГБ (вся секция экспертов ровно один раз) вместо
// ~90 ГБ. Это и есть TTFT.
//
// Как. Токены пачки делятся на группы по эксперту (top-8 у каждого свой, но
// пересекаются сильно). Для группы: банк эксперта берётся из pread-кэша один
// раз (одна закреплённая тройка на группу), а gate/up/down считаются батчевыми
// ядрами kind 6/7 (vtm_q4k_tmv_batch/vtm_q6k_tmv_batch — строка веса
// разворачивается один раз на группу). silu и произведение — по всей группе.
// Выход эксперта для каждого токена группы кладётся в part[токен][k], а в конце
// вклады складываются в порядке k — так же, как в поштучном op_moe.
//
// Почему это не меняет выбора токена. Роутер, softmax, top-k и нормировка —
// общий код с поштучным путём (moe_route): выбор экспертов совпадает
// побитово. Группировка меняет только порядок, в котором в acc одного токена
// приходят его эксперты, а не набор слагаемых; ядра kind 6/7 в пачке считают
// ту же сумму в f32-порядке (поштучный путь — int8-dot по под-блокам), поэтому
// расхождение выхода MOE — 1e-7, а не «другой эксперт».
//
// Запасной путь. Если геометрия инструкции не та (или нет памяти), *handled
// остаётся 0 и инструкция считается поштучно — как до 0179. dst при этом не
// тронут: всё копится в acc, поэтому «начали пачкой, бросили» безопасно.
static vtm_status batch_moe_apply(vtm_t *m, uint32_t pc, const vtm_instr *in,
                                  batch_scratch *b, int *handled) {
    vtm_status st = VTM_OK;
    moe_geom g;
    moe_source src;
    batch_moe_ws *ws = &b->moe_ws;
    int use_pread;
    int C = b->C;
    int top_k, hidden, inter, n_experts;
    int j, k, t, e, ne, nt;
    size_t nsel, i;
    int *chosen, *count, *start, *pos;
    int *list, *uniq;
    double *weights, *logits, *acc1;
    double *all_logits;
    float *part, *work;
    int (*silu)(float *, const float *, int);
    int exact = 0;

    *handled = 0;
    if (C < 1 || !moe_batch_enabled()) return VTM_OK;
    // 0214: MOE-пачка считает на CPU и читает активации — дождаться GPU.
    if (batch_gpu_flush(b) != 0) return VTM_E_UNSUPPORTED;
    // dst — активация токена: писать в общий тензор «всей пачкой» нельзя
    // (поштучный путь делает y += acc на каждый токен, то есть копит сумму).
    if (in->dst == VTM_NO_TENSOR || in->dst >= b->n_tensors
        || !b->local[in->dst])
        return VTM_OK;
    if ((st = moe_geom_init(m, pc, in, &g)) != VTM_OK) return VTM_OK;

    top_k = g.top_k;
    hidden = g.hidden;
    inter = g.inter;
    n_experts = g.n_experts;
    nsel = (size_t)C * (size_t)top_k;

    // Буферы — из batch_scratch (0181): одно выделение на прогон, а не на
    // каждый слой каждой пачки. part[токен][k][i] — выход эксперта, которого
    // токен выбрал k-м. Копим сюда, а не в acc[токен], чтобы сложить вклады в
    // том же порядке, что и поштучный путь (k по возрастанию): тогда при
    // VTM_MOE_BATCH_KERNEL=0 (поштучные ядра) результат побитово равен
    // поштучному пути, а при батчевых ядрах отличается только их арифметикой.
    if (!batch_moe_ws_reserve(ws, C, top_k, hidden, inter, n_experts)) {
        st = fail(m, pc, VTM_E_NOMEM, "MOE (пачка): нет памяти под буферы");
        goto done;
    }
    chosen = ws->chosen;
    count = ws->count;
    start = ws->start;
    pos = ws->pos;
    uniq = ws->uniq;
    list = ws->list;
    weights = ws->weights;
    logits = ws->logits;
    all_logits = ws->all_logits;
    part = ws->part;
    acc1 = ws->acc1;
    work = ws->work;
    if (!chosen || !count || !start || !pos || !uniq || !list || !weights
        || !logits || !part || !acc1 || !work || !all_logits) {
        st = fail(m, pc, VTM_E_NOMEM, "MOE (пачка): нет памяти под буферы");
        goto done;
    }
    // Счётчики групп копятся между вызовами, а part переиспользуется: всё, что
    // читается до записи, обнуляется здесь (остальное пишется по месту).
    memset(count, 0, (size_t)n_experts * sizeof *count);
    memset(uniq, 0, (size_t)n_experts * sizeof *uniq);

    // 1. Роутер по каждому токену — тем же кодом, что и поштучно. Логиты всех
    //    токенов считаются параллельно (строки независимы), выбор top-k —
    //    последовательно: он дешёвый и трогает общий счётчик трассы.
    {
        moe_route_job rj;

        rj.m = m;
        rj.g = &g;
        rj.b = b;
        rj.x_idx = in->b;
        rj.logits = all_logits;
        vtm_parallel_rows(C, (double)C * (double)n_experts * (double)hidden,
                          moe_route_rows, &rj);
        for (j = 0; j < C; j++) {
            const float *xj = batch_src(m, b, in->b, j);
            if (!xj) goto done;
            for (t = 0; t < n_experts; t++)
                logits[t] = all_logits[(size_t)j * (size_t)n_experts
                                       + (size_t)t];
            moe_route_pick(&g, pc, logits, chosen + (size_t)j * top_k,
                           weights + (size_t)j * top_k);
        }
    }

    // 2. Группы: count[e] — сколько обращений к эксперту, list[] — индексы
    //    обращений (j*top_k + k) в порядке появления, uniq[] — эксперты в
    //    порядке первого спроса (он же порядок чтения и счёта).
    for (i = 0; i < nsel; i++) count[chosen[i]]++;
    ne = 0;
    for (e = 0; e < n_experts; e++) {
        start[e] = pos[e] = (e ? start[e - 1] + count[e - 1] : 0);
        if (count[e]) uniq[ne++] = e;
    }
    for (i = 0; i < nsel; i++) list[pos[chosen[i]]++] = (int)i;

    moe_cache_init();
    moe_source_init(m, &src);
    use_pread = src.use && g_moe_cache.ready && !g_moe_cache.disabled;
    if (use_pread) moe_pf_start();
    if (use_pread && ne > 0) {
        // Очередь — весь набор экспертов пачки сразу: воркеры читают слой,
        // пока главный считает первые группы. Порядок = порядок спроса.
        moe_pf_prefetch_list(&src, uniq, ne, g.gate_off, g.up_off, g.down_off,
                             (size_t)(g.expert_blocks
                                      * (int64_t)g.gate_block_bytes),
                             (size_t)(g.expert_blocks
                                      * (int64_t)g.down_block_bytes));
    }
    if (!use_pread && moe_madvise_enabled()) {
        for (k = 0; k < ne; k++) {
            int64_t off_gate = (int64_t)uniq[k] * g.expert_blocks
                             * (int64_t)g.gate_block_bytes;
            int64_t off_down = (int64_t)uniq[k] * g.expert_blocks
                             * (int64_t)g.down_block_bytes;
            moe_advise((const uint8_t *)g.gate_bank->qblocks + off_gate,
                       (size_t)(g.expert_blocks
                                * (int64_t)g.gate_block_bytes));
            moe_advise((const uint8_t *)g.up_bank->qblocks + off_gate,
                       (size_t)(g.expert_blocks
                                * (int64_t)g.gate_block_bytes));
            moe_advise((const uint8_t *)g.down_bank->qblocks + off_down,
                       (size_t)(g.expert_blocks
                                * (int64_t)g.down_block_bytes));
        }
    }

    silu = (m->backend && m->backend->silu) ? m->backend->silu
                                            : vtm_backend_scalar_lut.silu;
    exact = !moe_batch_kernel_enabled();

    // 3. Группы: эксперт читается один раз, ядра — на все токены группы.
    {
        float *xt = work;                          // [hidden][nt]
        float *gate = xt + (size_t)hidden * (size_t)C;   // [inter][nt]
        float *up = gate + (size_t)inter * (size_t)C;
        float *mul = up + (size_t)inter * (size_t)C;
        float *out = mul + (size_t)inter * (size_t)C;    // [hidden][nt]

        for (k = 0; k < ne; k++) {
            moe_cache_entry *gpin = NULL, *upin = NULL, *dpin = NULL;
            const uint8_t *gb, *ub, *db;
            size_t expert_bytes = (size_t)(g.expert_blocks
                                           * (int64_t)g.gate_block_bytes);
            size_t down_bytes = (size_t)(g.expert_blocks
                                         * (int64_t)g.down_block_bytes);
            int (*kbatch)(float *, const uint8_t *, const float *, int, int,
                          int) = g.gate_bank->kind == VTM_TENSOR_Q4K
                               ? vtm_q4k_tmv_batch : vtm_q6k_tmv_batch;
            int (*kbatch_down)(float *, const uint8_t *, const float *, int,
                               int, int) = g.down_bank->kind == VTM_TENSOR_Q4K
                                          ? vtm_q4k_tmv_batch
                                          : vtm_q6k_tmv_batch;
            int ex = uniq[k];
            uint64_t t_c;

            e = start[ex];
            nt = count[ex];
            for (j = 0; j < nt; j++) {
                int s = list[e + j];
                const float *xj = batch_src(m, b, in->b, s / top_k);
                for (t = 0; t < hidden; t++)
                    xt[(size_t)t * (size_t)nt + (size_t)j] = xj[t];
            }

            gb = (const uint8_t *)g.gate_bank->qblocks
               + (int64_t)ex * g.expert_blocks
               * (int64_t)g.gate_block_bytes;
            ub = (const uint8_t *)g.up_bank->qblocks
               + (int64_t)ex * g.expert_blocks
               * (int64_t)g.gate_block_bytes;
            db = (const uint8_t *)g.down_bank->qblocks
               + (int64_t)ex * g.expert_blocks
               * (int64_t)g.down_block_bytes;
            if (use_pread) {
                const uint8_t *cached;
                uint64_t t_fetch = moe_now_ns();
                cached = moe_cache_acquire(&src, g.gate_off, (uint32_t)ex,
                                           expert_bytes, &gpin);
                if (cached) gb = cached;
                cached = moe_cache_acquire(&src, g.up_off, (uint32_t)ex,
                                           expert_bytes, &upin);
                if (cached) ub = cached;
                cached = moe_cache_acquire(&src, g.down_off, (uint32_t)ex,
                                           down_bytes, &dpin);
                if (cached) db = cached;
                g_moe_fetch_ns += moe_now_ns() - t_fetch;
            }

            t_c = moe_now_ns();
            if (exact) {
                // Поштучные ядра по членам группы: тот же код и порядок, что в
                // op_moe, поэтому acc совпадает с поштучным путём побитово.
                int (*k1)(float *, const uint8_t *, const float *, int, int) =
                    g.gate_bank->kind == VTM_TENSOR_Q4K ? vtm_q4k_tmv
                                                        : vtm_q6k_tmv;
                int (*k1d)(float *, const uint8_t *, const float *, int, int) =
                    g.down_bank->kind == VTM_TENSOR_Q4K ? vtm_q4k_tmv
                                                        : vtm_q6k_tmv;
                for (j = 0; j < nt; j++) {
                    int s = list[e + j];
                    const float *xj = batch_src(m, b, in->b, s / top_k);
                    float *aj = part + (size_t)s * (size_t)hidden;
                    if (k1(gate, gb, xj, inter, hidden) != 0
                        || k1(up, ub, xj, inter, hidden) != 0
                        || silu(gate, gate, inter) != 0) {
                        moe_cache_unpin(gpin); moe_cache_unpin(upin);
                        moe_cache_unpin(dpin);
                        goto done;
                    }
                    for (i = 0; i < (size_t)inter; i++)
                        mul[i] = gate[i] * up[i];
                    if (k1d(out, db, mul, hidden, inter) != 0) {
                        moe_cache_unpin(gpin); moe_cache_unpin(upin);
                        moe_cache_unpin(dpin);
                        goto done;
                    }
                    for (i = 0; i < (size_t)hidden; i++)
                        aj[i] = out[i];   // float -> float, в double точно
                }
            } else {
                if (kbatch(gate, gb, xt, inter, hidden, nt) != 0
                    || kbatch(up, ub, xt, inter, hidden, nt) != 0
                    || silu(gate, gate, inter * nt) != 0) {
                    moe_cache_unpin(gpin); moe_cache_unpin(upin);
                    moe_cache_unpin(dpin);
                    goto done;   // handled == 0: уйдёт в поштучный путь
                }
                for (i = 0; i < (size_t)inter * (size_t)nt; i++)
                    mul[i] = gate[i] * up[i];
                if (kbatch_down(out, db, mul, hidden, inter, nt) != 0) {
                    moe_cache_unpin(gpin); moe_cache_unpin(upin);
                    moe_cache_unpin(dpin);
                    goto done;
                }
                for (j = 0; j < nt; j++) {
                    int s = list[e + j];
                    float *aj = part + (size_t)s * (size_t)hidden;
                    for (i = 0; i < (size_t)hidden; i++)
                        aj[i] = out[i * (size_t)nt + (size_t)j];
                }
            }
            g_moe_compute_ns += moe_now_ns() - t_c;
            if (use_pread) {
                moe_cache_unpin(gpin);
                moe_cache_unpin(upin);
                moe_cache_unpin(dpin);
            }
        }
    }

    // 4. y += Σ_k w_k·out_k по каждому токену — порядок k тот же, что в op_moe
    //    (поэтому при VTM_MOE_BATCH_KERNEL=0 результат побитово равен
    //    поштучному пути, а при батчевых ядрах отличается только ими).
    for (j = 0; j < C; j++) {
        float *yj = b->mem + (size_t)j * b->slot + b->off[in->dst];
        for (i = 0; i < (size_t)hidden; i++) acc1[i] = 0.0;
        for (k = 0; k < top_k; k++) {
            double w = weights[(size_t)j * top_k + k];
            const float *pk = part
                            + ((size_t)j * top_k + (size_t)k) * (size_t)hidden;
            for (i = 0; i < (size_t)hidden; i++)
                acc1[i] += w * (double)pk[i];
        }
        for (i = 0; i < (size_t)hidden; i++)
            yj[i] = (float)((double)yj[i] + acc1[i]);
    }
    *handled = 1;

done:
    return st;
}

// --- батчевый RMSH (задача 0215) --------------------------------------------
//
// RMSH (QK-norm Qwen3) — единственная «горячая» инструкция плотного графа, у
// которой до 0215 не было батчевого пути: она шла через batch_token_op, то
// есть C раз через op_rmsh. Тот на каждый токен заново разбирал инструкцию
// (need/req_f32/same_count) и, главное, звал meta_number(), а та делает strstr
// по всему JSON меты (у 4B — 2,4 КБ) на каждый вызов. На 250 токенах и 72
// инструкциях RMSH это 18 000 разборов меты на пачку.
//
// Здесь от токена не зависит ничего, кроме указателя на его копию активаций,
// поэтому eps читается один раз на пачку, а по токенам идёт тот же double-цикл
// в том же порядке, что в op_rmsh: результат побитово равен поштучному пути
// (q/k пачки обязаны совпасть с q/k поштучного прогона, иначе
// bench_backend --prefill-check покажет Δ).
//
// Отказ (handled == 0) — если форма/операнды не те, что у op_rmsh: тогда
// инструкцию посчитает batch_token_op, как раньше.
static vtm_status batch_rmsh_apply(vtm_t *m, uint32_t pc, const vtm_instr *in,
                                   batch_scratch *b, int *handled) {
    const vtm_tensor *x, *w, *y;
    uint32_t dim, rows, r, i;
    int j;
    float eps;

    *handled = 0;
    if (in->a == VTM_NO_TENSOR || in->b == VTM_NO_TENSOR
        || in->dst == VTM_NO_TENSOR)
        return VTM_OK;
    {
        // A/B на одном бинарнике: VTM_BATCH_RMSH=0 — прежний поштучный RMSH.
        const char *e = getenv("VTM_BATCH_RMSH");

        if (e && *e && *e == '0') return VTM_OK;
    }
    if (in->a >= m->n_tensors || in->b >= m->n_tensors
        || in->dst >= m->n_tensors)
        return VTM_OK;
    // x и y — активации токена (у каждого своя копия), w — общий вес.
    // Если это не так (w тоже активация), пачка не берётся: op_rmsh умеет
    // любую форму, а здесь важно не разойтись с ним.
    if (!b->local[in->a] || !b->local[in->dst] || b->local[in->b])
        return VTM_OK;
    x = &m->tensors[in->a];
    w = &m->tensors[in->b];
    y = &m->tensors[in->dst];
    if (!x->f32 || !w->f32 || !y->f32) return VTM_OK;
    if (x->n_elements != y->n_elements) return VTM_OK;
    if (x->ndim < 1 || x->dims[x->ndim - 1] == 0) return VTM_OK;
    dim = x->dims[x->ndim - 1];
    if (w->n_elements != dim || in->imm < 0) return VTM_OK;
    rows = x->n_elements / dim;
    if (rows == 0) return VTM_OK;
    // 0214: инструкция читает активации на хосте — дождаться GPU-очереди.
    if (batch_gpu_flush(b) != 0) return VTM_E_UNSUPPORTED;
    eps = (float)meta_number(m, "rms_norm_eps", (double)in->imm / 1000.0);
    for (j = 0; j < b->C; j++) {
        const float *xb = batch_src(m, b, in->a, j);
        float *yb = b->mem + (size_t)j * b->slot + b->off[in->dst];

        for (r = 0; r < rows; r++) {
            const float *xr = xb + (size_t)r * dim;
            float *yr = yb + (size_t)r * dim;
            double sum = 0.0, mean, rms;

            for (i = 0; i < dim; i++)
                sum += (double)xr[i] * (double)xr[i];
            mean = sum / (double)dim;
            rms = sqrt(mean + (double)eps);
            if (rms == 0.0) {
                memset(yr, 0, (size_t)dim * sizeof(float));
                continue;
            }
            for (i = 0; i < dim; i++)
                yr[i] = (float)((double)xr[i] / rms * (double)w->f32[i]);
        }
    }
    (void)pc;
    *handled = 1;
    return VTM_OK;
}

// 0215: SAMP для пачки, у которой логиты посчитаны только для последнего
// токена (batch_mm_apply выставил b->samp_logits). Пропущенные C-1 SAMP'ов
// при жадном сэмплере без штрафа за повторы дали бы тот же argmax, а их
// единственный след в состоянии машины — счётчик сгенерированных (историю
// никто не читает: это и есть условие batch_samp_skip_ok). Поэтому счётчик
// ведём явно, а сам SAMP выполняем один раз на последнем токене — с теми же
// побочными эффектами (dst-токен, samp_prev_generated), что у хоста.
static vtm_status batch_samp_last(vtm_t *m, uint32_t pc, const vtm_instr *in,
                                  batch_scratch *b, const int32_t *ids,
                                  int pos0) {
    int j, stop = 0;
    vtm_status st;

    if (batch_gpu_flush(b) != 0) return VTM_E_UNSUPPORTED;
    // Как первый SAMP поштучного пути: параметры из меты/окружения и, если
    // был vtm_reset(), пересев ГПСЧ — до того, как двигаем счётчик.
    samp_state_begin(m);
    for (j = 0; j + 1 < b->C; j++) {
        m->generated++;
        m->samp_prev_generated = m->generated;
    }
    m->position = pos0 + b->C - 1;
    m->input_token = ids[b->C - 1];
    batch_bind(m, b, b->C - 1);
    st = op_samp(m, pc, in, NULL, NULL, &stop);
    batch_unbind(m, b);
    g_bt_samp_last += (batch_trace_enabled() ? 1u : 0u);
    return st;
}

// Одна инструкция прежним путём (кроме TMV/MM — их зовёт batch_token_op).
static vtm_status batch_op_one(vtm_t *m, uint32_t i, const vtm_instr *in) {
    switch (in->opcode) {
    case VTM_OP_RMSN:
        return op_rmsn(m, i, in);
    case VTM_OP_RMSH:
        return op_rmsh(m, i, in);
    case VTM_OP_MOE:
        // Запасной путь батчевого MOE: геометрия не та или нет памяти.
        return op_moe(m, i, in);
    case VTM_OP_CONV4:
        // Состояние — сквозное: op_conv4 вызывается по токену в порядке
        // пачки (batch_token_op), а не батчевым ядром (задача 0176).
        return op_conv4(m, i, in);
    case VTM_OP_GDELTA:
        // То же: состояние GDELTA обновляется последовательно по токенам.
        return op_gdelta(m, i, in);
    case VTM_OP_ROPE:
        return op_rope(m, i, in);
    case VTM_OP_SM:
        return op_sm(m, i, in);
    case VTM_OP_SILU:
        return op_silu(m, i, in);
    case VTM_OP_MUL:
        return op_binary(m, i, in, 0);
    case VTM_OP_ADD:
        return op_binary(m, i, in, 1);
    case VTM_OP_EMB:
        return op_emb(m, i, in);
    case VTM_OP_KVW:
        return op_kvw(m, i, in);
    case VTM_OP_ATTN:
        return op_attn(m, i, in);
    case VTM_OP_SAMP: {
        int stop = 0;
        return op_samp(m, i, in, NULL, NULL, &stop);
    }
    case VTM_OP_CPY:
        return op_cpy(m, i, in);
    case VTM_OP_SCAL:
        return op_scal(m, i, in);
    case VTM_OP_SIGM:
        return op_sigm(m, i, in);
    case VTM_OP_DTGT:
        return op_dtgt(m, i, in);
    default:
        return fail(m, i, VTM_E_OPCODE, "неизвестный opcode 0x%02x",
                    (unsigned)in->opcode);
    }
}

// Инструкция для всех токенов пачки по одному (позиция и входной токен —
// как у хоста). Для TMV/MM это запасной путь, если батчевое ядро неприменимо.
static vtm_status batch_token_op(vtm_t *m, uint32_t pc, const vtm_instr *in,
                                 batch_scratch *b, const int32_t *ids,
                                 int pos0) {
    int j;
    vtm_status st = VTM_OK;

    // 0214: любая поштучная инструкция читает/пишет активации на хосте —
    // сначала дожидаемся незакрытой GPU-группы.
    if (batch_gpu_flush(b) != 0) return VTM_E_UNSUPPORTED;
    for (j = 0; j < b->C; j++) {
        m->position = pos0 + j;
        m->input_token = ids[j];
        batch_bind(m, b, j);
        if (in->opcode == VTM_OP_TMV)
            st = op_tmv(m, pc, in);
        else if (in->opcode == VTM_OP_MM)
            st = op_mm(m, pc, in);
        else
            st = batch_op_one(m, pc, in);
        batch_unbind(m, b);
        if (st != VTM_OK) break;
    }
    return st;
}

// Размер следующей пачки. Ядро Q4 (0162) и kind 6/7 (0167) считают токены
// четвёрками, а остаток 1-3 токена — скалярным double-циклом по строке. На 3B
// Q4_K такой хвост стоит дороже всей пачки: пачка из 13 токенов — 1395 мс
// против 499 мс у пачки из 12 (замер 0168, ядро TMV kind 6, wall). Поэтому
// пачка не оставляет хвост 1-3: остаток сливается с ней и делится пополам
// (13 -> 6+7, 14 -> 7+7, 25 -> 12+6+7). Меньше 2 токенов пачка не бывает —
// такой хвост всё равно считается поштучно (batch_sequential).
static int batch_chunk_len(int rem, int cmax) {
    int C = rem < cmax ? rem : cmax;
    int left = rem - C;

    if (left > 0 && left < 4) {
        int tot = C + left;

        C = tot / 2;
        if (C < 2) C = 2;
    }
    return C;
}

// Признак отмены (0185) опрашивается в пачке prefill. Один указатель на
// инструкцию (или токен в поштучном пути) — цена выключенной отмены.
static int run_cancelled(vtm_t *m) {
    return m->cancel_fn != NULL && m->cancel_fn(m->cancel_user) != 0;
}

// Пачка: по инструкциям, внутри инструкции — по токенам.
static vtm_status batch_chunk(vtm_t *m, batch_scratch *b, const int32_t *ids,
                              int C, int pos0) {
    uint32_t pc;
    vtm_status st = VTM_OK;
    int halted = 0;
    int bt_trace = batch_trace_enabled();

    b->C = C;
    b->gpu_npend = 0;    // 0214: очередь GEMM этой пачки начинается пустой
    b->gpu_failed = 0;
    b->samp_logits = VTM_NO_TENSOR;   // 0215: lm_head-last решается по графу
    b->samp_skip = -1;                //      и по сэмплеру (batch_samp_skip_ok)
    m->halted = 0;
    m->error[0] = '\0';
    batch_reinit(m, b);

    for (pc = 0; pc < m->n_instr && !halted; pc++) {
        const vtm_instr *in = &m->instr[pc];
        int handled = 0;
        uint64_t t0 = bt_trace ? moe_now_ns() : 0u;

        // Отмена (0185): проверяем перед каждой инструкцией, а не только
        // между пачками — иначе «стоп» на промпте ждал бы весь prefill.
        if (run_cancelled(m)) {
            st = VTM_E_CANCELLED;
            break;
        }

        switch (in->opcode) {
        case VTM_OP_TMV:
            st = batch_tmv_apply(m, pc, in, b, &handled);
            if (st == VTM_OK && !handled)
                st = batch_token_op(m, pc, in, b, ids, pos0);
            break;
        case VTM_OP_MM:
            st = batch_mm_apply(m, pc, in, b, &handled);
            if (st == VTM_OK && !handled)
                st = batch_token_op(m, pc, in, b, ids, pos0);
            break;
        case VTM_OP_MOE:
            st = batch_moe_apply(m, pc, in, b, &handled);
            if (st == VTM_OK && !handled)
                st = batch_token_op(m, pc, in, b, ids, pos0);
            break;
        case VTM_OP_ATTN:
            // 0214: attention пачки на GPU (был самый дорогой CPU-опкод
            // prefill: 25% стены на 250 токенах, 40% на 500).
            st = batch_attn_apply(m, pc, in, b, pos0, &handled);
            if (st == VTM_OK && !handled)
                st = batch_token_op(m, pc, in, b, ids, pos0);
            break;
        case VTM_OP_RMSH:
            // 0215: батчевый RMSH (QK-norm) — eps и разбор инструкции один раз
            // на пачку, а не на каждый токен (см. batch_rmsh_apply).
            st = batch_rmsh_apply(m, pc, in, b, &handled);
            if (st == VTM_OK && !handled)
                st = batch_token_op(m, pc, in, b, ids, pos0);
            break;
        case VTM_OP_SAMP:
            // 0215: lm_head-last — логиты есть только у последнего токена,
            // поэтому и SAMP исполняется на нём одном (счётчик сгенерированных
            // доводится до C, как в поштучном пути).
            if (b->C > 1 && b->samp_skip == 1
                && b->samp_logits == in->a)
                st = batch_samp_last(m, pc, in, b, ids, pos0);
            else
                st = batch_token_op(m, pc, in, b, ids, pos0);
            break;
        case VTM_OP_HALT:
            m->halted = 1;
            halted = 1;
            break;
        default:
            st = batch_token_op(m, pc, in, b, ids, pos0);
            break;
        }
        if (bt_trace && in->opcode < VTM_BATCH_OP_MAX) {
            g_bt_ns[in->opcode] += moe_now_ns() - t0;
            g_bt_calls[in->opcode]++;
        }
        if (st != VTM_OK) break;
        // 0214: если на этом pc «умирает» тензор, который ещё пишет GPU, —
        // сначала ждём, иначе копирование в машину прочитает недописанное.
        if (batch_gpu_store_hazard(b, pc) && batch_gpu_flush(b) != 0) {
            st = VTM_E_UNSUPPORTED;
            break;
        }
        // Тензоры, для которых это последнее касание, надо вернуть в машину
        // сейчас: дальше их область в слоте переиспользует следующий тензор.
        batch_store_ended(m, b, pc);
    }
    // Хвост группы: последняя матрица слоя должна быть посчитана до возврата
    // управления (после пачки машина читает логиты и K/V).
    if (st == VTM_OK && batch_gpu_flush(b) != 0) st = VTM_E_UNSUPPORTED;
    batch_unbind(m, b);
    // Всё остальное уже отдано машине в момент последнего касания
    // (batch_store_ended); отдельных «живых на конце» тензоров нет: последнее
    // касание каждого из них — та же инструкция, на которой сработал store.
    m->position = pos0 + C - 1;
    return st;
}

// Путь по токену: прежняя семантика vtm_run на каждый токен (используется,
// когда батчевых ядер нет или пачка упирается в кольцо KV).
static vtm_status batch_sequential(vtm_t *m, const int32_t *ids, int n,
                                   int pos0) {
    int i;
    for (i = 0; i < n; i++) {
        vtm_status st;
        // Отмена (0185) — до токена: поштучный путь тоже должен слушаться.
        if (run_cancelled(m)) return VTM_E_CANCELLED;
        vtm_set_position(m, pos0 + i);
        vtm_set_token(m, ids[i]);
        st = vtm_run(m, NULL, NULL);
        if (st != VTM_OK) return st;
    }
    return VTM_OK;
}

vtm_status vtm_run_batch(vtm_t *m, const int32_t *ids, int n) {
    int64_t start;
    int off = 0, cmax, win;
    batch_scratch b;

    if (!m) return VTM_E_ARG;
    if (n < 0 || (n > 0 && !ids)) return VTM_E_ARG;
    if (!m->backend) m->backend = &vtm_backend_scalar_lut;
    if (n == 0) return VTM_OK;              // no-op: позиция не двигается
    start = (int64_t)m->position;
    if (start + (int64_t)n - 1 > (int64_t)INT_MAX) return VTM_E_BOUNDS;

    // Трассировка (0082) и бэкенды без батчевых ядер идут прежним путём по
    // токену: записи трассы остаются прежними.
    if (m->trace_cb || !batch_backend_enabled(m))
        return batch_sequential(m, ids, n, (int)start);
    if (!batch_classify(m, &b)) {
        batch_free(&b);
        return batch_sequential(m, ids, n, (int)start);
    }
    // Предел пачки — и по памяти (в пачке C копий активаций), и по длине.
    // У MoE-графов потолок и бюджет свои (moe_batch_limits, 0179): эксперты
    // читаются один раз на пачку, и выигрыш растёт с ней почти линейно, пока
    // растёт доля «общих» экспертов.
    cmax = dense_batch_tokens();
    {
        size_t budget = batch_scratch_budget();
        size_t lim;
        int cap = 0;

        if (b.has_moe) {
            moe_batch_limits(&cap, &budget);
            cmax = cap;
        }
        // Предел ставит бюджет активаций пачки. Упакованный слот (0181) —
        // это и есть память под пачку: C*sloat float. До 0189 у плотных
        // графов в пределе стояла СУММА активаций (sum_slot), чтобы получить
        // выбранные в 0168 по L1 12 токенов; с int8 GEMM 0189 рабочее
        // множество ядра — строка весов + квантованные активации по токенам,
        // и L1 больше не режет пачку (замер свипа в отчёте 0189).
        lim = budget / (b.slot * sizeof(float));
        if (lim < 1u) lim = 1u;
        if ((size_t)cmax > lim) cmax = (int)lim;
    }
    // Пачка кратна 4: ядро TMV/MM для Q4/Q4_K/Q6_K считает токены четвёрками,
    // а остаток 1-3 — скалярным double-циклом по всей строке (он дороже
    // целой пачки, см. batch_chunk_len). Лимит памяти даёт 13 — берём 12.
    if (cmax > 4) cmax &= ~3;
    if (cmax > n) cmax = n;
    if (cmax < 2) {                         // пачка не помещается/не нужна
        batch_free(&b);
        return batch_sequential(m, ids, n, (int)start);
    }
    if (!batch_scratch_alloc(m, &b, cmax)) {
        batch_free(&b);
        return batch_sequential(m, ids, n, (int)start);
    }

    win = batch_kv_window(m);
    while (off < n) {
        int64_t pos0 = start + off;
        int C = n - off;
        vtm_status st;

        // Отмена (0185): перед каждой пачкой. Внутри пачки признак
        // опрашивается в batch_chunk() перед инструкциями.
        if (run_cancelled(m)) {
            batch_free(&b);
            return VTM_E_CANCELLED;
        }
        C = batch_chunk_len(C, cmax);
        if (win != INT_MAX) {
            int64_t room = (int64_t)win - pos0;
            if (room < (int64_t)C) C = (int)room;
        }
        if (C > 1) {
            st = batch_chunk(m, &b, ids + off, C, (int)pos0);
            off += C;
        } else {
            // Позиция у границы окна (или за ней): кольцо переиспользует
            // слоты, поэтому токен считается отдельно, как раньше.
            st = batch_sequential(m, ids + off, 1, (int)pos0);
            off += 1;
        }
        if (st != VTM_OK) {
            batch_free(&b);
            return st;
        }
    }
    batch_free(&b);
    m->position = (int)(start + (int64_t)n - 1);
    m->input_token = ids[n - 1];
    if (batch_trace_enabled()) batch_trace_report(n);
    return VTM_OK;
}


// --- главный цикл ----------------------------------------------------------

// --- трассировка по инструкциям (задача 0082) ------------------------------
//
// Стоимость хука — два clock_gettime на инструкцию плюс сам callback. Без
// callback (trace_cb == NULL) цикл ниже не читает часы: tracing снимается
// один раз на входе в vtm_run(), поэтому цена выключенной трассировки — одна
// проверка int на инструкцию.

static uint64_t trace_now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0u;
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

// Размер выхода инструкции: элементов в dst (все dst в VTM — f32-тензоры).
// HALT ничего не пишет, его dst — мусор из байткода, поэтому 0.
static uint32_t trace_out_elems(const vtm_t *m, const vtm_instr *in) {
    if (in->opcode == VTM_OP_HALT) return 0u;
    if (in->dst == VTM_NO_TENSOR || (uint32_t)in->dst >= m->n_tensors) return 0u;
    return m->tensors[in->dst].n_elements;
}

// Отдать запись в callback. 1 — callback просит остановить прогон.
static int trace_emit(vtm_t *m, uint32_t *seq, uint32_t pc,
                      const vtm_instr *in, uint64_t t0) {
    vtm_trace_rec rec;
    uint64_t t1 = trace_now_ns();

    memset(&rec, 0, sizeof rec);
    rec.index = *seq;
    rec.pc = pc;
    rec.opcode = in->opcode;
    rec.flags = in->flags;
    rec.out_elems = trace_out_elems(m, in);
    rec.out_bytes = rec.out_elems * (uint32_t)sizeof(float);
    rec.t_ns = t0;
    rec.dur_ns = (t1 >= t0) ? (t1 - t0) : 0u;
    (*seq)++;
    return m->trace_cb(m->trace_user, &rec) != 0 ? 1 : 0;
}

void vtm_set_trace(vtm_t *m, vtm_trace_fn cb, void *user) {
    if (!m) return;
    m->trace_cb = cb;
    m->trace_user = cb ? user : NULL;
}

void vtm_set_cancel(vtm_t *m, vtm_cancel_fn should_stop, void *user) {
    if (!m) return;
    m->cancel_fn = should_stop;
    m->cancel_user = should_stop ? user : NULL;
}

static vtm_status run_instrs(vtm_t *m, vtm_emit_fn emit, void *user) {
    uint32_t i;
    uint32_t seq = 0;
    int tracing;
    vtm_status st;
#if VTM_WITH_METAL
    int graph = 0;
#endif

    if (!m) return VTM_E_ARG;
    if (!m->backend) m->backend = &vtm_backend_scalar_lut;
    tracing = m->trace_cb != NULL;
#if VTM_WITH_METAL
    // Граф токена (0204) — только для FULL и без трассы (трасса меряет
    // инструкции по одной, а граф их не исполняет на CPU).
    if (g_graph_trace < 0)
        g_graph_trace = getenv("VTM_METAL_TRACE") ? 1 : 0;
    if (g_graph_try && !tracing && vtm_metal_graph_begin() == 0) {
        graph = 1;
        if (g_graph_trace) fprintf(stderr, "VTM: graph begin\n");
    }
#endif

#if VTM_WITH_METAL
restart:
#endif
    m->halted = 0;
    m->error[0] = '\0';
    seq = 0;

    for (i = 0; i < m->n_instr; i++) {
        const vtm_instr *in = &m->instr[i];
        uint64_t trace_t0;
#if VTM_WITH_METAL
        if (graph) {
            if (in->opcode == VTM_OP_SAMP || in->opcode == VTM_OP_HALT) {
                // Единственная синхронизация токена: к сэмплингу логиты
                // должны быть в арене. Ошибка — весь токен на CPU.
                if (vtm_metal_graph_end() != 0) {
                    graph = 0;
                    vtm_metal_set_active(0);
                    g_graph_try = 0;
                    goto restart;
                }
            } else {
                int handled = 0;

                if (g_graph_trace) {
                    fprintf(stderr, "VTM: graph pc=%u op=%02x a=%u b=%u c=%u "
                            "dst=%u\n", i, (unsigned)in->opcode,
                            (unsigned)in->a, (unsigned)in->b,
                            (unsigned)in->c, (unsigned)in->dst);
                }
                if (metal_graph_op(m, in, &handled) != 0) {
                    // Граф ещё не закоммичен — GPU ничего не записал;
                    // перезапуск токена CPU-путём корректен.
                    (void)vtm_metal_graph_end();
                    graph = 0;
                    vtm_metal_set_active(0);
                    g_graph_try = 0;
                    goto restart;
                }
                if (handled) continue;   // dispatch уже в графе
                // handled == 0 — EMB: дешёвая распаковка строки на CPU,
                // граф в этот момент пуст (EMB проверен преflight'ом как
                // первая инструкция).
            }
        } else if (g_md && g_md->active) {
            // Зависимости отложенной очереди: читаем/пишем её dst — ждём GPU.
            // Остальные инструкции (attn/RMSN/softmax/…) считаются на CPU, пока
            // GPU ещё работает: подряд идущие GEMV уже отданы одним буфером.
            if (metal_defer_conflicts(in))
                (void)metal_defer_sync();
            else if (in->opcode != VTM_OP_TMV && in->opcode != VTM_OP_MM
                     && g_md->n > 0)
                (void)vtm_metal_defer_submit();
        }
#endif
        trace_t0 = tracing ? trace_now_ns() : 0u;
        switch (in->opcode) {
        case VTM_OP_TMV:
            st = op_tmv(m, i, in);
            break;
        case VTM_OP_MM:
            st = op_mm(m, i, in);
            break;
        case VTM_OP_RMSN:
            st = op_rmsn(m, i, in);
            break;
        case VTM_OP_ROPE:
            st = op_rope(m, i, in);
            break;
        case VTM_OP_SM:
            st = op_sm(m, i, in);
            break;
        case VTM_OP_SILU:
            st = op_silu(m, i, in);
            break;
        case VTM_OP_MUL:
            st = op_binary(m, i, in, 0);
            break;
        case VTM_OP_ADD:
            st = op_binary(m, i, in, 1);
            break;
        case VTM_OP_EMB:
            st = op_emb(m, i, in);
            break;
        case VTM_OP_KVW:
            st = op_kvw(m, i, in);
            break;
        case VTM_OP_ATTN:
            st = op_attn(m, i, in);
            break;
        case VTM_OP_SAMP: {
            int stop = 0;
            st = op_samp(m, i, in, emit, user, &stop);
            if (st == VTM_OK && stop) {
                // Запись нужна и на остановке по emit: инструкция исполнена.
                if (tracing) (void)trace_emit(m, &seq, i, in, trace_t0);
                return VTM_OK;
            }
            break;
        }
        case VTM_OP_CPY:
            st = op_cpy(m, i, in);
            break;
        case VTM_OP_SCAL:
            st = op_scal(m, i, in);
            break;
        case VTM_OP_MOE:
            st = op_moe(m, i, in);
            break;
        case VTM_OP_RMSH:
            st = op_rmsh(m, i, in);
            break;
        case VTM_OP_CONV4:
            st = op_conv4(m, i, in);
            break;
        case VTM_OP_GDELTA:
            st = op_gdelta(m, i, in);
            break;
        case VTM_OP_SIGM:
            st = op_sigm(m, i, in);
            break;
        case VTM_OP_DTGT:
            st = op_dtgt(m, i, in);
            break;
        case VTM_OP_HALT:
            m->halted = 1;
            if (tracing) (void)trace_emit(m, &seq, i, in, trace_t0);
            moe_trace_report();
            return VTM_OK;
        default:
            st = fail(m, i, VTM_E_OPCODE, "неизвестный opcode 0x%02x",
                      (unsigned)in->opcode);
            break;
        }
        // Неуспешная инструкция тоже попадает в трассу — по ней видно, где
        // прогон кончился; callback может попросить вежливую остановку.
        if (tracing && trace_emit(m, &seq, i, in, trace_t0) != 0) return VTM_OK;
        if (st != VTM_OK) return st;
    }
#if VTM_WITH_METAL
    if (graph) {
        if (vtm_metal_graph_end() != 0) {
            graph = 0;
            vtm_metal_set_active(0);
            g_graph_try = 0;
            goto restart;
        }
    }
#endif
    return VTM_OK;
}

// Публичный вход: одна сессия отложенной очереди Metal на прогон. Обёртка
// гарантирует, что очередь синхронизирована на любом выходе (HALT, SAMP с
// остановкой, ошибка, трасса): иначе тензоры остались бы недосчитанными.
vtm_status vtm_run(vtm_t *m, vtm_emit_fn emit, void *user) {
    vtm_status st;
#if VTM_WITH_METAL
    metal_defer_ctx md;
    int md_on = 0;

    // Фаза 3 (0204): если весь токен поддержан графом, отложенная очередь
    // (фаза 2) не нужна — граф сам держит один командный буфер до сэмплинга.
    g_graph_try = metal_graph_eligible(m);
    // Сессия отложенной очереди — только для полного Metal (FULL). В hybrid
    // (0198) поштучные GEMV декода идут на NEON, и очередь не нужна.
    if (!g_graph_try && m && vtm_metal_gemv_active() && m->trace_cb == NULL) {
        memset(&md, 0, sizeof md);
        md.active = 1;
        g_md = &md;
        md_on = vtm_metal_defer_begin() == 0;
        if (!md_on) g_md = NULL;
    }
#endif
    st = run_instrs(m, emit, user);
#if VTM_WITH_METAL
    if (md_on) {
        (void)metal_defer_sync();
        (void)vtm_metal_defer_end();
        g_md = NULL;
    }
    g_graph_try = 0;
#endif
    return st;
}
