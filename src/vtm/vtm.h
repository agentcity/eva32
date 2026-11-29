// VTM — виртуальная троичная машина, публичный API (v0.2/v0.3).
//
// Единственный вход для хоста: vtm_load()/vtm_load_mem(), затем vtm_run().
// Формат контейнера описан в docs/vtm.md; решения, которых в спеке не было,
// зафиксированы в src/vtm/README.md (раздел «Соглашения v0.1»).
//
// Всё, что делает интерпретатор, — это читает тензоры и инструкции из файла,
// раскладывает данные в одну арену и исполняет инструкции по одной. Никаких
// сетевых, GPU- и стороннних зависимостей: только C99 + libm.
#ifndef VTM_H
#define VTM_H

#include <stddef.h>
#include <stdint.h>

// --- платформа: Windows ----------------------------------------------------
// Под Windows ВТМ не собирается — и это осознанный отказ, а не временная
// поломка: нужных примитивов нет, а тихо подставлять суррогаты нельзя (они
// меняют гарантии сохранности и производительности). Один #error вместо
// каскада ошибок компиляции: где именно лежит непортируемое и что делать —
// docs/vtm.md, раздел «Портируемость».
#if defined(_WIN32)
#error "VTM: Windows не поддерживается. Что портировать, по порядку: (1) mmap/munmap/madvise -> CreateFileMapping/MapViewOfFile, иначе файл читается целиком в память (src/vtm/loader.c); (2) fsync каталога + rename -> FlushFileBuffers/ReplaceFile, иначе сессии KV теряют атомарность (src/vtm/kv_store.c); (3) pthread-пул -> Win32 threads или std::thread (src/vtm/backend_scalar.c); (4) POSIX-таймеры clock_gettime и обработку сигналов -> QueryPerformanceCounter/SetConsoleCtrlHandler для --timeout (src/vtm/main.c); (5) unistd.h/sys/stat.h/sys/mman.h. Подробный порядок — docs/vtm.md, раздел «Портируемость»."
#endif

// --- платформа: порядок байт -----------------------------------------------
// Контейнер .vtm — little-endian: u32/f32 лежат в файле как есть, и загрузчик
// читает их без свопинга. В mmap-режиме он вообще отдаёт наружу float* и
// uint32_t* прямо в отображение (лента масштабов, слова тритов, неизменяемые
// fp32-тензоры), поэтому big-endian хост прочитал бы не мусор «в одном поле»,
// а согласованный набор чужих чисел — то есть тихо. Загрузчик проверяет этот
// макрос ровно один раз (vtm_load()/vtm_load_mem(), до разбора контейнера) и
// на big-endian возвращает VTM_E_UNSUPPORTED с текстом; в циклах чтения
// проверки нет — до них big-endian не доходит. Переопределяется снаружи:
// -DVTM_HOST_BIG_ENDIAN=1 эмулирует BE-хост (так проверяется отказ,
// tests/vtm/test_vtm.c).
#ifndef VTM_HOST_BIG_ENDIAN
# if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__)
#  define VTM_HOST_BIG_ENDIAN (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
# elif defined(__BIG_ENDIAN__) || defined(__MIPSEB__) || defined(__sparc__) || \
       defined(__s390x__) || defined(_M_PPC) || defined(__hppa__)
#  define VTM_HOST_BIG_ENDIAN 1
# else
#  define VTM_HOST_BIG_ENDIAN 0
# endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

// --- размеры контейнера -----------------------------------------------------
// v0.2: dims — u32×4 (ADR 0011), запись тензора 52 байта вместо 44.
// v0.3: offset/scale_offset — u64 (ADR 0019), запись 60 байт; dims остаются
// u32×4 (элементов всё равно не больше VTM_MAX_ELEMENTS = 2^30).
// VTM_FORMAT_VERSION — версия, которую по умолчанию пишут старые писатели;
// загрузчик принимает обе: VTM_FORMAT_VERSION_V02 и VTM_FORMAT_VERSION_V03.
#define VTM_FORMAT_VERSION      2u
#define VTM_FORMAT_VERSION_V02  2u
#define VTM_FORMAT_VERSION_V03  3u
#define VTM_FORMAT_VERSION_V01  1u
#define VTM_HEADER_SIZE      32u
#define VTM_TENSOR_ENTRY_SIZE 52u
#define VTM_TENSOR_ENTRY_SIZE_V03 60u
#define VTM_INSTR_SIZE       16u
#define VTM_DATA_ALIGN       32u
#define VTM_ARENA_ALIGN      64u

// Максимумы нужны, чтобы кривой заголовок не приводил к гигантским calloc.
// Общий предел — 1 ТиБ (v0.3, u64-смещения). У v0.2 свой предел 4 ГиБ:
// его проверяет загрузчик после чтения версии, иначе v0.3-файл отвергался бы
// по размеру до внятного «версия 3».
#if SIZE_MAX > 0xFFFFFFFFu
#define VTM_MAX_FILE_BYTES      ((size_t)1u << 40)  // 1 ТиБ — потолок v0.3
#define VTM_MAX_FILE_BYTES_V02  ((size_t)4u << 30)  // 4 ГиБ — потолок v0.2
#else
#define VTM_MAX_FILE_BYTES      ((size_t)0xFFFFFFFFu)
#define VTM_MAX_FILE_BYTES_V02  ((size_t)0xFFFFFFFFu)
#endif
#define VTM_MAX_TENSORS      (1u << 20)
#define VTM_MAX_INSTR        (1u << 24)
#define VTM_MAX_ELEMENTS     (1u << 30)
#define VTM_MAX_DIMS         4
#define VTM_SCALE_BLOCK_128  128u
#define VTM_SCALE_BLOCK_160  160u

// Индекс «тензора нет» в полях инструкции.
#define VTM_NO_TENSOR        0xFFFFu
// scale_offset == VTM_NO_OFFSET: масштабы лежат внутри TRT1-сегмента.
// Маркер один для v0.2 и v0.3: настоящие offset/scale_offset кратны 32,
// поэтому 0xFFFFFFFF адресом быть не может даже при u64-поле.
#define VTM_NO_OFFSET        0xFFFFFFFFu

// --- троичный формат -------------------------------------------------------
#define VTM_TRITS_PER_WORD   20
#define VTM_WORDS_PER_BLOCK  8
#define VTM_TRITS_PER_BLOCK  160
// 3^20 - 1; слово больше этого значения — порча данных.
#define VTM_TRIT_MAX_WORD    3486784400u

// --- Q4 (kind 5, задача 0151) ---------------------------------------------
//
// Самодостаточный сегмент по offset: "Q4_0" | version u8 (=1) | flags u8
// (бит 0 — масштабы fp32, иначе fp16) | n_values u64 | n_groups u32,
// затем n_groups масштабов; у Q4_1 перед ними идёт n_mins u32, а после
// масштабов — n_mins min; затем упакованные нибблы: n_groups * 16 байт. Группа — 32 значения в 16 байтах, раскладка
// GGML/0152: байт j хранит значение j в младшем ниббле и j+16 в старшем.
// Q4_0: w = (nibble - 8) * scale; Q4_1: w = nibble * scale + min.
// Версия контейнера не меняется (kind — новое значение байта таблицы).
// Значение kind 5 объявлено в enum vtm_tensor_kind ниже (VTM_TENSOR_Q4).
#define VTM_Q4_VERSION       1u
#define VTM_Q4_HEADER_SIZE   18u
//: Q4_1: после n_groups идёт n_mins u32 (== n_groups) — чтобы отсутствие
//: min в обрезанном сегменте не выглядело как допустимый padding.
#define VTM_Q4_ASYM_HEADER_SIZE 22u
#define VTM_Q4_SCALE_BLOCK   32u
#define VTM_Q4_GROUP_BYTES   16u
// Синоним, который используют ядра 0152 (vtm_backend.h): 32 значения в группе.
#ifndef VTM_Q4_GROUP_SIZE
#define VTM_Q4_GROUP_SIZE    32
#endif
#define VTM_Q4_ZERO_NIBBLE   8u
#define VTM_Q4_MAGIC_SYM     "Q4_0"
#define VTM_Q4_MAGIC_ASYM    "Q4_1"
#define VTM_Q4_FLAG_F32      0x01u

// --- Q4_K/Q6_K (kind 6/7, задача 0165) ------------------------------------
//
// Ollama раздаёт Qwen в Q4_K_M: смесь блоков Q4_K и Q6_K. Переквантовать их
// в kind 5 — это лишняя ступень потерь (5,1 % rel-RMS, задача 0160), поэтому
// оба вида хранятся нативно, байт-в-байт как в GGML (ADR 0018).
//
// Сегмент по offset, заголовок 18 байт — как у kind 5:
//   "Q4K "/"Q6K " | version u8 (=1) | reserved u8 (=0)
//                 | n_values u64 | n_blocks u32
// затем n_blocks блоков. У Q4_K блок — 144 байта (d fp16, dmin fp16,
// 12 байт 6-битных scale/min, 128 байт нибблов, 256 значений,
// w = d*sc*q - dmin*m). У Q6_K блок — 210 байт (ql 128, qh 64,
// scales 16*int8, d fp16, 256 значений, w = d*sc*(q-32)).
//
// `n_blocks = ceil(n_values/256)`, `scale_offset = 0xFFFFFFFF`; хвост
// последнего блока (n_values не кратно 256) дополняется нулями и читателем
// игнорируется. Блоки начинаются по смещению 2 mod 4, поэтому d/dmin
// читаются через memcpy (невыровненный доступ к fp16 не UB, но и не float*).
#define VTM_Q4K_VERSION        1u
#define VTM_Q4K_HEADER_SIZE    18u
#define VTM_Q4K_BLOCK_VALUES   256u
#define VTM_Q4K_BLOCK_BYTES    144u
#define VTM_Q4K_MAGIC          "Q4K "
#define VTM_Q4K_SCALE_SIZE     12u
#define VTM_Q6K_BLOCK_VALUES   256u
#define VTM_Q6K_BLOCK_BYTES    210u
#define VTM_Q6K_MAGIC          "Q6K "
#define VTM_Q6K_SCALE_COUNT    16u

// --- коды ошибок -----------------------------------------------------------
typedef enum {
    VTM_OK = 0,
    VTM_E_ARG = -1,         // неверный аргумент API
    VTM_E_IO = -2,          // файл не открылся/не прочитался
    VTM_E_TRUNCATED = -3,   // файл короче, чем обещает заголовок
    VTM_E_MAGIC = -4,       // нет "VTM1"
    VTM_E_VERSION = -5,     // чужая версия контейнера
    VTM_E_FORMAT = -6,      // нарушен формат (таблица, TRT1, инструкции)
    VTM_E_BOUNDS = -7,      // offset/size выходят за файл
    VTM_E_NOMEM = -8,       // не хватило памяти
    VTM_E_TENSOR = -9,      // нет тензора/неподходящий kind
    VTM_E_SHAPE = -10,      // не сходятся размерности
    VTM_E_OPCODE = -11,     // неизвестный opcode
    VTM_E_UNSUPPORTED = -12,// операция/режим пока не реализованы
    VTM_E_SCALE = -13,      // испорченный масштаб/слово тритов
    VTM_E_CALLBACK = -14,   // ошибка внутри callback
    VTM_E_INTEGRITY = -15,  // sha256 данных/меты не совпал (задача 0066)
    // 0185: прогон остановлен признаком отмены (vtm_set_cancel). Не сбой:
    // состояние машины частичное, хост обязан начать заново (vtm_reset).
    VTM_E_CANCELLED = -16
} vtm_status;

// Человеческая строка для кода ошибки (русская, статическая).
const char *vtm_strerror(vtm_status st);

// Ошибка последнего vtm_load()/vtm_load_mem() (статический буфер).
const char *vtm_last_error(void);

// --- тензоры ---------------------------------------------------------------
typedef enum {
    VTM_TENSOR_TRIT = 0,    // TRT1-сегмент: 160 тритов на блок + масштаб
    VTM_TENSOR_F32  = 1,
    VTM_TENSOR_F16  = 2,
    VTM_TENSOR_BF16 = 3,
    // 4 (int8 + масштабы) объявлен в trit.h (VTM_TENSOR_INT8) и читается
    // загрузчиком; 5 — Q4 (Q4_0/Q4_1), см. константы VTM_Q4_* выше.
    VTM_TENSOR_Q4   = 5,
    // 6 — Q4_K, 7 — Q6_K: блоки GGML как есть (ADR 0018, задача 0165).
    VTM_TENSOR_Q4K  = 6,
    VTM_TENSOR_Q6K  = 7
} vtm_tensor_kind;

typedef enum {
    VTM_LAYOUT_TRT1 = 0,    // offset -> "TRT1"..., масштабы внутри сегмента
    VTM_LAYOUT_RAW  = 1,    // offset -> слова, scale_offset -> масштабы
    VTM_LAYOUT_Q4   = 2,    // kind 5: offset -> "Q4_0"/"Q4_1" сегмент
    VTM_LAYOUT_Q4K  = 3,    // kind 6: offset -> "Q4K " сегмент (блоки GGML)
    VTM_LAYOUT_Q6K  = 4     // kind 7: offset -> "Q6K " сегмент (блоки GGML)
} vtm_tensor_layout;

// Флаги записи таблицы тензоров (поле reserved u16 по смещению 50).
//
// Резерв таблицы был нулевым у всех контейнеров v0.2; теперь младший бит
// занимает роль тензора. Это расширение без смены версии формата: старые
// контейнеры присылают 0 и читаются прежним путём, а старый загрузчик
// неизвестный ему бит игнорирует (как и должен игнорировать резерв).
//
// VTM_TENSOR_FLAG_KV_CACHE — K/V-кэш внимания. Его содержимого в файле НЕТ:
// компилятор не пишет под него payload (offset/scale_offset = 0), потому что
// кэш пуст на старте и целиком заполняется работой KVW. Загрузчик создаёт
// буфер в арене (нули) и читает файл только ради dims/kind. Для 1.5B-раскладки
// (ctx 2048, kv_dim 256, 28 слоёв) это 112 МиБ, которых в контейнере больше
// нет. Тензор с этим флагом обязан быть fp (kind 1..3): тритового кэша не
// бывает. Биты 1..15 резервированы и при чтении игнорируются.
#define VTM_TENSOR_FLAG_KV_CACHE 0x0001u
// VTM_TENSOR_FLAG_STATE — состояние рекуррентного слоя (задача 0176): короткая
// свёртка CONV4 (последние 3 входа на канал) и матрица Gated Delta Net
// [value_heads, key_dim, value_dim]. Семантика та же, что у KV-кэша: payload'а
// в файле нет, буфер n_elements×4 создаётся в арене и стартует с нулей, а
// vtm_reset() его обнуляет (в отличие от KV-кэша, который сбрасывает хост).
// Общий маркер «вне файла» — VTM_TENSOR_FLAG_OUT_OF_FILE: по нему загрузчик
// не ищет данные в секции и не считает offset адресом.
// Бит 3 (0x0008) свободен: биты 1..2 заняты хранением тритов
// (VTM_TENSOR_FLAG_STORAGE_MASK = 0x0006), и STATE на 0x0002
// ломал чтение native-тритовых контейнеров.
#define VTM_TENSOR_FLAG_STATE    0x0008u
#define VTM_TENSOR_FLAG_OUT_OF_FILE \
    (VTM_TENSOR_FLAG_KV_CACHE | VTM_TENSOR_FLAG_STATE)

typedef struct {
    char name[24];          // NUL-терминированное имя из таблицы
    uint8_t kind;           // vtm_tensor_kind
    uint8_t ndim;           // 1..4
    uint32_t dims[4];       // dims[0] — старшая ось, dims[ndim-1] — младшая
    uint32_t n_elements;    // произведение dims[0..ndim-1]
    // Полные смещения контейнера v0.3 (u64). В v0.2 старшие 32 бита нулевые.
    // Поля offset/scale_offset ниже оставлены для ABI: в них младшие 32 бита
    // (у v0.2-файла это ровно значение из таблицы). Новый код обязан читать
    // offset64/scale_offset64: у контейнера >4 ГиБ младшие 32 бита адреса
    // бессмысленны сами по себе.
    uint64_t offset64;      // от начала секции данных, кратен 32
    uint64_t scale_offset64;// VTM_NO_OFFSET для встроенного TRT1
    uint32_t offset;        // ABI/диагностика: младшие 32 бита offset64
    uint32_t scale_offset;  // ABI/диагностика: младшие 32 бита scale_offset64
    uint32_t n_blocks;      // kind == TRIT: блоков хранения по 160 тритов
    uint32_t n_scales;      // kind == TRIT: число масштабов
    uint32_t scale_block;   // kind == TRIT: 128 (VTM/Python) или 160 (docs)
    uint8_t scale_is_f32;   // только kind == TRIT (1 = fp32, 0 = fp16)
    uint8_t layout;         // vtm_tensor_layout
    // Флаги записи (бывший резерв таблицы, смещение 50 в файле). Сейчас
    // осмыслены KV_CACHE (0x0001), хранение тритов (0x0006) и STATE (0x0008).
    uint16_t flags;
    // Для kind 1..3 — распакованные значения в арене (fp32, host-endian).
    float *f32;
    // Для kind 0 — слова pack20 в арене; масштабы уже приведены к fp32.
    // Для kind 5 (Q4) — упакованные нибблы (16 байт на группу 32 значения);
    // байт j группы: значение j в младшем ниббле, j+16 в старшем.
    const uint32_t *words;
    const float *scales;
    // kind 5 (Q4): упакованные нибблы лежат в words, масштаб fp32 — в scales
    // (одна на 32 значения). Для асимметричного варианта (Q4_1) есть минимумы
    // на группу; q4_is_asym == 1 требует непустой q4_mins, иначе формат
    // отвергается — тихо считать Q4_1 симметрично нельзя.
    const float *q4_mins;
    uint8_t q4_is_asym;
    // kind 6/7 (Q4_K/Q6_K): блоки GGML как есть (144/210 байт, 256 значений).
    // Указатель — в mmap или в арену; fp32-материализации нет и здесь.
    // n_qblocks = ceil(n_elements/256), layout — VTM_LAYOUT_Q4K/Q6K.
    const uint8_t *qblocks;
    uint32_t n_qblocks;
    // kind 4 (int8 + масштабы, задача 0170): упакованные знаковые байты q
    // (n_elements, диапазон -127..127) и fp32-масштабы по блоку 128
    // (scales/n_scales, scale_block == 128). fp32-развёртки в арене больше
    // нет: пока таблица нужна как f32 (VTM_I8_EMB=0, старый путь), загрузчик
    // разворачивает её и оставляет kind == VTM_TENSOR_F32, а это поле NULL.
    const int8_t *i8;
} vtm_tensor;

// --- инструкция ------------------------------------------------------------
//
// EMB (0x09): a — таблица словаря [vocab, dim]. Годится любой kind 0..5:
//   kind 0 (триты) читается через LUT243 (5 тритов на выборку из 243),
//   kind 4 загрузчик уже привёл к fp32, kind 5 (Q4) разворачивается
//   построчно ядром 0152, fp16/bf16 — тоже fp32 в арене.
// MM (0x02): A может быть тритовой или Q4-матрицей — так tied lm_head
//   считает логиты по emb.w (A = [vocab, hidden], B = [hidden, 1]); триты
//   и Q4 расквантовываются на месте, без копии матрицы в fp32.
typedef struct {
    uint8_t opcode;
    uint8_t flags;
    uint16_t dst;
    uint16_t a;
    uint16_t b;
    uint16_t c;
    int32_t imm;
} vtm_instr;

const char *vtm_opcode_name(uint8_t opcode);

typedef enum {
    VTM_OP_TMV   = 0x01,
    VTM_OP_MM    = 0x02,
    VTM_OP_RMSN  = 0x03,
    VTM_OP_ROPE  = 0x04,
    VTM_OP_SM    = 0x05,
    VTM_OP_SILU  = 0x06,
    VTM_OP_MUL   = 0x07,
    VTM_OP_ADD   = 0x08,
    VTM_OP_EMB   = 0x09,
    VTM_OP_KVW   = 0x0A,
    VTM_OP_ATTN  = 0x0B,
    VTM_OP_SAMP  = 0x0C,
    VTM_OP_CPY   = 0x0D,
    VTM_OP_SCAL  = 0x0E,
    VTM_OP_HALT  = 0x0F,
    // Расширение для MoE (задача 0172). Коды 0x10/0x11 additive: старые
    // контейнеры их не содержат, а старый интерпретатор отвергает их как
    // неизвестный opcode ещё до чтения данных (тот же tripwire, что у kind
    // 5/6/7, ADR 0015/0017/0018).
    //
    // MOE: dst += Σ_e w_e · down_e( silu(gate_e·x) ⊙ (up_e·x) ),
    //      a — роутер [n_experts, hidden] (fp32),
    //      b — вход x (hidden),
    //      c — банк gate; **c+1 — банк up, c+2 — банк down** (см. ниже),
    //      imm — top_k, flags 0x01 — не нормировать веса top-k.
    //      Банк — kind 6/7 (Q4_K/Q6_K) с dims [n_experts, rows, cols];
    //      gate/up: [n_experts, inter, hidden], down: [n_experts, hidden, inter].
    //      Смежность трёх банков в таблице тензоров — часть ABI инструкции:
    //      в 16-байтовую инструкцию не влезает больше ссылок, а разносить
    //      банки по разным опкодам значит потерять общий top-k. Компилятор
    //      добавляет банки подряд, интерпретатор проверяет смежность и
    //      dims каждого и отказывает с текстом, а не читает «почти то же».
    VTM_OP_MOE   = 0x10,
    // RMSH: построчный RMSN по последней оси (QK-norm Qwen3): y[i] =
    //      x[i]/rms(x[row])·w[i % head_dim]; w задаётся на head_dim и
    //      повторяется по строкам. a — x, b — w, dst — y, imm — eps×1000.
    VTM_OP_RMSH  = 0x11,
    // CONV4 (задача 0176): причинная depthwise-свёртка с ядром 4, один токен
    //      за вызов (Qwen3.5, linear_conv_kernel_dim=4).
    //        y[c] = Σ_{j=0..3} w[c,j]·s[j,c],  где s = [x_{t-3}, x_{t-2}, x_{t-1}]
    //      (нули на старте), затем s сдвигается и s[2] = x.
    //      a — x [width], b — w [width, 4], c — состояние [3, width],
    //      dst — y [width], imm — 0 (резерв).
    VTM_OP_CONV4 = 0x12,
    // GDELTA (задача 0176): шаг Gated Delta Net + выходной RMS-гейт.
    //      Для каждой value-головы h (key-голова kh = h / (Hv/Hk)):
    //        q̂ = q/√(q·q+eps), k̂ = k/√(k·k+eps),
    //        α = exp(g[h]), β = sigmoid(beta[h]),
    //        S_t = α·S_{t-1} + β·(v − α·S_{t-1}·k̂)·k̂ᵀ,
    //        o   = S_t·q̂,
    //        y   = rmsnorm(o)·norm_w·silu(z).
    //      Банк из шести подряд идущих тензоров, c — первый:
    //        c   — состояние [Hv, Dk, Dv] (флаг STATE),
    //        c+1 — v [Hv, Dv], c+2 — beta[h] (логит) [Hv],
    //        c+3 — g[h] (лог декея) [Hv], c+4 — z [Hv, Dv],
    //        c+5 — norm_w [Dv].
    //      a — q [Hk, Dk], b — k [Hk, Dk], dst — y [Hv, Dv];
    //      imm — eps×1e6 (0 — без эпсилона).
    VTM_OP_GDELTA = 0x13,
    // SIGM (задача 0243): поэлементный sigmoid, dst может совпадать с a.
    //      Нужен выходному гейту полного внимания Qwen3.5 (attn_output_gate):
    //      y = sigmoid(gate), затем MUL с выходом ATTN.
    //      a — x, dst — y; формы совпадают.
    VTM_OP_SIGM = 0x14,
    // DTGT (задача 0243): лог затухания Gated Delta Net из проекции `a`:
    //        g[h] = A[h] · softplus(a[h] + dt_bias[h]).
    //      `A` — коэффициент затухания (≤ 0): в GGUF Qwen3.5 тензор `ssm_a`
    //      уже хранит −exp(A_log), поэтому формула HF — одно умножение.
    //      Отдельный опкод нужен потому, что softplus не выражается
    //      имеющимися SILU/MUL/ADD/SCAL, а g зависит от токена.
    //      a — a [Hv], b — A [Hv] (fp32, ssm_a из GGUF), c — dt_bias [Hv]
    //      (fp32), dst — g [Hv]; imm — 0.
    VTM_OP_DTGT = 0x15
} vtm_opcode;

// Флаг MOE: не нормировать веса top-k на единицу (Qwen3 norm_topk_prob=true —
// умолчание, флаг НЕ выставлен). Флаг нужен моделям без нормировки (Mixtral).
#define VTM_MOE_FLAG_NO_RENORM 0x01u
// Флаг GDELTA (0243): value-головы идут в group-major порядке (h = g·Hk+kh),
// как их хранит GGUF Qwen3.5 (`ssm_a`, `ssm_beta`, `attn_gate`, v-строки
// qkv, столбцы `ssm_out` и каналы conv1d — одна и та же перестановка,
// проверено сверкой с safetensors). Без флага — head-major HF (0176).
#define VTM_GDELTA_FLAG_GROUP_MAJOR 0x01u
// Флаг GDELTA (0243): после L2-нормировки умножить q̂ на 1/√Dk, как ядро
// delta-rule в HF (`query = l2norm(query) * query.shape[-1]**-0.5`). Множитель
// до L2 сокращается, поэтому он обязан быть внутри опкода; на масштаб выхода
// влияет только через eps выходного RMSNorm, но при rms(o)~1e-4 — в разы.
#define VTM_GDELTA_FLAG_SCALE_Q 0x02u

// Ядро причинной свёртки CONV4 (Qwen3.5 `linear_conv_kernel_dim`) и размер
// банка GDELTA (`c`..`c+5`). Это часть ABI инструкций 0x12/0x13, а не
// параметр контейнера: компилятор и интерпретатор обязаны считать одинаково.
#define VTM_CONV4_KERNEL       4u
#define VTM_GDELTA_BANK_SIZE   6u

// Разреженное чтение экспертов (задачи 0175, 0177). По умолчанию op MOE
// читает выбранных экспертов явным pread в собственный LRU-кэш: бюджет
// VTM_MOE_CACHE_MB МиБ (1792, если переменная не задана), 0 — выключить и
// вернуться к mmap-страницам с madvise. Кэш — на процесс; ключ включает
// файл (st_dev/st_ino/mtime), смещение банка и номер эксперта, поэтому две
// машины одного контейнера делят данные.
//
// С 0177 чтение вынесено в пул I/O-потоков (VTM_MOE_IO_THREADS, по умолчанию
// 6, 0 — прежний последовательный путь): выбранные эксперты слоя известны все
// сразу после роутера, поэтому воркеры читают k+1..top_k, пока главный поток
// считает k. Байт от этого не больше: набор ключей тот же, pread'ов столько
// же. Многопоточность затрагивает только чтение — арифметика и порядок
// суммирования не меняются, выход MOE побитово тот же.
//
// VTM_MOE_TRACE=1 печатает на HALT hits/misses/cache/pread/alloc плюс время
// (fetch/pread/compute) и счётчики prefetch (pf_jobs/pf_waits/pf_useful);
// VTM_MOE_MADVISE=0 по-прежнему отключает упреждение для mmap-пути (с
// включённым кэшем оно не делается). VTM_MOE_NOCACHE=0 пускает чтение
// экспертов в page cache (замер 0177: хуже, оставлено для A/B).
//
// Батчевый prefill (0179). vtm_run_batch() считает MOE пачкой: токены делятся
// на группы по эксперту, банк эксперта читается один раз на группу. Это не
// меняет семантику инструкции (результат побитово тот же, что у n вызовов
// vtm_run), но требует пачки, сравнимой с длиной промпта: при --prefill-batch
// меньше промпта выигрыш падает, потому что одни и те же эксперты читаются
// заново на каждой пачке.
//
// Потолок пачки и бюджет активаций (0181). У MoE-графов свой потолок
// (VTM_MOE_BATCH_TOKENS, по умолчанию **256** — прежние 128 были не про L1, а
// про бюджет активаций) и бюджет (VTM_MOE_BATCH_MB, по умолчанию 384 МиБ).
// Бюджет — верхняя граница памяти под активации пачки; сама память — C × слот
// токена, и с 0181 слот упакован по интервалам жизни тензоров: у 30B 0,60 МБ
// на токен вместо 3,41 (там 3,41 — сумма всех активаций графа, а одновременно
// живут единицы). Поэтому при 384 МиБ в одну пачку влезают все 256 токенов, а
// не 104, как до 0181. VTM_MOE_BATCH_MB=auto — бюджет по объёму RAM (RAM/32,
// 384–1024 МиБ: 16 ГиБ → 512, 32 ГиБ → 1024), с оглядкой на доступную память
// там, где ОС её сообщает; на выбор размера пачки это уже не влияет, но
// ограничивает память на машинах поменьше.
//
// VTM_MOE_BATCH=0 возвращает поштучный путь целиком (A/B на одном бинарнике),
// VTM_MOE_BATCH_KERNEL=1 — батчевое ядро kind 6/7 внутри группы вместо
// поштучного (умолчание — поштучное: оно побитово как прежний путь и на этой
// машине быстрее, замер 0179). Арифметика MOE от этих переменных не зависит
// ни в одном случае, кроме VTM_MOE_BATCH_KERNEL=1 (f32-ядро, расхождение 1e-7).
// VTM_MOE_TRACE=1 дополнительно печатает слот активаций пачки (КиБ на токен:
// упакованный и без упаковки) и выбранный auto-бюджет.

// --- SAMP: стратегии и параметры ------------------------------------------
//
// imm инструкции SAMP — номер стратегии:
//   0 — argmax (жадно; поведение v0.1 не изменилось);
//   1 — temperature: p = softmax(logits / temperature);
//   2 — top-k: температура, затем k старших логитов (top_k <= 0 — не отсекать);
//   3 — top-p: температура, затем минимальное ядро с суммой вероятностей
//       >= top_p (top_p >= 1 — не отсекать, top_p <= 0 — жадно).
// imm вне 0..3 — VTM_E_UNSUPPORTED: старый Python-эталон трактовал imm > 0 как
// temperature = imm/1000, C-интерпретатор эту конвенцию не наследует (задача
// 0051), поэтому байткод с такими imm надо перекомпилировать.
//
// Параметры читаются из JSON-меты контейнера; ключ ищется на любом уровне
// вложенности (как rope_theta), при отсутствии/порче — дефолт:
//   temperature        double, 1.0;  0 и меньше — жадно (детерминизм);
//   top_k              int,    0;    не отсекать (стратегия 2);
//   top_p              double, 1.0;  не отсекать (стратегия 3);
//   repetition_penalty double, 1.0;  1.0 — штраф выключен;
//   repetition_window  int,    64;   окно последних токенов, 0 — выключить,
//                                    максимум VTM_MAX_REPETITION_WINDOW;
//   sample_seed        int,    0;    зерно ГПСЧ (детерминизм/воспроизводимость).
// Штраф за повторы действует во всех стратегиях и применяется до температуры:
// для каждого токена окна, встретившегося среди последних repetition_window
// сгенерированных токенов, логит > 0 делится на penalty, иначе умножается.
#define VTM_SAMP_ARGMAX      0
#define VTM_SAMP_TEMPERATURE 1
#define VTM_SAMP_TOPK        2
#define VTM_SAMP_TOPP        3

#define VTM_DEFAULT_TEMPERATURE        1.0
#define VTM_DEFAULT_TOP_P              1.0
#define VTM_DEFAULT_REPETITION_PENALTY 1.0
#define VTM_DEFAULT_REPETITION_WINDOW  64
#define VTM_MAX_REPETITION_WINDOW      256

// Флаги локальны для opcode (один и тот же бит значит разное).
#define VTM_FLAG_CAUSAL          0x01u  // SM, ATTN
#define VTM_FLAG_INPLACE         0x02u  // подсказка: dst может совпадать с a
#define VTM_FLAG_EMB_INPUT       0x01u  // EMB: взять токен из vtm_set_token()
#define VTM_FLAG_ROPE_INTERLEAVED 0x02u // ROPE: пары (2i, 2i+1), иначе половинки
// ROPE: повернуть только первые `rotary_dim` dim головы (мета), остальные
// скопировать. Qwen3.5: partial_rotary_factor=0.25 при head_dim=256 → 64.
#define VTM_FLAG_ROPE_PARTIAL     0x04u
// TMV: поле a задано в транспонированном виде [cols, rows] (например,
// lm_head = Eᵀ при tied_embeddings хранится как [hidden, vocab]).
#define VTM_FLAG_TMV_TRANSPOSED  0x04u

// Флаги заголовка контейнера.
#define VTM_HEADER_FLAG_F32_SCALES       0x0001u // raw-триты: масштабы fp32
// Расширение C: явно сказать, что неоднозначный n_scale — это блок 160.
// Python-эталон этот бит не ставит (у него канон 128) и не проверяет flags.
#define VTM_HEADER_FLAG_SCALE_BLOCK_160  0x8000u

// --- бэкенд ----------------------------------------------------------------
// Контракт из docs/vtm.md: поле NULL — интерпретатор берёт скалярную версию.
// tmv: w — поток слов pack20 (32 байта = 160 тритов), scales — масштабы,
// x — строка длины cols, y — rows. tmv_blocks — то же, но с явным размером
// блока масштаба (128 — канон Python-эталона, 160 — docs/trit-format).
// Старый tmv считает блок 160; если tmv_blocks == NULL, интерпретатор
// использует tmv только для 160 и падает обратно на скаляр для 128.
typedef struct vtm_backend {
    const char *name;
    int (*tmv)(float *y, const uint8_t *w, const float *scales,
               const float *x, int rows, int cols);
    int (*rmsnorm)(float *y, const float *x, const float *w, int n, float eps);
    int (*silu)(float *y, const float *x, int n);
    int (*mul)(float *y, const float *a, const float *b, int n);
    int (*add)(float *y, const float *a, const float *b, int n);
    int (*scal)(float *y, const float *x, float k, int n);
    int (*softmax)(float *y, const float *x, int rows, int cols,
                   int causal, int offset);
    int (*emb)(float *y, const float *e, int dim, int token);
    int (*copy)(float *y, const float *x, int n);
    // Расширение v0.1: TMV с явным блоком масштаба (128/160). В конце
    // структуры, чтобы позиционные инициализаторы из спеки не сдвигались.
    int (*tmv_blocks)(float *y, const uint8_t *w, const float *scales,
                      const float *x, int rows, int cols, int scale_block);
} vtm_backend;

// Два скалярных варианта TMV: LUT на 5 тритов (243 записи) и прямая
// распаковка делением на 3. Различие только в tmv; остальные ядра общие.
extern const vtm_backend vtm_backend_scalar_lut;
extern const vtm_backend vtm_backend_scalar_direct;

// --- машина ----------------------------------------------------------------
typedef struct vtm vtm_t;

// Эффективные параметры SAMP из меты контейнера (для отладки, тестов и
// логов хоста). Заполняется vtm_sampling_params(); при отсутствии меты —
// дефолты VTM_DEFAULT_*. Разбор — линейный проход по JSON, не для горячего
// цикла; сам интерпретатор держит разобранные параметры в машине.
typedef struct {
    double   temperature;
    int      top_k;
    double   top_p;
    double   repetition_penalty;
    int      repetition_window;   // 0 — штраф выключен
    uint64_t sample_seed;
    int      has_seed;            // 1 — sample_seed задан в мете
} vtm_sampling;

// 1 — мета есть и разобрана; 0 — меты нет, поля заполнены дефолтами.
int vtm_sampling_params(const vtm_t *m, vtm_sampling *out);

// Callback получает выбранный SAMP токен и позицию (m->position).
// Возврат != 0 — вежливая остановка прогона (vtm_run вернёт VTM_OK).
typedef int (*vtm_emit_fn)(void *user, int token, int position);

// Загрузить .vtm из файла. NULL — ошибка; причина в vtm_last_error().
vtm_t *vtm_load(const char *path);

// То же из памяти. data не забирается и может быть освобождён сразу после
// возврата. status/errbuf могут быть NULL.
vtm_t *vtm_load_mem(const void *data, size_t size,
                    vtm_status *status, char *errbuf, size_t errcap);

void vtm_free(vtm_t *m);

uint32_t vtm_tensor_count(const vtm_t *m);
const vtm_tensor *vtm_tensor_by_index(const vtm_t *m, uint32_t index);
const vtm_tensor *vtm_tensor_by_name(const vtm_t *m, const char *name);

// --- kind 4 (int8) в памяти: упакован или развёрнут (задача 0170) ----------
//
// По умолчанию int8-таблица остаётся упакованной: в арене лежат только
// fp32-масштабы (n_scales·4 байт), а байты q читаются из отображения файла.
// EMB разворачивает одну строку, lm_head (MM/TMV) считает GEMV по упакованной
// таблице. VTM_I8_EMB=0 возвращает прежнее поведение (0044): загрузчик
// разворачивает таблицу в fp32 в арене (на 3B это +0,9 ГиБ RSS) и тензор
// приходит в интерпретатор как kind 1.
//
// Режим читается при загрузке контейнера, поэтому vtm_i8_emb_set_mode()
// действует только на контейнеры, загруженные после вызова (это же нужно
// парному A/B: эталон — отдельно загруженная копия с VTM_I8_EMB=0).
int vtm_i8_emb_mode(void);          // 1 — упакован (по умолчанию), 0 — fp32
int vtm_i8_emb_set_mode(int mode);  // 0/1, -1 — снова env; возвращает режим

uint32_t vtm_instr_count(const vtm_t *m);
const vtm_instr *vtm_instruction(const vtm_t *m, uint32_t index);

// Бэкенд по умолчанию — vtm_backend_scalar_lut; NULL возвращает скаляр.
void vtm_set_backend(vtm_t *m, const vtm_backend *backend);
const char *vtm_backend_name(const vtm_t *m);

// Входной токен для EMB с флагом VTM_FLAG_EMB_INPUT. -1 — не задан.
void vtm_set_token(vtm_t *m, int token);
int vtm_input_token(const vtm_t *m);

// База позиции: ROPE/KVW/ATTN/SM считают позицию как m->position + imm.
// Хост двигает её между вызовами vtm_run(); внутри прогона она не меняется.
void vtm_set_position(vtm_t *m, int position);
int vtm_position(const vtm_t *m);
int vtm_generated(const vtm_t *m);

// Сбросить позицию, входной токен, счётчик сгенерированных, halted и ошибку.
// Тензоры и KV-кэш не обнуляются — это делает вызывающий, если нужно.
void vtm_reset(vtm_t *m);

vtm_status vtm_run(vtm_t *m, vtm_emit_fn emit, void *user);

// --- батчевый prefill (задача 0112) ----------------------------------------
//
// vtm_run_batch() прогоняет ids[0..n) за один проход по графу вместо n полных
// проходов. Смысл — переиспользовать чтение весов: одна и та же матрица
// применяется сразу к n векторам активаций (батчевый TMV/MM), а не читается
// заново на каждый токен.
//
// Контракт (им пользуется CLI/C-ABI, задача 0114):
//   * start = vtm_position(m) на входе; токен ids[k] считается на глобальной
//     позиции start + k, как если бы хост вызвал vtm_set_position(start+k),
//     vtm_set_token(ids[k]), vtm_run(m, NULL, NULL).
//   * emit не вызывается: это prefill, а не генерация. SAMP при этом
//     исполняется на каждом токене (как в n обычных прогонах), поэтому
//     счётчик сгенерированных, история повторов и ГПСЧ сэмплера сдвигаются
//     ровно так же.
//   * После успешного вызова состояние машины — логиты последнего токена,
//     K/V-кэш всех n токенов, счётчик, сэмплер, halted, input_token
//     (== ids[n-1]) и позиция == start + n - 1 — побитово равно состоянию
//     после n вызовов vtm_run() по одному токену на том же бэкенде.
//   * n == 0 — no-op, VTM_OK, позиция и входной токен не меняются.
//   * start + n - 1 вне int — VTM_E_BOUNDS до первого токена; при ошибке
//     внутри прогона состояние частичное (как после неуспешного vtm_run).
//   * программа — каноническая, как у кэша префикса (0081): активации суть
//     чистые функции от токена, позиции, K/V и весов; тензоров-накопителей,
//     переживающих vtm_run, нет. Иначе n прогонов и пачка разошлись бы в
//     том, с каким состоянием токен начинает проход (пачка стартует все
//     токены с состояния перед пачкой; канон его всё равно перезаписывает).
//     Исключение — состояния CONV4/GDELTA (0176): они обновляются на каждом
//     токене, поэтому эти инструкции считаются по токену в порядке пачки
//     (batch_token_op), а не батчевым ядром; остальные инструкции пачки
//     результат не меняют.
//
// Кэш префикса (0081/0087) и кольцо KV (0076):
//   * K/V пишутся теми же KVW на те же глобальные позиции, поэтому запись
//     внутри батча инвалидирует кэш префикса ровно по прежним правилам
//     (KVW: позиция < длины префикса или >= окна).
//   * кольцо KV: пачка не должна затирать слот, который ещё нужен строке
//     внимания внутри той же пачки. Это выполняется, пока все позиции пачки
//     меньше окна (start + C <= win); иначе vtm_run_batch сам режет пачку и
//     считает токены по одному — результат тот же, скорость как у vtm_run.
//   * vtm_cache_prefix()/vtm_run_cached() с задачи 0112 сами прогоняют
//     префикс/хвост через vtm_run_batch(): на скалярном бэкенде это пачка,
//     на SIMD — прежний путь по токену. Снимок кэша и побитовое состояние
//     те же, что у цикла по токену (это и проверяют тесты кэша 0081).
//     Сам vtm_run_batch снимка кэша не создаёт: после него
//     vtm_cache_prefix_len() == 0, если кэша не было.
//
// Батчевые ядра. Ускорение даёт только батчевый TMV/MM — это 98% времени
// графа Qwen-формы. Ядра повторяют арифметику скалярного бэкенда (double,
// накопление по блоку масштаба, тот же порядок сложений), поэтому на
// scalar-lut243/scalar-direct результат побитово равен n вызовам vtm_run.
// На SIMD-бэкенде батчевые ядра есть (NEON и AVX2, задача 0122): точность
// ≤1e-5 против скалярного батча, argmax и позиции совпадают точно; замер
// prefill на форме 1.5B — 2,14× (32 токена) и 2,15× (128). Побитовость там не
// гарантируется и не обещается: если она нужна — VTM_BACKEND=scalar.
//
// Кэш префикса (0081) на SIMD сознательно идёт по токену: его контракт —
// побитовое равенство прежнему прогону, а батчевые ядра его не дают.
// Так же (по токену) идёт вызов при включённой трассировке vtm_set_trace():
// записи трассы остаются прежними, по инструкции на токен.
//
// Память. На пачку выделяются копии активаций: C · (сумма размеров
// записываемых тензоров). Для формы 1.5B это ~4,7 МиБ на токен, пачка
// ограничена 16 токенами и 96 МиБ (на 1.5B — ~75 МиБ, +75 МиБ к RSS); при
// нехватке памяти вызов откатывается на путь по токену и всё равно
// возвращает VTM_OK.
vtm_status vtm_run_batch(vtm_t *m, const int32_t *ids, int n);

// --- отмена длинного прогона (задача 0185) --------------------------------
//
// vtm_run() на один токен неделим, но пачка prefill — нет: vtm_run_batch()
// исполняет инструкции по очереди для всех токенов пачки, и именно там
// «стоп» раньше ждал конца пачки (до 256 токенов). Признак отмены —
// необязательный callback, который интерпретатор опрашивает:
//   * в vtm_run_batch() — перед каждой инструкцией пачки и перед переходом к
//     следующей пачке (то есть на порядок чаще, чем «раз в пачку»);
//   * в поштучном пути пачки (batch_sequential) — перед каждым токеном.
// Возврат != 0 — остановиться: vtm_run_batch() вернёт VTM_E_CANCELLED.
// Состояние машины после этого частичное (как после неуспешного vtm_run):
// K/V и позиция не описывают ни один префикс, поэтому хост обязан начать
// заново с vtm_reset() — C-ABI (api.c) так и делает.
//
// Callback не должен звать vtm_run()/vtm_free()/vtm_set_cancel() на той же
// машине (признак снимается один раз на входе в прогон, как у трассировки).
// NULL — отмена выключена (поведение прежнее, без единой лишней проверки на
// инструкцию). Один и тот же callback безопасно звать из другого потока,
// если он сам потокобезопасен (api.c использует для этого atomic_int).
typedef int (*vtm_cancel_fn)(void *user);

void vtm_set_cancel(vtm_t *m, vtm_cancel_fn should_stop, void *user);

// --- трассировка по инструкциям (задача 0082) ------------------------------
//
// Профиль (задача 0071) считал доли операций оценкой: копировал инструкции
// класса и вычитал времена. Это не различает «операция медленная» и «оценка
// плохая». Хук ниже даёт настоящий замер: интерпретатор зовёт callback после
// каждой исполненной инструкции и отдаёт её длительность, снятую
// clock_gettime(CLOCK_MONOTONIC) до и после вызова операции. Стоимость хука
// (два clock_gettime на инструкцию) платится только когда он установлен:
// без callback цикл исполнения не читает часы.
//
// Запись — на каждую инструкцию, включая HALT и неуспешную (st != VTM_OK):
// по ним видно, где прогон кончился. Значения времени — нс.
typedef struct vtm_trace_rec {
    // Порядковый номер записи в текущем vtm_run(), с 0. Перезапускается
    // каждым прогоном: pc различает инструкции программы, index — события.
    uint32_t index;
    // Индекс инструкции в программе (адрес, pc) и её opcode/flags как в
    // контейнере.
    uint32_t pc;
    uint8_t  opcode;
    uint8_t  flags;
    // Размер выхода: элементов в dst-тензоре (f32) и байт (out_elems·4).
    // 0 — инструкция никуда не пишет (HALT) или dst вне программы.
    uint32_t out_elems;
    uint32_t out_bytes;
    // Абсолютная метка старта инструкции (нс, CLOCK_MONOTONIC) и её
    // длительность (нс). dur_ns == 0, если часы недоступны или длительность
    // меньше разрешения часов: на macOS clock_gettime(CLOCK_MONOTONIC) шагает
    // по ~1 мкс, поэтому одиночная инструкция дешевле микросекунды меряется
    // как 0/1 мкс. Доли операций от этого не страдают: они считаются по
    // сумме длительностей за много прогонов, где шум усредняется.
    uint64_t t_ns;
    uint64_t dur_ns;
} vtm_trace_rec;

// Возврат != 0 — вежливая остановка прогона: vtm_run() вернёт VTM_OK, как у
// vtm_emit_fn. Callback не должен звать vtm_run()/vtm_free() на той же
// машине (переустановка vtm_set_trace() из callback тоже не поддержана:
// флаг «трассируем» снимается один раз на входе в vtm_run).
typedef int (*vtm_trace_fn)(void *user, const vtm_trace_rec *rec);

// Включить трассировку (cb != NULL) или выключить (cb == NULL). Действует на
// следующие vtm_run()/vtm_run_cached(); vtm_reset() трассировку не снимает.
void vtm_set_trace(vtm_t *m, vtm_trace_fn cb, void *user);

// --- кэш префикса (задача 0081) --------------------------------------------
//
// Системный промпт повторяется в каждом запросе, а прогон 512 токенов стоит
// десятки миллисекунд. K/V префикса уже лежат в тензорах машины (KVW пишет
// их туда), поэтому «кэш» — это не копия K/V, а запись о том, что текущее
// состояние машины соответствует прогону ровно ids[0..n): sha256 от ids,
// длина, позиция и снимок состояния сэмплера. Повторный запрос с тем же
// префиксом не пересчитывает его: состояние восстанавливается из снимка, а
// прогон продолжается с позиции n.
//
// Сравнение префикса — по SHA-256, а не побайтово по ids. Копия ids в машине
// означала бы либо фиксированный предел длины, либо malloc, который
// vtm_free() (loader.c, вне зоны задачи) не освободит: утечка на каждую
// машину. 32 байта хеша дают ту же гарантию — совпадение 256-битного
// SHA-256 вместо побайтового сравнения это событие 2^-256, — а цена (один
// проход хеша по n·4 байтам) на фоне прогона модели не видна.
//
// Семантика:
//   vtm_cache_prefix() — vtm_reset() и прогон ids по одному токену (position
//       = i, как у хоста), затем снимок. Прежний кэш заменяется.
//   vtm_run_cached() — если ids[0..len) совпадает с кэшем (len — длина
//       префикса), префикс не считается: снимок восстанавливается, прогон
//       идёт с position = len. Иначе — честный полный прогон после
//       vtm_reset(), и кэшем становится вся последовательность ids (так
//       следующий запрос с тем же промптом и другим продолжением попадёт в
//       кэш). При попадании кэш остаётся префиксом: запросы с тем же
//       префиксом и разными хвостами переиспользуют его повторно.
//   Обе функции не вызывают emit: это прогон промпта, а не генерация.
//   После vtm_run_cached() состояние машины (позиция, счётчик, история и
//   ГПСЧ сэмплера, K/V) побитово равно состоянию после полного прогона тех
//   же ids по одному токену.
//
// Инвалидация (кэш перестаёт использоваться, следующий вызов считает всё
// заново): vtm_reset() и любое движение состояния назад; смена бэкенда;
// запись K/V на позицию меньше длины префикса (затирает слоты префикса) или
// за пределы окна KV-кэша (кольцо начинает переиспользовать слоты префикса).
// Явного освобождения нет: кэш — поля машины, память не выделяется.
//
// Ограничение: программа обязана считать проход токена из EMB и K/V, без
// тензоров-накопителей, переживающих vtm_run (канон VTM: тензоры — чистые
// функции от токена, позиции, K/V и весов). Кэш рассчитан на причинное
// окно ATTN (KVW → ATTN с CAUSAL), как в компиляторе Qwen-слоя.
vtm_status vtm_cache_prefix(vtm_t *m, const int32_t *ids, int n);
vtm_status vtm_run_cached(vtm_t *m, const int32_t *ids, int n);

// Длина годного кэшированного префикса (0 — кэша нет; после vtm_reset() и
// смены бэкенда тоже 0) и счётчики попаданий/промахов vtm_run_cached().
// Для тестов и диагностики: по ним видно, был прогон полным или с пропуском.
int vtm_cache_prefix_len(const vtm_t *m);
void vtm_cache_stats(const vtm_t *m, uint64_t *hits, uint64_t *misses);

// Текст ошибки последнего прогона (буфер внутри машины).
const char *vtm_error_message(const vtm_t *m);
int vtm_halted(const vtm_t *m);

// --- метаданные контейнера -------------------------------------------------
// JSON-метаданные лежат за секцией данных, перед программой (docs/vtm.md,
// «Метаданные»). Загрузчик читает их терпимо: нет меты, битый JSON, битые
// смещения — это не ошибка загрузки, а откат на дефолты. Читаются ключи,
// влияющие на исполнение: rope_theta, rope_layout, vocab_size,
// tied_embeddings; ключи ищутся на любом уровне вложенности (в том числе в
// meta["model"]).
typedef enum {
    VTM_ROPE_LAYOUT_HALF = 0,        // пары (i, i + head_dim/2) — Qwen/Llama
    VTM_ROPE_LAYOUT_INTERLEAVED = 1  // пары (2i, 2i+1) — GPT-NeoX
} vtm_rope_layout;

#define VTM_DEFAULT_ROPE_THETA 10000.0

// 1 — JSON-объект разобран; 0 — меты нет или она битая (действуют дефолты).
int vtm_meta_present(const vtm_t *m);
// theta для ROPE; без меты или с некорректным значением — 10000.
double vtm_meta_rope_theta(const vtm_t *m);
// vtm_rope_layout; без меты — VTM_ROPE_LAYOUT_HALF.
int vtm_meta_rope_layout(const vtm_t *m);
// vocab_size из меты; 0 — не задан (размер брать из dims тензора EMB).
uint32_t vtm_meta_vocab_size(const vtm_t *m);
// 1 — lm_head разделяет таблицу с эмбеддингами (tied); 0 — нет/неизвестно.
int vtm_meta_tied_embeddings(const vtm_t *m);
// Сырой JSON (NUL-терминированный) или ""; живёт до vtm_free().
const char *vtm_meta_json(const vtm_t *m);

// --- кодек тритов ----------------------------------------------------------
// Контрольные векторы docs/trit-format.md:
//   все -1 -> 0x00000000, все 0 -> 0x67EA0DC8,
//   все +1 -> 0xCFD41B90, (+1,-1)*10 -> 0x33F506E4.
uint32_t vtm_trit_pack20(const int8_t trits[20]);
uint32_t vtm_trit_pack(const int8_t *trits, int n); // n <= 20, добор нулями
void vtm_trit_unpack20(uint32_t word, int8_t out[20]);

// Развернуть n_trits из потока слов. 0 — успех, -1 — порча/переполнение.
int vtm_trit_decode_words(const uint32_t *words, uint32_t n_words,
                          int8_t *out, uint32_t n_trits);

// Развернуть тензор kind==TRIT (n_trits <= n_elements).
int vtm_tensor_unpack_trits(const vtm_tensor *t, int8_t *out, uint32_t n_trits);

// IEEE 754 binary16 / bfloat16 <-> float. Нужны загрузчику и тестам.
float vtm_half_to_float(uint16_t h);
uint16_t vtm_float_to_half(float f);
float vtm_bf16_to_float(uint16_t b);
uint16_t vtm_float_to_bf16(float f);

#ifdef __cplusplus
}
#endif

#endif // VTM_H
