# CUDA-бэкенд ВТМ: каркас и карта ядер (задача 0244)

> Актуально на 2026-11-29.

Статус: **каркас**. Интерфейс, сборка, выбор бэкенда и заглушки готовы; ядра
ещё не написаны. На машине без NVIDIA поведение не меняется: все операции
CUDA возвращают «не взялся» (1/-1), и рантайм считает прежним CPU-путём.
Наполнение — на машине с `nvcc` и GPU, по карте ниже.

Связано: [ADR 0021](adr/0021-metal-gpu-backend.md) (Metal-бэкенд),
[задача 0244](../ai/tasks/0244-cuda-backend-skeleton.md), [docs/vtm.md](vtm.md)
(контракт `vtm_backend`, выбор бэкенда).

## Зачем

Metal закрывает Mac, но на ПК с NVIDIA ВТМ считает только CPU: 27B dense на
CPU — 5–7 ток/с. Поверхность `vtm_backend.h` уже отделяет исполнителя ядер от
интерпретатора, поэтому CUDA — второй GPU-исполнитель, а не переписывание
рантайма. Каркас фиксирует API, сборку и точку интеграции заранее, чтобы
написание ядер на железе было механическим портированием, а не проектированием.

## Сборка

Требования:

* CUDA Toolkit **12.x** (нужен `nvcc`, C++17; для новых карт — Toolkit,
  поддерживающий их compute capability: RTX 50xx/Blackwell — 12.8+);
* драйвер NVIDIA, поддерживающий эту версию Toolkit;
* Linux или macOS. Windows ВТМ не поддерживает (см. `vtm.h`);
* `make`, C/C++ компилятор, pthread — как для обычной сборки.

Makefile (`src/vtm/Makefile`):

```sh
# auto (по умолчанию): nvcc найден -> CUDA-сборка, иначе заглушки
make -C src/vtm WITH_CUDA=auto

# явно включить (без nvcc — ошибка сборки, а не тихий CPU-путь)
make -C src/vtm WITH_CUDA=1 NVCC=/usr/local/cuda/bin/nvcc

# явно выключить даже при установленном Toolkit
make -C src/vtm WITH_CUDA=0
```

Что делает Makefile:

| `WITH_CUDA` | `VTM_WITH_CUDA` | объекты | линковка |
|---|---|---|---|
| `auto` + `nvcc` есть | 1 | `backend_cuda.o` (nvcc) | `-lcudart` |
| `auto` + `nvcc` нет | 0 | заглушки в `backend_scalar.c` | без CUDA |
| `0` | 0 | заглушки | без CUDA |
| `1` + `nvcc` есть | 1 | `backend_cuda.o` | `-lcudart` |
| `1` + `nvcc` нет | — | `make` падает с текстом «nvcc не найден» | — |

`backend_cuda.cu` в каркасе — только host-код (ни одного `__global__`),
поэтому обычного `ar` достаточно. Когда появятся device-ядра, для линковки
может понадобиться relocatable device code:

```make
NVCCFLAGS += -rdc=true -gencode arch=compute_80,code=sm_80
# и отдельный nvcc -dlink ... перед сборкой исполняемого файла
```

Точный `-gencode` выбирается по карте: `-arch=native` на машине сборки либо
явный список (например, `compute_80` для A100/RTX 30xx, `compute_89` для
L40S/RTX 40xx, `compute_120` для RTX 50xx). Для каркаса arch-флаги не нужны:
device-кода нет.

Проверка выбора бэкенда:

```sh
VTM_BACKEND=cuda ./src/vtm/vtm inspect demo/model.vtm
```

На сборке без CUDA печатается ровно это и прогон продолжается на CPU:

```
VTM: VTM_BACKEND=cuda: собрано без CUDA (нужен nvcc) — бэкенд simd (откат)
```

На сборке с CUDA, но без ядер (текущий каркас):

```
VTM: CUDA: ядра ещё не реализованы (каркас 0244) — бэкенд simd (откат)
```

`vtm_cuda_compiled()` при этом 1, `vtm_cuda_available()` — есть ли устройство,
`vtm_cuda_ready()` — 0 (ядра не готовы). `auto` выбирает CUDA только когда
все три условия выполнены, поэтому на NVIDIA-машине с каркасом `auto`
остаётся `simd` и не теряет батчевые CPU-пути.

## Поверхность и семантика

Поверхность повторяет Metal (`vtm_backend.h`, раздел CUDA):

| Группа | Функции | Контракт каркаса |
|---|---|---|
| Состояние | `vtm_cuda_available/compiled/ready/active/gemv_active/mode/set_mode/set_active` | без CUDA: 0/0/0; режимы `VTM_CUDA_OFF/FULL/BATCH` |
| Описатель | `vtm_backend_cuda()` | `.name == "cuda"`, ядра simd; без CUDA — NULL |
| GEMV декода | `vtm_cuda_q4k_gemv`, `q6k`, `i8` | -1 (CPU-путь) |
| GEMM prefill | `vtm_cuda_qk_gemm`, `qk_gemm_arena`, `gemm_flush`, `gemm_pad` | -1 / 1 / 0 / 1 |
| Арена пачки | `vtm_cuda_batch_arena/_drop` | -1 / no-op |
| Attention | `vtm_cuda_attn_prefill` | 1 (CPU-путь) |
| Декод-сессия | `vtm_cuda_defer_begin/active/gemv/submit/wait/end` | -1 / 0 / 1 / -1 / -1 / -1 |
| Граф токена | `vtm_cuda_graph_*` | available/active 0, остальное -1 |
| Статистика | `vtm_cuda_stats_get`, `vtm_cuda_min_mac` | нули, `VTM_CUDA_MIN_MAC` (по умолчанию 1M MAC) |
| Забыть буферы | `vtm_cuda_forget_all` | no-op до появления device-кэша |

Правила те же, что у Metal:

1. Ядро не роняет прогон: ошибка/неготовность — `-1` (или `1` для «не взялся»
   у батчевых), вызывающий идёт прежним CPU-путём.
2. `0` у батчевых — «поставлено в очередь»; числа готовы после `gemm_flush`.
3. Пока очередь/сессия не закрыта, арену читать нельзя: её пишет GPU.
4. Побитового паритета с CPU нет: контракт точности — **argmax совпадает,
   `max|Δlogits| ≤ 1e-2`** (f32-путь может держать 1e-5, f16/тензорные ядра —
   1e-2, см. 0214/0216).
5. `VTM_Q4K_STRICT=1` (если/когда CUDA-путь появится в GEMV) должен выключать
   GPU так же, как Metal/NEON.

### Почему каркас не трогает `interp.c`

Сейчас `interp.c` знает только `vtm_metal_*` (под `#if VTM_WITH_METAL`), а
`vtm_backend_by_name()`/`vtm_backend_note_active()` — единственные общие точки
выбора. Каркас добавляет CUDA в выбор, но **не** вставляет вызовы
`vtm_cuda_*` в горячий цикл: пока ядер нет, это были бы мёртвые ветки, а
трогать горячий путь без возможности прогнать на железе — риск. Когда ядра
появятся, интеграция — отдельный шаг (см. «Порядок работ», п. 6): либо общий
слой `vtm_gpu_*` в `interp.c`, либо `#if VTM_WITH_CUDA`-ветки рядом с
Metal-ветками. До этого `VTM_BACKEND=cuda` на CUDA-сборке — честный CPU-путь
(имя `cuda` у описателя, ядра simd).

## Карта ядер

Откуда портируем — исходники Metal: `src/vtm/vtm_metal.metal` (MSL) и
`src/vtm/backend_metal.m` (host: диспетчеризация, буферы, очереди). Номера
строк — на момент 0244. «Оценка» — человеко-дни одного инженера с доступом к
GPU, включая отладку на живой модели, без учёта ожидания железа.

| # | Ядро CUDA (план) | Что делает | Откуда портируем (Metal/MSL) | Оценка |
|---|---|---|---|---|
| 1 | `vtm_cuda_q4k_gemv` (kind 6) | `y[r]=Σ w·x`, Q4_K, декод; варианты 1/4 строки на блок | MSL `vtm_q4k_gemv` (`vtm_metal.metal:62`), `vtm_q4k_gemv_r4` (`:228`), `vtm_q4k_gemv4` (`:634`); host `metal_gemv` (`backend_metal.m:608,727`), выбор ядра `metal_gemv_ps` (`:369`) | 5–7 |
| 2 | `vtm_cuda_q6k_gemv` (kind 7) | то же для Q6_K | MSL `vtm_q6k_gemv` (`:121`), `_r4` (`:294`) | +2–3 (после п.1) |
| 3 | `vtm_cuda_i8_gemv` (kind 4) | int8-таблица словаря: `y[r]=Σ q·scale·x` | MSL `vtm_i8_gemv` (`:181`); host `metal_gemv` kind 2 | 2–3 |
| 4 | `vtm_cuda_qk_gemm` | батчевый prefill: n_tokens × матрица, один dispatch; f32-тайл 16/32 токенов (0214) | MSL `vtm_q4k_gemm_t16/t32` (`:936`), `vtm_q6k_gemm_t16/t32` (`:938`), `vtm_i8_gemm_t16/t32` (`:989`), общий макрос `VTM_TILE_KERNEL` (`:776–935`); host `gemm_dispatch` (`backend_metal.m:1367`), `metal_gemm_body` (`:1760`) | 6–8 |
| 5 | `vtm_cuda_qk_gemm_arena` + `gemm_flush` | вход/выход со stride на токен, матрицы слоя копятся в одной очереди, арена — один буфер | host `vtm_metal_qk_gemm_arena` (`backend_metal.m:1541`), `gemmq_open/flush` (`:1472,1491`), `GemmArgs` (x/y offset, stride) | 3–5 (после п.4) |
| 6 | f16-тензорный GEMM (0216) | Q4_K/Q6_K → half → `mma`/`wmma` 16×8×16, накопление f32; цель prefill ≥450 GMAC/s | MSL `VTM_F16_KERNEL`, `vtm_q4k_gemm_f16_t16/t32` (`:1139–1146`), `vtm_q6k_gemm_f16_t16/t32`; host `gemm_f16_env` (`backend_metal.m:1243`) | 5–8 |
| 7 | `vtm_cuda_rmsnorm` (RMSN + RMSH) | RMSNorm по строке; RMSH — та же формула по последней оси (rows > 1) | MSL `vtm_rmsnorm` (`:385`); host `vtm_metal_graph_norm` (`backend_metal.m:2163`) | 3–4 |
| 8 | `vtm_cuda_rope` | half/interleaved RoPE; cos/sin считает CPU в double, ядро только вращает | MSL `vtm_rope` (`:425`); host `vtm_metal_graph_rope` (`:2193`) | 2–3 |
| 9 | `vtm_cuda_silu` | SiLU поэлементно | MSL `vtm_silu` (`:453`) | 1 |
| 10 | `mul/add/copy` | поэлементные ядра | MSL `vtm_mul` (`:471`), `vtm_add` (`:486`), `vtm_copy` (`:607`) | 1–2 |
| 11 | `vtm_cuda_kvw` | запись K/V в кольцевой кэш по слоту | MSL `vtm_kvw` (`:509`); host `graph_kvw` (`:2335`) | 1–2 |
| 12 | `vtm_cuda_attn_decode` | attention декода (q_len=1), online-softmax по окну | MSL `vtm_attn_decode` (`:538`); host `graph_attn` (`:2367`) | 4–5 |
| 13 | `vtm_cuda_attn_prefill` | C независимых декодных вниманий пачки в одном dispatch | MSL `vtm_attn_prefill` (`:1181`); host `vtm_metal_attn_prefill` (`:1656`) | 3–5 |
| 14 | `vtm_cuda_argmax_batch` | argmax по пачке строк логитов (для SAMP/проверок) | **в Metal отдельного ядра нет**: argmax в `SAMP` считается на CPU (`interp.c`) | 2–3 |
| 15 | арена батча | один device-буфер на прогон пачки, рост по мере надобности, без копий на матрицу | host `gemm_arena_attach` (`backend_metal.m:1293`), `batch_arena` (`:1912`), `VTM_METAL_GEMM_PAD=32` (`:1195`) | 3–4 |
| 16 | декод-сессия (defer) | `cudaStream` + события, ping-pong 2 сцены, ждать только когда нужен результат | host `vtm_metal_defer_*` (`backend_metal.m:919–1146`), `defer_submit_locked` (`:873`) | 4–6 |
| 17 | граф токена | все операции токена в один поток; позже — `cudaStreamBeginCapture`/`cudaGraphLaunch` | host `vtm_metal_graph_*` (`backend_metal.m:2020–2498`) | 4–6 |

### Память: отличие от Metal

Apple Silicon делит память с GPU, поэтому Metal берёт `mmap`-регион весов
zero-copy (`newBufferWithBytesNoCopy`). У дискретной NVIDIA так нельзя:
host-память доступна GPU только по PCIe, и каждый GEMV декода читал бы веса
через PCIe (~16–32 ГБ/с) вместо HBM (~0,8–3 ТБ/с). План:

1. **Веса — копия в VRAM один раз на модель.** Кэш `(ptr, bytes) -> device
   buffer`, как кэш привязок Metal. 3B Q4_K — ~1,9 ГБ, 27B Q4_K — ~15 ГБ;
   на 24 ГБ обе влезают, но остаётся место KV/активациям.
2. **Арена пачки — один растущий device-буфер** на прогон; матрица слоя
   передаётся смещением, а не новым буфером (0214).
3. **Pinned staging — только для мелких активаций** (`cudaHostAlloc` или
   `cudaHostRegister` на арену), если замер покажет, что копирование
   активаций дороже счёта. `cudaHostRegister` на `mmap` требует выравнивания
   по странице и учёта того, что регистрация «пинит» память.
4. **Unified memory — не по умолчанию:** миграция страниц на дискретной карте
   даёт непредсказуемые паузы; лучше явные копии.
5. **Не хватило VRAM** — слой/матрица остаётся на CPU (частичный offload),
   а не OOM. Это отдельный механизм, его в каркасе нет.

Для 27B на 24 ГБ понадобится квантование/вытеснение экспертов; это уже
вопрос модели, а не API.

## Порядок работ

1. **Инфраструктура (2–3 д).** Контекст `cudaSetDevice`, stream, обработка
   ошибок (лог один раз, откат), кэш device-буферов, статистика
   `vtm_cuda_stats`, `vtm_cuda_ready() -> 1` в конце этапа.
2. **GEMV декода (7–10 д).** Q4_K, Q6_K, int8 (пп. 1–3 карты). Это первый
   реальный выигрыш на декоде; проверка — `bench_backend --check` и паритет
   argmax/Δlogits на 3B.
3. **Батчевый GEMM prefill (0214, 6–8 д).** f32-тайл, arena/stride, очередь
   матриц слоя (пп. 4–5). Цель — не медленнее CPU на 64/128 токенах.
4. **f16-тензорные ядра (0216, 5–8 д).** `mma`/`wmma`, f16-накопление,
   переключатель f32/f16 и честная запись допуска (1e-2 против 1e-5).
5. **Граф токена (0204, 9–12 д).** RMSNorm/RMSH, RoPE, SiLU, MUL/ADD/COPY,
   KVW, attention decode, затем attention prefill (пп. 7–13). После этого
   декод не должен упираться в CPU-синхронизации.
6. **Интеграция с `interp.c` (4–6 д).** Общий GPU-слой или CUDA-ветки вместо
   жёстких `vtm_metal_*`; признание имени `cuda` в `batch_backend_enabled`,
   `batch_use_simd`, `metal_graph_eligible`-аналогах; `vtm_free` →
   `vtm_cuda_forget_all`.
7. **Декод-сессия и CUDA Graph (4–6 д).** `defer` на stream/событиях,
   ping-pong, затем capture графа токена (пп. 16–17).
8. **Сэмплинг/argmax, арена, мелочи (2–4 д).** `argmax` пачки, pinned staging,
   `VTM_CUDA_MIN_MAC` (пп. 14–15).
9. **Проверки и замеры (5–8 д).** Точность на 3B/4B/27B, prefill 64/128/250/500,
   декод, профиль PCIe/VRAM, регрессии `make test`, Python-набор, отчёт.

Итого ориентировочно **34–56 человеко-дней** (7–11 недель одного инженера) до
состояния «CUDA быстрее CPU на декоде и prefill», без учёта времени на
получение железа и подбора `-gencode` под конкретную карту. Каркас 0244 —
примерно 1–2 дня из этой оценки.

## Проверки

Без CUDA (эта машина):

```sh
make -C src/vtm clean
make -C src/vtm WITH_CUDA=auto test          # путь заглушек
make -C src/vtm WITH_METAL=0 test            # без Metal, без CUDA
make -C src/vtm WITH_METAL=1 test            # macOS: Metal + заглушки CUDA
python3 -m unittest discover -s tests -q     # Python-набор
```

Проверяется: `vtm_cuda_compiled()==0`, `vtm_cuda_available()==0`,
`vtm_backend_by_name("cuda")` — NULL или CPU-откат, все операции — 1/-1,
`VTM_BACKEND=cuda` печатает «собрано без CUDA (нужен nvcc)» и не падает.

С CUDA (на железе):

```sh
make -C src/vtm WITH_CUDA=1
VTM_CUDA_STATS=1 ./src/vtm/bench_backend --check
VTM_BACKEND=cuda ./src/vtm/vtm run runs/q4/3b-q4k.vtm --text "..." --max-new 16
```

Когда появятся ядра, к проверкам добавятся:

* `bench_backend --check` — GPU-батч против CPU на длинах пачки 8/16/32/64;
* паритет argmax и `max|Δlogits|` на 3 промптах (порог 1e-2; f32-путь — 1e-5);
* декод ≥ CPU (метрика задачи — 27B dense на GPU быстрее 5–7 ток/с);
* `VTM_CUDA_STATS=1` — calls/failures/gemm_calls/wait_ns, чтобы не спутать
  «CUDA выбрана» с «CUDA считала»;
* откат `VTM_CUDA_OFF`/`VTM_CUDA_GEMM_F16=0` (имена появятся с ядрами)
  возвращает CPU/f32-числа.

## Риски и что нельзя проверить без железа

1. **`backend_cuda.cu` не компилировался nvcc** (на машине исполнителя его
   нет). Синтаксис C++/CUDA и вызовы `cudaGetDeviceCount/cudaGetLastError`
   написаны по документации, но проверены только зеркальные заглушки в
   `backend_scalar.c`. Первый запуск на NVIDIA-машине — `make WITH_CUDA=1`.
2. **Линковка device-кода.** Каркас — host-only, `ar` работает. С первыми
   `__global__` может понадобиться `-rdc=true` + `nvcc -dlink`; это
   отработано не будет до появления ядер.
3. **Архитектура.** Без `-gencode`/`-arch` nvcc соберёт под старую
   compute capability; для RTX 50xx (Blackwell) нужен свежий Toolkit.
   Неверный arch даёт «no kernel image is available for execution».
4. **Пропускная способность.** Копия весов в VRAM и PCIe-обмен активациями
   могут съесть выигрыш на мелких матрицах; `vtm_cuda_min_mac()` и замер
   `wait_ns` — обязательные инструменты, а не украшение.
5. **Память 27B.** 24 ГБ может не хватить на веса + KV при длинном контексте;
   частичный offload в каркасе не заложен (только точка расширения).
6. **Точность.** int8/f16-пути на GPU дают другой порядок суммирования;
   контракт — argmax + Δ≤1e-2. Для задач, где нужен 1e-5, останется
   f32-путь/CPU (`VTM_Q4K_STRICT`, `*_GEMM_F16=0`).
7. **Драйвер/мульти-GPU.** Выбор устройства, MIG, ноутбучный dGPU (Optimus),
   отключение GPU на ходу — не обработаны; в каркасе `cudaGetDeviceCount()`
   только отвечает «есть/нет».
8. **CUDA Graph и потоки.** Захват графа требует, чтобы все операции были
   stream-captured и не делали host-синхронизаций; это отдельная отладка на
   железе.
9. **Windows** ВТМ не поддерживает — CUDA-путь на Windows не планируется,
   пока не портированы mmap/pthread/таймеры (см. `vtm.h`).
10. **`interp.c` пока не зовёт CUDA.** Даже с готовыми ядрами `VTM_BACKEND=cuda`
    без шага 6 останется CPU-путём. Это осознанно: каркас не трогает горячий
    цикл, который нельзя прогнать на железе.
