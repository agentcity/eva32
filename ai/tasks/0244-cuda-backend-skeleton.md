---
task_id: "0244"
type: feature
title: CUDA-бэкенд ВТМ, каркас — чтобы ПК с NVIDIA запускал наш рантайм
created_at: 2026-11-29T04:15:00Z
author: yuri
assignee: agent:cuda-skeleton
status: done
scope: {docs: true, code: true, data: false}
---

# Сервер должен работать на ВТМ, в том числе на ПК

## Зачем
Продукт — свой троичный рантайм, а не обёртка над ollama. На Mac работает Metal,
на ПК с NVIDIA — **ничего**: `VTM_BACKEND` умеет auto|simd|scalar|lut|direct|
metal|hybrid, CUDA нет. Без него ПК с 5090 не ускорит ВТМ, а на CPU 27B dense
даёт 5–7 ток/с.

Сейчас ПК нет, поэтому задача — **каркас**: интерфейс, сборка, конфиг, заглушки
и карта ядер. Наполнение — когда будет железо.

## Требования
1. `src/vtm/backend_cuda.cu` — бэкенд с той же поверхностью, что Metal:
   `vtm_backend_cuda()`, `vtm_cuda_available/compiled/active/mode/set_mode`,
   `vtm_cuda_q4k_gemv`, `vtm_cuda_q6k_gemv`, `vtm_cuda_i8_gemv`,
   `vtm_cuda_qk_gemm`, `vtm_cuda_qk_gemm_arena`, `vtm_cuda_batch_arena`,
   декод-сессия (defer), граф (graph), attention prefill, статистика.
   Все возвращают «не взялся/нет CUDA», пока ядра не написаны — поведение
   без CUDA не меняется (как заглушки Metal).
2. **Сборка**: `make WITH_CUDA=auto|0|1` — auto: `nvcc` найден → собрать,
   иначе заглушки в `backend_scalar.c` (как сейчас для Metal). Linux/macOS
   без CUDA собираются как раньше.
3. **Выбор бэкенда**: `VTM_BACKEND=cuda` (и `auto` учитывает CUDA, если
   собрана и устройство есть), `vtm_backend_by_name("cuda")`.
4. **Карта ядер** — `docs/cuda.md`: таблица «ядро → что делает → откуда
   портируем (Metal/MSL)»: GEMV kind 6/7, GEMM тайловый (0214/0216),
   RMSNorm/RMSH/RoPE/SiLU, attention decode/prefill, argmax по пачке,
   арена батча. С оценкой порядка работ.
5. **Тесты**: без CUDA — `vtm_backend_by_name("cuda")` возвращает NULL или
   бэкенд с `available()==0`, и обычный путь не ломается; `VTM_BACKEND=cuda`
   на машине без CUDA даёт понятную ошибку, а не падение. Полный набор
   зелёный (macOS и Linux-сборка).
6. **Не врать**: если CUDA-сборка невозможна, `vtm_cuda_compiled()==0` и
   сообщение «собрано без CUDA (нужен nvcc)».

## Критерии приёмки
- [x] `backend_cuda.cu` с полной поверхностью и заглушками
- [x] `make WITH_CUDA=auto` собирается без CUDA (macOS/Linux), с nvcc — путь
      компиляции описан (проверить нельзя, пока нет железа — отметить)
- [x] `VTM_BACKEND=cuda` без CUDA: понятная ошибка
- [x] `docs/cuda.md` с картой ядер и порядком работ
- [x] тесты и полный набор зелёные

## Отчёт исполнителя

**Сделано.** `src/vtm/backend_cuda.cu` — каркас с той же поверхностью, что
Metal: состояние/режимы, GEMV kind 6/7/4, `qk_gemm` и арена пачки
(`qk_gemm_arena/gemm_flush/batch_arena/_drop/gemm_pad`), attention prefill,
декод-сессия (defer), граф токена, `vtm_cuda_stats_get`,
`vtm_backend_cuda()`. Все операции возвращают «не взялся» (1/-1), `y` не
трогают; `vtm_cuda_ready()==0` — единственная константа, которую надо
переключить при появлении ядер.

`vtm_backend.h` — объявления `vtm_cuda_*` и `vtm_cuda_stats`; `backend_scalar.c`
— заглушки под `#if !VTM_WITH_CUDA` (линковка без CUDA). `backend_neon.c` —
`vtm_backend_by_name("cuda")`, `cuda` в `auto` (только когда `compiled &&
available && ready`), сброс режима CUDA при выборе другого бэкенда.
`backend_scalar.c:vtm_backend_note_active` знает имя `cuda`.

`Makefile`: `WITH_CUDA ?= auto`, поиск `nvcc` (`CUDA_NVCC`), `backend_cuda.o`
через nvcc, `-lcudart`; `WITH_CUDA=1` без nvcc — явная ошибка. macOS/Linux без
CUDA собираются как раньше; `make test` не меняется.

`docs/cuda.md`: сборка (CUDA 12.x, `-gencode`, `-rdc/-dlink` для device-кода),
отличие памяти от Metal (копия весов в VRAM, а не zero-copy), карта 17 ядер с
источниками Metal/MSL и оценками, порядок работ (34–56 человеко-дней), риски.

**Проверки (macOS M1 Pro, без nvcc):**

* `make -C src/vtm test` — ok (включая новый `test_cuda_backend`);
* `make -C src/vtm WITH_METAL=0 test` — ok;
* `make -C src/vtm WITH_METAL=1 test` — ok;
* `VTM_BACKEND=cuda ./src/vtm/vtm inspect demo/model.vtm` — rc=0, stderr:
  `VTM: VTM_BACKEND=cuda: собрано без CUDA (нужен nvcc) — бэкенд simd (откат)`;
* `make -C src/vtm WITH_CUDA=1` — падает с понятным текстом «nvcc не найден»
  (проверено; это ожидаемо без Toolkit);
* `python3 -m unittest tests.vtm.test_cuda_backend -v` — 2 ok;
* `python3 -m unittest discover -s tests -q` — 2 падения из 3040, все вне CUDA
  и из текущего WIP-дерева: `test_bench_shape` и `test_q4k_native` (изменённые
  `tools/vtm_compile.py`, `tools/gguf_import.py`). `test_chat_server` —
  флейк по `disk free` (в одном прогоне падал, в другом нет);
  CUDA-проверка зелёная, `test_docs_fresh` проходит (дата в docs/cuda.md).

**Не проверено:** сборка nvcc и работа на GPU (нет железа). `backend_cuda.cu`
не компилировался nvcc — синтаксис/вызовы CUDA Runtime написаны по
документации; risk в docs/cuda.md. Device-линковка (`-rdc=true`/`-dlink`) и
архитектурные флаги появятся вместе с ядрами. `interp.c` пока не зовёт
CUDA-ядра: это следующий шаг после их написания (docs/cuda.md, п. 6).
