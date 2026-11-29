---
task_id: "0244"
type: feature
title: CUDA-бэкенд ВТМ, каркас — чтобы ПК с NVIDIA запускал наш рантайм
created_at: 2026-11-29T04:15:00Z
author: yuri
assignee: agent:cuda-skeleton
status: in_progress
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
- [ ] `backend_cuda.cu` с полной поверхностью и заглушками
- [ ] `make WITH_CUDA=auto` собирается без CUDA (macOS/Linux), с nvcc — путь
      компиляции описан (проверить нельзя, пока нет железа — отметить)
- [ ] `VTM_BACKEND=cuda` без CUDA: понятная ошибка
- [ ] `docs/cuda.md` с картой ядер и порядком работ
- [ ] тесты и полный набор зелёные

## Отчёт исполнителя

_Заполняется по завершении._
