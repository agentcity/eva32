---
task_id: "0243"
type: feature
title: Импорт гибридной модели (gated delta) — Qwen3.5-4B на Mac
created_at: 2026-11-29T04:00:00Z
author: yuri
assignee: agent:hybrid-import
status: in_progress
scope: {docs: true, code: true, data: true}
---

# Проверить гибрид на маленькой модели, прежде чем браться за 27B

## Зачем
Qwen3.8-27B (и вся линейка 3.5/3.8) — гибрид: 3 слоя из 4 считают
**gated delta** (линейное внимание), каждый 4-й — обычное. В ВТМ операции уже
есть (`CONV4` 0x12, `GDELTA` 0x13, состояние `STATE`), но **импорта гибрида
нет**. На 16 ГиБ Mac 27B (15,4 ГиБ) не влезет — сначала проверяем путь на
**Qwen3.5-4B** (2,6 ГиБ Q4_K_M): та же архитектура, быстрая итерация.

## Требования
1. Скачать `unsloth/Qwen3.5-4B-GGUF` → `Qwen3.5-4B-Q4_K_M.gguf` (2,6 ГиБ) в /tmp.
2. `tools/gguf_import.py`: поддержать гибрид:
   - `layer_types` / `full_attention_interval`: расписание слоёв;
   - `linear_conv_kernel_dim=4` → `CONV4`;
   - gated delta банк: `A_log`, `dt_bias`, `beta`, `norm_w` → 6 тензоров
     состояния (как в docs/vtm.md), `v`/`z` проекции;
   - `head_dim`, `num_key_value_heads`, `linear_key_head_dim`;
   - пропускать vision-часть (VL), брать `language_model_only`;
   - токенизатор модели (vocab 248320).
3. Собрать `runs/q4/qwen35-4b-q4k.vtm`, прогнать `vtm run` на коротком промпте:
   ответ осмысленный, без мусора.
4. **Паритет**: Python-эталон (`eva/skills`? нет — `tools/parity_real.py` /
   `vtm_ref`) против C на 8 токенах: Δ ≤ 1e-4; либо объяснить, почему эталон
   для гибрида ещё не готов, и сделать минимальный эталон шага GDELTA.
5. Замер: ток/с (Metal и simd), RSS, TTFT; для сравнения — 3B/4B dense.
6. Живой сервер: `runs/q4/qwen35-4b-q4k.vtm` в `/api/chat` — ответ по-русски,
   `<think>` не течёт (шаблон Qwen3.5), сказки/факты не ломаются.

## Критерии приёмки
- [ ] гибрид импортируется и считает осмысленно
- [ ] паритет с эталоном (или готовый минимальный эталон GDELTA)
- [ ] замер ток/с на Mac (Metal и CPU)
- [ ] `/api/chat` отвечает связно
- [ ] тесты и полный набор зелёные

## Отчёт исполнителя

_Заполняется по завершении._
