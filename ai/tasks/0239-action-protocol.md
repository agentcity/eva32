---
task_id: "0239"
type: feature
title: Протокол действий — сервер отдаёт `action`, устройство исполняет
created_at: 2026-11-29T03:10:00Z
author: yuri
assignee: agent:action-protocol
status: in_progress
scope: {docs: true, code: true, data: false}
---

# Сервер больше не играет звук сам

ADR 0024: мозг в облаке, звук на устройстве. Первый шаг — **контракт**.

## Требования
1. **Событие `action` в SSE**: `{"type":"action","side":N,"kind":"…","value":…,
   "url":…,"rate":…,"id":"a-1"}`. Виды: `music.play`, `music.pause`,
   `music.next`, `music.prev`, `music.stop`, `music.volume`, `audio.play`,
   `audio.stop`, `audio.volume`.
2. **Результат от устройства**: `POST /api/action/result` с
   `{"id","ok","detail"}`; сервер помнит результат для `GET /api/action/<id>`
   (последние 64) и пишет в лог.
3. **Идемпотентность**: повторный `action` с тем же `id` не исполняется
   дважды (приложение проверяет, но и сервер не должен слать дубль в одном
   ответе).
4. **Режимы**: `EVA_DEVICE_AUDIO=0` (по умолчанию) — сервер исполняет сам, как
   сейчас, `action` не шлёт. `EVA_DEVICE_AUDIO=1` — плагины возвращают
   `action`, сервер отдаёт их приложению.
5. **Состояние**: `POST /api/audio/state {"playing":[...]}` — приложение
   сообщает, что играет; `GET /api/audio/active` учитывает и его.
6. **Плагины (каркас)**: если плагин вернул `{"actions":[...]}` вместо строки,
   сервер превращает их в SSE-события и отвечает коротким текстом (или
   `silent`), не выполняя сам.
7. **Тесты**: конвертация ответа плагина в события, режимы 0/1, результат и
   идемпотентность, `/api/audio/state`, неизвестный `kind` не ломает чат;
   полный набор зелёный.
8. `docs/plugins.md` — контракт `actions`, `docs/voice-app.md` — что делает
   приложение.

## Критерии приёмки
- [ ] `EVA_DEVICE_AUDIO=1`: сказка/музыка приходят как `action`, сервер звук
      не трогает
- [ ] `EVA_DEVICE_AUDIO=0`: поведение не изменилось (звук на сервере)
- [ ] `/api/action/result` и `/api/audio/state` работают
- [ ] тесты и полный набор зелёные

## Отчёт исполнителя

**Сделано (серверная часть; приложение — 0240).**

### Контракт

- Ответ плагина: `{"actions": [...], "text": "...", "silent": true}`. Действие —
  `{"kind", "value"?, "url"?, "rate"?, "id"?}`; `kind` из списка
  `music.play/pause/next/prev/stop/volume`, `audio.play/stop/volume`.
  Ответ только с `actions` (без `text`) — полноценный ответ: модель не
  вызывается, `delta` нет, `done.answer == ""`.
- Сервер (`_coerce_plugin_reply` → `_action_events`) в режиме
  `EVA_DEVICE_AUDIO=1` превращает действия в SSE-события
  `{"type":"action","side":N,"kind","value","url","rate","id"}` — в порядке
  ответа и до текста. Отсутствующие поля не шлются (не `null`).
- `id`: `a-1`, `a-2`… — счётчик на сторону; свой `id` плагина уважается,
  повтор с тем же `id` в одном ответе не отправляется.
- Незнакомый `kind` отдаётся как есть (приложение ответит `ok:false`, чат не
  падает); битые действия и кривые `value`/`rate` пропускаются с логом.
- Сервер действия не исполняет: ни `afplay`, ни `osascript`.

### Режимы

`EVA_DEVICE_AUDIO` читается на каждый ответ: `0`/пусто (по умолчанию) —
поведение прежнее, звук играют плагины, событий `action` нет; `1` — сервер
отдаёт действия устройству. Плагин сам читает ту же переменную и в режиме 0
играет, как раньше (иначе сервер просто проигнорирует `actions`).

### API

- `POST /api/action/result {"id","ok","detail"}` → 200, запись в память
  (последние 64, повтор обновляет), лог «действие <id>: <ok> <detail>».
- `GET /api/action/<id>` → запись или 404 `action_not_found`.
- `POST /api/audio/state {"playing":[...]}` → 200; `GET /api/audio/active`
  объединяет с `plugins.audio_playing()`, отдаёт `active`, `plugins`
  (объединённый список — совместимо со старым приложением), `device`,
  `source: "device"|"server"`.

### Тесты и документы

- `tests/test_action_protocol.py` — 23 теста: конвертация и порядок/`id`,
  режимы 0/1, ответ только с actions, дубли `id`, неизвестный `kind`, битые
  действия, result/404/лимит 64/лог, audio/state и объединение, `source`,
  `run_answer` с actions (и починенное затенение вопроса ответом).
- Полный набор: `python3 -m unittest discover -s tests -q` — 2998 тестов,
  OK (74 skip).
- `docs/plugins.md` — контракт `actions` для плагинов; `docs/voice-app.md` —
  что делает приложение; `docs/commands.md` — «стоп» в двух режимах.
  `tools/check_docs_dates.py` и `tools/check_commands_doc.py` зелёные.

### Границы

`plugins/*`, `apps/eva/*`, `src/vtm/*`, `eva/skills/*` не менялись (правки
`apps/eva/*` в рабочем дереве — параллельная задача 0240).

