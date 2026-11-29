---
task_id: "0240"
type: feature
title: Приложение исполняет действия — музыка и записи сказок на устройстве
created_at: 2026-11-29T03:10:00Z
author: yuri
assignee: agent:app-actions
status: in_progress
scope: {docs: true, code: true, data: false}
---

# Ева играет звук на моём Mac, а не на сервере

ADR 0024, вторая половина: приложение исполняет то, что решил сервер.

## Требования
1. **Разбор события `action`** в `ChatClient`: `kind`, `value`, `url`, `rate`,
   `id`; проброс в `ActionExecutor`.
2. **Исполнение**:
   - `music.play` → AppleScript Music.app (как `plugins/music/plugin.py`):
     плейлист → трек по имени → исполнитель; короткий ответ в UI;
   - `music.pause/next/prev/stop/volume` → соответствующие команды;
   - `audio.play` → `AVPlayer`/`AVAudioPlayer` по абсолютному URL
     (`http://сервер/media/...`) с rate (0.9 = медленнее);
   - `audio.stop` → остановить; `audio.volume` → системный звук.
3. **Отчёт**: после каждого действия — `POST /api/action/result {id, ok,
   detail}`; при ошибке понятный текст в журнал и в UI (не молчать).
4. **Состояние**: пока играет музыка/запись — `POST /api/audio/state`
   `{"playing":["music"]}` при старте и `[]` при остановке; микрофон
   заглушается существующим механизмом (0236).
5. **Отказы**: нет Music.app / нет TCC / битый URL — `ok:false` с текстом
   «macOS не разрешила автоматизацию…» / «файл не открылся».
6. **Идемпотентность**: повторный `id` игнорируется.
7. **Самотесты**: `--selftest-actions` — разбор событий, идемпотентность,
   отказ TCC (мок), отчёт результата (мок URLSession), «стоп» останавливает
   и запись, и музыку.

## Критерии приёмки
- [x] `action` из SSE исполняется: музыка играет, запись сказки играет
- [x] результат уходит на сервер, статус виден в журнале
- [x] ошибки честные, без падений
- [x] «Стоп, Ева» останавливает устройство
- [x] сборка и самотесты зелёные

## Отчёт исполнителя

Сделано 2026-11-29.

* **Разбор.** `ChatClient` понимает SSE `action` → `.action(ActionCommand)`
  (`id`, `kind`, `value`, `url`, `rate`, `side`); событие второй колонки и
  действие без `id` отбрасываются. `ActionCommand.parse` принимает `value`
  строкой и числом, `rate` по умолчанию 1.
* **Исполнение.** Новый `ActionExecutor`:
  - `music.play` — AppleScript Music.app: плейлист → трек → исполнитель
    (тот же сценарий, что `plugins/music/plugin.py`), `pause/next/prev/stop`;
  - `music.volume` / `audio.volume` — системная громкость
    `osascript set volume output volume N`, `up`/`down`/число;
  - `audio.play` — `AVAudioPlayer` с `enableRate` и `rate` 0,5…2,0
    (0,9 — медленнее без изменения тона); URL абсолютный `http(s)` или путь
    от сервера, `file://` и прочие схемы отвергаются;
  - `audio.stop`; неизвестный `kind` — `ok:false` «неизвестное действие».
  Действия из одной пачки идут строго по очереди, чтобы `pause` не обогнал
  `play`; «Стоп» выбрасывает ещё не начатые.
* **Отчёт.** `POST /api/action/result {"id","ok","detail"}`, таймаут 3 с;
  ошибка отчёта только в журнале и не ломает UI. В журнале
  `действие a-1: ok — …` / `ошибка — …`, короткий итог в статусе окна.
* **Состояние.** `POST /api/audio/state {"playing":["music"],"by":"device"}`
  при старте, `["audio"]` для записи, `["music","audio"]` при обоих, `[]`
  при остановке. Микрофон глушит прежний опрос `/api/audio/active` (0236).
* **Идемпотентность.** Окно последних 64 `id` в пределах ответа; новый ответ
  начинает окно заново (сервер нумерует `a-1` заново).
* **«Стоп, Ева».** `AnswerController.stop()` зовёт `actions.stop()`: запись
  останавливается сразу, Music.app — pause/stop, озвучка — как раньше.
* **TCC.** `-1743`/`-10004` распознаются как отказ автоматизации; `detail` —
  «macOS не разрешила управлять Music.app…» с путём в Системные настройки,
  как в плагине. Отдельно различаются таймаут, «объект не найден» и нет
  osascript.
* **Самотест.** `--selftest-actions`: разбор всех видов, id-число, side=1,
  битый JSON, идемпотентность и её окно на ответ, TCC-мок, отчёт (мок
  URLSession, тело и таймаут), `/api/audio/state`, очередность, стоп обоих
  плееров, неизвестный `kind`, битый URL и настоящий отказ `AVAudioPlayer`
  на мёртвом URL.
* **Проверено.** `bash tools/build_eva_app.sh` — 0 ошибок и предупреждений
  Swift 6, 1,1 МБ. `--selftest-actions`, `--selftest-text`, `--selftest-wake`,
  `--selftest-followup`, `--selftest-stop`, `--selftest-images`,
  `--selftest-pauses`, `--selftest-compact` — зелёные. Контракт 0239 проверен
  на локальном сервере: `POST /api/action/result` → `GET /api/action/a-1`,
  `POST /api/audio/state` → `GET /api/audio/active` (`source: device`);
  `python3 -m unittest tests.test_action_protocol` — 23 OK.

Живой Music.app/TCC не запускался специально: это показало бы системный
диалог и включило звук. Синтаксис AppleScript проверен `osacompile`, отказ
TCC — моком и классификатором, запись — настоящим `AVAudioPlayer` на
недоступном URL и моками.

