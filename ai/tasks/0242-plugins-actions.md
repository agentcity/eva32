---
task_id: "0242"
type: feature
title: Плагины возвращают действия — режим EVA_DEVICE_AUDIO=1
created_at: 2026-11-29T03:35:00Z
author: yuri
assignee: agent:plugins-actions
status: in_progress
scope: {docs: true, code: true, data: false}
---

# Последний шаг к облачному серверу

ADR 0024. Сервер умеет `action` (0239), приложение умеет их исполнять (0240),
но плагины **по-прежнему играют звук сами**. В режиме `EVA_DEVICE_AUDIO=1`
это даёт тишину: сервер ждёт `actions`, а плагин зовёт `afplay` на сервере.

## Требования
1. **Хелпер режима**: `device_audio()` — читает `EVA_DEVICE_AUDIO` на каждый
   вызов (0/пусто — сервер исполняет сам, 1 — отдаём действия).
2. **`plugins/music`** в режиме 1: вместо `osascript`/`afplay` возвращать
   `{"text": "Включаю Кино.", "actions": [{"kind": "music.play", "value": "Кино"}]}`
   (и так для pause/resume/next/prev/stop/volume/радио → `audio.play` с url
   станции). В режиме 0 — прежнее поведение без изменений (все тесты 0219
   должны остаться зелёными).
3. **`plugins/fairy-tales`** в режиме 1: «включи запись сказки» →
   `{"text": "Включаю запись «Теремок».", "silent": true, "actions": [{"kind":
   "audio.play", "url": "/media/fairy-tales/audio/teremok.mp3", "rate": 0.9}]}`;
   «выключи» → `{"text": "Выключила запись.", "silent": true, "actions":
   [{"kind": "audio.stop"}]}`; темп/громкость → `audio.volume`/`rate` в action.
   Текст сказки и картинки — как раньше (это контент, он остаётся на сервере).
4. **Абсолютный URL**: сервер (`tools/chat_server.py`) при отправке `action`
   с относительным `url` делает его абсолютным от запроса (`Host`) — иначе
   приложение не сможет скачать файл. Тест: относительный `/media/x` →
   `http://127.0.0.1:порт/media/x`; абсолютный http(s) не меняется.
5. **Состояние**: в режиме 1 плагины не считают себя играющими — источник
   правды приложение (`/api/audio/state`). `audio_playing()` в режиме 1
   возвращает False.
6. **`/api/audio/stop`**: в режиме 1 ничего не делает (устройство гасит себя),
   но отвечает 200 и `{"stopped":[]}` — приложение не должно ломаться.
7. **Тесты**: режимы 0/1 для музыки (play/search/pause/volume/radio) и сказок
   (запись/стоп/темп), абсолютный URL, «в режиме 1 плагин не зовёт afplay»,
   полный набор зелёный.
8. **Живая проверка**: сервер с `EVA_DEVICE_AUDIO=1`, «включи запись
   сказки» → в SSE есть `action audio.play` с абсолютным url, `afplay` на
   сервере НЕ запущен; «включи музыку» → `action music.play`, osascript не
   вызывался. Повторить с `=0`: сервер играет сам, как раньше.

## Критерии приёмки
- [x] режим 1: музыка и записи — действиями, сервер звук не трогает
- [x] режим 0: поведение и все прежние тесты не изменились
- [x] URL в action абсолютный
- [x] полный набор зелёный, живая проверка обоих режимов

## Отчёт исполнителя

Сделано 2026-11-29.

### Режимы

`device_audio()` — в каждом плагине (`plugins/music/plugin.py`,
`plugins/fairy-tales/plugin.py`), читает `EVA_DEVICE_AUDIO` на каждый вызов
(`1/true/yes/on`). В режиме 1 плагины **не зовут** `osascript`, `afplay`,
`afconvert` и не читают/не меняют системный звук: только возвращают
`{"text", "actions"}`, которые сервер 0239 превращает в SSE-события. В режиме
0 — прежний код без изменений.

### music (режим 1)

| Фраза | Ответ | Действие |
|---|---|---|
| «включи музыку» | «Включаю музыку.» | `music.play` |
| «включи Кино» | «Включаю Кино.» | `music.play`, `value: "Кино"` |
| «пауза» / «продолжи» | «Пауза.» / «Продолжаю.» | `music.pause` / `music.play` |
| «следующая» / «предыдущая» | «Следующая.» / «Предыдущая.» | `music.next` / `music.prev` |
| «выключи музыку» | «Выключила музыку.» | `music.stop` |
| «громче» / «тише» | «Сделала громче.» / «Сделала тише.» | `music.volume`, `up`/`down` |
| «заглуши» / «включи звук» | «Звук выключен.» / «Звук включён.» | `music.volume`, `0`/`50` |
| «включи радио дфм» | «Включаю радио DFM.» | `audio.play` с URL станции |
| «что играет» | «Не знаю, что играет — управление на устройстве.» | без действия |

`audio_active()` в режиме 1 возвращает `False` (источник правды —
устройство). Громкость `unmute` отдаёт 50, как прежний AppleScript: прежнее
значение сервер не знает.

### fairy-tales (режим 1)

- «включи запись сказки про теремок» →
  `{"text":"Включаю запись «Теремок».","silent":true,"actions":[{"kind":"audio.play","url":"/media/fairy-tales/audio/teremok.mp3","rate":0.9}]}`.
- «выключи» → `{"text":"Выключила запись.","silent":true,"actions":[{"kind":"audio.stop"}]}`;
  вторая колонка получает тот же текст без второго действия.
- темп: без игры запоминается `rate` следующей записи; во время игры —
  `audio.stop` + новый `audio.play` с новым `rate` (0.75…1.15).
- громкость → `audio.volume` (`up`/`down`/число/0).
- текст сказки и картинки не менялись; `audio_active()` → `False`.

### Сервер

- Относительный `action.url` разворачивается от `Host` запроса:
  `/media/fairy-tales/audio/teremok.mp3` → `http://127.0.0.1:<порт>/media/...`
  (учитывается `X-Forwarded-Proto`); абсолютный `http(s)` не меняется.
  `base_url` прокинут `do_POST` → `_stream_sides` → `_run_side` →
  `_action_events`.
- `/api/audio/stop` в режиме 1: `200 {"stopped":[]}`, плагины не зовутся.
  В режиме 0 — прежний обход плагинов с «выключи».

### Тесты

- `tests/test_music_control.py`: `device_audio()` читает env каждый раз;
  режим 1 — play/search/pause/resume/next/prev/stop/volume/mute/radio/now,
  `osascript` и `afplay` не зовутся; режим 0 по-прежнему зовёт `osascript`.
- `tests/test_tale_audio.py`: режим 1 — запись с относительным URL и rate,
  стоп, темп (в игре и без), громкость, `audio_active() == False`, текст и
  картинки без изменений; `Popen`/`run`/громкость не зовутся; режим 0
  запускает `afplay`.
- `tests/test_action_protocol.py`: относительный URL от `Host` (в т.ч.
  подменённый `Host: eva.example:9000`), абсолютный URL не меняется,
  `/api/audio/stop` в режимах 1 и 0.
- `python3 -m unittest discover -s tests -q` — **3024 теста, OK (74 skip)**.
- `tools/check_docs_dates.py`, `tools/check_commands_doc.py` — OK.

### Живая проверка

Сервер `tools/chat_server.py --port 8797` с `EVA_DEVICE_AUDIO=1`:

- «включи запись сказки про теремок» → SSE
  `{"type":"action","kind":"audio.play","url":"http://127.0.0.1:8797/media/fairy-tales/audio/teremok.mp3","rate":0.9}`,
  затем delta «Включаю запись «Теремок».»; `pgrep afplay` пуст.
- «включи музыку» → `{"kind":"music.play"}`; `pgrep osascript` и `pgrep
  afplay` пусты.
- `POST /api/audio/stop` → `200 {"stopped":[]}`; `/api/audio/active` →
  `active:false, source:server`.

Затем `EVA_DEVICE_AUDIO=0` (порт 8798): «включи запись сказки про теремок» →
только `delta`/`done`, события `action` нет, `afplay` на сервере запущен
(процесс найден и погашен после проверки) — прежнее поведение.

### Границы

Тронуты только `plugins/music/plugin.py`, `plugins/fairy-tales/plugin.py`,
`tools/chat_server.py` (URL и stop), три теста, `docs/plugins.md`,
`docs/commands.md`. `apps/eva/*`, `eva/*`, `src/vtm/*` не менялись; pip, сеть
(кроме localhost) и git-коммиты не использовались.

