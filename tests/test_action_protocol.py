"""Протокол действий (ADR 0024, задача 0239): сервер отдаёт ``action``.

Проверяем границу «сервер решил — устройство исполнило»:

* ответ плагина ``{"actions": [...], "text": ..., "silent": ...}`` сервер
  превращает в SSE-события ``action`` (порядок, ``id``, поля);
* режим ``EVA_DEVICE_AUDIO=1`` шлёт действия, режим ``0`` (по умолчанию) —
  нет: плагин играет сам, как до ADR 0024;
* устройство отчитывается ``POST /api/action/result``, результат доступен в
  ``GET /api/action/<id>`` (последние 64 записи);
* ``POST /api/audio/state`` сообщает «что играет», а ``GET /api/audio/active``
  объединяет это с состоянием плагинов;
* битое действие и незнакомый ``kind`` не ломают чат.

Сеть не нужна: сервер поднимается на свободном порту loopback, бэкенды —
заглушки, плагин — минимальный двойник ``PluginRegistry``.
"""

from __future__ import annotations

import http.client
import json
import os
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools import chat_server  # noqa: E402

HOST = "127.0.0.1"

REGISTRY = (
    chat_server.BackendSpec(
        id="vtm",
        label="ВТМ",
        kind="vtm",
        models=(chat_server.ModelSpec(id="mock-vtm", label="Мок ВТМ"),),
    ),
    chat_server.BackendSpec(
        id="ollama",
        label="Ollama",
        kind="ollama",
        models=(chat_server.ModelSpec(id="mock-qwen", label="Мок Qwen"),),
    ),
)


class MockAdapter:
    """Заглушка бэкенда: сервер не должен её звать, если ответил плагин."""

    def __init__(self, pieces=("Ответ модели",)) -> None:
        self.pieces = list(pieces)
        self.calls = 0

    def stream(self, messages, *, max_tokens):
        self.calls += 1
        for text in self.pieces:
            yield chat_server.StreamPiece(text=text)
        yield chat_server.StreamPiece(
            done=True,
            usage={"prompt_tokens": 1, "completion_tokens": len(self.pieces)},
            finish_reason="stop",
        )


class IdentityFilter:
    def feed(self, text):
        return text

    def flush(self):
        return ""

    def __bool__(self):
        return False


class FakePlugins:
    """Минимум ``PluginRegistry``: ответ ``answer`` и ``audio_playing``."""

    def __init__(self, reply=None, *, playing=()) -> None:
        self.reply = reply
        self.playing = list(playing)
        self.questions: list[str] = []

    def answers(self):
        def run(_ctx, question):
            self.questions.append(question)
            return self.reply

        return [
            SimpleNamespace(
                plugin_id="fairy-tales",
                run=run,
                ctx=None,
            )
        ]

    def stream_filter(self, *, scope="chat"):
        return IdentityFilter()

    def filter_text(self, text, *, scope="chat"):
        return text

    def audio_playing(self):
        return list(self.playing)


def parse_sse(raw: bytes) -> tuple[list[dict], bool]:
    events: list[dict] = []
    done = False
    for block in raw.decode("utf-8").split("\n\n"):
        for line in block.splitlines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload:
                continue
            if payload == "[DONE]":
                done = True
                continue
            events.append(json.loads(payload))
    return events, done


class ActionServerCase(unittest.TestCase):
    """Сервер с одним отвечающим плагином; вторая колонка выключена."""

    reply = None
    playing: tuple[str, ...] = ()

    def setUp(self) -> None:
        self.adapter = MockAdapter()
        self.ollama = MockAdapter()
        self.plugins = FakePlugins(self.reply, playing=self.playing)
        self.server = chat_server.create_server(
            port=0,
            registry=REGISTRY,
            adapters={
                ("vtm", "mock-vtm"): self.adapter,
                ("ollama", "mock-qwen"): self.ollama,
            },
            system_prompt="",
            max_tokens=32,
            plugins=self.plugins,
            facts=False,
        )
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        self.thread.start()
        self.port = self.server.server_address[1]
        self.addCleanup(self._stop)

    def _stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5.0)

    def request(self, method, path, body=None, headers=None, timeout=10):
        conn = http.client.HTTPConnection(HOST, self.port, timeout=timeout)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            response = conn.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            conn.close()

    def post_json(self, path, payload):
        return self.request(
            "POST",
            path,
            body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

    def chat(self, question="Сказка") -> list[dict]:
        payload = {
            "question": question,
            "use_system": False,
            "sides": [
                {"backend": "vtm", "model": "mock-vtm"},
                {"backend": "none"},
            ],
        }
        status, headers, raw = self.post_json("/api/chat", payload)
        self.assertEqual(status, 200, raw.decode("utf-8", "replace"))
        self.assertIn("text/event-stream", headers.get("Content-Type", ""))
        events, done = parse_sse(raw)
        self.assertTrue(done, "поток не завершился [DONE]")
        return [event for event in events if event.get("side") == 0]

    @staticmethod
    def types(events: list[dict]) -> list[str]:
        return [str(event.get("type")) for event in events]

    def device_mode(self):
        return mock.patch.dict(
            os.environ, {"EVA_DEVICE_AUDIO": "1"}, clear=False
        )

    def server_mode(self):
        return mock.patch.dict(
            os.environ, {"EVA_DEVICE_AUDIO": "0"}, clear=False
        )


class TestPluginActionsToSse(ActionServerCase):
    """Контракт ``actions``: порядок, ``id``, поля события."""

    reply = {
        "text": "Включаю.",
        "actions": [
            {"kind": "music.play", "value": "Кино"},
            {
                "kind": "audio.play",
                "url": "/media/fairy-tales/audio/teremok.mp3",
                "rate": 0.9,
            },
            {"kind": "audio.stop"},
        ],
    }

    def test_device_mode_emits_actions_before_text(self) -> None:
        with self.device_mode():
            events = self.chat()
        self.assertEqual(
            self.types(events),
            ["start", "action", "action", "action", "delta", "done"],
        )
        actions = [event for event in events if event["type"] == "action"]
        self.assertEqual([a["side"] for a in actions], [0, 0, 0])
        self.assertEqual([a["id"] for a in actions], ["a-1", "a-2", "a-3"])
        self.assertEqual([a["kind"] for a in actions], [
            "music.play",
            "audio.play",
            "audio.stop",
        ])
        self.assertEqual(actions[0]["value"], "Кино")
        # Относительный URL плагина сервер разворачивает от Host запроса:
        # приложение должно скачать запись с того же сервера.
        self.assertEqual(
            actions[1]["url"],
            "http://{}:{}/media/fairy-tales/audio/teremok.mp3".format(
                HOST, self.port
            ),
        )
        self.assertEqual(actions[1]["rate"], 0.9)
        self.assertNotIn("value", actions[2], "лишние поля не шлём")
        self.assertNotIn("url", actions[2])
        # Текст идёт после действий и не потерян.
        deltas = "".join(
            event["text"] for event in events if event["type"] == "delta"
        )
        self.assertEqual(deltas, "Включаю.")
        done = [event for event in events if event["type"] == "done"][0]
        self.assertEqual(done["source"], "plugin")
        self.assertEqual(done["answer"], "Включаю.")
        # Модель не звали: ответил плагин.
        self.assertEqual(self.adapter.calls, 0)
        self.assertEqual(self.ollama.calls, 0)

    def test_absolute_url_is_not_changed(self) -> None:
        self.plugins.reply = {
            "text": "Включаю радио.",
            "actions": [
                {
                    "kind": "audio.play",
                    "url": "https://stream.example.com/live.mp3",
                }
            ],
        }
        with self.device_mode():
            events = self.chat()
        action = [event for event in events if event["type"] == "action"][0]
        self.assertEqual(
            action["url"], "https://stream.example.com/live.mp3"
        )

    def test_relative_url_uses_request_host(self) -> None:
        payload = {
            "question": "Сказка",
            "use_system": False,
            "sides": [
                {"backend": "vtm", "model": "mock-vtm"},
                {"backend": "none"},
            ],
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        with self.device_mode():
            status, _headers, raw = self.request(
                "POST",
                "/api/chat",
                body=body,
                headers={
                    "Content-Type": "application/json",
                    "Host": "eva.example:9000",
                },
            )
        self.assertEqual(status, 200, raw.decode("utf-8", "replace"))
        events, done = parse_sse(raw)
        self.assertTrue(done)
        action = [event for event in events if event["type"] == "action"][1]
        self.assertEqual(
            action["url"],
            "http://eva.example:9000/media/fairy-tales/audio/teremok.mp3",
        )

    def test_server_mode_keeps_old_behaviour(self) -> None:
        with self.server_mode():
            events = self.chat()
        self.assertEqual(self.types(events), ["start", "delta", "done"])
        self.assertFalse(
            [event for event in events if event["type"] == "action"]
        )
        self.assertEqual(
            "".join(
                event["text"] for event in events if event["type"] == "delta"
            ),
            "Включаю.",
        )
        self.assertEqual(self.adapter.calls, 0)

    def test_action_only_reply_is_an_answer(self) -> None:
        self.plugins.reply = {
            "actions": [{"kind": "audio.stop"}],
            "silent": True,
        }
        with self.device_mode():
            events = self.chat()
        self.assertEqual(self.types(events), ["start", "action", "done"])
        self.assertEqual(events[1]["kind"], "audio.stop")
        done = events[-1]
        self.assertEqual(done["answer"], "")
        self.assertTrue(done["silent"])
        self.assertEqual(
            self.adapter.calls, 0, "плагин ответил — модель не зовём"
        )

    def test_actions_only_in_server_mode_do_not_break_chat(self) -> None:
        self.plugins.reply = {"actions": [{"kind": "audio.stop"}]}
        with self.server_mode():
            events = self.chat()
        self.assertEqual(self.types(events), ["start", "done"])
        self.assertEqual(self.adapter.calls, 0)

    def test_duplicate_ids_are_not_sent_twice(self) -> None:
        self.plugins.reply = {
            "text": "Ок.",
            "actions": [
                {"kind": "music.play", "value": "Кино", "id": "a-7"},
                {"kind": "music.pause", "id": "a-7"},
                {"kind": "music.next"},
            ],
        }
        with self.device_mode():
            events = self.chat()
        actions = [event for event in events if event["type"] == "action"]
        self.assertEqual([a["id"] for a in actions], ["a-7", "a-1"])
        self.assertEqual([a["kind"] for a in actions], ["music.play", "music.next"])

    def test_unknown_kind_is_forwarded_and_chat_survives(self) -> None:
        self.plugins.reply = {
            "text": "Не знаю такого.",
            "actions": [{"kind": "music.explode", "value": "!"}],
        }
        with self.device_mode():
            events = self.chat()
        self.assertEqual(
            self.types(events),
            ["start", "action", "delta", "done"],
        )
        self.assertEqual(events[1]["kind"], "music.explode")
        self.assertEqual(events[-1]["answer"], "Не знаю такого.")

    def test_malformed_actions_are_dropped(self) -> None:
        self.plugins.reply = {
            "text": "Живой ответ.",
            "actions": [
                "не объект",
                {"kind": ""},
                {"kind": "music.play", "value": {"не": "скаляр"}},
                {"kind": "music.next", "rate": "быстро"},
                {"kind": "music.pause", "value": 50},
            ],
        }
        with self.device_mode():
            events = self.chat()
        actions = [event for event in events if event["type"] == "action"]
        self.assertEqual([a["kind"] for a in actions], ["music.play", "music.next", "music.pause"])
        self.assertNotIn("value", actions[0])
        self.assertNotIn("rate", actions[1])
        self.assertEqual(actions[2]["value"], 50)
        self.assertEqual(events[-1]["answer"], "Живой ответ.")


class TestDeviceAudioMode(unittest.TestCase):
    """Переменная режима: по умолчанию сервер играет сам."""

    def test_values(self) -> None:
        cases = {
            "1": True,
            "true": True,
            "YES": True,
            "on": True,
            "0": False,
            "": False,
            "off": False,
            "нет": False,
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                with mock.patch.dict(
                    os.environ, {"EVA_DEVICE_AUDIO": value}, clear=False
                ):
                    self.assertIs(
                        chat_server.device_audio_enabled(), expected
                    )

    def test_default_is_off(self) -> None:
        env = dict(os.environ)
        env.pop("EVA_DEVICE_AUDIO", None)
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertFalse(chat_server.device_audio_enabled())


class TestActionResult(ActionServerCase):
    """``POST /api/action/result`` и ``GET /api/action/<id>``."""

    def test_result_is_stored_and_logged(self) -> None:
        with self.assertLogs("chat_server", level="INFO") as logs:
            status, _, raw = self.post_json(
                "/api/action/result",
                {"id": "a-1", "ok": True, "detail": "играет «Кино»"},
            )
        self.assertEqual(status, 200, raw.decode("utf-8", "replace"))
        body = json.loads(raw)
        self.assertEqual(
            body,
            {"id": "a-1", "ok": True, "detail": "играет «Кино»"},
        )
        self.assertTrue(
            any("действие a-1: True" in line for line in logs.output),
            logs.output,
        )

        status, _, raw = self.request("GET", "/api/action/a-1")
        self.assertEqual(status, 200)
        self.assertEqual(
            json.loads(raw),
            {"id": "a-1", "ok": True, "detail": "играет «Кино»"},
        )

    def test_failure_result(self) -> None:
        status, _, raw = self.post_json(
            "/api/action/result",
            {"id": "a-2", "ok": False, "detail": "нет доступа к файлу"},
        )
        self.assertEqual(status, 200)
        body = json.loads(raw)
        self.assertFalse(body["ok"])
        status, _, raw = self.request("GET", "/api/action/a-2")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["detail"], "нет доступа к файлу")

    def test_repeat_updates_the_record(self) -> None:
        self.post_json(
            "/api/action/result", {"id": "a-3", "ok": False, "detail": "было"}
        )
        self.post_json(
            "/api/action/result", {"id": "a-3", "ok": True, "detail": "стало"}
        )
        _, _, raw = self.request("GET", "/api/action/a-3")
        self.assertEqual(
            json.loads(raw),
            {"id": "a-3", "ok": True, "detail": "стало"},
        )

    def test_unknown_id_is_404(self) -> None:
        status, _, raw = self.request("GET", "/api/action/a-99")
        self.assertEqual(status, 404)
        error = json.loads(raw)["error"]
        self.assertEqual(error["code"], "action_not_found")
        self.assertIn("a-99", error["message"])

    def test_bad_bodies_are_400(self) -> None:
        for payload in (
            [],
            {"ok": True},
            {"id": "", "ok": True},
            {"id": "a-1", "ok": "да"},
            {"id": "a-1", "ok": True, "detail": 5},
        ):
            with self.subTest(payload=payload):
                status, _, raw = self.post_json(
                    "/api/action/result", payload
                )
                self.assertEqual(status, 400, raw.decode("utf-8", "replace"))
                self.assertIn("error", json.loads(raw))

    def test_keeps_last_64_results(self) -> None:
        for index in range(1, 71):
            status, _, raw = self.post_json(
                "/api/action/result",
                {"id": "a-{}".format(index), "ok": True, "detail": ""},
            )
            self.assertEqual(status, 200, raw.decode("utf-8", "replace"))
        # 70 записей, лимит 64: первые шесть вытеснены.
        for index in range(1, 7):
            status, _, _ = self.request("GET", "/api/action/a-{}".format(index))
            self.assertEqual(
                status,
                404,
                "a-{} должна была вытесниться".format(index),
            )
        for index in (7, 64, 70):
            status, _, raw = self.request("GET", "/api/action/a-{}".format(index))
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(raw)["id"], "a-{}".format(index))


class TestAudioState(ActionServerCase):
    """``POST /api/audio/state`` и объединение с ``audio_playing``."""

    playing = ("music",)

    def test_device_state_merges_with_plugins(self) -> None:
        self.plugins.playing = ["music", "fairy-tales"]
        status, _, raw = self.post_json(
            "/api/audio/state", {"playing": ["music", "radio"]}
        )
        self.assertEqual(status, 200, raw.decode("utf-8", "replace"))
        self.assertEqual(
            json.loads(raw),
            {
                "playing": ["music", "radio"],
                "active": True,
                "source": "device",
            },
        )
        status, _, raw = self.request("GET", "/api/audio/active")
        self.assertEqual(status, 200)
        body = json.loads(raw)
        self.assertTrue(body["active"])
        self.assertEqual(body["source"], "device")
        self.assertEqual(body["device"], ["music", "radio"])
        # Устройство первым, плагины добавляют только новое.
        self.assertEqual(
            body["plugins"], ["music", "radio", "fairy-tales"]
        )

    def test_cleared_state_falls_back_to_server(self) -> None:
        self.post_json("/api/audio/state", {"playing": ["music"]})
        status, _, raw = self.post_json("/api/audio/state", {"playing": []})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["source"], "server")
        _, _, raw = self.request("GET", "/api/audio/active")
        body = json.loads(raw)
        self.assertTrue(body["active"], "плагин всё ещё играет")
        self.assertEqual(body["source"], "server")
        self.assertEqual(body["device"], [])
        self.assertEqual(body["plugins"], ["music"])

    def test_nothing_plays(self) -> None:
        self.plugins.playing = []
        _, _, raw = self.request("GET", "/api/audio/active")
        body = json.loads(raw)
        self.assertFalse(body["active"])
        self.assertEqual(body["plugins"], [])
        self.assertEqual(body["device"], [])
        self.assertEqual(body["source"], "server")

    def test_deduplicates_device_and_plugins(self) -> None:
        self.plugins.playing = ["music"]
        self.post_json("/api/audio/state", {"playing": ["music"]})
        _, _, raw = self.request("GET", "/api/audio/active")
        body = json.loads(raw)
        self.assertEqual(body["plugins"], ["music"])

    def test_bad_state_is_400(self) -> None:
        for payload in (
            {},
            {"playing": "music"},
            {"playing": ["music", 5]},
            {"playing": ["музыка" * 100]},
        ):
            with self.subTest(payload=payload):
                status, _, raw = self.post_json("/api/audio/state", payload)
                self.assertEqual(status, 400, raw.decode("utf-8", "replace"))
                self.assertIn("error", json.loads(raw))

    def test_empty_strings_are_ignored(self) -> None:
        status, _, raw = self.post_json(
            "/api/audio/state", {"playing": ["", "  ", "music"]}
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["playing"], ["music"])


class TestAudioStop(ActionServerCase):
    """``POST /api/audio/stop``: в режиме устройства плагины не зовём."""

    reply = "Выключила запись."

    def test_device_mode_returns_empty_without_plugins(self) -> None:
        with self.device_mode():
            status, _headers, raw = self.post_json("/api/audio/stop", {})
        self.assertEqual(status, 200, raw.decode("utf-8", "replace"))
        self.assertEqual(json.loads(raw), {"stopped": []})
        self.assertEqual(
            self.plugins.questions, [], "плагины не должны получать «выключи»"
        )

    def test_server_mode_still_stops_plugins(self) -> None:
        with self.server_mode():
            status, _headers, raw = self.post_json("/api/audio/stop", {})
        self.assertEqual(status, 200, raw.decode("utf-8", "replace"))
        self.assertEqual(json.loads(raw), {"stopped": ["fairy-tales"]})
        self.assertEqual(self.plugins.questions, ["выключи"])


class TestRegistryRunAnswer(ActionServerCase):
    """Запасной путь ``run_answer`` тоже не теряет ответ с одними actions."""

    def test_actions_only_dict_is_returned(self) -> None:
        from eva.plugins import PluginRegistry

        registry = PluginRegistry([])  # discovery не нужен: answers подменим
        reply = {"actions": [{"kind": "audio.stop"}]}
        registry.answers = lambda: [  # type: ignore[assignment]
            SimpleNamespace(
                plugin_id="fairy-tales",
                run=lambda _ctx, _question: reply,
                ctx=None,
            )
        ]
        self.assertEqual(
            registry.run_answer("выключи"),
            {
                "actions": [{"kind": "audio.stop"}],
                "text": "",
            },
        )

    def test_question_is_not_overwritten_by_answer(self) -> None:
        from eva.plugins import PluginRegistry

        seen: list[str] = []

        def first(_ctx, question):
            seen.append(question)
            return {"text": ""}

        def second(_ctx, question):
            seen.append(question)
            return "второй"

        registry = PluginRegistry([])
        registry.answers = lambda: [  # type: ignore[assignment]
            SimpleNamespace(plugin_id="first", run=first, ctx=None),
            SimpleNamespace(plugin_id="second", run=second, ctx=None),
        ]
        self.assertEqual(registry.run_answer("вопрос"), "второй")
        self.assertEqual(seen, ["вопрос", "вопрос"])


if __name__ == "__main__":
    unittest.main()
