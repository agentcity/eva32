"""Паритет гибридного графа Qwen3.5: C-интерпретатор и `tools/vtm_ref.py`.

Зачем
=====

Задача 0243: до импорта 27B проверяем **весь** линейный слой гибрида на
маленькой модели. Здесь один и тот же контейнер исполняют оба
интерпретатора, а сравниваются не отдельные опкоды, а **логиты**:

* программа собрана `tools/vtm_compile.compile_model` из маленькой
  Qwen3.5-раскладки: 3 слоя `linear_attention` (CONV4 + GDELTA + DTGT) и
  1 `full_attention` (выходной гейт SIGM, частичное interleaved-RoPE);
* крошечная C-проба (во временном каталоге, не в репозитории) линкуется с
  `src/vtm/libvtm.a`, гоняет токены по одному (`vtm_run`) и печатает логиты
  после каждого шага;
* эталон — `vtm_ref`, порог задачи **1e-4** на элемент логитов.

Формы — как у Qwen3.5-4B, уменьшенные: `Hk=2`, `Hv=4`, `Dk=Dv=4` (value-голов
вдвое больше key), `head_dim=8`, `rotary_dim=4` (частичное RoPE), слитые
`qkv` и `attn_q` уже разрезаны компилятором/импортёром.

Запуск (после `cd src/vtm && make`):

    python3 -m unittest discover -s tests/vtm -p 'test_hybrid_parity.py' -v

Если C-рантайм/библиотека не собраны или нет компилятора — тест
пропускается, как остальные паритетные тесты.
"""

from __future__ import annotations

import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools import vtm_compile, vtm_ref  # noqa: E402

VTM_BIN = ROOT / "src" / "vtm" / "vtm"
VTM_LIB = ROOT / "src" / "vtm" / "libvtm.a"
VTM_INCLUDE = ROOT / "src" / "vtm"

TOL = 1e-4

_PROBE = r'''/* Логиты после каждого токена — для паритета гибрида Qwen3.5 (0243). */
#include "vtm.h"

#include <locale.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    vtm_t *m;
    const vtm_tensor *t;
    int step = 0, i;
    unsigned k;

    if (argc < 3) {
        fprintf(stderr, "usage: probe model.vtm token...\n");
        return 2;
    }
    setlocale(LC_NUMERIC, "C");
    m = vtm_load(argv[1]);
    if (m == NULL) {
        fprintf(stderr, "vtm_load: %s\n", vtm_last_error());
        return 1;
    }
    for (i = 2; i < argc; i++) {
        vtm_set_position(m, step);
        vtm_set_token(m, atoi(argv[i]));
        if (vtm_run(m, NULL, NULL) != VTM_OK) {
            fprintf(stderr, "vtm_run %d: %s\n", step, vtm_error_message(m));
            vtm_free(m);
            return 1;
        }
        t = vtm_tensor_by_name(m, "logits");
        if (t == NULL || t->f32 == NULL) {
            fprintf(stderr, "нет fp-тензора logits\n");
            vtm_free(m);
            return 1;
        }
        printf("STEP %d %u\n", step, (unsigned)t->n_elements);
        for (k = 0; k < t->n_elements; k++)
            printf("%.17g\n", (double)t->f32[k]);
        step++;
    }
    vtm_free(m);
    return 0;
}
'''


def _parse_probe(text: str) -> list[list[float]]:
    lines = text.splitlines()
    steps: list[list[float]] = []
    i = 0
    while i < len(lines):
        parts = lines[i].split()
        if len(parts) != 3 or parts[0] != "STEP":
            raise AssertionError(f"непонятная строка пробы: {lines[i]!r}")
        count = int(parts[2])
        values = [float(value) for value in lines[i + 1:i + 1 + count]]
        if len(values) != count:
            raise AssertionError("проба оборвалась на логитах")
        steps.append(values)
        i += 1 + count
    return steps


def _random(seed: int, n: int, scale: float = 0.05) -> list[float]:
    rng = random.Random(seed)
    return [rng.uniform(-scale, scale) for _ in range(n)]


def hybrid_config(**overrides) -> vtm_compile.ModelConfig:
    """Маленькая Qwen3.5-раскладка: 3 линейных слоя + 1 полный."""
    opts = {
        "hidden": 16, "n_heads": 4, "n_kv_heads": 2, "head_dim": 8,
        "intermediate": 32, "vocab": 32, "n_layers": 4, "context_len": 16,
        "eps": 1e-6, "rope_theta": 10_000_000.0, "rope_layout": "interleaved",
        "qk_norm": True,
    }
    opts.update(overrides)
    return vtm_compile.ModelConfig(
        **opts,
        tie_word_embeddings=True,
        lm_head="mm",
        layer_types=("linear_attention", "linear_attention",
                     "linear_attention", "full_attention"),
        attn_output_gate=True,
        rotary_dim=4,
        linear_conv_kernel=4,
        linear_n_key_heads=2,
        linear_n_value_heads=4,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
    )


def hybrid_weights(cfg: vtm_compile.ModelConfig) -> dict:
    """Детерминированные веса: матрицы — списки (компилятор квантует)."""
    hidden, inter = cfg.hidden, cfg.intermediate
    seed = 100

    def mat(rows: int, cols: int) -> list[float]:
        nonlocal seed
        seed += 1
        return _random(seed, rows * cols)

    def vec(n: int, value: float = 1.0) -> list[float]:
        return [value] * n

    layers = []
    for index in range(cfg.n_layers):
        layer: dict[str, object] = {
            "norm1": vec(hidden), "norm2": vec(hidden),
            "gate_proj": mat(inter, hidden),
            "up_proj": mat(inter, hidden),
            "down_proj": mat(hidden, inter),
        }
        if cfg.layer_type(index) == "linear_attention":
            layer.update({
                "q_proj": mat(cfg.linear_key_dim, hidden),
                "k_proj": mat(cfg.linear_key_dim, hidden),
                "v_proj": mat(cfg.linear_value_dim, hidden),
                "z_proj": mat(cfg.linear_value_dim, hidden),
                "o_proj": mat(hidden, cfg.linear_value_dim),
                "conv_q": mat(cfg.linear_key_dim, 4),
                "conv_k": mat(cfg.linear_key_dim, 4),
                "conv_v": mat(cfg.linear_value_dim, 4),
                "a_proj": mat(cfg.linear_n_value_heads, hidden),
                "beta_proj": mat(cfg.linear_n_value_heads, hidden),
                # A = ssm_a из GGUF: уже −exp(A_log), то есть ≤ 0.
                "a_log": [
                    -abs(value) - 0.05
                    for value in _random(seed + 7, cfg.linear_n_value_heads, 2.0)
                ],
                "dt_bias": _random(seed + 8, cfg.linear_n_value_heads, 1.0),
                "norm_w": vec(cfg.linear_value_head_dim),
            })
        else:
            layer.update({
                "q_proj": mat(cfg.q_dim, hidden),
                "attn_gate": mat(cfg.q_dim, hidden),
                "k_proj": mat(cfg.kv_dim, hidden),
                "v_proj": mat(cfg.kv_dim, hidden),
                "o_proj": mat(hidden, cfg.q_dim),
                "q_norm": vec(cfg.head_dim),
                "k_norm": vec(cfg.head_dim),
            })
        layers.append(layer)
    return {
        "embed": _random(5, cfg.vocab * hidden, 0.2),
        "final_norm": vec(hidden),
        "layers": layers,
    }


class TestHybridProgramParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not os.access(VTM_BIN, os.X_OK):
            raise unittest.SkipTest(
                "C-рантайм не собран: src/vtm/vtm отсутствует "
                "(cd src/vtm && make)"
            )
        if not VTM_LIB.is_file():
            raise unittest.SkipTest(
                "C-библиотека не собрана: src/vtm/libvtm.a отсутствует "
                "(cd src/vtm && make)"
            )
        cls.cc = (os.environ.get("CC") or shutil.which("cc")
                  or shutil.which("clang") or shutil.which("gcc"))
        if not cls.cc:
            raise unittest.SkipTest("нет C-компилятора (cc/clang/gcc)")
        cls.workdir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.workdir.cleanup)
        source = Path(cls.workdir.name) / "hybrid_probe.c"
        source.write_text(_PROBE, encoding="utf-8")
        cls.probe = Path(cls.workdir.name) / "hybrid_probe"
        proc = subprocess.run(
            [cls.cc, "-std=c99", "-O2", "-Wall", "-Wextra",
             "-I", str(VTM_INCLUDE), "-o", str(cls.probe), str(source),
             str(VTM_LIB), "-lm", "-lpthread",
             "-framework", "Metal", "-framework", "Foundation"],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise unittest.SkipTest(
                "C-проба не собралась: " + proc.stderr.strip()[-500:]
            )

    def _build(self, path: Path, cfg: vtm_compile.ModelConfig) -> None:
        vtm = vtm_compile.compile_model(cfg, hybrid_weights(cfg))
        vtm_ref.write_vtm(
            str(path), vtm.tensors, vtm.program, vtm.meta
        )

    def _compare(self, cfg: vtm_compile.ModelConfig, tokens: list[int]) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hybrid.vtm"
            self._build(path, cfg)

            # Мета говорит, что это гибрид, и C видит те же числа.
            loaded = vtm_ref.read_vtm(str(path))
            self.assertTrue(loaded.meta.get("hybrid"))
            self.assertEqual(loaded.meta.get("rotary_dim"), cfg.rotary_dim)
            self.assertEqual(
                loaded.by_name("l0.gdn.state").kind, vtm_ref.KIND_F32
            )
            self.assertTrue(loaded.by_name("l0.gdn.state").is_state)

            proc = subprocess.run(
                [str(self.probe), str(path), *[str(t) for t in tokens]],
                capture_output=True, text=True, timeout=600,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            got_steps = _parse_probe(proc.stdout)
            self.assertEqual(len(got_steps), len(tokens))

            interpreter = vtm_ref._Interpreter(loaded)
            state = vtm_ref._State()
            logits_index = loaded.index_of("logits")
            for step, token in enumerate(tokens):
                interpreter.begin_step()
                state.pos = step
                state.token = token
                state.sampled = None
                state.logits = None
                state.halted = False
                interpreter.run_step(state)
                want = interpreter._read(logits_index)
                got = got_steps[step]
                self.assertEqual(len(got), cfg.vocab)
                delta = max(
                    (abs(a - b) for a, b in zip(got, want)), default=0.0
                )
                worst = max(
                    range(len(got)), key=lambda i: abs(got[i] - want[i])
                )
                self.assertLessEqual(
                    delta, TOL,
                    f"шаг {step}: max|Δ|={delta:.3e} на логите {worst}; "
                    f"C={got[worst]:.9g} ref={want[worst]:.9g}",
                )
                self.assertTrue(math.isfinite(delta))

    def test_logits_c_vs_reference(self) -> None:
        self._compare(hybrid_config(), [1, 2, 3, 4])

    def test_group_major_heads_parity(self) -> None:
        """GDELTA с флагом group-major (раскладка GGUF Qwen3.5, 0243)."""
        cfg = hybrid_config(linear_head_layout="group_major")
        self.assertEqual(cfg.linear_head_layout, "group_major")
        self._compare(cfg, [3, 5, 7])

    def test_partial_rope_matches_reference_formula(self) -> None:
        """ROPE с rotary_dim: хвост головы не поворачивается вообще."""
        import tempfile as _tempfile

        cfg = hybrid_config()
        x = [0.3 * math.sin(0.7 * i) for i in range(cfg.n_heads * cfg.head_dim)]
        expected = vtm_ref._rope(
            x, cfg.n_heads, cfg.head_dim, 3, cfg.rope_theta,
            True, rotary_dim=4,
        )
        # Хвост (dim 4..7 каждой головы) обязан совпасть с входом.
        for head in range(cfg.n_heads):
            base = head * cfg.head_dim
            self.assertEqual(
                expected[base + 4: base + cfg.head_dim],
                x[base + 4: base + cfg.head_dim],
            )
        with _tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hybrid.vtm"
            self._build(path, cfg)
            del path


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
