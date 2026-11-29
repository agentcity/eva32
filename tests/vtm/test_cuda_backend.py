"""VTM_BACKEND=cuda на машине без CUDA: понятный откат, а не падение (0244).

Каркас CUDA собирается только при найденном ``nvcc`` (Makefile WITH_CUDA).
На macOS/Linux без Toolkit сборка остаётся прежней, а ``VTM_BACKEND=cuda``
обязан напечатать «собрано без CUDA (нужен nvcc)» и продолжить на CPU —
именно это и проверяется здесь на настоящем бинарнике ``vtm``.

Тест пропускается, если C-рантайм или demo-модель не собраны (обычный
``python3 -m unittest discover -s tests`` не обязан их собирать), и на машине,
где CUDA-бэкенд реально выбран (тогда отката нет — проверять нечего).

Запуск::

    python3 -m unittest tests.vtm.test_cuda_backend -v
"""

from __future__ import annotations

import os
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VTM = ROOT / "src" / "vtm" / "vtm"
MODEL = ROOT / "demo" / "model.vtm"


class CudaBackendFallbackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not VTM.is_file():
            raise unittest.SkipTest(f"нет {VTM} (соберите make -C src/vtm)")
        if not MODEL.is_file():
            raise unittest.SkipTest(f"нет {MODEL}")

    def _inspect(self, backend: str | None) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env.pop("VTM_BACKEND", None)
        if backend is not None:
            env["VTM_BACKEND"] = backend
        return subprocess.run(
            [str(VTM), "inspect", str(MODEL)],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    def test_cuda_falls_back_with_clear_message(self) -> None:
        proc = self._inspect("cuda")
        self.assertEqual(
            proc.returncode, 0,
            f"VTM_BACKEND=cuda уронил inspect:\n{proc.stdout}\n{proc.stderr}",
        )
        err = proc.stderr.lower()
        self.assertNotIn(
            "неизвестный vtm_backend", err,
            f"cuda должна быть известным именем, а не 'неизвестным':\n"
            f"{proc.stderr}",
        )
        if "cuda" not in err:
            # Собрано с CUDA, устройство есть и ядра готовы — отката нет.
            self.skipTest("CUDA-бэкенд выбран, fallback не проверяется")
        self.assertTrue(
            "nvcc" in err or "ядер" in err or "устройств" in err,
            f"нет понятной причины отката CUDA:\n{proc.stderr}",
        )

    def test_auto_still_runs(self) -> None:
        proc = self._inspect(None)
        self.assertEqual(
            proc.returncode, 0,
            f"auto сломался:\n{proc.stdout}\n{proc.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
