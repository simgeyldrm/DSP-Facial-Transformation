import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from dsp_facial_studio.vision import compute
from dsp_facial_studio.vision.compute import CPU, CUDA, ComputeConfig, ModelSession


@pytest.mark.parametrize(
    ("mode", "available", "expected"),
    [("cpu", [CUDA, CPU], CPU), ("auto", [CUDA, CPU], CUDA), ("cuda", [CPU], CPU)],
)
def test_selection(monkeypatch, mode, available, expected):
    def open_session(*args, providers, **kwargs):
        active = [p[0] if isinstance(p, tuple) else p for p in providers]
        return SimpleNamespace(get_providers=lambda: active, disable_fallback=lambda: None)

    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(
            InferenceSession=open_session,
            get_available_providers=lambda: available,
        ),
    )
    monkeypatch.setattr(compute, "_preload", lambda: None)
    session = ModelSession(Path("model.onnx"), None, ComputeConfig(mode))
    assert session.providers[0] == expected
    assert bool(session.fallback_reason) == (mode == "cuda")


def test_runtime_failure_retires_cuda_session_once(monkeypatch):
    opened = []

    class Session:
        def __init__(self, path, *, sess_options, providers):
            self.providers = [p[0] if isinstance(p, tuple) else p for p in providers]
            opened.append(self.providers[0])

        def get_providers(self):
            return self.providers

        def disable_fallback(self):
            pass

        def run(self, outputs, feeds):
            if CUDA in self.providers:
                raise RuntimeError("device lost")
            return [42]

    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(
            InferenceSession=Session,
            get_available_providers=lambda: [CPU, CUDA],
        ),
    )
    monkeypatch.setattr(compute, "_preload", lambda: None)
    session = ModelSession(Path("model.onnx"), None, ComputeConfig("cuda"))
    assert session.run(None, {}) == session.run(None, {}) == [42]
    assert opened == [CUDA, CPU] and "device lost" in session.fallback_reason
    assert session.execution.primary == "CPU"
    assert "device lost" in session.execution.fallback
