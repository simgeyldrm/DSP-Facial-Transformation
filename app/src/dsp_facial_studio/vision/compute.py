"""Optional execution-provider selection for persistent ONNX sessions."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"


@lru_cache(maxsize=1)
def _preload():
    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls(directory="")


@dataclass(frozen=True)
class ComputeConfig:
    mode: Literal["auto", "cpu", "cuda"] = "cpu"
    report: bool = False

    def kwargs(self):
        """Leave existing CPU-only factory signatures usable."""
        return {} if self == ComputeConfig() else {"compute": self}


DEFAULT_COMPUTE = ComputeConfig()


@dataclass(frozen=True)
class InferenceStatus:
    model: str
    providers: tuple[str, ...]
    fallback: str | None

    @property
    def primary(self) -> str:
        return self.providers[0].removesuffix("ExecutionProvider")


@dataclass(frozen=True)
class ExecutionSummary:
    """Immutable provenance attached to a completed still revision or live frame."""

    compute_requested: str
    geometry_requested: str
    geometry: str | None
    segmentation: str | None = None
    renderers: tuple[str, ...] = ()
    inference: tuple[InferenceStatus, ...] = ()
    reasons: tuple[str, ...] = ()
    eyewear_requested: str | None = None
    gl_device: str | None = None


class ModelSession:
    """Own one active ORT session and retry once on CPU after CUDA failure."""

    def __init__(self, path, options, compute: ComputeConfig):
        import onnxruntime as ort

        self.path, self._options, self.compute = path, options, compute
        self._ort = ort
        self.fallback_reason = None
        if compute.mode != "cpu":
            if CUDA not in ort.get_available_providers():
                self.fallback_reason = "CUDAExecutionProvider is unavailable in this runtime."
            else:
                try:
                    _preload()
                    self.session = self._open(
                        [(CUDA, {"use_tf32": "0", "cudnn_conv_algo_search": "HEURISTIC"}), CPU]
                    )
                    if CUDA in self.providers:
                        self._report()
                        return
                    self.fallback_reason = "ONNX Runtime declined CUDA session initialization."
                    self._report()
                    return
                except Exception as exc:
                    self.fallback_reason = f"CUDA initialization failed: {exc}"
        self.session = self._open([CPU])
        self._report()

    def _open(self, providers):
        session = self._ort.InferenceSession(
            str(self.path), sess_options=self._options, providers=providers
        )
        if providers != [CPU]:
            session.disable_fallback()
        return session

    @property
    def providers(self) -> tuple[str, ...]:
        return tuple(self.session.get_providers())

    @property
    def execution(self) -> InferenceStatus:
        return InferenceStatus(self.path.stem, self.providers, self.fallback_reason)

    def _report(self):
        if self.compute.report or self.fallback_reason:
            suffix = f" Fallback: {self.fallback_reason}" if self.fallback_reason else ""
            print(
                f"{self.path.name} [{self.compute.mode}] {', '.join(self.providers)}.{suffix}",
                file=sys.stderr,
                flush=True,
            )

    def run(self, outputs, feeds):
        try:
            return self.session.run(outputs, feeds)
        except Exception as exc:
            if CUDA not in self.providers:
                raise
            self.fallback_reason = f"CUDA inference failed: {exc}"
            self.session = self._open([CPU])
            self._report()
            return self.session.run(outputs, feeds)
