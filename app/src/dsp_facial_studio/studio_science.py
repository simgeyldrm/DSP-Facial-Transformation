"""Bounded background jobs for the DSP and Inspector workspaces."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal, Slot


@dataclass(frozen=True)
class ScienceRequest:
    revision: int
    source: tuple[Path, int] | None
    compute: Callable


class _EngineOwner:
    def __init__(self, factory: Callable, engine) -> None:
        self.factory = factory
        self.engine = engine
        self.source = (engine.image_path, 0) if engine is not None else None

    def run(self, request: ScienceRequest):
        if request.source is None:
            return request.compute(self.engine)
        path, _ = request.source
        if self.engine is None:
            self.engine = self.factory(path)
            if self.engine.image_path == path:
                self.source = request.source
        if request.source != self.source:
            self.engine.load(path)
            self.source = request.source
        return request.compute(self.engine)

    def close(self) -> None:
        engine, self.engine = self.engine, None
        self.source = None
        close = getattr(engine, "close", None)
        if close is not None:
            close()


class _Signals(QObject):
    completed = Signal(object, object, str)


class _Task(QRunnable):
    def __init__(self, owner: _EngineOwner, request: ScienceRequest | None) -> None:
        super().__init__()
        self.owner = owner
        self.request = request
        self.signals = _Signals()

    def run(self) -> None:
        result, error = None, ""
        try:
            if self.request is None:
                self.owner.close()
            else:
                result = self.owner.run(self.request)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        self.signals.completed.emit(self.request, result, error)


class ScienceLane(QObject):
    """Own a persistent engine with at most one running and one pending job."""

    completed = Signal(int, object, str)
    stopped = Signal()

    def __init__(self, parent: QObject, factory: Callable, engine=None) -> None:
        super().__init__(parent)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self._owner = _EngineOwner(factory, engine)
        self._pending: ScienceRequest | None = None
        self._busy = self._closing = False
        self._used = engine is not None
        self.peak_pending = 0

    @property
    def busy(self) -> bool:
        return self._busy

    def submit(self, request: ScienceRequest) -> None:
        if not self._closing:
            self._pending = request
            self._start_pending()
            self.peak_pending = max(self.peak_pending, int(self._pending is not None))

    def discard_pending(self) -> None:
        self._pending = None

    def _start_pending(self) -> None:
        if not self._busy and self._pending is not None:
            request, self._pending = self._pending, None
            self._used = True
            self._start(request)

    def _start(self, request: ScienceRequest | None) -> None:
        self._busy = True
        task = _Task(self._owner, request)
        task.signals.completed.connect(self._done, Qt.ConnectionType.QueuedConnection)
        self.pool.start(task)

    @Slot(object, object, str)
    def _done(self, request: ScienceRequest | None, result, error: str) -> None:
        self._busy = False
        if request is None:
            self.stopped.emit()
        elif self._closing:
            self.shutdown()
        else:
            self.completed.emit(request.revision, result, error)
            self._start_pending()

    def shutdown(self) -> bool:
        self._closing = True
        self.discard_pending()
        if self._busy:
            return False
        if self._used:
            self._used = False
            self._start(None)
            return False
        return True
