"""Isolated Windows bootstrap. Runs inside the private CPython distribution."""

import ctypes
import hashlib
import json
import os
import sys
import traceback
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SMOKE = "--smoke" in sys.argv
CHECK = "--check" in sys.argv
TITLE = "DSP Facial Studio"
DATA = Path(os.environ["DSP_SMOKE_DIR"]) if SMOKE else Path(os.environ["LOCALAPPDATA"]) / (TITLE + " Online")
LOG = DATA / "startup.log"


def notice(text, error=False):
    if not SMOKE:
        ctypes.windll.user32.MessageBoxW(None, text, TITLE, 16 if error else 64)


def log(text):
    print(text, file=sys.stderr, flush=True)


def verify(manifest):
    """Use full runtime hashes on request. Check code, models and assets at every start."""
    failed = []
    for rel, h in manifest["sha256"].items():
        if rel.startswith("runtime/") and not CHECK:
            continue
        path = ROOT / rel
        try:
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() == h:
                    continue
        except OSError:
            pass
        failed.append(rel)
    for name, pin in manifest["packages"].items():
        try:
            if version(name) == pin:
                continue
        except PackageNotFoundError:
            pass
        failed.append(name)
    return failed


def cuda_device():
    try:
        driver = ctypes.WinDLL("nvcuda.dll", winmode=0x800)
        count = ctypes.c_int()
        if driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(count)) or not count.value:
            return None
        name = ctypes.create_string_buffer(256)
        if not driver.cuDeviceGetName(name, len(name), 0):
            return name.value.decode("ascii", "replace")
    except (OSError, AttributeError):
        pass
    return None


def plan(manifest):
    if sys.version_info[:3] != (3, 11, 9) or sys.maxsize < 2**32:
        raise RuntimeError("Restore the supplied 64-bit Python 3.11.9 runtime.")
    if sys.getwindowsversion().build < 22000:
        log("This Windows version is outside the tested Windows 11 profile.")
    failures = verify(manifest)
    warnings = []
    cuda_ok = True
    for filename in failures:
        if filename.startswith(
            ("nvidia-", "runtime/Lib/site-packages/nvidia")
        ) or filename.endswith("onnxruntime_providers_cuda.dll"):
            cuda_ok = False
            warnings.append(f"CUDA component missing or changed ({filename}). Using CPU.")
            continue
        if not filename.startswith("models/"):
            raise RuntimeError(
                "Missing or changed component " + filename + ". Restore the complete package."
            )
        warnings.append("Invalid or missing " + filename)
    geometry_ok = not any(n.startswith("models/face_") for n in failures)
    hybrid = geometry_ok and "--classical" not in sys.argv
    mode = "cpu"
    if hybrid:
        try:
            import onnxruntime as ort

            providers = ort.get_available_providers()
            log("ONNX providers " + str(providers))
        except (ImportError, OSError, RuntimeError) as exc:
            hybrid = False
            warnings.append(f"ONNX Runtime unavailable ({exc})")
        else:
            if cuda_ok and "--cpu" not in sys.argv:
                gpu = cuda_device()
                if gpu and "CUDAExecutionProvider" in providers:
                    mode = "auto"
                    log(f"CUDA candidate {gpu}. Actual providers are reported per model.")
                elif not gpu:
                    warnings.append("No usable NVIDIA CUDA device or driver. Using CPU inference.")
                else:
                    warnings.append("CUDA provider unavailable. Using CPU inference.")
    if not hybrid:
        warnings.append("Classical CPU mode. Haar and manual geometry available.")
    elif any(n.startswith("models/") for n in failures):
        warnings.append("Reduced hair segmentation. See the active backend indicator.")
    return mode, hybrid, warnings


def probe(mode, hybrid):
    import numpy as np

    from dsp_facial_studio.effects.gl_eyewear import OpenGLEyewear, make_surface
    from dsp_facial_studio.vision.classical import ClassicalHaarGeometryProvider
    from dsp_facial_studio.vision.compute import ComputeConfig, ModelSession
    from dsp_facial_studio.vision.model_registry import MODEL_REGISTRY, verify_model_file

    ClassicalHaarGeometryProvider()
    rows = []
    if hybrid:
        import cv2
        import onnxruntime as ort

        from dsp_facial_studio.vision.hair_segmenter import HAIR_EXPORT
        from dsp_facial_studio.vision.selfie_segmentation import EXPORT

        detector = MODEL_REGISTRY["yunet"]
        detector_path = ROOT / "models" / detector.filename
        verify_model_file(detector_path, detector)
        yunet = cv2.FaceDetectorYN.create(str(detector_path), "", (320, 320))
        yunet.detect(np.zeros((320, 320, 3), np.uint8))
        rows.append("YuNet   OpenCV CPU")
        for spec in [MODEL_REGISTRY["face_landmarker"], EXPORT, HAIR_EXPORT]:
            path = ROOT / "models" / spec.filename
            verify_model_file(path, spec)
            session = ModelSession(path, ort.SessionOptions(), ComputeConfig(mode, report=True))
            tensor = session.session.get_inputs()[0]
            shape = [n if isinstance(n, int) and n > 0 else 1 for n in tensor.shape]
            values = session.run(None, {tensor.name: np.zeros(shape, dtype=np.float32)})
            if not all(np.isfinite(v).all() for v in values):
                raise RuntimeError("Invalid output from " + spec.filename)
            rows.append(f"{spec.filename}   {session.execution.primary}")
            if session.fallback_reason:
                rows.append(session.fallback_reason)
            del session
    surface = make_surface()
    try:
        if surface is None:
            raise RuntimeError("No OpenGL surface")
        gl = OpenGLEyewear(surface)
        try:
            rows.append("OpenGL   " + str(gl.renderer))
        finally:
            gl.close()
    except RuntimeError as exc:
        rows.append(f"CPU eyewear fallback ({exc})")
    finally:
        if surface is not None:
            surface.destroy()
    return rows


def launch():
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    mode, hybrid, warnings = plan(manifest)
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from dsp_facial_studio.app import create_main_window, default_sample_path
    from dsp_facial_studio.vision.compute import ComputeConfig

    app = QApplication([TITLE])
    app.setApplicationName(TITLE)
    app.setApplicationVersion(manifest["version"])
    app.setWindowIcon(QIcon(str(ROOT / "studio.ico")))
    report = [
        TITLE + " " + app.applicationVersion(),
        f"Python {sys.version.split()[0]} x64",
        *warnings,
    ]
    for line in report:
        log(line)
    if CHECK or SMOKE:
        import pyqtgraph
        from PySide6 import QtMultimedia

        log(f"PyQtGraph {pyqtgraph.__version__} and {QtMultimedia.__name__} loaded")
        report += probe(mode, hybrid)
        for row in report:
            log(row)
        if not SMOKE:
            notice("\n".join(report))
            return 0 if not warnings else 2
    factory = None
    if SMOKE:

        def forbidden(*args):
            raise RuntimeError("Camera access forbidden during package checks")

        factory = forbidden
    win = create_main_window(
        hybrid_quality=hybrid,
        compute=ComputeConfig(mode, report=True),
        eyewear_backend="opengl" if hybrid and "--cpu" not in sys.argv else "cpu",
        live_source_factory=factory,
        live_diagnostics="--live-diagnostics" in sys.argv,
    )
    win.setWindowTitle(TITLE + "   " + app.applicationVersion())
    if warnings:
        win.statusBar().showMessage("  ".join(warnings))
    else:
        win.statusBar().showMessage(
            "Automatic CUDA / CPU selection at first inference. See the backend indicator."
            if mode == "auto"
            else "CPU inference and rendering selected.",
            15000,
        )
    if SMOKE:
        import numpy as np

        from dsp_facial_studio.app import VerticalSliceEngine

        if not np.isfinite(
            VerticalSliceEngine().process(sigma=2, mode="gaussian", boost_gain=1).processed
        ).all():
            raise RuntimeError("DSP test chart failed")
        win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        actions = win.still.sample_button.menu().actions()
        samples = {}
        actions[0].trigger()

        def finish():
            if win.still.export_ready:
                action = actions[len(samples)]
                samples[action.text()] = [win.still._path.name, win.still.latest.native_hw]
                if len(samples) < len(actions):
                    actions[len(samples)].trigger()
                    return
                (DATA / "smoke.json").write_text(
                    json.dumps(
                        dict(
                            report=report,
                            mode=mode,
                            hybrid=hybrid,
                            root=str(ROOT),
                            interpreter=sys.executable,
                            paths=sys.path,
                            chart=str(default_sample_path()),
                            samples=samples,
                            icon=not app.windowIcon().isNull(),
                            tabs=win.tabs.count(),
                        ),
                        indent=2,
                    )
                )
                timer.stop()
                win.close()

        timer = QTimer(interval=100)
        timer.timeout.connect(finish)
        timer.start()
        QTimer.singleShot(15000, lambda: app.exit(5))
    win.show()
    return app.exec()


def main():
    try:
        DATA.mkdir(parents=True, exist_ok=True)
        os.chdir(DATA)
        with LOG.open("w", encoding="utf-8", buffering=1) as stream:
            sys.stderr = sys.stdout = stream
            try:
                return launch()
            except Exception as exc:
                traceback.print_exc()
                notice(f"{exc}\n\nDetails in {LOG}", True)
                return 10
    except OSError as exc:
        notice(f"Unable to open the local diagnostics folder.\n{exc}", True)
        return 10


if __name__ == "__main__":
    raise SystemExit(main())
