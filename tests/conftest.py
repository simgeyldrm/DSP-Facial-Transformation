"""Qt test teardown keeps C++ widget destruction within its owning test."""

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, Qt, QTimer
from shiboken6 import isValid


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item, nextitem):
    try:
        return (yield)
    finally:
        if QCoreApplication.instance() is not None:
            # Fixtures calling processEvents outside app.exec() leave these queued.
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def _retire_studio_window(window):
    if not isValid(window):
        return
    loop = QEventLoop()
    deadline = QTimer(singleShot=True, interval=8000)
    deadline.timeout.connect(loop.quit)
    window.destroyed.connect(loop.quit)
    window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    if window.close():
        # Already-hidden windows can accept close without losing their Qt owner.
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
    if isValid(window):
        deadline.start()
        loop.exec()
    assert not isValid(window), "Studio window did not retire and destroy before teardown ended"


@pytest.fixture
def retire_studio_window():
    return _retire_studio_window


@pytest.fixture
def own_studio_window(request):
    def own(window):
        request.addfinalizer(lambda: _retire_studio_window(window))
        return window

    return own
