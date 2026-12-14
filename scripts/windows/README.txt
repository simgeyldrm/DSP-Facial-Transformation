DSP Facial Studio   |   Windows 11 x64   |   Private local build

Keep the whole folder together on a local disk. Use a short path such as
C:\Apps\DSPStudio. Avoid network and synced folders. No Python setup, driver
change, external checkout, administrative privileges or network is required.
Allow 4 GB for extraction and keep the Microsoft Visual C++ 2015-2022 x64
runtime available. The executable is unsigned. Use only a trusted local build.

1. Double-click Check Installation.cmd to check file hashes, dependencies,
   CPU or CUDA inference and OpenGL. No camera is used. Full checks take
   longer than normal startup. Restore a damaged installation into a fresh
   folder instead of mixing versions.
2. Double-click Create Desktop Shortcut.vbs once. If Windows Script Host is
   unavailable, right-click DSP Facial Studio.exe and choose Send to Desktop.
3. Double-click DSP Facial Studio.exe or its desktop shortcut. In Still Studio,
   choose Load sample for Portrait 1 (CC0), Portrait 2 (if installed locally)
   or Signal Chart. Keep Portrait 2 and any package containing it private.
   Open loads your own files.
   DSP Lab starts with the chart. The camera opens only after explicit Start.

Automatic mode requests CUDA when a usable NVIDIA driver and provider are
present. Actual model providers, renderer and fallback reasons are shown
in the application's backend indicators and tooltips. CUDA affects inference.
OpenGL is independent. Start CPU.cmd selects CPU inference and CPU glasses.
If CUDA cannot start, CPU inference is used. If a geometry model is invalid,
use classical or manual geometry. Check the status bar and
%LOCALAPPDATA%\DSP Facial Studio\startup.log for startup details.
The live diagnostic option writes to results\live inside that data folder.

To uninstall, close Studio, remove its desktop shortcut and remove only this
application folder. To clear logs, remove the DSP Facial Studio subfolder of
%LOCALAPPDATA% after saving any diagnostics you need. Keep personal photos,
exports and calibration files outside the installation. No registry, driver,
PATH, autostart or shared package changes are needed.

See NOTICES.txt before considering any distribution.
