# Troubleshooting

| Symptom | Action |
|---|---|
| Windows warns about an unknown publisher | This build is unsigned. Stop and verify provenance. Keep system protections enabled. |
| Setup refuses the selected path | Select a short, writable parent on a local fixed drive. The final path must fit within 108 characters. Avoid existing installation folders. |
| Missing runtime | Use the official [Microsoft x64 prerequisite](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist). Consult your administrator if installation is restricted. |
| Interrupted download or digest mismatch | Verify the source, network and disk space. Retry only after addressing the cause. Resume is not guaranteed. Never disable verification. |
| No shortcut | Run DSP Facial Studio.exe from the installation folder. Check for an existing Online shortcut. |
| Startup error | Run Check Installation.cmd. Review %LOCALAPPDATA%\DSP Facial Studio Online\startup.log locally. Redact sensitive information before requesting help. |
| CUDA unavailable | Confirm the selected installation profile and driver. The CPU profile omits CUDA libraries. Use Start CPU.cmd to force CPU graphics and inference. |
| Frames or glasses disappear | Check lighting and pose. A rejected frame can show the original. Check the displayed backend and try a 480-pixel preview. |
| Camera unavailable | Check Windows privacy permissions, release the camera in other applications, refresh devices and explicitly start the selected device. Named devices and OpenCV numbers are separate. Stop before switching. |
| Quality export disabled | Wait for rendering, recalculate metrics and export the current revision. |
| Cannot uninstall | Close all Studio processes normally. Choose the original parent folder. Keep the installation record intact. Do not remove unrelated directories. |
