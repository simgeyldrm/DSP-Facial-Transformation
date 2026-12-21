# Installing DSP Facial Studio

**Before you start**  Use 64-bit Windows 11, .NET Framework 4.8, the [Microsoft Visual C++ x64 runtime](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) and internet access. The build is unsigned and clean-machine testing is pending. No system Python, GPU or camera is required.

1. On GitHub, select **Releases → v0.1.0 → Assets**. Download **DSP-Facial-Studio-Setup-0.1.0.exe** and **SHA256SUMS.txt** to one folder. Confirm you have the installer instead of a source archive and verify its publisher through a trusted channel. Compare the hash against SHA256SUMS.txt. An optional PowerShell check from that download folder is `Get-FileHash -Algorithm SHA256 .\DSP-Facial-Studio-Setup-0.1.0.exe`. Stop on mismatch or an unexpected security warning.
2. Double-click Setup. Select **Browse** and choose a short, writable parent folder on a fixed drive. Note this location. Setup creates **DSP Facial Studio Online 0.1.0**. It never replaces an existing folder.
3. A compatible NVIDIA device and driver can enable the CUDA recommendation. **Use CPU only** omits NVIDIA downloads. Approximate download sizes are 430 MB and 1.70 GB respectively for CPU and CUDA. Allow 4 GB and 9 GB of free space. OpenGL selection is independent.

![Actual setup wizard with the smaller CPU profile selected](images/setup-cpu.png)

4. Review the license and publisher terms. If acceptable, tick the agreement box, leave the desktop shortcut enabled and choose **Install**. Wait until Setup reports completion. Installation does not update drivers.
5. Open **DSP Facial Studio Online** from the desktop. If the shortcut is absent, open **DSP Facial Studio.exe** inside the installation folder. Use **Load sample** and choose **Portrait 01 — Natural**. For curls choose **Portrait 03 — Curly**. For dark hair choose **Portrait 07 — Dark**. To inspect filtering, open **Signal Chart**.

## Removal or switching profiles

Save your work outside the program folder. Close Studio, reopen the same installer and choose the same parent folder. Select **Uninstall** and check the displayed target. The removal routine deletes recorded program files and the matching shortcut. Additional files and local user logs can remain. Install again to switch profiles.

## Building from this reviewed tree

Developers can use CPython 3.11 on Windows x64 and the Microsoft .NET Framework compiler at %WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe. Run `python -I -B build.py` from the extracted root in a separate working copy. The script verifies inventory.json before compiling and writes a new executable and checksum under dist. Build timestamps can change hashes. Review changes and regenerate release checksums before distribution.

[Turkish manual](Kullanim-Kilavuzu.pdf) · [Troubleshooting](TROUBLESHOOTING.md)

The three demonstration portraits are AI-generated from text. Signal Chart is project artwork.
