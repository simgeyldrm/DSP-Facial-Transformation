using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Windows.Forms;

[assembly: AssemblyTitle("DSP Facial Studio")]
[assembly: AssemblyProduct("DSP Facial Studio")]
[assembly: AssemblyDescription("Local photo editing and live try-on")]
[assembly: AssemblyVersion("0.1.0.0")]
[assembly: AssemblyFileVersion("0.1.0.0")]
[assembly: AssemblyInformationalVersion("0.1.0")]

internal static class Studio {
    const string Title = "DSP Facial Studio";
    static readonly string Root = AppDomain.CurrentDomain.BaseDirectory;

    [STAThread]
    static int Main(string[] args) {
        bool smoke = Array.IndexOf(args, "--smoke") >= 0;
        try {
            string runtime = Path.Combine(Root, "runtime");
            string python = Path.Combine(runtime, "pythonw.exe");
            foreach (string path in new [] { python, Path.Combine(runtime, "python311.dll"),
                    Path.Combine(runtime, "python311._pth"), Path.Combine(Root, "desktop.py") }) {
                if (!File.Exists(path)) throw new FileNotFoundException(
                    "Missing " + Path.GetFileName(path) + ". Restore the complete application folder.");
            }
            foreach (string arg in args) {
                if (arg != "--check" && arg != "--smoke" && arg != "--cpu" &&
                    arg != "--classical" && arg != "--live-diagnostics")
                    throw new ArgumentException("Supported options are --check, --cpu, --classical and --live-diagnostics.");
            }
            var start = new ProcessStartInfo(python, "-I -B desktop.py " + String.Join(" ", args));
            start.UseShellExecute = false;
            start.WorkingDirectory = Root;
            start.CreateNoWindow = true;
            foreach (string name in new [] {"PYTHONHOME", "PYTHONPATH", "QT_PLUGIN_PATH",
                    "QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_PLATFORM", "QML2_IMPORT_PATH", "VIRTUAL_ENV"})
                start.EnvironmentVariables.Remove(name);
            start.EnvironmentVariables["PATH"] = runtime + ";" + Path.Combine(runtime, "DLLs") +
                ";" + Path.Combine(runtime, "Lib", "site-packages", "PySide6") +
                ";" + Environment.SystemDirectory + ";" + Environment.GetFolderPath(Environment.SpecialFolder.Windows);
            using (Process child = Process.Start(start)) {
                child.WaitForExit();
                int code = child.ExitCode;
                if (code == 0 || code == 10 || (code == 2 && Array.IndexOf(args, "--check") >= 0) || smoke) return code;
                throw new Exception("The private runtime stopped (exit " + code +
                    "). Check the complete extraction and Microsoft Visual C++ x64 runtime. See %LOCALAPPDATA%\\DSP Facial Studio Online\\startup.log if available.");
            }
        } catch (Exception error) {
            if (!smoke) MessageBox.Show(error.Message, Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
