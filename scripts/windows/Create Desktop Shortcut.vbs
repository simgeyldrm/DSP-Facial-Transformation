Option Explicit
Dim shell, fs, root, target, path, link
Set shell = CreateObject("WScript.Shell")
Set fs = CreateObject("Scripting.FileSystemObject")
root = fs.GetParentFolderName(WScript.ScriptFullName)
target = fs.BuildPath(root,"DSP Facial Studio.exe")
path = fs.BuildPath(shell.SpecialFolders("Desktop"),"DSP Facial Studio.lnk")
If Not fs.FileExists(target) Then WScript.Quit 2
Set link = shell.CreateShortcut(path)
If fs.FileExists(path) And LCase(link.TargetPath) <> LCase(target) Then
    If WScript.Arguments.Count = 0 Then MsgBox "Another DSP Facial Studio shortcut exists. Rename it before trying again.", 48
    WScript.Quit 3
End If
link.TargetPath = target
link.WorkingDirectory = root
link.IconLocation = target & ",0"
link.Description = "DSP Facial Studio"
link.Save
If WScript.Arguments.Count = 0 Then MsgBox "Desktop shortcut ready.", 64
