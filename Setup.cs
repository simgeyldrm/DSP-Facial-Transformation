using System;
using System.IO;
using System.IO.Compression;
using System.Drawing;
using System.Diagnostics;
using System.Reflection;
using System.Windows.Forms;
using System.Net;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Threading;
using System.Collections.Generic;
using System.Text;

[assembly: AssemblyTitle("DSP Facial Studio Online Setup")]
[assembly: AssemblyVersion("0.1.0.0")]

public sealed class Setup : Form {
    const string Product = "DSP Facial Studio Online";
    const string Folder = Product + " 0.1.0";
    const string Launcher = "DSP Facial Studio.exe";
    const string PythonUrl = "https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip";
    const string PythonHash = "009d6bf7e3b2ddca3d784fa09f90fe54336d5b60f0e0f305c37f400bf83cfd3b";
    const string Receipt = "online-0.1.0.files";
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32), DllImport("nvcuda.dll")]
    static extern int cuInit(uint flags);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32), DllImport("nvcuda.dll")]
    static extern int cuDriverGetVersion(out int version);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32), DllImport("nvcuda.dll")]
    static extern int cuDeviceGetCount(out int count);
    static bool Gpu(out string why) {
        int driver, count;
        why = "CPU selected. No compatible NVIDIA CUDA 13 driver and device detected.";
        try {
            if (cuInit(0) == 0 && cuDriverGetVersion(out driver) == 0 && driver >= 13000 &&
                cuDeviceGetCount(out count) == 0 && count > 0) {
                why = "NVIDIA CUDA 13 available. CPU fallback stays enabled.";
                return true;
            }
        } catch (DllNotFoundException) {} catch (EntryPointNotFoundException) {}
        return false;
    }

    static byte[] Python() {
        string cached = Environment.GetEnvironmentVariable("DSP_SETUP_PYTHON_CACHE");
        byte[] zip;
        if (!String.IsNullOrEmpty(cached)) zip = File.ReadAllBytes(cached);
        else {
            if (Environment.GetEnvironmentVariable("DSP_SETUP_OFFLINE") == "1") throw new IOException("Python cache missing.");
            ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12;
            var request = (HttpWebRequest)WebRequest.Create(PythonUrl);
            request.AllowAutoRedirect = false;
            request.Timeout = request.ReadWriteTimeout = 60000;
            using (var response = (HttpWebResponse)request.GetResponse())
            using (var s = response.GetResponseStream())
            using (var b = new MemoryStream()) {
                byte[] bytes = new byte[65536];
                int n;
                while ((n=s.Read(bytes,0,bytes.Length))>0) {
                    if (b.Length+n>11249023) throw new IOException("Invalid Python download length.");
                    b.Write(bytes,0,n);
                }
                zip = b.ToArray();
            }
        }
        using (var hash=SHA256.Create())
            if (BitConverter.ToString(hash.ComputeHash(zip)).Replace("-","").ToLowerInvariant()!=PythonHash)
                throw new IOException("Python failed SHA-256 verification. Check the connection before retrying.");
        return zip;
    }

    static string Target(string parent) {
        if (parent.Length<3 || parent[1]!=':' || parent[2]!='\\' || !Directory.Exists(parent))
            throw new IOException("Choose an existing local folder on a writable drive.");
        string path=Path.Combine(Path.GetFullPath(parent),Folder);
        if(new DriveInfo(Path.GetPathRoot(path)).DriveType!=DriveType.Fixed)
            throw new IOException("Choose a local fixed drive for the installation.");
        if (path.Length>108) throw new IOException("Choose a shorter installation folder.");
        return path;
    }
    static string Link(string desktop) { return Path.Combine(desktop,Product+".lnk"); }
    static void Shortcut(string desktop,string path,bool create) {
        string file=Link(desktop);
        if (!create && !File.Exists(file)) return;
        if (create && File.Exists(file)) throw new IOException("Shortcut already exists. Uncheck the shortcut option or rename it first.");
        dynamic shell=Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
        dynamic link=shell.CreateShortcut(file);
        string exe=Path.Combine(path,Launcher);
        if (create) {
            link.TargetPath=exe; link.WorkingDirectory=path;
            link.IconLocation=Path.Combine(path,"studio.ico")+",0";
            link.Description=Folder;
            link.Save();
        } else if (String.Equals((string)link.TargetPath,exe,StringComparison.OrdinalIgnoreCase) &&
                   (string)link.Description==Folder) File.Delete(file);
    }
    static void Remove(string parent,string desktop) {
        string root=Target(parent), receipt=Path.Combine(root,Receipt);
        if (!File.Exists(receipt) || (File.GetAttributes(root)&FileAttributes.ReparsePoint)!=0)
            throw new IOException("No removable Online installation here. Choose the parent folder used for setup.");
        string[] list=File.ReadAllLines(receipt);
        if (list.Length<2 || list[0]!=Folder) throw new IOException("Unrecognized installation record.");
        var dirs=new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var owned=new List<string>();
        for(int i=1;i<list.Length;i++){
            string p=root;
            foreach(string part in list[i].Split('\\')){
                if(part=="" || part.TrimEnd(' ','.')!=part || part.IndexOfAny(Path.GetInvalidFileNameChars())>=0)
                    throw new IOException("Invalid installation record.");
                p=Path.Combine(p,part);
                if((File.Exists(p)||Directory.Exists(p)) && (File.GetAttributes(p)&FileAttributes.ReparsePoint)!=0)
                    throw new IOException("A linked path was found. Removal stopped.");
                if(Directory.Exists(p)) dirs.Add(p);
            }
            if(File.Exists(p)) owned.Add(p);
        }
        foreach(string p in owned) using(File.Open(p,FileMode.Open,FileAccess.Read,FileShare.None)) {}
        Shortcut(desktop,root,false);
        foreach(string p in owned) File.Delete(p);
        File.Delete(receipt);
        var ordered=new List<string>(dirs);
        ordered.Sort((a,b)=>b.Length.CompareTo(a.Length));
        ordered.Add(root);
        foreach(string p in ordered) if(Directory.GetFileSystemEntries(p).Length==0) Directory.Delete(p);
    }

    static void Install(string parent,bool gpu,string desktop,Action<int,string> report) {
        string path=Target(parent);
        if (Directory.Exists(path)||File.Exists(path)) throw new IOException("Destination already exists. Remove the old Online installation first or choose another folder.");
        if (desktop!=null && File.Exists(Link(desktop))) throw new IOException("Existing Online shortcut. Clear the shortcut checkbox to continue.");
        if (new DriveInfo(Path.GetPathRoot(path)).AvailableFreeSpace < (gpu?9L:4L)*1024*1024*1024)
            throw new IOException("Allow at least 9 GB free for CUDA or 4 GB for CPU.");
        if (!File.Exists(Path.Combine(Environment.SystemDirectory,"msvcp140.dll")) ||
            !File.Exists(Path.Combine(Environment.SystemDirectory,"vcruntime140_1.dll")))
            throw new IOException("Microsoft Visual C++ x64 runtime required. See Setup details for Microsoft's download.");
        report(4,"Verifying Python 3.11.9 from python.org...");
        byte[] python=Python();
        string stage=Path.Combine(parent,".dsp-"+Guid.NewGuid().ToString("N").Substring(0,16));
        if (Directory.Exists(stage)) throw new IOException("Please retry.");
        Directory.CreateDirectory(stage);
        bool moved=false;
        try {
            report(11,"Preparing your private runtime...");
            using(var data=Assembly.GetExecutingAssembly().GetManifestResourceStream("Payload"))
            using(var za=new ZipArchive(data)) za.ExtractToDirectory(stage);
            string runtime=Path.Combine(stage,"runtime");
            using(var za=new ZipArchive(new MemoryStream(python))) za.ExtractToDirectory(runtime);
            File.WriteAllText(Path.Combine(runtime,"python311._pth"),"python311.zip\n.\nLib/site-packages\n../src\n",Encoding.ASCII);
            Directory.CreateDirectory(Path.Combine(runtime,"Lib","site-packages"));
            var start=new ProcessStartInfo(Path.Combine(runtime,"python.exe"),"-I -B install.py"+(gpu?" --gpu":""));
            start.WorkingDirectory=stage;
            start.UseShellExecute=false;
            start.CreateNoWindow=true;
            start.RedirectStandardOutput=start.RedirectStandardError=true;
            start.EnvironmentVariables["PYTHONUTF8"]="1";
            using(var proc=new Process()) {
                proc.StartInfo=start;
                var errors=new StringBuilder();
                proc.ErrorDataReceived+=(sender,e)=>{if(e.Data!=null) errors.AppendLine(e.Data);};
                proc.Start(); proc.BeginErrorReadLine();
                string line;
                int progress=18;
                while((line=proc.StandardOutput.ReadLine())!=null) report(Math.Min(90,progress+=7),line);
                proc.WaitForExit();
                if(proc.ExitCode!=0) {
                    string detail=errors.ToString();
                    throw new IOException("Installation stopped. Check your connection and storage, then retry or choose CPU.\n"+
                        detail.Substring(Math.Max(0,detail.Length-950)));
                }
            }
            if(!File.Exists(Path.Combine(stage,"manifest.json"))) throw new IOException("Installation did not finish.");
            report(94,"Finishing verified installation...");
            var paths=new List<string>{Folder};
            foreach(string p in Directory.GetFileSystemEntries(stage,"*",SearchOption.AllDirectories)) paths.Add(p.Substring(stage.Length+1));
            File.WriteAllLines(Path.Combine(stage,Receipt),paths);
            Directory.Move(stage,path);
            moved=true;
            if(desktop!=null) {
                try{Shortcut(desktop,path,true);}
                catch(Exception e){report(100,"Installed. Shortcut unavailable: "+e.Message+" Open "+Path.Combine(path,Launcher));return;}
            }
            report(100,"Ready. Open "+Path.Combine(path,Launcher));
        } finally {
            if(!moved && Directory.Exists(stage)) Directory.Delete(stage,true);
        }
    }

    TextBox location=new TextBox();
    Label status=new Label();
    ProgressBar bar=new ProgressBar();
    CheckBox cpu=new CheckBox(), shortcut=new CheckBox(), terms=new CheckBox();
    Button install=new Button(), remove=new Button(), browse=new Button();
    bool available,busy;
    string desktop=Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
    void Put(Control c,string text,int x,int y,int w,int h) {
        c.Text=text; c.SetBounds(x,y,w,h); Controls.Add(c);
    }
    void Profile() {
        cpu.Text="Use CPU only";
        bool gpu=available&&!cpu.Checked;
        profile.Text=gpu?"CUDA selected   /   About 1.70 GB download   /   9 GB free":"CPU selected   /   About 430 MB download   /   4 GB free";
    }
    Label profile=new Label();
    void Progress(int n,string message) {
        BeginInvoke((Action)(()=>{bar.Value=n;status.Text=message;}));
    }
    void Run(bool uninstall) {
        string parent=location.Text.Trim(), dest;
        try {dest=Target(parent);} catch(Exception e) {MessageBox.Show(e.Message);return;}
        if(uninstall && MessageBox.Show("Close Online Studio first. Remove installed software and its shortcut from\n"+dest+"?\nAdditional files and personal settings stay in place.",Product,MessageBoxButtons.YesNo,MessageBoxIcon.Question)!=DialogResult.Yes)return;
        bool gpu=available&&!cpu.Checked;
        string link=shortcut.Checked?desktop:null;
        Busy(true);
        var worker=new Thread(new ThreadStart(delegate{
            try {
                if(uninstall){Progress(20,"Checking installation record...");Remove(parent,desktop);Progress(100,"Online installation removed. Personal files are preserved.");}
                else Install(parent,gpu,link,Progress);
            } catch(Exception e){
                Progress(0,"Stopped. Close any running copy and retry. You can change the drive or use CPU only.");
                BeginInvoke((Action)(()=>MessageBox.Show(this,e.Message,Product,MessageBoxButtons.OK,MessageBoxIcon.Warning)));
            } finally { BeginInvoke((Action)(()=>Busy(false))); }
        }));
        worker.SetApartmentState(ApartmentState.STA); worker.Start();
    }
    void Busy(bool value) {
        busy=value;
        location.Enabled=remove.Enabled=browse.Enabled=shortcut.Enabled=terms.Enabled=!busy;
        cpu.Enabled=available&&!busy;
        install.Enabled=terms.Checked&&!busy;
    }
    Setup(){
        Text="DSP Facial Studio  |  Online Setup 0.1.0";
        Icon=Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        Font=new Font("Segoe UI",10);
        AutoScaleDimensions=new SizeF(96,96); AutoScaleMode=AutoScaleMode.Dpi;
        ClientSize=new Size(626,492); FormBorderStyle=FormBorderStyle.FixedDialog;
        StartPosition=FormStartPosition.CenterScreen; MaximizeBox=false;
        var heading=new Label{Font=new Font("Segoe UI",17,FontStyle.Bold),ForeColor=Color.FromArgb(12,75,92)};
        Put(heading,"DSP Facial Studio",24,16,560,38);
        Put(new Label(),"Noncommercial use   /   Windows x64   /   Installs for your account",26,60,585,25);
        Put(new Label(),"Choose a parent folder. Setup creates  "+Folder+"  inside it.",26,98,584,25);
        Put(location,Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"Programs"),26,126,468,30);
        if(!Directory.Exists(location.Text))location.Text=Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        Put(browse,"Browse...",502,123,98,32);
        browse.Click+=(s,e)=>{using(var dlg=new FolderBrowserDialog{SelectedPath=location.Text,Description="Select a local folder or drive for Studio"})if(dlg.ShowDialog()==DialogResult.OK)location.Text=dlg.SelectedPath;};
        string why; available=Gpu(out why);
        Put(new Label(),why,26,172,570,24);
        Put(cpu,"",26,197,130,28);
        Put(profile,"",164,201,446,28);
        cpu.Checked=!available;
        cpu.CheckedChanged+=(s,e)=>Profile(); Profile();
        Put(shortcut,"Create a desktop shortcut",26,230,553,26); shortcut.Checked=true;
        var details=new LinkLabel();
        Put(details,"Setup details, publishers and license terms",26,269,565,25);
        details.LinkClicked+=(s,e)=>{
            using(var dialog=new Form{Text="What Setup downloads",Size=new Size(670,470),StartPosition=FormStartPosition.CenterParent})
            using(var reader=new StreamReader(Assembly.GetExecutingAssembly().GetManifestResourceStream("Details"))){
                var box=new RichTextBox{ReadOnly=true,Text=reader.ReadToEnd(),Dock=DockStyle.Fill,Font=Font,BackColor=Color.White};
                box.LinkClicked+=(sender,args)=>{if(args.LinkText.StartsWith("https://"))Process.Start(new ProcessStartInfo(args.LinkText){UseShellExecute=true});};
                dialog.Controls.Add(box); dialog.ShowDialog(this);
            }
        };
        Put(terms,"I accept the project license and applicable third-party terms.",26,295,575,28);
        terms.CheckedChanged+=(s,e)=>Busy(false);
        Put(bar,"",26,340,574,12); Put(status,"Ready. No camera access or driver installation during setup.",26,362,580,67);
        Put(remove,"Uninstall...",26,438,124,36);Put(install,"Install",460,438,140,36);
        install.Click+=(s,e)=>Run(false);remove.Click+=(s,e)=>Run(true);
        FormClosing+=(s,e)=>{if(busy){e.Cancel=true;status.Text="Please wait for setup to finish before closing.";}};Busy(false);
    }
    [STAThread]
    static void Main() {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        try { Application.Run(new Setup()); }
        catch(Exception e){MessageBox.Show(e.Message,Product,MessageBoxButtons.OK,MessageBoxIcon.Error);}
    }
}
