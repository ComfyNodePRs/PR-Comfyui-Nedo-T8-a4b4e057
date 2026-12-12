using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

internal static class Launcher
{
    [STAThread]
    private static void Main()
    {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        try
        {
            string python = Path.Combine(root, "runtime", "python.exe");
            if (!File.Exists(python))
                throw new FileNotFoundException("整合包缺少 runtime\\python.exe。请完整解压后再启动。", python);

            var start = new ProcessStartInfo(python, "-X utf8 -m desktop --no-browser");
            start.WorkingDirectory = root;
            start.UseShellExecute = false;
            start.CreateNoWindow = true;
            start.RedirectStandardOutput = true;
            start.RedirectStandardError = true;
            start.EnvironmentVariables.Remove("PYTHONHOME");
            start.EnvironmentVariables.Remove("PYTHONPATH");
            start.EnvironmentVariables["PYTHONUTF8"] = "1";
            start.EnvironmentVariables["PYTHONNOUSERSITE"] = "1";
            start.EnvironmentVariables["PYVISTA_OFF_SCREEN"] = "true";

            using (Process app = Process.Start(start))
            {
                string address = app.StandardOutput.ReadLine();
                Uri uri;
                if (!Uri.TryCreate(address, UriKind.Absolute, out uri) || uri.Host != "127.0.0.1")
                    throw new InvalidOperationException("工作台未能启动。\n" + app.StandardError.ReadToEnd());
                Process.Start(address);
                app.BeginErrorReadLine();
                app.WaitForExit();
            }
        }
        catch (Exception error)
        {
            MessageBox.Show(error.Message, "NeDO", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
    }
}
