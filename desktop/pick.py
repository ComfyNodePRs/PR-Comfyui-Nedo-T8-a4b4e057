"""Open a native path dialog on request from the desktop workbench."""

import sys
import tkinter as tk
from tkinter import filedialog


def main():
    mode = sys.argv[1]
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        if mode == "folder":
            selected = filedialog.askdirectory(parent=root, title="请选择目录")
        else:
            filters = {"weights": [("NeDO 权重", "*.pt")], "yaml": [("YAML 配置", "*.yaml *.yml")],
                       "zip": [("本地数据包", "*.zip")]}[mode]
            selected = filedialog.askopenfilename(parent=root, title="请选择文件", filetypes=filters)
        print(selected)
    finally:
        root.destroy()


if __name__ == "__main__":
    main()
