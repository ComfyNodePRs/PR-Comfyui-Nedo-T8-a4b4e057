"""Assemble separate local Windows and ComfyUI releases."""

import argparse
import json
import os
from pathlib import Path
import shutil
import site
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo")


def common(destination, *, node=False):
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / "nedo", destination / "nedo", ignore=shutil.ignore_patterns(
        "__pycache__", "*.pyc", *(("train",) if node else ()),
    ))
    shutil.copytree(ROOT / "examples" / "configs", destination / "examples" / "configs", ignore=SKIP)
    for filename in ("config.yaml", "LICENSE", "NOTICE"):
        shutil.copy2(ROOT / filename, destination / filename)


def make_workflow(folder, preset, label, *, overrides=None, disable_cuda_graph=False, encode_video=False):
    definitions = [
        (1, "NeDOLoadWeights", "加载权重", [], [("NEDO_WEIGHTS", [1])], ["weights_500000.pt"]),
        (2, "NeDOLoadScene", "场景配置", [], [("NEDO_SCENE", [2])],
         [preset, "", "", json.dumps(overrides or {}, ensure_ascii=False), disable_cuda_graph]),
        (3, "NeDOSimulate", "NeDO 仿真", [("weights", "NEDO_WEIGHTS", 1), ("scene", "NEDO_SCENE", 2)],
         [("rollout", [3, 4]), ("result_json", [])], []),
        (4, "NeDOPreview", "预览帧", [("rollout", "NEDO_ROLLOUT", 3)], [("IMAGE", [5])], [0, 1, 512]),
        (5, "NeDOExport", "导出轨迹", [("rollout", "NEDO_ROLLOUT", 4)], [("npz", []), ("mp4", [])],
         [encode_video]),
        (6, "PreviewImage", "查看预览", [("images", "IMAGE", 5)], [], []),
    ]
    layout = [[40, 60], [40, 205], [370, 90], [695, 60], [695, 280], [1020, 60]]
    types = {"rollout": "NEDO_ROLLOUT", "result_json": "STRING", "npz": "STRING", "mp4": "STRING"}
    nodes = []
    for index, kind, title, inputs, outputs, widgets in definitions:
        nodes.append({
            "id": index, "type": kind, "title": title, "pos": layout[index - 1], "size": [280, 110],
            "flags": {}, "order": index - 1, "mode": 0,
            "inputs": [{"name": name, "type": datatype, "link": link} for name, datatype, link in inputs],
            "outputs": [{"name": name, "type": types.get(name, name), "links": links} for name, links in outputs],
            "widgets_values": widgets, "properties": {"Node name for S&R": kind,
                **({"cnr_id": "nedo-t8", "ver": version()} if kind.startswith("NeDO") else {})},
        })
    workflow = {
        "last_node_id": 6, "last_link_id": 5, "nodes": nodes,
        "links": [[1, 1, 0, 3, 0, "NEDO_WEIGHTS"], [2, 2, 0, 3, 1, "NEDO_SCENE"],
                  [3, 3, 0, 4, 0, "NEDO_ROLLOUT"], [4, 3, 0, 5, 0, "NEDO_ROLLOUT"],
                  [5, 4, 0, 6, 0, "IMAGE"]], "groups": [], "config": {}, "extra": {}, "version": 0.4,
    }
    (folder / (label + ".json")).write_text(json.dumps(workflow, ensure_ascii=False, indent=2), encoding="utf-8")


def version():
    import tomllib
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


def update_files():
    from desktop.updates import MANIFEST, manifest
    files = {p.relative_to(ROOT).as_posix(): p.read_bytes()
             for folder in ("nedo", "desktop") for p in (ROOT / folder).rglob("*")
             if p.is_file() and p.suffix in {".py", ".js", ".css", ".html"}}
    for name in ("LICENSE", "NOTICE", "tools/import_assets.py", "prepare_data.py", "train.py", "infer.py", "render.py"):
        files[name] = (ROOT / name).read_bytes()
    files["README.md"] = (ROOT / "docs/Windows.md").read_bytes()
    record = manifest(files, version())
    if record["files"].keys() != files.keys():
        raise ValueError("更新包中有未登记的程序文件")
    files[MANIFEST] = json.dumps(record, indent=2, sort_keys=True).encode()
    return files


def update_release(destination):
    from desktop.updates import digest, unpack
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "x", compression=ZIP_DEFLATED) as z:
        for name, data in update_files().items():
            z.writestr(name, data)
    data = destination.read_bytes()
    unpack(data, digest(data), version())


def write_workflows(workflows):
    workflows.mkdir(exist_ok=True)
    for preset, label in (("sphere", "sphere"), ("beam-stiffness-ratio", "tetrahedral-beam"), ("rumba", "stitched-garment")):
        make_workflow(workflows, preset, label)
    make_workflow(workflows, "basketball", "basketball", overrides={"solver": {"iterations": 30}},
                  disable_cuda_graph=True, encode_video=True)


def node_release(destination):
    common(destination, node=True)
    for name in ("__init__.py", "nodes.py"):
        shutil.copy2(ROOT / "comfy_nodes" / name, destination / name)
    for name in ("requirements.txt", "README.md", "README_EN.md", "pyproject.toml"):
        shutil.copy2(ROOT / name, destination / name)
    write_workflows(destination / "example_workflows")
    # Keep the original paths available for existing users of the ZIP.
    shutil.copytree(destination / "example_workflows", destination / "workflows")


def portable_release(destination, local_assets, runtime_from=None):
    if sys.platform != "win32" or sys.prefix == sys.base_prefix:
        raise RuntimeError("Run the Windows build using the prepared virtual environment")
    common(destination)
    for name in ("desktop",):
        shutil.copytree(ROOT / name, destination / name, ignore=SKIP)
    (destination / "tools").mkdir()
    shutil.copy2(ROOT / "tools" / "import_assets.py", destination / "tools" / "import_assets.py")
    for name in ("launch-nedo.cmd", "infer.py", "render.py", "prepare_data.py", "train.py", "train.yaml"):
        shutil.copy2(ROOT / name, destination / name)
    shutil.copy2(ROOT / "docs/Windows.md", destination / "README.md")
    for name, content in update_files().items():
        (destination / name).write_bytes(content)
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET" / "Framework64" / "v4.0.30319" / "csc.exe"
    if compiler.is_file():
        subprocess.run([str(compiler), "/nologo", "/target:winexe", "/codepage:65001",
                        f"/out:{destination / 'NeDO.exe'}", str(ROOT / "desktop" / "Launcher.cs")], check=True)
    if runtime_from:
        source = runtime_from.resolve()
        if not (source / "runtime/python.exe").is_file() or not (source / "runtime-lock.txt").is_file():
            raise ValueError("请指定带有 runtime 和 runtime-lock.txt 的已验证整合包目录")
        shutil.copytree(source / "runtime", destination / "runtime", ignore=SKIP)
        shutil.copy2(source / "runtime-lock.txt", destination / "runtime-lock.txt")
    else:
        copy_environment(destination)
    if local_assets:
        for name in ("weights", "examples"):
            source = ROOT / "assets" / name
            if source.is_dir():
                shutil.copytree(source, destination / "assets" / name)
    (destination / "assets" / "weights").mkdir(parents=True, exist_ok=True)


def copy_environment(destination):
    runtime = destination / "runtime"
    runtime.mkdir()
    base = Path(sys.base_prefix)
    for source in base.iterdir():
        if source.is_file() and (source.suffix.lower() in {".dll", ".exe"} or source.name.startswith("LICENSE")):
            shutil.copy2(source, runtime / source.name)
    for name in ("DLLs", "Lib", "include", "libs", "tcl"):
        source = base / name
        if source.is_dir():
            shutil.copytree(source, runtime / name, ignore=shutil.ignore_patterns("site-packages", "__pycache__", "test"))
    packages = next(Path(path) for path in site.getsitepackages() if path.lower().endswith("site-packages"))
    shutil.copytree(packages, runtime / "Lib" / "site-packages", ignore=SKIP)
    lock = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"], text=True)
    (destination / "runtime-lock.txt").write_text(lock, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("node", "portable", "update"))
    parser.add_argument("destination", type=Path)
    parser.add_argument("--local-assets", action="store_true", help="Copy local research assets for the same user")
    parser.add_argument("--runtime-from", type=Path, help="Reuse a verified portable runtime and its matching lock file")
    args = parser.parse_args()
    destination = args.destination.resolve()
    if destination.exists():
        parser.error(f"Destination already exists: {destination}")
    if args.kind == "update":
        update_release(destination)
    elif args.kind == "node":
        node_release(destination)
    else:
        portable_release(destination, args.local_assets, args.runtime_from)
    print(destination)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
