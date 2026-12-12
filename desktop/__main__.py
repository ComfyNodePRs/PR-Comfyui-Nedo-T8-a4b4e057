"""Serve the desktop workbench on a private loopback port."""

if __name__ == "__main__":
    # Apply staged files before importing the application or CUDA modules.
    from .updates import session
    with session() as update_message:
        from .__main__ import main
        main(update_message)
    raise SystemExit(0)

import argparse
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import mimetypes
import os
from pathlib import Path
import re
import secrets
from shutil import copyfileobj
import subprocess
import sys
from tempfile import TemporaryFile
from threading import Lock, RLock, Thread
import time
from urllib.parse import parse_qs, urlsplit
import uuid
import webbrowser

from nedo.config import load_inference_network
from nedo.files import FileBatch
from nedo.resources import PREFERRED_WEIGHT, PRESETS, ROOT, parse_overrides, scene_inputs, scene_plan, validate_render
from .worker import _failure_status, checkpoint_step, write_status


STATIC = Path(__file__).with_name("static")
JOB_ID = re.compile(r"[a-f0-9]{32}")
KINDS = ("simulate", "prepare", "train", "render", "import", "inspect")
FILES = {
    "work.log": "work.log", "training.yaml": "training.yaml", "prepared.yaml": "prepared.yaml",
    "rollout.mp4": "rollout.mp4", "rollout.npz": "result/rollout.npz",
    "preview.png": "preview.png",
    "result.json": "result/result.json", "metrics.jsonl": "result/metrics.jsonl",
    "plan.yaml": "result/plan.yaml", "train.jsonl": "result/train.jsonl", "checkpoint.pt": "result/checkpoint.pt",
    "training-data.json": "training-data.json",
}


@contextmanager
def _download(path):
    # Windows will refuse to replace an open checkpoint. Release the original
    # before writing headers so the browser cannot hold up the next save.
    if path.name == "checkpoint.pt":
        with TemporaryFile() as snapshot:
            with path.open("rb") as source:
                copyfileobj(source, snapshot, length=1 << 20)
            snapshot.seek(0)
            yield snapshot
    else:
        with path.open("rb") as source:
            yield source


def _try_lock(handle):
    # Only byte 32 is locked. Other workbench processes can read the 32-byte job ID.
    handle.seek(32)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, PermissionError):
        return False
    return True


class Workbench:
    def __init__(self, output):
        self.output = Path(output).expanduser().resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.token = secrets.token_urlsafe(32)
        self.lock = RLock()
        self.preview_lock = Lock()
        self.process = None
        self.active = None
        self._active_request = None
        self._lease = None
        self._lease_path = self.output / ".nedo-job.lock"
        self.exiting = False
        self.preferences_file = self.output / "preferences.json"
        self.updater = None

    def _read_preferences(self):
        try:
            saved = json.loads(self.preferences_file.read_text(encoding="utf-8-sig"))
            return {
                form: {k: v for k, v in fields.items() if isinstance(v, str) and k != "trusted_sources"}
                for form, fields in saved.items()
                if form in ("simulation-form", "training-form") and isinstance(fields, dict)
            } if isinstance(saved, dict) else {}
        except (FileNotFoundError, ValueError):
            return {}

    @property
    def preferences(self):
        try:
            return self._read_preferences()
        except OSError:
            return {}

    def save_preferences(self, form, values):
        # Different workbench processes may be writing different forms at once.
        # Hold a separate lock only while merging their most recent edits.
        with (self.output / ".nedo-preferences.lock").open("a+b", buffering=0) as lock:
            for _ in range(100):
                if _try_lock(lock):
                    break
                time.sleep(.02)
            else:
                raise ValueError("其他窗口正在保存设置，请稍后重试")
            data = {**self._read_preferences(), form: values}
            with FileBatch() as files:
                files.stage(self.preferences_file).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                files.commit()

    def running_job(self):
        if self.active is not None or not self._lease_path.exists():
            return self.active
        with self._lease_path.open("r+b", buffering=0) as handle:
            if _try_lock(handle):
                return None
            handle.seek(0)
            name = handle.read(32).decode("ascii", errors="ignore")
        return self.output / name if JOB_ID.fullmatch(name) else None

    def _claim(self, job):
        self._lease_path.touch(exist_ok=True)
        lease = self._lease_path.open("r+b", buffering=0)
        try:
            if not _try_lock(lease):
                raise ValueError("此输出目录已有任务运行，请等待或先停止当前任务")
            lease.seek(0)
            lease.write(job.name.encode("ascii"))
            return lease
        except BaseException:
            lease.close()
            raise

    def _wait_worker(self, process):
        process.wait()
        self.refresh()

    def refresh(self):
        with self.lock:
            self._refresh_locked()

    def _refresh_locked(self):
        if self.process is not None and self.process.poll() is not None:
            try:
                try:
                    status = self.read(self.active, "status.json")
                except (OSError, ValueError):
                    status = {}
                if status.get("state") not in ("complete", "cancelled", "failed") and self.active.is_dir():
                    _failure_status(self.active, "failed", f"子进程退出，代码 {self.process.returncode}")
            finally:
                self.process = self.active = self._active_request = None
                if self._lease is not None:
                    self._lease.close()
                    self._lease = None

    @staticmethod
    def read(job, name):
        value = json.loads((job / name).read_text(encoding="utf-8-sig"))
        if not isinstance(value, dict):
            raise ValueError(f"任务文件格式错误 · {name}")
        json.dumps(value, allow_nan=False)
        return value

    def path(self, job_id):
        if not isinstance(job_id, str) or not JOB_ID.fullmatch(job_id):
            raise ValueError("无效的任务编号")
        job = self.output / job_id
        if not (job / "request.json").is_file():
            raise FileNotFoundError("找不到任务")
        return job

    def describe(self, job, *, running=None):
        running = self.active if running is None else running
        try:
            request = self._active_request if job == self.active and self._active_request else self.read(job, "request.json")
            if request.get("kind") not in KINDS or not isinstance(request.get("options"), dict):
                raise ValueError("任务请求格式错误")
        except (OSError, ValueError):
            if job != running:
                raise
            # A different window can still stop a worker whose request is unreadable.
            request = {"kind": "train" if (job / "training.yaml").is_file() else "unknown", "options": {}}
        if request["kind"] == "simulate":
            options = dict(request["options"])
            for key in ("config", "preset"):
                if not isinstance(options.get(key), str):
                    options.pop(key, None)
            request = {**request, "options": options}
        try:
            status = self.read(job, "status.json")
            if status.get("state") not in ("complete", "cancelled", "failed", "running"):
                raise ValueError("无效的任务状态")
        except (OSError, ValueError):
            status = {"state": "interrupted", "message": "状态文件损坏或缺失，可打开目录检查已保存的结果。"}
        if job == running and status["state"] != "running":
            status = {**status, "state": "running", "phase": "正在释放运行资源"}
        elif status["state"] == "running" and job != running:
            status = {**status, "state": "interrupted", "message": "上一次进程已结束。显示最后一次上报的进度。"}
            status.pop("stopping", None)
        inventory = status.get("inventory")
        if (request["kind"] != "inspect" or not isinstance(inventory, dict)
                or not isinstance(inventory.get("garment_missing"), list)
                or not isinstance(inventory.get("smpl_models"), dict)
                or not isinstance(inventory.get("ccraft"), list)
                or not all(isinstance(item, dict) for item in inventory["ccraft"])):
            status.pop("inventory", None)
        files = [name for name, rel in FILES.items() if (job / rel).is_file()]
        if "rollout.npz" in files and "result.json" not in files:
            files.remove("rollout.npz")
        status["can_render"] = "rollout.npz" in files and "plan.yaml" in files
        weights = sorted((file for file in (job / "result").glob("weights_*.pt")
                          if file.is_file() and re.fullmatch(r"weights_[0-9]+\.pt", file.name)),
                         key=lambda file: int(file.stem[8:]))
        status.pop("checkpoint_step", None)
        status.pop("checkpoint_warning", None)
        if "checkpoint.pt" in files:
            # Do not deserialize large training state on every history refresh.
            if (job / "result/checkpoint-info.json").exists():
                step = checkpoint_step(job / FILES["checkpoint.pt"])
                if step is None:
                    weights = []
                    status["checkpoint_warning"] = "断点与步数记录不匹配，无法自动选择对应权重，请检查任务目录。"
                else:
                    status["checkpoint_step"] = step
                    weights = [w for w in weights if w.name == f"weights_{step:06d}.pt"]
                    if not weights:
                        status["checkpoint_warning"] = f"未找到第 {step} 步对应的推理权重，可从断点继续训练。"
        if weights:
            files.append(weights[-1].name)
            status["weights"] = str(weights[-1])
        else:
            status.pop("weights", None)
        if "checkpoint.pt" in files:
            status["checkpoint"] = str(job / FILES["checkpoint.pt"])
            status["config_path"] = str(job / "training.yaml") if "training.yaml" in files else ""
        else:
            status.pop("checkpoint", None)
        if request["kind"] == "prepare":
            status["config_path"] = str(job / "prepared.yaml") if "prepared.yaml" in files else ""
        if job == running and (job / "stop").is_file():
            status["stopping"] = True
        return {**status, "id": job.name, "directory": str(job), "files": files, "request": request}

    def recent_jobs(self, limit=30):
        running = self.running_job()
        entries = [(True, 0, running)] if running is not None else []
        for path in self.output.glob("*/request.json"):
            if path.parent == running or not JOB_ID.fullmatch(path.parent.name):
                continue
            try:
                entries.append((False, path.stat().st_mtime_ns, path.parent))
            except OSError:
                continue
        jobs = []
        for _, _, folder in sorted(entries, reverse=True):
            try:
                jobs.append(self.describe(folder, running=running))
            except (OSError, ValueError, TypeError, KeyError):
                continue
            if len(jobs) == limit:
                break
        return jobs

    def check_scene(self, options, *, inspect_assets=True):
        if not isinstance(options, dict):
            raise ValueError("场景参数需要 JSON 对象")
        config, sequence, base = scene_inputs(options.get("preset", ""), options.get("config", ""),
                                             options.get("asset_root", ""), options.get("overrides"))
        if not options.get("weights") or not Path(options["weights"]).expanduser().is_file():
            raise FileNotFoundError("请选择有效的 NeDO 权重")
        load_inference_network(Path(options["weights"]).expanduser())
        if sequence and inspect_assets:
            from nedo.validation import load_recording, load_tet_mesh
            plan = scene_plan(config, options.get("overrides"))
            kind = plan.get("scene", {}).get("type")
            if kind in ("teapot", "squishy_ball"):
                load_tet_mesh(sequence, kind)
            else:
                load_recording(sequence, plan)
        return {"config": str(config), "sequence": str(sequence) if sequence else None, "base": str(base)}

    def create(self, kind, options):
        with self.lock:
            self.refresh()
            if self.exiting:
                raise ValueError("工作台正在退出")
            if self.process is not None:
                raise ValueError("有任务正在运行，请等待或停止当前任务")
            if kind not in KINDS or not isinstance(options, dict):
                raise ValueError("未知任务类型")
            if kind == "simulate":
                self.check_scene(options, inspect_assets=False)  # The worker validates while loading.
            if kind == "render":
                source = self.path(options["source"])
                if not all((source / FILES[name]).is_file() for name in ("rollout.npz", "result.json", "plan.yaml")):
                    raise ValueError("该仿真任务尚无可导出轨迹")
                render = options.get("render", {})
                if not isinstance(render, dict):
                    raise ValueError("导出配置需要对象")
                validate_render(render)
            if kind == "prepare" and options.get("trusted_sources") is not True:
                raise ValueError("请确认原始训练数据来自你信任的来源")
            job = self.output / uuid.uuid4().hex
            request = dict(kind=kind, options=options)
            lease = self._claim(job)
            try:
                job.mkdir()
                (job / "request.json").write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")
                write_status(job, {"state": "running", "phase": "启动"})
                with (job / "work.log").open("wb") as log:
                    self.process = subprocess.Popen(
                        [sys.executable, "-X", "utf8", "-u", "-m", "desktop.worker", str(job)],
                        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                        env={**({"OMP_NUM_THREADS": "4", "PYTORCH_ALLOC_CONF": "expandable_segments:True"}
                                if kind == "train" else {}), **os.environ, "PYTHONUTF8": "1"},
                    )
            except BaseException as error:
                lease.close()
                if (job / "request.json").is_file():
                    write_status(job, {"state": "failed", "message": f"启动子进程失败 · {error}"})
                raise
            self._lease = lease
            self.active = job
            self._active_request = request
            Thread(target=self._wait_worker, args=(self.process,), daemon=True).start()
            return self.describe(job)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send_json(self, body, status=200):
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def send_file(self, path, *, attachment=False):
        with _download(path) as handle:
            Handler._send_open_file(self, path, handle, attachment)

    def _send_open_file(self, path, handle, attachment):
        size = os.fstat(handle.fileno()).st_size
        bounds = self.headers.get("Range", "").strip()
        start, end = 0, size - 1
        match = re.fullmatch(r"bytes=([0-9]*)-([0-9]*)", bounds)
        if match and any(match.groups()):
            lower, upper = match.groups()
            start = int(lower) if lower else max(0, size - int(upper))
            end = min(end, int(upper)) if lower and upper else end
            if not 0 <= start <= end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        else:
            bounds = ""
        self.send_response(206 if bounds else 200)
        self.send_header("Content-Length", str(end - start + 1))
        known = {".js": "text/javascript", ".css": "text/css", ".mp4": "video/mp4"}
        self.send_header("Content-Type", known.get(path.suffix) or mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("X-Content-Type-Options", "nosniff")
        if bounds:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        if attachment:
            self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
        self.end_headers()
        handle.seek(start)
        remaining = end - start + 1
        while remaining:
            data = handle.read(min(remaining, 1 << 20))
            if not data:
                break
            self.wfile.write(data)
            remaining -= len(data)

    def send_rollout_preview(self, app, job_id, index=None):
        from nedo.renderer import rollout_frames, rollout_timing

        folder = app.path(job_id) / "result"
        if not (folder / "result.json").is_file():
            raise ValueError("此任务还没有可查看的轨迹")
        steps, times = rollout_timing(folder)
        if index is None:
            return self.send_json({"steps": steps, "times": times})
        if not 0 <= index < len(steps):
            raise ValueError("帧号超出轨迹范围")

        from PIL import Image

        with app.preview_lock, BytesIO() as buffer:
            with rollout_frames(folder, {"resolution": [640, 480]}, frame_indices=[index]) as (image, *_):
                Image.fromarray(image(0)).save(buffer, format="PNG")
            payload = buffer.getvalue()
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Cache-Control", "private, max-age=300")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def handle_route(self, method):
        app = self.server.app
        target = urlsplit(self.path)
        route = target.path
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
            self.send_json({"error": "无效的访问地址"}, 403)
            return
        if method == "GET" and route in ("/", "/app.js", "/style.css"):
            return self.send_file(STATIC / ("index.html" if route == "/" else route[1:]))
        query = parse_qs(target.query)
        token = self.headers.get("X-NeDO-Token") or query.get("key", [""])[0]
        if not secrets.compare_digest(token, app.token):
            return self.send_json({"error": "会话已失效，请使用启动器重新打开"}, 403)

        if method == "GET" and route == "/api/info":
            limit = int(query.get("limit", ["30"])[0])
            if limit < 1:
                raise ValueError("需要正整数的历史任务数量")
            with app.lock:
                app.refresh()
                jobs = app.recent_jobs(limit + 1)
                response = dict(
                    presets=sorted(path.stem for path in PRESETS.glob("*.yaml")),
                    weights=[str(path) for path in sorted((ROOT / "assets" / "weights").glob("*.pt"),
                                                         key=lambda path: (path.name != PREFERRED_WEIGHT, path.name))],
                    output=str(app.output), preferences=app.preferences,
                    updates=app.updater.status() if app.updater else None,
                    jobs=jobs[:limit], more_jobs=len(jobs) > limit,
                )
            return self.send_json(response)
        if method == "GET" and route.startswith("/api/rollout/"):
            parts = route.split("/")
            if len(parts) not in (4, 5):
                raise ValueError("无效的轨迹路径")
            return self.send_rollout_preview(app, parts[3], int(parts[4]) if len(parts) == 5 else None)
        if method == "GET" and route.startswith("/files/"):
            _, _, job_id, name = route.split("/", 3)
            job = app.path(job_id)
            if name.startswith("weights_") and name[8:-3].isdigit() and name.endswith(".pt"):
                relative = "result/" + name
            else:
                relative = FILES[name]
            return self.send_file(job / relative, attachment=(name not in ("rollout.mp4", "preview.png")))
        if method != "POST":
            return self.send_json({"error": "找不到页面"}, 404)
        length = int(self.headers.get("Content-Length", 0))
        if length < 1 or length > 256 * 1024:
            raise ValueError("无效的请求大小")
        data = json.loads(self.rfile.read(length))
        if not isinstance(data, dict):
            raise ValueError("请求需要 JSON 对象")
        json.dumps(data, allow_nan=False)
        if route == "/api/scene" or (route == "/api/jobs" and data.get("kind") == "simulate"):
            options = data if route == "/api/scene" else data.get("options")
            if isinstance(options, dict) and "overrides_json" in options:
                if "overrides" in options:
                    raise ValueError("仿真覆盖参数只能指定一次")
                options["overrides"] = parse_overrides(
                    options.pop("overrides_json"), options.pop("disable_cuda_graph", False))
        if route == "/api/jobs":
            return self.send_json(app.create(data["kind"], data.get("options", {})), 201)
        if route == "/api/scene":
            return self.send_json(app.check_scene(data))
        if route == "/api/updates":
            if app.updater is None:
                raise ValueError("仅独立整合包支持程序更新")
            if "auto" in data:
                app.updater.configure(data["auto"])
            else:
                app.updater.check(manual=True)
            return self.send_json(app.updater.status())
        if route == "/api/preferences":
            name = data["form"]
            values = data["values"]
            if name not in ("simulation-form", "training-form") or not isinstance(values, dict):
                raise ValueError("无效的工作区设置")
            values = {key: value for key, value in values.items()
                      if isinstance(value, str) and key != "trusted_sources"}
            app.save_preferences(name, values)
            return self.send_json({"ok": True})
        if route == "/api/pick":
            mode = data.get("mode")
            if mode not in ("folder", "weights", "yaml", "zip"):
                raise ValueError("无效的文件选择类型")
            pick = subprocess.run(
                [sys.executable, "-X", "utf8", "-m", "desktop.pick", mode],
                cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                check=False,
            )
            if pick.returncode:
                raise ValueError("无法打开本机文件选择器。仍可粘贴绝对路径。")
            return self.send_json({"path": pick.stdout.rstrip("\r\n")})
        if route == "/api/stop":
            with app.lock:
                app.refresh()
                running = app.running_job()
                if running is None or data["id"] != running.name:
                    raise ValueError("该任务已停止")
                (running / "stop").touch()
        elif route == "/api/open":
            directory = app.path(data["id"]) if data.get("id") else app.output
            if os.name == "nt":
                os.startfile(directory)
            else:
                subprocess.Popen(["xdg-open", str(directory)])
        elif route == "/api/exit":
            with app.lock:
                app.refresh()
                if app.active is not None:
                    raise ValueError("当前有任务运行，请等待或保存并停止")
                app.exiting = True
            self.send_json({"ok": True})
            Thread(target=self.server.shutdown, daemon=True).start()
            return
        else:
            return self.send_json({"error": "找不到操作"}, 404)
        self.send_json({"ok": True})

    def handle_error_response(self, method):
        try:
            self.handle_route(method)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except (ValueError, TypeError, OSError, KeyError) as error:
            self.send_json({"error": str(error)}, 400)

    def do_GET(self):
        self.handle_error_response("GET")

    def do_POST(self):
        self.handle_error_response("POST")


def main(update_message=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--output", default=str(ROOT / "outputs"))
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.app = Workbench(args.output)
        if update_message is not None:
            from .updates import Updater
            try:
                server.app.updater = Updater(message=update_message)
            except (KeyError, OSError, TypeError, ValueError) as error:
                print(f"无法读取更新配置 · {error}", file=sys.stderr)
        url = f"http://127.0.0.1:{server.server_port}/#{server.app.token}"
        print(url, flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


