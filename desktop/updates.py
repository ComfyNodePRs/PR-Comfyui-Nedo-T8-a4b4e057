"""Verified application-only GitHub Releases updates for installed workbenches."""
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent.parent
REPO = "T8mars/Comfyui-Nedo-T8"
ASSET = "NeDO-Windows-update.zip"
MANIFEST = "desktop-release.json"
LIMIT = 16 * 1024 * 1024
API = f"https://api.github.com/repos/{REPO}/releases/latest"
_ALLOWED = re.compile(
    r"(?:(?:desktop|nedo)(?:/[a-zA-Z0-9_]+)+\.py|desktop/static/(?:app\.js|index\.html|style\.css)"
    r"|tools/import_assets\.py|(?:infer|train|prepare_data|render)\.py|README\.md|LICENSE|NOTICE)"
)


def version(value):
    if not isinstance(value, str) or not re.fullmatch(r"(?:0|[1-9]\d{0,5})(?:\.(?:0|[1-9]\d{0,5})){2}", value):
        raise ValueError("无效的整合包版本")
    return tuple(map(int, value.split(".")))


def digest(data):
    return sha256(data).hexdigest()


def manifest(paths, number):
    version(number)
    return {"version": number, "format": 1,
            "files": {name: digest(data) for name, data in sorted(paths.items()) if _ALLOWED.fullmatch(name)}}


def fetch(url, limit):
    req = Request(url, headers={"User-Agent": "T8star-NeDO-Updater", "Accept": "application/vnd.github+json"
                                if url == API else "application/octet-stream"})
    with urlopen(req, timeout=10) as response:
        if not response.geturl().startswith("https://"):
            raise ValueError("更新连接需要 HTTPS")
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("更新文件超出大小限制")
    return data


def latest():
    release = json.loads(fetch(API, 1024 * 1024))
    tag = release["tag_name"]
    if release.get("draft") or release.get("prerelease") or not tag.startswith("v"):
        raise ValueError("无法识别正式发布版本")
    version(tag[1:])
    url = f"https://github.com/{REPO}/releases/download/{tag}/{ASSET}"
    asset = next((a for a in release["assets"] if a.get("name") == ASSET), None)
    if not asset or asset.get("browser_download_url") != url:
        raise ValueError("本次发布没有整合包程序更新")
    checksum = asset.get("digest") or ""
    if not re.fullmatch("sha256:[a-f0-9]{64}", checksum):
        raise ValueError("GitHub 未提供 SHA-256 校验值")
    return tag[1:], url, checksum[7:]


def unpack(data, expected, number):
    if len(data) > LIMIT or digest(data) != expected:
        raise ValueError("更新包 SHA-256 校验失败")
    with ZipFile(BytesIO(data)) as z:
        names = z.namelist()
        if (len(names) > 512 or len({s.casefold() for s in names}) != len(names)
                or sum(f.file_size for f in z.infolist()) > LIMIT
                or any(s != MANIFEST and not _ALLOWED.fullmatch(s) for s in names)):
            raise ValueError("更新包包含异常文件")
        files = {n: z.read(n) for n in names}
    if not {MANIFEST, "desktop/__main__.py", "desktop/updates.py", "nedo/rollout.py"} <= files.keys():
        raise ValueError("更新包缺少必要程序文件")
    if json.loads(files[MANIFEST]) != manifest(files, number):
        raise ValueError("更新清单与版本或文件内容不一致")
    return files


def apply(root, data, expected, number):
    installed = json.loads((root / MANIFEST).read_bytes())
    if installed["format"] != 1 or version(number) <= version(installed["version"]):
        raise ValueError("更新版本不适用")
    files = unpack(data, expected, number)
    if not installed["files"].keys() <= files.keys():
        raise ValueError("程序结构发生变化，请安装完整新版")
    changed = []
    for name, content in files.items():
        path = root / name
        if path.resolve() != path or not path.resolve().is_relative_to(root):
            raise ValueError(f"程序文件路径异常 · {name}")
        current = digest(path.read_bytes()) if path.exists() else None
        if current == digest(content):
            continue
        if name != MANIFEST and current is not None and current != installed["files"].get(name):
            raise ValueError(f"已保留本地修改 · {name}")
        if name != MANIFEST:
            changed.append(name)
    # Publish metadata last. Backups survive both a successful update and rollback.
    changed.append(MANIFEST)
    cache = root / ".nedo-updates"
    cache.mkdir(exist_ok=True)
    backup = cache / ("backup-" + installed["version"])
    with TemporaryDirectory(dir=cache) as temp:
        staged = Path(temp)
        for name in changed:
            src = root / name
            dest = staged / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(files[name])
            if src.exists():
                original = backup / name
                original.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, original)
        replaced = []
        try:
            for name in changed:
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                existed = target.exists()
                (staged / name).replace(target)
                replaced.append((name, existed))
        except BaseException:
            for name, existed in reversed(replaced):
                if existed:
                    shutil.copy2(backup / name, root / name)
                else:
                    (root / name).unlink(missing_ok=True)
            raise


def _save(path, content):
    with TemporaryDirectory(dir=path.parent) as directory:
        temp = Path(directory) / "data"
        temp.write_bytes(content)
        temp.replace(path)


@contextmanager
def session(root=ROOT):
    """Hold a shared session slot. Apply pending files only in the first session."""
    if not (root / MANIFEST).is_file():
        yield None
        return
    cache = root / ".nedo-updates"
    lock = None
    message = ""
    try:
        cache.mkdir(exist_ok=True)
        if cache.resolve() != cache:
            raise ValueError("更新目录路径异常")
        lock = (cache / "running.lock").open("a+b", buffering=0)
        if os.name == "nt":
            import msvcrt
            # Installation owns the whole range. Other active instances own
            # one byte each until they exit, including after the first closes.
            def reserve(offset, count):
                lock.seek(offset)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, count)
            for slot in range(256):
                try:
                    reserve(slot, 1)
                    break
                except OSError:
                    continue
            else:
                raise RuntimeError("程序正在更新，请稍后重新启动。")
            first = slot == 0
            if first:
                try:
                    reserve(1, 255)
                except OSError:
                    first = False
        else:
            import fcntl
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                first = True
            except BlockingIOError:
                fcntl.flock(lock, fcntl.LOCK_SH)
                first = False
        try:
            pending = cache / "pending.json"
            if first and pending.exists():
                info = json.loads(pending.read_bytes())
                if info.get("manual") or not (cache / "disabled").exists():
                    apply(root, (cache / "pending.zip").read_bytes(), info["sha256"], info["version"])
                    pending.unlink()
                    (cache / "pending.zip").unlink(missing_ok=True)
                    message = "程序更新已安装"
        except Exception as error:
            message = f"未安装更新 · {error}"
        finally:
            if first and os.name == "nt":
                lock.seek(1)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 255)
            elif first:
                fcntl.flock(lock, fcntl.LOCK_SH)
    except (OSError, ValueError):
        message = None
    try:
        yield message
    finally:
        if lock:
            lock.close()


class Updater:
    def __init__(self, root=ROOT, message=""):
        self.root = root
        self.cache = root / ".nedo-updates"
        self.mutex = Lock()
        self.busy = False
        self.message = message
        self.number = json.loads((root / MANIFEST).read_bytes())["version"]
        version(self.number)
        if not message and self.auto:
            self.check()

    @property
    def auto(self):
        return not (self.cache / "disabled").exists()

    def status(self):
        return dict(version=self.number, auto=self.auto, busy=self.busy, message=self.message)

    def configure(self, enabled):
        if type(enabled) is not bool:
            raise ValueError("需要自动更新开关")
        if enabled:
            (self.cache / "disabled").unlink(missing_ok=True)
            self.check()
        else:
            (self.cache / "disabled").touch()
            self.message = "已关闭自动更新"

    def check(self, manual=False):
        with self.mutex:
            if self.busy:
                return
            self.busy = True
            self.message = "正在检查更新…"
        Thread(target=self._check, args=(manual,), daemon=True).start()

    def _check(self, manual):
        try:
            number, url, expected = latest()
            if version(number) <= version(self.number):
                self.message = "已是最新版本"
                return
            self.message = f"正在下载 v{number}…"
            data = fetch(url, LIMIT)
            unpack(data, expected, number)
            if not manual and not self.auto:
                return
            info = dict(version=number, sha256=expected, manual=manual)
            _save(self.cache / "pending.zip", data)
            _save(self.cache / "pending.json", json.dumps(info).encode())
            self.message = f"v{number} 已就绪，退出所有窗口后重新启动安装"
        except Exception as error:
            self.message = f"更新检查失败 · {str(error)[:120]}，可继续使用当前版本"
        finally:
            if not manual and not self.auto:
                self.message = "已关闭自动更新"
            with self.mutex:
                self.busy = False

