"""Stage related output files on the destination filesystem."""

from contextlib import ExitStack
import os
from pathlib import Path
from shutil import copy2, rmtree
from tempfile import mkdtemp
import time


class FileBatch:
    """Publish only after preparation succeeds. Roll back files on a failed replacement."""

    def __init__(self):
        self._stack = ExitStack()
        self._folders = {}
        self._pending = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._stack.close()

    def stage(self, target):
        target = Path(target)
        if target in self._pending:
            raise ValueError(f"重复输出路径 · {target}")
        folder = target.parent
        if folder not in self._folders:
            folder.mkdir(parents=True, exist_ok=True)
            temp = Path(mkdtemp(dir=folder, prefix=".nedo-"))
            self._stack.callback(rmtree, temp)
            self._folders[folder] = temp
        staged = self._folders[folder] / target.name
        self._pending[target] = staged
        return staged

    @staticmethod
    def _replace(src, dst):
        for attempt in range(8):
            try:
                src.replace(dst)
                return
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.03 * (attempt + 1))

    def commit(self, check_stop=lambda: None):
        replaced = []
        try:
            for target, staged in self._pending.items():
                check_stop()
                backup = None
                if target.exists():
                    backup = staged.parent / "old" / target.name
                    backup.parent.mkdir(exist_ok=True)
                    try:
                        os.link(target, backup)
                    except OSError:
                        copy2(target, backup)
                self._replace(staged, target)
                replaced.append((target, backup))
            check_stop()
        except BaseException:
            errors = []
            for target, backup in reversed(replaced):
                try:
                    if backup is None:
                        target.unlink(missing_ok=True)
                    else:
                        self._replace(backup, target)
                except OSError as error:
                    errors.append(f"{backup or target} ({error})")
            if errors:
                # Retain the original files if the OS also refused rollback.
                self._stack.pop_all()
                raise RuntimeError("部分文件无法恢复，请检查 · " + "、".join(errors))
            raise

