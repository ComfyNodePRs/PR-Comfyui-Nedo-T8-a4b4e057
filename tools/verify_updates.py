"""Exercise the desktop release format without contacting a live feed."""
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from desktop import updates
from tools.build_releases import update_files, version


class UpdateChecks(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.files = {
            "desktop/__main__.py": b"first", "desktop/updates.py": b"updater",
            "nedo/rollout.py": b"solver", "README.md": b"guide",
        }
        self.original = {**self.files, "desktop/__main__.py": b"old", "nedo/rollout.py": b"old solver"}
        self.original[updates.MANIFEST] = json.dumps(updates.manifest(self.original, "1.0.0")).encode()
        for name, data in self.original.items():
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(data)
        self.cache = self.root / ".nedo-updates"
        self.cache.mkdir()

    def archive(self, **extra):
        buf = BytesIO()
        with ZipFile(buf, "w") as z:
            for name, data in {**self.files, **extra}.items():
                z.writestr(name, data)
            z.writestr(updates.MANIFEST, json.dumps(updates.manifest(self.files, "1.1.0")))
        return buf.getvalue()

    def queue(self, manual=False):
        data = self.archive()
        with patch.object(updates.Updater, "check"), patch.object(updates, "fetch", return_value=data), \
                patch.object(updates, "latest", return_value=("1.1.0", "test", updates.digest(data))):
            updater = updates.Updater(self.root)
            updater._check(manual)
        self.assertTrue((self.cache/"pending.json").is_file(), updater.message)

    def test_update_and_backup(self):
        for name in ("config.yaml", "train.yaml", "assets/model.pt", "outputs/checkpoint.pt"):
            path = self.root/name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"private")
        self.queue()
        with updates.session(self.root) as status:
            self.assertIn("已安装", status)
        self.assertEqual((self.cache/"backup-1.0.0/desktop/__main__.py").read_bytes(), b"old")
        for name, data in self.files.items():
            self.assertEqual((self.root/name).read_bytes(), data)
        for name in ("config.yaml", "train.yaml", "assets/model.pt", "outputs/checkpoint.pt"):
            self.assertEqual((self.root/name).read_bytes(), b"private")

    def test_disk_busy_rolls_back(self):
        data = self.archive()
        replace = Path.replace
        def fail(path, target):
            if target.name == "rollout.py":
                raise PermissionError("busy")
            return replace(path, target)
        with patch.object(Path, "replace", fail), self.assertRaises(PermissionError):
            updates.apply(self.root, data, updates.digest(data), "1.1.0")
        for name, expected in self.original.items():
            self.assertEqual((self.root/name).read_bytes(), expected)

    def test_no_overwrite_or_downgrade(self):
        data = self.archive()
        path = self.root/"nedo/rollout.py"
        path.write_bytes(b"local edits")
        for number in ("1.1.0", "0.9.0"):
            with self.assertRaises(ValueError):
                updates.apply(self.root, data, updates.digest(data), number)
            self.assertEqual(path.read_bytes(), b"local edits")

    def test_reject_invalid_payloads(self):
        data = self.archive()
        with self.assertRaises(ValueError):
            updates.unpack(data, "0"*64, "1.1.0")
        for name in ("../extra.py","outputs/out.pt","assets/a","config.yaml","desktop/settings.txt","desktop/UPDATES.py"):
            payload = self.archive(**{name:b"bad"})
            with self.subTest(name=name), self.assertRaises(ValueError):
                updates.unpack(payload, updates.digest(payload), "1.1.0")

    def test_offline_does_not_change_install(self):
        with patch.object(updates.Updater,"check"), patch.object(updates,"latest",side_effect=TimeoutError("offline")):
            updater = updates.Updater(self.root)
            updater._check(True)
            self.assertFalse(updater.busy)
            self.assertIn("offline", updater.message)
            self.assertFalse((self.cache/"pending.json").exists())

    def test_switch_and_manual_install(self):
        self.queue()
        (self.cache/"disabled").touch()
        with updates.session(self.root):
            self.assertEqual((self.root/"nedo/rollout.py").read_bytes(), b"old solver")
        self.queue(manual=True)
        with updates.session(self.root):
            self.assertEqual((self.root/"nedo/rollout.py").read_bytes(), b"solver")

    @unittest.skipUnless(updates.os.name == "nt", "Windows package lock")
    def test_update_waits_for_windows_to_close(self):
        with updates.session(self.root):
            self.queue()
            with updates.session(self.root):
                self.assertTrue((self.cache/"pending.json").is_file())
        with updates.session(self.root) as status:
            self.assertIn("已安装", status)

    def test_actual_manifest(self):
        payload = update_files()
        self.assertEqual(json.loads(payload[updates.MANIFEST]), updates.manifest(payload,version()))
        self.assertNotIn("train.yaml", payload)
        self.assertIn("nedo/train/runner.py", payload)
        self.assertNotIn("comfy_nodes/nodes.py", payload)
        self.assertTrue(all(Path(name).parts[0] not in ("assets","runtime","outputs") for name in payload))


if __name__ == "__main__":
    unittest.main()
