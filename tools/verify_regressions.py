"""Run with python -m tools.verify_regressions from a local NeDO checkout."""

from dataclasses import replace
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch, Mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import torch
import yaml

from desktop.__main__ import Workbench, Handler
from desktop.worker import training_config, write_status
from nedo.config import load_inference_network
from nedo.renderer import _read_position_frames, render_rollout
from nedo.resources import ROOT, PRESETS, PREFERRED_WEIGHT, scene_config, scene_inputs, scene_plan
from nedo.rollout import _apply_preset_solver_default, saved_frame_stretch
from nedo.train.cache_paths import motion_files, vto_motion_sources, VTO_TSHIRT_WALK
from nedo.train.config import load_train_config
from nedo.train.dataset import motion_arrays
from nedo.train.resources import training_manifest
from nedo.train.runner import validate_resume
from nedo.train.smpl import resolve_smpl_file
from prepare_data import prepare, prepare_motions
from tools.import_assets import import_members
from tools.verify_training import write_fixture

WEIGHT = ROOT / "assets/weights" / PREFERRED_WEIGHT


class Regression(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix="NeDO 测试 ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.app = Workbench(self.root)

    def make_job(self, n=1, state="complete"):
        path = self.root / f"{n:032x}"
        (path / "result").mkdir(parents=True)
        (path / "request.json").write_text('{"kind":"simulate","options":{}}')
        write_status(path, {"state": state})
        return path

    def serve(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.app = self.app
        thread = Thread(target=server.serve_forever, args=(.025,), daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)

        def request(path, data=None, **headers):
            body = json.dumps(data).encode() if data is not None else None
            req = Request(f"http://127.0.0.1:{server.server_port}{path}", data=body,
                          headers={"X-NeDO-Token": self.app.token, **headers})
            try:
                with urlopen(req, timeout=10) as result:
                    return result.status, result.headers, result.read()
            except HTTPError as error:
                with error:
                    return error.code, error.headers, error.read()
        return request

    def test_01_workbench_launch_and_forms(self):
        req = self.serve()
        self.assertIn(b'training-form', req("/")[2])
        self.assertIn("javascript", req("/app.js")[1]["Content-Type"])
        self.assertEqual(req("/style.css")[1]["Content-Type"], "text/css")
        self.assertEqual(req("/api/preferences", {"form": "training-form",
                         "values": {"steps": "4", "trusted_sources": "on"}})[0], 200)
        self.assertEqual(Workbench(self.root).preferences["training-form"], {"steps": "4"})
        self.assertEqual(req("/api/jobs", [1])[0], 400)
        self.assertEqual(req("/api/info")[0], 200)

    def test_02_damaged_history(self):
        self.make_job(1).joinpath("status.json").unlink()
        self.make_job(2).joinpath("request.json").write_text("not-json")
        self.make_job(3).joinpath("status.json").write_text('{"state":"complete","loss":NaN}')
        self.make_job(4, "running")
        (self.root / "foreign").mkdir()
        (self.root / "foreign/request.json").write_text("{}")
        self.assertEqual([j["state"] for j in self.app.recent_jobs()], ["interrupted"] * 3)
        self.assertEqual(self.serve()("/api/info")[0], 200)

    def test_03_active_job_and_shutdown(self):
        job = self.app.active = self.make_job(1, "running")
        for n in range(2, 36):
            self.make_job(n)
        self.app.process = Mock()
        self.app.process.poll.return_value = None
        req = self.serve()
        jobs = json.loads(req("/api/info")[2])["jobs"]
        self.assertEqual((len(jobs), jobs[0]["id"]), (30, job.name))
        self.assertEqual(req("/api/jobs", {"kind": "inspect"})[0], 400)
        self.assertEqual(req("/api/exit", {})[0], 400)
        self.assertEqual(req("/api/stop", {"id": job.name})[0], 200)
        self.assertTrue(self.app.describe(job)["stopping"])
        self.app.process.poll.return_value = 1
        self.app.refresh()
        self.assertEqual(self.app.describe(job)["state"], "failed")

    def test_04_history_artifact_consistency(self):
        job = self.make_job()
        for name in ("weights_9.pt", "weights_12.pt", "weights_backup.pt", "checkpoint.pt", "rollout.npz"):
            (job / "result" / name).touch()
        write_status(job, {"state": "complete", "weights": "gone", "checkpoint": "gone"})
        info = self.app.describe(job)
        self.assertEqual(Path(info["weights"]).name, "weights_12.pt")
        self.assertEqual(Path(info["checkpoint"]).parent, job / "result")
        self.assertNotIn("rollout.npz", info["files"])
        with self.assertRaises(ValueError):
            self.app.create("render", {"source": job.name})

    def test_05_range_download(self):
        job = self.make_job()
        req = self.serve()
        (job / "rollout.mp4").write_bytes(b"abcdef")
        route = f"/files/{job.name}/rollout.mp4"
        for region, code, payload in (("bytes=-2", 206, b"ef"), ("bytes=0-1", 206, b"ab"),
                                       ("bytes=3-", 206, b"def"), ("bytes=0-15", 206, b"abcdef"),
                                       ("bytes=6-", 416, b""), ("bytes=-0", 416, b""),
                                       ("bytes=0-1,3-4", 200, b"abcdef"), ("unknown", 200, b"abcdef")):
            status, headers, body = req(route, Range=region)
            self.assertEqual((status, body, int(headers["Content-Length"])), (code, payload, len(payload)))
        self.assertEqual(req(route, Range="bytes=2-4")[1]["Content-Range"], "bytes 2-4/6")

    def test_06_weight_check(self):
        bad = self.root / "bad.pt"
        bad.write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "权重"):
            self.app.check_scene({"preset": "sphere", "weights": str(bad)})
        raw = torch.load(WEIGHT, map_location="cpu", weights_only=True)
        next(iter(raw["network"].values())).fill_(float("nan"))
        torch.save(raw, bad)
        with self.assertRaisesRegex(ValueError, "非有限"):
            load_inference_network(bad)
        self.app.check_scene({"preset": "sphere", "weights": str(WEIGHT)})

    def test_07_scene_paths(self):
        seq = ROOT / "assets/examples/basketball"
        for val in ("basketball", str(seq)):
            self.assertEqual(scene_inputs("basketball", overrides={"sequence": val})[1], seq)
        plan = yaml.safe_load((PRESETS / "sphere.yaml").read_text())
        plan.pop("base_config")
        file = self.root / "测试 场景.yaml"
        file.write_text(yaml.safe_dump(plan), encoding="utf-8-sig")
        self.assertEqual(scene_inputs(config_path=file, overrides={"base_config": str(ROOT / "config.yaml")})[2],
                         ROOT / "config.yaml")
        with self.assertRaises(FileNotFoundError):
            scene_inputs("basketball", asset_root=self.root)

    def test_08_invalid_overrides(self):
        req = self.serve()
        for override in ({"steps": -1}, {"steps": True}, {"save_stride": 0}, {"check_stride": 1.5},
                         {"solver": []}, {"scene": 1}, {"solver": {"iterations": 0}},
                         {"solver": {"cuda_graph": "false"}}, {"physics": {"dt": 0}},
                         {"scene": {"resolution": 1}}, {"render": {"resolution": [123, 240]}}):
            data = {"preset": "sphere", "weights": str(WEIGHT), "overrides": override}
            self.assertEqual(req("/api/scene", data)[0], 400, override)
        self.assertEqual(req("/api/info")[0], 200)

    def test_09_preset_selection(self):
        self.assertEqual(len(list(PRESETS.glob("*.yaml"))), 15)
        for path in PRESETS.glob("*.yaml"):
            scene_inputs(path.stem)
        for preset, weight, override, expected in (
            ("basketball", PREFERRED_WEIGHT, {}, (30, False)),
            ("basketball", "2026-12-05.pt", {}, (20, False)),
            ("basketball", PREFERRED_WEIGHT, {"iterations": 20}, (20, False)),
            ("basketball", PREFERRED_WEIGHT, {"cuda_graph": False}, (30, False)),
            ("basketball", PREFERRED_WEIGHT, {"iterations": 8, "cuda_graph": True}, (8, True)),
            ("breakdancing", PREFERRED_WEIGHT, {}, (15, False)),
            ("sphere", PREFERRED_WEIGHT, {}, (15, True))):
            path, _, base = scene_inputs(preset)
            options = {"solver": override}
            plan = scene_plan(path, options)
            actual = _apply_preset_solver_default(path, WEIGHT.parent / weight, plan, scene_config(plan, base), options)
            self.assertEqual((actual.solver.iterations, actual.solver.cuda_graph), expected)
        path, _, base = scene_inputs("basketball")
        plan = scene_plan(path)
        fake = self.root / WEIGHT.name
        fake.write_bytes(b"custom")
        self.assertTrue(_apply_preset_solver_default(path, fake, plan, scene_config(plan, base)).solver.cuda_graph)

    def test_10_stretch_and_nonfinite(self):
        x = np.zeros((3, 2, 3), np.float32)
        x[1, 1, 0] = 5.
        args = (np.array([[0, 1]]), np.ones(1), [0, 4, 7])
        fractions, record = saved_frame_stretch(x, *args)
        self.assertEqual((fractions.tolist(), record["first_excessive_step"]), ([0., 1., 0.], 4))
        x[2, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            saved_frame_stretch(x, *args)

    def test_11_random_access_npz(self):
        path = self.root / "中文.npz"
        data = np.arange(72, dtype="f4").reshape(8, 3, 3)
        for save in (np.savez, np.savez_compressed):
            save(path, positions=data, body_positions=data[:, :0])
            with ZipFile(path) as archive:
                np.testing.assert_array_equal(_read_position_frames(path, archive, "positions", [7, 0, 1]),
                                              data[[7, 0, 1]])
                self.assertEqual(_read_position_frames(path, archive, "body_positions", [0]).shape, (1, 0, 3))
                with self.assertRaises(ValueError):
                    _read_position_frames(path, archive, "positions", [8])

    def test_12_cancel_video(self):
        (self.root / "plan.yaml").write_text("render: {resolution: [128,128]}")
        np.savez(self.root / "rollout.npz", positions=np.asarray([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]]*2),
                 body_positions=np.zeros((2,0,3)), faces=np.asarray([[0,1,2]]), body_faces=np.empty((0,3),int),
                 component_id=np.zeros(3,int), dt=1/30)
        dst = self.root / "rollout.mp4"
        dst.write_bytes(b"keep")
        self.assertIsNone(render_rollout(self.root, cancel=lambda: True))
        self.assertEqual(dst.read_bytes(), b"keep")
        self.assertFalse((self.root / "rollout.part.mp4").exists())
        with self.assertRaises(ValueError):
            render_rollout(self.root, overrides={"resolution": [128,127]})

    def test_13_smpl_model_selection(self):
        bad = self.root / "not-pkl.txt"
        bad.touch()
        with self.assertRaises(ValueError):
            resolve_smpl_file(bad)
        female = self.root / "basicmodel_f_lbs_10_207_0_v1.1.0.pkl"
        female.touch()
        with self.assertRaises(FileNotFoundError):
            resolve_smpl_file(female, "male")
        male = self.root / "basicmodel_m_lbs_10_207_0_v1.1.0.pkl"
        male.touch()
        self.assertEqual(resolve_smpl_file(female, "male"), male)
        with ZipFile(io.BytesIO(), "w") as z:
            z.writestr("models/basicmodel_irrelevant.pkl", b"junk")
            with self.assertRaises(ValueError):
                import_members(z, "smpl", self.root)

    def test_14_vto_zip_and_sibling(self):
        cfg = write_fixture(self.root)
        root = self.root / "VTO/dress"
        data = replace(cfg.data, vto_root=str(root))
        with ZipFile(io.BytesIO(), "w") as z:
            z.writestr("a/dress/simulations/dress_shape01_01_01.pkl", b"a")
            z.writestr("a/tshirt/simulations/" + VTO_TSHIRT_WALK, b"b")
            self.assertEqual(import_members(z, "vto", root), 2)
            self.assertEqual(import_members(z, "vto", root), 2)
            self.assertEqual(import_members(z, "vto", root, cancelled=lambda:True), 0)
        sibling = root.parent / "tshirt/simulations" / VTO_TSHIRT_WALK
        sibling.parent.mkdir(parents=True)
        (root / "simulations" / VTO_TSHIRT_WALK).replace(sibling)
        self.assertEqual(dict(vto_motion_sources(data))["dress_shape01_104_17"], sibling)

    def test_15_motion_selection_and_cancel(self):
        cfg = write_fixture(self.root)
        prepare_motions(cfg)
        motion, = motion_files(cfg.data)
        stale = motion.parent / "stale.npz"
        stale.touch()
        self.assertEqual(motion_files(cfg.data), [motion])
        self.assertTrue(stale.exists())
        with self.assertRaises(InterruptedError):
            prepare_motions(cfg, Mock(side_effect=[None, InterruptedError()]))
        self.assertEqual(motion_files(cfg.data), [motion])
        self.assertFalse(list(motion.parent.glob("preparing-*")))
        motion.unlink()
        with self.assertRaises(FileNotFoundError):
            motion_files(cfg.data)

    def test_16_invalid_training_data(self):
        for pose in (np.zeros((1,72)),np.zeros((2,71)),np.full((2,72),np.nan)):
            with self.assertRaises(ValueError):
                motion_arrays({"pose":pose, "translation":np.zeros((2,3))}, "fixture")
        cfg = write_fixture(self.root)
        prepare(cfg)
        garment = self.root / "cache/hood/tshirt.pt"
        raw = torch.load(garment, weights_only=True)
        raw["faces"][0,0] = 42
        torch.save(raw, garment)
        with self.assertRaisesRegex(ValueError, "网格"):
            training_manifest(cfg.data)

    def test_17_training_paths_and_cycles(self):
        p = self.root / "a.yaml"
        p.write_text("base_config: b.yaml")
        (self.root / "b.yaml").write_text("base_config: a.yaml")
        with self.assertRaisesRegex(ValueError, "循环"):
            load_train_config(p)
        opts = dict(config=str(ROOT / "train.yaml"), cache_root=str(self.root))
        self.assertEqual(Path(training_config(opts).data.motion_root), self.root / "motions")
        self.assertEqual(Path(training_config(dict(opts,motion_root=str(self.root))).data.motion_root), self.root)

    def test_18_training_validation(self):
        cfg = training_config({})
        for kwargs in (dict(steps=0),dict(save_every=0),dict(log_every=-1),dict(batch_size=99),
                       dict(iteration_budgets=[]),dict(dt_subdivisions=[0]),dict(optimizer="typo")):
            with self.assertRaises(ValueError):
                replace(cfg.train, **kwargs)
        with self.assertRaisesRegex(ValueError, "可信|信任"):
            self.app.create("prepare", {})

    def test_19_resume_recipe_guard(self):
        config = training_config({"steps":4})
        ck = dict(step=3, network={}, optimizers={}, pool={}, sampler_rng=[], config=config.to_dict(),data_manifest={"a":"b"})
        validate_resume(ck, training_config(dict(steps=10,save_every=1,training_mode="eager",cache_root=str(self.root))))
        self.assertTrue(ck["config"]["solver"]["cuda_graph"])
        for options in (dict(steps=3),dict(batch_size=1),dict(pool_size=14)):
            with self.assertRaises(ValueError):
                validate_resume(ck, training_config(options))
        with self.assertRaisesRegex(ValueError, "checkpoint.pt"):
            validate_resume({"network": {}}, config)

    def test_20_training_compatibility(self):
        from nedo.train.batch import TrainingBatch
        from nedo.train.runner import GraphedOptimizers
        cfg = training_config({"training_mode":"eager"})
        self.assertFalse(cfg.solver.cuda_graph)
        with patch.object(torch, "compile", side_effect=AssertionError):
            batch = TrainingBatch(Mock(), cuda_graph=False)
            self.assertIsNone(batch._get_bucket(1, 32, 64, torch.device("cuda")))
            step = Mock()
            opt = GraphedOptimizers({"plain":step}, None, torch.device("cuda"), 1, cuda_graph=False)
            for i in range(4):
                opt.step([torch.zeros(1)], 1)
            self.assertEqual(step.step.call_count, 4)
            self.assertIsNone(opt._graph)


if __name__ == "__main__":
    unittest.main(verbosity=2)

