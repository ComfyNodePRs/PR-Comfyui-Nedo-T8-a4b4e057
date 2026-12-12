"""Regression checks 101–120 for the workbench, trainer, solver and nodes."""
from contextlib import nullcontext
from dataclasses import replace
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
import yaml

from desktop.__main__ import Handler, Workbench
from desktop.worker import write_status
from nedo import renderer
from nedo.config import load_checkpoint
from nedo.resources import PRESETS, ROOT, scene_inputs, yaml_mapping
from nedo.train import pool, runner
from nedo.validation import load_tet_mesh
from tools import verify_continuation, verify_regressions
from tools.verify_recovery import export_node


class Operations(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix="NeDO 操作 ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.app = Workbench(self.root)

    def sample(self):
        case = verify_continuation.Continuation()
        case.setUp()
        self.addCleanup(case.doCleanups)
        return case

    def client(self):
        harness = verify_regressions.Regression()
        harness.app = self.app
        self.addCleanup(harness.doCleanups)
        return harness.serve()

    def job(self, number=1, state="complete"):
        job = self.root / f"{number:032x}"
        (job / "result").mkdir(parents=True)
        (job / "request.json").write_text('{"kind":"train","options":{}}')
        write_status(job, dict(state=state, current=22, total=80, metrics=dict(loss=.75)))
        return job

    def download(self):
        request = Mock(spec=Handler)
        request.headers = {}
        request.wfile = io.BytesIO()
        return request

    def test_101_checkpoint_during_download(self):
        path = self.root/"checkpoint.pt"
        path.write_bytes(b"A" * 1300000)
        replacement = self.root/"next.pt"
        replacement.write_bytes(b"B")
        request = self.download()
        sink = io.BytesIO()
        def write(data):
            if not sink.tell():
                replacement.replace(path)
            sink.write(data)
        request.wfile = SimpleNamespace(write=write)
        Handler.send_file(request, path, attachment=True)
        self.assertEqual(sink.getvalue(), b"A"*1300000)
        self.assertEqual(path.read_bytes(), b"B")

    def test_102_download_header_matches_open_file(self):
        path = self.root/"checkpoint.pt"
        path.write_bytes(b"original")
        request = self.download()
        request.end_headers.side_effect = lambda: path.write_bytes(b"x")
        Handler.send_file(request, path, attachment=True)
        self.assertEqual(request.wfile.getvalue(), b"original")
        with self.assertRaises(OSError):
            Handler.send_file(self.download(), self.root/"missing.pt")

    def test_103_stale_job_progress(self):
        job = self.job(state="running")
        info = Workbench(self.root).describe(job)
        self.assertEqual(info["state"],"interrupted")
        self.assertEqual((info["current"], info["total"], info["metrics"]["loss"]), (22,80,.75))

    def test_104_history_pagination(self):
        jobs = [self.job(i) for i in range(38)]
        client = self.client()
        first = json.loads(client("/api/info")[2])
        self.assertEqual(len(first["jobs"]), 30)
        self.assertTrue(first["more_jobs"])
        all_jobs = json.loads(client("/api/info?limit=60")[2])
        self.assertFalse(all_jobs["more_jobs"])
        self.assertEqual({item["id"] for item in all_jobs["jobs"]}, {job.name for job in jobs})
        self.assertEqual(client("/api/info?limit=-1")[0], 400)

    def test_105_second_window_broken_request(self):
        job = self.job(state="running")
        with self.app._claim(job):
            (job/"request.json").write_text("{")
            other = Workbench(self.root)
            live, = other.recent_jobs()
            self.assertEqual(live["state"], "running")
            self.assertEqual(live["id"], job.name)
            self.assertEqual(self.client()("/api/stop", {"id":job.name})[0],200)
            self.assertTrue((job/"stop").is_file())

    def test_106_checkpoint_step_is_not_filename_guess(self):
        job = self.job()
        case = self.sample()
        case.root = job/"result"
        result = case.cpu_loop()
        self.assertEqual(load_checkpoint(result)["step"],8)
        (result.parent/"weights_000099.pt").write_bytes(b"other")
        self.assertEqual(self.app.describe(job)["checkpoint_step"],8)
        (result.parent/"weights_000008.pt").unlink()
        self.assertEqual(self.app.describe(job)["checkpoint_step"],8)

    def test_107_explicit_resume_paths(self):
        case = self.sample()
        actual = case.root/"old.pt"
        torch.save(case.checkpoint(), actual)
        with patch.dict(os.environ, {"USERPROFILE":str(case.root), "HOME":str(case.root)}):
            output = case.cpu_loop(resume="~/old.pt")
        self.assertEqual(load_checkpoint(output)["step"],8)

    def test_108_bad_snapshot_preserves_previous_pair(self):
        case = self.sample()
        saved = case.cpu_loop()
        previous = saved.read_bytes()
        resume = load_checkpoint(saved)
        case.cfg = replace(case.cfg, train=replace(case.cfg.train, steps=10))
        invalid = case.checkpoint()["pool"]
        invalid["episodes"][0]["state"]["candidate"][0,0] = float("nan")
        with patch.object(case,"checkpoint",return_value={**resume,"pool":invalid}):
            with self.assertRaises(ValueError):
                case.cpu_loop(resume=saved)
        self.assertEqual(saved.read_bytes(), previous)
        self.assertFalse((saved.parent/"weights_000010.pt").exists())

    def test_109_log_scale_overflow(self):
        case = self.sample()
        for value in (100., -1000.):
            saved = case.checkpoint()
            saved["pool"]["episodes"][0]["state"]["history"]["log_scale"].fill_(value)
            with self.subTest(value=value), self.assertRaises(ValueError):
                case.check(saved)

    def test_110_incomplete_snapshot_fields(self):
        case = self.sample()
        for section,key in (("sequence","pin_frames"),("material","density"),("state","positions")):
            ck = case.checkpoint()
            episode = ck["pool"]["episodes"][0]
            if key=="pin_frames":
                episode["sequence"]["pin_mask"].zero_()
            del episode[section][key]
            with self.subTest(section=section), self.assertRaises(ValueError):
                case.check(ck)

    def test_111_inconsistent_optimizer_options(self):
        case = self.sample()
        for field,value in (("lr",None),("fused",False),("differentiable",True),("capturable",False)):
            ck = case.checkpoint()
            ck["optimizers"]["adamw"]["param_groups"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                case.check(ck)

    def test_112_same_face_count_different_mesh(self):
        case = self.sample()
        original = pool.Sequence(**case.checkpoint()["pool"]["episodes"][0]["sequence"])
        changed = replace(original, body_faces=original.body_faces.flip(1))
        owner = object.__new__(pool.EpisodePool)
        owner.config,owner.device,owner.network = case.cfg,torch.device("cpu"),Mock()
        owner._graph_cache,owner._pin_cache,owner._detector_pool,owner._builder_cache = {},{},{},{}
        owner._pending=[]
        previous = Mock(sequence=original)
        previous.solver.body_query.faces=original.body_faces
        with patch.object(pool, "ModelBuilder"), patch.object(pool,"Solver") as solver:
            owner.build_episode(changed,case.cfg.material,True,replacing=previous)
            self.assertIsNone(solver.call_args.kwargs["body_query"])
            owner.build_episode(original,case.cfg.material,True,replacing=previous)
            self.assertIs(solver.call_args.kwargs["body_query"],previous.solver.body_query)

    def test_113_base_config_typos(self):
        base = self.root/"base.yaml"
        base.write_text("physcis: {gravity: 0}")
        with self.assertRaisesRegex(ValueError, "physcis"):
            scene_inputs("sphere", overrides={"base_config":str(base)})

    def test_114_invalid_graph_overrides(self):
        with export_node(self.root) as nodes:
            for text in ('{"steps":5,"steps":5000}', '{"solver":{"iterations":2,"iterations":20}}'):
                with self.subTest(text=text),self.assertRaisesRegex(ValueError,"steps|iterations"):
                    nodes.LoadScene().load("sphere",overrides_json=text)

    def test_115_late_preview_cancellation(self):
        with export_node(self.root) as nodes:
            called=[]
            def picture(index):
                called.append(index)
                return np.zeros((128,128,3),np.uint8)
            def stop():
                if called:
                    raise InterruptedError("preview cancelled")
            nodes.models.throw_exception_if_processing_interrupted.side_effect=stop
            with patch.object(renderer, "rollout_timing", return_value=([0],[0.])), \
                    patch.object(renderer,"rollout_frames",return_value=nullcontext((picture,1))), \
                    self.assertRaises(InterruptedError):
                nodes.Preview().preview(nodes.Rollout(self.root),0,1,128)

    def tet(self, *, shift=0., **overrides):
        path = self.root/"teapot.npz"
        data = dict(rest=np.vstack([np.zeros((1,3)),np.eye(3)])+shift, tets=np.array([[0,1,2,3]]),
                    skin_tets=np.tile(np.arange(4),(3,1)), skin_weights=np.eye(4)[:3],
                    faces=np.array([[0,1,2]]))
        np.savez(path, **{**data,**overrides})
        return load_tet_mesh(path, "teapot")

    def test_116_tetrahedra_single_precision(self):
        self.tet()
        with self.assertRaises(ValueError):
            self.tet(shift=1e9)

    def test_117_teapot_skin(self):
        self.tet()
        for change in (dict(skin_weights=np.zeros((3,4))),dict(skin_tets=np.zeros((3,4),int)),
                       dict(faces=np.array([[0,1,1]]))):
            with self.subTest(key=list(change)),self.assertRaises(ValueError):
                self.tet(**change)

    def test_118_invalid_preview_index(self):
        points = np.array([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]])
        np.savez(self.root/"rollout.npz",positions=points,body_positions=points[:,:0],
                 faces=np.array([[0,1,2]]),body_faces=np.empty((0,3),int),component_id=np.zeros(3,int),dt=.1)
        (self.root/"plan.yaml").write_text("render: {resolution: [128,128]}")
        for indices in ([],[0]):
            with renderer.rollout_frames(self.root,frame_indices=indices) as (image,count,*_):
                self.assertEqual(count,len(indices))
                with self.assertRaises((IndexError,ValueError)):
                    image(-1)

    def test_119_camera_parallel_up(self):
        plot=Mock()
        pts=np.array([[[0.,0.,0.],[1.,0.,0.],[0.,0.,1.]]])
        plot.screenshot.return_value=np.zeros((16,16,3),np.uint8)
        up=np.array([0.,1.,0.])
        shot=renderer._setup_plot(plot,{},up,pts,pts[:,:0],np.empty((0,3),int),
                                  np.empty((0,3),int),np.empty(0,int),False)
        for index in (None,0):
            if index is not None:
                shot(index)
            with self.subTest(index=index):
                self.assertAlmostEqual(np.dot(up,plot.camera_position[2]),0.)

    def test_120_bad_render_plan(self):
        data = self.root/"plan.yaml"
        args = (np.eye(3)[None],np.empty((1,0,3)),np.array([[0,1,2]]),np.empty((0,3),int),np.array([0]),30.)
        for text in ("render: []","render: {parallel_scale: 1, parallel_scale: 2}", "- bad"):
            data.write_text(text)
            with self.subTest(text=text), patch.object(renderer,"_read_frames",return_value=args), \
                    patch.object(renderer.pv,"Plotter", side_effect=AssertionError("opened before validation")), \
                    self.assertRaises(ValueError):
                with renderer.rollout_frames(self.root):
                    pass


if __name__ == "__main__":
    unittest.main(verbosity=2)

