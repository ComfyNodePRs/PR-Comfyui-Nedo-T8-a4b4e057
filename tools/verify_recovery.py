"""Second audit. Run python -m tools.verify_recovery from the project root."""

from contextlib import contextmanager
from dataclasses import replace
import importlib.util
import io
import json
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np
import torch
import yaml

from desktop.__main__ import Workbench
from desktop.worker import write_status
from nedo import resources, renderer
from nedo.config import load_inference_network, save_checkpoint
from nedo.resources import ROOT, PRESETS, PREFERRED_WEIGHT, scene_inputs
from nedo.scene import Scene
from nedo.validation import load_tet_mesh
from nedo.train.cache_paths import garment_cache, motion_files
from nedo.train.config import load_train_config
from nedo.train.files import FileBatch
from nedo.train.resources import training_manifest
from prepare_data import prepare
from tools.import_assets import import_members
from tools.verify_training import write_fixture


@contextmanager
def export_node(output):
    """Load the node against the current solver with stubbed host callbacks."""
    import nedo
    host = Mock()
    host.models_dir = str(output / "models")
    host.get_output_directory.return_value = str(output)
    modules = {"_comfyui_nedo_vendor": nedo, "_comfyui_nedo_vendor.resources": resources,
               "_comfyui_nedo_vendor.renderer": renderer, "folder_paths": host,
               "comfy": Mock(), "comfy.utils": Mock(), "comfy.model_management": Mock()}
    path = Path(__file__).resolve().parents[1] / "comfy_nodes/nodes.py"
    spec = importlib.util.spec_from_file_location("isolated_nodes", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
        module.models.processing_interrupted.return_value = False
        yield module


class Recovery(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix="NeDO 复查 ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.app = Workbench(self.root)

    def job(self, state="complete"):
        job = self.root / ("b" * 32)
        (job / "result").mkdir(parents=True)
        (job / "request.json").write_text('{"kind":"simulate","options":{}}')
        write_status(job, {"state": state})
        return job

    def test_21_explicit_builtin_path(self):
        path = PRESETS / "basketball.yaml"
        actual = scene_inputs(config_path=path)
        self.assertEqual(actual, scene_inputs("basketball"))
        plan = yaml.safe_load(path.read_text())
        plan["base_config"] = str(ROOT / "config.yaml")
        copy = self.root / "篮球.yaml"
        copy.write_text(yaml.safe_dump(plan), encoding="utf8")
        self.assertEqual(scene_inputs(config_path=copy, asset_root=ROOT / "assets/examples")[1], actual[1])

    def test_22_procedural_inputs(self):
        cases = [("beam-mass-ratio", {"cells":[2,0,1]}), ("beam-mass-ratio", {"bands":0}),
                 ("beam-stiffness-ratio", {"band_young":[1200]}), ("twist", {"angular_velocity":0}),
                 ("teapot-flat", {"initialization":"invalid"}), ("teapot-random", {"seed":-1}),
                 ("squishy-ball", {"tilt_degrees":[0,0,0,1]}), ("sphere", {"side":0})]
        for preset, scene in cases:
            with self.subTest(scene=scene), self.assertRaises(ValueError):
                scene_inputs(preset, overrides={"scene":scene})

    def test_23_camera_configuration(self):
        for render in ({"direction":[0,0,0]}, {"center":[1,2]}, {"parallel_scale":0},
                       {"direction":[0,float("inf"),3]}):
            with self.subTest(render=render), self.assertRaises(ValueError):
                scene_inputs("sphere", overrides={"render":render})

    def test_24_invalid_physics_and_reserves(self):
        for overrides in ({"material":{"poisson_ratio":.5}}, {"material":{"density":0}},
                          {"solver":{"graph_pair_reserve":[1]}}, {"solver":{"grid_row_reserve":[4,-1]}},
                          {"solver":{"filter_rings":-1}}, {"physics":{"gravity":"oops"}},
                          {"hold_seconds":2}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                scene_inputs("beam-mass-ratio", overrides=overrides)

    def test_25_reject_invalid_network_scale(self):
        state = torch.random.get_rng_state()
        load_inference_network(ROOT / "assets/weights" / PREFERRED_WEIGHT)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        weights = torch.load(ROOT / "assets/weights" / PREFERRED_WEIGHT, map_location="cpu", weights_only=True)
        weights["config"]["network"]["initial_scale"] = 0
        file = self.root / "bad.pt"
        torch.save(weights, file)
        with self.assertRaises(ValueError):
            load_inference_network(file)

    def test_26_mesh_indices_before_cuda(self):
        real = ROOT / "assets/examples/twist"
        with np.load(real / "garment.npz") as original:
            data = dict(original)
        data["triangles"][0,0] = len(data["rest"])
        np.savez(self.root / "garment.npz", **data)
        (self.root / "body.npz").write_bytes((real / "body.npz").read_bytes())
        with self.assertRaisesRegex(ValueError, "triangles"):
            Scene.from_dir(self.root, device="cpu")
        with np.load(ROOT / "assets/examples/teapot/pot.npz") as original:
            data = dict(original)
        for name in ("tets", "skin_tets", "faces"):
            indices = data[name].copy()
            indices[0, 0] = -1
            np.savez(self.root / "pot.npz", **{**data, name:indices})
            with self.subTest(field=name), self.assertRaisesRegex(ValueError, name):
                load_tet_mesh(self.root / "pot.npz", "teapot")

    def test_27_timestamps_and_missing_assets(self):
        real = ROOT / "assets/examples/twist"
        (self.root / "garment.npz").write_bytes((real / "garment.npz").read_bytes())
        np.savez(self.root / "body.npz", vertices=np.zeros((2,0,3)), timestamps=[.1,.1],
                 body_triangles=np.empty((0,3),dtype=np.int32))
        with self.assertRaisesRegex(ValueError,"timestamps"):
            Scene.from_dir(self.root, device="cpu")
        (self.root / "body.npz").write_bytes(b"not a real archive")
        with self.assertRaises(ValueError):
            self.app.check_scene({"preset":"twist", "weights":str(ROOT/"assets/weights"/PREFERRED_WEIGHT),
                                  "overrides":{"sequence":str(self.root)}})

    def test_28_timeline_consistency(self):
        for steps, times in (([0,4],[0]),([0,2],[0,np.nan]),([0,0],[0,.1]),([0,1],[0,-1]),([],[])):
            np.savez(self.root / "rollout.npz", saved_steps=steps, times=times)
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                renderer.rollout_timing(self.root)

    def test_29_last_frame_cancellation(self):
        np.savez(self.root / "rollout.npz", positions=np.asarray([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]]),
                 body_positions=np.zeros((1,0,3)), faces=np.array([[0,1,2]]), body_faces=np.empty((0,3),int),
                 component_id=np.zeros(3,int), dt=1/30)
        (self.root / "plan.yaml").write_text("render: {resolution: [128,128]}")
        dst = self.root / "rollout.mp4"
        dst.write_bytes(b"existing")
        done = []
        result = renderer.render_rollout(self.root, progress=lambda i,n: done.append(i), cancel=lambda: bool(done))
        self.assertIsNone(result)
        self.assertEqual(dst.read_bytes(),b"existing")
        self.assertFalse((self.root / "rollout.part.mp4").exists())
        with patch.object(Path, "replace", side_effect=PermissionError("locked")):
            with self.assertRaises(PermissionError):
                renderer.render_rollout(self.root)
        self.assertEqual(dst.read_bytes(), b"existing")
        self.assertFalse((self.root / "rollout.part.mp4").exists())

    def test_30_node_cancel_cleanup(self):
        source = self.job() / "result"
        for name in ("rollout.npz","plan.yaml","result.json"):
            (source/name).write_bytes(b"old")
        with export_node(self.root) as nodes:
            with patch.object(renderer,"render_rollout",side_effect=InterruptedError("stopped")):
                with self.assertRaises(InterruptedError):
                    nodes.Export().export(nodes.Rollout(source), True)
            base = self.root / "nedo_exports"
            self.assertFalse(list(base.iterdir()))
            with patch.object(renderer, "render_rollout", return_value=None):
                with self.assertRaises(InterruptedError):
                    nodes.Export().export(nodes.Rollout(source), True)
            self.assertFalse(list(base.iterdir()))
            out,video = nodes.Export().export(nodes.Rollout(source),False)
            self.assertEqual(Path(out).read_bytes(),b"old")
            self.assertEqual(video,"")
            def encode(folder, **kwargs):
                path = folder / "rollout.mp4"
                path.write_bytes(b"encoded")
                return path
            with patch.object(renderer, "render_rollout", side_effect=encode), self.assertLogs(level="INFO") as logs:
                out, video = nodes.Export().export(nodes.Rollout(source), True)
            self.assertEqual(Path(video).read_bytes(), b"encoded")
            self.assertEqual(Path(video).parent, Path(out).parent)
            self.assertIn(str(Path(out).parent), logs.output[-1])
            self.assertFalse(list(base.glob(".partial-*")))

    def test_31_failed_worker_launch(self):
        with patch("desktop.__main__.subprocess.Popen",side_effect=OSError("worker unavailable")):
            with self.assertRaises(OSError):
                self.app.create("inspect",{})
        job, = self.app.recent_jobs()
        self.assertEqual(job["state"],"failed")
        self.assertIn("worker unavailable",job["message"])
        self.assertIsNone(self.app.active)

    def test_32_archived_preferences_and_bad_history(self):
        self.app.preferences_file.write_text('{"simulation-form":{"weights":NaN},"training-form":{"steps":"7"}}')
        prefs = Workbench(self.root).preferences
        json.dumps(prefs,allow_nan=False)
        job = self.job()
        write_status(job, {"state":"complete","inventory":{"unexpected":1}})
        self.assertNotIn("inventory",self.app.describe(job))

    def test_33_zip_cancel_is_atomic(self):
        directory = self.root / "scene"
        directory.mkdir()
        dest = directory / "garment.npz"
        dest.write_bytes(b"old")
        with ZipFile(io.BytesIO(),"w") as archive:
            archive.writestr("scene/garment.npz",b"replacement")
            archive.writestr("scene/body.npz",b"body")
            original = archive.open
            stopped = []
            def opening(member,*args,**kwargs):
                if member.filename.endswith("/body.npz"):
                    stopped.append(True)
                return original(member,*args,**kwargs)
            with patch.object(archive,"open",side_effect=opening):
                count = import_members(archive,"examples",self.root,cancelled=lambda:bool(stopped))
        self.assertEqual(dest.read_bytes(),b"old")
        self.assertEqual(count,0)
        self.assertFalse((directory / "body.npz").exists())

    def test_34_rollback_when_second_file_busy(self):
        directory = self.root / "scene"
        directory.mkdir()
        first = directory / "garment.npz"
        second = directory / "body.npz"
        first.write_bytes(b"old1")
        second.write_bytes(b"old2")
        replace_path = Path.replace
        def busy(path, target):
            if target == second:
                raise PermissionError("locked")
            return replace_path(path,target)
        with ZipFile(io.BytesIO(),"w") as archive:
            archive.writestr("scene/garment.npz", b"new1")
            archive.writestr("scene/body.npz", b"new2")
            with patch.object(Path,"replace",busy), self.assertRaises(PermissionError):
                import_members(archive,"examples",self.root)
        self.assertEqual((first.read_bytes(),second.read_bytes()),(b"old1",b"old2"))

    def test_35_prepare_failure_preserves_garments(self):
        cfg = write_fixture(self.root)
        target = garment_cache(cfg.data,"hood","tshirt")
        target.parent.mkdir(parents=True)
        target.write_bytes(b"previous-cache")
        source, = (Path(cfg.data.vto_root)/"simulations").glob("*.pkl")
        source.write_bytes(pickle.dumps({"pose":np.zeros((1,72)), "translation":np.zeros((1,3))}))
        with self.assertRaises(ValueError):
            prepare(cfg)
        self.assertEqual(target.read_bytes(),b"previous-cache")
        self.assertFalse(garment_cache(cfg.data,"ccraft","fixture::tshirt").exists())

    def test_36_schedule_and_sampling(self):
        cfg = load_train_config(ROOT / "train.yaml")
        for opts in (dict(cloth_contact_prob=1.1),dict(contact_ramp_steps=-1),
                     dict(horizon_unlock_steps=-3),dict(material_ranges={"edge_ke":[0,.1]}),
                     dict(lr_schedule=[{"step":0,"rate":-1}]),
                     dict(lr_schedule=[{"step":0,"rate":.1},{"step":0,"rate":.2,"interpolation":"linear"}]),
                     dict(lr_schedule=[{"step":0,"rate":.1},{"step":3,"rate":.2,"interpolation":"typo"}])):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                replace(cfg.train, **opts)

    def test_37_inherited_cache_root_and_duplicates(self):
        child = self.root / "train.yaml"
        child.write_text(yaml.safe_dump({"base_config":str(ROOT/"train.yaml"), "data":{"cache_root":"other"}}))
        cfg = load_train_config(child)
        self.assertEqual(Path(cfg.data.motion_root),self.root/"other"/"motions")
        with self.assertRaises(ValueError):
            replace(cfg.data,hood_garments=["tshirt","tshirt"])

    def test_38_lbs_shape_and_motion_validation(self):
        cfg = write_fixture(self.root)
        prepare(cfg)
        garment = garment_cache(cfg.data,"hood","tshirt")
        saved = garment.read_bytes()
        with ZipFile(garment) as archive:
            self.assertIn("tshirt/data.pkl", archive.namelist())
        with patch("prepare_data.gettempdir", return_value=str(self.root)):
            prepare(cfg)
        self.assertEqual(saved, garment.read_bytes())
        bad = torch.load(garment,weights_only=True)
        bad["lbs"]["lbs_weights"] = torch.zeros(4,23)
        torch.save(bad,garment)
        with self.subTest("lbs"),self.assertRaises(ValueError):
            training_manifest(cfg.data)
        garment.write_bytes(saved)
        motion, = motion_files(cfg.data)
        np.savez(motion,pose=np.zeros((2,72)),translation=np.zeros((1,3)))
        with self.subTest("motion"),self.assertRaises(ValueError):
            training_manifest(cfg.data)

    def test_39_failed_checkpoint_does_not_leak_partial(self):
        file = self.root / "checkpoint.pt"
        file.write_bytes(b"saved")
        with patch.object(torch,"save",side_effect=OSError("disk full")), self.assertRaises(OSError):
            save_checkpoint(file,{"step":8})
        self.assertEqual(file.read_bytes(),b"saved")
        self.assertEqual(list(self.root.iterdir()),[file])

    def test_40_checkpoint_write_conflict(self):
        import os
        real = os.replace
        failed = []
        def retry(src,dest):
            if not failed:
                failed.append(True)
                raise PermissionError("temporary reader")
            real(src,dest)
        file = self.root / "checkpoint.pt"
        with patch.object(os,"replace",side_effect=retry):
            save_checkpoint(file,{"step":98})
        self.assertEqual(torch.load(file,weights_only=True)["step"],98)
        self.assertEqual(list(self.root.iterdir()),[file])
        weights = self.root / "weights_000099.pt"
        replace_path = Path.replace
        def locked(src, dst):
            if dst == file:
                raise PermissionError("checkpoint locked")
            return replace_path(src, dst)
        with FileBatch() as pending:
            save_checkpoint(pending.stage(weights), {"step":99})
            save_checkpoint(pending.stage(file), {"step":99})
            with patch.object(Path, "replace", locked), self.assertRaises(PermissionError):
                pending.commit()
        self.assertFalse(weights.exists())
        self.assertEqual(torch.load(file,weights_only=True)["step"],98)


if __name__ == "__main__":
    unittest.main(verbosity=2)

