"""Rounds 81–100. All writes are to isolated fixtures."""
from dataclasses import replace
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

from desktop.__main__ import Workbench
from desktop.worker import write_status
from nedo.config import load_inference_network, TetMaterial
from nedo.resources import PRESETS, ROOT, PREFERRED_WEIGHT, scene_inputs, yaml_mapping
from nedo.rollout import load_plan_and_scene
from nedo.scene import Scene
from nedo.train import runner, smpl, load_train_config
from nedo.train.dataset import motion_arrays
from nedo.train.resources import validate_garment
from nedo.validation import load_recording
from tools import verify_continuation, verify_regressions
from tools.verify_recovery import export_node
from tools.verify_training import write_fixture
from prepare_data import save_garment


class Boundaries(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix="NeDO 边界 ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = self.root / "test.yaml"

    def test_81_repeated_yaml_keys(self):
        for text in ("seed: 11\nseed: 22", "train:\n  steps: 4\n  steps: 4000"):
            self.cfg.write_text(text)
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "seed|steps"):
                yaml_mapping(self.cfg)
        self.cfg.write_text("a: &a {steps: 1}\nb: {<<: *a, steps: 3}")
        self.assertEqual(yaml_mapping(self.cfg)["b"]["steps"], 3)

    def test_82_training_recipe(self):
        for field in ("steps: 4", "trian: {steps: 4}", "data: {cache_root: false}"):
            self.cfg.write_text(field)
            with self.subTest(field=field), self.assertRaises(ValueError):
                load_train_config(self.cfg)
        (self.root/"parent.yaml").write_text("seed: 12")
        self.cfg.write_text("base_config: parent.yaml")
        self.assertEqual(load_train_config(self.cfg).seed, 12)

    def test_83_scene_typos(self):
        for overrides in ({"step": 4}, {"scene": {"layer": 2}}, {"render": {"resoluton": [640, 480]}}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                scene_inputs("sphere", overrides=overrides)

    def test_84_home_relative_sequence(self):
        with patch("pathlib.Path.expanduser", self.expand):
            _, seq, _ = scene_inputs("twist", overrides={"sequence":"~/assets/examples/twist"})
        self.assertEqual(seq, ROOT/"assets/examples/twist")

    @staticmethod
    def expand(path):
        if path.parts and path.parts[0] == "~":
            return ROOT.joinpath(*path.parts[1:])
        return path

    def test_85_beam_absolute_young_modulus(self):
        original = yaml_mapping(PRESETS/"beam-stiffness-ratio.yaml")
        original["base_config"] = str(ROOT/"config.yaml")
        del original["material"]["young_modulus"]
        self.cfg.write_text(yaml.safe_dump(original))
        _, _, beam = load_plan_and_scene(self.cfg, torch.device("cpu"))
        young = beam.tet_stiffness_scale.unique() * TetMaterial().young_modulus
        torch.testing.assert_close(young, torch.tensor([10000., 1000000.]))

    def recording(self, times=None, **fields):
        rest = np.eye(3, dtype=np.int64)
        cloth = dict(rest=rest, cloth_positions=rest + .375, cloth_velocities=np.zeros_like(rest),
                     triangles=np.array([[0,1,2]]), component_id=np.zeros(3, dtype=int),
                     stitch_indices=np.array([[0,1,2]]), stitch_ratio=np.array([.5]))
        np.savez(self.root/"garment.npz", **{**cloth, **fields})
        times = [0.,1.] if times is None else times
        np.savez(self.root/"body.npz", vertices=np.stack([rest, rest+1]), timestamps=times,
                 body_triangles=cloth["triangles"])

    def test_86_integer_sewing_panels(self):
        self.recording()
        scene = Scene.from_dir(self.root, "cpu")
        torch.testing.assert_close(scene.rest, scene.positions)

    def test_87_constraint_values(self):
        attach = dict(cloth_vertex_ids=np.array([0]), body_vertex_ids=np.array([[0,1,2]]),
                      barycentric=np.array([[.3, .4, .3]]), local_offset=np.zeros((1,3)))
        self.recording(**attach)
        load_recording(self.root)
        for bad in ({"stitch_ratio": np.array([1.5])}, {"barycentric":np.array([[.1, .1, .1]])},
                    {"body_vertex_ids":np.array([[0,0,2]])}):
            self.recording(**{**attach, **bad})
            with self.subTest(field=list(bad)), self.assertRaises(ValueError):
                load_recording(self.root)

    def test_88_motion_lossy_cast(self):
        data = {"pose": np.zeros((3,72)), "translation":np.zeros((3,3))}
        for name in data:
            for dtype in (bool, complex, str):
                raw = {**data, name:data[name].astype(dtype)}
                with self.subTest(name=name, dtype=dtype), self.assertRaises(ValueError):
                    motion_arrays(raw, "custom")

    def garment(self):
        data = write_fixture(self.root).data
        raw = pickle.loads((Path(data.hood_root)/"aux_data/garments_dict.pkl").read_bytes())["tshirt"]
        return raw

    def test_89_garment_cache_health(self):
        target = self.root/"garment.pt"
        save_garment(self.garment(), target)
        data = torch.load(target, weights_only=True)
        for bad in ({"faces":torch.tensor([[0,1,2]])}, {"rest_pos":torch.zeros_like(data["rest_pos"])},
                    {"lbs":{**data["lbs"], "v":data["lbs"]["v"].double()}},
                    {"lbs":{**data["lbs"], "lbs_weights":torch.zeros((4,24))}}):
            with self.subTest(keys=list(bad)), self.assertRaises(ValueError):
                validate_garment({**data,**bad}, target)

    def test_90_smpl_topology_and_inputs(self):
        path = Path(write_fixture(self.root).data.smpl_root)
        base = pickle.loads(path.read_bytes())
        smpl._model(path)
        tree = base["kintree_table"].copy()
        tree[0,3] = 5
        for name, value in (("f",np.array([[0.,.5,1.]])), ("f",np.array([[0,1,7]])),
                            ("kintree_table", tree), ("weights",np.zeros((4,23))),
                            ("v_template",np.full((4,3),np.nan))):
            new = self.root/("bad-"+name+str(value.dtype)+".pkl")
            new.write_bytes(pickle.dumps({**base,name:value}))
            with self.subTest(name=name), self.assertRaises(ValueError):
                smpl._model(new)

    def case(self):
        sample = verify_continuation.Continuation()
        sample.setUp()
        self.addCleanup(sample.doCleanups)
        return sample

    def test_91_adam_step_and_variance(self):
        case = self.case()
        saved = case.checkpoint()
        state = saved["optimizers"]["adamw"]["state"]
        param = next(p for p in saved["network"].values() if p.ndim==1)
        good = dict(exp_avg=torch.zeros_like(param), exp_avg_sq=torch.zeros_like(param), step=torch.tensor(2.))
        state[0] = good
        case.check(saved)
        for value in (-1., 1.5, 4., [2.,2.]):
            state[0] = {**good, "step":torch.tensor(value)}
            with self.subTest(step=value), self.assertRaises(ValueError):
                case.check(saved)
        state[0] = {**good, "exp_avg_sq":-torch.ones_like(param)}
        with self.assertRaises(ValueError):
            case.check(saved)

    def test_92_optimizer_recipe(self):
        case = self.case()
        for name, change in (("adamw",{"eps":-1.}), ("adamw", {"betas":(.8,.99)}),
                             ("muon",{"weight_decay":1.}), ("muon",{"ns_steps":-2})):
            saved = case.checkpoint()
            saved["optimizers"][name]["param_groups"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                case.check(saved)

    def test_93_episode_identity(self):
        case = self.case()
        for section, values in (("sequence",{"garment":"unknown"}), ("sequence",{"dt":.5}),
                                ("state",{"iteration":2,"candidate":None,"inertial":None}),
                                ("record",{"cloth_contact":"false"}), ("record",{"iterations":999})):
            saved = case.checkpoint()
            ep = saved["pool"]["episodes"][0]
            (ep if section=="record" else ep[section]).update(values)
            with self.subTest(values=values), self.assertRaises(ValueError):
                case.check(saved)

    def test_94_invalid_network_cast(self):
        original = torch.load(ROOT/"assets/weights"/PREFERRED_WEIGHT, map_location="cpu", weights_only=True)
        target = self.root/"invalid.pt"
        key = next(iter(original["network"]))
        for dtype in (torch.int32, torch.bool, torch.complex64):
            torch.save({**original, "network":{**original["network"], key:original["network"][key].to(dtype)}},target)
            with self.subTest(dtype=dtype), self.assertRaises(ValueError):
                load_inference_network(target)

    def test_95_body_time_precision(self):
        self.recording(times=np.array([2**54, 2**54+1], dtype=np.int64))
        scene = Scene.from_dir(self.root, "cpu")
        torch.testing.assert_close(scene.body_at(.5), torch.eye(3)+.5)
        self.recording(times=np.array([100000., 100001.],dtype=np.float32))
        scene = Scene.from_dir(self.root, "cpu")
        torch.testing.assert_close(scene.body_at(.001), torch.eye(3)+.001)

    def test_96_interrupt_large_export(self):
        base=self.root/"simulation"
        base.mkdir()
        for name in ("plan.yaml","result.json"):
            (base/name).write_bytes(b"{}")
        path=base/"rollout.npz"
        path.write_bytes(b"0"*(10*1024**2))
        with export_node(self.root) as nodes:
            def cancel():
                for target in (self.root/"nedo_exports").glob(".partial-*/export/rollout.npz"):
                    if 0 < target.stat().st_size < path.stat().st_size:
                        raise InterruptedError("mid-copy")
            nodes.models.throw_exception_if_processing_interrupted.side_effect = cancel
            with self.assertRaisesRegex(InterruptedError,"mid-copy"):
                nodes.Export().export(nodes.Rollout(base), False)
        self.assertFalse(list((self.root/"nedo_exports").iterdir()))

    def client(self):
        harness = verify_regressions.Regression()
        harness.app = Workbench(self.root)
        self.addCleanup(harness.doCleanups)
        return harness.serve()

    def test_97_shared_preferences(self):
        a,b = self.client(),self.client()
        prefs = {"training-form":{"steps":"4"},"simulation-form":{"preset":"twist"}}
        for client,(form,values) in zip((a,b),prefs.items()):
            self.assertEqual(client("/api/preferences",dict(form=form,values=values))[0],200)
        self.assertEqual(Workbench(self.root).preferences,prefs)
        self.assertEqual(json.loads(a("/api/info")[2])["preferences"],prefs)

    def test_98_preference_temp_isolation(self):
        path = self.root/"preferences.tmp"
        path.write_bytes(b"previous")
        self.assertEqual(self.client()("/api/preferences",dict(form="training-form",values=dict(steps="4")))[0],200)
        self.assertEqual(path.read_bytes(),b"previous")

    def test_99_missing_plan(self):
        app = Workbench(self.root)
        job = self.root/("f"*32)
        (job/"result").mkdir(parents=True)
        (job/"request.json").write_text('{"kind":"simulate","options":{}}')
        write_status(job, dict(state="complete"))
        for name in ("rollout.npz", "result.json"):
            (job/"result"/name).touch()
        info = app.describe(job)
        self.assertIn("rollout.npz",info["files"])
        self.assertFalse(info["can_render"])
        (job/"result/plan.yaml").touch()
        self.assertTrue(app.describe(job)["can_render"])

    def test_100_garment_save_does_not_touch_siblings(self):
        raw = self.garment()
        previous = self.root/"garment.tmp"
        previous.write_bytes(b"previous")
        save_garment(raw, self.root/"garment.pt")
        self.assertEqual(previous.read_bytes(), b"previous")


if __name__ == "__main__":
    unittest.main(verbosity=2)

