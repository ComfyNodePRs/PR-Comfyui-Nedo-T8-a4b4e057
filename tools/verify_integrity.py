"""Integrity and recovery checks 41 to 60, including Windows file handling."""

from contextlib import nullcontext
from dataclasses import replace
import json
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from desktop import worker
from desktop.__main__ import Workbench
from nedo import renderer, rollout
from nedo.config import save_checkpoint
from nedo.resources import ROOT, PRESETS, PREFERRED_WEIGHT, scene_inputs
from nedo.train import runner, smpl
from nedo.train.cache_paths import motion_files, MOTION_INDEX
from nedo.train.config import load_train_config
from prepare_data import save_garment
from tools.verify_training import write_fixture
from tools.verify_recovery import export_node

WEIGHT = ROOT / "assets/weights" / PREFERRED_WEIGHT


class Integrity(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix="NeDO 核查 ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.app = Workbench(self.root)
        self.cfg = load_train_config(ROOT / "train.yaml")

    def job(self, kind="simulate", options=None):
        folder = self.root / ("c" * 32)
        folder.mkdir()
        (folder / "request.json").write_text(json.dumps(dict(kind=kind,options=options or {})),encoding="utf8")
        worker.write_status(folder, {"state":"complete"})
        return folder

    def archive(self, **extra):
        d = dict(positions=np.array([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]]*2),
                 body_positions=np.zeros((2,0,3)), faces=np.array([[0,1,2]]),
                 body_faces=np.empty((0,3),int), component_id=np.zeros(3,int),
                 saved_steps=np.array([0,1]), times=np.array([0.,1/30]), dt=1/30)
        (self.root/"plan.yaml").write_text("render: {resolution: [128,128]}")
        np.savez(self.root/"rollout.npz", **{**d, **extra})
        return self.root/"rollout.npz"

    def test_41_horizon_capacity_and_seed(self):
        for bad in (dict(horizons=[1,1]),dict(horizon_caps={1:1}),dict(horizon_caps={"1":1}),
                    dict(horizon_caps={1:-1}), dict(horizon_max_active=1, horizons=[1,2], horizon_caps={2:3})):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                replace(self.cfg.train, **bad)
        for seed in (True, 2.5, 2**64):
            with self.subTest(seed=seed),self.assertRaises(ValueError):
                replace(self.cfg, seed=seed)
        replace(self.cfg.train, horizon_unlock_steps=0, horizons=[1,2], horizon_caps={1:6,2:6})

    def test_42_existing_train_output(self):
        for name in ("weights_000004.pt","checkpoint.pt","train.jsonl"):
            out = self.root / name.split(".")[0]
            out.mkdir()
            path=out/name
            path.write_bytes(b"old")
            with self.subTest(name=name),patch.object(runner,"resolve_device",side_effect=AssertionError("late")):
                with self.assertRaisesRegex(ValueError,"输出"):
                    runner.train(self.cfg,out, data_manifest={"motion/x.npz":"abc"})
                self.assertEqual(path.read_bytes(), b"old")

    def test_43_resume_state(self):
        ck=dict(step=1,network={"weight":torch.ones(2)},optimizers={},pool={},sampler_rng=torch.Generator().get_state(),
                config=self.cfg.to_dict())
        for step in (True, -1, 1.5, "3"):
            with self.subTest(step=step),self.assertRaises(ValueError):
                runner.validate_resume({**ck,"step":step}, self.cfg)
        for change in (dict(network={"w":torch.tensor(float("nan"))}),dict(sampler_rng=torch.tensor([1.])),
                       dict(pool={"episodes":[],"resets":0,"motion_queue":[-1]})):
            with self.subTest(change=change),patch.object(runner,"load_checkpoint",return_value={**ck,**change}), \
                    patch.object(runner,"resolve_device",side_effect=AssertionError("late")),self.assertRaises(ValueError):
                runner.train(self.cfg,self.root,resume=self.root/"older.pt",data_manifest={"motion/x.npz":"abc"})

    def test_44_library_input_fingerprints(self):
        with patch("nedo.train.resources.training_manifest",side_effect=FileNotFoundError("inputs missing")), \
             patch.object(runner,"resolve_device",side_effect=AssertionError("late")), \
             self.assertRaisesRegex(FileNotFoundError,"inputs missing"):
            runner.train(self.cfg,self.root)

    def test_45_smpl_cache_refresh(self):
        path=Path(write_fixture(self.root).data.smpl_root)
        previous=smpl._model_on_device(path,"female","cpu")["v_template"].clone()
        raw=pickle.loads(path.read_bytes())
        raw["v_template"] += 4
        new=self.root/"replacement.pkl"
        new.write_bytes(pickle.dumps(raw)+b"\n")
        new.replace(path)
        model=smpl._model_on_device(path,"female","cpu")
        self.assertTrue(torch.equal(previous+4,model["v_template"]))
        self.assertIs(model,smpl._model_on_device(path,"female","cpu"))

    def test_46_invalid_garment_casts(self):
        cfg=write_fixture(self.root)
        asset=pickle.loads((Path(cfg.data.hood_root)/"aux_data/garments_dict.pkl").read_bytes())["tshirt"]
        for bad in ({"faces":asset["faces"]+.25},{"node_type":[0.,1.,np.nan,3.]},{"node_type":[0,1,.5,3]}):
            with self.subTest(fields=list(bad)),self.assertRaises(ValueError):
                save_garment({**asset,**bad},self.root/"tshirt.pt")

    def test_47_motion_index_alias(self):
        data=replace(self.cfg.data,motion_root=str(self.root))
        (self.root/"take.npz").touch()
        (self.root/MOTION_INDEX).write_text(json.dumps(["take.npz","TAKE.npz"]))
        with self.assertRaises(ValueError):
            motion_files(data)

    def test_48_motion_and_constraint_parameters(self):
        for values in (dict(body_motion={"refresh_interval":-1}),dict(body_motion={"pair_contact_radius":-2}),
                       dict(body_motion={"self_contact":"false"}),dict(body_motion={"pair_contact_stiffness":-1}),
                       dict(exclude_hand_contact="false"),dict(attachment_stiffness=-2),dict(stitch_stiffness="x")):
            with self.subTest(values=values),self.assertRaises(ValueError):
                scene_inputs("kick",overrides=values)

    def test_49_mesh_constraint_dependencies(self):
        for preset,overrides in (("jump",{"exclude_hand_contact":True}),
                                 ("jump",{"sequence":str(ROOT/"assets/examples/kick")}),
                                 ("twist",{"body_motion":{"self_contact":True}})):
            with self.subTest(preset=preset,overrides=overrides),self.assertRaises(ValueError):
                self.app.check_scene(dict(preset=preset,weights=str(WEIGHT),overrides=overrides))

    def test_50_mismatched_frame_counts(self):
        for bad in (dict(saved_steps=[0],times=[0]),dict(body_positions=np.zeros((1,0,3)))):
            self.archive(**bad)
            with self.subTest(bad=list(bad)),self.assertRaises(ValueError):
                renderer.rollout_timing(self.root)
            with self.subTest(preview=list(bad)),self.assertRaises(ValueError):
                with renderer.rollout_frames(self.root,frame_indices=[0]):
                    pass

    def test_51_mesh_validation_before_plot(self):
        for bad in (dict(faces=np.array([[0,1,-1]])),dict(body_faces=np.array([[0,1,2]])),
                    dict(positions=np.full((2,3,3),np.nan)),dict(component_id=np.zeros(2,int)),
                    dict(face_component_id=np.zeros(3,int))):
            self.archive(**bad)
            with self.subTest(bad=list(bad)),patch.object(renderer.pv,"Plotter",side_effect=AssertionError("late")), \
                 self.assertRaises(ValueError):
                with renderer.rollout_frames(self.root):
                    pass

    def test_52_invalid_timing_and_truncation(self):
        for dt in (0.,-1.,np.nan,np.inf):
            self.archive(dt=dt)
            with self.subTest(dt=dt),patch.object(renderer.pv,"Plotter",side_effect=AssertionError("late")), \
                    self.assertRaises(ValueError):
                with renderer.rollout_frames(self.root):
                    pass
        path=self.archive()
        path.write_bytes(path.read_bytes()[:-32])
        with self.assertRaises(ValueError):
            renderer.rollout_timing(self.root)

    def test_53_export_preserves_source_files(self):
        original=self.archive()
        previous=original.read_bytes()
        with self.assertRaises(ValueError):
            renderer.render_rollout(self.root,original)
        self.assertEqual(original.read_bytes(),previous)

    def test_54_video_temp_isolation(self):
        self.archive()
        part=self.root/"rollout.part.mp4"
        part.write_bytes(b"previous")
        result=renderer.render_rollout(self.root)
        self.assertTrue(result.is_file())
        self.assertEqual(part.read_bytes(),b"previous")
        self.assertEqual(len(list(self.root.glob("*.mp4"))),2)

    def test_55_node_cache_key(self):
        with export_node(self.root) as nodes:
            changed=nodes.LoadScene.IS_CHANGED
            default=changed(preset="sphere")
            self.assertNotEqual(default,changed(preset="sphere",disable_cuda_graph=True))
            self.assertNotEqual(default,changed(preset="sphere",overrides_json='{"steps":4}'))
            self.assertEqual(changed(preset="sphere",overrides_json='{"steps":4}'),
                             changed(preset="sphere",overrides_json=' { "steps": 4 } '))

    def test_56_interrupted_node_simulation(self):
        def interrupt(config, weights, folder, **kwargs):
            folder.mkdir(parents=True)
            (folder/"rollout.npz").write_bytes(b"partial")
            return {"status":"cancelled"}
        with export_node(self.root) as nodes:
            nodes.models.get_torch_device.return_value=torch.device("cuda")
            scene,=nodes.LoadScene().load("sphere")
            with patch.dict(sys.modules,{"_comfyui_nedo_vendor.rollout":rollout}), \
                    patch.object(rollout,"run_rollout",side_effect=interrupt), \
                    patch.object(torch.cuda,"device",return_value=nullcontext()), \
                    patch.object(torch.cuda.memory,"get_allocator_backend",return_value="native"):
                with self.assertRaises(InterruptedError):
                    nodes.Simulate().simulate(WEIGHT,scene)
            self.assertFalse(list(self.root.rglob("rollout.npz")))

    def test_57_damaged_request_fields(self):
        job=self.job(options={"config":["bad.yaml"],"preset":{}})
        info=self.app.describe(job)
        self.assertIsInstance(info["request"]["options"].get("config",""),str)
        self.assertIsInstance(info["request"]["options"].get("preset",""),str)

    def test_58_active_job_with_damaged_request(self):
        job=self.job("train")
        process=Mock()
        process.poll.return_value=None
        with patch("desktop.__main__.subprocess.Popen",return_value=process):
            active=self.app.create("train",{})
        self.addCleanup(setattr,process.poll,"return_value",0)
        (self.app.active/"request.json").write_text("{")
        live=self.app.recent_jobs()[0]
        self.assertEqual((live["id"],live["state"],live["request"]["kind"]),(active["id"],"running","train"))
        self.assertNotEqual(job.name,live["id"])
        process.poll.return_value=1
        self.app.refresh()

    def test_59_failure_keeps_progress(self):
        job=self.job("train")
        def failed(folder,request):
            worker.write_status(folder,dict(state="running",current=37,total=100,metrics={"loss":0.5}))
            raise RuntimeError("GPU stopped")
        with patch.object(sys,"argv",["worker",str(job)]),patch.object(worker,"dispatch",failed), \
                self.assertRaisesRegex(RuntimeError,"GPU stopped"):
            worker.main()
        info=self.app.describe(job)
        self.assertEqual((info["state"],info.get("current"),info.get("total")),("failed",37,100))
        self.assertEqual(info["metrics"]["loss"],0.5)

    def test_60_two_workbench_instances(self):
        other=Workbench(self.root)
        done=Event()
        process=Mock()
        process.wait.side_effect=lambda:done.wait(10)
        process.poll.return_value=None
        with patch("desktop.__main__.subprocess.Popen",return_value=process):
            try:
                first=self.app.create("inspect",{})
                with self.assertRaises(ValueError):
                    other.create("inspect",{})
                self.assertEqual(other.recent_jobs()[0]["state"],"running")
                self.assertEqual(other.recent_jobs()[0]["id"],first["id"])
            finally:
                process.poll.return_value=0
                done.set()
                self.app.refresh()
                other.refresh()
            self.assertEqual(other.create("inspect",{})["request"]["kind"],"inspect")
            other.refresh()


if __name__=="__main__":
    unittest.main(verbosity=2)
