"""Rounds 61–80. Only synthetic checkpoints and temporary files are modified."""
from dataclasses import asdict, replace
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

from desktop import worker
from desktop.__main__ import Handler, Workbench
from nedo import rollout
from nedo.config import load_checkpoint
from nedo.nn.network import LearnedOptimizer
from nedo.resources import ROOT, PRESETS, scene_inputs
from nedo.train import runner, load_train_config
from nedo.validation import load_recording, load_tet_mesh
from tools.verify_recovery import export_node


class Continuation(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix="NeDO 恢复 ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        base = load_train_config(ROOT / "train.yaml")
        self.cfg = replace(base, train=replace(base.train, pool_size=1,batch_size=1,steps=8,log_every=1),
                           solver=replace(base.solver,cuda_graph=False))
        self.manifest = {"motion/a.npz":"abc"}

    def checkpoint(self):
        net = LearnedOptimizer(**asdict(self.cfg.network))
        opts = runner.build_optimizers(net,self.cfg.train)
        seq = dict(rest=torch.eye(3),faces=torch.tensor([[0,1,2]]),initial_positions=torch.eye(3),
                   body_frames=torch.stack([torch.eye(3)]*3),body_faces=torch.tensor([[2,1,0]]),
                   pin_mask=torch.tensor([True,False,False]),pin_frames=torch.zeros(3,1,3),
                   dt=1/300,garment="tshirt")
        state = dict(positions=torch.eye(3),velocity=torch.zeros(3,3),previous_velocity=None,
                     history={"last_gradient":torch.zeros(1,3,3),"last_update":torch.zeros(1,3,3),
                              "log_scale":torch.zeros(1,1,3)},candidate=torch.eye(3),
                     inertial=torch.eye(3),iteration=0,frame=0)
        episode = dict(sequence=seq,state=state,iterations=10,cloth_contact=True,material=asdict(self.cfg.material))
        return dict(step=3,config=self.cfg.to_dict(),network=net.state_dict(),
                    optimizers={k:v.state_dict() for k,v in opts.items()},
                    pool=dict(episodes=[episode],motion_queue=[0],resets=0),
                    sampler_rng=torch.Generator().get_state(),data_manifest=self.manifest)

    def check(self, ck):
        runner._check_training_state(ck,self.cfg,self.manifest)

    def cpu_loop(self, **kwargs):
        pool = Mock(episodes=[Mock()], dataset=[0], resets=0)
        pool.checkpoint.return_value=self.checkpoint()["pool"]
        batch = Mock()
        batch.iterate_and_backward.return_value=([],None,True)
        with patch.object(runner,"resolve_device",return_value=torch.device("cpu")), \
                patch.object(runner,"EpisodePool",return_value=pool), \
                patch.object(runner,"TrainingBatch",return_value=batch):
            return runner.train(self.cfg,self.root,data_manifest=self.manifest,**kwargs)

    def test_61_material_sampling_order(self):
        ck=self.checkpoint()
        toggled=dict(reversed(list(self.cfg.train.material_ranges.items())))
        cfg=replace(self.cfg,train=replace(self.cfg.train,material_ranges=toggled))
        restored=runner.validate_resume(ck,cfg)
        self.assertEqual(list(restored.train.material_ranges),list(self.cfg.train.material_ranges))
        self.assertEqual(list(cfg.train.material_ranges),list(toggled))

    def test_62_rewind_interrupted_log(self):
        checkpoint=self.root/"checkpoint.pt"
        torch.save(self.checkpoint(),checkpoint)
        log=self.root/"train.jsonl"
        previous=b'{"step":1}\n{"step":3}\n{"step":4}\n{"step":5}\n{"step":'
        log.write_bytes(previous)
        self.cpu_loop(resume=checkpoint)
        self.assertEqual([json.loads(x)["step"] for x in log.read_text().splitlines()],[1,3,4,5,6,7,8])
        saved,=self.root.glob("train.before-resume-*.jsonl")
        self.assertEqual(saved.read_bytes(),previous)

    def test_63_stop_during_progress(self):
        calls=[]
        path=self.cpu_loop(progress=lambda i,n,d:calls.append(i),cancel=lambda:2 in calls)
        self.assertEqual(load_checkpoint(path)["step"],2)
        self.assertEqual(calls,[0,1,2])

    def test_64_saved_mesh_indices(self):
        self.check(self.checkpoint())
        for name in ("faces","body_faces"):
            ck=self.checkpoint()
            ck["pool"]["episodes"][0]["sequence"][name][0,0]=3
            with self.subTest(name=name),self.assertRaisesRegex(ValueError,name):
                self.check(ck)

    def test_65_pin_and_body_state(self):
        for name,value in (("pin_mask",torch.tensor([True,True,False])),("pin_frames",torch.zeros(2,1,3)),
                           ("body_frames",torch.full((3,3,3),float("nan"))),("dt",0)):
            ck=self.checkpoint()
            ck["pool"]["episodes"][0]["sequence"][name]=value
            with self.subTest(name=name),self.assertRaises(ValueError):
                self.check(ck)

    def test_66_iteration_history(self):
        for name,value in (("positions",torch.zeros(4,3)),("candidate",torch.full((3,3),float("nan"))),
                           ("iteration",11),("history",{"log_scale":torch.zeros(3)})):
            ck=self.checkpoint()
            ck["pool"]["episodes"][0]["state"][name]=value
            with self.subTest(name=name),self.assertRaises(ValueError):
                self.check(ck)

    def test_67_network_optimizer_pairing(self):
        ck=self.checkpoint()
        ck["network"]["input_encoder.0.weight"]=torch.ones(1,1)
        with self.subTest("shape"),self.assertRaises(ValueError):
            self.check(ck)
        ck=self.checkpoint()
        del ck["optimizers"]["muon"]
        with self.subTest("missing"),self.assertRaises(ValueError):
            self.check(ck)
        ck=self.checkpoint()
        ck["optimizers"]["adamw"]["state"][0]={"exp_avg":torch.ones(2),"exp_avg_sq":torch.ones(2),"step":torch.tensor(2.)}
        with self.subTest("moment"),self.assertRaises(ValueError):
            self.check(ck)

    def test_68_home_relative_training_paths(self):
        f=self.root/"train.yaml"
        f.write_text(yaml.safe_dump(dict(base_config=str(ROOT/"train.yaml"),
                                        data={"cache_root":"~/NeDO/cache","vto_root":"~/NeDO/dress"})))
        cfg=load_train_config(f)
        self.assertEqual(Path(cfg.data.motion_root),Path.home()/"NeDO/cache/motions")
        self.assertEqual(Path(cfg.data.vto_root),Path.home()/"NeDO/dress")

    def test_69_empty_sections_and_wrong_types(self):
        for key in ("solver","physics","train","material","data","network"):
            f=self.root/"bad.yaml"
            f.write_text(key+": []")
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,key):
                load_train_config(f)

    def test_70_direct_builtin_scene(self):
        plan,_,scene=rollout.load_plan_and_scene(PRESETS/"twist.yaml",torch.device("cpu"))
        self.assertEqual(Path(plan["sequence"]),ROOT/"assets/examples/twist")
        self.assertGreater(len(scene.rest),0)

    def test_71_material_and_contact_values(self):
        for scene,opts in (("sphere",dict(physics={"friction_eps":0})),
                           ("sphere",dict(physics={"body_contact_radius":-.3})),
                           ("sphere",dict(material={"friction":-.5})),
                           ("sphere",dict(solver={"rest_exclusion_radius":-1})),
                           ("beam-mass-ratio",dict(scene={"vertical":"false"})),
                           ("squishy-ball",dict(material={"lame_shift":"false"}))):
            with self.subTest(opts=opts),self.assertRaises(ValueError):
                scene_inputs(scene,overrides=opts)

    def recording(self, **overrides):
        data=dict(rest=np.eye(3),cloth_positions=np.eye(3),cloth_velocities=np.zeros((3,3)),
                  triangles=np.array([[0,1,2]]),component_id=np.array([0,0,0]))
        np.savez(self.root/"garment.npz",**{**data,**overrides})
        np.savez(self.root/"body.npz",vertices=np.zeros((1,0,3)),timestamps=[0.],
                 body_triangles=np.empty((0,3),int))
        return load_recording(self.root)

    def test_72_degenerate_cloth(self):
        for change in (dict(triangles=np.array([[0,1,1]])),dict(rest=np.array([[0,0,0],[1,1,1],[2,2,2]]))):
            with self.subTest(change=list(change)),self.assertRaises(ValueError):
                self.recording(**change)

    def test_73_tetrahedron_orientation(self):
        v=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]])
        path=self.root/"mesh.npz"
        for order in ([0,1,2,2],[0,1,3,2]):
            np.savez(path,vertices=v,tets=[order])
            with self.subTest(order=order),self.assertRaises(ValueError):
                load_tet_mesh(path,"squishy_ball")

    def test_74_float_overflow_and_components(self):
        with self.assertRaises(ValueError):
            self.recording(cloth_positions=np.full((3,3),1e100))
        with self.assertRaises(ValueError):
            self.recording(component_id=np.array([0,.5,1]))
        garment,_=self.recording(component_id=np.zeros(3))
        self.assertIn(garment["component_id"].dtype.kind,"iu")

    def record(self, *, body_nan=False, skin_nan=False):
        points=torch.eye(3)[None]
        rec=object.__new__(rollout.RolloutRecorder)
        rec.saved_steps=[0]
        rec.positions=points.clone()
        rec.simulated_positions=points.clone()
        rec.bodies=points.clone()
        rec.skin=None
        if body_nan:rec.bodies[0,0,0]=float("nan")
        if skin_nan:
            rec.skin=True
            rec.positions[0,1,0]=float("nan")
        model=SimpleNamespace(edges=torch.tensor([[0,1]]),rest_edge_length=torch.ones(1))
        with patch.object(torch.cuda,"synchronize"):
            rec.save(self.root,faces=torch.tensor([[0,1,2]]),body_faces=torch.tensor([[0,1,2]]),
                     components=np.zeros(3,int),model=model,perm=None,dt=.01,save_stride=1,result={"steps":0})

    def test_75_metadata_failure_cleanup(self):
        real=Path.replace
        def busy(source,dest):
            if dest.name=="result.json":raise PermissionError("locked")
            return real(source,dest)
        with patch.object(Path,"replace",busy),self.assertRaises(PermissionError):
            self.record()
        self.assertEqual(list(self.root.iterdir()),[])

    def test_76_nonfinite_recorded_outputs(self):
        for kw in (dict(body_nan=True),dict(skin_nan=True)):
            with self.subTest(kw=kw),self.assertRaises(ValueError):
                self.record(**kw)
        self.assertFalse((self.root/"rollout.npz").exists())

    def test_77_replaced_weight_cache_key(self):
        weight=self.root/"weight.pt"
        weight.write_bytes(b"data")
        with export_node(self.root) as nodes:
            nodes.folder_paths.get_full_path.return_value=str(weight)
            key=nodes.LoadWeights.IS_CHANGED(weight.name)
            new=self.root/"other.pt"
            new.write_bytes(b"diff")
            os.utime(new,ns=(weight.stat().st_atime_ns,weight.stat().st_mtime_ns))
            new.replace(weight)
            self.assertNotEqual(key,nodes.LoadWeights.IS_CHANGED(weight.name))

    def test_78_failed_status_write(self):
        worker.write_status(self.root,{"state":"running"})
        with patch.object(Path,"replace",side_effect=PermissionError("busy")),self.assertRaises(PermissionError):
            worker.write_status(self.root,{"state":"complete"})
        self.assertEqual(json.loads((self.root/"status.json").read_text())["state"],"running")
        self.assertEqual(list(self.root.iterdir()),[self.root/"status.json"])

    def test_79_slow_client_does_not_hold_task_lock(self):
        app=Workbench(self.root)
        server=SimpleNamespace(app=app,server_port=12345)
        request=Mock(path="/api/info",server=server,headers={"Host":"127.0.0.1:12345","X-NeDO-Token":app.token})
        lock_held=[]
        request.send_json.side_effect=lambda data:lock_held.append(app.lock._is_owned())
        Handler.handle_route(request,"GET")
        self.assertEqual(lock_held,[False])

    def test_80_preserve_prepared_config_on_move(self):
        cfg=self.root/"child.yaml"
        cfg.write_text(yaml.safe_dump({"base_config":str(ROOT/"train.yaml"),"data":{"cache_root":"./cache"}}))
        options={"config":str(cfg),"cache_root":str(self.root/"cache")}
        data=worker.training_config(options).data
        self.assertEqual(Path(data.motion_root),self.root/"cache/motions")
        # A custom YAML motion path must survive reselecting its current cache directory.
        cfg.write_text(yaml.safe_dump({"base_config":str(ROOT/"train.yaml"),
                                     "data":{"cache_root":"./cache","motion_root":"./other"}}))
        self.assertEqual(Path(worker.training_config(options).data.motion_root),self.root/"other")


if __name__=="__main__":
    unittest.main(verbosity=2)
