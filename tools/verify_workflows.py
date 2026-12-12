"""Checks 121–140, with no writes outside disposable fixtures."""
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
from zipfile import ZipFile
import json
import pickle
import unittest

import numpy as np
import torch
import yaml

from desktop.__main__ import Workbench
from desktop.worker import write_status
from nedo import renderer
from nedo.resources import ROOT
from nedo.train import batch, runner, load_train_config
from nedo.train.cache_paths import MOTION_INDEX, motion_files
from prepare_data import prepare, save_garment
from tools.import_assets import import_members
from tools.verify_recovery import export_node
from tools.verify_training import write_fixture
from tools import verify_continuation


class Workflows(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix="NeDO 工作流 ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = load_train_config(ROOT/"train.yaml")

    def trainer(self):
        case = verify_continuation.Continuation()
        case.setUp()
        self.addCleanup(case.doCleanups)
        return case

    def test_121_upload_slot_lifetime(self):
        ring = batch._TrajectoryBatchBuffer(slots=1)
        pending, received = [], []
        def transfer(dev, host, count):
            pending.append(host)
        def finish():
            if pending:
                received.append(batch.EnergyTrajectory.ctype.from_address(pending.pop(0).ptr).count)
        event = Mock()
        event.synchronize.side_effect = finish
        event.query.return_value = False
        # Delay consumption of the previous host buffer until the event completes.
        with patch.object(batch.wp, "empty", side_effect=self.host_array), \
                patch.object(batch.wp, "copy", side_effect=transfer), \
                patch.object(torch.cuda, "Event", return_value=event), \
                patch.object(torch.cuda, "current_stream",return_value=Mock()):
            for i in (5,9):
                value = batch.EnergyTrajectory.ctype()
                value.count = i
                result = ring.upload(torch.device("cuda:0"),[value])
                with result if hasattr(result,"__enter__") else nullcontext(result):
                    pass
            finish()
            self.assertEqual(received,[5,9])

    @staticmethod
    def host_array(n, *args, **kwargs):
        import ctypes
        buf = (batch.EnergyTrajectory.ctype*n)()
        return NS(ptr=ctypes.addressof(buf), refs=buf)

    def test_122_upload_allocation_retry(self):
        ring=batch._TrajectoryBatchBuffer(slots=2)
        dev=torch.device("cpu")
        with patch.object(batch.wp,"empty",side_effect=MemoryError("allocation")),self.assertRaises(MemoryError):
            ring._ensure(2,dev)
        with patch.object(batch.wp,"empty",side_effect=self.host_array):
            ring._ensure(2,dev)
        self.assertEqual(len(ring._ring),2)

    def energy(self):
        ct=batch.EnergyTrajectory.ctype()
        ct.inertial.data=123
        cache=batch.EpisodeCache(trajectory_ct=ct,bins=1)
        model=NS(rest=torch.eye(3))
        item=NS(_cache=cache,solver=NS(model=model,energy=NS(bins=1)),cloth_contact=True)
        return ct,item

    def test_123_cached_trajectory_isolation(self):
        ct,item=self.energy()
        first=batch.BatchedEnergy([item],10.,20.)
        second=batch.BatchedEnergy([item],20.,40.)
        first._patch_io(torch.eye(3),torch.eye(3),torch.eye(3),torch.eye(3))
        self.assertEqual((first.ctypes[0].body_k,second.ctypes[0].body_k),(10.,20.))
        self.assertEqual(ct.inertial.data,123)
        self.assertEqual(second.ctypes[0].inertial.data,123)

    def test_124_mixed_body_faces(self):
        original=torch.tensor([[0,1,2]])
        cloth=NS(garment="tshirt",body_faces=original)
        def episode(faces):
            return NS(sequence=NS(garment=cloth.garment,body_faces=faces),
                      solver=NS(has_pins=False,body_query=Mock()),
                      control=NS(body_next=torch.eye(3),body_current=torch.eye(3)),
                      state=NS(positions=torch.eye(3),velocity=torch.eye(3)))
        items=[episode(original),episode(original.flip(1)),episode(original)]
        class Probe(Exception): pass
        with patch.object(batch,"query_body_batch",side_effect=Probe) as call,self.assertRaises(Probe):
            batch.prepare_batch(items)
        self.assertEqual(call.call_args.args[0],[items[0].solver.body_query,items[2].solver.body_query])

    def test_125_checkpoint_mesh_alias(self):
        case=self.trainer()
        case.cfg=replace(case.cfg,train=replace(case.cfg.train,pool_size=2))
        for name in ("rest","faces","pin_mask"):
            saved=case.checkpoint()
            first=saved["pool"]["episodes"][0]
            other=case.checkpoint()["pool"]["episodes"][0]
            saved["pool"]["episodes"].append(other)
            case.check(saved)
            other["sequence"][name]=first["sequence"][name].roll(1, dims=-1)
            with self.subTest(name=name),self.assertRaises(ValueError):
                case.check(saved)

    def test_126_packed_memory_layout(self):
        _,item=self.energy()
        energy=batch.BatchedEnergy([item],1.,1.)
        for value in (torch.eye(3).T,torch.zeros(3,4),torch.eye(3,dtype=torch.float64),torch.zeros(2,3)):
            with self.subTest(shape=value.shape,dtype=value.dtype),self.assertRaises(ValueError):
                energy._patch_io(value,torch.eye(3),None,None)
        with self.assertRaises(ValueError):
            energy._patch_io(torch.eye(3),torch.eye(3),None,None,values=torch.zeros(1,12))

    def test_127_static_capacity_guard(self):
        obj=object.__new__(batch._StaticGraphBucket)
        obj.batch_size,obj.n_cap,obj.e_cap=1,4,8
        for n,m,r in ((4,3,5),(3,9,4),(3,4,3)):
            graph=NS(neighbors=torch.zeros(m),row_ptr=torch.zeros(r))
            with self.subTest(n=n,m=m,r=r),self.assertRaises(ValueError):
                obj.pack_inputs([None],[None],[n],[graph],n)

    def test_128_selected_episode_indices(self):
        training=batch.TrainingBatch(Mock(),cuda_graph=False)
        for indices in ([-1],[1],[0,0],[True]):
            with self.subTest(indices=indices),self.assertRaises(ValueError):
                training.iterate_and_backward([None],indices,body_stiffness=1.,cloth_stiffness=1.)

    def test_129_simultaneous_output(self):
        first,other=self.trainer(),self.trainer()
        other.root=first.root
        def attempt(step,total,record):
            if step==0:
                with self.assertRaisesRegex(ValueError,"输出"):
                    other.cpu_loop()
        first.cpu_loop(progress=attempt)
        lines=(first.root/"train.jsonl").read_text().splitlines()
        self.assertEqual(len(lines),8)

    def test_130_motion_index_compatibility(self):
        data=replace(self.config.data,motion_root=str(self.root))
        final=self.root/"walk.npz"
        final.touch()
        (self.root/"walk.PART.npz").touch()
        with self.subTest(source="scan"):
            self.assertEqual(motion_files(data),[final])
        index=self.root/MOTION_INDEX
        index.write_text('["walk.npz"]',encoding="utf-8-sig")
        with self.subTest(source="bom"):
            self.assertEqual(motion_files(data),[final])
        index.write_text('["walk.PART.npz"]')
        with self.assertRaises(ValueError):
            motion_files(data)

    def test_131_identity_collision(self):
        with self.assertRaises(ValueError):
            replace(self.config.data,hood_garments=["ccraft/top"],ccraft_garments=["top"])

    def test_132_no_garments(self):
        cfg=write_fixture(self.root)
        cfg=replace(cfg,data=replace(cfg.data,hood_garments=[],ccraft_garments=[]))
        with self.assertRaises(ValueError):
            prepare(cfg)
        self.assertFalse((Path(cfg.data.motion_root)/MOTION_INDEX).exists())

    def test_133_lossy_garment_inputs(self):
        cfg=write_fixture(self.root)
        raw=pickle.loads((Path(cfg.data.hood_root)/"aux_data/garments_dict.pkl").read_bytes())["tshirt"]
        for key in ("rest_pos","v","lbs_weights"):
            for dtype in (np.complex64,np.bool_):
                value=raw[key] if key=="rest_pos" else raw["lbs"][key]
                fields={key:value.astype(dtype)}
                if key!="rest_pos":
                    fields={"lbs":{**raw["lbs"],**fields}}
                with self.subTest(key=key,dtype=dtype),self.assertRaises(ValueError):
                    save_garment({**raw,**fields},self.root/"bad.pt")

    def test_134_inherited_motion_location(self):
        parent=self.root/"parent.yaml"
        parent.write_text("data: {cache_root: c, motion_root: custom}")
        child=self.root/"child.yaml"
        child.write_text("base_config: parent.yaml\ndata: {cache_root: ./c}")
        self.assertEqual(Path(load_train_config(child).data.motion_root),self.root/"custom")
        child.write_text("base_config: parent.yaml\ndata: {cache_root: moved}")
        self.assertEqual(Path(load_train_config(child).data.motion_root),self.root/"moved/motions")

    def test_135_examples_zip_wrapper(self):
        base=self.root/"assets"
        with ZipFile(self.root/"examples.zip","w") as archive:
            archive.writestr("bundle/nedo-examples/jump/body.npz",b"motion")
            archive.writestr("bundle/nedo-examples/jump/garment.npz",b"mesh")
            archive.writestr("unrelated/thing/other.npz",b"skip")
            self.assertEqual(import_members(archive,"examples",base),2)
        self.assertEqual((base/"jump/body.npz").read_bytes(),b"motion")

    def test_136_reused_image_buffer(self):
        shared=np.zeros((128,128,3),np.uint8)
        def shot(i):
            shared.fill(i*100)
            return shared
        with export_node(self.root) as nodes, patch.object(renderer,"rollout_timing",return_value=([0,1,2],[])), \
                patch.object(renderer,"rollout_frames",return_value=nullcontext((shot,3,128,128,30.))):
            result,=nodes.Preview().preview(nodes.Rollout(self.root),0,3,128)
            torch.testing.assert_close(result[:,0,0,0],torch.tensor([0.,100.,200.])/255)
            self.assertEqual(result.dtype,torch.float32)

    def test_137_export_input_changed(self):
        source=self.root/"source"
        source.mkdir()
        for name in ("rollout.npz","plan.yaml","result.json"):
            (source/name).write_bytes(b"old")
        def mutate():
            if list(self.root.glob("nedo_exports/.partial-*/export/rollout.npz")):
                (source/"result.json").write_bytes(b"changed metadata")
        with export_node(self.root) as nodes:
            nodes.models.throw_exception_if_processing_interrupted.side_effect=mutate
            with self.assertRaisesRegex(ValueError,"变化|改变"):
                nodes.Export().export(nodes.Rollout(source),False)
        self.assertEqual(list((self.root/"nedo_exports").iterdir()),[])

    def test_138_stream_compressed_frames(self):
        path=self.root/"packed.npz"
        frames=np.arange(240*200*3,dtype=np.float32).reshape(240,200,3)
        indices=[239,0,120,120]
        np.savez_compressed(path,positions=frames)
        with ZipFile(path) as archive,patch.object(renderer.np,"load",side_effect=AssertionError("full archive")):
            actual=renderer._read_position_frames(path,archive,"positions",indices)
        np.testing.assert_array_equal(actual,frames[indices])

    def make_job(self):
        job=self.root/("b"*32)
        dest=job/"result"
        dest.mkdir(parents=True)
        (job/"request.json").write_text('{"kind":"train","options":{}}')
        write_status(job,dict(state="complete",current=8,total=8))
        checkpoint=dest/"checkpoint.pt"
        checkpoint.write_bytes(b"ck")
        info={"step":8,"size":2,"mtime_ns":checkpoint.stat().st_mtime_ns}
        (dest/"checkpoint-info.json").write_text(json.dumps(info))
        return job,dest

    def test_139_ambiguous_weight_name(self):
        job,dest=self.make_job()
        (dest/"weights_000008.pt").write_bytes(b"original")
        (dest/"weights_8.pt").write_bytes(b"unrelated")
        app=Workbench(self.root)
        self.assertEqual(Path(app.describe(job)["weights"]).name,"weights_000008.pt")
        (dest/"weights_000008.pt").unlink()
        self.assertNotIn("weights",app.describe(job))

    def test_140_stale_checkpoint_metadata(self):
        job,dest=self.make_job()
        (dest/"weights_999999.pt").touch()
        (dest/"checkpoint.pt").write_bytes(b"new checkpoint")
        info=Workbench(self.root).describe(job)
        self.assertNotIn("checkpoint_step",info)
        self.assertNotIn("weights",info)
        self.assertTrue(info.get("checkpoint_warning"))
        self.assertIn("checkpoint.pt",info["files"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

