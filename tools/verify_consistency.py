"""Checks 141–160. All test inputs live in temporary directories."""
from dataclasses import replace
import json
from pathlib import Path
import pickle
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from desktop import worker
from nedo import renderer, scenes
from nedo.resources import PRESETS, scene_plan
from nedo.scene import Scene
from nedo.train import pool, runner, smpl
from nedo.validation import load_recording
from tools import verify_continuation, verify_integrity
from tools.verify_recovery import export_node
from tools.verify_training import write_fixture


class Consistency(unittest.TestCase):
    def setUp(self):
        self.sample = verify_continuation.Continuation()
        self.sample.setUp()
        self.addCleanup(self.sample.doCleanups)
        self.root = self.sample.root

    def finish(self, damage=None):
        def mock_train(cfg, folder, **kw):
            folder.mkdir()
            path = folder/"checkpoint.pt"
            path.write_bytes(b"snapshot")
            meta = dict(step=3, size=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
            if damage == "stale":
                meta["mtime_ns"] -= 100
            (folder/"checkpoint-info.json").write_text(json.dumps(meta))
            if damage != "missing":
                (folder/"weights_000003.pt").write_bytes(b"correct")
            (folder/"weights_999999.pt").write_bytes(b"unrelated")
            if not damage:
                (folder/"weights_backup.pt").write_bytes(b"backup")
            return path

        with patch.object(worker, "training_config", return_value=self.sample.cfg), \
                patch("nedo.train.resources.training_manifest", return_value={}), \
                patch("nedo.train.train", side_effect=mock_train):
            return worker.dispatch(self.root, {"kind": "train", "options": {}})

    def test_141_stop_uses_committed_step(self):
        status, info = self.finish()
        self.assertEqual((status, info["current"]), ("cancelled", 3))
        self.assertEqual(Path(info["weights"]).name, "weights_000003.pt")

    def test_142_no_fallback_to_another_run(self):
        original = self.root
        for damage in ("stale", "missing"):
            self.root = original/damage
            self.root.mkdir()
            with self.subTest(damage=damage), self.assertRaises(ValueError):
                self.finish(damage)

    def test_143_recovery_discards_bad_metrics(self):
        log = self.root/"train.jsonl"
        raw = b'{"step":1,"loss":NaN}\n{"step":1,"loss":7}\n{"step":2,"loss":1e999}\n{"step":3,"loss":null}\n'
        log.write_bytes(raw)
        runner._recover_log(self.root, 3)
        recovered = [json.loads(s) for s in log.read_text().splitlines()]
        self.assertEqual(recovered, [{"step":1,"loss":7}, {"step":3,"loss":None}])
        backup, = self.root.glob("train.before-resume-*.jsonl")
        self.assertEqual(backup.read_bytes(), raw)

    def test_144_unrestorable_pool_fields(self):
        for key in ("sequence", "history", "state"):
            ck = self.sample.checkpoint()
            episode = ck["pool"]["episodes"][0]
            target = episode["state"]["history"] if key == "history" else episode[key]
            target["typo"] = 1
            with self.subTest(section=key), self.assertRaises(ValueError):
                self.sample.check(ck)

    def test_145_damaged_checkpoint_triangles(self):
        for key in ("faces", "body_faces", "rest"):
            ck = self.sample.checkpoint()
            data = ck["pool"]["episodes"][0]["sequence"]
            if key == "rest":
                data[key][1] = data[key][0]
            else:
                data[key][0, 1] = data[key][0, 0]
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.sample.check(ck)

    def test_146_saved_episode_disagrees_with_cache(self):
        saved = self.sample.checkpoint()["pool"]
        seq = saved["episodes"][0]["sequence"]
        for key in ("rest_pos", "faces", "node_type"):
            cache = dict(rest_pos=seq["rest"].clone(), faces=seq["faces"].clone(), node_type=torch.tensor([3,0,0]))
            cache[key] = cache[key].flip(0 if key != "faces" else 1)
            dataset = SimpleNamespace(garments={"tshirt":cache})
            with self.subTest(field=key), patch.object(pool, "GarmentDataset", return_value=dataset), \
                    patch.object(pool.EpisodePool, "build_episode", side_effect=AssertionError("solver called")), \
                    self.assertRaises(ValueError):
                pool.EpisodePool(self.sample.cfg, None, torch.device("cpu"), None, saved=saved)

    def test_147_misspelled_schedule_options(self):
        schedule = [{"step":0, "rate":.01, "interploation":"cosine"}]
        with self.assertRaisesRegex(ValueError, "interploation"):
            replace(self.sample.cfg.train, lr_schedule=schedule)

    def invalid_model(self, transform):
        path = Path(write_fixture(self.root).data.smpl_root)
        data = pickle.loads(path.read_bytes())
        transform(data)
        path.write_bytes(pickle.dumps(data))
        with self.assertRaises(ValueError):
            smpl._model(path)

    def test_148_smpl_joint_identifiers(self):
        self.invalid_model(lambda m: m["kintree_table"].__setitem__((1,3), 2))

    def test_149_bad_skin_weights(self):
        self.invalid_model(lambda m: m["weights"].__setitem__(0, 0))

    def test_150_smplx_missing_or_unusable_channels(self):
        for count in (24,54,55,56):
            w = torch.ones(3,count)
            if count == 55:
                w[0].zero_()
            with self.subTest(channels=count), self.assertRaises(ValueError):
                smpl.smpl_weights(w)
        w = torch.eye(55)
        self.assertTrue(torch.equal(smpl.smpl_weights(w).sum(1), torch.ones(55)))

    def recording(self, endian="<", **body):
        points = np.eye(3, dtype=endian+"f4")
        faces = np.array([[0,1,2]], dtype=endian+"i4")
        np.savez(self.root/"garment.npz", rest=points, triangles=faces, cloth_positions=points,
                 cloth_velocities=points*0, component_id=np.zeros(3, int))
        values = dict(vertices=np.array([points, points+2, points+4], dtype=endian+"f4"),
                      timestamps=np.array([0., 1., 2.]), body_triangles=faces)
        np.savez(self.root/"body.npz", **{**values, **body})

    def test_151_non_native_archive_input(self):
        self.recording(">")
        scene = Scene.from_dir(self.root, device="cpu")
        self.assertTrue(torch.equal(scene.rest, torch.eye(3)))
        self.assertTrue(torch.equal(scene.body_at(1), torch.eye(3)+2))

    def test_152_invalid_contact_mesh(self):
        for key in ("body_triangles","body_triangles_without_hands"):
            self.recording(**{key:np.array([[0,0,1]])})
            with self.subTest(key=key), self.assertRaises(ValueError):
                load_recording(self.root)
        self.recording(body_triangles_without_hands=np.empty((0,3), int))
        with self.assertRaises(ValueError):
            load_recording(self.root, {"body_motion":{}, "exclude_hand_contact":True})

    def test_153_twist_keeps_original_motion_times(self):
        self.recording()
        plan = scene_plan(PRESETS/"twist.yaml", {"sequence":str(self.root)})
        scene = scenes.generated_scene(plan, self.root, 1/300, "cpu")
        self.assertTrue(torch.equal(scene.body_at(1.), torch.eye(3)+2))
        self.assertTrue(torch.equal(scene.body_at(3.), torch.eye(3)+4))

    def test_154_unavailable_procedural_colliders(self):
        for scene, override in (("sphere", {"exclude_hand_contact":True}),
                                ("beam-mass-ratio", {"body_motion":{}}),
                                ("teapot-flat", {"body_motion":{}})):
            with self.subTest(scene=scene), self.assertRaises(ValueError):
                scene_plan(PRESETS/(scene+".yaml"), override)

    def test_155_video_does_not_unpack_full_stored_positions(self):
        verify_integrity.Integrity.archive(self)
        current = np.lib.npyio.NpzFile.__getitem__
        def no_full_read(archive, key):
            if key in ("positions","body_positions"):
                raise AssertionError("unpacked all frames")
            return current(archive,key)
        with patch.object(np.lib.npyio.NpzFile, "__getitem__", no_full_read):
            data = renderer._read_frames(self.root, None)
            self.assertEqual(data[0].shape,(2,3,3))
            np.testing.assert_array_equal(data[0][1], np.eye(3)[[2,0,1]] * [1,1,0])

    def test_156_unrenderable_faces(self):
        for value in (np.array([[0,0,1]]), np.empty((0,3), int)):
            verify_integrity.Integrity.archive(self, faces=value)
            with self.subTest(faces=value), self.assertRaises(ValueError):
                renderer._read_frames(self.root, None)

    def test_157_center_without_overflow(self):
        for points in (np.full((1,3,3), 240, np.uint8), np.full((1,3,3), 2e38, np.float32)):
            with self.subTest(dtype=points.dtype), np.errstate(over="raise"):
                np.testing.assert_array_equal(renderer._frame_center({}, points, 0), points[0,0])

    def test_158_stop_before_opening_large_video(self):
        with patch.object(renderer, "rollout_frames", side_effect=AssertionError("opened after cancel")):
            self.assertIsNone(renderer.render_rollout(self.root, cancel=lambda:True))

    def test_159_interrupt_before_preview_or_export(self):
        with export_node(self.root) as nodes:
            nodes.models.throw_exception_if_processing_interrupted.side_effect = InterruptedError()
            result = nodes.Rollout(self.root)
            with self.subTest("preview"), self.assertRaises(InterruptedError):
                nodes.Preview().preview(result,0,1,128)
            with self.subTest("export"), self.assertRaises(InterruptedError):
                nodes.Export().export(result,False)

    def test_160_comfy_scene_dependencies(self):
        self.recording()
        with export_node(self.root) as nodes:
            def key():
                return nodes.LoadScene.IS_CHANGED(preset="jump", overrides_json=json.dumps({"sequence":str(self.root)}))
            before = key()
            np.savez(self.root/"unrelated.npz", test=np.arange(3))
            self.assertEqual(before,key())
            np.savez(self.root/"body.npz", test=np.arange(3))
            self.assertNotEqual(before,key())


if __name__ == "__main__":
    unittest.main()

