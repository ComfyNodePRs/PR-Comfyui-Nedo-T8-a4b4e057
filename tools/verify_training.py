"""Exercise data prep, Muon, checkpoint recovery and inference with generated test data."""

from dataclasses import replace
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from scipy.sparse import csc_matrix
import yaml

from desktop.worker import training_config
from nedo.config import load_checkpoint
from nedo.resources import scene_inputs
from nedo.rollout import run_rollout
from nedo.train import train
from nedo.train.cache_paths import motion_files
from nedo.train.resources import inspect_training_data, training_manifest
from prepare_data import prepare


def shape(vertices):
    weights = np.zeros((len(vertices), 24), np.float32)
    weights[:, 0] = 1
    return weights, np.zeros((len(vertices), 3, 10), np.float32), np.zeros((len(vertices), 3, 207), np.float32)


def write_fixture(root):
    body = np.array([[-1, 0, -1], [-1, 0, 1], [1, 0, 1], [1, 0, -1]], np.float32)
    cloth = np.array([[-.3, .03, -.3], [-.3, .03, .3], [.3, .03, .3], [.3, .03, -.3]], np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]], np.int64)
    weights, shapedirs, posedirs = shape(body)
    body_fields = {
        "v_template": body, "f": faces, "weights": weights, "shapedirs": shapedirs, "posedirs": posedirs,
        "J_regressor": csc_matrix(np.tile(np.array([1, 0, 0, 0], np.float32), (24, 1))),
        "kintree_table": np.array([np.zeros(24), np.arange(24)], dtype=np.int64),
    }
    smpl = root / "synthetic_body.pkl"
    with smpl.open("wb") as output:
        pickle.dump(body_fields, output)
    weights, shapedirs, posedirs = shape(cloth)
    raw = {
        "rest_pos": cloth, "faces": faces, "node_type": np.array([3, 0, 0, 0]), "gender": "female",
        "lbs": {"v": cloth, "shapedirs": shapedirs, "posedirs": posedirs.reshape(-1, 207).T, "lbs_weights": weights},
    }
    hood = root / "hood" / "aux_data"
    hood.mkdir(parents=True)
    with (hood / "garments_dict.pkl").open("wb") as output:
        pickle.dump({"tshirt": raw}, output)
    ccraft = root / "ccraft.zip"
    with ZipFile(ccraft, "w") as archive:
        archive.writestr("aux_data/garment_dicts/smpl/fixture::tshirt.pkl", pickle.dumps(raw))
    motion = root / "vto" / "simulations"
    motion.mkdir(parents=True)
    with (motion / "dress_shape01_fixture.pkl").open("wb") as output:
        translation = np.zeros((20, 3), np.float32)
        translation[:, 0] = np.arange(len(translation)) * .001
        pickle.dump({"pose": np.zeros((20, 72), np.float32), "translation": translation}, output)
    config = training_config(dict(hood_root=str(hood.parent), ccraft_root=str(ccraft), smpl_root=str(smpl),
                                  vto_root=str(motion.parent), cache_root=str(root / "cache"),
                                  steps=4, save_every=2, log_every=1, batch_size=1, pool_size=2))
    return replace(config, data=replace(config.data, hood_garments=["tshirt"], ccraft_garments=["fixture::tshirt"]),
                   train=replace(config.train, iteration_budgets=[2], horizons=[1, 2], horizon_max_active=2))


def verify(root):
    config = write_fixture(root)
    prepare(config)
    inventory = inspect_training_data(config.data)
    assert inventory["garment_total"] == 2 and inventory["garment_missing"] == [] and inventory["motions"] == 1
    manifest = training_manifest(config.data)
    train(config, root / "first", cancel=lambda: True, data_manifest=manifest)
    checkpoint = root / "first" / "checkpoint.pt"
    saved = load_checkpoint(checkpoint)
    assert saved["step"] == 1 and saved["data_manifest"] == manifest
    del saved
    resumed = train(config, root / "resumed", resume=checkpoint)
    assert load_checkpoint(resumed)["step"] == 4
    motion = motion_files(config.data)[0]
    original = motion.read_bytes()
    try:
        motion.write_bytes(original + b"changed")
        try:
            train(config, root / "unexpected", resume=checkpoint)
        except ValueError as error:
            assert "训练数据已变化" in str(error)
        else:
            raise AssertionError("Resume accepted changed training data")
    finally:
        motion.write_bytes(original)
    weights = resumed.parent / "weights_000004.pt"
    plan, assets, base = scene_inputs("beam-mass-ratio")
    result = run_rollout(plan, weights, root / "validation", sequence=assets, base_config=base,
                         overrides={"steps": 2, "save_stride": 1, "check_stride": 1})
    assert result["status"] == "complete"
    (root / "training.yaml").write_text(yaml.safe_dump(config.to_dict(), allow_unicode=True), encoding="utf-8")
    print("VERIFIED preparation, cancellation checkpoint, resume, inference from new weights")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        directory = Path(sys.argv[1]).resolve()
        directory.mkdir(parents=True)
        verify(directory)
    else:
        with TemporaryDirectory(prefix="NeDO-training-") as directory:
            verify(Path(directory))
