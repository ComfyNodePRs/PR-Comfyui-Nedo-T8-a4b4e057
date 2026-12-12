"""Prepare garment assets and cache 30 Hz source motions for training."""

import argparse
import json
import os
from pathlib import Path
import pickle
from shutil import copyfile
from tempfile import TemporaryDirectory, gettempdir
from zipfile import ZipFile

import numpy as np
import torch

from nedo.train import load_train_config
from nedo.train.cache_paths import MOTION_INDEX, garment_cache, vto_motion_sources
from nedo.train.dataset import motion_arrays
from nedo.train.files import FileBatch
from nedo.train.resources import ccraft_source, validate_garment


def _write_garment(asset, pending):
    # Torch uses "archive" instead of the filename as the ZIP prefix on
    # non-ASCII paths. Preserve the original cache hashes across moves.
    if str(pending).isascii() or not pending.name.isascii():
        torch.save(asset, pending)
        return
    if gettempdir().isascii():
        temp = TemporaryDirectory(prefix="nedo-")
    else:
        # A relative path also works with a non-ASCII Windows user profile.
        try:
            temp = TemporaryDirectory(dir=".", prefix=".nedo-")
        except OSError:
            torch.save(asset, pending)
            return
    with temp as folder:
        local = Path(folder) / pending.name
        torch.save(asset, local if str(local).isascii() else os.path.relpath(local))
        copyfile(local, pending)


def save_garment(raw, target):
    def float_tensor(value, field):
        data = np.asarray(value)
        if data.dtype.kind not in "iuf":
            raise ValueError(f"服装字段 {field} 必须使用实数 · {target}")
        return torch.as_tensor(data.copy()).float()

    asset = {"rest_pos": float_tensor(raw["rest_pos"], "rest_pos")}
    for name in ("faces", "node_type"):
        value = torch.as_tensor(np.asarray(raw[name]).copy())
        if value.dtype == torch.bool or value.is_complex() or (value.is_floating_point() and
                (not torch.isfinite(value).all() or not torch.equal(value, value.trunc()))):
            raise ValueError(f"服装字段 {name} 必须为有限整数 · {target}")
        asset[name] = value.long() if name == "faces" else value
    asset["gender"] = str(raw.get("gender", "female"))
    asset["lbs"] = {key: float_tensor(raw["lbs"][key], "lbs." + key)
                    for key in ("v", "shapedirs", "posedirs", "lbs_weights")}
    validate_garment(asset, target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with FileBatch() as files:
        _write_garment(asset, files.stage(target))
        files.commit()
    print(f"Prepared {target.stem}: {len(asset['rest_pos'])} vertices", flush=True)


def read_ccraft_asset(root, name):
    source, convert = ccraft_source(root, name)
    if isinstance(source, str):
        with ZipFile(root) as archive, archive.open(source) as handle:
            return pickle.load(handle, encoding="latin1"), convert
    with source.open("rb") as handle:
        return pickle.load(handle, encoding="latin1"), convert


def _stage_garments(config, check_stop, batch):
    data = config.data
    if not data.hood_garments and not data.ccraft_garments:
        raise ValueError("准备服装缓存至少需要选择一件服装")
    if data.hood_garments:
        with (Path(data.hood_root) / "aux_data/garments_dict.pkl").open("rb") as handle:
            garments = pickle.load(handle)
        for name in data.hood_garments:
            check_stop()
            save_garment(garments[name], batch.stage(garment_cache(data, "hood", name)))
    root = Path(data.ccraft_root)
    for name in data.ccraft_garments:
        check_stop()
        raw, convert = read_ccraft_asset(root, name)
        if convert:
            from nedo.train.smpl import transfer_smplx
            if root.is_file():
                raise ValueError("SMPL-X 转换需要先导入含 canonical_meshes 的 ContourCraft 数据目录")
            raw = transfer_smplx(raw, root / "aux_data/body_models/canonical_meshes",
                                data.smpl_root, config.physics.body_contact_radius)
        save_garment(raw, batch.stage(garment_cache(data, "ccraft", name)))


def _stage_motions(config, check_stop, batch):
    data = config.data
    output = Path(data.motion_root)
    output.mkdir(parents=True, exist_ok=True)
    sources = vto_motion_sources(data)
    if not sources:
        raise FileNotFoundError(f"未找到 VTO 动作：{data.vto_root}/simulations/dress_shape01_*.pkl")
    names = []
    for name, path in sources:
        check_stop()
        with path.open("rb") as handle:
            raw = pickle.load(handle, encoding="latin1")
        pose, translation = motion_arrays(raw, path)
        names.append(name + ".npz")
        np.savez_compressed(batch.stage(output / names[-1]), pose=pose, translation=translation)
    batch.stage(output / MOTION_INDEX).write_text(json.dumps(names, indent=2), encoding="utf-8")
    print(f"Prepared {len(sources)} motion sequences", flush=True)


def prepare_garments(config, check_stop=lambda: None):
    with FileBatch() as batch:
        _stage_garments(config, check_stop, batch)
        batch.commit(check_stop)


def prepare_motions(config, check_stop=lambda: None):
    with FileBatch() as batch:
        _stage_motions(config, check_stop, batch)
        batch.commit(check_stop)


def prepare(config, check_stop=lambda: None):
    with FileBatch() as batch:
        _stage_garments(config, check_stop, batch)
        _stage_motions(config, check_stop, batch)
        batch.commit(check_stop)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("train.yaml"))
    prepare(load_train_config(parser.parse_args().config))
