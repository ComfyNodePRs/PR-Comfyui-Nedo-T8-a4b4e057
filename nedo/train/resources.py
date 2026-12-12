"""Resolve training inputs for data preparation, inspection, and resume."""

import hashlib
import os
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import torch

from .cache_paths import garment_cache, motion_files, portable_garment_name, vto_motion_sources
from .dataset import motion_arrays
from .smpl import resolve_smpl_file


def ccraft_source(root, name):
    """Return a path or zip member and whether it requires SMPL-X conversion."""
    for format_name in ("smpl", "smplx"):
        prefix = f"aux_data/garment_dicts/{format_name}"
        if root.is_file() and root.suffix.lower() == ".zip":
            with ZipFile(root) as archive:
                suffix = f"{prefix}/{name}.pkl"
                matches = [path for path in archive.namelist() if path == suffix or path.endswith("/" + suffix)]
            if len(matches) > 1:
                raise ValueError(f"服装源档包含重复成员：{suffix}")
            if matches:
                return matches[0], format_name == "smplx"
        else:
            candidates = [portable_garment_name(name)]
            if Path(name).name == name and ("::" not in name or os.name != "nt"):
                candidates.append(name)
            if Path(name).name == name:
                candidates.append(name.replace("::", "__"))
            for candidate in dict.fromkeys(candidates):
                source = root / prefix / f"{candidate}.pkl"
                if source.is_file():
                    return source, format_name == "smplx"
    raise FileNotFoundError(f"ContourCraft 缺少服装 {name}：{root}")


def selected_garments(data):
    for source, names in (("hood", data.hood_garments), ("ccraft", data.ccraft_garments)):
        for name in names:
            yield source, name, garment_cache(data, source, name)


def inspect_training_data(data):
    hood_source = Path(data.hood_root) / "aux_data/garments_dict.pkl"
    ccraft_root = Path(data.ccraft_root)
    ccraft = []
    for name in data.ccraft_garments:
        try:
            _, convert = ccraft_source(ccraft_root, name)
            status = "需要 SMPL-X 转换" if convert else "已找到"
            if convert and not (ccraft_root / "aux_data/body_models/canonical_meshes").is_dir():
                status += " · 缺少 canonical_meshes 目录"
        except (OSError, ValueError, BadZipFile) as error:
            status = str(error)
        ccraft.append({"name": name, "status": status})
    garments = list(selected_garments(data))
    missing = [f"{source}/{name}" for source, name, file in garments if not file.is_file()]
    motions = motion_files(data)
    models = {}
    for gender in ("female", "male", "neutral"):
        try:
            models[gender] = str(resolve_smpl_file(data.smpl_root, gender))
        except (FileNotFoundError, ValueError):
            pass
    base_vto = Path(data.vto_root) / "simulations"
    return {
        "hood_source": str(hood_source),
        "hood_source_found": hood_source.is_file(),
        "ccraft": ccraft,
        "vto_root": str(base_vto),
        "vto_sources": len(vto_motion_sources(data)),
        "garment_total": len(garments),
        "garment_missing": missing,
        "motions": len(motions),
        "motion_root": str(data.motion_root),
        "smpl_root": str(data.smpl_root),
        "smpl_models": models,
    }


def validate_garment(garment, file):
    if not isinstance(garment, dict) or not all(
        isinstance(garment.get(k), torch.Tensor) for k in ("rest_pos", "faces", "node_type")
    ):
        raise ValueError(f"服装缓存字段缺失 · {file}")
    rest, faces = garment["rest_pos"], garment["faces"]
    if (rest.ndim != 2 or rest.shape[1] != 3 or rest.dtype != torch.float32 or not torch.isfinite(rest).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or faces.dtype not in (torch.int32, torch.int64)
            or faces.min() < 0 or faces.max() >= len(rest)
            or garment["node_type"].numel() != len(rest)):
        raise ValueError(f"服装网格无效，请重新准备数据 · {file}")
    triangles = rest[faces.long()]
    normal = torch.linalg.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    if (not torch.isfinite(normal).all() or (normal == 0).all(dim=1).any()
            or not torch.bincount(faces.flatten().long(), minlength=len(rest)).all()):
        raise ValueError(f"服装有退化三角面或未连接的顶点 · {file}")
    if garment.get("gender") not in ("female", "male", "neutral"):
        raise ValueError(f"服装性别字段无效 · {file}")
    nodes = garment["node_type"]
    if nodes.dtype == torch.bool or nodes.is_complex() or (nodes.is_floating_point() and (
            not torch.isfinite(nodes).all() or not torch.equal(nodes, nodes.trunc()))):
        raise ValueError(f"服装节点类型必须为有限整数 · {file}")
    n = len(rest)
    lbs = garment.get("lbs")
    for key, shape in (("v",(n,3)), ("shapedirs",(n,3,10)), ("posedirs",(207,3*n)), ("lbs_weights",(n,24))):
        value = lbs.get(key) if isinstance(lbs, dict) else None
        if (not isinstance(value, torch.Tensor) or value.shape != shape
                or value.dtype != torch.float32 or not torch.isfinite(value).all()):
            raise ValueError(f"服装蒙皮字段 lbs.{key} 必须是形状为 {shape} 的有限数值 · {file}")
    if (lbs["lbs_weights"] < 0).any() or ((lbs["lbs_weights"].sum(dim=1) - 1).abs() > 1e-3).any():
        raise ValueError(f"服装蒙皮字段 lbs.lbs_weights 应非负且每个顶点的权重和应为 1 · {file}")


def training_manifest(data, check_stop=lambda: None):
    assets = {}
    genders = set()
    garments = list(selected_garments(data))
    if not garments:
        raise ValueError("训练配置至少需要一件服装")
    missing = [f"{source}/{name}" for source, name, file in garments if not file.is_file()]
    if missing:
        raise FileNotFoundError("先准备服装缓存，缺少：" + "、".join(missing))
    motions = motion_files(data)
    if not motions:
        raise FileNotFoundError(f"先准备动作缓存：{data.motion_root}")
    for source, name, file in garments:
        check_stop()
        garment = torch.load(file, weights_only=True, map_location="cpu")
        validate_garment(garment, file)
        genders.add(garment["gender"])
        assets[f"{source}/{name}"] = file
    for gender in sorted(genders):
        assets[f"smpl/{gender}"] = resolve_smpl_file(data.smpl_root, gender)
    for file in motions:
        check_stop()
        try:
            with np.load(file, allow_pickle=False) as arrays:
                motion_arrays(arrays, file)
        except (ValueError, OSError, EOFError, BadZipFile, TypeError) as error:
            raise ValueError(f"动作缓存损坏 · {file} · {error}") from error
        assets[f"motion/{file.name}"] = file
    fingerprints = {}
    for key, file in assets.items():
        check_stop()
        with file.open("rb") as stream:
            fingerprints[key] = hashlib.file_digest(stream, "sha256").hexdigest()
    return fingerprints
