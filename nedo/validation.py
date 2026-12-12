"""Validate external mesh data on CPU before constructing any device tensors."""

from pathlib import Path
from zipfile import BadZipFile
import zlib

import numpy as np


def _load(path, fields):
    try:
        with np.load(path, allow_pickle=False) as source:
            return {name: source[name] for name in fields if name in source}
    except (OSError, ValueError, EOFError, BadZipFile, TypeError, zlib.error) as error:
        raise ValueError(f"场景文件无效 · {path} · {error}") from error


def _check(data, name, shape, *, limit=None, required=False):
    value = data.get(name)
    if (value is None or value.ndim != len(shape)
            or any(size is not None and value.shape[i] != size for i, size in enumerate(shape))
            or (required and not len(value))):
        raise ValueError(f"场景字段 {name} 缺失或形状不符合 {shape}")
    if limit is not None:
        if value.dtype.kind not in "iu" or (value.size and (value.min() < 0 or value.max() >= limit)):
            raise ValueError(f"场景字段 {name} 需要范围在 [0, {limit}) 的整数索引")
    elif value.dtype.kind not in "iuf" or not np.isfinite(value).all():
        raise ValueError(f"场景字段 {name} 必须是有限数值")
    elif value.dtype.kind == "f" and value.dtype.itemsize > 4 and name not in ("timestamps", "component_id"):
        if value.size and max(abs(float(value.min())), abs(float(value.max()))) > float(np.finfo(np.float32).max):
            raise ValueError(f"场景字段 {name} 超出单精度浮点数范围")
    return value


def load_recording(path, plan=None):
    path = Path(path)
    attachments = ("cloth_vertex_ids", "body_vertex_ids", "barycentric", "local_offset")
    garment = _load(path / "garment.npz", ("rest", "triangles", "cloth_positions", "cloth_velocities",
                                          "component_id", "stitch_indices", "stitch_ratio", *attachments))
    n = len(_check(garment, "rest", (None, 3), required=True))
    faces = _check(garment, "triangles", (None, 3), limit=n, required=True)
    if not np.bincount(faces.ravel().astype(np.intp, copy=False), minlength=n).all():
        raise ValueError("服装包含未连接到三角面的顶点")
    rest = garment["rest"].astype(np.float32, copy=False)
    corners = rest[faces]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    if not np.isfinite(normal).all() or np.any(np.all(normal == 0, axis=1)):
        raise ValueError("场景 triangles 存在退化或面积无效的三角面")
    for name in ("cloth_positions", "cloth_velocities"):
        _check(garment, name, (n, 3))
    components = _check(garment, "component_id", (n,))
    if components.dtype.kind == "f":
        if (np.any(components != np.trunc(components)) or components.min() < -(2**63)
                or components.max() >= 2**63):
            raise ValueError("场景 component_id 需要整数编号")
        garment["component_id"] = components.astype(np.int64)
    if "stitch_indices" in garment or "stitch_ratio" in garment:
        stitches = _check(garment, "stitch_indices", (None, 3), limit=n)
        if len(stitches) or "stitch_ratio" in garment:
            ratios = _check(garment, "stitch_ratio", (len(stitches),))
            if np.any((ratios < 0) | (ratios > 1)):
                raise ValueError("场景 stitch_ratio 需要在 0 至 1 之间")

    body = _load(path / "body.npz", ("vertices", "timestamps", "body_triangles", "body_triangles_without_hands"))
    frames, vertices, _ = _check(body, "vertices", (None, None, 3), required=True).shape
    times = _check(body, "timestamps", (frames,))
    if np.any(times[1:] <= times[:-1]):
        raise ValueError("场景 timestamps 必须严格递增")
    # Interpolate in elapsed seconds. Adding a small step to a large absolute
    # start timestamp can discard the entire step, even with float64.
    if times.dtype.kind in "iu":
        origin = int(times[0])
        elapsed = np.fromiter((int(t) - origin for t in times), dtype=np.float64, count=frames)
    else:
        elapsed = times.astype(np.float64) - float(times[0])
    if not np.isfinite(elapsed).all() or np.any(elapsed[1:] <= elapsed[:-1]):
        raise ValueError("场景 timestamps 换算为相对时间后超出有效精度")
    body["timestamps"] = elapsed
    for key in ("body_triangles", "body_triangles_without_hands"):
        if key == "body_triangles_without_hands" and key not in body:
            continue
        triangles = _check(body, key, (None, 3), limit=vertices)
        if np.any(np.diff(np.sort(triangles, axis=1), axis=1) == 0):
            raise ValueError(f"场景 {key} 的三角面不能含重复顶点")
    if plan is not None:
        if plan.get("exclude_hand_contact") and "body_triangles_without_hands" not in body:
            raise ValueError("排除手部碰撞需要 body_triangles_without_hands")
        if len(garment.get("stitch_indices", ())) and "stitch_stiffness" not in plan:
            raise ValueError("带缝合边的场景需要指定 stitch_stiffness")
        selected = "body_triangles_without_hands" if plan.get("exclude_hand_contact") else "body_triangles"
        if "body_motion" in plan and not len(body[selected]):
            raise ValueError("body_motion 需要有效的人体碰撞面")
    if any(key in garment for key in attachments):
        count = len(_check(garment, "cloth_vertex_ids", (None,), limit=n))
        ids = _check(garment, "body_vertex_ids", (count, 3), limit=vertices)
        if np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0):
            raise ValueError("场景 body_vertex_ids 每个附着点需要三个不同的人体顶点")
        for name in ("barycentric", "local_offset"):
            _check(garment, name, (count, 3))
        if not np.allclose(garment["barycentric"].sum(1, dtype=np.float64), 1, rtol=0, atol=1e-4):
            raise ValueError("场景 barycentric 每个附着点的重心权重和应为 1")
    return garment, body


def load_tet_mesh(path, kind):
    key = "rest" if kind == "teapot" else "vertices"
    mesh = _load(path, (key, "tets", "skin_tets", "skin_weights", "faces"))
    points = _check(mesh, key, (None, 3), required=True)
    if not np.any(points != points[0]):
        raise ValueError(f"场景字段 {key} 的所有顶点重合")
    indices = _check(mesh, "tets", (None, 4), limit=len(points), required=True)
    if not np.bincount(indices.ravel().astype(np.intp, copy=False), minlength=len(points)).all():
        raise ValueError("场景中存在不属于任何四面体的顶点")
    for start in range(0, len(indices), 32768):
        corners = points[indices[start:start+32768]].astype(np.float64, copy=False)
        if kind == "teapot":
            # The solver consumes absolute float32 coordinates. Meshes with
            # large offsets may collapse even when their float64 volume is valid.
            corners = corners.astype(np.float32).astype(np.float64)
        edges = corners[:, 1:] - corners[:, :1]
        volume6 = np.einsum("ij,ij->i", edges[:, 0], np.cross(edges[:, 1], edges[:, 2]))
        if not np.isfinite(volume6).all() or np.any(volume6 <= 0):
            raise ValueError("场景 tets 存在零体积或朝向反转的四面体")
    if "skin_tets" in mesh or "skin_weights" in mesh:
        tets = _check(mesh, "skin_tets", (None, 4), limit=len(points), required=True)
        weights = _check(mesh, "skin_weights", (len(tets), 4))
        faces = _check(mesh, "faces", (None, 3), limit=len(tets), required=True)
        if np.any(np.diff(np.sort(tets, axis=1), axis=1) == 0):
            raise ValueError("skin_tets 需要四个不同的顶点")
        if not np.allclose(weights.sum(1, dtype=np.float64), 1, rtol=0, atol=1e-4):
            raise ValueError("skin_weights 每个顶点的权重和应为 1")
        if np.any(np.diff(np.sort(faces, axis=1), axis=1) == 0):
            raise ValueError("蒙皮 faces 需要三个不同的顶点")
    return mesh
