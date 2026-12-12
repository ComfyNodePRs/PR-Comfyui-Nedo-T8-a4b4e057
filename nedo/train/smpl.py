from functools import lru_cache
from pathlib import Path
import pickle

import numpy as np
from scipy.spatial import cKDTree
import torch
import trimesh

from ..collision.body import BodyContactQuery
from ..config import resolve_device


_SMPL_FILES = {
    "female": "basicmodel_f_lbs_10_207_0_v1.1.0.pkl",
    "male": "basicmodel_m_lbs_10_207_0_v1.1.0.pkl",
    "neutral": "basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl",
}


class _ChumpyArray:
    def __setstate__(self, state):
        self.__dict__.update(state)


class _ModelUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("chumpy.ch", "Ch"):
            return _ChumpyArray
        if (module, name) == ("scipy.sparse.csc", "csc_matrix"):
            from scipy.sparse import csc_matrix
            return csc_matrix
        return super().find_class(module, name)


def resolve_smpl_file(smpl_root: Path, gender: str = "female") -> Path:
    """Locate the SMPL .pkl file inside an unpacked SMPL directory (or accept a direct .pkl path)."""
    path = Path(smpl_root).resolve()
    if path.suffix.lower() == ".zip":
        raise ValueError(f"smpl_root must be an unpacked directory (not a .zip archive): {path}")
    if path.is_file():
        if path.suffix.lower() != ".pkl":
            raise ValueError(f"请选择解压后的 SMPL 模型目录或 .pkl 文件 · {path}")
        if path.name.lower() in _SMPL_FILES.values() and path.name.lower() != _SMPL_FILES[gender]:
            return resolve_smpl_file(path.parent, gender)
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"SMPL directory not found: {path}")
    filename = _SMPL_FILES[gender]
    for candidate in (path / filename, path / "smpl" / "models" / filename, path / "models" / filename):
        if candidate.is_file():
            return candidate
    matches = sorted(path.rglob(filename))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Could not find '{filename}' under SMPL directory: {path}")


def _model(path: Path, gender="female") -> dict[str, torch.Tensor]:
    return _model_on_device(path, gender, "cpu")


@lru_cache(maxsize=4)
def _read_model(model_file, version):
    with model_file.open("rb") as handle:
        raw = _ModelUnpickler(handle, encoding="latin1").load()
    if not isinstance(raw, dict):
        raise ValueError(f"SMPL 文件缺少模型字段 · {model_file}")

    def array(key, shape, *, index=False):
        val = raw.get(key)
        if isinstance(val, _ChumpyArray):
            val = val.x
        if key == "J_regressor" and hasattr(val, "toarray"):
            val = val.toarray()
        value = np.asarray(val)
        if key == "posedirs" and value.shape == (shape[0] * 3, 207):
            value = value.reshape(shape)
        if (value.ndim != len(shape) or any(n is not None and n != m for n,m in zip(shape,value.shape))
                or value.dtype.kind not in ("iu" if index else "iuf")):
            raise ValueError(f"SMPL 的 {key} 尺寸或数据类型不正确 · {model_file}")
        if not index:
            value = value.astype(np.float32, copy=False)
            if not np.isfinite(value).all():
                raise ValueError(f"SMPL 的 {key} 包含非有限数值 · {model_file}")
        return value

    template = array("v_template", (None, 3))
    n = len(template)
    faces = array("f", (None, 3), index=True)
    if (not len(faces) or faces.min() < 0 or faces.max() >= n
            or np.any(np.diff(np.sort(faces, axis=1), axis=1) == 0)):
        raise ValueError(f"SMPL 三角面索引无效 · {model_file}")
    tree = array("kintree_table", (2, 24), index=True)
    if not np.array_equal(tree[1], np.arange(24)):
        raise ValueError(f"SMPL 的 kintree_table 关节编号与姿态通道不匹配 · {model_file}")
    if np.any(tree[0, 1:] < 0) or np.any(tree[0, 1:] >= np.arange(1, 24)):
        raise ValueError(f"SMPL 的 kintree_table 有无效的父关节 · {model_file}")
    shape = array("shapedirs", (n, 3, None))
    if shape.shape[-1] < 10:
        raise ValueError(f"SMPL 的 shapedirs 缺少形状参数 · {model_file}")
    parents = torch.tensor(tree[0].astype(np.int64))
    parents[0] = -1
    weights = array("weights", (n, 24))
    if np.any(weights < 0) or not np.allclose(weights.sum(1), 1., rtol=0, atol=1e-3):
        raise ValueError(f"SMPL 的 weights 必须非负且每个顶点的权重和应为 1 · {model_file}")
    return {
        "v_template": torch.tensor(template),
        "shapedirs": torch.tensor(shape[:, :, :10]),
        "posedirs": torch.tensor(array("posedirs", (n, 3, 207)).reshape(-1, 207).T.copy()),
        "J_regressor": torch.tensor(array("J_regressor", (24, n))),
        "parents": parents,
        "lbs_weights": torch.tensor(weights),
        "faces": torch.tensor(faces.astype(np.int64)),
    }


def _model_on_device(path: Path, gender: str, device_str: str) -> dict[str, torch.Tensor]:
    file = resolve_smpl_file(path, gender)
    stat = file.stat()
    return _cached_model(file, (stat.st_ino, stat.st_mtime_ns, stat.st_size), device_str)


@lru_cache(maxsize=8)
def _cached_model(file, version, device_str):
    model = _read_model(file, version)
    device = torch.device(device_str)
    if device.type == "cpu":
        return model
    return {key: value.to(device) for key, value in model.items()}


@torch.no_grad()
def body_vertices(model_path: Path, pose: np.ndarray, shape: np.ndarray,
                  translation: np.ndarray, *, gender="female", device=None) -> tuple[torch.Tensor, torch.Tensor]:
    from smplx.lbs import lbs
    dev = torch.device("cpu") if device is None else torch.device(device)
    model = _model_on_device(model_path.resolve(), gender, str(dev))
    arguments = {key: value for key, value in model.items() if key != "faces"}
    vertices, _ = lbs(torch.as_tensor(shape, dtype=torch.float32, device=dev),
                      torch.as_tensor(pose, dtype=torch.float32, device=dev), **arguments)
    return vertices + torch.as_tensor(translation, dtype=torch.float32, device=dev)[:, None], model["faces"]


@torch.no_grad()
def garment_vertices(model_path, garment, pose, betas, indices=None, *, gender="female", device=None):
    from smplx.lbs import batch_rigid_transform, batch_rodrigues, blend_shapes, vertices2joints

    dev = torch.device("cpu") if device is None else torch.device(device)
    model = _model_on_device(Path(model_path).resolve(), gender, str(dev))
    pose = torch.as_tensor(pose, dtype=torch.float32, device=dev)
    betas = torch.as_tensor(betas, dtype=torch.float32, device=dev)
    joints = vertices2joints(model["J_regressor"], model["v_template"] + blend_shapes(betas, model["shapedirs"]))
    rotations = batch_rodrigues(pose.reshape(-1, 3)).reshape(len(pose), 24, 3, 3)
    _, transforms = batch_rigid_transform(rotations, joints, model["parents"], dtype=pose.dtype)
    v = garment["v"].to(dev)
    shape = garment["shapedirs"].to(dev)
    pose_basis = garment["posedirs"].to(dev)
    weights = garment["lbs_weights"].to(dev)
    if indices is not None:
        indices = indices.to(dev)
        v = v[indices]
        shape = shape[indices]
        weights = weights[indices]
        pose_basis = pose_basis.reshape(207, -1, 3)[:, indices].flatten(1)
    shaped = v + blend_shapes(betas, shape)
    offsets = (rotations[:, 1:] - torch.eye(3, dtype=pose.dtype, device=dev)).reshape(len(pose), 207) @ pose_basis
    posed = shaped + offsets.reshape(len(pose), -1, 3)
    transform = (weights @ transforms.reshape(len(pose), 24, 16)).reshape(len(pose), -1, 4, 4)
    homogeneous = torch.cat((posed, torch.ones_like(posed[..., :1])), -1)
    return (transform @ homogeneous[..., None])[..., :3, 0]


def _body_translation(source, target):
    shift = (target.amin(0) + target.amax(0) - source.amin(0) - source.amax(0)) / 2
    tree = cKDTree(target.numpy())
    for _ in range(30):
        _, indices = tree.query((source + shift).numpy())
        delta = (target[indices] - source - shift).median(0).values
        shift += delta
        if delta.norm() < 1e-7:
            break
    return shift


def smpl_weights(weights):
    if (weights.ndim != 2 or weights.shape[1] != 55 or not len(weights)
            or not weights.is_floating_point() or not torch.isfinite(weights).all()
            or (weights < 0).any()):
        raise ValueError("SMPL-X 蒙皮权重需要 55 个非负有限的关节通道")
    result = weights.new_zeros((len(weights), 24))
    result[:, :22] = weights[:, :22]
    result[:, 15] += weights[:, 22:25].sum(1)
    result[:, 22] = weights[:, 25:40].sum(1)
    result[:, 23] = weights[:, 40:55].sum(1)
    total = result.sum(1, keepdim=True)
    if not torch.isfinite(total).all() or (total <= 0).any():
        raise ValueError("SMPL-X 每个顶点的权重和必须是有限正数")
    return result / total


@torch.no_grad()
def transfer_smplx(raw, canonical_root, model_path, clearance):
    source_weights = np.asarray(raw["lbs"]["lbs_weights"])
    if source_weights.dtype.kind not in "iuf" or source_weights.shape != (len(raw["lbs"]["v"]), 55):
        raise ValueError("SMPL-X 蒙皮权重须与服装顶点一一对应，每行包含 55 个实数")
    weights = smpl_weights(torch.from_numpy(source_weights.astype(np.float32)))
    model = _model(Path(model_path).resolve(), raw["gender"])
    source = trimesh.load(Path(canonical_root) / f"smplx_{raw['gender']}.obj", process=False)
    source_body = torch.tensor(np.asarray(source.vertices), dtype=torch.float32)
    source_faces = torch.tensor(np.asarray(source.faces), dtype=torch.long)
    target_body = model["v_template"]
    shift = _body_translation(source_body, target_body)
    template = torch.tensor(np.asarray(raw["lbs"]["v"]), dtype=torch.float32) + shift
    device = resolve_device()
    source_query = BodyContactQuery(source_faces.to(device))
    target_query = BodyContactQuery(model["faces"].to(device))
    old = source_query.query(template.to(device), (source_body + shift).to(device))
    target = target_query.query(template.to(device), target_body.to(device))
    fitted = (target.points + old.clearance.clamp_min(clearance)[:, None] * target.outward_normals).cpu()
    contact = target_query.query(fitted.to(device), target_body.to(device))
    indices = model["faces"][contact.face_ids.cpu()]
    barycentric = contact.barycentric.cpu()[..., None, None]
    shape = (model["shapedirs"][indices] * barycentric).sum(1)
    body_pose = model["posedirs"].reshape(207, -1, 3).permute(1, 2, 0)
    pose = (body_pose[indices] * barycentric).sum(1).permute(2, 0, 1).reshape(207, -1)
    rest = torch.tensor(np.asarray(raw["rest_pos"]), dtype=torch.float32) + shift + fitted - template
    return {
        **raw,
        "rest_pos": rest,
        "model_type": "smpl",
        "lbs": {"v": fitted, "shapedirs": shape, "posedirs": pose, "lbs_weights": weights},
    }
