"""Paths for installed presets and locally imported assets."""

from dataclasses import replace
import json
from pathlib import Path
import math
import uuid

import yaml


ROOT = Path(__file__).resolve().parent.parent
PRESETS = ROOT / "examples" / "configs"
PREFERRED_WEIGHT = "2026-12-08.pt"
WEIGHT_HASHES = {
    "2026-12-05.pt": "2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f",
    "2026-12-08.pt": "5df65e05d5b5f9247aa3b35abc78bd22505d395375afcaa14f8263476f85762a",
}


class _ConfigLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        # Check explicit entries before SafeLoader expands YAML merge keys.
        seen = set()
        for key, _ in node.value:
            if isinstance(key, yaml.ScalarNode):
                name = "<<" if key.tag == "tag:yaml.org,2002:merge" else self.construct_object(key)
                if name in seen:
                    raise ValueError(f"第 {key.start_mark.line + 1} 行重复设置了 {name}")
                seen.add(name)
        return super().construct_mapping(node, deep=deep)


def yaml_mapping(path):
    path = Path(path)
    try:
        value = yaml.load(path.read_text(encoding="utf-8-sig"), Loader=_ConfigLoader)
    except (yaml.YAMLError, ValueError) as error:
        raise ValueError(f"YAML 格式错误 {path} · {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"配置须为 YAML 映射：{path}")
    return value


def check_keys(section, mapping, allowed):
    unknown = [str(key) for key in mapping if key not in allowed]
    if unknown:
        raise ValueError(f"{section} 中存在无法识别的设置 · {'、'.join(unknown)}")


def parse_overrides(text, disable_cuda_graph=False):
    def unique_fields(pairs):
        values = {}
        for name, value in pairs:
            if name in values:
                raise ValueError(f"覆盖配置重复设置了 {name}")
            values[name] = value
        return values

    if not isinstance(text, str) or type(disable_cuda_graph) is not bool:
        raise ValueError("需要 JSON 文本和有效的 CUDA Graph 开关")
    overrides = json.loads(text.strip() or "{}", object_pairs_hook=unique_fields)
    if not isinstance(overrides, dict):
        raise ValueError("覆盖配置需要 JSON 对象")
    json.dumps(overrides, allow_nan=False)
    if disable_cuda_graph:
        solver = overrides.get("solver", {})
        if not isinstance(solver, dict):
            raise ValueError("solver 覆盖配置需要 JSON 对象")
        overrides["solver"] = {**solver, "cuda_graph": False}
    return overrides


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _vector(name, values, length, valid=_number):
    if (not isinstance(values, (list, tuple)) or len(values) != length
            or not all(valid(x) for x in values)):
        raise ValueError(f"{name} 需要 {length} 个有效数值")


def validate_render(render):
    check_keys("render", render, ("resolution", "center", "direction", "parallel_scale"))
    if "resolution" in render:
        validate_resolution(render["resolution"])
    for key in ("center", "direction"):
        if key in render:
            _vector(f"render.{key}", render[key], 3)
    if "direction" in render and not any(render["direction"]):
        raise ValueError("render.direction 不能为零向量")
    scale = render.get("parallel_scale", 1)
    if not _number(scale) or scale <= 0:
        raise ValueError("render.parallel_scale 必须是正数")


def _validate_scene(scene):
    kind = scene.get("type")
    fields = {
        "cloth_sphere": ("layers", "resolution", "side", "height", "layer_gap", "layer_rotation_step_degrees",
                         "sphere_subdivisions", "sphere_radius", "ground_side", "ground_thickness",
                         "settle_seconds", "rotation_seconds", "hold_seconds"),
        "layered_beam": ("cells", "bands", "cell_size", "vertical", "band_young", "band_densities", "duration"),
        "twist": ("turns_per_side", "angular_velocity"),
        "teapot": ("initialization", "seed", "duration"),
        "squishy_ball": ("diameter", "drop_height", "ground_side", "ground_thickness", "tilt_degrees", "duration"),
    }
    if not isinstance(kind, str) or kind not in fields:
        raise ValueError(f"未知的 scene.type {kind}")
    check_keys("scene", scene, ("type", *fields[kind]))
    positive = []
    nonnegative = []
    if kind in ("layered_beam", "teapot", "squishy_ball"):
        positive.append("duration")
    if kind in ("cloth_sphere", "squishy_ball"):
        positive.extend(("ground_side", "ground_thickness"))
    if kind == "cloth_sphere":
        for key, minimum in (("layers", 1), ("resolution", 2), ("sphere_subdivisions", 0)):
            if type(scene.get(key)) is not int or scene[key] < minimum:
                raise ValueError(f"scene.{key} 必须为不小于 {minimum} 的整数")
        positive.extend(("side", "sphere_radius", "rotation_seconds"))
        nonnegative.extend(("layer_gap", "settle_seconds", "hold_seconds"))
        if not _number(scene.get("height")) or not _number(scene.get("layer_rotation_step_degrees", 0)):
            raise ValueError("球体场景的高度和旋转角度必须是有限数值")
    elif kind == "layered_beam":
        if type(scene.get("vertical", False)) is not bool:
            raise ValueError("scene.vertical 必须为 true 或 false")
        _vector("scene.cells", scene.get("cells"), 3, lambda x: type(x) is int and x > 0)
        if type(scene.get("bands")) is not int or scene["bands"] < 1:
            raise ValueError("scene.bands 必须是正整数")
        positive.append("cell_size")
        for key in ("band_young", "band_densities"):
            if key in scene:
                _vector(f"scene.{key}", scene[key], 2, lambda x: _number(x) and x > 0)
    elif kind == "twist":
        turns, speed = scene.get("turns_per_side"), scene.get("angular_velocity")
        if not _number(turns) or not _number(speed) or speed == 0 or turns / speed <= 0:
            raise ValueError("scene.turns_per_side 与 angular_velocity 必须构成正时长")
    elif kind == "teapot":
        if scene.get("initialization") not in ("flat", "random"):
            raise ValueError("scene.initialization 必须是 flat 或 random")
        if scene["initialization"] == "random" and (type(scene.get("seed")) is not int or scene["seed"] < 0):
            raise ValueError("scene.seed 必须是非负整数")
    elif kind == "squishy_ball":
        positive.append("diameter")
        nonnegative.append("drop_height")
        if "tilt_degrees" in scene:
            _vector("scene.tilt_degrees", scene["tilt_degrees"], 3)
    for key in positive:
        if not _number(scene.get(key)) or scene[key] <= 0:
            raise ValueError(f"scene.{key} 必须是正数")
    for key in nonnegative:
        if not _number(scene.get(key)) or scene[key] < 0:
            raise ValueError(f"scene.{key} 必须是非负数")


def scene_plan(path, overrides=None):
    """Merge and validate the same plan for scene inspection and execution."""
    plan = yaml_mapping(path)
    sections = ("physics", "solver", "material", "scene", "render", "body_motion")
    if overrides is not None and not isinstance(overrides, dict):
        raise ValueError("覆盖配置需要 JSON 对象")
    for source in (plan, overrides or {}):
        for key in sections:
            if key in source and not isinstance(source[key], dict):
                raise ValueError(f"{key} 配置需要对象")
    for key, value in (overrides or {}).items():
        plan[key] = {**plan.get(key, {}), **value} if key in sections else value
    check_keys("场景配置", plan, (*sections, "base_config", "steps", "save_stride", "check_stride", "sequence",
                                    "attachment_stiffness", "stitch_stiffness", "exclude_hand_contact", "hold_seconds"))
    if not isinstance(plan.get("base_config"), str) or not plan["base_config"].strip():
        raise ValueError("缺少 base_config 基础配置路径")
    if "sequence" in plan and (not isinstance(plan["sequence"], str) or not plan["sequence"].strip()):
        raise ValueError("sequence 需要有效的资产路径")
    for key in ("save_stride", "check_stride"):
        if type(plan.get(key)) is not int or plan[key] < 1:
            raise ValueError(f"{key} 必须是正整数")
    if "steps" in plan and (type(plan["steps"]) is not int or plan["steps"] < 0):
        raise ValueError("steps 必须是非负整数")
    if "scene" in plan:
        _validate_scene(plan["scene"])
    for key in ("attachment_stiffness", "stitch_stiffness"):
        if key in plan and (not _number(plan[key]) or plan[key] < 0):
            raise ValueError(f"{key} 必须是非负数")
    if type(plan.get("exclude_hand_contact", False)) is not bool:
        raise ValueError("exclude_hand_contact 必须为 true 或 false")
    kind = plan.get("scene", {}).get("type")
    if kind not in (None, "twist") and plan.get("exclude_hand_contact"):
        raise ValueError("排除手部碰撞需要带有去手三角面数据的录制场景")
    if kind in ("layered_beam", "teapot") and "body_motion" in plan:
        raise ValueError("该场景没有可供 body_motion 使用的碰撞体")
    if "body_motion" in plan:
        motion = plan["body_motion"]
        interval = motion.get("refresh_interval")
        if interval is not None and (type(interval) is not int or interval < 1):
            raise ValueError("body_motion.refresh_interval 需要正整数或 null")
        if type(motion.get("self_contact", False)) is not bool:
            raise ValueError("body_motion.self_contact 必须为 true 或 false")
        radius = motion.get("pair_contact_radius")
        stiffness = motion.get("pair_contact_stiffness", 0)
        if radius is not None and (not _number(radius) or radius <= 0):
            raise ValueError("body_motion.pair_contact_radius 必须是正数或 null")
        if not _number(stiffness) or stiffness < 0:
            raise ValueError("body_motion.pair_contact_stiffness 必须是非负数")
        unknown = set(motion) - {"pair_contact_stiffness", "pair_contact_radius", "refresh_interval", "self_contact"}
        if unknown:
            raise ValueError(f"未知的 body_motion 参数 {next(iter(unknown))}")
    if "hold_seconds" in plan:
        if "scene" in plan or not _number(plan["hold_seconds"]) or plan["hold_seconds"] < 0:
            raise ValueError("顶层 hold_seconds 只适用于录制场景，且必须是非负数")
    validate_render(plan.get("render", {}))
    for section in sections:
        for key, value in plan.get(section, {}).items():
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"{section}.{key} 必须是有限数值")
    return plan


def validate_resolution(size):
    if (not isinstance(size, (list, tuple)) or len(size) != 2 or
            any(type(x) is not int or x < 2 or x % 2 for x in size)):
        raise ValueError("MP4 宽度和高度必须为正偶数")
    return size


def scene_config(plan, base):
    from .config import TetMaterial, load_config

    config = load_config(base)
    material = plan.get("material", {})
    if plan.get("scene", {}).get("type") in ("layered_beam", "squishy_ball", "teapot"):
        TetMaterial(**material)
    else:
        config = replace(config, material=replace(config.material, **material))
    return replace(config, physics=replace(config.physics, **plan.get("physics", {})),
                   solver=replace(config.solver, **plan.get("solver", {})))


def scene_inputs(preset="", config_path="", asset_root="", overrides=None):
    """Keep arbitrary input YAML paths relative to that YAML."""
    if config_path:
        path = Path(config_path).expanduser().resolve()
    else:
        path = next((file for file in PRESETS.glob("*.yaml") if file.stem == preset), None)
        if path is None:
            raise ValueError(f"未知场景：{preset}")

    plan = scene_plan(path, overrides)
    sequence = Path(plan["sequence"]).expanduser() if plan.get("sequence") else None
    if sequence and not sequence.is_absolute() and (
            path.parent == PRESETS or (asset_root and "nedo-examples" in sequence.parts)):
        parts = sequence.parts
        root = Path(asset_root).expanduser().resolve() if asset_root else ROOT / "assets" / "examples"
        if "nedo-examples" in parts:
            parts = parts[parts.index("nedo-examples") + 1:]
        sequence = root.joinpath(*parts).resolve()
    elif sequence:
        sequence = (path.parent / sequence).resolve()
    base = (path.parent / Path(plan["base_config"]).expanduser()).resolve()
    scene_config(plan, base)
    kind = plan.get("scene", {}).get("type")
    if sequence:
        required = (sequence,) if kind in ("squishy_ball", "teapot") else (
            sequence / "garment.npz", sequence / "body.npz"
        )
        missing = [str(file) for file in required if not file.is_file()]
        if missing:
            raise FileNotFoundError("场景缺少文件：" + "、".join(missing))
    elif kind not in ("cloth_sphere", "layered_beam"):
        raise ValueError("该场景需要 sequence 资产路径")
    return path, sequence, base


def new_rollout_path(root, preset):
    return Path(root) / f"{Path(preset).stem[:40]}-{uuid.uuid4().hex[:12]}"
