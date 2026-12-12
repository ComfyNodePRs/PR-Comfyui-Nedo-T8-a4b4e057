from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from ..config import Material, NetworkConfig, PhysicsConfig, SolverConfig, load_config
from ..resources import _number, check_keys, yaml_mapping

DEFAULT_MATERIAL_RANGES = {
    "density": (0.1, 1.0),
    "tri_ke": (5.0, 25.0),
    "tri_ka": (10.0, 50.0),
    "edge_ke": (1e-6, 0.005),
    "friction": (0.1, 1.5),
}


def _bounds(name, values):
    if (not isinstance(values, (tuple, list)) or len(values) != 2 or
            not all(map(_number, values)) or values[0] > values[1]):
        raise ValueError(f"{name} 需要按从小到大排列的两个有限数值")


@dataclass(frozen=True)
class DataConfig:
    smpl_root: str = "../datasets/SMPL_python_v.1.1.0"
    hood_root: str = "../datasets/hood_data"
    ccraft_root: str = "../datasets/ccraft_data"
    vto_root: str = "../datasets/vto-dataset/dress"
    motion_root: str = "../datasets/vto-dataset/motions_dress_shape01_30hz"
    cache_root: str | None = None
    hood_garments: list[str] = field(default_factory=lambda: [
        "tshirt", "dress", "longsleeve", "pants", "shorts", "tank", "tshirt_unzipped"])
    ccraft_garments: list[str] = field(default_factory=list)
    body_shape_range: list[float] = field(default_factory=lambda: [-3.0, 3.0])

    def __post_init__(self):
        _bounds("data.body_shape_range", self.body_shape_range)
        for name in ("hood_garments", "ccraft_garments"):
            garments = getattr(self, name)
            if (not isinstance(garments, (list, tuple))
                    or any(not isinstance(g, str) or not g.strip() for g in garments)
                    or len(set(garments)) != len(garments)):
                raise ValueError(f"data.{name} 需要不重复的服装名称列表")
        if set(self.hood_garments).intersection("ccraft/" + name for name in self.ccraft_garments):
            raise ValueError("HOOD 与 ContourCraft 的服装标识重复")


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 500000
    pool_size: int = 12
    batch_size: int = 8
    dt_subdivisions: list[int] = field(default_factory=lambda: [10])
    iteration_budgets: list[int] | None = field(default_factory=lambda: [10, 20, 30])
    optimizer: str = "muon"
    weight_decay: float = 1e-6
    lr_schedule: list = field(default_factory=lambda: [
        {"step": 0, "rate": 1e-4, "interpolation": "linear"},
        {"step": 500000, "rate": 1e-7, "interpolation": "cosine"},
    ])
    horizons: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32, 64, 128])
    horizon_caps: dict[int, int] = field(default_factory=lambda: {32: 2, 64: 2, 128: 2})
    horizon_unlock_steps: int = 5000
    horizon_max_active: int = 6
    contact_scale_start: float = 1 / 300
    contact_ramp_steps: int = 100000
    cloth_contact_prob: float = 1.0
    material_ranges: dict[str, list[float]] = field(default_factory=lambda: {
        name: list(bounds) for name, bounds in DEFAULT_MATERIAL_RANGES.items()})
    max_edge_ratio: float = 4.0
    max_bad_edge_fraction: float = 0.05
    log_every: int = 100
    save_every: int = 10000

    def __post_init__(self):
        for key in ("steps", "pool_size", "batch_size", "log_every", "save_every", "horizon_max_active"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"train.{key} 必须是正整数")
        if self.batch_size > self.pool_size:
            raise ValueError("训练批量不能超过片段池大小")
        if self.optimizer not in ("muon", "adamw"):
            raise ValueError("训练优化器必须为 muon 或 adamw")
        for key in ("horizons", "dt_subdivisions", "iteration_budgets"):
            values = getattr(self, key)
            if key == "iteration_budgets" and values is None:
                continue
            if not isinstance(values, (list, tuple)) or not values or any(type(n) is not int or n < 1 for n in values):
                raise ValueError(f"train.{key} 必须包含正整数")
        for key in ("horizon_unlock_steps", "contact_ramp_steps"):
            value = getattr(self, key)
            if type(value) is not int or value < 0:
                raise ValueError(f"train.{key} 需要非负整数")
        if len(set(self.horizons)) != len(self.horizons):
            raise ValueError("train.horizons 不能包含重复时长")
        if not isinstance(self.horizon_caps, dict) or any(
                type(key) is not int or key <= 0 or type(cap) is not int or cap < 0
                for key, cap in self.horizon_caps.items()):
            raise ValueError("train.horizon_caps 需要正整数时长和非负整数容量")
        # Check every window that will actually open during this run.
        windows = [self.horizons]
        if self.horizon_unlock_steps:
            last = min(len(self.horizons), 1 + self.steps // self.horizon_unlock_steps)
            windows = [self.horizons[max(0, i - self.horizon_max_active):i] for i in range(1, last + 1)]
        for window in windows:
            if sum(self.horizon_caps.get(h, self.pool_size) for h in window) < self.pool_size:
                raise ValueError(f"train.horizon_caps 在时长 {window} 下不足以填满片段池")
        for key in ("cloth_contact_prob", "max_bad_edge_fraction", "contact_scale_start"):
            value = getattr(self, key)
            if not _number(value) or not 0 <= value <= 1:
                raise ValueError(f"train.{key} 须在 0 和 1 之间")
        if not _number(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("train.weight_decay 须为非负数")
        if not _number(self.max_edge_ratio) or self.max_edge_ratio <= 0:
            raise ValueError("train.max_edge_ratio 须为正数")
        if not isinstance(self.lr_schedule, (tuple, list)) or not self.lr_schedule:
            raise ValueError("train.lr_schedule 不能为空")
        previous = -1
        for node in self.lr_schedule:
            if isinstance(node, dict):
                check_keys("train.lr_schedule", node, ("step", "rate", "interpolation"))
            if (not isinstance(node, dict) or type(node.get("step")) is not int or node["step"] <= previous
                    or not _number(node.get("rate")) or node["rate"] < 0):
                raise ValueError("train.lr_schedule 步数须为严格递增的非负整数，学习率须为非负数")
            if node.get("interpolation", "linear" if previous < 0 else None) not in ("linear", "cosine"):
                raise ValueError("train.lr_schedule 插值方式须为 linear 或 cosine")
            previous = node["step"]
        if not isinstance(self.material_ranges, dict):
            raise ValueError("train.material_ranges 必须是材料参数范围映射")
        for name, bounds in self.material_ranges.items():
            if name not in Material.__dataclass_fields__:
                raise ValueError(f"未知的材料参数 {name}")
            _bounds(f"train.material_ranges.{name}", bounds)
            if bounds[0] < 0 or (name in ("edge_ke", "density") and bounds[0] == 0):
                raise ValueError(f"train.material_ranges.{name} 取值下限无效")


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 317
    data: DataConfig = field(default_factory=DataConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    material: Material = field(default_factory=Material)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def __post_init__(self):
        if type(self.seed) is not int or not -(2**63) <= self.seed < 2**64:
            raise ValueError("seed 必须是 PyTorch 支持的整数种子")

    def to_dict(self) -> dict:
        return asdict(self)


_DATA_PATH_FIELDS = ("smpl_root", "hood_root", "ccraft_root", "vto_root", "motion_root")


def load_train_config(path: str | Path, *, _parents=()) -> TrainingConfig:
    path = Path(path).expanduser().resolve()
    if path in _parents:
        raise ValueError(f"训练配置包含循环引用 · {path}")
    root = path.parent
    raw = yaml_mapping(path)
    check_keys("训练配置", raw, ("base_config", *TrainingConfig.__dataclass_fields__))
    for key in ("data", "train", "network", "material", "physics", "solver"):
        if not isinstance(raw.get(key, {}), dict):
            raise ValueError(f"{key} 配置应当是映射")

    def resolve_path(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"训练配置路径无效 · {value!r}")
        return (root / Path(value).expanduser()).resolve()

    is_train_parent = False
    if "base_config" in raw:
        base_path = resolve_path(raw["base_config"])
        base_raw = yaml_mapping(base_path)
        check_keys("基础配置", base_raw, ("base_config", *TrainingConfig.__dataclass_fields__))
        is_train_parent = any(k in base_raw for k in ("data", "train", "base_config", "seed"))
        if is_train_parent:
            parent = load_train_config(base_path, _parents=(*_parents, path))
        else:
            base = load_config(base_path)
            parent = TrainingConfig(
                network=base.network, material=base.material,
                physics=base.physics, solver=base.solver,
            )
    else:
        parent = TrainingConfig()

    raw_data = dict(raw.get("data") or {})
    if raw_data.get("cache_root") is not None:
        raw_data["cache_root"] = str(resolve_path(raw_data["cache_root"]))
        if not parent.data.cache_root or Path(raw_data["cache_root"]) != Path(parent.data.cache_root):
            raw_data.setdefault("motion_root", str(Path(raw_data["cache_root"]) / "motions"))
    for key in _DATA_PATH_FIELDS:
        if key in raw_data:
            raw_data[key] = str(resolve_path(raw_data[key]))
    data = replace(parent.data, **raw_data)
    if not is_train_parent:
        data = replace(data, **{key: str((root / getattr(data, key)).resolve()) for key in _DATA_PATH_FIELDS})

    return TrainingConfig(
        seed=raw.get("seed", parent.seed),
        data=data,
        network=replace(parent.network, **(raw.get("network") or {})),
        material=replace(parent.material, **(raw.get("material") or {})),
        physics=replace(parent.physics, **(raw.get("physics") or {})),
        solver=replace(parent.solver, **(raw.get("solver") or {})),
        train=replace(parent.train, **(raw.get("train") or {})),
    )
