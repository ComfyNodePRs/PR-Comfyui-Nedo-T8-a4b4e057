from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import torch


def _finite_values(section, values):
    for name, value in values.items():
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{section}.{name} 必须是有限数值")


@dataclass(frozen=True)
class NetworkConfig:
    width: int = 96
    depth: int = 1
    initial_scale: float = 1e-4

    def __post_init__(self):
        if type(self.width) is not int or self.width < 1 or type(self.depth) is not int or self.depth < 0:
            raise ValueError("网络宽度必须为正整数，深度必须为非负整数")
        _finite_values("network", {"initial_scale": self.initial_scale})
        if self.initial_scale <= 0:
            raise ValueError("network.initial_scale 必须为正数")


@dataclass(frozen=True)
class Material:
    density: float = 0.2
    tri_ke: float = 10.0  # N/m (includes thickness)
    tri_ka: float = 20.0
    edge_ke: float = 1e-3  # 0.5 * edge_ke * rest_length * angle^2
    friction: float = 0.6
    cloth_friction: float | None = None

    def __post_init__(self):
        _finite_values("material", {k: v for k, v in vars(self).items() if k != "cloth_friction" or v is not None})
        if self.density <= 0:
            raise ValueError("material.density 必须为正数")
        if min(self.tri_ke, self.tri_ka, self.edge_ke, self.friction, self.cloth_friction or 0) < 0:
            raise ValueError("布料刚度和摩擦系数不能为负数")


@dataclass(frozen=True)
class TetMaterial:
    density: float = 1000.0
    young_modulus: float = 100000.0
    poisson_ratio: float = 0.4
    friction: float = 0.6
    cloth_friction: float | None = None
    lame_shift: bool = True

    def __post_init__(self):
        _finite_values("material", {k: v for k, v in vars(self).items()
                                    if k != "lame_shift" and (k != "cloth_friction" or v is not None)})
        if self.density <= 0 or self.young_modulus <= 0 or not -1 < self.poisson_ratio < 0.5:
            raise ValueError("四面体密度和杨氏模量须为正数，泊松比须在 -1 与 0.5 之间")
        if type(self.lame_shift) is not bool or min(self.friction, self.cloth_friction or 0) < 0:
            raise ValueError("lame_shift 需要布尔值，摩擦系数不能为负数")

    @property
    def lame(self) -> tuple[float, float]:
        e, nu = self.young_modulus, self.poisson_ratio
        mu = e / (2.0 * (1.0 + nu))
        lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return mu, (lam + mu if self.lame_shift else lam)


@dataclass(frozen=True)
class PhysicsConfig:
    dt: float = 1 / 300
    gravity: float = 9.81
    damping_rate: float = 0.0
    body_contact_radius: float = 0.002
    body_contact_stiffness: float = 1000.0
    cloth_contact_radius: float = 0.002
    cloth_contact_stiffness: float = 1000.0
    friction_eps: float = 0.01

    def __post_init__(self):
        _finite_values("physics", vars(self))
        if self.dt <= 0:
            raise ValueError("physics.dt 必须是有限正数")
        if self.friction_eps <= 0:
            raise ValueError("physics.friction_eps 必须是正数")
        for name in ("cloth_contact_stiffness", "body_contact_stiffness", "body_contact_radius",
                     "cloth_contact_radius", "damping_rate"):
            if getattr(self, name) < 0:
                raise ValueError(f"physics.{name} 不能为负数")


@dataclass(frozen=True)
class SolverConfig:
    iterations: int = 30
    cuda_graph: bool = True
    reuse_contacts: bool = False
    dat: bool = False
    query_radius: float = 0.02
    dat_gamma: float = 0.85
    initialization: str = "adaptive"
    rest_exclusion_radius: float = 0.0
    filter_rings: int = 2
    edge_eps: float = 1e-5
    vt_buffer_size: int | None = None
    ee_buffer_size: int | None = None
    grid_row_reserve: tuple[int, int] | None = None
    graph_pair_reserve: tuple[int, int] | None = None

    def __post_init__(self):
        for name in ("iterations", "vt_buffer_size", "ee_buffer_size"):
            value = getattr(self, name)
            if name != "iterations" and value is None:
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"solver.{name} 必须是正整数")
        for name in ("cuda_graph", "reuse_contacts", "dat"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"solver.{name} 必须为 true 或 false")
        for name in ("query_radius", "dat_gamma", "edge_eps"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"solver.{name} 必须是有限正数")
        if self.initialization not in ("inertial", "adaptive", "gravity"):
            raise ValueError(f"Unknown initialization mode: {self.initialization!r}")
        if type(self.filter_rings) is not int or self.filter_rings < 0:
            raise ValueError("solver.filter_rings 必须是非负整数")
        _finite_values("solver", {"rest_exclusion_radius": self.rest_exclusion_radius})
        if self.rest_exclusion_radius < 0:
            raise ValueError("solver.rest_exclusion_radius 不能为负数")
        for name in ("grid_row_reserve", "graph_pair_reserve"):
            value = getattr(self, name)
            if value is None:
                continue
            if not isinstance(value, (list, tuple)) or len(value) != 2 or any(type(n) is not int or n < 0 for n in value):
                raise ValueError(f"solver.{name} 必须包含两个非负整数")
            object.__setattr__(self, name, tuple(value))


@dataclass(frozen=True)
class Config:
    network: NetworkConfig = field(default_factory=NetworkConfig)
    material: Material = field(default_factory=Material)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)


def load_config(path: str | Path) -> Config:
    from .resources import check_keys, yaml_mapping

    raw = yaml_mapping(path)
    sections = {"network": NetworkConfig, "material": Material,
                "physics": PhysicsConfig, "solver": SolverConfig}
    check_keys("基础配置", raw, sections)
    for name in sections:
        if not isinstance(raw.get(name, {}), dict):
            raise ValueError(f"{name} 配置应当是映射")
    return Config(**{name: cls(**raw.get(name, {})) for name, cls in sections.items()})


def resolve_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("NeDO requires a CUDA GPU")
    return torch.device("cuda", torch.cuda.current_device())


def inference_weights(checkpoint):
    if any(not isinstance(value, torch.Tensor) or not value.is_floating_point()
           for value in checkpoint["network"].values()):
        raise ValueError("网络参数必须为实浮点张量")
    network = {key: value.detach().cpu() for key, value in checkpoint["network"].items()}
    return {"network": network, "config": {"network": checkpoint["config"]["network"]}}


def save_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    tmp = Path(handle.name)
    try:
        with handle:
            torch.save(payload, handle)
        for attempt in range(8):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(.03 * (attempt + 1))
    finally:
        tmp.unlink(missing_ok=True)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def load_inference_network(path):
    """Use the same strict CPU check in workbench preflight and in both runtimes."""
    from .nn.network import LearnedOptimizer

    try:
        weights = inference_weights(load_checkpoint(path))
        config = NetworkConfig(**weights["config"]["network"])
        # Creating the network initializes parameters temporarily. Leave the host RNG intact.
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            network = LearnedOptimizer(**vars(config)).eval()
        network.load_state_dict(weights["network"])
        if not all(torch.isfinite(p).all() for p in network.parameters()):
            raise ValueError("权重含非有限数值")
        return network
    except Exception as error:
        raise ValueError(f"无法加载 NeDO 权重 {path}，请使用有效的 .pt 文件。{str(error)[:200]}") from error
