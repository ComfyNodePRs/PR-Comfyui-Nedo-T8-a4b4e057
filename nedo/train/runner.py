from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
from shutil import copyfile
import time
from uuid import uuid4

import torch

from ..config import Material, inference_weights, load_checkpoint, resolve_device, save_checkpoint
from ..nn.network import LearnedOptimizer
from ..state import History, State
from .batch import TrainingBatch, _valid_scales
from .dataset import Sequence
from .files import FileBatch
from .pool import EpisodePool


def learning_rate(config, step: int) -> float:
    nodes = config.lr_schedule
    for left, right in zip(nodes, nodes[1:]):
        if step <= right["step"]:
            span = right["step"] - left["step"]
            fraction = 1.0 if span <= 0 else max(0.0, (step - left["step"]) / span)
            if right["interpolation"] == "cosine":
                fraction = 0.5 * (1 - math.cos(math.pi * fraction))
            return left["rate"] + fraction * (right["rate"] - left["rate"])
    return nodes[-1]["rate"]


def contact_scale(config, step: int) -> float:
    duration = config.train.contact_ramp_steps
    fraction = min(max(step, 0) / duration, 1.0) if duration else 1.0
    return config.train.contact_scale_start + fraction * (1 - config.train.contact_scale_start)


def build_optimizers(network, config):
    rate = learning_rate(config, 0)
    matrix = []
    other = []
    output_ids = {id(p) for head in (network.direction_head, network.scale_head)
                  for p in head[-1].parameters()}
    for parameter in network.parameters():
        if config.optimizer == "muon" and parameter.ndim == 2 and id(parameter) not in output_ids:
            matrix.append(parameter)
        else:
            other.append(parameter)
    optimizers = {"adamw": torch.optim.AdamW(other, lr=rate, weight_decay=config.weight_decay,
                                             fused=True, capturable=True)}
    if matrix:
        optimizers["muon"] = torch.optim.Muon(matrix, lr=rate, weight_decay=config.weight_decay,
                                              adjust_lr_fn="match_rms_adamw")
    return optimizers


class GraphedOptimizers:
    """Wrap AdamW + compiled Muon with a single CUDA Graph once lazy optimizer states exist."""

    def __init__(self, optimizers, network, device, batch_size: int, *, cuda_graph=True):
        self.optimizers = optimizers
        self.network = network
        self.device = device
        self.batch_size = batch_size
        self.cuda_graph = cuda_graph
        self._graph = None
        self._stream = None
        self._captured_grads = None
        self._warmup_calls = 0

        if "muon" in optimizers:
            optimizer = optimizers["muon"]
            for group in optimizer.param_groups:
                group["lr"] = torch.tensor(float(group["lr"]), device=device)
            if cuda_graph:
                optimizer.step = torch.compile(optimizer.step, mode="default", fullgraph=True)
        if device.type == "cuda" and "adamw" in optimizers:
            for group in optimizers["adamw"].param_groups:
                group["capturable"] = True
                group["lr"] = torch.tensor(float(group["lr"]), device=device)

    def set_lr(self, rate: float):
        for optimizer in self.optimizers.values():
            for group in optimizer.param_groups:
                if isinstance(group["lr"], torch.Tensor):
                    group["lr"].fill_(rate)
                else:
                    group["lr"] = rate

    def step(self, gradients, divisor: int):
        if not self.cuda_graph or self.device.type != "cuda" or divisor != self.batch_size or not gradients:
            if gradients:
                torch._foreach_div_(gradients, divisor)
            for optimizer in self.optimizers.values():
                optimizer.step()
            return

        if self._graph is not None and len(gradients) == len(self._captured_grads) and all(
            a is b for a, b in zip(gradients, self._captured_grads)
        ):
            self._graph.replay()
            return

        if self._warmup_calls < 2:
            # First two steps initialize lazy optimizer states and compile Muon before capture.
            torch._foreach_div_(gradients, divisor)
            for optimizer in self.optimizers.values():
                optimizer.step()
            self._warmup_calls += 1
            return

        # Capture the real step (stream capture records without executing) then replay once.
        self._captured_grads = list(gradients)
        self._stream = torch.cuda.Stream(device=self.device)
        self._stream.wait_stream(torch.cuda.current_stream(self.device))
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=self._stream):
            torch._foreach_div_(self._captured_grads, self.batch_size)
            for optimizer in self.optimizers.values():
                optimizer.step()
        torch.cuda.current_stream(self.device).wait_stream(self._stream)
        self._graph.replay()


def validate_resume(checkpoint, config):
    required = {"step", "network", "optimizers", "pool", "sampler_rng", "config"}
    if not isinstance(checkpoint, dict) or not required <= checkpoint.keys():
        raise ValueError("续训需要完整的 checkpoint.pt，不能使用推理权重")
    if type(checkpoint["step"]) is not int or checkpoint["step"] < 0:
        raise ValueError("断点步数须为非负整数")
    if not isinstance(checkpoint["config"], dict) or not all(
            isinstance(checkpoint["config"].get(k), dict) for k in ("train", "solver", "data")):
        raise ValueError("断点缺少完整的训练配置")
    previous = dict(checkpoint["config"])
    current = config.to_dict()
    for recipe in (previous, current):
        recipe["train"] = dict(recipe["train"])
        recipe["solver"] = dict(recipe["solver"])
        recipe["solver"].pop("cuda_graph", None)
        for key in ("steps", "log_every", "save_every"):
            recipe["train"].pop(key, None)
        if checkpoint.get("data_manifest"):
            # Relocation is safe only when the input checksums are checked below.
            recipe["data"] = {k: v for k, v in recipe["data"].items() if not k.endswith("_root")}
    if previous != current:
        raise ValueError("续训配置与原断点不一致，请使用该任务的 training.yaml")
    if checkpoint["step"] >= config.train.steps:
        raise ValueError(f"续训目标总步数必须大于断点步数 {checkpoint['step']}")
    # Material sampling consumes one random value per key. Mapping equality
    # ignores order, and saving a YAML file can reorder an unchanged recipe.
    ranges = previous["train"]["material_ranges"]
    return replace(config, train=replace(config.train, material_ranges=dict(ranges)))


def _recover_log(output, start):
    log = output / "train.jsonl"
    if not log.is_file():
        return
    last = -1
    changed = False
    with FileBatch() as files:
        with log.open("rb") as source, files.stage(log).open("wb") as target:
            for line in source:
                try:
                    row = json.loads(line)
                    # Python accepts NaN and exponent overflow in JSON by default.
                    json.dumps(row, allow_nan=False)
                    step = row.get("step") if isinstance(row, dict) else None
                except ValueError:
                    step = None
                if type(step) is not int or not last < step <= start:
                    changed = True
                    continue
                last = step
                target.write(line)
                if not line.endswith(b"\n"):
                    changed = True
                    target.write(b"\n")
        if changed:
            archive = output / f"train.before-resume-{uuid4().hex[:12]}.jsonl"
            copyfile(log, files.stage(archive))
            files.commit()
            print(f"已按断点步数修复日志，原日志保存在 {archive}", flush=True)


def _tensor(fields, key, shape, *, dtype=torch.float32):
    value = fields.get(key)
    if (not isinstance(value, torch.Tensor) or value.dtype != dtype or value.shape != shape
            or (value.is_floating_point() and not torch.isfinite(value).all())):
        raise ValueError(f"断点字段 {key} 应为 {shape} 的有限 {dtype} 张量")
    return value


def _check_episode(record, frames, config):
    seq, state = record["sequence"], record["state"]
    for name, values, schema in (("sequence", seq, Sequence), ("state", state, State),
                                 ("history", state.get("history"), History)):
        if isinstance(values, dict) and values.keys() - schema.__dataclass_fields__.keys():
            raise ValueError(f"断点中的 {name} 包含无法恢复的字段")
    if "pin_frames" not in seq or set(record["material"]) != Material.__dataclass_fields__.keys():
        raise ValueError("断点中的片段缺少固定点或材料信息")
    garment = seq.get("garment")
    if (not isinstance(garment, str) or (garment not in config.data.hood_garments
            and garment not in {"ccraft/" + name for name in config.data.ccraft_garments})):
        raise ValueError("断点中的片段服装不在本次训练配置中")
    if type(record.get("cloth_contact")) is not bool:
        raise ValueError("断点中片段的 cloth_contact 无效")
    try:
        Material(**record["material"])
    except (TypeError, ValueError) as error:
        raise ValueError("断点中的片段材料无效") from error
    rest = seq.get("rest")
    if not isinstance(rest, torch.Tensor) or rest.ndim != 2 or not len(rest) or not frames.shape[1]:
        raise ValueError("断点中服装或人体网格缺失")
    n = len(rest)
    _tensor(seq, "rest", (n, 3))
    _tensor(seq, "initial_positions", (n, 3))
    _tensor(seq, "body_frames", frames.shape)
    for key, count in (("faces", n), ("body_faces", frames.shape[1])):
        indices = seq.get(key)
        if (not isinstance(indices, torch.Tensor) or indices.ndim != 2 or indices.shape[1] != 3
                or indices.dtype not in (torch.int32, torch.int64) or not len(indices)
                or indices.min() < 0 or indices.max() >= count):
            raise ValueError(f"断点中的 {key} 不是有效的三角面索引")
        if ((indices[:, 0] == indices[:, 1]) | (indices[:, 1] == indices[:, 2])
                | (indices[:, 0] == indices[:, 2])).any():
            raise ValueError(f"断点中的 {key} 含有重复顶点的三角面")
    cloth_faces = seq["faces"].long()
    vertices = rest[cloth_faces]
    normal = torch.linalg.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    if (not torch.isfinite(normal).all() or (normal == 0).all(dim=1).any()
            or not torch.bincount(cloth_faces.flatten(), minlength=n).all()):
        raise ValueError("断点中的服装含有退化三角面或未连接的顶点")
    pins = int(_tensor(seq, "pin_mask", (n,), dtype=torch.bool).sum())
    if pins or seq.get("pin_frames") is not None:
        _tensor(seq, "pin_frames", (len(frames), pins, 3))
    dt = seq.get("dt")
    if type(dt) not in (int, float) or not any(
            math.isclose(dt, 1 / (30 * factor)) for factor in config.train.dt_subdivisions):
        raise ValueError("断点中的片段 dt 无效")
    iteration, budget = state.get("iteration"), record.get("iterations")
    budgets = config.train.iteration_budgets or (config.solver.iterations,)
    if (type(iteration) is not int or type(budget) is not int or budget not in budgets
            or not 0 <= iteration < budget or (iteration and state.get("candidate") is None)
            or (state.get("candidate") is None) != (state.get("inertial") is None)):
        raise ValueError("断点中的片段迭代次数无效")
    for key in ("positions", "velocity", "previous_velocity", "candidate", "inertial"):
        if key == "previous_velocity" and state.get(key) is None:
            continue
        if key in ("candidate", "inertial") and state.get("candidate") is None and state.get(key) is None:
            continue
        _tensor(state, key, (n, 3))
    history = state.get("history")
    if history is not None or state.get("candidate") is not None:
        if not isinstance(history, dict):
            raise ValueError("断点中缺少片段迭代历史")
        _tensor(history, "last_gradient", (1, n, 3))
        _tensor(history, "last_update", (1, n, 3))
        scales = _tensor(history, "log_scale", (1, 1, 3))
        if not _valid_scales(scales).all():
            raise ValueError("断点中的 log_scale 换算后超出有效数值范围")


def _check_optimizer_shapes(saved, config):
    # Derive the group ordering from the same model as train(), without allocating GPU state.
    with torch.device("meta"):
        network = LearnedOptimizer(**asdict(config.network))
    expected = network.state_dict()
    if saved["network"].keys() != expected.keys() or any(
            saved["network"][k].shape != v.shape or saved["network"][k].dtype != v.dtype
            for k, v in expected.items()):
        raise ValueError("断点网络参数的名称或形状与设置不匹配")
    optimizers = build_optimizers(network, config.train)
    if saved["optimizers"].keys() != optimizers.keys():
        raise ValueError("断点优化器与训练设置不匹配")
    for name, optimizer in optimizers.items():
        record = saved["optimizers"][name]
        groups = record.get("param_groups")
        if not isinstance(groups, list) or len(groups) != len(optimizer.param_groups):
            raise ValueError(f"断点中 {name} 参数组数量不匹配")
        seen = set()
        canonical = optimizer.state_dict()["param_groups"]
        for group, target, reference in zip(groups, optimizer.param_groups, canonical):
            ids = group.get("params") if isinstance(group, dict) else None
            if not isinstance(ids, list) or ids != reference["params"]:
                raise ValueError(f"断点中 {name} 参数组编号或顺序不匹配")
            # load_state_dict also restores these fields. Only the learning rate
            # is rescheduled by the training loop.
            rate = group.get("lr")
            if isinstance(rate, torch.Tensor) and not rate.ndim:
                rate = rate.item()
            if type(rate) not in (int, float) or not math.isfinite(rate) or rate < 0:
                raise ValueError(f"断点中 {name} 的学习率无效")
            for key in ("weight_decay", "eps", "betas", "amsgrad", "maximize", "momentum",
                        "fused", "capturable", "differentiable", "foreach",
                        "nesterov", "ns_steps", "ns_coefficients", "adjust_lr_fn"):
                if key in reference and group.get(key) != reference[key]:
                    raise ValueError(f"断点中 {name} 的 {key} 与训练设置不一致")
            for index, param in zip(ids, target["params"]):
                if type(index) is not int or index in seen:
                    raise ValueError(f"断点中 {name} 参数编号无效")
                seen.add(index)
                state = record["state"].get(index)
                if state is None:  # Optimizer state is initialized on the first gradient.
                    continue
                keys = ("momentum_buffer",) if name == "muon" else ("exp_avg", "exp_avg_sq")
                for key in keys:
                    _tensor(state, key, param.shape, dtype=param.dtype)
                if name == "adamw":
                    step = state.get("step")
                    if (not isinstance(step, torch.Tensor) or step.ndim != 0 or step.dtype == torch.bool
                            or step.is_complex() or not 0 <= step.item() <= saved["step"]
                            or not float(step.item()).is_integer()):
                        raise ValueError("断点中的 AdamW 步数无效")
                    if (state["exp_avg_sq"] < 0).any():
                        raise ValueError("断点中 AdamW 的二阶矩不能为负数")
        if record["state"].keys() - seen:
            raise ValueError(f"断点中 {name} 存在无对应参数的状态")


def _check_training_state(saved, config, manifest):
    network = saved["network"]
    if not isinstance(network, dict) or not network or not all(
            isinstance(v, torch.Tensor) and torch.isfinite(v).all() for v in network.values()):
        raise ValueError("断点中的网络权重缺失或包含非有限数值")
    try:
        torch.Generator().set_state(saved["sampler_rng"])
    except (TypeError, RuntimeError, ValueError) as error:
        raise ValueError("断点中的采样器状态无效") from error
    pool = saved["pool"]
    if (not isinstance(pool, dict) or not isinstance(pool.get("episodes"), list)
            or len(pool["episodes"]) != config.train.pool_size
            or type(pool.get("resets")) is not int or pool["resets"] < 0):
        raise ValueError("断点中的片段池与训练配置不一致")
    queue = pool.get("motion_queue")
    count = sum(name.startswith("motion/") for name in manifest)
    if (not isinstance(queue, list) or any(type(i) is not int or not 0 <= i < count for i in queue)
            or len(set(queue)) != len(queue)):
        raise ValueError("断点中的动作队列无效")
    meshes = {}
    for record in pool["episodes"]:
        if not isinstance(record, dict) or not all(isinstance(record.get(k), dict)
                                                    for k in ("sequence", "state", "material")):
            raise ValueError("断点中的片段数据不完整")
        sequence, state = record["sequence"], record["state"]
        frames = sequence.get("body_frames")
        frame = state.get("frame")
        if (not isinstance(frames, torch.Tensor) or frames.ndim != 3 or frames.shape[2] != 3
                or type(frame) is not int or not 0 <= frame < len(frames) - 1):
            raise ValueError("断点中的片段帧号无效")
        _check_episode(record, frames, config)
        # The model builder and solver graph are shared per garment. No two
        # records for that garment may disagree about vertex or pin ordering.
        previous = meshes.setdefault(sequence["garment"], sequence)
        if previous is not sequence and any(not torch.equal(previous[key], sequence[key])
                                            for key in ("rest", "faces", "pin_mask")):
            raise ValueError(f"断点中同一服装的网格或固定点不一致 · {sequence['garment']}")
    optimizers = saved["optimizers"]
    if not isinstance(optimizers, dict) or "adamw" not in optimizers:
        raise ValueError("断点缺少优化器状态")
    for optimizer in optimizers.values():
        if not isinstance(optimizer, dict) or not isinstance(optimizer.get("state"), dict):
            raise ValueError("断点中的优化器状态无效")
        for state in optimizer["state"].values():
            if not isinstance(state, dict) or any(
                    isinstance(t, torch.Tensor) and not torch.isfinite(t).all() for t in state.values()):
                raise ValueError("断点中的优化器包含非有限数值")
    _check_optimizer_shapes(saved, config)


def _check_output(output, resume):
    current = output / "checkpoint.pt"
    latest = max((int(p.stem[8:]) for p in output.glob("weights_*.pt") if p.stem[8:].isdecimal()), default=-1)
    if current.exists() or (output / "train.jsonl").exists() or latest >= 0:
        if not resume or not current.is_file() or current.resolve() != Path(resume).resolve():
            raise ValueError("输出目录已有训练结果，请指定新目录或从该目录的 checkpoint.pt 续训")
    return latest


def train(config, output, *, resume=None, steps=None, progress=None, cancel=None, data_manifest=None):
    output = Path(output).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    # A direct Python caller or CLI invocation need not belong to a workbench.
    # Keep the stable lock file so a second process never locks a different inode.
    with (output / ".nedo-train.lock").open("a+b", buffering=0) as lock:
        try:
            lock.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError) as error:
            raise ValueError(f"此输出目录正在被其他训练任务使用 · {output}") from error
        return _train(config, output, resume=resume, steps=steps, progress=progress, cancel=cancel,
                      data_manifest=data_manifest)


def _train(config, output, *, resume, steps, progress, cancel, data_manifest):
    if config.solver.dat:
        raise ValueError("DAT is only supported for inference")
    if not 1 <= config.train.batch_size <= config.train.pool_size:
        raise ValueError(f"batch_size ({config.train.batch_size}) must lie in [1, pool_size={config.train.pool_size}]")

    if steps is not None:
        config = replace(config, train=replace(config.train, steps=steps))
    total_steps = config.train.steps
    if resume is not None:
        resume = Path(resume).expanduser()
    latest = _check_output(output, resume)
    checkpoint = None
    if resume is not None:
        checkpoint = load_checkpoint(resume)
        config = validate_resume(checkpoint, config)
        if latest > checkpoint["step"]:
            raise ValueError("输出目录有比当前断点更新的权重，请使用新的输出目录")
    if data_manifest is None:
        from .resources import training_manifest
        data_manifest = training_manifest(config.data)
    if checkpoint is not None:
        old_data = checkpoint.get("data_manifest")
        if old_data is not None and data_manifest != old_data:
            raise ValueError("断点使用的训练数据已变化，请恢复之前的服装、动作缓存和 SMPL 模型")
        _check_training_state(checkpoint, config, data_manifest)
    device = resolve_device()
    torch.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    network = LearnedOptimizer(**asdict(config.network)).to(device).train()
    optimizers = build_optimizers(network, config.train)

    start = 0
    saved = None
    if checkpoint is not None:
        network.load_state_dict(checkpoint["network"])
        for name, optimizer in optimizers.items():
            optimizer.load_state_dict(checkpoint["optimizers"][name])
        start = checkpoint["step"]
        saved = checkpoint["pool"]
        generator.set_state(checkpoint["sampler_rng"])

    optim = GraphedOptimizers(optimizers, network, device, config.train.batch_size,
                              cuda_graph=config.solver.cuda_graph)

    pool = EpisodePool(config, network, device, generator, saved=saved, step=start)
    batch = TrainingBatch(network, cuda_graph=config.solver.cuda_graph)
    if checkpoint is not None and (output / "checkpoint.pt").resolve() == Path(resume).resolve():
        _recover_log(output, start)
    started = time.monotonic()
    start_event = {
        "event": "start",
        "device": str(device),
        "cuda_graph": config.solver.cuda_graph,
        "sequences": len(pool.dataset),
        "parameters": sum(p.numel() for p in network.parameters()),
        "step": start,
    }
    print(json.dumps(start_event), flush=True)
    if progress:
        progress(start, total_steps, start_event)

    for step in range(start + 1, total_steps + 1):
        log_step = step == 1 or step % config.train.log_every == 0 or step == total_steps
        scale = contact_scale(config, step)
        rate = learning_rate(config.train, step)
        optim.set_lr(rate)

        selected = torch.randperm(len(pool.episodes), generator=generator)[:config.train.batch_size].tolist()
        completed, losses, finite = batch.iterate_and_backward(
            pool.episodes, selected,
            body_stiffness=config.physics.body_contact_stiffness * scale,
            cloth_stiffness=config.physics.cloth_contact_stiffness * scale)
        accepted = {index for index, _ in completed}
        for index in selected:
            if index not in accepted:
                pool.reset(index, step)

        gradients = [p.grad for p in network.parameters() if p.grad is not None]
        if completed and finite:
            # Average after backward because NormalizeBackward cancels loss scaling.
            # Rejected samples contribute zero to this mean.
            optim.step(gradients, len(selected))
            pool.accept_many(completed, step)
        elif not finite:
            for index, _ in completed:
                pool.reset(index, step)
        pool.prepare_pending()

        stopping = bool(cancel and cancel())
        if log_step or stopping:
            values = losses.detach().tolist() if losses is not None else []
            record = {
                "step": step,
                "loss": sum(values) / len(values) if values else None,
                "accepted": len(completed) if finite else 0,
                "learning_rate": rate,
                "contact_scale": scale,
                "resets": pool.resets,
                "seconds": time.monotonic() - started,
            }
            if record["loss"] is not None and not math.isfinite(record["loss"]):
                record["loss"] = None
            line = json.dumps(record, allow_nan=False)
            print(line, flush=True)
            with (output / "train.jsonl").open("a") as handle:
                handle.write(line + "\n")
            if progress:
                progress(step, total_steps, record)
                if not stopping and cancel:
                    stopping = bool(cancel())

        if step % config.train.save_every == 0 or step == total_steps or stopping:
            payload = {
                "config": config.to_dict(),
                "step": step,
                "network": network.state_dict(),
                "optimizers": {name: optimizer.state_dict() for name, optimizer in optimizers.items()},
                "pool": pool.checkpoint(),
                "sampler_rng": generator.get_state(),
            }
            if data_manifest is not None:
                payload["data_manifest"] = data_manifest
            # The same validation as resume must succeed before replacing a
            # working checkpoint. A failed save leaves the previous pair intact.
            _check_training_state(payload, config, data_manifest)
            with FileBatch() as files:
                save_checkpoint(files.stage(output / f"weights_{step:06d}.pt"), inference_weights(payload))
                staged = files.stage(output / "checkpoint.pt")
                save_checkpoint(staged, payload)
                stat = staged.stat()
                info = {"step": step, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
                files.stage(output / "checkpoint-info.json").write_text(json.dumps(info), encoding="utf-8")
                files.commit()
        if stopping:
            break
    return output / "checkpoint.pt"
