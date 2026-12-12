"""Isolated launcher for desktop GPU and data preparation jobs."""

from dataclasses import replace
import json
import math
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time


def write_status(job, value):
    contents = json.dumps(value, ensure_ascii=False, allow_nan=False)
    handle = NamedTemporaryFile(dir=job, prefix="status-", suffix=".tmp", mode="w", encoding="utf-8", delete=False)
    temp = Path(handle.name)
    try:
        with handle:
            handle.write(contents)
        for attempt in range(10):
            try:
                temp.replace(job / "status.json")
                return
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(.025)
    finally:
        temp.unlink(missing_ok=True)


def checkpoint_step(checkpoint):
    """Read the committed step without deserializing the training state."""
    try:
        meta = json.loads(checkpoint.with_name("checkpoint-info.json").read_text(encoding="utf-8-sig"))
        stat = checkpoint.stat()
        step = meta.get("step") if isinstance(meta, dict) else None
        if (type(step) is int and step >= 0 and meta.get("size") == stat.st_size
                and meta.get("mtime_ns") == stat.st_mtime_ns):
            return step
    except (OSError, ValueError):
        pass
    return None


def training_config(options):
    from nedo.resources import ROOT
    from nedo.train import load_train_config

    config_path = options.get("config") or ROOT / "train.yaml"
    config = load_train_config(config_path)
    data_fields = ("hood_root", "ccraft_root", "smpl_root", "vto_root", "motion_root", "cache_root")
    paths = {key: str(Path(options[key]).expanduser().resolve()) for key in data_fields if options.get(key)}
    if "cache_root" in paths and (not config.data.cache_root
                                  or Path(paths["cache_root"]) != Path(config.data.cache_root)):
        paths.setdefault("motion_root", str(Path(paths["cache_root"]) / "motions"))
    config = replace(config, data=replace(config.data, **paths))
    if options.get("training_mode") == "eager":
        config = replace(config, solver=replace(config.solver, cuda_graph=False))
    train_fields = {key: options[key] for key in ("steps", "save_every", "log_every", "batch_size", "pool_size")
                    if options.get(key) is not None}
    return replace(config, train=replace(config.train, **train_fields))


def dispatch(job, request):
    kind = request["kind"]
    options = request["options"]
    stop = (job / "stop").is_file

    def report(current, total, metrics=None, phase="运行中"):
        values = {key: None if isinstance(value, float) and not math.isfinite(value) else value
                  for key, value in (metrics or {}).items()}
        write_status(job, dict(state="running", phase=phase, current=current, total=total, metrics=values))

    if kind == "simulate":
        from nedo.resources import scene_inputs
        from nedo.rollout import run_rollout

        overrides = options.get("overrides") or {}
        path, sequence, base = scene_inputs(options.get("preset", ""), options.get("config", ""),
                                            options.get("asset_root", ""), overrides)
        weight = Path(options["weights"]).expanduser().resolve(strict=True)
        result = run_rollout(path, weight, job / "result", sequence=sequence, base_config=base,
                             overrides=overrides, cancel=stop, progress=report)
        if not stop():
            try:
                from nedo.renderer import rollout_frames, rollout_timing
                from PIL import Image

                steps, _ = rollout_timing(job / "result")
                with rollout_frames(job / "result", {"resolution": [640, 480]},
                                    frame_indices=[len(steps) - 1]) as (image, *_):
                    Image.fromarray(image(0)).save(job / "preview.png")
            except Exception as error:
                print(f"静态预览生成失败，可另行导出视频：{error}", flush=True)
        return result["status"], {"summary": result}

    if kind == "render":
        from nedo.renderer import render_rollout

        source = job.parent / options["source"] / "result"
        filename = render_rollout(source, job / "rollout.mp4", overrides=options.get("render"), progress=report, cancel=stop)
        return ("complete" if filename else "cancelled"), {}

    if kind == "import":
        from zipfile import ZipFile
        from nedo.resources import ROOT
        from tools.import_assets import import_members

        categories = {"examples": "examples", "smpl": "datasets/SMPL_python_v.1.1.0",
                      "hood": "datasets/hood_data", "ccraft": "datasets/ccraft_data",
                      "vto": "datasets/vto-dataset/dress"}
        category = options["category"]
        destination = (ROOT / "assets" / categories[category]).resolve()
        with ZipFile(options["archive"]) as archive:
            count = import_members(archive, category, destination, cancelled=stop)
        if not count:
            return "cancelled", {}
        return "complete", {"message": f"导入 {count} 个文件 · {destination}"}

    config = training_config(options)

    def check_stop():
        if stop():
            raise InterruptedError("任务已停止")

    if kind == "inspect":
        from nedo.train.resources import inspect_training_data

        check_stop()
        inventory = inspect_training_data(config.data)
        inventory["target_steps"] = config.train.steps
        inventory["save_every"] = config.train.save_every
        return "complete", {"inventory": inventory}

    if kind == "prepare":
        from prepare_data import prepare
        import yaml

        prepare(config, check_stop)
        config_copy = job / "prepared.yaml"
        config_copy.write_text(yaml.safe_dump(config.to_dict(), allow_unicode=True, sort_keys=False), encoding="utf-8")
        return "complete", {"config_path": str(config_copy)}

    from nedo.train import train
    from nedo.train.resources import training_manifest
    import yaml

    resume = options.get("resume") or None
    (job / "training.yaml").write_text(yaml.safe_dump(config.to_dict(), allow_unicode=True, sort_keys=False),
                                        encoding="utf-8")
    manifest = training_manifest(config.data, check_stop)
    (job / "training-data.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    checkpoint_path = train(config, job / "result", resume=resume, progress=report, cancel=stop,
                            data_manifest=manifest)
    target = config.train.steps
    step = checkpoint_step(checkpoint_path)
    if step is None:
        raise ValueError("断点与步数记录不匹配，请检查任务目录中的 checkpoint-info.json")
    saved = checkpoint_path.with_name(f"weights_{step:06d}.pt")
    if not saved.is_file():
        raise ValueError(f"未找到第 {step} 步对应的推理权重，请检查 {saved}")
    return ("complete" if step >= target else "cancelled"), {
        "current": step, "total": target, "checkpoint": str(checkpoint_path), "weights": str(saved),
        "config_path": str(job / "training.yaml"),
    }


def _failure_status(job, state, message):
    try:
        previous = json.loads((job / "status.json").read_text(encoding="utf-8"))
        progress = {k: previous[k] for k in ("current", "total", "metrics") if k in previous}
        json.dumps(progress, allow_nan=False)
    except (OSError, TypeError, ValueError):
        progress = {}
    write_status(job, dict(progress, state=state, message=message))


def main():
    job = Path(sys.argv[1]).resolve()
    request = json.loads((job / "request.json").read_text(encoding="utf-8"))
    write_status(job, dict(state="running", phase="加载数据和编译运行库"))
    try:
        state, extra = dispatch(job, request)
        status = json.loads((job / "status.json").read_text(encoding="utf-8"))
        write_status(job, {**status, **extra, "state": state})
    except InterruptedError as error:
        _failure_status(job, "cancelled", str(error))
    except Exception as error:
        _failure_status(job, "failed", f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    main()
