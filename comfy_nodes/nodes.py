"""ComfyUI forms, execution hooks and filesystem integration."""

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import folder_paths
import comfy.model_management as models
import comfy.utils
import numpy as np
import torch

from _comfyui_nedo_vendor.resources import PREFERRED_WEIGHT, PRESETS, new_rollout_path, parse_overrides, scene_inputs


folder_paths.add_model_folder_path("nedo", str(Path(folder_paths.models_dir) / "nedo"))


def changed(path):
    info = Path(path).stat()
    return str(path), info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size


def weight_path(checkpoint):
    path = folder_paths.get_full_path("nedo", checkpoint)
    if path is None:
        raise FileNotFoundError(f"Copy a NeDO weight file to ComfyUI/models/nedo: {checkpoint}")
    return Path(path)


@dataclass(frozen=True)
class SceneInput:
    config: Path
    sequence: Path | None
    base: Path
    overrides: dict


@dataclass(frozen=True)
class Rollout:
    folder: Path


class LoadWeights:
    CATEGORY = "NeDO"
    RETURN_TYPES = ("NEDO_WEIGHTS",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        weights = sorted((name for name in folder_paths.get_filename_list("nedo") if name.lower().endswith(".pt")),
                         key=lambda name: (name != "weights_500000.pt", name != PREFERRED_WEIGHT, name))
        return {"required": {"checkpoint": (weights or ["请将权重放入 models/nedo"],)}}

    @classmethod
    def IS_CHANGED(cls, checkpoint):
        return str(changed(weight_path(checkpoint)))

    def load(self, checkpoint):
        return (weight_path(checkpoint),)


class LoadScene:
    CATEGORY = "NeDO"
    RETURN_TYPES = ("NEDO_SCENE",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        names = sorted(path.stem for path in PRESETS.glob("*.yaml"))
        return {"required": {"preset": (names, {"default": "sphere"})}, "optional": {
            "config": ("STRING", {"default": ""}),
            "asset_root": ("STRING", {"default": ""}),
            "overrides_json": ("STRING", {"default": "{}", "multiline": True}),
            "disable_cuda_graph": ("BOOLEAN", {"default": False, "tooltip": "关闭 CUDA Graph，使用逐步求解。"}),
        }}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        scene, = cls().load(**kwargs)
        files = [scene.config, scene.base]
        if scene.sequence:
            if scene.sequence.is_dir():
                files.extend(scene.sequence / name for name in ("body.npz", "garment.npz"))
            else:
                files.append(scene.sequence)
        return json.dumps([scene.overrides, [changed(path) for path in files]], sort_keys=True)

    def load(self, preset, config="", asset_root="", overrides_json="{}", disable_cuda_graph=False):
        overrides = parse_overrides(overrides_json, disable_cuda_graph)
        path, sequence, base = scene_inputs(preset, config.strip().strip('"'), asset_root.strip().strip('"'), overrides)
        return (SceneInput(path, sequence, base, overrides),)


class Simulate:
    CATEGORY = "NeDO"
    RETURN_TYPES = ("NEDO_ROLLOUT", "STRING")
    RETURN_NAMES = ("rollout", "result_json")
    FUNCTION = "simulate"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"weights": ("NEDO_WEIGHTS",), "scene": ("NEDO_SCENE",)}}

    def simulate(self, weights, scene):
        from _comfyui_nedo_vendor.rollout import run_rollout

        device = models.get_torch_device()
        if device.type != "cuda":
            raise RuntimeError("NeDO needs a CUDA-enabled NVIDIA GPU")
        output = new_rollout_path(Path(folder_paths.get_output_directory()) / "nedo", scene.config.stem)
        bar = comfy.utils.ProgressBar(1)
        overrides = scene.overrides
        if torch.cuda.memory.get_allocator_backend() == "cudaMallocAsync":
            # Triton's captured allocations can be unaddressable in this allocator.
            # Keep the host allocator and run the same solver without graph capture.
            overrides = {**overrides, "solver": {**(overrides.get("solver") or {}), "cuda_graph": False}}
            logging.info("NeDO: CUDA Graph capture disabled for ComfyUI cudaMallocAsync allocator")

        def progress(step, total):
            bar.update_absolute(step, total)

        models.throw_exception_if_processing_interrupted()
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent, prefix=".partial-") as temp:
            stage = Path(temp) / "simulation"
            with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
                result = run_rollout(scene.config, weights, stage, sequence=scene.sequence, base_config=scene.base,
                                     overrides=overrides, progress=progress, cancel=models.processing_interrupted)
            models.throw_exception_if_processing_interrupted()
            if result["status"] == "cancelled":
                raise InterruptedError("仿真已停止")
            if result["status"] != "complete":
                raise RuntimeError(result.get("failure") or "仿真未完成")
            stage.rename(output)
        logging.info("NeDO 仿真完成 · %s", output)
        return Rollout(output), json.dumps(result, ensure_ascii=False)


class Preview:
    CATEGORY = "NeDO"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "preview"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "rollout": ("NEDO_ROLLOUT",),
            "first_frame": ("INT", {"default": 0, "min": 0}),
            "frame_count": ("INT", {"default": 1, "min": 1, "max": 64}),
            "size": ("INT", {"default": 512, "min": 128, "max": 1920, "step": 2}),
        }}

    def preview(self, rollout, first_frame, frame_count, size):
        models.throw_exception_if_processing_interrupted()
        from _comfyui_nedo_vendor.renderer import rollout_frames, rollout_timing

        steps, _ = rollout_timing(rollout.folder)
        if not 0 <= first_frame < len(steps):
            raise ValueError(f"Available frames: 0–{len(steps) - 1}")
        if not 1 <= frame_count <= 64 or not 128 <= size <= 1920 or size % 2:
            raise ValueError("请预览 1 至 64 帧，尺寸使用 128 至 1920 之间的偶数")
        indices = range(first_frame, min(len(steps), first_frame + frame_count))
        with rollout_frames(rollout.folder, {"resolution": [size, size]},
                            frame_indices=indices) as (image, total, *_):
            frames = torch.empty((total, size, size, 3), dtype=torch.float32, device="cpu")
            for index in range(total):
                models.throw_exception_if_processing_interrupted()
                shot = image(index)
                models.throw_exception_if_processing_interrupted()
                frames[index].copy_(torch.from_numpy(np.ascontiguousarray(shot))).div_(255)
        return (frames,)


class Export:
    CATEGORY = "NeDO"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("npz", "mp4")
    OUTPUT_NODE = True
    FUNCTION = "export"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"rollout": ("NEDO_ROLLOUT",), "encode_video": ("BOOLEAN", {"default": True})}}

    def export(self, rollout, encode_video):
        models.throw_exception_if_processing_interrupted()
        from _comfyui_nedo_vendor.renderer import render_rollout

        for name in ("rollout.npz", "plan.yaml", "result.json"):
            if not (rollout.folder / name).is_file():
                raise FileNotFoundError(f"缺少仿真结果 {name}，请重新运行仿真节点")
        files = [rollout.folder / name for name in ("rollout.npz", "plan.yaml", "result.json")]
        if (rollout.folder / "metrics.jsonl").is_file():
            files.append(rollout.folder / "metrics.jsonl")
        versions = [changed(source) for source in files]
        models.throw_exception_if_processing_interrupted()
        folder = new_rollout_path(Path(folder_paths.get_output_directory()) / "nedo_exports", "export")
        folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder.parent, prefix=".partial-") as temp:
            stage = Path(temp) / "export"
            stage.mkdir()
            for source in files:
                models.throw_exception_if_processing_interrupted()
                target = stage / source.name
                with source.open("rb") as src, target.open("wb") as dst:
                    while chunk := src.read(4 * 1024 * 1024):
                        dst.write(chunk)
                        models.throw_exception_if_processing_interrupted()
                shutil.copystat(source, target)
            if versions != [changed(source) for source in files]:
                raise ValueError("导出期间仿真文件发生变化，请在保存完成后重新导出")
            video = ""
            if encode_video:
                bar = comfy.utils.ProgressBar(1)
                output = render_rollout(stage, progress=bar.update_absolute, cancel=models.processing_interrupted)
                if output is None:
                    models.throw_exception_if_processing_interrupted()
                    raise InterruptedError("视频导出已取消")
                video = str(folder / output.name)
            models.throw_exception_if_processing_interrupted()
            stage.rename(folder)
        logging.info("NeDO 导出完成 · %s", folder)
        return str(folder / "rollout.npz"), video


NODE_CLASS_MAPPINGS = {
    "NeDOLoadWeights": LoadWeights, "NeDOLoadScene": LoadScene, "NeDOSimulate": Simulate,
    "NeDOPreview": Preview, "NeDOExport": Export,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "NeDOLoadWeights": "NeDO 加载权重", "NeDOLoadScene": "NeDO 加载场景",
    "NeDOSimulate": "NeDO 仿真", "NeDOPreview": "NeDO 预览帧", "NeDOExport": "NeDO 导出轨迹和视频",
}
