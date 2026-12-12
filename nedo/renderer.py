"""Render a saved rollout to an MP4 video from a single fixed view (requires PyVista)."""
import argparse
from contextlib import contextmanager
from math import isfinite, prod
from pathlib import Path
from struct import unpack
import subprocess
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZIP_STORED, ZipFile
import zlib

import imageio_ffmpeg
import numpy as np
import pyvista as pv

from .resources import validate_render, yaml_mapping

_PALETTE = [
    "#dda849", "#277da8", "#a061a8", "#409c7d", "#da715e", "#758abd", "#bfad78",
    "#c58d68", "#639cad", "#b98095", "#8da36a", "#be8752", "#8c83a4", "#b5b0a0",
]


def _frame_center(render: dict, framing: np.ndarray, index: int) -> np.ndarray:
    if "center" in render:
        return np.asarray(render["center"])
    points = framing[index]
    return points.min(0).astype(np.float64) * .5 + points.max(0).astype(np.float64) * .5


def _trajectory_length(path):
    # Read only headers, even for multi-gigabyte trajectories.
    with ZipFile(path) as archive:
        count = None
        for key in ("positions", "body_positions"):
            with archive.open(key + ".npy") as stream:
                version = np.lib.format.read_magic(stream)
                if version not in ((1, 0), (2, 0)):
                    raise ValueError(f"不支持的轨迹格式 {key} · {version}")
                header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                          else np.lib.format.read_array_header_2_0)
                shape, _, dtype = header(stream)
                if (len(shape) != 3 or not shape[0] or shape[2] != 3 or dtype.kind not in "fiu"
                        or (key == "positions" and not shape[1])
                        or (count is not None and shape[0] != count)
                        or stream.tell() + prod(shape) * dtype.itemsize != archive.getinfo(key + ".npy").file_size):
                    raise ValueError(f"轨迹字段 {key} 的尺寸或帧数无效")
                count = shape[0]
    return count


def _timeline(data, count):
    steps, times = data.get("saved_steps"), data.get("times")
    if (steps is None or times is None or steps.ndim != 1 or not len(steps)
            or len(steps) != count or steps.shape != times.shape
            or steps.dtype.kind not in "iu" or times.dtype.kind not in "iuf"
            or not np.isfinite(times).all() or np.any(steps[1:] <= steps[:-1]) or np.any(times[1:] <= times[:-1])):
        raise ValueError("轨迹的 saved_steps 与 times 需要等长、非空且严格递增")
    return steps.tolist(), times.tolist()


def rollout_timing(folder):
    path = Path(folder) / "rollout.npz"
    try:
        count = _trajectory_length(path)
        with np.load(path, allow_pickle=False) as data:
            return _timeline(data, count)
    except (BadZipFile, EOFError, KeyError, zlib.error) as error:
        raise ValueError(f"轨迹文件不完整 · {path} · {error}") from error


def _check_surface(points, faces, name):
    if (faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu"
            or (name == "faces" and not len(faces))
            or (faces.size and (faces.min() < 0 or faces.max() >= points.shape[1]))):
        raise ValueError(f"{name} 需要有效的三角面索引")
    if np.any(np.diff(np.sort(faces, axis=1), axis=1) == 0):
        raise ValueError(f"{name} 的三角面不能含重复顶点")
    for start in range(0, len(points), 64):
        if not np.isfinite(points[start:start + 64]).all():
            raise ValueError(f"{name} 轨迹含非有限的顶点坐标")


def _read_position_frames(path, archive, name, indices):
    member = archive.getinfo(name + ".npy")
    with archive.open(member) as stream:
        version = np.lib.format.read_magic(stream)
        read_header = {
            (1, 0): np.lib.format.read_array_header_1_0,
            (2, 0): np.lib.format.read_array_header_2_0,
        }.get(version)
        if read_header is not None:
            shape, fortran, dtype = read_header(stream)
            if dtype.hasobject or len(shape) != 3 or shape[-1] != 3:
                raise ValueError(f"Invalid trajectory array: {name}")
            if indices is not None and any(index < 0 or index >= shape[0] for index in indices):
                raise ValueError(f"Frame outside 0–{shape[0] - 1}")
            if not shape[1]:
                return np.empty((shape[0] if indices is None else len(indices), 0, 3), dtype=dtype)
            if stream.tell() + prod(shape) * dtype.itemsize != member.file_size:
                raise ValueError(f"Truncated trajectory array: {name}")
            if member.compress_type == ZIP_STORED:
                with path.open("rb") as raw:
                    raw.seek(member.header_offset + 26)
                    filename_size, extra_size = unpack("<HH", raw.read(4))
                offset = member.header_offset + 30 + filename_size + extra_size + stream.tell()
                if indices is None:
                    # Full video export used to materialize both arrays. Retain
                    # ZIP CRC validation with a bounded read before mapping.
                    while stream.read(1 << 20):
                        pass
                frames = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape,
                                   order="F" if fortran else "C")
                if indices is None:
                    return frames
                return np.asarray(frames[list(indices)])
            if indices is not None and not fortran:
                # Seek forward once through the compressed member. Keep the
                # requested order and duplicates without expanding all frames.
                origin = stream.tell()
                size = prod(shape[1:]) * dtype.itemsize
                frames = np.empty((len(indices), *shape[1:]), dtype=dtype)
                previous = None
                for row in sorted(range(len(indices)), key=indices.__getitem__):
                    index = indices[row]
                    if previous is not None and index == indices[previous]:
                        frames[row] = frames[previous]
                    else:
                        stream.seek(origin + index * size)
                        if stream.readinto(memoryview(frames[row]).cast("B")) != size:
                            raise ValueError(f"Truncated trajectory array: {name}")
                    previous = row
                return frames
    with np.load(path, allow_pickle=False) as data:
        return data[name] if indices is None else data[name][list(indices)]


def _read_frames(folder, frame_indices):
    archive_path = folder / "rollout.npz"
    count = _trajectory_length(archive_path)
    # Frame zero still sets camera scale for a preview at any saved step.
    indices = None if frame_indices is None else (0, *frame_indices)
    with ZipFile(archive_path) as archive:
        cloth = _read_position_frames(archive_path, archive, "positions", indices)
        body = _read_position_frames(archive_path, archive, "body_positions", indices)
    with np.load(archive_path, allow_pickle=False) as data:
        if "saved_steps" in data or "times" in data:
            _timeline(data, count)
        faces = data["faces"]
        body_faces = data["body_faces"]
        _check_surface(cloth, faces, "faces")
        _check_surface(body, body_faces, "body_faces")
        components = data["component_id"]
        if components.shape != (cloth.shape[1],) or components.dtype.kind not in "iu":
            raise ValueError("轨迹 component_id 与服装顶点不匹配")
        face_components = data["face_component_id"] if "face_component_id" in data else components[faces[:, 0]]
        if face_components.shape != (len(faces),) or face_components.dtype.kind not in "iu":
            raise ValueError("轨迹 face_component_id 与服装面数不匹配")
        dt = data["dt"]
        if dt.ndim != 0 or dt.dtype.kind not in "iuf" or not isfinite(float(dt)) or float(dt) <= 0:
            raise ValueError("轨迹 dt 必须是有限正数")
    return cloth, body, faces, body_faces, face_components, 1.0 / float(dt)


@contextmanager
def rollout_frames(folder, overrides=None, *, frame_indices=None):
    folder = Path(folder)
    try:
        cloth, body, faces, body_faces, face_components, fps = _read_frames(folder, frame_indices)
    except (BadZipFile, EOFError, KeyError, zlib.error) as error:
        raise ValueError(f"轨迹文件不完整 · {folder} · {error}") from error
    plan = yaml_mapping(folder / "plan.yaml")
    if not isinstance(plan.get("render", {}), dict) or (overrides is not None and not isinstance(overrides, dict)):
        raise ValueError("render 和渲染覆盖配置需要对象")
    render = {**plan.get("render", {}), **(overrides or {})}
    validate_render(render)
    direction = np.array(render.get("direction", [0.0, 0.0, 3.0]), dtype=np.float64)
    width, height = render.get("resolution", [1080, 1080])
    plot = pv.Plotter(window_size=(width, height), off_screen=True)
    try:
        screenshot = _setup_plot(plot, render, direction, cloth, body, faces, body_faces, face_components,
                                 frame_indices is not None)
        yield screenshot, len(cloth) - (frame_indices is not None), width, height, fps
    finally:
        plot.close()


def _setup_plot(plot, render, direction, cloth, body, faces, body_faces, face_components, indexed):
    plot.set_background("#ffffff")
    framing = body if body.shape[1] else cloth

    surfaces = [(body, body_faces, "#b8bfc7")] if len(body_faces) else []
    for comp in np.unique(face_components):
        comp_faces = faces[face_components == comp]
        surfaces.append((cloth, comp_faces, _PALETTE[int(comp) % len(_PALETTE)]))

    items = []
    for verts, triangles, color in surfaces:
        ids, local = np.unique(triangles, return_inverse=True)
        cells = np.column_stack([np.full(len(triangles), 3), local.reshape(-1, 3)]).ravel()
        mesh = pv.PolyData(verts[0, ids], cells)
        mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
        actor = plot.add_mesh(mesh, color=color, smooth_shading=False, ambient=0.35, specular=0.1)
        actor.prop.interpolation = "phong"
        items.append((mesh, verts, ids))

    center = _frame_center(render, framing, 0)
    # Vertical views need a different up vector to define camera roll.
    up = (0, 0, -1) if np.hypot(direction[0], direction[2]) < .001 * abs(direction[1]) else (0, 1, 0)
    plot.camera_position = [center + direction, center, up]
    plot.enable_parallel_projection()
    default_scale = max(float(np.ptp(framing[0, :, 1])) * 0.65, 0.1)
    plot.camera.parallel_scale = render.get("parallel_scale", default_scale)
    plot.enable_anti_aliasing("ssaa")

    def screenshot(index):
        if not 0 <= index < len(cloth) - int(indexed):
            raise IndexError("预览帧号超出范围")
        if indexed:
            index += 1
        for mesh, verts, ids in items:
            mesh.points = verts[index, ids]
            mesh.clear_point_data()
            mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
        center = _frame_center(render, framing, index)
        plot.camera_position = [center + direction, center, up]
        plot.reset_camera_clipping_range()
        plot.render()
        return np.ascontiguousarray(plot.screenshot(return_img=True)[:, :, :3])

    return screenshot


def render_rollout(folder, output=None, *, overrides=None, progress=None, cancel=None):
    folder = Path(folder)
    output_path = Path(output) if output else folder / "rollout.mp4"
    if output_path.suffix.lower() != ".mp4":
        raise ValueError("视频输出请选择 .mp4 文件，以免覆盖原始轨迹和配置")
    if cancel and cancel():
        return None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with (rollout_frames(folder, overrides) as (screenshot, frames, width, height, fps),
          TemporaryDirectory(dir=output_path.parent, prefix=".nedo-video-") as directory):
        temporary = Path(directory) / "video.mp4"
        args = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps),
            "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-pix_fmt", "yuv420p", str(temporary),
        ]
        process = subprocess.Popen(args, stdin=subprocess.PIPE)
        try:
            with process.stdin as stream:
                for index in range(frames):
                    if cancel and cancel():
                        return None
                    stream.write(screenshot(index).tobytes())
                    if progress:
                        progress(index + 1, frames)
            if process.wait() != 0:
                raise RuntimeError("video encoder failed")
            if cancel and cancel():
                return None
            temporary.replace(output_path)
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()
    print(f"Saved {output_path} ({frames} frames, {width}x{height} @ {fps:.1f} fps)", flush=True)
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Rollout output directory containing rollout.npz")
    parser.add_argument("--output", type=Path, default=None, help="Output MP4 path (default: <folder>/rollout.mp4)")
    args = parser.parse_args()
    render_rollout(args.folder, args.output)


if __name__ == "__main__":
    main()
