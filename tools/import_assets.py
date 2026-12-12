"""Import only the members NeDO consumes from official local asset ZIP files."""

import argparse
from pathlib import Path, PurePosixPath
from tempfile import TemporaryFile
from zipfile import ZipFile
from zlib import crc32

from nedo.train.cache_paths import VTO_TSHIRT_WALK, portable_garment_name
from nedo.train.files import FileBatch
from nedo.train.smpl import _SMPL_FILES


CHUNK_SIZE = 1 << 20


def selected(kind, name):
    parts = PurePosixPath(name).parts
    if not parts or any(part in ("/", ".", "..") or "\\" in part for part in parts):
        return None
    if kind == "examples":
        # Some ZIP tools add one enclosing folder around the official tree.
        if len(parts) > 3 and parts[-3].lower() == "nedo-examples":
            parts = parts[-2:]
        while parts and parts[0].lower() in ("nedo-examples", "examples"):
            parts = parts[1:]
        if len(parts) == 2 and parts[-1].endswith(".npz"):
            return parts
    elif kind == "smpl":
        if parts[-1].lower() in _SMPL_FILES.values():
            return ("models", parts[-1].lower())
    elif kind == "hood":
        if parts[-2:] == ("aux_data", "garments_dict.pkl"):
            return parts[-2:]
    elif kind == "vto":
        if parts[-3:-1] == ("dress", "simulations") and PurePosixPath(parts[-1]).match("dress_shape01_*.pkl"):
            return parts[-2:]
        if parts[-3:] == ("tshirt", "simulations", VTO_TSHIRT_WALK):
            return parts[-2:]
    elif kind == "ccraft":
        if len(parts) >= 4 and parts[-4:-2] == ("aux_data", "garment_dicts") and parts[-1].endswith(".pkl"):
            return (*parts[-4:-1], portable_garment_name(parts[-1][:-4]) + ".pkl")
        if len(parts) >= 4 and parts[-4:-1] == ("aux_data", "body_models", "canonical_meshes"):
            return parts[-4:]
    return None


def copy_member(source, target, cancelled):
    while not cancelled():
        chunk = source.read(CHUNK_SIZE)
        if not chunk:
            return True
        target.write(chunk)
    return False


def matches_member(path, member, cancelled):
    if not path.is_file() or path.stat().st_size != member.file_size:
        return False
    checksum = 0
    with path.open("rb") as stream:
        while not cancelled():
            chunk = stream.read(CHUNK_SIZE)
            if not chunk:
                return checksum == member.CRC
            checksum = crc32(chunk, checksum)
    return False


def import_members(archive, kind, destination, cancelled=lambda: False):
    destination = Path(destination).resolve()
    nested = [info for info in archive.infolist() if info.filename.endswith("nedo-examples.zip")]
    if kind == "examples" and nested:
        if len(nested) != 1:
            raise ValueError("多个嵌套的示例归档")
        with TemporaryFile() as stream, archive.open(nested[0]) as source:
            if not copy_member(source, stream, cancelled):
                return 0
            with ZipFile(stream) as inner:
                return import_members(inner, kind, destination, cancelled)
    found = {}
    for member in archive.infolist():
        relative = None if member.is_dir() else selected(kind, member.filename)
        if relative is None:
            continue
        if any(":" in part or part.endswith((".", " ")) for part in relative):
            raise ValueError(f"意外的资源名称：{member.filename}")
        output = destination.joinpath(*relative).resolve()
        if not output.is_relative_to(destination) or output in found:
            raise ValueError(f"重名或无效资源路径：{member.filename}")
        found[output] = member
    if not found:
        raise ValueError(f"ZIP 中找不到 {kind} 所需的资源")
    def check_stop():
        if cancelled():
            raise InterruptedError("已取消导入")

    try:
        with FileBatch() as batch:
            for output, member in found.items():
                check_stop()
                if matches_member(output, member, cancelled):
                    continue
                check_stop()
                with batch.stage(output).open("wb") as target, archive.open(member) as source:
                    if not copy_member(source, target, cancelled):
                        return 0
            check_stop()
            batch.commit(check_stop)
    except InterruptedError:
        if not cancelled():
            raise
        return 0
    return len(found)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("examples", "hood", "ccraft", "vto", "smpl"))
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        count = import_members(archive, args.kind, args.destination.resolve())
    print(f"已导入 {count} 个本地资源：{args.destination}")


if __name__ == "__main__":
    main()
