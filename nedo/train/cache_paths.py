"""Map garment identities to portable file names without changing the IDs."""

import json
import os
from pathlib import Path
import re


VTO_TSHIRT_WALK = "tshirt_shape01_104_17.pkl"
MOTION_INDEX = "nedo-motions.json"


def portable_garment_name(name):
    if re.fullmatch(r"[a-z0-9_-]+", name) and not re.fullmatch(
        r"con|prn|aux|nul|com[1-9]|lpt[1-9]", name
    ):
        return name
    return "~" + name.encode("utf-8").hex()


def garment_cache(data, collection, name):
    cache = Path(data.cache_root) / collection if data.cache_root else (
        Path(getattr(data, collection + "_root")) / "nedo_garments"
    )
    portable = cache / (portable_garment_name(name) + ".pt")
    if not portable.is_file() and os.name != "nt" and Path(name).name == name:
        legacy = cache / f"{name}.pt"
        if legacy.is_file():
            return legacy
    return portable


def motion_files(data):
    root = Path(data.motion_root)
    index = root / MOTION_INDEX
    if index.is_file():
        names = json.loads(index.read_text(encoding="utf-8-sig"))
        if (not isinstance(names, list) or not names or
                any(not isinstance(name, str) or Path(name).name != name or not name.lower().endswith(".npz")
                    or name.lower().endswith(".part.npz") for name in names)
                or len({name.casefold() for name in names}) != len(names)):
            raise ValueError(f"动作缓存清单无效，请重新准备数据 · {index}")
        paths = sorted(root / name for name in names)
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"动作缓存不完整，请重新准备数据 · {path}")
        return paths
    # Compatibility with existing, manually supplied motion directories.
    return sorted(path for path in root.glob("*") if path.suffix.lower() == ".npz"
                  and path.is_file() and not path.name.lower().endswith(".part.npz"))


def vto_motion_sources(data):
    directory = Path(data.vto_root)
    simulations = directory / "simulations"
    sources = {path.stem: path for path in simulations.glob("dress_shape01_*.pkl") if path.is_file()}
    walk_id = "dress_shape01_104_17"
    if walk_id not in sources:
        # The official repo only provides 104_17 under tshirt. ZIP import keeps it with the other motions.
        candidates = [simulations / VTO_TSHIRT_WALK]
        if directory.name == "dress":
            candidates.append(directory.parent / "tshirt" / "simulations" / VTO_TSHIRT_WALK)
        walk = next((path for path in candidates if path.is_file()), None)
        if walk is not None:
            sources[walk_id] = walk
    return sorted(sources.items())
