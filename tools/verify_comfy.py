"""Exercise the released node through an actual local ComfyUI queue."""

import argparse
import json
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def get(url, payload=None):
    request = Request(url, None if payload is None else json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=15) as response:
            return json.load(response)
    except HTTPError as error:
        raise RuntimeError(error.read().decode()) from error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:48188")
    parser.add_argument("--assets", default="")
    parser.add_argument("--weights", default="2026-12-05.pt")
    parser.add_argument("--scene", default="sphere")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--preview-start", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    base = args.url.rstrip("/")
    schema = get(f"{base}/object_info/NeDOSimulate")
    assert "NeDOSimulate" in schema, "NeDO node is not installed"
    overrides = {"steps": args.steps, "save_stride": 1, "check_stride": 1, "render": {"resolution": [320, 320]}}
    if args.scene == "sphere":
        overrides["scene"] = {"resolution": 9, "layers": 2, "sphere_subdivisions": 2}
    prompt = {
        "1": {"class_type": "NeDOLoadWeights", "inputs": {"checkpoint": args.weights}},
        "2": {"class_type": "NeDOLoadScene", "inputs": {"preset": args.scene, "asset_root": args.assets,
                                                       "overrides_json": json.dumps(overrides)}},
        "3": {"class_type": "NeDOSimulate", "inputs": {"weights": ["1", 0], "scene": ["2", 0]}},
        "4": {"class_type": "NeDOPreview", "inputs": {"rollout": ["3", 0], "first_frame": args.preview_start,
                                                      "frame_count": 1, "size": 320}},
        "5": {"class_type": "PreviewImage", "inputs": {"images": ["4", 0]}},
        "6": {"class_type": "NeDOExport", "inputs": {"rollout": ["3", 0], "encode_video": True}},
    }
    response = get(f"{base}/prompt", {"prompt": prompt})
    prompt_id = response["prompt_id"]
    print("Submitted", prompt_id, flush=True)
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        record = get(f"{base}/history/{prompt_id}").get(prompt_id)
        if record:
            assert record["status"]["status_str"] == "success", json.dumps(record["status"], ensure_ascii=False)
            preview = record["outputs"]["5"]["images"]
            assert preview and Path(preview[0]["filename"]).suffix == ".png"
            print("VERIFIED", args.scene, args.weights, prompt_id)
            return
        time.sleep(2)
    raise TimeoutError(prompt_id)


if __name__ == "__main__":
    main()
