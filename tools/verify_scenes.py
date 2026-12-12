"""Run the official scene suite and verify the exported trajectory contract."""

import argparse
import json
from pathlib import Path

import numpy as np

from nedo.resources import PRESETS, scene_inputs
from nedo.rollout import EXCESSIVE_STRETCH_FRACTION, run_rollout


def verify_archive(folder, result):
    with np.load(folder / "rollout.npz", allow_pickle=False) as rollout:
        positions = rollout["positions"]
        body = rollout["body_positions"]
        faces = rollout["faces"]
        body_faces = rollout["body_faces"]
        steps = rollout["saved_steps"]
        times = rollout["times"]
        assert positions.ndim == body.ndim == 3 and positions.shape[2] == body.shape[2] == 3
        assert len(positions) == len(body) == len(steps) == len(times)
        assert len(rollout["component_id"]) == positions.shape[1]
        assert steps[0] == 0 and steps[-1] == result["total_steps"]
        assert np.all(np.diff(steps) > 0) and np.all(np.diff(times) > 0)
        assert np.isfinite(positions).all() and np.isfinite(body).all()
        if "saved_bad_edge_fractions" in rollout:
            fractions = rollout["saved_bad_edge_fractions"]
            assert fractions.shape == steps.shape
            assert np.isfinite(fractions).all() and np.all((0 <= fractions) & (fractions <= 1))
            flagged = np.flatnonzero(fractions > EXCESSIVE_STRETCH_FRACTION)
            summary = result["saved_frame_stretch"]
            assert summary["peak_fraction"] == fractions.max()
            assert summary["excessive_frames"] == len(flagged)
            assert summary["first_excessive_frame"] == (int(flagged[0]) if len(flagged) else None)
            assert summary["first_excessive_step"] == (int(steps[flagged[0]]) if len(flagged) else None)
        for indices, vertices in ((faces, positions), (body_faces, body)):
            assert indices.shape[1] == 3
            assert not indices.size or 0 <= indices.min() <= indices.max() < vertices.shape[1]
        return len(steps)


def stretch_diagnostics(folder):
    path = folder / "metrics.jsonl"
    if not path.is_file():
        return {}
    peak = 0.0
    onset = None
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            fraction = row["bad_edge_fraction"]
            assert np.isfinite(fraction) and 0.0 <= fraction <= 1.0, "invalid edge diagnostic"
            peak = max(peak, fraction)
            if onset is None and fraction > 0.05:
                onset = row["step"]
    return {"max_bad_edge_fraction": peak, "first_excessive_stretch_step": onset}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assets", default="")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--scene", action="append")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    scenes = args.scene or sorted(item.stem for item in PRESETS.glob("*.yaml"))
    overrides = {"steps": args.steps, "save_stride": 1, "check_stride": 1} if args.steps is not None else {}
    records = []
    for scene in scenes:
        folder = args.output / scene
        try:
            if (folder / "result.json").is_file():
                result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
                assert result["weights"] == str(args.weights.resolve()), "inconsistent weights"
                assert args.steps is None or result["total_steps"] == args.steps, "inconsistent step limit"
            else:
                path, sequence, base = scene_inputs(scene, asset_root=args.assets)
                result = run_rollout(path, args.weights, folder, sequence=sequence, base_config=base, overrides=overrides)
            assert result["status"] == "complete", result
            frames = verify_archive(folder, result)
            record = dict(scene=scene, status="pass", frames=frames, steps=result["steps"], seconds=result["seconds"])
            record.update(stretch_diagnostics(folder))
            if "saved_frame_stretch" in result:
                record["saved_frame_stretch"] = result["saved_frame_stretch"]
        except Exception as error:
            record = dict(scene=scene, status="error", error=f"{type(error).__name__}: {error}")
        records.append(record)
        print("VERIFY " + json.dumps(record, ensure_ascii=False), flush=True)
        report = args.output / "verification.json"
        report.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    if any(item["status"] != "pass" for item in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
