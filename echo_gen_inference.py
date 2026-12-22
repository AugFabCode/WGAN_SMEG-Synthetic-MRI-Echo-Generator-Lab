"""Read-only checkpoint inventory and isolated evaluation job orchestration."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid

from echo_gen_extrapolation_benchmark import TASKS, select_tasks, frozen_bounds

PROFILE = "SWI-CEASET-ABRIM-V8"
HERE = Path(__file__).resolve().parent
MODALITIES = ("magnitude", "phase")
DEFAULT_MS_SSIM_SCALES = 4
MS_SSIM_WEIGHTS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)
MS_SSIM_FILTER_SIZE = 11


def ms_ssim_protocol(scales=DEFAULT_MS_SSIM_SCALES, normalization_mode="reference"):
    """Fixed native-resolution metric definition shared by coordinator and worker."""
    if type(scales) is not int or not 2 <= scales <= 5:
        raise ValueError("MS-SSIM scales must be an integer from 2 to 5")
    if normalization_mode not in ("reference", "fixed"):
        raise ValueError("Normalization mode must be reference or fixed")
    weights = MS_SSIM_WEIGHTS[:scales]
    if scales < 5:
        weights = tuple(w / sum(weights) for w in weights)
    # Conservative minimum: each factor-of-two reduction leaves an 11px window.
    return dict(id=f"validation_native_axial_ms_ssim{scales}_{normalization_mode}_v3",
                normalization_mode=normalization_mode,
                structural_range_policy="clip_0_1", voxel_error_domain="shared_normalized_unclipped",
                scales=scales, downsamplings=scales - 1,
                power_factors=list(weights), filter_size=MS_SSIM_FILTER_SIZE,
                filter_sigma=1.5, min_slice_size=MS_SSIM_FILTER_SIZE * 2**(scales - 1))


def validate_ms_ssim_calibration(calibration, protocol):
    if calibration is not None and (not isinstance(calibration, dict)
            or calibration.get("metric_protocol") != protocol["id"]):
        raise ValueError("Frozen calibration must declare metric_protocol="
                         + protocol["id"] + " and be derived using that protocol")


def digest(path):
    with Path(path).open("rb") as f:
        sha = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
        return sha.hexdigest()


def inventory(project):
    project = Path(project)
    result = []
    for modality in MODALITIES:
        root = project / "models" / PROFILE / modality
        for config in sorted(root.glob("configuration_*.json")):
            run = config.stem.removeprefix("configuration_")
            history = project / "training" / PROFILE / modality / f"history_{run}.csv"
            try:
                saved = json.loads(config.read_text())
                if saved.get("RUN_NAME") != run:
                    raise ValueError("Run identity mismatch")
                with history.open() as stream:
                    rows = list(csv.DictReader(stream))
                candidates = []
                seen = set()
                for row in rows:
                    epoch = int(row["epoch"])
                    if epoch in seen:
                        raise ValueError("Duplicate epoch in history")
                    seen.add(epoch)
                    loss = float(row["g_total"])
                    path = root / f"generator_{run}_epoch{epoch:03d}.weights.h5"
                    if epoch > 0 and math.isfinite(loss) and int(row["batches"]) > 0 and path.is_file():
                        candidates.append(dict(epoch=epoch, loss=loss, file=str(path)))
                candidates.sort(key=lambda c: (c["loss"], c["epoch"]))
                result.append(dict(run=run, modality=modality, candidates=candidates,
                    config=str(config), hyperparameters=saved.get("TRAINING_HYPERPARAMETERS", {}).get(modality, {}),
                    settings={k:saved.get(k) for k in ("MODEL_FILTERS", "MODEL_TE_EMBED_DIM",
                       "TE_EMBEDDING_SCALE_MS", "INPUT_COUNT_PROBABILITIES", "SAMPLING_REGIME_WEIGHTS")}))
            except (OSError, ValueError, TypeError, KeyError) as exc:
                result.append(dict(run=run, modality=modality, candidates=[], error=str(exc)))
    return result


def report_root(project):
    return Path(project) / "evaluation" / PROFILE / "inference_dashboard"


def reports(project):
    result = []
    for path in sorted(report_root(project).glob("*/report.json"), reverse=True):
        try:
            result.append(json.loads(path.read_text()))
        except (OSError, ValueError):
            continue
    return result


def prepare_request(project, payload):
    if not isinstance(payload, dict) or payload.get("split", "eval") != "eval":
        raise ValueError("Only split=eval is supported")
    n = payload.get("top_n", 10)
    if type(n) is not int or n < 1:
        raise ValueError("Top N must be a positive integer")
    protocol = ms_ssim_protocol(payload.get("ms_ssim_scales", DEFAULT_MS_SSIM_SCALES),
                                payload.get("normalization_mode", "reference"))
    tasks = select_tasks(payload.get("tasks", "all"))
    selected = payload.get("runs")
    if not isinstance(selected, list) or not selected:
        raise ValueError("Select at least one run/modality")
    known = {(r["run"], r["modality"]): r for r in inventory(project)}
    groups = []
    keys = set()
    calibration = payload.get("calibration")
    validate_ms_ssim_calibration(calibration, protocol)
    for item in selected:
        key = (item["run"], item["modality"])
        if key in keys or key not in known or not known[key]["candidates"]:
            raise ValueError("Duplicate or unavailable run/modality")
        keys.add(key)
        group = known[key]
        if calibration is not None:
            frozen_bounds(calibration, key[1])
        groups.append(group)
    ranges = {}
    if protocol["normalization_mode"] == "fixed":
        supplied = payload.get("ranges")
        if not isinstance(supplied, dict):
            raise ValueError("Provide fixed normalized intensity ranges by modality")
        for _, modality in keys:
            pair = supplied.get(modality)
            if (not isinstance(pair, list) or len(pair) != 2 or
                    not all(type(v) in (float, int) and math.isfinite(v) for v in pair)
                    or pair[0] >= pair[1] or not math.isfinite(pair[1] - pair[0])):
                raise ValueError("Invalid fixed intensity range for " + modality)
            ranges[modality] = pair
    return dict(groups=groups, top_n=n, tasks=[t.id for t in tasks],
                calibration=calibration, ranges=ranges, split="eval", ms_ssim_scales=protocol["scales"],
                normalization_mode=protocol["normalization_mode"])


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def execute(project, request_path):
    project = Path(project).resolve()
    lock = project / ".echo_gen_job.lock"
    token = uuid.uuid4().hex
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(dict(pid=os.getpid(), token=token, action="inference"), stream)
    try:
        request = json.loads(Path(request_path).read_text())
        protocol = ms_ssim_protocol(request.get("ms_ssim_scales", DEFAULT_MS_SSIM_SCALES),
                                    request.get("normalization_mode", "fixed"))
        validate_ms_ssim_calibration(request["calibration"], protocol)
        request["ms_ssim_scales"] = protocol["scales"]
        request["normalization_mode"] = protocol["normalization_mode"]
        folder = Path(request_path).parent
        summaries = []
        for i, group in enumerate(request["groups"]):
            # One fresh Python process per saved configuration; avoid stale imported globals.
            args = folder / f"group_{i}.json"
            unique = []
            seen = set()
            for item in group["candidates"]:
                sha = digest(item["file"])
                if sha not in seen:
                    unique.append(dict(item, digest=sha))
                    seen.add(sha)
                if len(unique) == request["top_n"]:
                    break
            atomic_json(args, dict(request, groups=[], group=dict(group, candidates=unique)))
            print(f"[INFERENCE] {group['run']} {group['modality']} selected {len(unique)} / {request['top_n']}", flush=True)
            out = folder / f"result_{i}.json"
            subprocess.run([sys.executable, "-u", str(HERE / "echo_gen_inference_worker.py"),
                            str(project), str(args), str(out)], check=True)
            summaries.append(json.loads(out.read_text()))
        atomic_json(folder / "report.json", dict(job=folder.name, state="completed",
                   protocol=protocol["id"], ms_ssim=protocol, groups=summaries,
                   tasks=request["tasks"], calibration=request["calibration"], ranges=request["ranges"]))
    finally:
        if lock.exists() and json.loads(lock.read_text()).get("token") == token:
            lock.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("project", type=Path)
    parser.add_argument("request", type=Path)
    args = parser.parse_args()
    execute(args.project, args.request)
