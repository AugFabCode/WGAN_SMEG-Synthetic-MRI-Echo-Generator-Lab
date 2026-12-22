"""One isolated saved-run evaluation process. No training or preprocessing."""
import csv
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys

from echo_gen_inference import (atomic_json, digest, HERE, ms_ssim_protocol,
                                DEFAULT_MS_SSIM_SCALES, validate_ms_ssim_calibration)
from echo_gen_extrapolation_benchmark import aggregate, select_tasks, METRICS


def validate_slice_size(shape, protocol):
    if min(shape) < protocol["min_slice_size"]:
        raise ValueError(
            f"Native axial slice {tuple(shape)} too small for MS-SSIM with "
            f"{protocol['scales']} scales (minimum {protocol['min_slice_size']} px). "
            "Choose fewer MS-SSIM scales in the Inference Dashboard for the whole evaluation job."
        )
    if min(shape) < 32:
        raise ValueError(f"Native axial slice {tuple(shape)} too small for LPIPS (minimum 32 px).")


def compute_ms_ssim(tf, u, v, protocol):
    return tf.image.ssim_multiscale(
        u[None,...,None], v[None,...,None], max_val=1.,
        power_factors=protocol["power_factors"],
        filter_size=protocol["filter_size"],
        filter_sigma=protocol["filter_sigma"])


RANGE_FIELDS = ("roi_voxels", "reference_below", "reference_above", "prediction_below",
                "prediction_above", "normalization_low", "normalization_high",
                "reference_min", "reference_max", "prediction_min", "prediction_max")


def normalize_for_evaluation(x, y, mask, bounds, mode):
    """Use one affine transform, based on the reference alone or a fixed interval."""
    import numpy as np
    if mode not in ("reference", "fixed"):
        raise ValueError("Invalid normalization mode")
    a, b = x[mask].astype("float64"), y[mask].astype("float64")
    if a.size == 0 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Empty ROI or non-finite prediction/reference")
    low, high = (float(a.min()), float(a.max())) if mode == "reference" else bounds
    width = high - low
    if not np.isfinite(width) or width <= 0:
        raise ValueError(f"Invalid normalization interval [{low}, {high}]; constant reference ROI")
    diagnostics = dict(roi_voxels=int(a.size), normalization_low=float(low), normalization_high=float(high),
                       reference_min=float(a.min()), reference_max=float(a.max()),
                       prediction_min=float(b.min()), prediction_max=float(b.max()),
                       reference_below=int(np.count_nonzero(a < low)), reference_above=int(np.count_nonzero(a > high)),
                       prediction_below=int(np.count_nonzero(b < low)), prediction_above=int(np.count_nonzero(b > high)))
    # Zero background outside the ROI; original arrays are never modified.
    u, v = ( (np.where(mask, z, low).astype("float64") - low) / width for z in (x, y))
    if not np.isfinite(u).all() or not np.isfinite(v).all():
        raise ValueError("Non-finite shared normalized image")
    return u, v, diagnostics


def normalized_voxel_metrics(a, b):
    import numpy as np
    delta = a-b
    mse = float(np.mean(delta**2))
    if np.std(a) == 0 or np.std(b) == 0:
        raise ValueError("NCC undefined for constant ROI")
    return dict(ncc=float(np.corrcoef(a,b)[0,1]),
                psnr=120. if mse == 0 else float(-10*np.log10(mse)),
                mae=float(np.mean(np.abs(delta))), rmse=float(np.sqrt(mse)))


def summarize_ranges(rows):
    by_cell = defaultdict(list)
    for row in rows:
        by_cell[(row["checkpoint"], row["combination"])].append(row)
    result = {}
    for key, items in by_cell.items():
        stats = {k: sum(row[k] for row in items) for k in RANGE_FIELDS[:5]}
        for k in RANGE_FIELDS[5:]:
            reducer = min if k.endswith(("_low", "_min")) else max
            stats[k] = reducer(row[k] for row in items)
        result[key] = stats
    return result


def image_metrics(x, y, mask, axis, bounds, lpips_model, protocol):
    import numpy as np
    import tensorflow as tf
    import torch
    from skimage.metrics import structural_similarity
    x, y, mask = (np.squeeze(a, axis=-1) for a in (x, y, mask))
    mask = mask > 0.5
    x, y, diagnostics = normalize_for_evaluation(x, y, mask, bounds, protocol["normalization_mode"])
    values = normalized_voxel_metrics(x[mask], y[mask])
    # Structural/perceptual metrics require bounded inputs; clipping is explicit
    # and accounted for, while voxel errors above retain every overshoot.
    x = np.moveaxis(np.clip(x, 0., 1.).astype("float32"), axis, 0)
    y = np.moveaxis(np.clip(y, 0., 1.).astype("float32"), axis, 0)
    mask = np.moveaxis(mask, axis, 0)
    validate_slice_size(x.shape[1:], protocol)
    ssim, multi, perceptual = [], [], []
    for i in np.flatnonzero(mask.any(axis=(1,2))):
        u, v = x[i], y[i]
        ssim.append(float(structural_similarity(u, v, data_range=1.,
                    gaussian_weights=True, sigma=1.5, use_sample_covariance=False)))
        multi.append(float(compute_ms_ssim(tf, u, v, protocol).numpy()[0]))
        with torch.inference_mode():
            tensors = [torch.from_numpy(np.ascontiguousarray(z*2-1, dtype=np.float32))[None,None].repeat(1,3,1,1)
                       for z in (u,v)]
            perceptual.append(float(lpips_model(*tensors).item()))
    # Exact equality is recorded separately and PSNR receives a declared finite ceiling.
    return dict(lpips=float(np.mean(perceptual)), ssim=float(np.mean(ssim)),
                ms_ssim=float(np.mean(multi)), **values, **diagnostics)


def main(project, args, output):
    request = json.loads(args.read_text())
    protocol = ms_ssim_protocol(request.get("ms_ssim_scales", DEFAULT_MS_SSIM_SCALES),
                                request.get("normalization_mode", "fixed"))
    validate_ms_ssim_calibration(request["calibration"], protocol)
    print(f"[INFERENCE] MS-SSIM: {protocol['scales']} scales, "
          f"{protocol['downsamplings']} downsamplings, minimum {protocol['min_slice_size']} px", flush=True)
    print(f"[INFERENCE] Shared normalization: {protocol['normalization_mode']}; "
          "structural metrics clipped to [0,1], voxel errors unclipped", flush=True)
    group = request["group"]
    saved = json.loads(Path(group["config"]).read_text())
    if saved.get("RUN_NAME") != group["run"]:
        raise ValueError("Saved configuration identity mismatch")
    fingerprints = saved.get("data_fingerprints")
    if not fingerprints or not all(Path(p).is_file() and digest(p) == sha for p,sha in fingerprints.items()):
        raise ValueError("Prepared data differs from saved training fingerprints")
    allowed = json.loads((HERE / "echo_gen_defaults.json").read_text())
    config = {k:v for k,v in saved.items() if k in allowed}
    config.update(TRAINING_RESUME=True, REBUILD_PATIENT_SPLIT=False,
                  CREATE_NEW_SPLIT_IF_MANIFEST_MISSING=False)
    config_path = output.with_suffix(".config.json")
    atomic_json(config_path, config)
    os.environ.update(ECHO_GEN_PROJECT_ROOT=str(project), ECHO_GEN_CONFIG=str(config_path),
                      ECHO_GEN_ACTION="inference")
    import echo_gen_training as t
    import echo_gen_preprocessing as p
    import numpy as np
    import pandas as pd
    import nibabel as nib
    import tensorflow as tf
    import torch
    import lpips
    import skimage
    # Inference uses only generator; LPIPS stays on CPU.
    torch.set_num_threads(2)
    model = lpips.LPIPS(net="alex", version="0.1").cpu().eval()
    mod = group["modality"]
    manifest = p.load_active_ceaset_manifest(modality=mod)
    subset = p.select_ceaset_split_rows(manifest, "eval")
    if subset.empty or subset.duplicated(["case_id","chunk_id"]).any():
        raise ValueError("Empty or duplicate validation manifest")
    # Check authoritative split directly: never create or migrate a split in inference.
    split = pd.read_excel(t.TRAIN_EVAL_SPLIT_MANIFEST_XLSX, sheet_name="patient_split", dtype=str)
    if split.case_id.duplicated().any() or split.groupby("patient_key").split.nunique().gt(1).any():
        raise ValueError("Invalid patient split")
    expected = set(split.loc[split.split == "eval","case_id"])
    if set(subset.case_id.astype(str)) != expected:
        raise ValueError("Validation cache differs from authoritative split")
    stats = pd.read_csv(t.CEASET_STATS_CSV)
    tasks = select_tasks(",".join(request["tasks"]))
    labels = list(t.CFG.echo_labels)
    axes = {}
    rows = []
    total = len(subset)*len(tasks)*len(group["candidates"])
    done = 0
    affected = 0
    csv_path = output.with_suffix(".csv")
    fields = ["checkpoint","modality","case_id","chunk_id","combination","split","exact_match","metric_protocol","ms_ssim_scales","normalization_mode",*METRICS,*RANGE_FIELDS]
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for candidate in group["candidates"]:
            if digest(candidate["file"]) != candidate["digest"]:
                raise ValueError("Checkpoint changed after selection")
            generator = None
            for _, row in subset.iterrows():
                case = str(row.case_id)
                if case not in axes:
                    source = p._prepared_case_path(case,mod,labels[0],t.CFG)
                    axes[case] = t.axial_chunk_axis(nib.load(str(source)).affine)
                    if axes[case] not in (0,1,2):
                        raise ValueError("Unknown anatomical slice orientation")
                for task in tasks:
                    inputs, target, _ = t.make_ceaset_sample_from_configuration(
                        row, mod, stats, labels.index(task.target),
                        [labels.index(e) for e in task.inputs],
                        augment_rng=None, continuous_auxiliary=False)
                    if generator is None:
                        generator = t.build_ceaset_generator_only(mod, tuple(target.shape))
                        generator.load_weights(candidate["file"])
                    with tf.device(t.GENERATOR_DEVICE):
                        fake = generator({k:tf.convert_to_tensor(v[None,...],dtype=tf.float32)
                                          for k,v in inputs.items()}, training=False).numpy()[0]
                    try:
                        values = image_metrics(target,fake,inputs["brain_mask"],axes[case],
                                               request["ranges"].get(mod),model,protocol)
                    except (ValueError, FloatingPointError) as exc:
                        raise ValueError(f"{mod} epoch {candidate['epoch']} case {case} chunk "
                                         f"{row.chunk_id} {task.id}: {exc}") from exc
                    if any(values[k] for k in RANGE_FIELDS[1:5]):
                        affected += 1
                        if affected == 1:
                            print(f"[INFERENCE] First clipped structural input: case {case} chunk {row.chunk_id} "
                                  f"{task.id}, interval [{values['normalization_low']}, {values['normalization_high']}], "
                                  f"prediction [{values['prediction_min']}, {values['prediction_max']}]", flush=True)
                    result = dict(checkpoint=f"epoch{candidate['epoch']:03d}", modality=mod,
                                  case_id=case, chunk_id=str(row.chunk_id), combination=task.id,
                                  split="eval", exact_match=values["rmse"] == 0,
                                  metric_protocol=protocol["id"], ms_ssim_scales=protocol["scales"],
                                  normalization_mode=protocol["normalization_mode"], **values)
                    writer.writerow(result)
                    rows.append(result)
                    done += 1
                    if done == total or done % 10 == 0:
                        stream.flush()
                        print(f"[INFERENCE] {mod} {group['run']} {done}/{total} {task.id} · clipped samples: {affected}", flush=True)
            del generator
            tf.keras.backend.clear_session()
    if done != total:
        raise RuntimeError("Incomplete manifest coverage")
    report = aggregate(rows,tasks,request["calibration"])
    range_stats = summarize_ranges(rows)
    for checkpoint in report["results"]:
        for cell in checkpoint["combinations"]:
            cell["range_diagnostics"] = range_stats[(checkpoint["checkpoint"], cell["combination"])]
    report.update(run=group["run"], modality=mod, candidates=group["candidates"],
                  hyperparameters=group["hyperparameters"], settings=group["settings"],
                  data_fingerprints=fingerprints, coverage=done, expected=total,
                  full_tranches=len(tasks)==7, ms_ssim=protocol, clipped_samples=affected,
                  versions=dict(tf=tf.__version__, torch=torch.__version__, skimage=skimage.__version__))
    atomic_json(output,report)


if __name__ == "__main__":
    main(*(Path(x) for x in sys.argv[1:]))
