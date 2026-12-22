"""One isolated saved-run evaluation process. No training or preprocessing."""
import csv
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


def image_metrics(x, y, mask, axis, bounds, lpips_model, protocol):
    import numpy as np
    import tensorflow as tf
    import torch
    from skimage.metrics import structural_similarity
    x, y, mask = (np.squeeze(a, axis=-1) for a in (x, y, mask))
    mask = mask > 0.5
    if not mask.any() or not np.isfinite(x[mask]).all() or not np.isfinite(y[mask]).all():
        raise ValueError("Empty ROI or non-finite prediction/reference")
    low, high = bounds
    data_range = high - low
    a, b = x[mask].astype("float64"), y[mask].astype("float64")
    delta = a-b
    mse = float(np.mean(delta**2))
    if np.std(a) == 0 or np.std(b) == 0:
        raise ValueError("NCC undefined for constant ROI")
    # Full native slices with the same background in both images.
    # No interpolation, per-image scaling or clipping to conceal overshoot.
    x = np.moveaxis(np.where(mask, x, low), axis, 0)
    y = np.moveaxis(np.where(mask, y, low), axis, 0)
    mask = np.moveaxis(mask, axis, 0)
    validate_slice_size(x.shape[1:], protocol)
    ssim, multi, perceptual = [], [], []
    for i in np.flatnonzero(mask.any(axis=(1,2))):
        u, v = ((z[i]-low)/data_range for z in (x,y))
        # Standard LPIPS and MS-SSIM input domain is fixed [0,1].
        # Reject out-of-range values instead of silently clipping.
        if min(u.min(), v.min()) < -1e-6 or max(u.max(), v.max()) > 1+1e-6:
            raise ValueError("Image outside declared fixed intensity range")
        ssim.append(float(structural_similarity(u, v, data_range=1.,
                    gaussian_weights=True, sigma=1.5, use_sample_covariance=False)))
        multi.append(float(compute_ms_ssim(tf, u, v, protocol).numpy()[0]))
        with torch.inference_mode():
            tensors = [torch.from_numpy(np.ascontiguousarray(z*2-1, dtype=np.float32))[None,None].repeat(1,3,1,1)
                       for z in (u,v)]
            perceptual.append(float(lpips_model(*tensors).item()))
    # Exact equality is recorded separately and PSNR receives a declared finite ceiling.
    return dict(lpips=float(np.mean(perceptual)), ssim=float(np.mean(ssim)),
                ms_ssim=float(np.mean(multi)), ncc=float(np.corrcoef(a,b)[0,1]),
                psnr=120. if mse == 0 else float(10*np.log10(data_range**2/mse)),
                mae=float(np.mean(np.abs(delta))), rmse=float(np.sqrt(mse)))


def main(project, args, output):
    request = json.loads(args.read_text())
    protocol = ms_ssim_protocol(request.get("ms_ssim_scales", DEFAULT_MS_SSIM_SCALES))
    validate_ms_ssim_calibration(request["calibration"], protocol)
    print(f"[INFERENCE] MS-SSIM: {protocol['scales']} scales, "
          f"{protocol['downsamplings']} downsamplings, minimum {protocol['min_slice_size']} px", flush=True)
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
    csv_path = output.with_suffix(".csv")
    fields = ["checkpoint","modality","case_id","chunk_id","combination","split","exact_match","metric_protocol","ms_ssim_scales",*METRICS]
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
                    values = image_metrics(target,fake,inputs["brain_mask"],axes[case],request["ranges"][mod],model,protocol)
                    result = dict(checkpoint=f"epoch{candidate['epoch']:03d}", modality=mod,
                                  case_id=case, chunk_id=str(row.chunk_id), combination=task.id,
                                  split="eval", exact_match=values["rmse"] == 0,
                                  metric_protocol=protocol["id"], ms_ssim_scales=protocol["scales"], **values)
                    writer.writerow(result)
                    rows.append(result)
                    done += 1
                    if done == total or done % 10 == 0:
                        stream.flush()
                        print(f"[INFERENCE] {mod} {group['run']} {done}/{total} {task.id}", flush=True)
            del generator
            tf.keras.backend.clear_session()
    if done != total:
        raise RuntimeError("Incomplete manifest coverage")
    report = aggregate(rows,tasks,request["calibration"])
    report.update(run=group["run"], modality=mod, candidates=group["candidates"],
                  hyperparameters=group["hyperparameters"], settings=group["settings"],
                  data_fingerprints=fingerprints, coverage=done, expected=total,
                  full_tranches=len(tasks)==7, ms_ssim=protocol,
                  versions=dict(tf=tf.__version__, torch=torch.__version__, skimage=skimage.__version__))
    atomic_json(output,report)


if __name__ == "__main__":
    main(*(Path(x) for x in sys.argv[1:]))
