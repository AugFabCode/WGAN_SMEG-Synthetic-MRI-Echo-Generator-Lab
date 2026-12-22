# Echo Gen · Synthetic MRI Echo Generator

[Repository](https://github.com/AugFabCode/WGAN_SMEG-Synthetic-MRI-Echo-Generator-Lab)

Echo Gen is a research pipeline for generating MRI echoes from a variable set of acquired echoes and a requested echo time (TE). Its core is a **physics-conditioned 3D Wasserstein GAN with gradient penalty (WGAN-GP)**, trained separately for magnitude and phase on ABRIM multi-echo gradient-echo (MEGRE) data.

The research goal is to investigate whether synthetic late echoes, combined with acquired early echoes, can support SWI and QSM reconstruction with shorter acquisitions. Reduced acquisition time, improved vessel visibility, and reduced noise are **hypotheses to evaluate**, not established results of this implementation.

## What is included

- Independent preprocessing and training commands, extracted from the source notebook.
- ABRIM discovery, filtered-phase handling, TE3 masks, physical-value normalization statistics, subject-level splits, chunks and a fast NumPy cache.
- A local dashboard with dataset paths, model parameters, training hyperparameters, a WGAN-GP diagram, epoch curves, low-overhead training MRI previews an event feed and optional process logs. If the dashboard server restarts while the browser is open, the first affected Start/Stop request automatically renews the short-lived local request token and retries only the rejected action once, without reloading or discarding form values; invalid Host headers and network errors are not retried.
- Configuration-based checkpoint names, fixed-validation best-model selection and optimizer-inclusive resume.
- Compatibility with the existing project folders and both supported cache layouts.
- Optional per-subject brain-mask ROI cropping, 3-D grid patches or full-volume sampling, and stride-aligned zero padding; reuse of the current HDF5/NumPy chunk pipelines.
- Optional **brain-aware training patch selection**: measure foreground-mask occupancy, skip nearly empty grid patches only during training, and retain complete nonempty geometry for evaluation and SWI/QSM assembly; see the [rendered pipeline and scientific rationale](PATCH_SELECTION_PIPELINE.md).
- Optional **signal-safe 3-D training augmentation**: exact voxel-preserving right-angle rotations and integer translations applied identically to all echoes, the target, physics baselines and brain mask. See the [English illustrated pipeline](SAFE_RIGID_AUGMENTATION.md).
- **New dashboard defaults:** enable brain bounding-box cropping (4-voxel margin), filter grid patches below 3% mask occupancy for training, default to one cut per axis (8 nominal sub-cubes) while allowing independent X/Y/Z cut counts, and enable exact rigid augmentation with 4-voxel translation, 75% in-plane rotation attempts, and two echo samples per chunk per epoch. The **Custom cuts along X/Y/Z** controls show the resulting total sub-cube count (1/1/1 cuts → 8; 1/2/3 cuts → 24); asymmetric grid cuts are supported. The **All 3 planes** option is permitted only with isotropic source voxels and is validated against prepared NIfTI headers.

## Quick start

Use your working Echo Gen environment, or create the Python 3.11 environment described in [Getting started](GETTING_STARTED.md). From the repository root:

```bash
python -m pip install -r requirements-echo-gen-training.txt
python echo_gen_dashboard.py
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765), enter the ABRIM directory, run **Preprocess data**, and then **Start training**. FSL is required for preprocessing; CLEAR-SWI is also required when filtered phase must be computed. The MRI dataset and trained weights are not bundled.

Set subject percentages under **01 · Data & preprocessing** (default **70% training / 15% evaluation / 15% test**). For small/legacy datasets, the opt-in **Small-dataset experiment** uses the original **80% training / 20% validation** split with no independent test; the 20% is used for checkpoint selection and early stopping, not unbiased final testing. The test partition is held out from training and model selection. **Stop training** interrupts at a safe boundary; resume uses the last saved checkpoint.

The dashboard's **03 · Training setup** includes the live MRI preview checkbox and **Preview interval (seconds)** before training starts. Set the interval to **20** for the requested cadence (default: 60). The preview displays all K=1–4 actual sampled acquired input echoes with individual echo/TE labels, plus generator output, acquired target and error. Each 2-D slice is enlarged exactly 3× by nearest-neighbor pixel replication (nine identical display pixels per source pixel). No previews are saved; the latest snapshot per modality remains in memory.

For command-line execution, copy [echo_gen_config.example.json](echo_gen_config.example.json) to `echo_gen_config.json`, replace `SOURCE_ROOT`, then run:

```bash
python preprocess_echo_gen.py --config echo_gen_config.json
python train_echo_gen.py --config echo_gen_config.json
```

The training command uses already prepared data; it does not launch preprocessing. The dashboard's **3D U-Net sampling geometry** controls support the existing grid-patch mode or one full-volume sample per subject, with optional brain-mask ROI cropping and configurable 8/16/32-voxel alignment. Geometry changes require **Rebuild derived training chunks** followed by **Preprocess data** before training. See the [supervisor-oriented comparison](UNET_BATCHING_METHODS.md). The current direct training loop requires **batch size 1**. Full-volume 3D workloads may require substantial GPU memory; CPU mode is intended for small checks.

## Documentation

| Guide | Contents |
|---|---|
| [Getting started](GETTING_STARTED.md) | Environment, input data, dashboard, CLI and remote access |
| [Inference and evaluation workflow](INFERENCE_DASHBOARD.md) | Checkpoint selection, shared normalization, metrics, seven fixed tranches and reports |
| [Pipeline and architecture](PIPELINE.md) | Preprocessing, normalization, generator, critic, losses and validation |
| [Configuration reference](CONFIGURATION.md) | Supported settings, defaults, overrides, checkpoint identity and resume |
| [3-D U-Net batching methods](UNET_BATCHING_METHODS.md) | **Supervisor guide:** grid patches vs. mask-cropped full volumes, VRAM trade-offs, alignment, sampling and research comparison |
| [Troubleshooting](TROUBLESHOOTING.md) | Dataset/cache errors, GPU setup, run monitoring and locks |
| [Development and validation](DEVELOPMENT.md) | Module responsibilities, tests, provenance and verification limits |

## Project layout

No existing data directories are relocated. Documentation files live in the repository root.

| Location | Purpose |
|---|---|
| `preprocess/` | Prepared volumes, masks, metadata, split, statistics and caches |
| `models/SWI-CEASET-ABRIM-V8/<modality>/` | Generator/critic weights, best model, configuration and training state |
| `training/SWI-CEASET-ABRIM-V8/` | Dashboard launch configurations/logs and per-modality epoch histories |
| `architecture/`, `evaluation/` | Existing locations retained for architecture/evaluation work |
| `synthetic/`, `inference/` | Existing locations retained for downstream generation/reconstruction work |

The new entry points do not automatically run the source notebook's optional inference or qualitative-evaluation cells, nor a complete SWI/QSM reconstruction pipeline. See [Pipeline and architecture](PIPELINE.md) for scope and normalization details.

## Validation status

Configuration, synthetic-data, and preprocessing/training-validation regression tests are available:

```bash
python -m unittest -v test_echo_gen.py test_echo_gen_data.py test_echo_gen_preview.py test_echo_gen_partition.py test_echo_gen_events.py test_echo_gen_unet_batching.py
```

Full ABRIM preprocessing and GPU training have not been verified in the delivery environment. Browser rendering also remains unverified. See [Development and validation](DEVELOPMENT.md) for the checks performed and their limits.

The **Event feed** summarizes recent process output. The original **Process log** is hidden by default; enable **Show original process log** when you need raw details. Full on-disk logs continue to be recorded.
