# Pipeline and architecture

[README](README.md) · [Configuration](CONFIGURATION.md) · [Development](DEVELOPMENT.md) · [U-Net batching methods](UNET_BATCHING_METHODS.md) · [Rendered foreground-aware patch pipeline](PATCH_SELECTION_PIPELINE.md) · [Signal-safe batch augmentation](SAFE_RIGID_AUGMENTATION.md)

## Scientific scope

The pipeline learns magnitude and phase echo synthesis from ABRIM MEGRE data. At training time, one actually acquired echo is held out as the supervised target and 1–4 different echoes form the input set. The requested target TE conditions the generator. Sampling includes forward extrapolation, interpolation, backward extrapolation and other arrangements; training is not restricted to early-to-late synthesis.

The intended downstream workflow combines acquired and synthetic echoes for SWI/QSM research. The split scripts implement data preparation and model training. They do not implement an automatic end-to-end reconstruction/export workflow or establish clinical equivalence to acquired late echoes.

## Preprocessing

1. Discover subject/session/run cases, match nine echoes, read TE metadata and identify phase sources.
2. Validate NIfTI dimensions, spatial grids, affines and finite values.
3. Obtain filtered phase from an existing `filteredphase_orig` volume or CLEAR-SWI with genuine phase inputs.
4. Build a TE3 magnitude BET mask (`-f 0.2`, robust center and mask output by default), then apply the configured 2 mm erosion.
5. Write physical-value masked magnitude/phase images and optional shell-style normalized QC/export images.
6. Create or reuse a deterministic subject-level training/evaluation/test split: defaults 70%/15%/15%, seed 42. Opt-in small-dataset mode retains the original two-way 80% training / 20% validation split (no independent held-out test) and can reuse a compatible legacy workbook without rewriting it. Allocation uses independent subjects, keeps sessions/runs together, and guarantees at least one subject per nonzero partition. Test rows are prepared in the same cache layout but excluded from training, epoch validation, early stopping and best-checkpoint selection. A separate final test evaluation workflow is not implemented.
7. Compute physical-value normalization statistics, create overlapping chunks, annotate nonempty patches with brain-mask occupancy and train-only eligibility flags, and build the uncompressed float32 NumPy cache.
8. Record the derived-data completion signature and validate artifact consistency.

Chunk cores cover remainder voxels. Padding makes spatial dimensions divisible by 8 (the generator's native stride), or optionally 16/32. The default grid is 2 × 2 × 2 (one cut per axis; 8 nominal sub-cubes) with 20-voxel overlap. The dashboard allows independent nonnegative integer cut counts for each of the X, Y and Z axes and derives CHUNK_GRID=[cutsX+1,cutsY+1,cutsZ+1] automatically. For example, cuts 1/2/3 yield 2 × 3 × 4 = 24 nominal sub-cubes. Both asymmetric and symmetric grids are supported; physical voxel dimensions and patch overlap influence memory use. **Optionally**, the existing BET/eroded brain mask defines a subject-specific bounded ROI before the same grid logic runs; the alternative full-volume mode applies a 1 × 1 × 1 grid. Both paths reuse the same HDF5 and NumPy chunk cache writer and the existing training sampler. See the [supervisor comparison of grid patches and full-volume training](UNET_BATCHING_METHODS.md), including memory trade-offs and explicit coordinate transforms. Optionally, the training iterator skips patches whose brain-mask occupancy is below the user-set threshold, while validation, held-out test data, the stored patches, and reconstruction geometry remain complete. The [foreground-aware patch selection guide](PATCH_SELECTION_PIPELINE.md) includes GitHub-rendered Mermaid diagrams and a reproducible supervisor-facing experiment.

Training validates the artifact signature, cohort, partition assignments, per-echo statistics and referenced cache files. It additionally exercises the training sampler for both modalities and both partitions before the epoch loop. Preprocessing performs artifact validation without importing the training module.

## Signal-safe training-batch augmentation

After loading canonical HDF5/NumPy chunks and selecting input/target echoes, the optional training-only [signal-safe rigid augmentation](SAFE_RIGID_AUGMENTATION.md) applies integer-voxel translations and quarter-turn rotations to all sample tensors with a single shared index mapping. Every nonzero value must remain within the original patch boundaries; unsafe orientations are rejected before transformation. No continuous-angle interpolation or cached augmentation datasets are produced. The rigid-transform implementation leaves preprocessing-derived signatures, validation and held-out testing unchanged. Its default is enabled for new training configurations, with in-plane rotation; selecting all-plane rotation first checks isotropic voxel spacing from every training subject's prepared NIfTI affine. The [English rendered pipeline](SAFE_RIGID_AUGMENTATION.md) describes the containment proof and MRI physical-spacing restrictions.

## Two normalization domains

| Domain | Files | Use |
|---|---|---|
| Physical values | `mag_bet/`, `phase_bet/` and associated caches/statistics | Model input/target sampling and reversible normalization |
| Shell-style normalized exports | `mag_norm/`, `phase_norm/` | QC/export; not the CEASET training domain |

Magnitude scaling is derived from the selected input echoes' whole-brain statistics, using the earliest usable input and robust percentile handling. Phase scaling derives from the selected inputs' robust absolute phase/TE rate, referenced to 30 ms. Held-out target information must not determine the dynamic sample scale. Undo the sample scale when interpreting outputs in physical units.

The nonlinear phase QC/export transform uses an amplitude across all nine echoes; it is deliberately excluded from model training. The fixed TE3 mask and filtered phase remain preprocessing inputs. This does not demonstrate an acquisition chain independent of all held-out echoes: deployment with fewer echoes must retain the required mask input or separately validate an available-echo masking/phase-processing strategy.

## Generator and critic

```mermaid
flowchart TD
    A["Selected echoes and input TEs"] --> B["Shared 3D encoder and attention fusion"]
    T["Requested target TE"] --> B
    B --> G["FiLM-conditioned decoder"]
    P["Physical baseline"] --> F["Synthetic echo: baseline plus residual"]
    G --> F
    F --> D["Critic"]
    R["Acquired held-out echo"] --> D
    F --> I["Interpolated real/synthetic targets"]
    R --> I
    I --> GP["Gradient penalty"]
    D --> L["Adversarial objectives"]
    GP --> L
```

The generator shares a 3D encoder across selected echoes, combines features with attention and conditions its decoder on TE. It retains learned TE embeddings and an optional raw-TE FiLM path. The output is a deterministic physics baseline plus a learned residual, allowing local detail to depart from the coarse physical prior.

The magnitude baseline uses exponential decay fitting across multiple inputs, or a configured R2* prior for a single echo. The phase baseline uses local phase/TE behavior with magnitude-derived SNR weighting and robust frequency weighting enabled by default.

The critic scores real and synthetic target volumes. It provides an adversarial signal; its score is not a calibrated probability or a clinical image-quality measurement.

## Losses

The critic minimizes the implementation's WGAN-GP objective:

$$L_D = \mathbb{E}[D(\hat{x})] - \mathbb{E}[D(x)] + \lambda_{GP}\,\mathbb{E}\left[(\|\nabla_{\tilde{x}}D(\tilde{x})\|_2-1)^2\right].$$

Here $x$ is the acquired target, $\hat{x}$ the generated target, and $\tilde{x}$ an interpolated real/synthetic target. The default gradient-penalty coefficient is 10. The dashboard's Wasserstein gap uses the opposite score difference, $\mathbb{E}[D(x)]-\mathbb{E}[D(\hat{x})]$.

Generator training combines reconstruction, adversarial, edge and coarse structural physics terms. The physics term compares blurred prediction/baseline with intensity and local structural components; it is not a voxelwise residual penalty intended to force fine vessels to match the baseline. Perceptual loss is disabled by default and requires separately supplied RadImageNet weights if enabled.

An optional continuous-TE auxiliary update uses coarse physics supervision at random 4–40 ms TEs every fourth batch by default. It does not supply an acquired target, an adversarial target or evidence of accuracy throughout that range. Model quality still requires independent evaluation.

## Training and monitoring

Magnitude and phase train sequentially. The current stable path uses a direct Python loop, batch size 1, a dynamic echo axis and float32 policy. Single-GPU mode puts generator and critic on logical GPU 0; dual-GPU mode puts generator on GPU 0 and critic/gradient penalty on GPU 1.

The default critic schedule is two updates per magnitude batch and one per phase batch. Fixed validation uses a deterministic protocol. Lowest fixed-validation MAE selects the best generator; early stopping monitors meaningful improvements after its configured starting epoch.

| Plot | Meaning |
|---|---|
| Generator loss | Combined generator training objective |
| Critic loss | Critic objective, including gradient penalty |
| Wasserstein gap | Real-minus-synthetic critic score difference |
| Gradient penalty | Critic gradient regularization diagnostic |
| Reconstruction loss | Generator reconstruction component |
| Fixed validation MAE | Validation error used for best-checkpoint selection |

Losses have different scales and purposes. A favorable critic gap alone does not establish fidelity, preserved anatomy, or improved SWI/QSM output. Compare held-out image reconstructions and downstream results in addition to training curves.

## Saved artifacts and downstream use

Checkpoints and history filenames include the run identity described in [Configuration](CONFIGURATION.md). Optimizer-inclusive TensorFlow state supports training continuation; generator `.weights.h5` files contain weights rather than a complete standalone exported inference graph. Recreate the matching generator architecture and normalization using the saved configuration before loading those weights.

The source notebook's optional inference/evaluation cells are not bundled as new standalone commands. They may need explicit checkpoint paths for the new naming convention. Automatic SWI/QSM assembly, reconstruction and quantitative downstream evaluation remain separate work.

Live MRI previews reuse the existing fake tensor from the first critic update. A detached, downsampled central transversal chunk slice is returned separately from scalar metrics and is never included in a loss. Publishing occurs after the batch, so the displayed image represents the output before that batch’s subsequent weight updates.
