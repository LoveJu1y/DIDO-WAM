# DIDO video usage

This directory contains the LIBERO and full RoboTwin Object-aware V2 FT/DMD
flows, formal Wan22 video inference, and data/cache tools. Galbot and clean2500
are outside this release. The four robot recipes use cached DINOv3 targets.
Earlier LIBERO experiments with online DINOv2 used different supervision and
training settings. Their experiment-specific launchers and configs are archived.

All entrypoints run in the foreground. Nothing starts tmux, nohup, detached
jobs, or background training. Commands below are examples to run in your own
environment. Single-H100 checks loaded the selected checkpoints and performed
one optimizer update per tested phase on real inputs. The staged FT and DMD
updates matched two independent original runs on each dataset. These checks
used batch size one and fresh AdamW
state. The DMD checks used saved generator/critic weights and the base real
score model. A fresh DMD training run initializes all three from the FT weights.

## Installation and verification boundary

Use a dedicated environment and this source checkout. Do not install into a
shared training environment. Python 3.10 is the inspected environment's
version family.

The upstream `requirements.txt` is a historical dependency declaration,
**not a tested environment lock**. It includes demo dependencies and omits
production imports. `requirements-runtime.txt` documents a narrower runtime
surface using observed package metadata; it too is **not a tested lock** and
does not establish what was installed during the historical training runs.
The mandatory dataset dependencies are explicit: pandas 2.2.3 and decord
0.6.0 were imported successfully with the release dataset module in an existing
Python 3.10 environment (torch 2.5.1+cu121, NumPy 1.26.4). This is CPU import
evidence, not a decoder or installation test. Separately inspected historical
environment metadata lists pandas 2.3.3 and decord 0.6.0; its interpreter could
not be executed due to permissions. The runtime file combines inspected inputs
with these tested direct-import versions; its entire resolver result is untested.

An isolated installation can start with:

```bash
python3.10 -m venv /your/venvs/dido-video
source /your/venvs/dido-video/bin/activate
python -m pip install --upgrade pip
# First install the torch 2.5.1 / torchvision 0.20.1 build appropriate for
# your CUDA platform, then inspect the resolver result for the runtime file.
python -m pip install -r /your/DIDO-WAM/video/requirements-runtime.txt
# Install flash-attn 2.7.2.post1 against that same torch/CUDA toolchain.
```

The inspected metadata reported torch 2.5.1+cu121, torchvision 0.20.1+cu121,
FlashAttention 2.7.2.post1 and Triton 3.1.0. These versions have not been
revalidated as a working GPU combination here. Check import compatibility,
CUDA ABI, driver support, GPU memory and multi-node NCCL before training.
Direct model attention calls require a working FlashAttention kernel, even
though an unrelated attention helper has an optional fallback.

Install an `ffmpeg` executable on PATH for the full LIBERO exporter.
`imageio-ffmpeg` alone does not establish that requirement. The optional
generic LIBERO exporter's parquet fallback needs a pandas parquet engine
(for example pyarrow); the advertised full V2 exporter does not use it.
Optional upstream prompt-extension/sequence-parallel features may need
additional packages such as dashscope, qwen-vl-utils or xfuser; these features
are retained source, not validated release workflows. No demo/torchao setup
is required for the advertised paths.

After provisioning the runtime dependencies, run `cd /your/DIDO-WAM/video`
and use `python run.py` as shown below. The training and inference commands
load their Python modules, scripts and YAML recipes from this checkout.
Imports and config defaults resolve relative to this directory, not a private
research checkout. The new entrypoint/preflight modules can be imported on CPU
without importing torch. Their `--check` modes check filesystem/configuration
contracts only, not weight contents, decoding or GPU functionality.

## External assets

Set absolute paths in your shell. No model, training data, annotation, cache,
checkpoint or credential is bundled or downloaded automatically.

| Variable | Required value |
| --- | --- |
| `DIDO_WAN_MODELS_ROOT` | Parent directory containing `Wan2.2-TI2V-5B/`. No cwd-based `wan_models` fallback. |
| `DIDO_TURBO_INIT_CKPT` | Original Turbo generator checkpoint file for FT initialization. |
| `DIDO_LIBERO_CSV`, `DIDO_ROBOTWIN_CSV` | The respective clean production training CSV. |
| `DIDO_LIBERO_ANNOTATIONS`, `DIDO_ROBOTWIN_ANNOTATIONS` | Parent of dataset subdirectories containing paired dense object/gripper JSONL annotations. |
| `DIDO_LIBERO_DINO_CACHE`, `DIDO_ROBOTWIN_DINO_CACHE` | Packed normalized DINOv3 cache directories aligned to the respective CSV rows. |
| `DIDO_LIBERO_FT_CKPT`, `DIDO_ROBOTWIN_FT_CKPT` | Selected FT checkpoint files: DMD initialization and FT inference. |
| `DIDO_LIBERO_DMD_CKPT`, `DIDO_ROBOTWIN_DMD_CKPT` | Selected DMD checkpoint files for DMD inference. |
| `DIDO_OUTPUT_ROOT` | Your writable training output root; separate from external input assets. |
| `DIDO_LIBERO_DATA_ROOT`, `DIDO_ROBOTWIN_DATA_ROOT` | Source dataset directories for export, not necessarily the annotation parent used during training. |
| `DIDO_DINOV3_MODEL` | Local DINOv3 model directory for cache construction. |
| `DIDO_EVAL_PROMPTS` | Optional old prompt-list path; unused by the four formal CSV training flows. |

`DIDO_WAN_MODELS_ROOT/Wan2.2-TI2V-5B/` must contain the transformer `config.json`
and weights, `models_t5_umt5-xxl-enc-bf16.pth`, `google/umt5-xxl/` tokenizer files,
and `Wan2.2_VAE.pth`. The same explicit root is used by VAE, text encoder,
tokenizer and transformer wrappers. Retained Wan2.1 branches use their own
model subdirectory under this root when explicitly invoked.

Credentials are environment-only. Logging is disabled by default. To opt in,
use `--enable-wandb` and set `WANDB_API_KEY`; optional routing variables are
`WANDB_BASE_URL` (default official API), `WANDB_ENTITY`, and `WANDB_PROJECT`.
Credentials are excluded before logging configuration is resolved/serialized.
Never put keys in YAML, launcher code or command arguments.

## Four formal run-derived configurations

Each filename identifies the dataset and training stage. The training and
model fields come from the corresponding selected run. The training entry
uses the filename stem as its run name (for example, `libero_ft` in W&B).
The YAML `logdir` still selects the checkpoint and log directory under
`DIDO_OUTPUT_ROOT`. An explicit `--config` can point to your own YAML file.

| Dataset/stage | Config relative to `video/` | Saved batch_size | max_steps | Resolution | Denoising steps |
| --- | --- | --- | --- | --- | --- |
| LIBERO FT | `configs/robot_finetune/libero_ft.yaml` | 48 | 3000 | 224 x 448 | 1000, 750, 500, 250 |
| LIBERO DMD | `configs/libero_dmd.yaml` | 16 | 3000 | 224 x 448 | 1000 |
| RoboTwin FT | `configs/robot_finetune/robotwin_ft.yaml` | 48 | 8000 | 384 x 320 | 1000, 750, 500, 250 |
| RoboTwin DMD | `configs/robotwin_dmd.yaml` | 32 | 4000 | 384 x 320 | 1000 |

All four use 33 frames, 17 DINO tokens, 1024-dimensional DINO features and four
object tokens. Numeric values, numeric strings, booleans, loss weights and
schedule/model settings are preserved exactly. Path fields now use `DIDO_*`
references. Omitted fields are `_wandb`, `config_name`, `disable_wandb` and
the `wandb_*` credential/routing/run-directory metadata; logging is configured
at entrypoint time instead.

The preserved `batch_size` is passed directly to each process's DataLoader.
Do not divide it or rewrite it to fit the available hardware without treating
that as a new experiment. `--gpus`, node count and hardware capacity do not
automatically change it. The saved configs alone do not prove a historical
world size or reconstruct distributed batch semantics beyond the code.
The selected checkpoint's step may differ from the saved `max_steps` budget.

## Foreground FT and DMD

From any working directory, using the path to your checkout:

```bash
python /your/DIDO-WAM/video/run.py train --dataset libero --stage ft --check
python /your/DIDO-WAM/video/run.py train --dataset libero --stage ft --gpus 8
python /your/DIDO-WAM/video/run.py train --dataset libero --stage dmd --gpus 8
python /your/DIDO-WAM/video/run.py train --dataset robotwin --stage ft --gpus 8
python /your/DIDO-WAM/video/run.py train --dataset robotwin --stage dmd --gpus 8
```

These GPU counts are launch examples, not claims that the saved batch fits.
For multi-node use, specify `--nodes`, `--node-rank`, `--master-addr`,
`--master-port` on each node; `NNODES`, `NODE_RANK`, `MASTER_ADDR`, `MASTER_PORT`
and `GPUS` can provide defaults. The runner uses the active interpreter's
`torch.distributed.run`, without a private conda path or inherited node-rank
guess from a global process `RANK`. It remains attached to your terminal.

The four cached training recipes use `video/run.py` directly. When migrating a
launcher, pass its existing trailing arguments and use the same interpreter.

| Former training script | Arguments to `video/run.py` |
| --- | --- |
| `dmd_libero_all_2cam224_33f_objectgripper_v2_dinov3_cache.sh` | `train --dataset libero --stage dmd` |
| `turbo_robot_finetune_libero_all_2cam224_33f_objectgripper_v2_dinov3_cache.sh` | `train --dataset libero --stage ft` |
| `dmd_robotwin_384x320_33f_objectgripper_v2_dinov3_cache.sh` | `train --dataset robotwin --stage dmd` |
| `turbo_robot_finetune_robotwin_384x320_33f_objectgripper_v2_dinov3_cache.sh` | `train --dataset robotwin --stage ft` |

For an explicit config override, add `--config "$CONFIG_PATH"`. To select a
Python interpreter, invoke `"${PYTHON:-python}" /your/DIDO-WAM/video/run.py`.
The direct `train.py` and `train_robot_finetune.py` entries
also support `--check-assets`. To train directly, invoke them through
torchrun; plain Python without distributed variables fails clearly.
Explicit CLI data/cache/checkpoint/logdir overrides take precedence without
overwriting YAML values with `None`.

## Foreground inference

Single videos use the matching FT/DMD architecture and checkpoint:

```bash
python /your/DIDO-WAM/video/run.py infer --dataset libero --stage dmd \
  --image /your/input.png --prompt "pick up the object" \
  --output /your/results/video.mp4 --check
python /your/DIDO-WAM/video/run.py infer --dataset libero --stage dmd \
  --image /your/input.png --prompt "pick up the object" \
  --output /your/results/video.mp4
```

Use `--checkpoint` to override the dataset/stage checkpoint variable.
Inference selects only the model/inference fields from a training config:
it does not require training CSV, annotations, DINO targets or W&B credentials.
It still needs the base model assets and the selected generator checkpoint.
Strict architecture matching rejects missing as well as unexpected weights.
The denoising/model computation is unchanged.

`wan2.2_fewstep.py` retains the original direct API with `--checkpoint_folder`
and additionally accepts `--checkpoint_path`, plus `--check-assets`.
It derives frame count and geometry from a formal supplied config, or retains
the upstream defaults for `configs/inference/wan22.yaml`. Do not load a V2
checkpoint with the non-object-aware upstream architecture config.

The two retained V2 evaluation shell filenames generate checkpoint videos
from `DIDO_LIBERO_CSV`, in the foreground. Set the respective FT/DMD checkpoint,
and `OUTPUT_DIR` or `DIDO_OUTPUT_ROOT`. They no longer silently run a separate
blur experiment. Their shared Python tool accepts explicit `--config_path`,
`--csv_path`, `--checkpoint_dirs`, `--output_dir`, and `--check-assets`;
frames/geometry default to its supplied config. This tool expects checkpoint
directories containing `model.pt`; the single-video entry accepts any filename.
`GPUS` for this evaluation tool is a comma-separated device list, unlike the
training runner's process count.

## Foreground data and cache tools

```bash
python /your/DIDO-WAM/video/run.py data --dataset libero --action export \
  --output-dir /your/generated/libero --check
python /your/DIDO-WAM/video/run.py data --dataset libero --action export \
  --output-dir /your/generated/libero
python /your/DIDO-WAM/video/run.py data --dataset robotwin --action export \
  --output-dir /your/generated/robotwin

# Required for the formal recipes: convert only these newly generated CSVs.
export DIDO_LIBERO_CSV=/your/generated/libero/train.csv
export DIDO_ROBOTWIN_CSV=/your/generated/robotwin/train.csv
python /your/DIDO-WAM/video/scripts/robot/update_object_gripper_v2_prompt_template.py \
  --csv "$DIDO_LIBERO_CSV" --backup
python /your/DIDO-WAM/video/scripts/robot/update_object_gripper_v2_prompt_template.py \
  --csv "$DIDO_ROBOTWIN_CSV" --backup
python /your/DIDO-WAM/video/scripts/robot/update_object_gripper_v2_prompt_template.py \
  --csv "$DIDO_LIBERO_CSV" --check-only
python /your/DIDO-WAM/video/scripts/robot/update_object_gripper_v2_prompt_template.py \
  --csv "$DIDO_ROBOTWIN_CSV" --check-only

python /your/DIDO-WAM/video/run.py data --dataset libero --action cache \
  --output-dir /your/cache/libero
python /your/DIDO-WAM/video/run.py data --dataset robotwin --action cache \
  --output-dir /your/cache/robotwin --num-shards 4 --shard-index 0
# Run each remaining shard explicitly, then merge:
python /your/DIDO-WAM/video/run.py data --dataset robotwin --action cache \
  --output-dir /your/cache/robotwin --num-shards 4 --merge-only
```

To migrate a RoboTwin cache launcher that sets the output directory through
the environment, pass `--output-dir "${OUTPUT_DIR:-${DIDO_ROBOTWIN_DINO_CACHE:?Set OUTPUT_DIR or DIDO_ROBOTWIN_DINO_CACHE}}"`.
Use the same Python interpreter and append the existing shard or merge arguments.

The LIBERO exporter defaults to `--prompt-style raw`. Select `dido_template`
for the instruction prefix. Its historical alias `fastwam_template` produces
identical text. The exporter preserves an existing instruction prefix and
records the requested spelling in `summary.json`. RoboTwin copies the source
task text. Both datasets' formal recipes require the progress conversion shown
above. It produces this exact prefix followed by a
nonempty task instruction:

```text
A video recorded from a robot's point of view. Based on the first frame, infer the current task progress and complete the full instruction:
```

There is one space between the final colon and the task instruction.

The required conversion above preserves row identity/order and strips a known
old or existing progress prefix before applying the formal prefix. Run it only
on newly generated release data, never on the original research CSVs. The
read-only `--check-only` command rejects raw, older-template or empty prompts.
For an existing formal CSV, use `--check-only` without conversion.

Update the external CSV/cache variables to the generated outputs before
training, and rebuild any text embeddings if their prompt text changed.
The cache builders need GPU/CPU model execution when actually run;
`--check` does neither. DINOv3 cache construction uses `trust_remote_code=True`
for the explicit local model; review/provision that external model separately.
Shard merge requires existing shard outputs; its asset-only preflight is not
a content/completeness certification.

Direct data scripts retain their names and options and accept `--check-assets`.
Before heavy imports, they require explicit input flags or documented asset
variables, and require output directories for exports/cache generation.
Additional tool options pass after the runner's arguments. Cache merge and
prompt-template tools require explicit target inputs; they are not
automatically run by production training. The progress-prompt conversion and
validation above are mandatory for newly exported formal training CSVs.

CSV clip paths, ROI mask paths and old per-row cache paths now resolve relative
to the CSV's directory; absolute paths retain their meaning. Exporters that
emit absolute paths still need regenerated or intentionally remapped CSVs
when moving datasets. Sharded temporary CSVs retain original input paths by
normalizing them before relocation.

Packed DINO caches must preserve CSV row order and the annotation/camera
layout. Keep `metadata.json`, `index.jsonl` and the named tensor together.
Formal training preflight and the V2 dataset constructor stream the CSV and
index together before loading cache tensors. Each index row must have the
matching sequential `row_idx`, sample ID and, when present in the CSV,
`(dataset_name, episode_index, start_step)`. Reordered, truncated or extra
rows fail explicitly, including same-length reordered CSVs. These checks use
bounded memory and do not read tensor contents.

Both cache mergers validate normalization, readout layers, crop size/expansion,
layout, token format, hidden size, register-token count and dtype across inputs.
Output semantic metadata comes from those validated inputs, not merge flags.
Raw shards remain raw even when merged with default flags, and training rejects
raw caches; merging never normalizes their tensors. Historical LIBERO metadata
without `object_bbox_layout` means `libero_left_half`, the old builder's fixed
layout; RoboTwin metadata records `robotwin_top_384x320` explicitly.
Do not shuffle CSV rows after cache generation without remapping targets.
No dataset or checkpoint migration was performed during release preparation.

## CPU release checks

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  python -B -m unittest discover -s /your/DIDO-WAM/video/tests -v
```

Tests use temporary fake asset files inside the test directory, not real
weights or training data. They exercise missing-asset errors, config parsing,
credential exclusion, cwd independence, the lightweight import boundary,
ordered cache identity and incompatible merge schemas. Merger control-flow
tests use CPU tensor I/O doubles and check that values are copied unchanged.
They do not certify CUDA kernels, full trainer imports, model loading, video
codecs, convergence or multi-node execution. Consult the private verification
record for the exact commands and remaining environment failures.
