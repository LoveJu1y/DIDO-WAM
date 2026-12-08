# DIDO policy training and evaluation

This directory preserves the `src/dido`, `configs`, `scripts`, and
`experiments` layout. The release recipes are derived from the recorded LIBERO
and RoboTwin policy training runs. Final checkpoint selection and benchmark
claims are separate from these recipes.

Use an existing compatible policy Python environment. Run commands from this
directory unless a section specifies the repository root. They run in the foreground and do not invoke the historical
cluster wrappers.

P1 checked an editable installation with preprovisioned packages and strict
restoration of both candidate checkpoints. On fixed real inputs, the source
and release policies produced identical actions and denormalized actions on
H100. For each formal training recipe, the first optimizer update was also
compared on H100, including losses, gradients, Adam state and reloaded weights.
Bounded simulator checks covered standard LIBERO, a perturbed LIBERO Plus
task, and one clean and one randomized RoboTwin episode.

## Environment and installation boundary

```bash
cd /path/to/DIDO-WAM/policy
export POLICY_ROOT="$PWD"
export PYTHONPATH="$POLICY_ROOT/src:$POLICY_ROOT:$POLICY_ROOT/experiments/libero"
export DIFFSYNTH_SKIP_DOWNLOAD=true
```

Select the intended Python executable in the shell before running commands.
The repository can be used through `PYTHONPATH` without installing anything.
An editable installation with `python -m pip install --no-deps -e .` is an
alternative in a dedicated, already provisioned environment. `pyproject.toml`
retains the inherited dependency baseline; it has not been validated by a clean
installation. Do not upgrade a shared environment to match it. Configs and
simulator adapters remain repository files, so a wheel alone is not a complete
evaluation distribution.

Run `python -c 'import dido; print(dido.__file__)'` to check that the active Python loads `src/dido` from this checkout. The formal configs instantiate `dido.runtime.create_dido`, which returns `dido.models.wan22.dido.DIDO`.
LIBERO/Plus and RoboTwin have separate simulator dependencies. Importing
standard LIBERO does not prove that the Plus task suite is installed.

## Explicit external assets

Set these variables to your own existing files/directories:

| Variable | Meaning |
| --- | --- |
| `POLICY_ASSETS_ROOT` | Local base model store with the model-id layout below |
| `POLICY_STATS` | Explicit normalization JSON for the selected run/candidate |
| `POLICY_DATA_ROOT` | LIBERO parent containing the four `*_no_noops_lerobot` datasets; for RoboTwin, the LeRobot dataset root itself |
| `POLICY_ANNOTATION_ROOT` | Root containing dataset subdirectories with dense object/gripper annotations |
| `POLICY_TEXT_CACHE` | Required for training and standard LIBERO evaluation. Use `dido_progress_instruction` embeddings with context length 128. |
| `POLICY_DINO_ROOT` | Local online DINOv3 teacher directory, training only |
| `POLICY_VIDEO_INIT` | DMD video initialization checkpoint, training only |
| `POLICY_ACTION_INIT` | Preprocessed ActionDiT initialization checkpoint, training only |
| `POLICY_OUTPUT_DIR` | Optional run/evaluation output directory |

Required base-model layout with `redirect_common_files=true`:

```text
$POLICY_ASSETS_ROOT/
  DiffSynth-Studio/Wan-Series-Converted-Safetensors/
    Wan2.2_VAE.safetensors
    models_t5_umt5-xxl-enc-bf16.safetensors
  Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/
    ... tokenizer files ...
```

Standard LIBERO reads the cached embedding for each formatted task prompt.
Both policy training recipes and all three release evaluations use
`dido_progress_instruction`. For other runs, `dido_template` wraps the task in
the robot-view instruction template and `turbo_instruction` uses the stripped
task text directly. Historical style aliases produce the same prompt bytes and
cache filenames as their canonical names. Point `POLICY_TEXT_CACHE` at the
existing directory when using an older cache.
LIBERO Plus encodes variant prompts online and needs the T5 encoder and tokenizer.
Text cache generation also needs these files. Downloading
assets is a separate setup step; the release paths set local-only loading.
Missing assets or an explicit statistics path that does not exist fail rather
than falling back to a nearby experiment.

Data must already be in the expected LeRobot format. The policy loader consumes
`episode_sam3_bboxes_from_dino_final.jsonl` and
`episode_gripper_state_bboxes_final.jsonl` under each dataset's annotations
directory. This release boundary does not provide the raw-data annotation
pipeline or claim that the full public data acquisition chain is complete.

Policy task text follows each parquet row's task index and the task metadata.
The video export may instead use annotation `task_language`. Existing
RoboTwin samples can therefore have different captions across the two stages,
even for the same episode/window. Source/release data checks preserve each
stage's original inputs; they do not establish cross-stage caption equality.
Do not rewrite captions or regenerate text caches merely to remove that
difference during source relocation.

## Training and text cache

`train_policy_libero.yaml` and `train_policy_robotwin.yaml` preserve the saved
model, processor, normalization method, loss weights, optimizer and scheduler
settings. Both use batch size 12 per device and progress prompts. LIBERO uses
20 epochs; RoboTwin uses a 100,000-step scheduler horizon with saves from 68,000.
Selecting an 85,000-step candidate must not shorten that horizon. Training uses
video/action/object/gripper/DINO/GIoU weights 0.5/1/0.03/0.03/0.02/1 and online
DINO supervision. Inference denoising steps are not training duration.

Inspect a fully resolved configuration without constructing a model:

```bash
python scripts/train.py --config-name train_policy_libero --cfg job --resolve
python scripts/train.py --config-name train_policy_robotwin --cfg job --resolve
```

To replay a saved `config.yaml`, select its directory and give the replay its own
output directory. The training entry translates known historical model, dataset
and prompt names in memory. It rejects an `output_dir/config.yaml` that refers
to the selected input file, including through a symbolic link or hard link.

```bash
python scripts/train.py --config-path /absolute/path/to/saved-run --config-name config \
  output_dir=/absolute/path/to/new-run hydra.run.dir=/absolute/path/to/new-run/hydra
```

Generate text embeddings, after setting dataset/cache/base-asset variables:

```bash
python scripts/precompute_text_embeds.py --config-name train_policy_libero +overwrite=false
python scripts/precompute_text_embeds.py --config-name train_policy_robotwin +overwrite=false
```

For the former LIBERO multi-process cache launcher, set `GPUS` to the local
worker count and run the same recipe through torchrun:

```bash
python -m torch.distributed.run --standalone --nproc_per_node="$GPUS" \
  scripts/precompute_text_embeds.py --config-name train_policy_libero +overwrite=false
```

The encoder reads `meta/tasks.jsonl` from the selected dataset roots. For
standard LIBERO, use all four dataset roots so the cache covers all task prompts.
To generate a separate Plus cache for other experiments, run
`scripts/export_liberoplus_prompt_manifest.py /your/plus-prompt-dataset/meta/tasks.jsonl`
in the Plus environment, then point the cache command's `data.train.dataset_dirs`
at that prompt dataset and select a separate cache directory.

Training initialization is a separate, resource-consuming preparation step:

```bash
DIFFSYNTH_MODEL_BASE_PATH="${POLICY_ASSETS_ROOT:?Set POLICY_ASSETS_ROOT}" \
DIFFSYNTH_SKIP_DOWNLOAD=true \
python scripts/preprocess_action_dit_backbone.py \
  --model-config configs/model/dido.yaml --output /your/action-init.pt
```

This entrypoint reads `DIFFSYNTH_MODEL_BASE_PATH`; passing it explicitly bridges
the documented asset root for this process. It also requires the full Wan
video backbone under
`$POLICY_ASSETS_ROOT/Wan-AI/Wan2.2-TI2V-5B/diffusion_pytorch_model*.safetensors`,
in addition to the VAE/T5/tokenizer components listed above. The smaller
component layout sufficient for complete-policy inference cannot initialize
an ActionDiT backbone. Complete-policy evaluation does not need to execute
this command or load the resulting initialization file.

Foreground distributed training uses the selected ZeRO-1 files. On each node,
set `NNODES`, `WORLD_SIZE`, `NODE_RANK`, `MASTER_ADDR`, and `MASTER_PORT` explicitly:

```bash
python -m accelerate.commands.launch \
  --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
  --num_machines "$NNODES" --num_processes "$WORLD_SIZE" \
  --machine_rank "$NODE_RANK" --main_process_ip "$MASTER_ADDR" \
  --main_process_port "$MASTER_PORT" \
  --deepspeed_multinode_launcher standard \
  scripts/train.py --config-name train_policy_libero
```

Use `train_policy_robotwin` for RoboTwin. The recorded topology is 32 processes
across four nodes, batch 12 per process. Changing topology changes effective
batch size and, for epoch-based LIBERO training, the derived optimizer-step
count. Plain `torchrun` is not a substitute for configuring the DeepSpeed
plugin. These commands are instructions, not evidence of a GPU run.

The two historical `train_*_action_only_dmd_objectaware_v2.sh` launchers
mapped experiment variables onto `task=` overrides. For release training,
select the matching `train_policy_libero` or `train_policy_robotwin` recipe
in the command above. Pass additional Hydra overrides to `scripts/train.py`
and use the same `POLICY_OUTPUT_DIR` on every node. For a historical RoboTwin
cache with a known file-count threshold, its optional preflight was:

```bash
test "$(find "${POLICY_TEXT_CACHE:?}" -maxdepth 1 -type f -name '*.t5_len128.wan22ti2v5b.pt' | wc -l)" \
  -ge "${TEXT_CACHE_MIN_FILES:-921032}"
```

## Run one LIBERO episode

Activate the [policy environment](#environment-and-installation-boundary) with [standard LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), CUDA-enabled PyTorch and working offscreen rendering. Set absolute paths to the [base model assets](#explicit-external-assets), complete policy checkpoint, its normalization statistics and the progress-prompt cache.

```bash
export POLICY_ASSETS_ROOT=/path/to/base-model-store
export POLICY_CHECKPOINT=/path/to/libero-policy.pt
export POLICY_STATS=/path/to/matching/dataset_stats.json
export POLICY_CANDIDATE=local-libero
export POLICY_TEXT_CACHE=/path/to/libero-progress-prompt-cache
export LIBERO_CONFIG_PATH=/path/to/libero-config-directory
```

From the repository root, run `bash scripts/eval_libero.sh`. The result JSON is written under `policy/evaluate_results/policy_libero/libero_spatial/` by default. Pass Hydra overrides to select another task or trial count, for example `bash scripts/eval_libero.sh EVALUATION.task_id=1 EVALUATION.num_trials=50`.

## Strict candidate evaluation: one video step, two action steps

There is no automatically selected release checkpoint. Set all three explicitly:

```bash
export POLICY_CANDIDATE="your-candidate-label"
export POLICY_CHECKPOINT="/your/candidate-policy.pt"
export POLICY_STATS="/your/candidate-dataset_stats.json"
```

`eval_policy_libero`, `eval_policy_libero_plus`, and `eval_policy_robotwin`
require `mot` and `proprio_encoder` with complete matching keys/shapes. Both
state dictionaries are checked before either is applied, then loaded strictly.
Legacy `dit`-only checkpoints and missing proprio are rejected. Independent
video/ActionDiT initialization paths are null and their loading is skipped;
the trained weights come from the complete policy. Legacy training and legacy
evaluation paths retain their original checkpoint semantics.

Every request on the release path asserts one positive-timestep video forward,
one video-cache prefill, exactly two action forwards and reuse of that same
final video-denoising K/V cache. The guard checks actual calls and does not
introduce another model forward. In one cached standard LIBERO episode on CPU
with OSMesa, the release single-task evaluator matched the original worker and
action server exactly on all eight predicted action chunks and all 72 applied
policy actions.
Do not set `EVALUATION.video_num_inference_steps`; the formal DIDO route
uses `model.loss.video_condition_num_inference_steps=1`.

LIBERO and Plus retain replan 10, action horizon 32 and the progress prompt.
RoboTwin retains replan 24. The two-step denoising setting is independent of
the number of actions executed per replan.

For a standard LIBERO task, use the standard simulator installation and set
`LIBERO_CONFIG_PATH` to its configuration. Point `POLICY_TEXT_CACHE` at the
existing progress-prompt cache. For server/worker evaluation, set it in both
environments.

```bash
export POLICY_TEXT_CACHE="/your/libero-progress-text-cache"
python experiments/libero/eval_libero_single.py \
  --config-name eval_policy_libero \
  EVALUATION.task_suite_name=libero_spatial EVALUATION.task_id=0
```

For Plus, use its environment, set `LIBERO_CONFIG_PATH` to that installation's
existing configuration, and use `--config-name eval_policy_libero_plus`.
Plus uses online encoding even when `POLICY_TEXT_CACHE` is set.
Plus defaults to one trial per variant; standard LIBERO defaults to 50 trials.
The task manifests and full coverage must be verified separately.

Rendering must be checked in the selected simulator environment. The paired
standard LIBERO check used a CPU policy and CPU offscreen rendering with
`MUJOCO_GL=osmesa` and `PYOPENGL_PLATFORM=osmesa`. This requires a usable
OSMesa library. An inherited `MUJOCO_EGL_DEVICE_ID` must not conflict with the
selected devices. OSMesa is a LIBERO rendering option, not a replacement for
RoboTwin's Vulkan renderer.

Use `DIDO_` for the server, worker and dataset switches that previously used
`FASTWAM_`. Existing runs can use the historical prefix. When both names are
set, the `DIDO_` value takes precedence, including an explicitly empty value.
Asset paths use the `POLICY_` variables listed above.

Shared LIBERO/Plus model server and worker, in two foreground terminals with
the same candidate/config/environment:

```bash
export DIDO_ACTION_SERVER_HOST=127.0.0.1
export DIDO_ACTION_SERVER_PORT=19100
python experiments/libero/eval_libero_action_server.py --config-name eval_policy_libero_plus
```

```bash
export DIDO_ACTION_SERVER_HOST=127.0.0.1
export DIDO_ACTION_SERVER_PORT=19100
export DIDO_WORKER_TASK_FILE="/your/libero-task-shard.txt"
python experiments/libero/eval_libero_action_worker.py --config-name eval_policy_libero_plus
```

Task manifests use the existing evaluator format. The manager can generate them
with `MULTIRUN.create_only=true`; other manager modes still invoke the retained
legacy shell. The model server currently imports LIBERO helpers, so it also
needs a compatible LIBERO installation. Bind the pickle RPC transport only to
trusted local workers.

RoboTwin model server, in the policy environment:

```bash
export ROBOTWIN_ROOT="/your/external/RoboTwin"
export DIDO_ACTION_SERVER_HOST=127.0.0.1
export DIDO_ACTION_SERVER_PORT=19200
python experiments/robotwin/eval_robotwin_action_server.py --config-name eval_policy_robotwin
```

RoboTwin worker, in the simulator environment:

```bash
export ROBOTWIN_ROOT="/your/external/RoboTwin"
export DIDO_ACTION_SERVER_HOST=127.0.0.1
export DIDO_ACTION_SERVER_PORT=19200
export DIDO_WORKER_TASK_FILE="/your/robotwin-task-phase-shard.txt"
export DIDO_ROBOTWIN_CKPT="$POLICY_CHECKPOINT"
export DIDO_ROBOTWIN_OUTPUT_DIR="/your/robotwin-results"
export DIDO_ROBOTWIN_EVAL_NUM_EPISODES=50
export DIDO_ROBOTWIN_REPLAN_STEPS=24
python experiments/robotwin/eval_robotwin_action_worker.py
```

The worker loads `dido_remote_policy` using the release adapter's absolute config path and adds its
module location to the child Python path. It does not create symlinks or copy
assets into RoboTwin. External RoboTwin must support the existing
`script/eval_policy.py --config ... --overrides ...` interface, episode-count
and output overrides, `should_request_observation`, and the expected
observation/action schema. P1 exercised this interface on `shake_bottle`
with the prepared simulator, a CPU policy server and GPU rendering. Both the
clean and randomized episodes reached success. The local evaluator links `policy/dido_policy` in the simulator to the release
adapter. The historical RoboTwin shell uses `DIDO_PYTHON` for the model
environment and `ROBOTWIN_PYTHON` for the worker.

Summarize with:

```bash
python experiments/libero/summarize_results.py --output_dir /your/libero-results
python experiments/robotwin/summarize_server_worker_results.py \
  --output_dir /your/robotwin-results \
  --task_file "$ROBOTWIN_ROOT/task_config/_eval_step_limit.yml"
```

For a benchmark score, check the task manifest against the completed results.
LIBERO counts trials from every matching result file, including duplicate
files for the same task. Use one accepted result per task when aggregating.
RoboTwin averages each phase over tasks with a result. Compare `num_clean_done`
and `num_random_done` with `num_tasks` before reporting either phase.

## CPU boundary checks

```bash
CUDA_VISIBLE_DEVICES="" python scripts/verify_policy_release_cpu.py
```

These tests use tiny synthetic modules/checkpoints under temporary directories
inside this policy directory. They verify strict restore, rejection before
mutation, the opt-in boundary, and actual-call counting/cache identity. They
do not validate the full pretrained checkpoint, simulator, real model forward,
training, or benchmark scores.
