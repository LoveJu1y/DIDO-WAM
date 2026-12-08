<h1 align="center">DIDO</h1>

<p align="center">
  <strong>Distilling Interaction-Centric Dynamics into One-Step Denoising for World Action Models</strong>
</p>

<p align="center">
  <a href="https://scholar.google.com/citations?hl=vi&amp;user=Th6JWCEAAAAJ">Jing Lyu<sup>*</sup></a>,
  <a href="https://baishuanghao.github.io/">Shuanghao Bai<sup>*</sup></a>,
  Runze Xiao,
  Zhenyu Liao,
  Wenxing Tan,
  Zihan Tang,
  Ruochuan Shi,
  Cheng Peng,
  Yuheng Ji,
  Yihao Wang,
  <a href="https://gr.xjtu.edu.cn/web/chenbd/home">Badong Chen</a>,
  <a href="https://scholar.google.com/citations?hl=zh-CN&amp;user=2xR6P5AAAAAJ">Pengwei Wang</a>,
  <a href="https://www.wangzhongyuan.com/">Zhongyuan Wang<sup>&dagger;</sup></a>,
  <a href="https://people.ucas.ac.cn/~zhaoxiaoguang?language=en">Xiaoguang Zhao<sup>&dagger;</sup></a>
</p>

<p align="center">
  <sub><sup>*</sup> Equal contribution. &nbsp;&nbsp; <sup>&dagger;</sup> Corresponding authors.</sub>
</p>

<p align="center">
  <a href="https://loveju1y.github.io/DIDO/">
    <img src="https://img.shields.io/badge/Homepage-DIDO-2d6cdf?style=for-the-badge" alt="Project homepage">
  </a>
  <a href="https://arxiv.org/pdf/2609.15570">
    <img src="https://img.shields.io/badge/arXiv-2609.15570-b31b1b?style=for-the-badge" alt="arXiv paper">
  </a>
  <a href="https://github.com/LoveJu1y/DIDO-WAM">
    <img src="https://img.shields.io/badge/GitHub-DIDO--WAM-181717?style=for-the-badge&amp;logo=github" alt="GitHub repository">
  </a>
</p>

[![DIDO paper overview: how gripper and object motion emerges during denoising, and how distilling it changes the speed and accuracy of the policy.](assets/dido-overview.webp)](https://loveju1y.github.io/DIDO/figures/insight.pdf)

The background of a robot scene forms early in video denoising. The motion that matters for control &mdash; where the gripper goes and how the object responds &mdash; emerges later. Rather than stop the video model after its first step, **DIDO distills the teacher's final prediction into that step**. The action policy reads the predicted future directly from the video features: **one video step, two action steps**, no decoding and re-encoding of future frames.

[Results](#results) &middot; [Method](#method) &middot; [Quick start](#quick-start-check-the-policy-on-cpu) &middot; [Policy evaluation](#evaluate-a-policy-on-libero) &middot; [Video inference](#generate-a-video) &middot; [Training](#training)

## Results

Average success rates and end-to-end latency per action chunk, as reported in the [DIDO paper](https://arxiv.org/abs/2609.15570). These are benchmark results, not outputs of the quick start.

| Method | LIBERO | LIBERO-Plus | RoboTwin | Latency per chunk |
| --- | ---: | ---: | ---: | ---: |
| Fast-WAM-IDM (baseline) | 98.0% | 69.2% | 91.3% | 871 ms |
| **DIDO** | **99.0%** | **76.3%** | **91.9%** | **108 ms** |

The largest gain is on **LIBERO-Plus: +7.1 percentage points**, with **87.6% lower latency** than the baseline. Simply truncating denoising to one step runs at nearly the same speed (110 ms) but reaches only 66.8% on LIBERO-Plus. See the [per-suite results and ablations](https://loveju1y.github.io/DIDO/#results) or [watch real-robot rollouts](https://loveju1y.github.io/DIDO/#real-world).

## Method

[![DIDO architecture showing the one-step video world model, its gripper and object supervision, and the action expert.](assets/dido-architecture.webp)](https://loveju1y.github.io/DIDO/figures/model.pdf)

1. **Distill the video model** ([`video/`](video/README.md)). Fine-tune a four-step teacher on robot clips, then train a one-step generator by distribution matching. Gripper and object trajectories supervise where the motion happens; DINOv3 features help preserve object detail.
2. **Learn the policy** ([`policy/`](policy/README.md)). Initialize from the distilled generator and train the video model and action expert together. At inference, both action denoising steps reuse the features from the same video step. **To evaluate a complete policy checkpoint, skip video training.**

**Release status:** This is a code release for LIBERO and RoboTwin. DIDO checkpoints and dataset annotations are not yet available for download; Hugging Face links will be added here when released. Base models, datasets, simulator installations, and prompt caches are not bundled. You can run the quick start without any of these assets.

## Quick start: check the policy on CPU

This checks checkpoint loading and the one-video/two-action inference schedule using a tiny test model. It does not download weights or measure benchmark performance. On Linux with Python 3.10 and Git:

```bash
git clone --branch codex/release-preparation https://github.com/LoveJu1y/DIDO-WAM.git
cd DIDO-WAM
export DIDO_ROOT="$PWD"
python3.10 -m venv "$HOME/.venvs/dido-check"
source "$HOME/.venvs/dido-check/bin/activate"
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
python -m pip install omegaconf==2.3.0

cd "$DIDO_ROOT/policy"
export PYTHONPATH="$PWD/src:$PWD:$PWD/experiments/libero"
CUDA_VISIBLE_DEVICES="" python scripts/verify_policy_release_cpu.py
```

Expected: `Ran 6 tests` followed by `OK`. To explore the video commands, run `python "$DIDO_ROOT/video/run.py" --help`.

## Evaluate a policy on LIBERO

Use a **separate GPU environment**, not the CPU-only quick start. You need Python 3.10, CUDA-enabled PyTorch, the [policy runtime dependencies](policy/pyproject.toml), and the [standard LIBERO simulator](https://github.com/Lifelong-Robot-Learning/LIBERO) with working offscreen rendering. The full policy and video dependency lists are not tested clean-install locks. See the [policy setup notes](policy/README.md#environment-and-installation-boundary) for running from source.

Activate the policy environment, then replace the example paths below. Use a **complete LIBERO policy checkpoint** with its matching action normalization statistics, not a video-only checkpoint. Standard LIBERO reads cached task prompts; the [asset guide](policy/README.md#explicit-external-assets) shows the base-model directory layout and cache format.

```bash
cd "$DIDO_ROOT/policy"
export PYTHONPATH="$PWD/src:$PWD:$PWD/experiments/libero"
export DIFFSYNTH_SKIP_DOWNLOAD=true
export POLICY_ASSETS_ROOT=/path/to/base-model-store
export POLICY_CHECKPOINT=/path/to/libero-policy.pt
export POLICY_STATS=/path/to/matching/dataset_stats.json
export POLICY_TEXT_CACHE=/path/to/libero-progress-prompt-cache
export POLICY_DATA_ROOT=/path/to/lerobot-data
export POLICY_CANDIDATE=local-libero  # label for this checkpoint
export LIBERO_CONFIG_PATH=/path/to/libero-config-directory

python experiments/libero/eval_libero_single.py --config-name eval_policy_libero \
  EVALUATION.task_suite_name=libero_spatial EVALUATION.task_id=0 EVALUATION.num_trials=1
```

This runs **one episode**, not the full benchmark. By default the evaluator writes the task result under `evaluate_results/policy_libero/libero_spatial/`. Remove `EVALUATION.num_trials=1` to use the standard 50 trials for this task. For LIBERO Plus or RoboTwin, follow the [benchmark-specific instructions](policy/README.md#strict-candidate-evaluation-one-video-step-two-action-steps); they use different simulator setups.

## Generate a video

To inspect the distilled generator without a simulator, activate the [video environment](video/RELEASE_USAGE.md#installation-and-verification-boundary). Supply the Wan base model, a matching **video** checkpoint, a first frame and an instruction. This path does not require a training CSV, annotations or a policy checkpoint.

```bash
cd "$DIDO_ROOT/video"
export DIDO_WAN_MODELS_ROOT=/path/to/parent-of-Wan2.2-TI2V-5B
export DIDO_LIBERO_DMD_CKPT=/path/to/libero-dmd-generator.pt
python run.py infer --dataset libero --stage dmd \
  --image /path/to/first-frame.png --prompt "pick up the bowl" --output clip.mp4
```

## Training

**Video fine-tuning and distillation.** Set the [dataset, annotation, cache and model paths](video/RELEASE_USAGE.md#external-assets) for your dataset. Run FT first; before DMD, point `DIDO_LIBERO_FT_CKPT` at the resulting teacher checkpoint. `--check` validates inputs without allocating a GPU. The launch commands illustrate an eight-GPU setup; choose a topology that fits the recipe's per-device batch size.

```bash
cd "$DIDO_ROOT/video"
python run.py train --dataset libero --stage ft --check
python run.py train --dataset libero --stage ft --gpus 8
export DIDO_LIBERO_FT_CKPT=/path/to/selected-ft-checkpoint.pt
python run.py train --dataset libero --stage dmd --check
python run.py train --dataset libero --stage dmd --gpus 8
```

**Policy training.** Activate the policy environment and set the [training asset paths](policy/README.md#explicit-external-assets), including `POLICY_VIDEO_INIT` for the distilled generator and `POLICY_ACTION_INIT` for the action backbone. Inspect the recipe before launching. On each node, set `NNODES`, `WORLD_SIZE` (total processes), `NODE_RANK`, `MASTER_ADDR` and `MASTER_PORT` for your cluster.

```bash
cd "$DIDO_ROOT/policy"
export PYTHONPATH="$PWD/src:$PWD:$PWD/experiments/libero"
export DIFFSYNTH_SKIP_DOWNLOAD=true
python scripts/train.py --config-name train_policy_libero --cfg job --resolve
python -m accelerate.commands.launch \
  --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
  --num_machines "$NNODES" --num_processes "$WORLD_SIZE" --machine_rank "$NODE_RANK" \
  --main_process_ip "$MASTER_ADDR" --main_process_port "$MASTER_PORT" \
  --deepspeed_multinode_launcher standard scripts/train.py --config-name train_policy_libero
```

For RoboTwin, use `--dataset robotwin` for video and `--config-name train_policy_robotwin` for policy, with the corresponding assets. See the [video recipes](video/RELEASE_USAGE.md#four-formal-run-derived-configurations) and [policy training guide](policy/README.md#training-and-text-cache) for data preparation and the recorded training topology.

## License

The policy source is licensed under [MIT](policy/LICENSE). The video stage retains its upstream [CC BY-NC-SA 4.0 license](video/LICENSE.md). See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution.

## Citation

```bibtex
@misc{lyu2026didodistillinginteractioncentricdynamics,
      title={DIDO: Distilling Interaction-Centric Dynamics into One-Step Denoising for World Action Models},
      author={Jing Lyu and Shuanghao Bai and Runze Xiao and Zhenyu Liao and Wenxing Tan and Zihan Tang and Ruochuan Shi and Cheng Peng and Yuheng Ji and Yihao Wang and Badong Chen and Pengwei Wang and Zhongyuan Wang and Xiaoguang Zhao},
      year={2026},
      eprint={2609.15570},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2609.15570},
}
```
