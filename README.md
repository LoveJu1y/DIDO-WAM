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
    <img src="https://img.shields.io/badge/Project-Homepage-2d6cdf?style=for-the-badge" alt="Project homepage">
  </a>
  <a href="https://arxiv.org/pdf/2609.15570">
    <img src="https://img.shields.io/badge/arXiv-2609.15570-b31b1b?style=for-the-badge&amp;logo=arxiv&amp;logoColor=white" alt="arXiv paper">
  </a>
  <a href="https://github.com/LoveJu1y/DIDO-WAM">
    <img src="https://img.shields.io/badge/GitHub-DIDO--WAM-181717?style=for-the-badge&amp;logo=github" alt="GitHub repository">
  </a>
  <a href="https://huggingface.co/datasets/lovejuly/DIDO-Annotations">
    <img src="https://img.shields.io/badge/HuggingFace-Annotations-ffd21e?style=for-the-badge&amp;logo=huggingface&amp;logoColor=black" alt="Hugging Face annotations">
  </a>
</p>

<p align="center">
  <a href="#releases">Releases</a> &middot;
  <a href="#results">Results</a> &middot;
  <a href="#method">Method</a> &middot;
  <a href="#quick-start">Quick Start</a> &middot;
  <a href="#evaluation">Evaluation</a> &middot;
  <a href="#training">Training</a> &middot;
  <a href="#citation">Citation</a>
</p>

---

<p align="center">
  <a href="https://loveju1y.github.io/DIDO/figures/insight.pdf">
    <img src="assets/dido-overview.webp" width="96%" alt="DIDO overview: how gripper and object motion emerges during video denoising, and how distilling it improves policy speed and accuracy.">
  </a>
  <br>
  <sub><em>Overview of DIDO: interaction-centric gripper and object dynamics emerge in later denoising steps; distilling them into one step delivers both higher accuracy and real-time control.</em></sub>
</p>

DIDO distills gripper-object dynamics from a multi-step video world model into a single denoising step, enabling the robot policy to predict an action chunk in **108 ms** without decoding and re-encoding future frames.

## Releases

| Component | Coverage | Status |
| --- | --- | --- |
| **Video Distillation Code** | FT (4-step) & DMD (1-step) for LIBERO & RoboTwin | Available ([`video/`](video/README.md)) |
| **Policy Code** | Training & evaluation for LIBERO, LIBERO-Plus & RoboTwin | Available ([`policy/`](policy/README.md)) |
| **Object & Gripper Annotations** | LIBERO (4 suites) & RoboTwin (29,212 episodes) | [Hugging Face](https://huggingface.co/datasets/lovejuly/DIDO-Annotations) |
| **Model Checkpoints** | Distilled video models & policy weights | Coming soon |

## Results

Average success rates and end-to-end latency per action chunk from the [DIDO paper](https://arxiv.org/abs/2609.15570):

| Method | LIBERO | LIBERO-Plus | RoboTwin | Latency / chunk | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fast-WAM-IDM (baseline) | 98.0% | 69.2% | 91.3% | 871 ms | 1.0x |
| **DIDO (Ours)** | **99.0%** | **76.3%** | **91.9%** | **108 ms** | **8.1x** |

On **LIBERO-Plus**, DIDO improves success rate by **+7.1%** while reducing latency by **87.6%** (1-step truncation runs at 110 ms but drops to 66.8%). See [per-suite results and ablations](https://loveju1y.github.io/DIDO/#results) and [real-robot rollouts](https://loveju1y.github.io/DIDO/#real-world).

## Method

<p align="center">
  <a href="https://loveju1y.github.io/DIDO/figures/model.pdf">
    <img src="assets/dido-architecture.webp" width="96%" alt="DIDO architecture showing the one-step video world model, gripper/object supervision, and action expert.">
  </a>
  <br>
  <sub><em>DIDO two-stage framework: (1) interaction-centric one-step video world model distillation, and (2) joint video-action policy learning.</em></sub>
</p>

1. **Stage 1: Video World Model Distillation ([`video/`](video/README.md))**: Fine-tune a 4-step teacher on robot clips, then distill it into a 1-step generator via distribution matching with gripper/object trajectory and DINOv3 supervision.
2. **Stage 2: Action Policy Learning ([`policy/`](policy/README.md))**: Initialize from the distilled generator and jointly train the video backbone and action expert. *(To evaluate a released policy checkpoint, skip Stage 1.)*

## Repository Structure

```text
DIDO-WAM/
├── video/          # Stage 1: 4-step FT & 1-step DMD video distillation (Wan2.2-TI2V-5B)
├── policy/         # Stage 2: Policy training, configs & LIBERO / LIBERO-Plus / RoboTwin evaluators
├── scripts/        # Root entry scripts for CPU quick start and benchmark evaluation
└── assets/         # Paper figures used in documentation
```

## Quick Start

Clone the repository and run the CPU sanity check (Linux, Python 3.10; no GPU or weights required). Expect `Ran 6 tests ... OK`:

```bash
git clone https://github.com/LoveJu1y/DIDO-WAM.git
cd DIDO-WAM
bash scripts/quickstart.sh
```

> [!NOTE]
> `policy/` and `video/` use separate Python 3.10 GPU environments and require external base assets (Wan2.2 VAE/T5/backbone and simulators). See [policy environment setup](policy/README.md#environment-and-installation-boundary) and [video environment setup](video/RELEASE_USAGE.md#external-assets).

## Evaluation

All evaluation scripts run from the repository root using the formal DIDO release configs (`eval_policy_libero`, `eval_policy_libero_plus`, `eval_policy_robotwin`).

### 1. LIBERO

```bash
# Quick sanity check (1 episode on libero_spatial task 0)
bash scripts/eval_libero.sh

# Full LIBERO benchmark (all 4 suites, 10 tasks x 50 trials each)
bash scripts/eval_libero_full.sh

# Or evaluate specific suites
SUITES="libero_spatial libero_object" bash scripts/eval_libero_full.sh
```

### 2. LIBERO-Plus

```bash
# Single task / suite override (uses online text encoding; 1 trial per variant by default)
bash scripts/eval_libero_plus.sh EVALUATION.task_suite_name=libero_spatial EVALUATION.task_id=0

# Multi-process server / worker evaluation (two terminals in the LIBERO-Plus environment)
bash scripts/eval_libero_plus.sh --server
bash scripts/eval_libero_plus.sh --worker
bash scripts/eval_libero_plus.sh --summarize
```

### 3. RoboTwin

Run the model server in the **policy** environment and the worker in the **RoboTwin simulator** environment:

```bash
# Terminal 1 (policy environment)
bash scripts/eval_robotwin.sh --server

# Terminal 2 (RoboTwin simulator environment)
bash scripts/eval_robotwin.sh --worker

# Summarize clean & randomized results
bash scripts/eval_robotwin.sh --summarize
```

<details>
<summary><strong>Required environment variables &amp; simulator setup</strong></summary>

Set these variables before running evaluation (see [`policy/README.md`](policy/README.md#strict-candidate-evaluation-one-video-step-two-action-steps) for full details):

```bash
# Common policy assets
export POLICY_ASSETS_ROOT=/path/to/base-model-store
export POLICY_CANDIDATE=local-dido
export POLICY_CHECKPOINT=/path/to/policy.pt
export POLICY_STATS=/path/to/dataset_stats.json

# Standard LIBERO (requires precomputed progress-prompt cache)
export POLICY_TEXT_CACHE=/path/to/libero-progress-prompt-cache
export LIBERO_CONFIG_PATH=/path/to/libero-config-dir

# LIBERO-Plus (online text encoding; set LIBERO_CONFIG_PATH to the Plus installation)
export DIDO_ACTION_SERVER_HOST=127.0.0.1
export DIDO_ACTION_SERVER_PORT=19100
export DIDO_WORKER_TASK_FILE=/path/to/libero-task-shard.txt   # for --worker mode

# RoboTwin (server + worker)
export ROBOTWIN_ROOT=/path/to/RoboTwin
export DIDO_ACTION_SERVER_HOST=127.0.0.1
export DIDO_ACTION_SERVER_PORT=19200
export DIDO_WORKER_TASK_FILE=/path/to/robotwin-task-phase-shard.txt
export DIDO_ROBOTWIN_CKPT="$POLICY_CHECKPOINT"
export DIDO_ROBOTWIN_OUTPUT_DIR=/path/to/robotwin-results
export DIDO_ROBOTWIN_EVAL_NUM_EPISODES=50
export DIDO_ROBOTWIN_REPLAN_STEPS=24
```

</details>

## Training

### Stage 1: Video World Model Distillation (`video/`)

Switch `--dataset` between `libero` and `robotwin`. Run `--check` first to verify external model, dataset, and annotation paths:

```bash
cd video

# 1. Verify paths and recipe configuration
python run.py train --dataset libero --stage ft --check

# 2. Supervised fine-tuning (4-step teacher)
python run.py train --dataset libero --stage ft --gpus 8

# 3. Distribution matching distillation (1-step student)
python run.py train --dataset libero --stage dmd --gpus 8
```

For RoboTwin, standalone video generation, and cache construction, see [`video/README.md`](video/README.md) and [`video/RELEASE_USAGE.md`](video/RELEASE_USAGE.md).

### Stage 2: Action Policy Training (`policy/`)

Select `train_policy_libero` or `train_policy_robotwin`. Precompute progress-prompt embeddings once, then launch distributed ZeRO-1 training:

```bash
cd policy

# 1. Inspect resolved training config (dry run)
python scripts/train.py --config-name train_policy_libero --cfg job --resolve

# 2. Precompute T5 text embeddings
python scripts/precompute_text_embeds.py --config-name train_policy_libero +overwrite=false

# 3. Launch multi-node / multi-GPU ZeRO-1 training (use train_policy_robotwin for RoboTwin)
python -m accelerate.commands.launch \
  --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
  --num_machines "$NNODES" --num_processes "$WORLD_SIZE" \
  --machine_rank "$NODE_RANK" --main_process_ip "$MASTER_ADDR" \
  --main_process_port "$MASTER_PORT" \
  --deepspeed_multinode_launcher standard \
  scripts/train.py --config-name train_policy_libero
```

For ActionDiT backbone initialization (`preprocess_action_dit_backbone.py`), saved-config replay, and full asset paths, see [`policy/README.md`](policy/README.md#training-and-text-cache).

## Acknowledgements

DIDO builds upon open-source contributions from [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B), [Wan2.2-TI2V-5B-Turbo](https://github.com/quanhaol/Wan2.2-TI2V-5B-Turbo), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [RoboTwin](https://github.com/TianxingChen/RoboTwin), and [DINOv3](https://github.com/facebookresearch/dinov3). We thank the authors for releasing their models, benchmarks, and codebases.

## License

The policy source is licensed under [MIT](policy/LICENSE). The video stage retains its upstream [CC BY-NC-SA 4.0 license](video/LICENSE.md). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for attribution.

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
