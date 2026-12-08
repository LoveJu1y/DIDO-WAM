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

DIDO predicts robot actions using **one video denoising step and two action denoising steps**. The [video stage](video/README.md) fine-tunes a generator on robot clips with object and gripper supervision, then distills it to one step. The [policy stage](policy/README.md) uses that generator to initialize policy training. **If you want to evaluate a trained policy, start in `policy/`; you do not need to run video distillation first.**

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
export POLICY_ANNOTATION_ROOT=/path/to/annotations
export POLICY_VIDEO_INIT=/path/to/video-init.pt
export POLICY_ACTION_INIT=/path/to/action-init.pt
export POLICY_DINO_ROOT=/path/to/dinov3
export POLICY_CANDIDATE=local-libero  # label for this checkpoint
export LIBERO_CONFIG_PATH=/path/to/libero-config-directory

python experiments/libero/eval_libero_single.py --config-name eval_policy_libero \
  EVALUATION.task_suite_name=libero_spatial EVALUATION.task_id=0 EVALUATION.num_trials=1
```

This runs **one episode**, not the full benchmark. By default the evaluator writes the task result under `evaluate_results/policy_libero/libero_spatial/`. Remove `EVALUATION.num_trials=1` to use the standard 50 trials for this task. For LIBERO Plus or RoboTwin, follow the [benchmark-specific instructions](policy/README.md#strict-candidate-evaluation-one-video-step-two-action-steps); they use different simulator setups.

## Training

| Goal | Where to start |
| --- | --- |
| Distill the video generator | In a separate Python 3.10 environment, follow the [video installation guide](video/RELEASE_USAGE.md#installation-and-verification-boundary) for matching PyTorch, CUDA and FlashAttention builds. Set the [video asset paths](video/RELEASE_USAGE.md#external-assets), then run `python run.py train --dataset libero --stage dmd --check` from `video/`. This checks inputs without starting training. The [four training recipes](video/RELEASE_USAGE.md#foreground-ft-and-dmd) cover fine-tuning and distillation on both datasets. |
| Train the action policy | From `policy/`, use `python scripts/train.py --config-name train_policy_libero --cfg job --resolve` to inspect the recipe without training; set the documented `POLICY_*` variables first. Use `train_policy_robotwin` for RoboTwin. For training, prepare the LeRobot data, annotations, text cache and initialization weights, then use the [distributed training command](policy/README.md#training-and-text-cache). |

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
