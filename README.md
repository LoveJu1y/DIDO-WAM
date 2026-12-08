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

DIDO distills gripper–object dynamics from a multi-step video model into a single denoising step. The robot policy uses these features to predict an action chunk in 108 ms.

[Results](#results) &middot; [Method](#method) &middot; [Quick Start](#quick-start) &middot; [Evaluation](#evaluation) &middot; [Training](#training)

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
2. **Learn the policy** ([`policy/`](policy/README.md)). Initialize from the distilled generator and train the video model and action expert together. **To evaluate a complete policy checkpoint, skip video training.**

## Releases

- ✅ Training code for video distillation and policy learning
- ✅ Policy evaluation code for LIBERO, LIBERO-Plus and RoboTwin
- ✅ [Object and gripper annotations for LIBERO and RoboTwin](https://huggingface.co/datasets/lovejuly/DIDO-Annotations)
- [ ] DIDO checkpoints

## Quick Start

On Linux with Python 3.10, run the CPU check without a GPU or model weights. The first run installs dependencies in a local virtual environment. Expect `Ran 6 tests` and `OK`.

```bash
git clone --branch codex/release-preparation https://github.com/LoveJu1y/DIDO-WAM.git
cd DIDO-WAM
bash scripts/quickstart.sh
```

## Evaluation

Run one episode of LIBERO Spatial task 0 after setting up the [simulator and policy checkpoint](policy/README.md#run-one-libero-episode).

```bash
bash scripts/eval_libero.sh
```

## Training

[Video distillation](video/README.md) &middot; [Policy training](policy/README.md#training-and-text-cache)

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
