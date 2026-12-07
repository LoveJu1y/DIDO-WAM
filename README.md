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

The [video distillation stage](video/README.md) contains the DIDO fine-tuning and DMD recipes. The [policy stage](policy/README.md) covers training and evaluation with one video denoising step and two action denoising steps.

Training data, annotations, model assets, and DIDO checkpoints are not included in this repository. The stage-specific guides describe the required local paths. Public data and checkpoint links will be added here after those assets are released.

The policy source is licensed under MIT; the video stage retains its upstream license in [video/LICENSE.md](video/LICENSE.md). See [third-party notices](THIRD_PARTY_NOTICES.md).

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
