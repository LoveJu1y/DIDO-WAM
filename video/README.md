# DIDO video

DIDO trains an object-aware video generator for robot manipulation on LIBERO and RoboTwin. Supervised finetuning (FT) uses four denoising steps. Distribution matching distillation (DMD) trains a one-step generator from the corresponding FT weights. Both stages use 33-frame clips with object, gripper and cached DINOv3 targets.

## Run a recipe

Set the external model, checkpoint, dataset and output paths for your dataset. The usage guide lists each variable and the four recipes. [Installation and asset paths](RELEASE_USAGE.md#external-assets) · [Recipe table](RELEASE_USAGE.md#four-formal-run-derived-configurations)

From `video/`, verify inputs before launching a run. Select `robotwin` for RoboTwin or `ft` for supervised finetuning.

```bash
python run.py train --dataset libero --stage dmd --check
python run.py train --dataset libero --stage dmd --gpus 8
```

To generate a video with the matching robot checkpoint, supply the first frame and task instruction.

```bash
python run.py infer --dataset libero --stage dmd \
  --image /your/first-frame.png --prompt "pick up the object" \
  --output /your/results/clip.mp4
```

The usage guide also covers batch evaluation, video export, prompt conversion and cache construction. [DIDO video usage](RELEASE_USAGE.md)

## Upstream models and software

The video implementation derives from Wan2.2-TI2V-5B-Turbo, built on Wan2.2 and the Self-Forcing framework. The upstream repository hosts its original demonstrations, MagicMotion citation and acknowledgements to CausVid, Self-Forcing-Plus and Wan. [Turbo repository and credits](https://github.com/quanhaol/Wan2.2-TI2V-5B-Turbo) · [Wan2.2 base model](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) · [Video license](LICENSE.md) · [Source notices](../THIRD_PARTY_NOTICES.md)

For the upstream generic four-step recipe, use the explicit config override. This example uses the original generic schedule.

### DMD Training

```bash
"${PYTHON:-python}" run.py train --dataset libero --stage dmd \
  --config "${CONFIG_PATH:-configs/self_forcing_wan22_dmd.yaml}"
```

### Fewstep Inference

```bash
"${PYTHON:-python}" wan2.2_fewstep.py \
  --config_path "${CONFIG_PATH:-configs/inference/wan22.yaml}" \
  --checkpoint_path "${CHECKPOINT_PATH:-${DIDO_TURBO_INIT_CKPT:?Set CHECKPOINT_PATH or DIDO_TURBO_INIT_CKPT}}" \
  --seed "${SEED:-43}" --prompt "${PROMPT:?Set PROMPT}" \
  --image "${IMAGE:?Set IMAGE}" --output_path "${OUTPATH:?Set OUTPATH}"
```
