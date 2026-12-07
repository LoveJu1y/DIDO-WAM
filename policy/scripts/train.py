from importlib import resources
from pathlib import Path

import hydra
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, ListConfig, OmegaConf

from dido.runtime import run_training
from dido.policy_release import validate_training_inputs
from dido.prompt_styles import SUPPORTED_PROMPT_STYLES, canonical_prompt_style
from dido.utils.config_resolvers import register_default_resolvers

register_default_resolvers()


_SAVED_TARGETS = {
    "fastwam.runtime.create_fastwam": "dido.runtime.create_dido",
    "fastwam.datasets.lerobot.robot_video_dataset.RobotVideoDataset":
        "dido.datasets.lerobot.robot_video_dataset.RobotVideoDataset",
    "fastwam.datasets.lerobot.processors.fastwam_processor.FastWAMProcessor":
        "dido.datasets.lerobot.processors.dido_processor.DIDOProcessor",
    "fastwam.datasets.lerobot.transforms.action_state_merger.ConcatLeftAlign":
        "dido.datasets.lerobot.transforms.action_state_merger.ConcatLeftAlign",
    "fastwam.datasets.lerobot.transforms.image.ToTensor":
        "dido.datasets.lerobot.transforms.image.ToTensor",
}


def _translate_saved_targets(node):
    if isinstance(node, DictConfig):
        target = node.get("_target_")
        if target in _SAVED_TARGETS:
            node._target_ = _SAVED_TARGETS[target]
        children = node.items_ex(resolve=False)
    elif isinstance(node, ListConfig):
        children = enumerate(node._iter_ex(resolve=False))
    else:
        return
    for _, child in children:
        _translate_saved_targets(child)


def _prepare_saved_run(cfg):
    # Training saves the resolved job as config.yaml; defaults have already been composed.
    for section in (cfg.get("model"), cfg.get("data")):
        _translate_saved_targets(section)
    for key in ("data.train.prompt_style", "data.val.prompt_style"):
        style = OmegaConf.select(cfg, key)
        if style in SUPPORTED_PROMPT_STYLES:
            canonical = canonical_prompt_style(style)
            if canonical != style:
                OmegaConf.update(cfg, key, canonical)


def _guard_replay_output(output_dir):
    destination = Path(output_dir) / "config.yaml"
    if not destination.exists():
        return

    # Hydra selects the primary config from the first matching source, before job.chdir.
    job = HydraConfig.get()
    for source in GlobalHydra.instance().config_loader().get_sources():
        if source.scheme() == "file":
            candidate = Path(job.runtime.cwd) / source.path / "config.yaml"
            if not candidate.is_file():
                continue
        else:
            if not source.is_config(job.job.config_name):
                continue
            if source.scheme() != "pkg":
                return
            candidate = resources.files(source.path).joinpath("config.yaml")
            if not isinstance(candidate, Path):  # e.g. a resource inside a zip file
                return
        if candidate.samefile(destination):
            raise ValueError(f"Saved replay would overwrite its input {candidate}. Set output_dir to a new directory.")
        return


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig):
    if HydraConfig.initialized() and HydraConfig.get().job.config_name in ("config", "config.yaml"):
        _guard_replay_output(cfg.output_dir)
        _prepare_saved_run(cfg)
    validate_training_inputs(cfg)
    run_training(cfg)


if __name__ == "__main__":
    main()
