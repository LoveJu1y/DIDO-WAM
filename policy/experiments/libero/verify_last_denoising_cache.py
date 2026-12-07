"""One-request runtime verification without additional model forwards."""
from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def verify_last_denoising_cache(model, infer_kwargs):
    action_steps = int(infer_kwargs["num_inference_steps"])
    explicit_video_steps = infer_kwargs.get("video_num_inference_steps")
    if explicit_video_steps is not None:
        video_steps = int(explicit_video_steps)
    else:
        video_steps = int(getattr(model, "video_condition_num_inference_steps", 1))
    if video_steps <= 0:
        raise ValueError(f"Video cache depth must be positive, got {video_steps}.")
    trace = {"video_timesteps": [], "prefill_calls": 0, "action_calls": 0}
    last_cache = None
    original_video = model.video_expert.pre_dit
    original_prefill = model.mot.prefill_video_cache
    original_action = model._predict_action_noise_with_cache

    def video(*args, **kwargs):
        trace["video_timesteps"].append(float(kwargs["timestep"].item()))
        if len(trace["video_timesteps"]) > video_steps:
            raise RuntimeError("Unexpected extra video forward.")
        return original_video(*args, **kwargs)

    def prefill(*args, **kwargs):
        nonlocal last_cache
        result = original_prefill(*args, **kwargs)
        trace["prefill_calls"] += 1
        if trace["prefill_calls"] > video_steps:
            raise RuntimeError("Unexpected extra video cache prefill.")
        if not isinstance(result, dict) or "video_tokens" not in result:
            raise RuntimeError("Cache must come from a video denoising forward.")
        last_cache = result["kv_cache"]
        return result

    def action(*args, **kwargs):
        if len(trace["video_timesteps"]) != video_steps or trace["prefill_calls"] != video_steps:
            raise RuntimeError("Action began before exactly N video denoising forwards.")
        if kwargs["video_kv_cache"] is not last_cache:
            raise RuntimeError("Action did not reuse the last video denoising cache.")
        trace["action_calls"] += 1
        return original_action(*args, **kwargs)

    with patch.object(model.video_expert, "pre_dit", video), \
            patch.object(model.mot, "prefill_video_cache", prefill), \
            patch.object(model, "_predict_action_noise_with_cache", action):
        yield trace
        if trace["prefill_calls"] != video_steps or trace["action_calls"] != action_steps:
            raise RuntimeError(f"Incorrect sequential inference call counts: {trace}")
        if any(t <= 0 for t in trace["video_timesteps"]):
            raise RuntimeError(f"Unexpected t=0 video forward: {trace}")
        trace["cache_source"] = "last_denoising_forward"
        trace["fixed_cache_verified"] = True
