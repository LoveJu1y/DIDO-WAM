"""Policy prompt style names accepted in configs and historical runs."""

_ALIASES = {
    "fastwam_template": "dido_template",
    "fastwam_progress_instruction": "dido_progress_instruction",
}
SUPPORTED_PROMPT_STYLES = ("dido_template", "turbo_instruction", "dido_progress_instruction", *_ALIASES)


def canonical_prompt_style(style: str) -> str:
    if style not in SUPPORTED_PROMPT_STYLES:
        raise ValueError(f"Unsupported prompt_style={style!r}; expected one of {SUPPORTED_PROMPT_STYLES}.")
    return _ALIASES.get(style, style)
