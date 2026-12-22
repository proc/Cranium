"""Cranium's launcher for mlx_vlm.server.

Runs the stock server, with one fix: mlx-vlm formats chats only through a Jinja
`chat_template`. Models that ship their own Python renderer instead (e.g.
Qwen4: a custom `apply_chat_template` and no Jinja template) would otherwise
get a plain "User: ..." prompt, without their chat tokens.
"""

import sys

from mlx_vlm import prompt_utils

_stock_get_chat_template = prompt_utils.get_chat_template


def _renders_in_python(obj):
    """A processor/tokenizer from the model's own code that formats chats
    itself, with no Jinja template set."""
    if obj is None or getattr(obj, "chat_template", None) is not None:
        return False
    fn = getattr(type(obj), "apply_chat_template", None)
    module = getattr(fn, "__module__", "") or ""
    # Model code loads as `transformers_modules.<model>...`; the library's own
    # implementations live in `transformers.` and need a Jinja template.
    return fn is not None and not module.startswith("transformers.")


def get_chat_template(processor, messages, add_generation_prompt, tokenize=False, **kwargs):
    if kwargs.get("chat_template") is None:
        for obj in (processor, getattr(processor, "tokenizer", None)):
            if _renders_in_python(obj):
                kw = {k: v for k, v in kwargs.items() if v is not None}
                return obj.apply_chat_template(
                    messages,
                    tokenize=tokenize,
                    add_generation_prompt=add_generation_prompt,
                    **kw,
                )
    return _stock_get_chat_template(
        processor, messages, add_generation_prompt, tokenize=tokenize, **kwargs
    )


prompt_utils.get_chat_template = get_chat_template

if __name__ == "__main__":
    from mlx_vlm.server import main

    sys.argv[0] = "mlx_vlm.server"
    sys.exit(main())
