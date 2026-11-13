from __future__ import annotations
import json
from transformers import PreTrainedTokenizerBase
from data.schema import ToolExample

THINK_SUFFIX = "<think>\n\n</think>\n\n"
IM_END = "<|im_end|>"


def render_prompt_and_target(
    example: ToolExample,
    tokenizer: PreTrainedTokenizerBase,
) -> tuple[str, str]:
    messages = [{"role": "user", "content": example.query}]
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tools=example.tools,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if not prompt_text.endswith(THINK_SUFFIX):
        raise ValueError(
            f"Prompt for {example.id} does not end with empty think block: {prompt_text[-40:]!r}"
        )

    if example.tool_calls:
        blocks = [
            "<tool_call>\n"
            + json.dumps(
                {"name": call["name"], "arguments": call["arguments"]},
                ensure_ascii=False,
            )
            + "\n</tool_call>"
            for call in example.tool_calls
        ]
        target_text = "\n".join(blocks) + IM_END
    else:
        if not example.refusal_text or not example.refusal_text.strip():
            raise ValueError(f"No-tool example {example.id} is missing refusal_text")
        if "<tool_call>" in example.refusal_text:
            raise ValueError(f"No-tool example {example.id} contains <tool_call>")
        target_text = example.refusal_text.strip() + IM_END

    return prompt_text, target_text
