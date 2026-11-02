import sys
from pathlib import Path
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-0.6B"


def main():
    local_only = Path(MODEL_PATH).exists()
    config = AutoConfig.from_pretrained(MODEL_PATH, local_files_only=local_only)
    expected = {
        "num_hidden_layers": 28,
        "hidden_size": 1024,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 3072,
        "vocab_size": 151936,
        "tie_word_embeddings": True,
    }
    for key, val in expected.items():
        actual = getattr(config, key)
        assert actual == val, f"{key}: expected {val}, got {actual}"
        print(f"OK  {key}: {val} : {actual}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=local_only)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=torch.float32,
        device_map="cpu",
        local_files_only=local_only,
    )
    model.eval()

    print("\n--- Model Modules ---")
    print(model)

    block_linears = [
        n for n, m in model.model.layers.named_modules() if isinstance(m, torch.nn.Linear)
    ]
    blk0 = model.model.layers[0]
    assert len(block_linears) == 196
    assert blk0.self_attn.o_proj.in_features == 2048
    assert blk0.mlp.down_proj.in_features == 3072
    print(
        f"\nVerified 196 block linears | o_proj in: {blk0.self_attn.o_proj.in_features} | "
        f"down_proj in: {blk0.mlp.down_proj.in_features}"
    )

    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }]
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Weather in Chennai?"}],
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    docs_dir = Path("docs")
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "qwen3_tool_prompt.txt").write_text(prompt, encoding="utf-8")
    print("\n--- Rendered Non-Thinking Tool Prompt (saved in docs folder) ---")
    print(prompt)

    inputs = tokenizer([prompt], return_tensors="pt")
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=96,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_ids = output_ids[0][inputs.input_ids.shape[1]:]
    completion = tokenizer.decode(generated_ids, skip_special_tokens=False)
    (docs_dir / "qwen3_tool_sample.txt").write_text(completion, encoding="utf-8")

    print("--- Generated Tool Call (saved to docs/qwen3_tool_sample.txt) ---")
    print(completion)


if __name__ == "__main__":
    main()
