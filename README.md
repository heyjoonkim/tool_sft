# Qwen LoRA Tool-Calling SFT

Local-context SFT pipeline for training a Qwen instruct model as a tool-calling agent with `transformers`, `trl`, and `peft`.

## Install

```bash
pip install -r requirements.txt
```

For H100 training with FlashAttention2, install a CUDA-compatible `flash-attn` build separately if it is not already available.

## Data

Raw input JSONL should contain one trajectory per line:

```json
{
  "trajectory_id": "traj_0001",
  "system": "You are a helpful assistant.",
  "tools": [{"type": "function", "function": {"name": "calendar_search", "parameters": {"type": "object", "properties": {"date": {"type": "string"}}, "required": ["date"]}}}],
  "messages": [
    {"role": "user", "content": "Check my schedule tomorrow"},
    {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "calendar_search", "arguments": {"date": "tomorrow"}}}]},
    {"role": "tool", "name": "calendar_search", "content": "{\"events\": []}"},
    {"role": "assistant", "content": "You do not have events tomorrow."}
  ]
}
```

Build local prompt/completion samples:

```bash
python scripts/build_local_sft_dataset.py \
  --input data/raw_trajectories.jsonl \
  --train_output data/train.local.jsonl \
  --eval_output data/eval.local.jsonl \
  --max_exchanges 2 \
  --eval_ratio 0.1 \
  --seed 42
```

Inspect token lengths and sample mix:

```bash
python scripts/inspect_dataset.py \
  --file data/train.local.jsonl \
  --model_name Qwen/Qwen3.5-4B-Instruct
```

## Train

```bash
torchrun --nproc_per_node=2 train_sft.py \
  --model_name Qwen/Qwen3.5-4B-Instruct \
  --train_file data/train.local.jsonl \
  --eval_file data/eval.local.jsonl \
  --output_dir outputs/qwen4b-tool-lora-r8 \
  --max_length 8192
```

Optional DeepSpeed ZeRO-2:

```bash
torchrun --nproc_per_node=2 train_sft.py \
  --model_name Qwen/Qwen3.5-4B-Instruct \
  --train_file data/train.local.jsonl \
  --eval_file data/eval.local.jsonl \
  --output_dir outputs/qwen4b-tool-lora-r8 \
  --deepspeed configs/ds_zero2.json
```

## Evaluate Tool Calling

```bash
python scripts/evaluate_tool_calling.py \
  --model_name Qwen/Qwen3.5-4B-Instruct \
  --adapter_path outputs/qwen4b-tool-lora-r8 \
  --eval_file data/eval.local.jsonl \
  --output_json outputs/eval_tool_metrics.json \
  --predictions_jsonl outputs/eval_predictions.jsonl
```

