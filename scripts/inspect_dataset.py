import argparse
import json
from collections import Counter
from statistics import mean

from transformers import AutoTokenizer

from tool_sft_utils import extract_tool_payload, read_jsonl, render_chat, summarize_counter


def percentile(values, q):
    if not values:
        return 0
    values = sorted(values)
    idx = int(round((len(values) - 1) * q))
    return values[idx]


def token_len(tokenizer, messages, add_generation_prompt=False):
    text = render_chat(tokenizer, messages, add_generation_prompt=add_generation_prompt)
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True)
    parser.add_argument("--model_name", default="Qwen/Qwen3.5-4B-Instruct")
    parser.add_argument("--show_examples", type=int, default=2)
    args = parser.parse_args()

    rows = read_jsonl(args.file)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True, trust_remote_code=True)

    prompt_lens = []
    completion_lens = []
    total_lens = []
    target_types = Counter()
    positions = Counter()
    sample_kinds = Counter()
    trajectories = set()
    tool_names = Counter()
    gold_tool_valid = 0
    gold_tool_total = 0

    for row in rows:
        prompt = row["prompt"]
        completion = row["completion"]
        p_len = token_len(tokenizer, prompt, add_generation_prompt=True)
        c_len = token_len(tokenizer, prompt + completion, add_generation_prompt=False) - p_len
        prompt_lens.append(p_len)
        completion_lens.append(max(c_len, 0))
        total_lens.append(p_len + max(c_len, 0))
        target_types[row.get("target_type", "unknown")] += 1
        positions[row.get("source_position", "unknown")] += 1
        sample_kinds[row.get("sample_kind", "unknown")] += 1
        trajectories.add(row.get("source_trajectory_id"))

        completion_text = completion[0].get("content", "")
        if row.get("target_type") == "tool_call":
            gold_tool_total += 1
            payload = extract_tool_payload(completion_text)
            if payload:
                gold_tool_valid += 1
                tool_names[payload.get("name", "unknown")] += 1

    total = len(rows)
    print(json.dumps(
        {
            "samples": total,
            "trajectories": len(trajectories),
            "avg_prompt_tokens": round(mean(prompt_lens), 2) if prompt_lens else 0,
            "prompt_tokens": {
                "p50": percentile(prompt_lens, 0.50),
                "p90": percentile(prompt_lens, 0.90),
                "p95": percentile(prompt_lens, 0.95),
                "p99": percentile(prompt_lens, 0.99),
            },
            "avg_completion_tokens": round(mean(completion_lens), 2) if completion_lens else 0,
            "max_total_tokens": max(total_lens) if total_lens else 0,
            "ratio_by_target_type": summarize_counter(target_types, total),
            "ratio_by_source_position": summarize_counter(positions, total),
            "ratio_by_sample_kind": summarize_counter(sample_kinds, total),
            "gold_tool_json_valid_rate": round(gold_tool_valid / gold_tool_total, 4) if gold_tool_total else None,
            "tool_name_distribution": dict(tool_names.most_common()),
        },
        ensure_ascii=False,
        indent=2,
    ))

    for row in rows[: args.show_examples]:
        print("\n--- example ---")
        print(json.dumps(row, ensure_ascii=False, indent=2)[:3000])


if __name__ == "__main__":
    main()

