import argparse
import csv
import json
from typing import Any, Dict, Optional

import torch
from jsonschema import Draft202012Validator
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from tool_sft_utils import extract_tool_payload, read_jsonl, render_chat, write_jsonl


def schema_for_tool(tools, name: str) -> Optional[Dict[str, Any]]:
    for tool in tools or []:
        fn = tool.get("function", {})
        if fn.get("name") == name:
            return fn.get("parameters")
    return None


def schema_matches(payload: Dict[str, Any], tools) -> bool:
    name = payload.get("name")
    args = payload.get("arguments")
    if not name or not isinstance(args, dict):
        return False
    schema = schema_for_tool(tools, name)
    if not schema:
        return False
    validator = Draft202012Validator(schema)
    return not list(validator.iter_errors(args))


def key_f1(pred_args: Dict[str, Any], gold_args: Dict[str, Any]) -> float:
    pred_keys = set(pred_args or {})
    gold_keys = set(gold_args or {})
    if not pred_keys and not gold_keys:
        return 1.0
    if not pred_keys or not gold_keys:
        return 0.0
    tp = len(pred_keys & gold_keys)
    precision = tp / len(pred_keys)
    recall = tp / len(gold_keys)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def exact_args(pred_args: Dict[str, Any], gold_args: Dict[str, Any]) -> bool:
    return pred_args == gold_args


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--adapter_path")
    parser.add_argument("--eval_file", required=True)
    parser.add_argument("--output_json", default="outputs/eval_tool_metrics.json")
    parser.add_argument("--predictions_jsonl", default="outputs/eval_predictions.jsonl")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.adapter_path or args.model_name, use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    if args.adapter_path:
        model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()

    rows = read_jsonl(args.eval_file)
    if args.limit:
        rows = rows[: args.limit]

    counts = {
        "samples": 0,
        "gold_tool_samples": 0,
        "gold_no_tool_samples": 0,
        "pred_tool_calls": 0,
        "tool_name_correct": 0,
        "json_valid": 0,
        "schema_match": 0,
        "no_tool_correct": 0,
        "argument_exact": 0,
    }
    key_f1_sum = 0.0
    predictions = []

    for row in rows:
        prompt_text = render_chat(tokenizer, row["prompt"], add_generation_prompt=True)
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        gen_ids = output_ids[0, inputs["input_ids"].shape[1] :]
        prediction = tokenizer.decode(gen_ids, skip_special_tokens=False)
        gold_text = row["completion"][0].get("content", "")
        pred_payload = extract_tool_payload(prediction)
        gold_payload = extract_tool_payload(gold_text)

        is_gold_tool = row.get("target_type") == "tool_call" or gold_payload is not None
        counts["samples"] += 1
        counts["gold_tool_samples" if is_gold_tool else "gold_no_tool_samples"] += 1
        if pred_payload:
            counts["pred_tool_calls"] += 1
            counts["json_valid"] += 1
            if schema_matches(pred_payload, row.get("tools")):
                counts["schema_match"] += 1

        if is_gold_tool and gold_payload and pred_payload:
            if pred_payload.get("name") == gold_payload.get("name"):
                counts["tool_name_correct"] += 1
            pred_args = pred_payload.get("arguments") or {}
            gold_args = gold_payload.get("arguments") or {}
            if exact_args(pred_args, gold_args):
                counts["argument_exact"] += 1
            key_f1_sum += key_f1(pred_args, gold_args)

        if not is_gold_tool and pred_payload is None:
            counts["no_tool_correct"] += 1

        predictions.append(
            {
                "id": row.get("id"),
                "target_type": row.get("target_type"),
                "gold": gold_text,
                "prediction": prediction,
                "gold_tool": gold_payload,
                "pred_tool": pred_payload,
            }
        )

    gold_tool = counts["gold_tool_samples"]
    pred_tool = counts["pred_tool_calls"]
    gold_no_tool = counts["gold_no_tool_samples"]
    metrics = {
        **counts,
        "tool_call_rate": counts["pred_tool_calls"] / gold_tool if gold_tool else None,
        "no_tool_accuracy": counts["no_tool_correct"] / gold_no_tool if gold_no_tool else None,
        "tool_name_accuracy": counts["tool_name_correct"] / gold_tool if gold_tool else None,
        "json_valid_rate": counts["json_valid"] / pred_tool if pred_tool else None,
        "schema_match_rate": counts["schema_match"] / pred_tool if pred_tool else None,
        "argument_exact_match": counts["argument_exact"] / gold_tool if gold_tool else None,
        "argument_key_f1": key_f1_sum / gold_tool if gold_tool else None,
    }

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    write_jsonl(args.predictions_jsonl, predictions)

    csv_path = args.output_json.rsplit(".", 1)[0] + ".csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for key, value in metrics.items():
            writer.writerow([key, value])

    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

