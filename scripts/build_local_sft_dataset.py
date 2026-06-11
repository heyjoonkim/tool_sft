import argparse
import random
from collections import Counter, defaultdict
from typing import Any, Dict, List

from tool_sft_utils import (
    build_system_message,
    has_trainable_content,
    is_predictable_from_local_context,
    normalize_message,
    read_jsonl,
    select_last_exchanges,
    summarize_counter,
    target_type_for,
    write_jsonl,
)


TARGET_TYPE_WEIGHTS = {
    "tool_call": 0.55,
    "tool_result_response": 0.25,
    "no_tool_response": 0.15,
    "final_response": 0.05,
}


def trajectory_id(row: Dict[str, Any], fallback: int) -> str:
    return str(row.get("trajectory_id") or row.get("id") or f"traj_{fallback:06d}")


def source_position(target_idx: int, total_messages: int) -> str:
    ratio = target_idx / max(total_messages - 1, 1)
    if ratio < 0.33:
        return "early"
    if ratio < 0.66:
        return "mid"
    return "late"


def build_samples_for_trajectory(row: Dict[str, Any], fallback_idx: int, max_exchanges: int) -> List[Dict[str, Any]]:
    tid = trajectory_id(row, fallback_idx)
    tools = row.get("tools") or []
    system = build_system_message(row.get("system"), tools)
    messages = [normalize_message(msg) for msg in row.get("messages", [])]

    samples = []
    for target_idx, target in enumerate(messages):
        if not has_trainable_content(target):
            continue

        prefix = messages[:target_idx]
        if not prefix:
            continue

        local_prefix = select_last_exchanges(prefix, max_exchanges=max_exchanges)
        prompt = [system] + local_prefix
        completion = [normalize_message(target)]

        predictable, reason = is_predictable_from_local_context(prompt, completion)
        if not predictable:
            samples.append({"_filtered": True, "_reason": reason})
            continue

        target_type = target_type_for(messages, target_idx)
        sample_kind = "initial_request" if target_idx <= 1 else "local_continuation"
        samples.append(
            {
                "id": f"{tid}_target_{target_idx:04d}",
                "target_type": target_type,
                "sample_kind": sample_kind,
                "source_trajectory_id": tid,
                "target_turn_index": target_idx,
                "source_position": source_position(target_idx, len(messages)),
                "prompt": prompt,
                "completion": completion,
                "tools": tools,
            }
        )

    return samples


def split_trajectories(rows: List[Dict[str, Any]], eval_ratio: float, seed: int) -> Dict[str, str]:
    ids = [trajectory_id(row, idx) for idx, row in enumerate(rows)]
    rng = random.Random(seed)
    shuffled = ids[:]
    rng.shuffle(shuffled)
    eval_count = max(1, int(round(len(shuffled) * eval_ratio))) if shuffled and eval_ratio > 0 else 0
    eval_ids = set(shuffled[:eval_count])
    return {tid: "eval" if tid in eval_ids else "train" for tid in ids}


def balanced_sample(samples: List[Dict[str, Any]], max_samples: int, seed: int) -> List[Dict[str, Any]]:
    if max_samples <= 0 or len(samples) <= max_samples:
        return samples

    rng = random.Random(seed)
    buckets = defaultdict(list)
    for sample in samples:
        buckets[sample["target_type"]].append(sample)

    selected = []
    remainder = []
    for target_type, weight in TARGET_TYPE_WEIGHTS.items():
        bucket = buckets.get(target_type, [])
        rng.shuffle(bucket)
        want = int(max_samples * weight)
        selected.extend(bucket[:want])
        remainder.extend(bucket[want:])

    rng.shuffle(remainder)
    selected.extend(remainder[: max_samples - len(selected)])
    rng.shuffle(selected)
    return selected[:max_samples]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--train_output", required=True)
    parser.add_argument("--eval_output", required=True)
    parser.add_argument("--max_exchanges", type=int, default=2)
    parser.add_argument("--eval_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--max_eval_samples", type=int, default=0)
    args = parser.parse_args()

    rows = read_jsonl(args.input)
    split = split_trajectories(rows, args.eval_ratio, args.seed)

    train_samples = []
    eval_samples = []
    filtered = Counter()
    total_candidates = 0

    for idx, row in enumerate(rows):
        tid = trajectory_id(row, idx)
        samples = build_samples_for_trajectory(row, idx, args.max_exchanges)
        for sample in samples:
            if sample.get("_filtered"):
                filtered[sample["_reason"]] += 1
                continue
            total_candidates += 1
            if split[tid] == "eval":
                eval_samples.append(sample)
            else:
                train_samples.append(sample)

    train_samples = balanced_sample(train_samples, args.max_train_samples, args.seed)
    eval_samples = balanced_sample(eval_samples, args.max_eval_samples, args.seed + 1)

    write_jsonl(args.train_output, train_samples)
    write_jsonl(args.eval_output, eval_samples)

    all_kept = train_samples + eval_samples
    print("Build complete")
    print(f"raw_trajectories: {len(rows)}")
    print(f"candidate_samples_kept: {len(all_kept)}")
    print(f"train_samples: {len(train_samples)}")
    print(f"eval_samples: {len(eval_samples)}")
    print(f"filtered: {dict(filtered)}")
    print(f"target_type: {summarize_counter(Counter(s['target_type'] for s in all_kept), len(all_kept))}")
    print(f"sample_kind: {summarize_counter(Counter(s['sample_kind'] for s in all_kept), len(all_kept))}")
    print(f"source_position: {summarize_counter(Counter(s['source_position'] for s in all_kept), len(all_kept))}")


if __name__ == "__main__":
    main()

