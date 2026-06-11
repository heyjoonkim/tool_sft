import copy
import json
import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Tuple


Message = Dict[str, Any]


AMBIGUOUS_SHORT_REPLIES = {
    "ok",
    "okay",
    "yes",
    "좋아",
    "응",
    "네",
    "그렇게 해줘",
    "진행해줘",
    "아까 말한 걸로",
    "두 번째 걸로",
    "그 사람으로 해줘",
}


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} is not valid JSON: {exc}") from exc
    return rows


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_text(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip()).lower()


def stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def render_tool_call(tool_call: Dict[str, Any]) -> str:
    if "function" in tool_call:
        fn = tool_call.get("function") or {}
        name = fn.get("name") or tool_call.get("name")
        arguments = fn.get("arguments", {})
    else:
        name = tool_call.get("name")
        arguments = tool_call.get("arguments", {})

    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {"raw_arguments": arguments}

    payload = {"name": name, "arguments": arguments}
    return f"<tool_call>{stable_json(payload)}</tool_call>"


def normalize_message(message: Message) -> Message:
    msg = copy.deepcopy(message)
    role = msg.get("role")
    normalized = {"role": role}

    if role == "tool":
        normalized["content"] = str(msg.get("content", ""))
        if msg.get("name"):
            normalized["name"] = msg["name"]
        return normalized

    content = msg.get("content")
    tool_calls = msg.get("tool_calls") or msg.get("tool_call")
    if role == "assistant" and tool_calls:
        if isinstance(tool_calls, dict):
            tool_calls = [tool_calls]
        rendered = "\n".join(render_tool_call(tc) for tc in tool_calls)
        if content:
            normalized["content"] = f"{content}\n{rendered}"
        else:
            normalized["content"] = rendered
        normalized["tool_calls"] = tool_calls
        return normalized

    normalized["content"] = "" if content is None else str(content)
    return normalized


def tools_block(tools: Optional[List[Dict[str, Any]]]) -> str:
    if not tools:
        return ""
    return (
        "You have access to the following tools.\n"
        "When a tool is needed, respond with a valid tool call following the model's chat template.\n\n"
        "<tools>\n"
        f"{json.dumps(tools, ensure_ascii=False, indent=2)}\n"
        "</tools>"
    )


def build_system_message(system: Optional[str], tools: Optional[List[Dict[str, Any]]]) -> Message:
    parts = [str(system).strip()] if system else ["You are a helpful assistant."]
    block = tools_block(tools)
    if block:
        parts.append(block)
    return {"role": "system", "content": "\n\n".join(part for part in parts if part)}


def has_tool_call(message: Message) -> bool:
    if message.get("tool_calls") or message.get("tool_call"):
        return True
    content = str(message.get("content", ""))
    return "<tool_call>" in content or re.search(r'"name"\s*:\s*"[^"]+"\s*,\s*"arguments"', content) is not None


def has_trainable_content(message: Message) -> bool:
    if message.get("role") != "assistant":
        return False
    return bool(str(message.get("content", "")).strip()) or bool(message.get("tool_calls") or message.get("tool_call"))


def is_final_response(messages: List[Message], target_idx: int) -> bool:
    return target_idx == len(messages) - 1


def target_type_for(messages: List[Message], target_idx: int) -> str:
    message = messages[target_idx]
    if has_tool_call(message):
        return "tool_call"
    if target_idx > 0 and messages[target_idx - 1].get("role") == "tool":
        return "tool_result_response"
    if is_final_response(messages, target_idx):
        return "final_response"
    return "no_tool_response"


def select_last_exchanges(prefix: List[Message], max_exchanges: int = 2) -> List[Message]:
    selected_reversed = []
    user_count = 0
    for msg in reversed(prefix):
        selected_reversed.append(msg)
        if msg.get("role") == "user":
            user_count += 1
            if user_count >= max_exchanges:
                break

    selected = list(reversed(selected_reversed))
    if not selected:
        return selected

    start_idx = len(prefix) - len(selected)
    while selected and selected[0].get("role") == "tool" and start_idx > 0:
        start_idx -= 1
        selected.insert(0, prefix[start_idx])

    for i, msg in enumerate(list(selected)):
        if msg.get("role") == "tool":
            absolute_idx = start_idx + i
            if absolute_idx > 0 and prefix[absolute_idx - 1] not in selected:
                selected.insert(i, prefix[absolute_idx - 1])
                start_idx -= 1

    return selected


def find_last_user(messages: List[Message]) -> Optional[Message]:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return msg
    return None


def context_text(messages: List[Message]) -> str:
    return "\n".join(str(msg.get("content", "")) for msg in messages)


def extract_json_objects(text: str) -> List[Dict[str, Any]]:
    objects = []
    for match in re.finditer(r"\{.*?\}", text, flags=re.DOTALL):
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            objects.append(parsed)
    return objects


def extract_tool_payload(text: str) -> Optional[Dict[str, Any]]:
    match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            return None
    for obj in extract_json_objects(text):
        if "name" in obj and "arguments" in obj:
            return obj
    return None


def extract_tool_args(message: Message) -> Dict[str, Any]:
    if message.get("tool_calls") or message.get("tool_call"):
        calls = message.get("tool_calls") or message.get("tool_call")
        if isinstance(calls, dict):
            calls = [calls]
        if calls:
            call = calls[0]
            fn = call.get("function", call)
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    return {}
            return args if isinstance(args, dict) else {}

    payload = extract_tool_payload(str(message.get("content", "")))
    if payload and isinstance(payload.get("arguments"), dict):
        return payload["arguments"]
    return {}


def scalar_arg_values(args: Dict[str, Any]) -> List[str]:
    values = []
    for value in args.values():
        if isinstance(value, (str, int, float)):
            values.append(str(value))
        elif isinstance(value, list):
            values.extend(str(item) for item in value if isinstance(item, (str, int, float)))
    return values


def too_many_args_not_grounded(args: Dict[str, Any], prompt: List[Message]) -> bool:
    values = [normalize_text(value) for value in scalar_arg_values(args) if len(normalize_text(value)) >= 3]
    if not values:
        return False
    ctx = normalize_text(context_text(prompt))
    missing = [value for value in values if value not in ctx]
    return len(missing) / max(len(values), 1) > 0.5


def has_explicit_referent_in_context(prompt: List[Message]) -> bool:
    text = normalize_text(context_text(prompt))
    markers = ["option", "first", "second", "third", "1.", "2.", "3.", "후보", "첫", "두 번째", "세 번째", "그 사람"]
    return any(marker in text for marker in markers)


def is_predictable_from_local_context(prompt: List[Message], completion: List[Message]) -> Tuple[bool, Optional[str]]:
    last_user = find_last_user(prompt)
    if last_user and normalize_text(last_user.get("content")) in AMBIGUOUS_SHORT_REPLIES:
        if not has_explicit_referent_in_context(prompt):
            return False, "ambiguous_short_reply"

    target = completion[0]
    if has_tool_call(target):
        args = extract_tool_args(target)
        if too_many_args_not_grounded(args, prompt):
            return False, "ungrounded_tool_args"
    return True, None


def render_chat(tokenizer: Any, messages: List[Message], add_generation_prompt: bool) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    except Exception:
        chunks = []
        for msg in messages:
            role = msg.get("role", "user")
            chunks.append(f"<|im_start|>{role}\n{msg.get('content', '')}<|im_end|>")
        if add_generation_prompt:
            chunks.append("<|im_start|>assistant\n")
        return "\n".join(chunks)


def summarize_counter(counter: Counter, total: int) -> Dict[str, Dict[str, float]]:
    return {
        key: {"count": count, "ratio": round(count / total, 4) if total else 0.0}
        for key, count in counter.most_common()
    }

