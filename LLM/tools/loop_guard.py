#!/usr/bin/env python3
"""Repetition-loop guard for streamed LLM output (data generation now, device runtime later).

Streams an OpenAI-compatible chat completion (llama-server), watches the reasoning and the
answer as they arrive, and stops generation as soon as the tail of either is the same block of
text repeated 3 times in a row. The caller then retries with an automatic nudge.

  msg, info = stream_chat(url, body)          # info["loop"] is True if it was cut off
"""
import json
import urllib.request

MIN_BLOCK = 30      # chars: shorter repeats (list bullets, "---") are normal text
MAX_BLOCK = 1500    # chars: longest repeated block considered
REPEATS = 3         # same block this many times in a row = loop
CHECK_EVERY = 120   # chars of new text between checks

NUDGE = ("[automatic notice] Your previous reply got stuck repeating the same text. Do not repeat "
         "yourself. Decide and continue now: make the next tool call, ask one short question, or "
         "give the final answer.")


def find_loop(text, min_block=MIN_BLOCK, max_block=MAX_BLOCK, repeats=REPEATS):
    """Length of the block repeated `repeats` times at the end of text, else 0."""
    n = len(text)
    for size in range(min_block, min(max_block, n // repeats) + 1):
        tail = text[n - size:]
        if all(text[n - (k + 1) * size: n - k * size] == tail for k in range(1, repeats)):
            return size
    return 0


def stream_chat(url, body, timeout=900):
    """Streamed chat completion with loop detection. Returns (message dict, info dict)."""
    body = dict(body, stream=True)
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Accept": "text/event-stream"})
    content, reasoning, calls = [], [], {}
    seen = {"content": 0, "reasoning": 0}
    info = {"loop": False, "loop_in": None, "finish_reason": None}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            choice = (chunk.get("choices") or [{}])[0]
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning.append(delta["reasoning_content"])
            for tc in delta.get("tool_calls") or []:
                slot = calls.setdefault(tc.get("index", 0), {"id": None, "name": "", "arguments": ""})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                slot["name"] += fn.get("name") or ""
                slot["arguments"] += fn.get("arguments") or ""
            if choice.get("finish_reason"):
                info["finish_reason"] = choice["finish_reason"]
            for key, parts in (("content", content), ("reasoning", reasoning)):
                total = sum(len(p) for p in parts)
                if total - seen[key] >= CHECK_EVERY:
                    seen[key] = total
                    if find_loop("".join(parts)[-REPEATS * MAX_BLOCK:]):
                        info.update(loop=True, loop_in=key)
                        break  # closing the connection makes llama-server stop this slot
            if info["loop"]:
                break
    msg = {"role": "assistant", "content": "".join(content), "reasoning_content": "".join(reasoning)}
    if calls:
        msg["tool_calls"] = [{"id": c["id"] or f"call_{i}", "type": "function",
                              "function": {"name": c["name"], "arguments": c["arguments"]}}
                             for i, c in sorted(calls.items())]
    return msg, info


if __name__ == "__main__":
    block = "Wait, let me check the port again before answering. "
    assert find_loop("intro " + block * 3) == len(block)
    short = "let me check the port again. "                      # 29 chars: caught once doubled
    assert find_loop(short * 6) == 2 * len(short)
    assert find_loop("intro " + block * 2) == 0                     # two repeats are not a loop
    assert find_loop("- a\n- b\n- c\n" * 3) == 0                    # short blocks are fine
    assert find_loop("no repetition here at all, just a normal sentence that keeps going.") == 0
    print("loop_guard self-test ok")
