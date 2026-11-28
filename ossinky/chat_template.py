"""Official Inkling-2 chat template renderer & streaming parser — hardened for OpenAI & OpenCode clients."""
from __future__ import annotations

import copy
import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from .config import EOS_TOKEN_ID, HF_MODEL_DIR, PAD_TOKEN_ID

# Official Inkling-2 special token IDs (verified from tokenizer_config.json)
TOK_ENDOFTEXT = 199999
TOK_MSG_USER = 200000
TOK_MSG_MODEL = 200001
TOK_MSG_SYSTEM = 200002
TOK_MSG_TOOL = 200003
TOK_CONTENT_TEXT = 200004
TOK_CONTENT_IMAGE = 200005
TOK_END_SAMPLING = 200006
TOK_CONTENT_THINKING = 200008
TOK_END_MESSAGE = 200010
TOK_CONTENT_TOOL_ERROR = 200022
TOK_CONTENT_XML = 200024
TOK_BEGIN_OF_TEXT = 200028
TOK_INVOKE_TOOL_JSON = 200049
TOK_INVOKE_TOOL_TEXT = 200057

INKLING2_STOP_TOKEN_IDS = {TOK_END_SAMPLING, TOK_ENDOFTEXT}

EFFORT_MAP = {
    "none": "none",
    "minimal": "minimal",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "max",
}


def load_official_tokenizer(model_dir: str = HF_MODEL_DIR):
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    jinja_path = Path(model_dir) / "chat_template.jinja"
    if jinja_path.is_file():
        tok.chat_template = jinja_path.read_text(encoding="utf-8")
    return tok


def _normalize_tool_arguments(raw_args: Any) -> dict[str, Any]:
    """Inkling-2 chat_template.jinja requires tool_call.function.arguments to be a dict, not a JSON string."""
    if raw_args is None:
        return {}
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                return parsed
            return {"value": parsed}
        except json.JSONDecodeError:
            return {"raw": s}
    return {"value": raw_args}


def normalize_messages_for_inkling2(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize OpenAI/OpenCode chat history into exact schema expected by Inkling-2 chat_template.jinja."""
    out: list[dict[str, Any]] = []
    for raw in messages:
        msg = copy.deepcopy(raw)
        role = msg.get("role", "user")
        if role == "developer":
            role = "system"
        if role not in ("system", "user", "assistant", "tool"):
            role = "user"
        msg["role"] = role

        # Normalize content: OpenCode may send None or structured content blocks
        content = msg.get("content")
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, str):
                    parts.append({"type": "text", "text": p})
                elif isinstance(p, dict):
                    ptype = p.get("type", "text")
                    if ptype in ("text", "input_text", "output_text"):
                        parts.append({"type": "text", "text": str(p.get("text", ""))})
                    else:
                        # Text-only v1: gracefully describe non-text parts rather than crashing template
                        parts.append({"type": "text", "text": f"[{ptype} omitted in text-only mode]"})
            msg["content"] = "".join(p["text"] for p in parts)
        elif content is None:
            msg["content"] = ""
        elif not isinstance(content, str):
            msg["content"] = str(content)

        # Normalize assistant tool_calls (JSON string -> dict, strip conflicting message.name if multi-tool)
        if role == "assistant" and msg.get("tool_calls"):
            clean_tcs = []
            for tc in msg["tool_calls"]:
                tc_copy = copy.deepcopy(tc)
                fn = tc_copy.get("function") or {}
                fn_name = str(fn.get("name") or "tool")
                fn["name"] = fn_name
                fn["arguments"] = _normalize_tool_arguments(fn.get("arguments"))
                tc_copy["function"] = fn
                clean_tcs.append(tc_copy)
            msg["tool_calls"] = clean_tcs
            if len(clean_tcs) > 1 and msg.get("name"):
                msg.pop("name", None)
        out.append(msg)
    return out


def render_inkling2_prompt_ids(
    tokenizer,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    reasoning_effort: str | float | None = "medium",
    force_direct_text: bool = False,
) -> tuple[list[int], str]:
    norm_msgs = normalize_messages_for_inkling2(messages)
    eff: str | float = "medium" if reasoning_effort is None else reasoning_effort
    if isinstance(eff, str):
        eff = EFFORT_MAP.get(eff.strip().lower(), "medium")

    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": False,
        "reasoning_effort": eff,
    }
    if tools:
        kwargs["tools"] = tools

    rendered = tokenizer.apply_chat_template(norm_msgs, **kwargs)
    if not isinstance(rendered, str):
        rendered = str(rendered)
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    if force_direct_text:
        rendered += "<|message_model|><|content_text|>"
        ids.extend([TOK_MSG_MODEL, TOK_CONTENT_TEXT])
    return ids, rendered


@dataclass
class StreamDelta:
    content: str = ""
    reasoning_content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None


class Inkling2StreamParser:
    """Streaming incremental parser for Inkling-2's official multi-block message format.

    Grammar emitted by the model:
      - Thinking block: `<|message_model|><|content_thinking|> ... <|end_message|>`
      - Text block:     `<|message_model|><|content_text|> ... <|end_message|>`
      - Tool call:      `<|message_model|>tool_name<|content_invoke_tool_json|>{"name":"...","args":{...}}<|end_message|>`
      - Turn end:       `<|content_model_end_sampling|>` (EOS=200006)
    """

    def __init__(self, tokenizer, initial_state: str = "idle"):
        self.tokenizer = tokenizer
        self.state = initial_state  # idle | header | thinking | text | tool_json
        self.header_ids: list[int] = []
        self.cur_block_ids: list[int] = []
        self.cur_decoded_len: int = 0

        self.thinking_parts: list[str] = []
        self.text_parts: list[str] = []
        self.tool_calls: list[dict[str, Any]] = []

    @property
    def analysis_text(self) -> str:
        return "".join(self.thinking_parts)

    @property
    def final_text(self) -> str:
        return "".join(self.text_parts)

    def _decode_incremental(self, token_id: int) -> str:
        self.cur_block_ids.append(token_id)
        full = self.tokenizer.decode(self.cur_block_ids, skip_special_tokens=False)
        # Hold back incomplete UTF-8 replacement chars at byte boundaries
        if full.endswith("\ufffd"):
            return ""
        delta = full[self.cur_decoded_len :]
        self.cur_decoded_len = len(full)
        return delta

    def _finalize_tool_json(self) -> dict[str, Any]:
        raw = self.tokenizer.decode(self.cur_block_ids, skip_special_tokens=False).strip()
        hdr_name = self.tokenizer.decode(self.header_ids, skip_special_tokens=True).strip()
        name = hdr_name or "tool"
        args_obj: Any = {}
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                if isinstance(obj.get("name"), str) and obj["name"]:
                    name = obj["name"]
                if "args" in obj:
                    args_obj = obj["args"]
                elif "arguments" in obj:
                    args_obj = obj["arguments"]
                else:
                    args_obj = obj
        except json.JSONDecodeError:
            args_obj = {"raw": raw}

        args_str = args_obj if isinstance(args_obj, str) else json.dumps(args_obj, ensure_ascii=False)
        tc = {
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {"name": name, "arguments": args_str},
        }
        self.tool_calls.append(tc)
        return tc

    def feed_token(self, token_id: int) -> StreamDelta:
        d = StreamDelta()

        if token_id in INKLING2_STOP_TOKEN_IDS:
            if self.state == "tool_json" and self.cur_block_ids:
                d.tool_calls.append(self._finalize_tool_json())
                self.cur_block_ids.clear()
            self.state = "idle"
            d.finish_reason = "tool_calls" if self.tool_calls else "stop"
            return d

        if token_id == TOK_MSG_MODEL:
            self.state = "header"
            self.header_ids.clear()
            self.cur_block_ids.clear()
            self.cur_decoded_len = 0
            return d

        if token_id == TOK_CONTENT_THINKING:
            self.state = "thinking"
            self.cur_block_ids.clear()
            self.cur_decoded_len = 0
            return d

        if token_id in (TOK_CONTENT_TEXT, TOK_CONTENT_TOOL_ERROR, TOK_INVOKE_TOOL_TEXT):
            self.state = "text"
            self.cur_block_ids.clear()
            self.cur_decoded_len = 0
            return d

        if token_id == TOK_INVOKE_TOOL_JSON:
            self.state = "tool_json"
            self.cur_block_ids.clear()
            self.cur_decoded_len = 0
            return d

        if token_id == TOK_END_MESSAGE:
            if self.state == "tool_json" and self.cur_block_ids:
                d.tool_calls.append(self._finalize_tool_json())
            elif self.state == "thinking" and self.cur_block_ids:
                full = self.tokenizer.decode(self.cur_block_ids, skip_special_tokens=False)
                rem = full[self.cur_decoded_len :]
                if rem:
                    d.reasoning_content += rem
                    self.thinking_parts.append(rem)
            elif self.state == "text" and self.cur_block_ids:
                full = self.tokenizer.decode(self.cur_block_ids, skip_special_tokens=False)
                rem = full[self.cur_decoded_len :]
                if rem:
                    d.content += rem
                    self.text_parts.append(rem)
            self.state = "idle"
            self.header_ids.clear()
            self.cur_block_ids.clear()
            self.cur_decoded_len = 0
            return d

        if self.state == "header":
            self.header_ids.append(token_id)
            return d

        if self.state == "thinking":
            piece = self._decode_incremental(token_id)
            if piece:
                d.reasoning_content += piece
                self.thinking_parts.append(piece)
            return d

        if self.state == "text":
            piece = self._decode_incremental(token_id)
            if piece:
                d.content += piece
                self.text_parts.append(piece)
            return d

        if self.state == "tool_json":
            self.cur_block_ids.append(token_id)
            return d

        # Fallback: model emitted text without explicit content tag
        piece = self._decode_incremental(token_id)
        if piece:
            d.content += piece
            self.text_parts.append(piece)
        return d

    def flush_on_length(self) -> StreamDelta:
        d = StreamDelta(finish_reason="length")
        if self.state == "thinking" and self.cur_block_ids:
            full = self.tokenizer.decode(self.cur_block_ids, skip_special_tokens=False)
            rem = full[self.cur_decoded_len :]
            if rem:
                d.reasoning_content = rem
                self.thinking_parts.append(rem)
        elif self.state == "text" and self.cur_block_ids:
            full = self.tokenizer.decode(self.cur_block_ids, skip_special_tokens=False)
            rem = full[self.cur_decoded_len :]
            if rem:
                d.content = rem
                self.text_parts.append(rem)
        return d
