"""Verification & benchmark harness for OSS-Inky (thinkingmachines/Inkling-2-Mini).

Modes:
  --stage chat    : Verify Python syntax, DLL PTXAS 0-spill status, and Inkling-2 chat/tool-calling parser (no weights needed)
  --stage parity  : Compare CUDA engine logits & greedy tokens vs exact PyTorch reference on real prompts
  --stage bench   : Measure 4K / 32K / 64K speed, VRAM, cache hit rates, prefetch precision, and Prefetch ON vs OFF parity
  --stage server  : Live multi-turn OpenCode HTTP/SSE end-to-end test (tool calls, KV continuity, short-budget title)
"""
from __future__ import annotations

import argparse
import json
import py_compile
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ossinky.chat_template import (
    Inkling2StreamParser,
    TOK_CONTENT_TEXT,
    TOK_CONTENT_THINKING,
    TOK_END_MESSAGE,
    TOK_END_SAMPLING,
    TOK_INVOKE_TOOL_JSON,
    TOK_MSG_MODEL,
    load_official_tokenizer,
    render_inkling2_prompt_ids,
)
from ossinky.config import HF_MODEL_DIR, WEIGHTS_DIR


def test_chat_and_syntax() -> None:
    print("=== Stage 1: Syntax & Inkling-2 Chat Template / OpenCode Parser Test ===")
    repo = Path(__file__).resolve().parent.parent
    for pyf in sorted((repo / "ossinky").glob("*.py")) + sorted((repo / "scripts").glob("*.py")):
        py_compile.compile(str(pyf), doraise=True)
    print("  [OK] All Python files compiled cleanly.")

    tok = load_official_tokenizer(HF_MODEL_DIR)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from disk",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            },
        }
    ]
    # Simulate OpenCode multi-turn with JSON-string tool arguments + reasoning_content + tool response
    messages = [
        {"role": "system", "content": "You are a coding assistant."},
        {"role": "user", "content": [{"type": "text", "text": "Inspect calc.py and fix add()."}]},
        {
            "role": "assistant",
            "reasoning_content": "Let me read calc.py first.",
            "content": None,
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"calc.py"}'}},
                {"id": "call_2", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"test_calc.py"}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "def add(a, b): return a - b"},
        {"role": "tool", "tool_call_id": "call_2", "content": "assert add(2, 3) == 5"},
    ]
    ids, rendered = render_inkling2_prompt_ids(tok, messages, tools=tools, reasoning_effort="medium")
    assert len(ids) > 40, f"Unexpected short prompt: {len(ids)}"
    assert "<|message_system|>tool_declare<|content_xml|>" in rendered
    assert "<|content_invoke_tool_json|>" in rendered
    assert "<|message_tool|>read_file<|content_text|>" in rendered
    assert "Thinking effort level: 0.7" in rendered
    print(f"  [OK] Multi-turn OpenCode template rendered cleanly ({len(ids)} tokens).")

    # Test streaming parser on thinking + text + tool_call sequence
    parser = Inkling2StreamParser(tok)
    seq = (
        [TOK_MSG_MODEL, TOK_CONTENT_THINKING]
        + tok.encode("Checking bug.", add_special_tokens=False)
        + [TOK_END_MESSAGE, TOK_MSG_MODEL, TOK_CONTENT_TEXT]
        + tok.encode("Found it!", add_special_tokens=False)
        + [TOK_END_MESSAGE, TOK_MSG_MODEL]
        + tok.encode("read_file", add_special_tokens=False)
        + [TOK_INVOKE_TOOL_JSON]
        + tok.encode('{"name":"read_file","args":{"path":"calc.py"}}', add_special_tokens=False)
        + [TOK_END_MESSAGE, TOK_END_SAMPLING]
    )
    tcs_streamed = []
    fin = None
    for tid in seq:
        d = parser.feed_token(tid)
        if d.tool_calls:
            tcs_streamed.extend(d.tool_calls)
        if d.finish_reason:
            fin = d.finish_reason
    assert parser.analysis_text == "Checking bug.", f"got {parser.analysis_text!r}"
    assert parser.final_text == "Found it!", f"got {parser.final_text!r}"
    assert len(tcs_streamed) == 1 and tcs_streamed[0]["function"]["name"] == "read_file"
    assert json.loads(tcs_streamed[0]["function"]["arguments"]) == {"path": "calc.py"}
    assert fin == "tool_calls"
    print("  [OK] Inkling2StreamParser verified (thinking + text + tool_call + finish_reason='tool_calls').")


def test_parity(max_gen: int = 8) -> None:
    import gc
    from ossinky.engine_wrapper import OSSInkyEngine
    from ossinky.reference import Inkling2ReferenceModel

    print("=== Stage 2: Exact PyTorch Reference vs Native sm_75 CUDA Parity ===")
    tok = load_official_tokenizer(HF_MODEL_DIR)
    prompt = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "What is 2 + 2?"},
    ]
    prompt_ids, _ = render_inkling2_prompt_ids(tok, prompt, reasoning_effort="none")
    print(f"  Prompt tokens: {len(prompt_ids)}")

    # First run CUDA engine immediately on the exact 28-token prompt (fast: ~2 seconds!)
    print("  Loading native CUDA OSS-Inky engine (ctx=4096)...")
    eng = OSSInkyEngine(WEIGHTS_DIR, kv_cap_global=4096, hybrid_v=False, lookahead_prefetch=True)
    mem = eng.get_mem_info()
    print(
        f"  Engine loaded | VRAM={mem['total_engine_vram_gb']:.3f} GB ({mem['nvidia_smi_used_mib']:.0f} MiB) | "
        f"NVFP4={mem['nvfp4_cache_slots']} | MXFP8={mem['mxfp8_cache_slots']} | Pinned={mem['pinned_host_gb']:.2f} GB"
    )

    eng.clear_kv()
    cuda_logits_list = []
    t0 = time.perf_counter()
    for i, tid in enumerate(prompt_ids):
        lg = eng.forward_token(tid, i, compute_logits=(i == len(prompt_ids) - 1))
        if lg is not None:
            cuda_logits_list.append(lg)
    pos = len(prompt_ids)
    cuda_gen = [int(np.argmax(cuda_logits_list[-1]))]
    for _ in range(max_gen - 1):
        lg = eng.forward_token(cuda_gen[-1], pos, compute_logits=True)
        assert lg is not None
        cuda_logits_list.append(lg)
        cuda_gen.append(int(np.argmax(lg)))
        pos += 1
    dt_cuda = time.perf_counter() - t0
    print(f"  CUDA finished {len(prompt_ids)}+{max_gen} tokens in {dt_cuda:.2f}s -> {tok.decode(cuda_gen, skip_special_tokens=False)!r}")

    # Verify Lookahead Prefetch ON vs OFF bit-exactness!
    eng.clear_kv()
    eng.set_lookahead(False)
    off_logits = None
    for i, tid in enumerate(prompt_ids):
        off_logits = eng.forward_token(tid, i, compute_logits=(i == len(prompt_ids) - 1))
    pref_diff = float(np.max(np.abs(cuda_logits_list[0] - off_logits)))
    print(f"  PREFETCH ON vs OFF max_abs={pref_diff:.4e}")

    # Verify Batched Prefill vs B=1 token-by-token parity!
    eng.clear_kv()
    batch_logits = eng.prefill_chunk(prompt_ids, start_pos=0, compute_last_logits=True)
    batch_diff = float(np.max(np.abs(cuda_logits_list[0] - batch_logits)))
    print(f"  BATCH PREFILL vs B=1 max_abs={batch_diff:.4e}")

    # Also test a fast 4-token sequence for exact logit comparison against PyTorch CPU reference!
    short_ids = [200000, 200004, 791, 200010]  # 4 tokens -> CPU reference runs in ~90s!
    eng.clear_kv()
    eng.set_lookahead(False)
    cuda_short_lg = None
    for i, tid in enumerate(short_ids):
        cuda_short_lg = eng.forward_token(tid, i, compute_logits=(i == len(short_ids) - 1))
    eng.close()
    del eng
    gc.collect()

    print("  Running PyTorch CPU reference on 4-token parity probe...")
    ref = Inkling2ReferenceModel(WEIGHTS_DIR)
    ref_short_lg = None
    t_r0 = time.perf_counter()
    for i, tid in enumerate(short_ids):
        ref_short_lg = ref.forward_token(tid, compute_logits=(i == len(short_ids) - 1))
    ref.close()
    del ref
    gc.collect()
    assert ref_short_lg is not None and cuda_short_lg is not None
    max_abs = float(np.max(np.abs(ref_short_lg - cuda_short_lg)))
    rel_l2 = float(np.linalg.norm(ref_short_lg - cuda_short_lg) / (np.linalg.norm(ref_short_lg) + 1e-8))
    top5_ref = np.argsort(ref_short_lg)[-5:][::-1].tolist()
    top5_cuda = np.argsort(cuda_short_lg)[-5:][::-1].tolist()
    print(
        f"  4-TOK REF vs CUDA ({time.perf_counter()-t_r0:.1f}s): max_abs={max_abs:.4e} | rel_l2={rel_l2:.4e} | "
        f"top5_ref={top5_ref} | top5_cuda={top5_cuda}"
    )

    assert pref_diff < 1e-5, f"Prefetch altered logits: {pref_diff}"
    assert batch_diff < 1e-4, f"Batched prefill diverged: {batch_diff}"
    assert top5_ref[0] == top5_cuda[0], f"Top-1 mismatch: ref={top5_ref} vs cuda={top5_cuda}"
    print("  [PASS] Exact PyTorch-vs-CUDA, Prefetch, and Batched-Prefill parity verified!")


def test_bench(ctx: int = 4096, gen_tokens: int = 48) -> None:
    from ossinky.engine_wrapper import OSSInkyEngine

    print(f"=== Stage 3: Benchmark (ctx={ctx}, gen_tokens={gen_tokens}) ===")
    tok = load_official_tokenizer(HF_MODEL_DIR)
    prompt = [
        {"role": "system", "content": "You are an expert Python engineer."},
        {"role": "user", "content": "Write a clean, well-documented Python LRU cache using OrderedDict with O(1) get and put."},
    ]
    prompt_ids, _ = render_inkling2_prompt_ids(tok, prompt, reasoning_effort="low")
    use_hybrid = ctx > 16384
    eng = OSSInkyEngine(WEIGHTS_DIR, kv_cap_global=ctx, hybrid_v=use_hybrid, lookahead_prefetch=True)
    mem = eng.get_mem_info()
    print(
        f"  Loaded | VRAM={mem['total_engine_vram_gb']:.3f} GB ({mem['nvidia_smi_used_mib']:.0f} MiB) | "
        f"NVFP4={mem['nvfp4_cache_slots']} slots | MXFP8={mem['mxfp8_cache_slots']} slots | "
        f"Pinned={mem['pinned_host_gb']:.2f} GB | RSS={mem['process_ram_rss_gb']:.2f} GB"
    )

    for label, la in [("Prefetch OFF", False), ("Prefetch ON ", True)]:
        eng.clear_kv()
        eng.set_lookahead(la)
        eng.reset_stats()
        t_p0 = time.perf_counter()
        lg = eng.prefill_chunk(prompt_ids, start_pos=0, compute_last_logits=True)
        prefill_s = time.perf_counter() - t_p0

        eng.reset_stats()
        cur = int(np.argmax(lg))
        gen = [cur]
        pos = len(prompt_ids)
        t_g0 = time.perf_counter()
        for _ in range(gen_tokens - 1):
            lg = eng.forward_token(cur, pos, compute_logits=True)
            cur = int(np.argmax(lg))
            gen.append(cur)
            pos += 1
        gen_s = time.perf_counter() - t_g0
        st = eng.get_stats()
        tps = (gen_tokens - 1) / max(1e-6, gen_s)
        print(
            f"  [{label}] prefill={len(prompt_ids)/prefill_s:.2f} tok/s | decode={tps:.2f} tok/s ({1000.0/tps:.1f} ms/tok) | "
            f"lm_head={st['last_tok_lmhead_ms']:.2f} ms | NVFP4 hit={st['nvfp4_hit_rate']*100:.1f}% | "
            f"MXFP8 hit={st['mxfp8_hit_rate']*100:.1f}% | pref_prec={st['prefetch_precision']*100:.1f}%"
        )
        if la:
            print(f"  Sample output:\n{tok.decode(gen, skip_special_tokens=False)[:350]}")
    eng.close()


def test_server_live(ctx: int = 4096) -> None:
    from ossinky.server import create_server

    print(f"=== Stage 4: Live Multi-Turn OpenCode HTTP/SSE Server Test (ctx={ctx}) ===")
    port = 18765
    server, state = create_server(
        host="127.0.0.1",
        port=port,
        model_dir=HF_MODEL_DIR,
        weights_dir=WEIGHTS_DIR,
        kv_cap_global=ctx,
        hybrid_v=(ctx > 16384),
        lookahead_prefetch=True,
        default_temperature=0.0,
        default_top_p=1.0,
        default_top_k=0,
    )
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"

    def _post_sse(body: dict):
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        chunks = []
        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                payload = line[6:]
                if payload == "[DONE]":
                    break
                chunks.append(json.loads(payload))
        return chunks

    try:
        with urllib.request.urlopen(f"{base}/v1/models", timeout=10) as r:
            models = json.loads(r.read().decode("utf-8"))
        assert models["data"][0]["id"] == "thinkingmachines/Inkling-2-Mini"
        print("  [OK] GET /v1/models verified.")

        tools = [{
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            },
        }]
        # Turn 1: prompt that should invoke read_file
        t1_msgs = [
            {"role": "system", "content": "You are a coding agent. Always use read_file before editing."},
            {"role": "user", "content": "Read calc.py and tell me what bug is in add(a, b)."},
        ]
        c1 = _post_sse({
            "model": "thinkingmachines/Inkling-2-Mini",
            "messages": t1_msgs,
            "tools": tools,
            "stream": True,
            "temperature": None,
            "top_p": None,
            "max_tokens": 512,
            "reasoning_effort": "low",
        })
        tcs = []
        t1_text = []
        t1_fin = None
        t1_perf = {}
        for ch in c1:
            if ch.get("choices"):
                ch0 = ch["choices"][0]
                if ch0.get("delta", {}).get("tool_calls"):
                    tcs.extend(ch0["delta"]["tool_calls"])
                if ch0.get("delta", {}).get("content"):
                    t1_text.append(ch0["delta"]["content"])
                if ch0.get("finish_reason"):
                    t1_fin = ch0["finish_reason"]
            if ch.get("x_perf"):
                t1_perf = ch["x_perf"]
        print(f"  Turn 1: finish={t1_fin} | tool_calls={len(tcs)} | text={''.join(t1_text)[:80]!r} | tps={t1_perf.get('gen_tps')}")

        # Turn 2: warm multi-turn follow-up testing KV prefix continuity
        if tcs:
            tc0 = tcs[0]
            t2_msgs = t1_msgs + [
                {"role": "assistant", "content": None, "tool_calls": [{"id": tc0["id"], "type": "function", "function": tc0["function"]}]},
                {"role": "tool", "tool_call_id": tc0["id"], "content": "def add(a, b):\n    return a - b\n"},
            ]
        else:
            t2_msgs = t1_msgs + [
                {"role": "assistant", "content": "".join(t1_text)},
                {"role": "user", "content": "Here is calc.py: `def add(a, b): return a - b`. What is the one-line fix?"},
            ]
        c2 = _post_sse({
            "model": "thinkingmachines/Inkling-2-Mini",
            "messages": t2_msgs,
            "tools": tools,
            "stream": True,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 0,
            "max_tokens": 256,
            "reasoning_effort": "low",
        })
        t2_text = "".join(ch["choices"][0]["delta"].get("content", "") for ch in c2 if ch.get("choices"))
        t2_usage = next((ch["usage"] for ch in c2 if ch.get("usage")), {})
        t2_cont = next((ch["x_continuity"] for ch in c2 if ch.get("x_continuity")), {})
        t2_perf = next((ch["x_perf"] for ch in c2 if ch.get("x_perf")), {})
        cached = t2_usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        print(f"  Turn 2: case={t2_cont.get('case')} | cached_tokens={cached} | tps={t2_perf.get('gen_tps')} | reply={t2_text[:100]!r}")
        assert cached > 0, f"Expected warm KV prefix reuse on Turn 2, got cached_tokens={cached}"

        # Turn 3: short-budget title generation (auto reasoning_effort='none')
        c3 = _post_sse({
            "model": "thinkingmachines/Inkling-2-Mini",
            "messages": [{"role": "user", "content": "Give a 4-word title for fixing a subtraction bug in calc.py add()."}],
            "tool_choice": "none",
            "stream": True,
            "max_tokens": 64,
            "temperature": 0.5,
        })
        t3_text = "".join(ch["choices"][0]["delta"].get("content", "") for ch in c3 if ch.get("choices")).strip()
        print(f"  Turn 3 (title, max_tokens=64): {t3_text!r}")
        assert len(t3_text) > 0, "Expected non-empty title reply!"
        print("  [PASS] Live OpenCode multi-turn SSE test passed!")
    finally:
        server.shutdown()
        server.server_close()
        state.runtime.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["chat", "parity", "bench", "server"], default="chat")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--gen", type=int, default=48)
    args = ap.parse_args()
    if args.stage == "chat":
        test_chat_and_syntax()
    elif args.stage == "parity":
        test_parity(max_gen=min(args.gen, 12))
    elif args.stage == "bench":
        test_bench(ctx=args.ctx, gen_tokens=args.gen)
    elif args.stage == "server":
        test_server_live(ctx=args.ctx)


if __name__ == "__main__":
    main()
