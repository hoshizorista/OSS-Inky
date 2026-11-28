"""Interactive CLI client for OSS-Inky (direct local mode or connected to an OSS-Inky server via --url)."""
from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ossinky.config import HF_MODEL_DIR, HF_MODEL_REPO, WEIGHTS_DIR


def _handle_common_command(user_text: str, messages: list[dict], state: dict) -> tuple[bool, bool]:
    if user_text in ("/quit", "/exit"):
        return True, True
    if user_text == "/reset":
        del messages[1:]
        print("[session reset]")
        return True, False
    if user_text == "/undo":
        if len(messages) >= 3 and messages[-1]["role"] == "assistant":
            del messages[-2:]
            print(f"[branched back to {len(messages)-1} messages]")
        else:
            print("[nothing to undo]")
        return True, False
    if user_text.startswith("/temp "):
        try:
            state["temperature"] = float(user_text.split(maxsplit=1)[1])
            print(f"[temperature = {state['temperature']}]")
        except ValueError:
            print("[usage: /temp 0.8]")
        return True, False
    if user_text.startswith("/top_p "):
        try:
            state["top_p"] = float(user_text.split(maxsplit=1)[1])
            print(f"[top_p = {state['top_p']}]")
        except ValueError:
            print("[usage: /top_p 0.8]")
        return True, False
    if user_text.startswith("/top_k "):
        try:
            state["top_k"] = max(0, int(user_text.split(maxsplit=1)[1]))
            print(f"[top_k = {state['top_k']}]")
        except ValueError:
            print("[usage: /top_k 40]")
        return True, False
    if user_text.startswith("/max "):
        try:
            state["max_tokens"] = int(user_text.split(maxsplit=1)[1])
            print(f"[max_tokens = {state['max_tokens']}]")
        except ValueError:
            print("[usage: /max 1024]")
        return True, False
    if user_text.startswith("/reasoning ") or user_text.startswith("/effort "):
        val = user_text.split(maxsplit=1)[1].strip().lower()
        if val in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
            state["effort"] = val
            print(f"[reasoning_effort = {val}]")
        else:
            print("[usage: /reasoning none|minimal|low|medium|high|xhigh|max]")
        return True, False
    return False, False


def run_cli_direct(args: argparse.Namespace) -> None:
    from ossinky.chat_template import render_inkling2_prompt_ids
    from ossinky.runtime import PersistentOSSInkyRuntime

    use_hybrid = (not args.pure_fp16_kv) and (args.ctx > 16384)
    print(f"Loading OSS-Inky directly (ctx={args.ctx}, hybrid_v={use_hybrid}, dspark={not args.no_dspark}, temp={args.temp})...")
    rt = PersistentOSSInkyRuntime(
        model_dir=args.model_dir,
        weights_dir=args.weights_dir,
        kv_cap_global=args.ctx,
        hybrid_v=use_hybrid,
        enable_dspark=not args.no_dspark,
        dspark_prob_thresh=args.dspark_thresh,
        moe_prune=args.moe_prune,
        spec_relax=args.spec_relax,
    )
    mem = rt.engine.get_mem_info()
    print(
        f"Ready | DSpark={mem['dspark_mode']} (relax={rt.engine.spec_relax:.2f}) | moe_prune={rt.engine.moe_prune_label} | "
        f"VRAM={mem['total_engine_vram_gb']:.3f} GB ({mem['nvidia_smi_used_mib']:.0f} MiB) | "
        f"NVFP4={mem['nvfp4_cache_slots']} slots | MXFP8={mem['mxfp8_cache_slots']} slots | RSS={mem['process_ram_rss_gb']:.2f} GB"
    )
    print("Commands: /reset, /undo, /stats, /temp <v>, /top_p <v>, /top_k <n>, /max <n>, /reasoning <lvl>, /prune <off|balanced|fast|turbo|ultra|smart|smart-exact>, /relax <0..1>, /quit\n")

    state = {
        "temperature": args.temp,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_tokens": args.max_tokens,
        "effort": args.effort,
    }
    messages = [{"role": "system", "content": "You are a concise, expert software engineering assistant."}]

    try:
        while True:
            try:
                user_text = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_text:
                continue
            if user_text == "/stats":
                st = rt.engine.get_stats()
                print(
                    f"[KV L={len(rt.kv_tokens)} | NVFP4 hit={st['nvfp4_hit_rate']*100:.1f}% | "
                    f"MXFP8 hit={st['mxfp8_hit_rate']*100:.1f}% | avg_k={st['avg_active_experts']:.2f}/8 | "
                    f"pref={st['prefetch_precision']*100:.1f}% | VRAM={st['total_vram_gb']:.3f} GB]"
                )
                continue
            if user_text.startswith("/prune "):
                val = user_text.split(None, 1)[1].strip()
                try:
                    rt.engine.set_moe_prune(val)
                    print(f"[moe_prune = {rt.engine.moe_prune_label}]")
                except ValueError as e:
                    print(f"[{e}]")
                continue
            if user_text.startswith("/relax "):
                try:
                    val = float(user_text.split(None, 1)[1].strip())
                    rt.engine.set_spec_relax(val)
                    print(f"[spec_relax = {rt.engine.spec_relax:.2f}]")
                except ValueError:
                    print("[usage: /relax 0.0..1.0]")
                continue
            handled, quit_now = _handle_common_command(user_text, messages, state)
            if quit_now:
                break
            if handled:
                continue

            messages.append({"role": "user", "content": user_text})
            direct_text = (state["effort"] == "none")
            prompt_ids, _ = render_inkling2_prompt_ids(
                rt.tokenizer, messages, reasoning_effort=state["effort"], force_direct_text=direct_text
            )
            in_think = in_text = False
            final_text = ""
            cancel_ev = threading.Event()
            try:
                for ev in rt.generate_stream(
                    prompt_tokens=prompt_ids,
                    max_tokens=state["max_tokens"],
                    temperature=state["temperature"],
                    top_p=state["top_p"],
                    top_k=state["top_k"],
                    cancel_event=cancel_ev,
                    initial_parser_state=("text" if direct_text else "idle"),
                ):
                    if ev["type"] == "meta":
                        c = ev["continuity"]
                        print(f"[KV {c.case}: reused={c.reused_prefix_tokens}, new={c.new_suffix_tokens}, TTFT={c.ttft_ms:.1f} ms]")
                    elif ev["type"] == "delta":
                        d = ev["delta"]
                        if d.reasoning_content and args.show_thinking:
                            if not in_think:
                                sys.stdout.write("\n[thinking] ")
                                in_think = True
                            sys.stdout.write(d.reasoning_content)
                            sys.stdout.flush()
                        if d.content:
                            if not in_text:
                                sys.stdout.write("\nAssistant> ")
                                in_text = True
                            sys.stdout.write(d.content)
                            sys.stdout.flush()
                            final_text += d.content
                    elif ev["type"] == "done":
                        pp = ev.get("phase_perf") or {}
                        p_str = ""
                        if pp.get("thinking_tokens", 0) > 0 or pp.get("output_tokens", 0) > 0:
                            p_str = f" | think={pp.get('thinking_tokens', 0)}t@{pp.get('thinking_tps', 0):.1f} -> out={pp.get('output_tokens', 0)}t@{pp.get('output_tps', 0):.1f}"
                        print(f"\n[done: {ev['completion_tokens']} toks @ {ev['gen_tps']:.2f} tok/s{p_str} | KV L={ev['kv_L']}]")
                        final_text = ev["content"]
            except KeyboardInterrupt:
                cancel_ev.set()
                print("\n[cancelled]")
            messages.append({"role": "assistant", "content": final_text})
    finally:
        rt.close()


def run_cli_http(args: argparse.Namespace) -> None:
    base = args.url.rstrip("/")
    endpoint = base if base.endswith("/v1/chat/completions") else (base + "/chat/completions" if base.endswith("/v1") else base + "/v1/chat/completions")
    state = {"temperature": args.temp, "top_p": args.top_p, "top_k": args.top_k, "max_tokens": args.max_tokens, "effort": args.effort}
    messages = [{"role": "system", "content": "You are a concise, expert software engineering assistant."}]
    print(f"Connected to {endpoint} (temp={state['temperature']}, top_p={state['top_p']}, top_k={state['top_k']}, effort={state['effort']}).")
    print("Commands: /reset, /undo, /temp <v>, /top_p <v>, /top_k <n>, /max <n>, /reasoning <lvl>, /quit\n")

    while True:
        try:
            user_text = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text:
            continue
        handled, quit_now = _handle_common_command(user_text, messages, state)
        if quit_now:
            break
        if handled:
            continue

        messages.append({"role": "user", "content": user_text})
        body = json.dumps({
            "model": HF_MODEL_REPO,
            "messages": messages,
            "stream": True,
            "temperature": state["temperature"],
            "top_p": state["top_p"],
            "top_k": state["top_k"],
            "max_tokens": state["max_tokens"],
            "reasoning_effort": state["effort"],
        }).encode("utf-8")
        req = urllib.request.Request(endpoint, data=body, headers={"Content-Type": "application/json"}, method="POST")

        in_think = in_text = False
        final_parts: list[str] = []
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data: "):
                        continue
                    data_str = line[6:]
                    if data_str == "[DONE]":
                        break
                    obj = json.loads(data_str)
                    if obj.get("choices"):
                        d = obj["choices"][0].get("delta", {})
                        if d.get("reasoning_content") and args.show_thinking:
                            if not in_think:
                                sys.stdout.write("\n[thinking] ")
                                in_think = True
                            sys.stdout.write(d["reasoning_content"])
                            sys.stdout.flush()
                        if d.get("content"):
                            if not in_text:
                                sys.stdout.write("\nAssistant> ")
                                in_text = True
                            sys.stdout.write(d["content"])
                            sys.stdout.flush()
                            final_parts.append(d["content"])
                    if obj.get("x_perf"):
                        xp = obj["x_perf"]
                        xc = obj.get("x_continuity") or {}
                        print(
                            f"\n[done: {xp.get('gen_tps', 0):.2f} tok/s | KV {xc.get('case', '')} "
                            f"reused={xc.get('reused_prefix_tokens', 0)} TTFT={xc.get('ttft_ms', 0):.1f} ms]"
                        )
        except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError, OSError) as exc:
            print(f"\n[connection error] {exc}")
            messages.pop()
            continue
        except KeyboardInterrupt:
            print("\n[cancelled]")
        messages.append({"role": "assistant", "content": "".join(final_parts)})


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive CLI for OSS-Inky (Inkling-2-Mini NVFP4+MXFP8)")
    ap.add_argument("--url", default=None)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--model-dir", default=HF_MODEL_DIR)
    ap.add_argument("--weights-dir", default=WEIGHTS_DIR)
    ap.add_argument("--pure-fp16-kv", action="store_true")
    ap.add_argument("--temp", type=float, default=1.0, help="Sampling temperature (official Inkling-2-Mini default: 1.0)")
    ap.add_argument("--top-p", type=float, default=1.0, help="Nucleus top_p (official default: 1.0)")
    ap.add_argument("--top-k", type=int, default=0, help="Top-k filter (0 = full vocab, official default: 0)")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--show-thinking", action="store_true")
    ap.add_argument("--no-dspark", action="store_true")
    ap.add_argument("--dspark-thresh", type=float, default=0.25)
    ap.add_argument("--no-cpu-moe", action="store_true", help="Disable hybrid AVX2 CPU+GPU MoE offload")
    ap.add_argument("--moe-prune", default=None, help="Opt-in Tier-2 MoE pruning (off|balanced|fast|turbo|ultra|smart|smart-exact|think->out)")
    ap.add_argument("--spec-relax", type=float, default=None, help="Opt-in Tier-2 guarded relaxed speculative verify for temp>0 (0.0..1.0)")
    ap.add_argument("--turbo", action="store_true", help="Opt-in Tier-2 Agent Turbo shortcut (--moe-prune turbo)")
    ap.add_argument("--smart", action="store_true", help="Opt-in phase-aware Smart mode (prefill=off, <|thought|>=balanced, code/tools=turbo)")
    ap.add_argument("--smart-exact", action="store_true", help="Opt-in phase-aware Smart-Exact mode (prefill=off, <|thought|>=off lossless, code/tools=ultra)")
    args = ap.parse_args()
    if args.no_cpu_moe:
        os.environ["OSSINKY_CPU_MOE"] = "0"
    if args.smart_exact and args.moe_prune is None:
        args.moe_prune = "smart-exact"
    elif args.smart and args.moe_prune is None:
        args.moe_prune = "smart"
    elif args.turbo and args.moe_prune is None:
        args.moe_prune = "turbo"

    if args.url:
        run_cli_http(args)
    else:
        run_cli_direct(args)


if __name__ == "__main__":
    main()
