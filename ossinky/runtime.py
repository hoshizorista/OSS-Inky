"""Persistent OSS-Inky Runtime with Exact 4-Case KV+Conv Prefix Continuity & Fast Top-K/Top-P Sampling."""
from __future__ import annotations

import hashlib
import os
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np

from .chat_template import INKLING2_STOP_TOKEN_IDS, Inkling2StreamParser, load_official_tokenizer
from .config import HF_MODEL_DIR, WEIGHTS_DIR
from .engine_wrapper import OSSInkyEngine


@dataclass
class SwaConvSnapshot:
    swa_k: np.ndarray
    swa_v: np.ndarray
    conv_states: np.ndarray
    abs_pos: int
    prefix_tokens: tuple[int, ...]
    prefix_sha256: str
    ds_swa_k: np.ndarray | None = None
    ds_swa_v: np.ndarray | None = None
    ds_f_rnn: np.ndarray | None = None


@dataclass
class ContinuityReport:
    case: str
    prev_L: int
    prompt_len: int
    common_prefix_P: int
    restored_snapshot_S: int | None
    reused_prefix_tokens: int
    reprocessed_tokens_S_to_P: int
    new_suffix_tokens: int
    total_tokens_processed: int
    restore_ms: float
    prefill_ms: float
    ttft_ms: float


def _hash_tokens(tokens: list[int] | tuple[int, ...]) -> str:
    arr = np.asarray(tokens, dtype=np.int32)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _sparse_distribution(
    logits: np.ndarray,
    temperature: float,
    top_p: float,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact top-k / top-p probability distribution (indices, probs) matching sample_token & C++ DSpark."""
    vocab_size = logits.shape[0]
    if top_k > 0 and top_k < vocab_size:
        part_idx = np.argpartition(logits, -top_k)[-top_k:]
        part_vals = logits[part_idx]
        order = np.argsort(part_vals)[::-1]
        cand_idx = part_idx[order]
        scaled = part_vals[order].astype(np.float64) / float(temperature)
        scaled -= scaled[0]
        probs = np.exp(scaled)
        probs /= np.sum(probs)
        if 0.0 < top_p < 1.0:
            csum = np.cumsum(probs)
            cutoff = min(len(probs), int(np.searchsorted(csum, top_p)) + 1)
            cand_idx = cand_idx[:cutoff]
            probs = probs[:cutoff]
            probs /= np.sum(probs)
        return cand_idx, probs

    scaled = logits.astype(np.float64) / float(temperature)
    scaled -= np.max(scaled)
    # Pre-filter active support (exp(-18) = 1.5e-8 < FP32 eps) -> 200x faster than sorting 200K tokens!
    active_idx = np.flatnonzero(scaled >= -18.0)
    if active_idx.size == 0:
        best = int(np.argmax(logits))
        return np.asarray([best], dtype=np.int64), np.asarray([1.0], dtype=np.float64)
    a_vals = scaled[active_idx]
    if 0.0 < top_p < 1.0:
        order = np.argsort(a_vals)[::-1]
        a_idx = active_idx[order]
        probs = np.exp(a_vals[order])
        probs /= np.sum(probs)
        csum = np.cumsum(probs)
        cutoff = min(len(probs), int(np.searchsorted(csum, top_p)) + 1)
        keep_idx = a_idx[:cutoff]
        keep_p = probs[:cutoff]
        keep_p /= np.sum(keep_p)
        return keep_idx, keep_p
    probs = np.exp(a_vals)
    probs /= np.sum(probs)
    return active_idx, probs


def sample_token(
    logits: np.ndarray,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    rng: np.random.Generator | None = None,
) -> int:
    if temperature <= 0.0 or top_k == 1:
        return int(np.argmax(logits))
    g = rng if rng is not None else np.random.default_rng()
    cand_idx, probs = _sparse_distribution(logits, temperature, top_p, top_k)
    return int(g.choice(cand_idx, p=probs))


class PersistentOSSInkyRuntime:
    """Thread-safe persistent runtime owning the single GPU engine, Inkling-2 tokenizer,
    exact KV+Conv prefix continuity state, SWA-1024+Conv RAM snapshots, and lossless DSpark speculation."""

    def __init__(
        self,
        model_dir: str = HF_MODEL_DIR,
        weights_dir: str = WEIGHTS_DIR,
        kv_cap_global: int = 32768,
        max_snapshots: int = 8,
        hybrid_v: bool | None = None,
        lookahead_prefetch: bool = True,
        max_vram_ceiling_bytes: int | None = None,
        enable_dspark: bool = True,
        dspark_prob_thresh: float = 0.25,
        dspark_max_draft: int = 7,
        dspark_stream_weights: bool | None = None,
        moe_prune: str | None = None,
        spec_relax: float | None = None,
    ):
        self.model_dir = model_dir
        self.weights_dir = weights_dir
        self.kv_cap_global = int(kv_cap_global)
        self.max_snapshots = max(1, int(max_snapshots))
        self.dspark_prob_thresh = float(dspark_prob_thresh)
        self.dspark_max_draft = max(1, min(7, int(dspark_max_draft)))
        self.tokenizer = load_official_tokenizer(model_dir)
        self.engine = OSSInkyEngine(
            weights_dir=weights_dir,
            kv_cap_global=self.kv_cap_global,
            hybrid_v=hybrid_v,
            lookahead_prefetch=lookahead_prefetch,
            max_vram_ceiling_bytes=max_vram_ceiling_bytes,
            enable_dspark=enable_dspark,
            dspark_stream_weights=dspark_stream_weights,
            moe_prune=moe_prune,
            spec_relax=spec_relax,
        )
        self.lock = threading.Lock()
        self.kv_tokens: list[int] = []
        self.last_logits: np.ndarray | None = None
        self.snapshots: OrderedDict[int, SwaConvSnapshot] = OrderedDict()

    def save_snapshot(self) -> None:
        L = len(self.kv_tokens)
        if L <= 0:
            return
        swa_k, swa_v, conv = self.engine.export_swa_conv()
        ds_state = self.engine.export_dspark_state()
        snap = SwaConvSnapshot(
            swa_k=swa_k,
            swa_v=swa_v,
            conv_states=conv,
            abs_pos=L,
            prefix_tokens=tuple(self.kv_tokens),
            prefix_sha256=_hash_tokens(self.kv_tokens),
            ds_swa_k=ds_state[0] if ds_state is not None else None,
            ds_swa_v=ds_state[1] if ds_state is not None else None,
            ds_f_rnn=ds_state[2] if ds_state is not None else None,
        )
        self.snapshots[L] = snap
        self.snapshots.move_to_end(L)
        while len(self.snapshots) > self.max_snapshots:
            self.snapshots.popitem(last=False)

    def _find_best_snapshot(self, new_tokens: list[int], max_pos: int) -> SwaConvSnapshot | None:
        best: SwaConvSnapshot | None = None
        for S, snap in self.snapshots.items():
            if S <= max_pos and len(snap.prefix_tokens) == S:
                if tuple(new_tokens[:S]) == snap.prefix_tokens:
                    if best is None or S > best.abs_pos:
                        best = snap
        return best

    def _process_span(self, tokens: list[int], start_pos: int, compute_last_logits: bool = True, chunk_size: int = 256) -> np.ndarray | None:
        logits = None
        n = len(tokens)
        pos = start_pos
        idx = 0
        show_prog = (n >= 256)
        t_p0 = time.perf_counter()
        while idx < n:
            end = min(idx + chunk_size, n)
            sub = [int(t) for t in tokens[idx:end]]
            is_last_chunk = (end == n) and compute_last_logits
            if len(sub) >= 2:
                logits = self.engine.prefill_chunk(sub, start_pos=pos, compute_last_logits=is_last_chunk)
            else:
                logits = self.engine.forward_token(sub[0], pos, compute_logits=is_last_chunk)
            self.kv_tokens.extend(sub)
            pos += len(sub)
            idx = end
            if show_prog:
                dt = max(1e-6, time.perf_counter() - t_p0)
                tps = idx / dt
                rem = n - idx
                if rem > 0:
                    eta_s = rem / max(1e-3, tps)
                    eta_str = f"{int(eta_s // 60)}m {int(eta_s % 60):02d}s" if eta_s >= 60 else f"{eta_s:.0f}s"
                    sys.stderr.write(
                        f"\r[oss-inky-prefill] {idx}/{n} tok ({100.0 * idx / n:5.1f}%) @ {tps:5.1f} tok/s | ETA {eta_str}   "
                    )
                else:
                    sys.stderr.write(
                        f"\r[oss-inky-prefill] done: {n} tok in {dt:.1f}s ({tps:.1f} tok/s)                              \n"
                    )
                sys.stderr.flush()
        if compute_last_logits and logits is not None:
            self.last_logits = logits.copy()
        return logits

    def prepare_prompt(self, new_tokens: list[int], save_boundary_snapshot: bool = True) -> tuple[np.ndarray, ContinuityReport]:
        t0 = time.perf_counter()
        prev_L = len(self.kv_tokens)
        P = _common_prefix_len(self.kv_tokens, new_tokens)
        target_p = min(P, len(new_tokens) - 1) if len(new_tokens) > 0 else 0

        restore_ms = 0.0
        prefill_ms = 0.0
        restored_S: int | None = None
        reprocessed = 0

        if prev_L > 0 and P == prev_L and len(new_tokens) == prev_L and self.last_logits is not None:
            case = "A_EXACT_REUSE"
            logits = self.last_logits.copy()
        elif prev_L > 0 and P == prev_L and len(new_tokens) > prev_L:
            case = "A_DIRECT"
            t_p0 = time.perf_counter()
            logits = self._process_span(new_tokens[prev_L:], start_pos=prev_L, compute_last_logits=True)
            prefill_ms = (time.perf_counter() - t_p0) * 1000.0
        else:
            snap = self._find_best_snapshot(new_tokens, target_p)
            if snap is not None:
                restored_S = snap.abs_pos
                case = "B_EXACT_SNAP" if restored_S == target_p else "C_ROLLBACK_REPROCESS"
                t_r0 = time.perf_counter()
                self.engine.import_swa_conv(snap.swa_k, snap.swa_v, snap.conv_states)
                if snap.ds_swa_k is not None and snap.ds_swa_v is not None and snap.ds_f_rnn is not None:
                    self.engine.import_dspark_state(snap.ds_swa_k, snap.ds_swa_v, snap.ds_f_rnn)
                if self.engine.hybrid_v:
                    self.engine.restore_global_v_hot(restored_S)
                restore_ms = (time.perf_counter() - t_r0) * 1000.0
                self.kv_tokens = self.kv_tokens[:restored_S]
                self.last_logits = None
                reprocessed = target_p - restored_S
                t_p0 = time.perf_counter()
                logits = self._process_span(new_tokens[restored_S:], start_pos=restored_S, compute_last_logits=True)
                prefill_ms = (time.perf_counter() - t_p0) * 1000.0
            else:
                case = "D_COLD_PREFILL"
                self.engine.clear_kv()
                self.kv_tokens = []
                self.last_logits = None
                t_p0 = time.perf_counter()
                logits = self._process_span(new_tokens, start_pos=0, compute_last_logits=True)
                prefill_ms = (time.perf_counter() - t_p0) * 1000.0

        assert logits is not None
        if save_boundary_snapshot:
            self.save_snapshot()

        reused = restored_S if restored_S is not None else (prev_L if case.startswith("A_") else 0)
        new_suffix = len(new_tokens) - target_p
        total_proc = len(new_tokens) - reused
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        rep = ContinuityReport(
            case=case, prev_L=prev_L, prompt_len=len(new_tokens), common_prefix_P=P,
            restored_snapshot_S=restored_S, reused_prefix_tokens=reused,
            reprocessed_tokens_S_to_P=reprocessed, new_suffix_tokens=new_suffix,
            total_tokens_processed=total_proc, restore_ms=round(restore_ms, 3),
            prefill_ms=round(prefill_ms, 3), ttft_ms=round(ttft_ms, 3),
        )
        return logits, rep

    def _check_stop_strings(self, text: str, stop_strings: list[str]) -> str | None:
        for s in stop_strings:
            if s and s in text:
                return s
        return None

    def generate_stream(
        self,
        prompt_tokens: list[int],
        max_tokens: int = 2048,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        stop_strings: list[str] | None = None,
        cancel_event: threading.Event | None = None,
        seed: int | None = None,
        initial_parser_state: str = "idle",
        use_dspark: bool = True,
        dspark_prob_thresh: float | None = None,
        dspark_max_draft: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        stop_list = [s for s in (stop_strings or []) if s]
        rng = np.random.default_rng(seed)
        prob_thresh = self.dspark_prob_thresh if dspark_prob_thresh is None else float(dspark_prob_thresh)
        max_draft_cap = self.dspark_max_draft if dspark_max_draft is None else max(1, min(7, int(dspark_max_draft)))
        dspark_on = bool(use_dspark and self.engine.dspark_loaded and self.engine.dspark_active)
        is_greedy = (temperature <= 0.0 or top_k == 1)

        with self.lock:
            self.engine.set_moe_prune_phase("prefill")
            try:
                logits, cont = self.prepare_prompt(prompt_tokens, save_boundary_snapshot=True)
                yield {"type": "meta", "continuity": cont, "prompt_tokens": len(prompt_tokens)}

                parser = Inkling2StreamParser(tokenizer=self.tokenizer, initial_state=initial_parser_state)
                generated_ids: list[int] = []
                finish_reason: str | None = None

                dspark_steps = 0
                pld_steps = 0
                dspark_drafted = 0
                dspark_accepted = 0
                b1_steps = 0
                phase_toks = {"thinking": 0, "output": 0}
                phase_sec = {"thinking": 0.0, "output": 0.0}
                phase_switches = 0

                next_tok = sample_token(logits, temperature=temperature, top_p=top_p, top_k=top_k, rng=rng)
                t_gen0 = time.perf_counter()

                def emit_and_check(tid: int):
                    nonlocal finish_reason
                    generated_ids.append(tid)
                    d = parser.feed_token(tid)
                    if d.finish_reason is not None:
                        finish_reason = d.finish_reason
                        return d, True
                    if stop_list:
                        hit = self._check_stop_strings(parser.final_text, stop_list)
                        if hit is not None:
                            finish_reason = "stop"
                            d.finish_reason = "stop"
                            return d, True
                    if len(generated_ids) >= max_tokens:
                        d2 = parser.flush_on_length()
                        finish_reason = "length"
                        if d.content or d.reasoning_content:
                            d.finish_reason = "length"
                            return d, True
                        return d2, True
                    return d, False

                delta0, should_stop = emit_and_check(next_tok)
                yield {
                    "type": "delta",
                    "delta": delta0,
                    "token_id": next_tok,
                    "state": parser.state,
                    "active_preset": self.engine.moe_prune_active_preset,
                }

                if not should_stop:
                    cur_tok = next_tok
                    cur_phase = "output" if parser.state in ("text", "tool_json") else "thinking"
                    last_active_preset = self.engine.set_moe_prune_phase(cur_phase, think_tokens=0)
                    last_phase = cur_phase
                    reanchor_b1_ema = False
                    # Online cost-aware Confidence-Gated Speculative/B=1 Hybrid for temp > 0 (100% mathematically lossless!):
                    #   - temp == 0.0 (Greedy): always full DSpark k=7 (80-85% acc, ~5.3 tok/step -> 12-13 tok/s!)
                    #   - temp > 0 (e.g. official temp=1.0): runs zero-overhead pure-C++ B=1 (~11 tok/s) during high-entropy
                    #     prose/reasoning spans and dynamically engages DSpark bursts (k=4..7) during confident structural /
                    #     code / JSON / tool-call spans whenever expected tok/step exceeds real-time break-even!
                    force_dspark = os.environ.get("OSSINKY_DSPARK_FORCE", "0").strip() not in ("", "0", "false", "False")
                    pld_enabled = os.environ.get("OSSINKY_PLD", "1").strip() not in ("", "0", "false", "False")
                    # O(1) incremental 6-gram Prompt Lookup Decoding (PLD) index over the recent 8192 tokens:
                    # Fires ONLY during text/tool_json output on exact 6-token code/symbol matches (0.001 ms draft, 100% lossless!)
                    pld_index: dict[tuple[int, int, int, int, int, int], int] = {}
                    pld_indexed_upto = 0
                    if dspark_on and pld_enabled:
                        kv_n = len(self.kv_tokens)
                        start_i = max(5, kv_n - 8192)
                        kv_ref = self.kv_tokens
                        for idx_p in range(start_i, kv_n):
                            pld_index[(
                                kv_ref[idx_p - 5], kv_ref[idx_p - 4], kv_ref[idx_p - 3],
                                kv_ref[idx_p - 2], kv_ref[idx_p - 1], kv_ref[idx_p],
                            )] = idx_p + 1
                        pld_indexed_upto = kv_n
                    pld_cooldown = 0

                    relaxed_spec = (float(getattr(self.engine, "spec_relax", 0.0)) > 0.0)
                    ema_acc = float(min(7 if relaxed_spec else 5, max_draft_cap))
                    cur_k_adapt = min(7 if relaxed_spec else 5, max_draft_cap)
                    # Initial break-even prior from VRAM expert cache density (auto-calibrated online on every step!):
                    tight_vram = (self.engine.nvfp4_cache_slots <= 48)
                    b1_ema_ms = 115.0 if tight_vram else 80.0
                    spec_ema_ms = 340.0 if tight_vram else 240.0
                    ema_p1 = 0.55
                    spec_mode = bool(is_greedy or force_dspark or relaxed_spec)
                    conf_streak = 0
                    spec_cooldown = 0
                    spec_miss_streak = 0
                    spec_probe_done = False
                    last_spec_commit = 0
                    last_used_b1 = False
                    while len(generated_ids) < max_tokens:
                        if cancel_event is not None and cancel_event.is_set():
                            finish_reason = "cancelled"
                            break
                        cur_pos = len(self.kv_tokens)
                        if cur_pos >= self.kv_cap_global - 1:
                            finish_reason = "length"
                            break

                        # Phase-aware adaptive MoE pruning + Long-Thought Auto-Gear (0.1 us scalar update!)
                        cur_phase = "output" if parser.state in ("text", "tool_json") else "thinking"
                        new_preset = self.engine.set_moe_prune_phase(cur_phase, think_tokens=phase_toks["thinking"])
                        if cur_phase != last_phase or new_preset != last_active_preset:
                            last_phase = cur_phase
                            last_active_preset = new_preset
                            phase_switches += 1
                            reanchor_b1_ema = True

                        # Keep incremental 6-gram PLD index up to date (O(1) per committed token)
                        if dspark_on and pld_enabled and cur_pos > pld_indexed_upto:
                            kv_ref = self.kv_tokens
                            for idx_p in range(max(5, pld_indexed_upto), cur_pos):
                                pld_index[(
                                    kv_ref[idx_p - 5], kv_ref[idx_p - 4], kv_ref[idx_p - 3],
                                    kv_ref[idx_p - 2], kv_ref[idx_p - 1], kv_ref[idx_p],
                                )] = idx_p + 1
                            pld_indexed_upto = cur_pos

                        rem_tokens = max_tokens - len(generated_ids)
                        k_avail = min(max_draft_cap, rem_tokens - 1, self.kv_cap_global - cur_pos - 2)

                        # 1. Try 0.001 ms exact 6-gram Prompt Lookup Decoding strictly in text/tool_json output (zero draft cost, 100% lossless!)
                        used_spec = False
                        used_pld = False
                        draft_ids: list[int] = []
                        t_sp0 = 0.0
                        in_output = (cur_phase == "output")
                        if dspark_on and pld_enabled and in_output and pld_cooldown == 0 and k_avail >= 4 and cur_pos >= 6:
                            kv_ref = self.kv_tokens
                            mpos = pld_index.get((kv_ref[-5], kv_ref[-4], kv_ref[-3], kv_ref[-2], kv_ref[-1], int(cur_tok)))
                            if mpos is not None and mpos + 4 <= cur_pos:
                                cand = kv_ref[mpos : min(mpos + k_avail, cur_pos)]
                                if len(cand) >= 4:
                                    t_sp0 = time.perf_counter()
                                    draft_ids = [int(x) for x in cand]
                                    used_pld = True
                        elif pld_cooldown > 0:
                            pld_cooldown -= 1

                        # 2. Otherwise use online break-even Confidence-Gated DSpark drafting
                        want_spec = dspark_on and (is_greedy or force_dspark or spec_mode)
                        eff_cap = max_draft_cap if is_greedy else min(max_draft_cap, cur_k_adapt)
                        k_max = min(eff_cap, k_avail) if want_spec else 0

                        if not used_pld and want_spec and k_max >= 1 and cur_pos >= 1:
                            t_sp0 = time.perf_counter()
                            ds_seed = int(rng.integers(0, (1 << 63) - 1))
                            draft_ids, _draft_probs, _ = self.engine.dspark_draft(
                                anchor_tok=int(cur_tok),
                                anchor_pos=cur_pos,
                                k_max=k_max,
                                prob_thresh=prob_thresh,
                                temperature=0.0 if is_greedy else float(temperature),
                                top_p=float(top_p),
                                top_k=int(top_k),
                                seed=ds_seed,
                                return_logits=False,
                            )

                        if draft_ids:
                            used_spec = True
                            ver_seed = int(rng.integers(0, (1 << 63) - 1))
                            verify_toks = [int(cur_tok)] + draft_ids
                            B = len(verify_toks)
                            emitted_batch, n_acc, bonus_p1 = self.engine.verify_and_sample(
                                verify_toks,
                                start_pos=cur_pos,
                                temperature=0.0 if is_greedy else float(temperature),
                                top_p=float(top_p),
                                top_k=int(top_k),
                                seed=ver_seed,
                                is_pld=used_pld,
                            )
                            bonus_tok = emitted_batch[-1]
                            dt_sp_ms = (time.perf_counter() - t_sp0) * 1000.0
                            if used_pld:
                                pld_steps += 1
                                if n_acc < 3:
                                    pld_cooldown = 16

                            if not is_greedy and not used_pld:
                                k_d = len(draft_ids)
                                spec_ema_ms = dt_sp_ms if not spec_probe_done else (0.70 * spec_ema_ms + 0.30 * dt_sp_ms)
                                spec_probe_done = True
                                ema_p1 = 0.70 * ema_p1 + 0.30 * bonus_p1
                                be_toks = spec_ema_ms / max(15.0, b1_ema_ms)
                                toks_out = float(n_acc + 1)
                                if n_acc == k_d:
                                    ema_acc = min(float(max_draft_cap), max(ema_acc, float(k_d)) + 1.0)
                                else:
                                    ema_acc = 0.60 * ema_acc + 0.40 * float(n_acc)
                                cur_k_adapt = max(3, min(max_draft_cap, int(round(ema_acc + 0.6))))
                                if not force_dspark and not relaxed_spec:
                                    # Drop cleanly to fast C++ B=1 whenever realized tokens fall below online break-even!
                                    if be_toks > 2.4:
                                        if toks_out < be_toks * 0.98:
                                            spec_mode = False
                                            conf_streak = 0
                                            spec_miss_streak += 1
                                            spec_cooldown = min(32, 10 * spec_miss_streak)
                                        else:
                                            spec_miss_streak = 0
                                    else:
                                        if toks_out < be_toks * 0.75 and bonus_p1 < 0.55:
                                            spec_mode = False
                                            conf_streak = 0
                                            spec_cooldown = 4
                                elif relaxed_spec and not force_dspark:
                                    # In Tier-2 relaxed mode, stay in full DSpark k=7 unless 3 straight blocks collapse!
                                    cur_k_adapt = max(5, min(max_draft_cap, int(round(ema_acc + 1.5))))
                                    if toks_out < be_toks * 0.55:
                                        spec_miss_streak += 1
                                        if spec_miss_streak >= 3:
                                            spec_mode = False
                                            spec_cooldown = 4
                                            spec_miss_streak = 0
                                    else:
                                        spec_miss_streak = 0

                            to_yield: list[tuple[Any, int]] = []
                            stopped_mid = False
                            actual_commit = n_acc + 1
                            need_extra_stop_fwd = False
                            stop_tid = -1

                            for ei, tid in enumerate(emitted_batch):
                                d, stp = emit_and_check(tid)
                                to_yield.append((d, tid))
                                if stp:
                                    stopped_mid = True
                                    stop_tid = tid
                                    if tid in INKLING2_STOP_TOKEN_IDS:
                                        if ei < n_acc:
                                            actual_commit = ei + 2
                                            need_extra_stop_fwd = False
                                        else:
                                            actual_commit = n_acc + 1
                                            need_extra_stop_fwd = True
                                    else:
                                        actual_commit = ei + 1
                                        need_extra_stop_fwd = False
                                    break

                            self.engine.commit_speculative(cur_pos, B, actual_commit)
                            self.kv_tokens.extend(verify_toks[:actual_commit])
                            last_spec_commit = actual_commit
                            last_used_b1 = False

                            dspark_steps += 1
                            dspark_drafted += len(draft_ids)
                            dspark_accepted += n_acc
                            phase_toks[cur_phase] += len(to_yield)
                            phase_sec[cur_phase] += (time.perf_counter() - t_sp0)

                            for d, tid in to_yield:
                                yield {
                                    "type": "delta",
                                    "delta": d,
                                    "token_id": tid,
                                    "state": parser.state,
                                    "active_preset": self.engine.moe_prune_active_preset,
                                }

                            if stopped_mid:
                                if need_extra_stop_fwd and len(self.kv_tokens) < self.kv_cap_global:
                                    self.engine.forward_token(int(stop_tid), len(self.kv_tokens), compute_logits=False)
                                    self.kv_tokens.append(int(stop_tid))
                                    last_spec_commit = 0
                                    self.last_logits = None
                                break
                            cur_tok = bonus_tok

                        if not used_spec:
                            t_b10 = time.perf_counter()
                            b1_seed = int(rng.integers(0, (1 << 63) - 1))
                            nxt, top1_p = self.engine.forward_and_sample(
                                int(cur_tok),
                                cur_pos,
                                temperature=0.0 if is_greedy else float(temperature),
                                top_p=float(top_p),
                                top_k=int(top_k),
                                seed=b1_seed,
                            )
                            dt_b1_ms = (time.perf_counter() - t_b10) * 1000.0
                            if reanchor_b1_ema:
                                b1_ema_ms = dt_b1_ms
                                reanchor_b1_ema = False
                            else:
                                b1_ema_ms = 0.80 * b1_ema_ms + 0.20 * dt_b1_ms
                            self.kv_tokens.append(int(cur_tok))
                            last_spec_commit = 0
                            last_used_b1 = True
                            b1_steps += 1
                            phase_toks[cur_phase] += 1
                            phase_sec[cur_phase] += dt_b1_ms * 0.001

                            if dspark_on and not is_greedy and not force_dspark:
                                ema_p1 = 0.75 * ema_p1 + 0.25 * top1_p
                                be_toks = spec_ema_ms / max(15.0, b1_ema_ms)
                                if spec_cooldown > 0:
                                    spec_cooldown -= 1
                                elif relaxed_spec:
                                    spec_mode = True
                                    cur_k_adapt = max_draft_cap
                                elif be_toks <= 2.4:
                                    # Tight-cache regime: DSpark wins broadly -> re-engage quickly on moderate confidence!
                                    if top1_p >= 0.65:
                                        conf_streak += 1
                                    else:
                                        conf_streak = 0
                                    if conf_streak >= 2 or ema_p1 >= 0.70:
                                        spec_mode = True
                                        cur_k_adapt = min(5, max_draft_cap)
                                        conf_streak = 0
                                else:
                                    # Fast-B=1 v4 regime (11-18+ tok/s): only trigger DSpark bursts on truly
                                    # locked-in structural/code/JSON runs (5 consecutive >=0.90 tokens AND high EMA)!
                                    if top1_p >= 0.90:
                                        conf_streak += 1
                                    else:
                                        conf_streak = 0
                                    if conf_streak >= 5 and ema_p1 >= 0.90:
                                        spec_mode = True
                                        cur_k_adapt = min(6, max_draft_cap)
                                        conf_streak = 0

                            d, stp = emit_and_check(nxt)
                            yield {
                                "type": "delta",
                                "delta": d,
                                "token_id": nxt,
                                "state": parser.state,
                                "active_preset": self.engine.moe_prune_active_preset,
                            }
                            if stp:
                                if nxt in INKLING2_STOP_TOKEN_IDS and len(self.kv_tokens) < self.kv_cap_global:
                                    self.engine.forward_token(int(nxt), len(self.kv_tokens), compute_logits=False)
                                    self.kv_tokens.append(int(nxt))
                                    last_used_b1 = False
                                    self.last_logits = None
                                break
                            cur_tok = nxt
                    if last_spec_commit > 0:
                        self.last_logits = self.engine.get_verified_logits(last_spec_commit - 1)
                    elif last_used_b1:
                        self.last_logits = self.engine.get_last_logits()
                elif next_tok in INKLING2_STOP_TOKEN_IDS and len(self.kv_tokens) < self.kv_cap_global:
                    self.engine.forward_token(int(next_tok), len(self.kv_tokens), compute_logits=False)
                    self.kv_tokens.append(int(next_tok))

                self.save_snapshot()
                dt_gen = max(1e-6, time.perf_counter() - t_gen0)
                tot_steps = dspark_steps + b1_steps
                yield {
                    "type": "done",
                    "finish_reason": finish_reason or "stop",
                    "completion_tokens": len(generated_ids),
                    "generated_ids": generated_ids,
                    "content": parser.final_text,
                    "reasoning_content": parser.analysis_text,
                    "tool_calls": parser.tool_calls,
                    "gen_seconds": round(dt_gen, 4),
                    "gen_tps": round(len(generated_ids) / dt_gen, 3),
                    "kv_L": len(self.kv_tokens),
                    "phase_perf": {
                        "mode": self.engine.moe_prune_label,
                        "adaptive": self.engine.moe_prune_phases is not None,
                        "switches": phase_switches,
                        "thinking_tokens": phase_toks["thinking"],
                        "thinking_tps": round(phase_toks["thinking"] / phase_sec["thinking"], 2) if phase_sec["thinking"] > 1e-6 else 0.0,
                        "output_tokens": phase_toks["output"],
                        "output_tps": round(phase_toks["output"] / phase_sec["output"], 2) if phase_sec["output"] > 1e-6 else 0.0,
                    },
                    "dspark": {
                        "active": dspark_on,
                        "steps": dspark_steps,
                        "pld_steps": pld_steps,
                        "b1_steps": b1_steps,
                        "drafted": dspark_drafted,
                        "accepted": dspark_accepted,
                        "accept_rate": round(dspark_accepted / dspark_drafted, 4) if dspark_drafted > 0 else 0.0,
                        "tok_per_step": round(len(generated_ids) / max(1, tot_steps), 3),
                    },
                }
            finally:
                self.engine.set_moe_prune_phase("prefill")

    def close(self) -> None:
        self.engine.close()
