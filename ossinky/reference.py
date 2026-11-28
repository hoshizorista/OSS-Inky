"""Exact pure-PyTorch reference implementation of thinkingmachines/Inkling-2-Mini (text backbone).

Reads directly from OSS-Inky's untouched packed binary format (`compressed/`) and dequantizes ONLY
the 8 selected experts per layer on-the-fly so parity tests run fast on CPU/GPU within 32 GB RAM.
Matches official HuggingFace `transformers/models/inkling2_loop/modeling_inkling2_loop.py` and
`llama.cpp/src/models/inkling2*.cpp` equation-for-equation.
"""
from __future__ import annotations

import math
import mmap
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .config import (
    ATTN_RES_BLOCK_SIZE,
    D_FF,
    D_KV,
    D_MODEL,
    D_Q,
    D_REL,
    EXECUTION_SCHEDULE,
    FINAL_LOGIT_SOFTCAP,
    GQA_GROUP_SIZE,
    HEAD_DIM,
    IS_GLOBAL_PHYS,
    LOG_SCALING_ALPHA,
    LOG_SCALING_N_FLOOR,
    LOOP_CORE_END,
    LOOP_CORE_START,
    MLP_GATE_SOFTCAP,
    MLP_UP_SOFTCAP,
    MXFP8_EXPERT_BYTES,
    MXFP8_FIRST_LAYER,
    MXFP8_W13_BYTES,
    MXFP8_W13_SCALE_BYTES,
    MXFP8_W2_BYTES,
    MXFP8_W2_SCALE_BYTES,
    NUM_EXPERTS,
    NUM_LOGICAL_LAYERS,
    NUM_PHYS_LAYERS,
    NUM_Q_HEADS,
    NUM_KV_HEADS,
    NVFP4_EXPERT_BYTES,
    NVFP4_W13_BYTES,
    NVFP4_W13_SCALE_BYTES,
    NVFP4_W2_BYTES,
    NVFP4_W2_SCALE_BYTES,
    QK_L2_CLIP,
    REL_EXTENT,
    REL_L2_CLIP,
    RMS_NORM_EPS,
    ROUTE_SCALE,
    SCONV_KERNEL,
    SCONV_STATE_LEN,
    SLIDING_WINDOW,
    TOP_K,
    VOCAB_SIZE_UNPADDED,
    WEIGHTS_DIR,
)


def _build_e4m3_table() -> np.ndarray:
    codes = np.arange(256, dtype=np.uint8)
    exponent = ((codes & 0x7F) >> 3).astype(np.int32)
    mantissa = (codes & 7).astype(np.float32)
    values = np.where(exponent == 0, np.ldexp(mantissa, -9), np.ldexp(1.0 + mantissa / 8.0, exponent - 7))
    values = np.where(codes & 0x80, -values, values)
    values[(codes & 0x7F) == 0x7F] = np.nan
    return values.astype(np.float32)


_E4M3_LUT = _build_e4m3_table()
_E2M1_LUT = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)


def _unweighted_rms_norm(x: torch.Tensor, eps: float = RMS_NORM_EPS) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = RMS_NORM_EPS) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)) * w.float()


def _l2_clip(x: torch.Tensor, threshold: float, scale: torch.Tensor | None = None) -> torch.Tensor:
    xf = x.float()
    if scale is not None:
        xf = xf * scale.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return xf * (threshold / (norm + 1e-6)).clamp(max=1.0)


def _softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


def _mix_attn_res(blocks: list[torch.Tensor], cur: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    """Exact Inkling2LoopBlockAttentionResidual / MessageAttentionResidual for single token [D].
    blocks: list of [D] f32 tensors; cur: [D] f32; query: [D] or [Q, D] f32 -> [Q, D] f32.
    """
    stacked = torch.stack([*blocks, cur], dim=0).float()  # [M, D]
    stacked_n = _unweighted_rms_norm(stacked, eps=RMS_NORM_EPS)  # [M, D]
    q = query.float().reshape(-1, D_MODEL)  # [Q, D]
    scores = (q @ stacked_n.T) * (D_MODEL ** -0.5)  # [Q, M]
    probs = F.softmax(scores, dim=-1)  # [Q, M]
    return probs @ stacked_n  # [Q, D]


class Inkling2ReferenceModel:
    """Bit-exact step-by-step PyTorch reference for OSS-Inky parity verification."""

    def __init__(self, weights_dir: str = WEIGHTS_DIR):
        self.wdir = Path(weights_dir)
        self.res: dict[str, torch.Tensor] = torch.load(str(self.wdir / "resident_gpu.pt"), map_location="cpu", weights_only=True)

        # Memory-map embed, unembed, and all 24 untouched expert binaries
        self._embed_mm = np.memmap(str(self.wdir / "embed_bf16.bin"), dtype=np.uint16, mode="r", shape=(VOCAB_SIZE_UNPADDED, D_MODEL))
        self._unembed_mm = np.memmap(str(self.wdir / "unembed_bf16.bin"), dtype=np.uint16, mode="r", shape=(VOCAB_SIZE_UNPADDED, D_MODEL))
        self._exp_files = []
        self._exp_mmaps: list[mmap.mmap] = []
        for li in range(NUM_PHYS_LAYERS):
            f = open(self.wdir / "experts" / f"layer_{li:02d}.bin", "rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self._exp_files.append(f)
            self._exp_mmaps.append(mm)

        # Precompute BF16->FP32 weights for small layers on demand (keep resident in FP32/BF16)
        self.reset_state()

    def close(self) -> None:
        for mm in self._exp_mmaps:
            mm.close()
        for f in self._exp_files:
            f.close()
        self._exp_mmaps.clear()
        self._exp_files.clear()

    def reset_state(self) -> None:
        self.pos = 0
        # 48 logical cache slots: K/V lists + 4 short-conv state buffers [3, C] (lag 1, 2, 3)
        self.k_cache: list[list[torch.Tensor]] = [[] for _ in range(NUM_LOGICAL_LAYERS)]
        self.v_cache: list[list[torch.Tensor]] = [[] for _ in range(NUM_LOGICAL_LAYERS)]
        self.conv_k = [torch.zeros(SCONV_STATE_LEN, D_KV, dtype=torch.float32) for _ in range(NUM_LOGICAL_LAYERS)]
        self.conv_v = [torch.zeros(SCONV_STATE_LEN, D_KV, dtype=torch.float32) for _ in range(NUM_LOGICAL_LAYERS)]
        self.conv_attn = [torch.zeros(SCONV_STATE_LEN, D_MODEL, dtype=torch.float32) for _ in range(NUM_LOGICAL_LAYERS)]
        self.conv_mlp = [torch.zeros(SCONV_STATE_LEN, D_MODEL, dtype=torch.float32) for _ in range(NUM_LOGICAL_LAYERS)]

    def _bf16_u16_to_f32(self, arr_u16: np.ndarray) -> torch.Tensor:
        u32 = arr_u16.astype(np.uint32) << 16
        return torch.from_numpy(u32.view(np.float32).copy())

    def _dequant_expert(self, li: int, eid: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantize a single untouched expert (NVFP4 for L0..19, MXFP8 for L20..23) to FP32 (w13 [2304,2304], w2 [2304,1152])."""
        mm = self._exp_mmaps[li]
        if li < MXFP8_FIRST_LAYER:
            base = eid * NVFP4_EXPERT_BYTES
            buf = memoryview(mm)[base : base + NVFP4_EXPERT_BYTES]
            off = 0
            w13_p = np.frombuffer(buf[off : off + NVFP4_W13_BYTES], dtype=np.uint8).reshape(2304, 1152)
            off += NVFP4_W13_BYTES
            w13_s = np.frombuffer(buf[off : off + NVFP4_W13_SCALE_BYTES], dtype=np.uint8).reshape(2304, 144)
            off += NVFP4_W13_SCALE_BYTES
            w2_p = np.frombuffer(buf[off : off + NVFP4_W2_BYTES], dtype=np.uint8).reshape(2304, 576)
            off += NVFP4_W2_BYTES
            w2_s = np.frombuffer(buf[off : off + NVFP4_W2_SCALE_BYTES], dtype=np.uint8).reshape(2304, 72)
            off += NVFP4_W2_SCALE_BYTES
            g13, g2, _, _ = struct.unpack("<ffff", buf[off : off + 16])

            w13 = np.empty((2304, 2304), dtype=np.float32)
            w13[:, 0::2] = _E2M1_LUT[w13_p & 15]
            w13[:, 1::2] = _E2M1_LUT[w13_p >> 4]
            w13.reshape(2304, 144, 16)[:] *= _E4M3_LUT[w13_s][:, :, None]
            w13 *= np.float32(g13)

            w2 = np.empty((2304, 1152), dtype=np.float32)
            w2[:, 0::2] = _E2M1_LUT[w2_p & 15]
            w2[:, 1::2] = _E2M1_LUT[w2_p >> 4]
            w2.reshape(2304, 72, 16)[:] *= _E4M3_LUT[w2_s][:, :, None]
            w2 *= np.float32(g2)
            return torch.from_numpy(w13), torch.from_numpy(w2)
        else:
            base = eid * MXFP8_EXPERT_BYTES
            buf = memoryview(mm)[base : base + MXFP8_EXPERT_BYTES]
            off = 0
            w13_p = np.frombuffer(buf[off : off + MXFP8_W13_BYTES], dtype=np.uint8).reshape(2304, 2304)
            off += MXFP8_W13_BYTES
            w13_s = np.frombuffer(buf[off : off + MXFP8_W13_SCALE_BYTES], dtype=np.uint8).reshape(2304, 72)
            off += MXFP8_W13_SCALE_BYTES
            w2_p = np.frombuffer(buf[off : off + MXFP8_W2_BYTES], dtype=np.uint8).reshape(2304, 1152)
            off += MXFP8_W2_BYTES
            w2_s = np.frombuffer(buf[off : off + MXFP8_W2_SCALE_BYTES], dtype=np.uint8).reshape(2304, 36)

            w13 = _E4M3_LUT[w13_p].copy()
            s13 = np.ldexp(np.ones(w13_s.shape, dtype=np.float32), w13_s.astype(np.int32) - 127)
            w13.reshape(2304, 72, 32)[:] *= s13[:, :, None]

            w2 = _E4M3_LUT[w2_p].copy()
            s2 = np.ldexp(np.ones(w2_s.shape, dtype=np.float32), w2_s.astype(np.int32) - 127)
            w2.reshape(2304, 36, 32)[:] *= s2[:, :, None]
            return torch.from_numpy(w13), torch.from_numpy(w2)

    def _static_sconv_step(self, x: torch.Tensor, w_lag: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """x: [C] f32, w_lag: [C, 4] f32 (lag=0 is current), state: [3, C] f32 ([t-1, t-2, t-3])."""
        xf = x.float()
        out = w_lag[:, 0] * xf + w_lag[:, 1] * state[0] + w_lag[:, 2] * state[1] + w_lag[:, 3] * state[2]
        # Shift state in-place
        state[2].copy_(state[1])
        state[1].copy_(state[0])
        state[0].copy_(xf)
        return (out + xf) / math.sqrt(SCONV_KERNEL + 1.0)

    def _dynamic_sconv_step(
        self, x: torch.Tensor, dyn_in: torch.Tensor, static_lag: torch.Tensor, weight_proj: torch.Tensor, state: torch.Tensor
    ) -> torch.Tensor:
        """x: [1024], dyn_in: [2304], static_lag: [1024, 4], weight_proj: [32, 2304], state: [3, 1024]."""
        xf = x.float()
        dyn_w = F.linear(dyn_in.float(), weight_proj.float()).view(NUM_KV_HEADS, 1, SCONV_KERNEL)  # [8, 1, 4]
        w = static_lag.float().view(NUM_KV_HEADS, HEAD_DIM, SCONV_KERNEL) + dyn_w  # [8, 128, 4]
        w = w.reshape(D_KV, SCONV_KERNEL)
        out = w[:, 0] * xf + w[:, 1] * state[0] + w[:, 2] * state[1] + w[:, 3] * state[2]
        state[2].copy_(state[1])
        state[1].copy_(state[0])
        state[0].copy_(xf)
        return (out + xf) / math.sqrt(2.0 * SCONV_KERNEL + 1.0)

    def _ctrl_gate(self, h: torch.Tensor, msg: torch.Tensor, li: int, ci: int) -> torch.Tensor:
        hf, mf = h.float(), msg.float()
        cat = torch.cat([_unweighted_rms_norm(hf), _unweighted_rms_norm(mf)], dim=-1)  # [4608]
        mid = F.linear(cat.to(torch.bfloat16), self.res[f"L{li}.ctrl{ci}_down"]).float()  # [64]
        fg = torch.tanh(F.linear(mid, self.res[f"L{li}.ctrl{ci}_forget"].float()))
        mg = torch.tanh(F.linear(mid, self.res[f"L{li}.ctrl{ci}_gain"].float()))
        return (1.0 - fg) * hf + mg * mf

    def _run_layer(
        self,
        ip: int,
        cslot: int,
        cur: torch.Tensor,
        blocks: list[torch.Tensor],
        messages: torch.Tensor | None,
        pos: int,
        debug_dict: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        is_global = IS_GLOBAL_PHYS[ip]
        is_boundary = (ip % ATTN_RES_BLOCK_SIZE) == 0
        block_res = cur.float()

        # 1. Attention input block residual mix
        if ip == 0:
            q_h = k_h = v_h = block_res
        elif is_global:
            mixed = _mix_attn_res(blocks, block_res, self.res[f"L{ip}.attn_res_attn_q"])  # [3, D]
            q_h, k_h, v_h = mixed[0], mixed[1], mixed[2]
        else:
            mixed = _mix_attn_res(blocks, block_res, self.res[f"L{ip}.attn_res_attn_q"])  # [1, D]
            q_h = k_h = v_h = mixed[0]

        # 2. Cross-pass message controllers (passes 1 & 2 inside loop core)
        if messages is not None:
            q_h = self._ctrl_gate(q_h, messages[0], ip, 0)
            k_h = self._ctrl_gate(k_h, messages[1], ip, 1)
            v_h = self._ctrl_gate(v_h, messages[2], ip, 2)

        # 3. Pre-attention RMSNorm
        if is_global:
            q_in = _rms_norm(q_h, self.res[f"L{ip}.q_input_norm"]).to(torch.bfloat16)
            k_in = _rms_norm(k_h, self.res[f"L{ip}.k_input_norm"]).to(torch.bfloat16)
            v_in = _rms_norm(v_h, self.res[f"L{ip}.v_input_norm"]).to(torch.bfloat16)
        elif messages is not None:
            an = self.res[f"L{ip}.attn_norm"]
            q_in = _rms_norm(q_h, an).to(torch.bfloat16)
            k_in = _rms_norm(k_h, an).to(torch.bfloat16)
            v_in = _rms_norm(v_h, an).to(torch.bfloat16)
        else:
            q_in = k_in = v_in = _rms_norm(q_h, self.res[f"L{ip}.attn_norm"]).to(torch.bfloat16)

        # 4. Q, K, V, R, Sink, Gate projections
        q = F.linear(q_in, self.res[f"L{ip}.wq"]).float().view(NUM_Q_HEADS, HEAD_DIM)
        k_raw = F.linear(k_in, self.res[f"L{ip}.wk"]).float()
        v_raw = F.linear(v_in, self.res[f"L{ip}.wv"]).float()
        r = F.linear(q_in, self.res[f"L{ip}.wr"]).float().view(NUM_Q_HEADS, D_REL)
        sinks = F.linear(q_in, self.res[f"L{ip}.sink_proj"]).float()  # [24]
        gate_attn = torch.sigmoid(F.linear(q_in, self.res[f"L{ip}.gate_attn"]).float())  # [3072]

        # 5. K/V short convolutions
        if is_global:
            k_conv = self._dynamic_sconv_step(k_raw, k_in, self.res[f"L{ip}.k_sconv_static"], self.res[f"L{ip}.k_sconv_proj"], self.conv_k[cslot])
            v_conv = self._dynamic_sconv_step(v_raw, v_in, self.res[f"L{ip}.v_sconv_static"], self.res[f"L{ip}.v_sconv_proj"], self.conv_v[cslot])
        else:
            k_conv = self._static_sconv_step(k_raw, self.res[f"L{ip}.k_sconv"], self.conv_k[cslot])
            v_conv = self._static_sconv_step(v_raw, self.res[f"L{ip}.v_sconv"], self.conv_v[cslot])

        # 6. L2 clips + value unweighted RMSNorm + log scaling
        q = _l2_clip(q, QK_L2_CLIP, self.res[f"L{ip}.q_l2_scale"])
        k = _l2_clip(k_conv.view(NUM_KV_HEADS, HEAD_DIM), QK_L2_CLIP)
        v = _unweighted_rms_norm(v_conv.view(NUM_KV_HEADS, HEAD_DIM), eps=RMS_NORM_EPS)
        r = _l2_clip(r, REL_L2_CLIP, self.res[f"L{ip}.rel_l2_scale"])

        if is_global:
            tau = 1.0 + LOG_SCALING_ALPHA * math.log(max(1.0, (pos + 1.0) / LOG_SCALING_N_FLOOR))
            q = q * tau
            r = r * tau

        # Update KV cache (sliding window keeps last SLIDING_WINDOW tokens)
        self.k_cache[cslot].append(k.to(torch.bfloat16))
        self.v_cache[cslot].append(v.to(torch.bfloat16))
        if not is_global and len(self.k_cache[cslot]) > SLIDING_WINDOW:
            self.k_cache[cslot].pop(0)
            self.v_cache[cslot].pop(0)

        K_all = torch.stack(self.k_cache[cslot], dim=0).float()  # [L, 8, 128]
        V_all = torch.stack(self.v_cache[cslot], dim=0).float()  # [L, 8, 128]
        kv_len = K_all.shape[0]
        kv_start_pos = pos - kv_len + 1

        # 7. Exact GQA attention + relative position bias + per-head sink
        rel_table = r @ self.res[f"L{ip}.rel_proj"].float()  # [24, 1024]
        scale = HEAD_DIM ** -0.5
        attn_out = torch.empty(NUM_Q_HEADS, HEAD_DIM, dtype=torch.float32)
        dists = torch.arange(kv_len - 1, -1, -1, dtype=torch.long)  # distance from pos to each kv_idx
        in_rel = dists < REL_EXTENT
        clamped_d = dists.clamp(0, REL_EXTENT - 1)
        for h in range(NUM_Q_HEADS):
            kvh = h // GQA_GROUP_SIZE
            scores = (K_all[:, kvh, :] @ q[h]) * scale  # [kv_len]
            bias = rel_table[h, clamped_d].masked_fill(~in_rel, 0.0)
            scores = scores + bias
            combined = torch.cat([scores, sinks[h : h + 1]], dim=0)
            probs = F.softmax(combined, dim=0)[:-1]
            attn_out[h] = probs @ V_all[:, kvh, :]

        # 8. Gated output projection + post-attn sconv
        attn_gated = (attn_out.reshape(D_Q) * gate_attn).to(torch.bfloat16)
        attn_o = F.linear(attn_gated, self.res[f"L{ip}.wo"]).float()
        attn_o = self._static_sconv_step(attn_o, self.res[f"L{ip}.attn_sconv"], self.conv_attn[cslot])

        # 9. Block residual update before MLP
        if is_boundary:
            blocks = [*blocks, block_res]
            residual = attn_o
        else:
            residual = block_res + attn_o

        # 10. MLP input mix + optional loop controller + RMSNorm
        mlp_h = _mix_attn_res(blocks, residual, self.res[f"L{ip}.attn_res_mlp_q"])[0]
        if messages is not None:
            mlp_h = self._ctrl_gate(mlp_h, messages[3], ip, 3)
        mlp_in = _rms_norm(mlp_h, self.res[f"L{ip}.mlp_norm"]).to(torch.bfloat16)

        # 11. MoE Router (FP32 sigmoid + e_score_correction_bias + route_scale=8.0)
        r_logits = F.linear(mlp_in.float(), self.res[f"L{ip}.router_w"].float())
        r_scores = torch.sigmoid(r_logits)
        top_idx = torch.topk(r_scores + self.res[f"L{ip}.router_b"].float(), TOP_K, dim=-1, sorted=False).indices
        top_w = r_scores[top_idx]
        top_w = (top_w / (top_w.sum() + 1e-20)) * ROUTE_SCALE

        # 12. Untouched Top-8 experts (interleaved gate/up + SoftcappedSwiGLU)
        moe_acc = torch.zeros(D_MODEL, dtype=torch.float32)
        x_f32 = mlp_in.float()
        for k_i in range(TOP_K):
            eid = int(top_idx[k_i].item())
            ew = float(top_w[k_i].item())
            w13, w2 = self._dequant_expert(ip, eid)
            gu = F.linear(x_f32, w13)  # [2304] interleaved: 0::2 is gate, 1::2 is up
            gate_v = gu[0::2]
            up_v = gu[1::2]
            act = _softcap(gate_v, MLP_GATE_SOFTCAP) * torch.sigmoid(gate_v) * _softcap(up_v, MLP_UP_SOFTCAP)
            down = F.linear(act, w2)
            moe_acc += ew * down

        # 13. Post-MLP sconv + residual
        mlp_o = self._static_sconv_step(moe_acc, self.res[f"L{ip}.mlp_sconv"], self.conv_mlp[cslot])
        out = (residual + mlp_o).to(torch.bfloat16).float()

        if debug_dict is not None:
            debug_dict[f"slot{cslot}_L{ip}_top8"] = top_idx.tolist()
            debug_dict[f"slot{cslot}_L{ip}_out_norm"] = float(out.norm().item())
        return out, blocks

    @torch.no_grad()
    def forward_token(self, token_id: int, compute_logits: bool = True, debug_dict: dict[str, Any] | None = None) -> np.ndarray | None:
        pos = self.pos
        # 1. Embed + embed_norm
        emb_raw = self._bf16_u16_to_f32(self._embed_mm[token_id])
        cur = _rms_norm(emb_raw, self.res["embed_norm"]).to(torch.bfloat16).float()
        blocks: list[torch.Tensor] = []

        # Prelude: layers 0..5
        for ip in range(LOOP_CORE_START):
            cur, blocks = self._run_layer(ip, ip, cur, blocks, messages=None, pos=pos, debug_dict=debug_dict)

        pre_loop_cur = cur
        pre_loop_blocks = list(blocks)
        num_pre_blocks = len(pre_loop_blocks)

        # Loop core: 3 passes over layers 6..17
        msg_queries = self.res["loop_msg_queries"]  # [12, 4, 2304]
        for lp in range(3):
            if lp > 0:
                prev_blocks = blocks[num_pre_blocks + 1 :]
                prev_cur = cur
                cur = pre_loop_cur
                blocks = list(pre_loop_blocks)
            for idx, ip in enumerate(range(LOOP_CORE_START, LOOP_CORE_END)):
                cslot = ip if lp == 0 else NUM_PHYS_LAYERS + (lp - 1) * (LOOP_CORE_END - LOOP_CORE_START) + idx
                msgs = None if lp == 0 else _mix_attn_res(prev_blocks, prev_cur, msg_queries[idx])  # [4, 2304]
                cur, blocks = self._run_layer(ip, cslot, cur, blocks, messages=msgs, pos=pos, debug_dict=debug_dict)

        # Coda: layers 18..23
        for ip in range(LOOP_CORE_END, NUM_PHYS_LAYERS):
            cur, blocks = self._run_layer(ip, ip, cur, blocks, messages=None, pos=pos, debug_dict=debug_dict)

        # Final output residual mix + final RMSNorm
        final_in = _mix_attn_res(blocks, cur, self.res["attn_res_output_query"])[0]
        final_h = _rms_norm(final_in, self.res["final_norm"]).to(torch.bfloat16).float()
        self.pos += 1

        if not compute_logits:
            return None

        # Chunked unembed in FP32 to avoid huge temporary allocations
        h_np = final_h.numpy()
        logits = np.empty(VOCAB_SIZE_UNPADDED, dtype=np.float32)
        chunk = 16384
        for s in range(0, VOCAB_SIZE_UNPADDED, chunk):
            e = min(s + chunk, VOCAB_SIZE_UNPADDED)
            w_u32 = self._unembed_mm[s:e].astype(np.uint32) << 16
            w_f32 = w_u32.view(np.float32)
            logits[s:e] = w_f32 @ h_np
        logits = np.tanh(logits / FINAL_LOGIT_SOFTCAP) * FINAL_LOGIT_SOFTCAP
        return logits
