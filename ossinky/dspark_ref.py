"""Exact PyTorch Reference for Inkling-2-Mini DSpark (mtp.safetensors) Speculative Draft Head."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from .config import (
    D_MODEL,
    FINAL_LOGIT_SOFTCAP,
    HF_MODEL_DIR,
    RMS_NORM_EPS,
    VOCAB_SIZE_UNPADDED,
    WEIGHTS_DIR,
)

DSPARK_LAYERS = 3
DSPARK_Q_HEADS = 24
DSPARK_KV_HEADS = 8
DSPARK_HEAD_DIM = 128
DSPARK_SWA_LAYERS = {0, 2}
DSPARK_SWA_WINDOW = 1024
DSPARK_ROPE_THETA = 1_000_000.0
DSPARK_BLOCK_SIZE = 8
DSPARK_MARKOV_RANK = 256


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = RMS_NORM_EPS) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xf * inv * w.float()


def _apply_rope(x: torch.Tensor, positions: torch.Tensor, theta: float = DSPARK_ROPE_THETA, neox: bool = True) -> torch.Tensor:
    # x: [..., head_dim], positions: [...] broadcastable to x.shape[:-1]
    hd = x.shape[-1]
    half = hd // 2
    freqs = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) * (2.0 / hd)))
    ang = positions.float().unsqueeze(-1) * freqs  # [..., half]
    cos = torch.cos(ang)
    sin = torch.sin(ang)
    xf = x.float()
    if neox:
        x1 = xf[..., :half]
        x2 = xf[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    x1 = xf[..., 0::2]
    x2 = xf[..., 1::2]
    out = torch.empty_like(xf)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x2 * cos + x1 * sin
    return out


class Inkling2DSparkReference:
    """Exact CPU PyTorch oracle for Inkling-2-Mini DSpark (block_size=8, 7 drafted tokens)."""

    def __init__(self, hf_dir: str = HF_MODEL_DIR, weights_dir: str = WEIGHTS_DIR):
        mtp_path = Path(hf_dir) / "mtp.safetensors"
        wdir = Path(weights_dir)
        self.mtp = load_file(str(mtp_path), device="cpu")
        res = torch.load(str(wdir / "resident_gpu.pt"), map_location="cpu", weights_only=True)
        self.target_embed_norm = res["embed_norm"].float()
        del res

        emb_raw = np.fromfile(str(wdir / "embed_bf16.bin"), dtype=np.uint16).reshape(VOCAB_SIZE_UNPADDED, D_MODEL)
        self.embed = torch.from_numpy(emb_raw).view(torch.bfloat16)
        unemb_raw = np.fromfile(str(wdir / "unembed_bf16.bin"), dtype=np.uint16).reshape(VOCAB_SIZE_UNPADDED, D_MODEL)
        self.unembed = torch.from_numpy(unemb_raw).view(torch.bfloat16)

        self.alpha = F.softmax(self.mtp["fuse_weight"].float(), dim=-1)  # [4, 4]
        self.mask_embed = self.mtp["mask_embed"].float()  # [2304]
        self.out_norm = self.mtp["norm.weight"].float()  # [2304]

        self.markov_w1 = self.mtp["markov_head.markov_w1.weight"][:VOCAB_SIZE_UNPADDED].float()  # [200058, 256]
        self.rnn_proj_w = self.mtp["markov_head.rnn_proj.weight"].float()  # [768, 5120]
        self.rnn_proj_b = self.mtp["markov_head.rnn_proj.bias"].float()  # [768]
        self.hidden_out_w = self.mtp["markov_head.hidden_out.weight"].float()  # [2304, 256]
        self.hidden_out_b = self.mtp["markov_head.hidden_out.bias"].float()  # [2304]
        self.markov_ctx_norm = self.mtp["markov_head.dflare_norm.weight"].float()  # [2304]

        self.layers = []
        for il in range(DSPARK_LAYERS):
            p = f"layers.{il}."
            self.layers.append({
                "dflare_norm": self.mtp[p + "dflare_norm.weight"].float(),
                "input_layernorm": self.mtp[p + "input_layernorm.weight"].float(),
                "post_attention_layernorm": self.mtp[p + "post_attention_layernorm.weight"].float(),
                "q_proj": self.mtp[p + "self_attn.q_proj.weight"].float(),
                "k_proj": self.mtp[p + "self_attn.k_proj.weight"].float(),
                "v_proj": self.mtp[p + "self_attn.v_proj.weight"].float(),
                "o_proj": self.mtp[p + "self_attn.o_proj.weight"].float(),
                "q_norm": self.mtp[p + "self_attn.q_norm.weight"].float(),
                "k_norm": self.mtp[p + "self_attn.k_norm.weight"].float(),
                "k_proj_ctx": self.mtp[p + "self_attn.k_proj_ctx.weight"].float(),
                "v_proj_ctx": self.mtp[p + "self_attn.v_proj_ctx.weight"].float(),
                "k_norm_ctx": self.mtp[p + "self_attn.k_norm_ctx.weight"].float(),
                "gate_proj": self.mtp[p + "mlp.gate_proj.weight"].float(),
                "up_proj": self.mtp[p + "mlp.up_proj.weight"].float(),
                "down_proj": self.mtp[p + "mlp.down_proj.weight"].float(),
            })
        self.clear_kv()

    def clear_kv(self) -> None:
        self.kv_k: list[list[torch.Tensor]] = [[], [], []]
        self.kv_v: list[list[torch.Tensor]] = [[], [], []]
        self.f_rnn_hist: list[torch.Tensor] = []

    def inject_token(self, taps_4x2304: np.ndarray, pos: int, neox: bool = True) -> torch.Tensor:
        taps = torch.from_numpy(taps_4x2304).float()  # [4, 2304]
        pos_t = torch.tensor([pos], dtype=torch.float32)  # [1]
        for il in range(DSPARK_LAYERS):
            L = self.layers[il]
            mix = self.alpha[il] @ taps  # [2304]
            ctx = _rms_norm(mix, L["dflare_norm"])
            k = (ctx @ L["k_proj_ctx"].T).view(DSPARK_KV_HEADS, DSPARK_HEAD_DIM)
            k = _rms_norm(k, L["k_norm_ctx"])
            k = _apply_rope(k, pos_t.expand(DSPARK_KV_HEADS), neox=neox)
            v = (ctx @ L["v_proj_ctx"].T).view(DSPARK_KV_HEADS, DSPARK_HEAD_DIM)
            if pos == len(self.kv_k[il]):
                self.kv_k[il].append(k)
                self.kv_v[il].append(v)
            else:
                self.kv_k[il][pos] = k
                self.kv_v[il][pos] = v
        mix_m = self.alpha[3] @ taps
        f_rnn = _rms_norm(mix_m, self.markov_ctx_norm)
        if pos == len(self.f_rnn_hist):
            self.f_rnn_hist.append(f_rnn)
        else:
            self.f_rnn_hist[pos] = f_rnn
        return f_rnn

    @torch.no_grad()
    def draft_block(self, anchor_tok: int, anchor_pos: int, k_draft: int = 7, neox: bool = True) -> list[int]:
        B = k_draft + 1
        assert B <= DSPARK_BLOCK_SIZE
        x = torch.empty((B, D_MODEL), dtype=torch.float32)
        x[0] = _rms_norm(self.embed[anchor_tok].float(), self.target_embed_norm)
        x[1:] = self.mask_embed.unsqueeze(0).expand(B - 1, -1)

        positions = torch.arange(anchor_pos, anchor_pos + B, dtype=torch.float32)  # [B]
        scale = 1.0 / math.sqrt(DSPARK_HEAD_DIM)

        for il in range(DSPARK_LAYERS):
            L = self.layers[il]
            h = _rms_norm(x, L["input_layernorm"])
            q = (h @ L["q_proj"].T).view(B, DSPARK_Q_HEADS, DSPARK_HEAD_DIM)
            k = (h @ L["k_proj"].T).view(B, DSPARK_KV_HEADS, DSPARK_HEAD_DIM)
            v = (h @ L["v_proj"].T).view(B, DSPARK_KV_HEADS, DSPARK_HEAD_DIM)

            q = _rms_norm(q, L["q_norm"])
            k = _rms_norm(k, L["k_norm"])
            q = _apply_rope(q, positions[:, None].expand(B, DSPARK_Q_HEADS), neox=neox)
            k = _apply_rope(k, positions[:, None].expand(B, DSPARK_KV_HEADS), neox=neox)

            start = max(0, anchor_pos - DSPARK_SWA_WINDOW) if il in DSPARK_SWA_LAYERS else 0
            if anchor_pos > start:
                kc = torch.stack(self.kv_k[il][start:anchor_pos], dim=0)
                vc = torch.stack(self.kv_v[il][start:anchor_pos], dim=0)
                k_all = torch.cat([kc, k], dim=0)  # [T, 8, 128]
                v_all = torch.cat([vc, v], dim=0)
            else:
                k_all = k
                v_all = v

            # Non-causal GQA 3:1 attention over [context, block]
            k_rep = k_all.repeat_interleave(3, dim=1)  # [T, 24, 128]
            v_rep = v_all.repeat_interleave(3, dim=1)
            scores = torch.einsum("bhd,thd->hbt", q, k_rep) * scale  # [24, B, T]
            probs = F.softmax(scores, dim=-1)
            attn_out = torch.einsum("hbt,thd->bhd", probs, v_rep).reshape(B, DSPARK_Q_HEADS * DSPARK_HEAD_DIM)
            x = x + (attn_out @ L["o_proj"].T)

            h2 = _rms_norm(x, L["post_attention_layernorm"])
            mlp_out = (F.silu(h2 @ L["gate_proj"].T) * (h2 @ L["up_proj"].T)) @ L["down_proj"].T
            x = x + mlp_out

        cur = _rms_norm(x, self.out_norm)  # [B, 2304]

        # Chained Markov RNN head (i = 1..B-1)
        f_rnn = self.f_rnn_hist[anchor_pos - 1]
        state = torch.zeros(DSPARK_MARKOV_RANK, dtype=torch.float32)
        prev = anchor_tok
        drafted: list[int] = []
        for i in range(1, B):
            w1_p = self.markov_w1[prev]
            joint = torch.cat([state, w1_p, cur[i], f_rnn], dim=0)  # [5120]
            j_out = joint @ self.rnn_proj_w.T + self.rnn_proj_b
            g, c, m = j_out.chunk(3, dim=0)
            gate = torch.sigmoid(g)
            cand = torch.tanh(c)
            state = gate * state + (1.0 - gate) * cand
            markov = torch.tanh(m)

            h_mod = cur[i] + (markov @ self.hidden_out_w.T + self.hidden_out_b)
            # Use bfloat16 matmul with unembed for speed & parity
            logits = (h_mod.bfloat16() @ self.unembed.T).float()
            logits = FINAL_LOGIT_SOFTCAP * torch.tanh(logits / FINAL_LOGIT_SOFTCAP)
            tok = int(torch.argmax(logits).item())
            drafted.append(tok)
            prev = tok
        return drafted
