"""Download (optional) and pack thinkingmachines/Inkling-2-Mini text backbone with ZERO destructive quantization.

Uses pure file seek/read streaming (ZERO mmap!) so the single 18.6 GB safetensors shard packs cleanly
on Windows & Linux with <300 MB peak RAM!

Preserves 100% untouched official weights:
  - Layers 0..19 MoE experts: native NVFP4 (uint8 E2M1 nibbles + FP8 E4M3 1x16 scales + f32 amax/denom) -> compressed/experts/layer_00..19.bin
  - Layers 20..23 MoE experts: native MXFP8 (FP8 E4M3 weights + uint8 UE8M0 1x32 scales) -> compressed/experts/layer_20..23.bin
  - Text resident weights (Attention, norms, sconv, rel_bias, loop controllers, attn_res, routers): native BF16/F32 -> compressed/resident_gpu.pt
  - Token embeddings (unpadded [200058, 2304] BF16) -> compressed/embed_bf16.bin (lives in host RAM)
  - Output lm_head (unpadded [200058, 2304] BF16) -> compressed/unembed_bf16.bin (lives in VRAM)
  - Skips vision encoder (0.64 GB) for text/coding v1; leaves mtp.safetensors intact for Phase 2 DSpark.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ossinky.config import (
    D_MODEL,
    HF_MODEL_DIR,
    HF_MODEL_REPO,
    IS_GLOBAL_PHYS,
    LOOP_CORE_END,
    LOOP_CORE_START,
    MXFP8_EXPERT_BYTES,
    MXFP8_FIRST_LAYER,
    MXFP8_W13_BYTES,
    MXFP8_W13_SCALE_BYTES,
    MXFP8_W2_BYTES,
    MXFP8_W2_SCALE_BYTES,
    NUM_EXPERTS,
    NUM_PHYS_LAYERS,
    NVFP4_EXPERT_BYTES,
    NVFP4_W13_BYTES,
    NVFP4_W13_SCALE_BYTES,
    NVFP4_W2_BYTES,
    NVFP4_W2_SCALE_BYTES,
    VOCAB_SIZE_UNPADDED,
    WEIGHTS_DIR,
)


class SafetensorsStreamReader:
    """Zero-mmap streaming reader for huge single-shard safetensors files on Windows & Linux."""

    def __init__(self, path: Path):
        self.path = path
        self.fp = open(path, "rb")
        hlen = struct.unpack("<Q", self.fp.read(8))[0]
        self.data_base = 8 + hlen
        hdr = json.loads(self.fp.read(hlen).decode("utf-8"))
        hdr.pop("__metadata__", None)
        self.meta: dict[str, dict] = hdr

    def close(self) -> None:
        self.fp.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def read_raw(self, name: str, byte_offset: int = 0, byte_len: int | None = None) -> bytes:
        info = self.meta[name]
        s, e = info["data_offsets"]
        total = e - s
        n = (total - byte_offset) if byte_len is None else byte_len
        if byte_offset < 0 or n < 0 or byte_offset + n > total:
            raise ValueError(f"Out-of-bounds read on {name}: off={byte_offset} len={n} total={total}")
        self.fp.seek(self.data_base + s + byte_offset)
        data = self.fp.read(n)
        if len(data) != n:
            raise IOError(f"Short read on {name}: got {len(data)} != {n}")
        return data

    def read_tensor(self, name: str) -> torch.Tensor:
        info = self.meta[name]
        dt = info["dtype"]
        shape = tuple(info["shape"])
        raw = bytearray(self.read_raw(name))
        if dt == "F32":
            return torch.frombuffer(raw, dtype=torch.float32).reshape(shape).clone()
        if dt == "BF16":
            return torch.frombuffer(raw, dtype=torch.bfloat16).reshape(shape).clone()
        if dt == "F16":
            return torch.frombuffer(raw, dtype=torch.float16).reshape(shape).clone()
        if dt in ("U8", "F8_E4M3"):
            return torch.frombuffer(raw, dtype=torch.uint8).reshape(shape).clone()
        raise ValueError(f"Unsupported dtype {dt} for {name}")


def download_hf_model(hf_dir: Path, include_mtp: bool = True) -> None:
    from huggingface_hub import hf_hub_download

    hf_dir.mkdir(parents=True, exist_ok=True)
    files = [
        "config.json",
        "hf_quant_config.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "chat_template.jinja",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tiktoken/tokenizer.model",
        "model-00001-of-00001.safetensors",
    ]
    if include_mtp:
        files.append("mtp.safetensors")
    for fn in files:
        print(f"Downloading {HF_MODEL_REPO}/{fn} -> {hf_dir}...", flush=True)
        hf_hub_download(HF_MODEL_REPO, fn, local_dir=str(hf_dir))


def pack_weights(hf_dir: Path, out_dir: Path, force: bool = False) -> None:
    sf_path = hf_dir / "model-00001-of-00001.safetensors"
    if not sf_path.is_file():
        raise FileNotFoundError(f"Missing {sf_path}. Run with --download first.")

    out_dir.mkdir(parents=True, exist_ok=True)
    exp_dir = out_dir / "experts"
    exp_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    with SafetensorsStreamReader(sf_path) as f:
        print(f"Opened {sf_path} ({len(f.meta)} tensors, zero-mmap streaming)", flush=True)

        # 1. Embed & unembed (unpadded [200058, 2304] raw uint16 BF16 — pure byte copy!)
        embed_bytes = VOCAB_SIZE_UNPADDED * D_MODEL * 2
        for fname, tname in [
            ("embed_bf16.bin", "model.llm.embed.weight"),
            ("unembed_bf16.bin", "model.llm.unembed.weight"),
        ]:
            dst = out_dir / fname
            if force or not dst.is_file() or dst.stat().st_size != embed_bytes:
                t0 = time.perf_counter()
                info = f.meta[tname]
                assert info["dtype"] == "BF16" and info["shape"][1] == D_MODEL and info["shape"][0] >= VOCAB_SIZE_UNPADDED
                chunk = 64 * 1024 * 1024
                with open(dst, "wb") as wf:
                    off = 0
                    while off < embed_bytes:
                        n = min(chunk, embed_bytes - off)
                        wf.write(f.read_raw(tname, off, n))
                        off += n
                print(f"  Packed {fname} ({dst.stat().st_size / (1024**2):.2f} MiB) in {time.perf_counter()-t0:.2f}s", flush=True)
            else:
                print(f"  [skip] {fname} already packed", flush=True)

        # 2. Resident GPU text weights (attention, norms, sconv, rel, controllers, routers, attn_res)
        res_path = out_dir / "resident_gpu.pt"
        if force or not res_path.is_file():
            t0 = time.perf_counter()
            res: dict[str, torch.Tensor] = {}
            res["embed_norm"] = f.read_tensor("model.llm.embed_norm.weight").float().contiguous()
            res["final_norm"] = f.read_tensor("model.llm.norm.weight").float().contiguous()
            res["attn_res_output_query"] = f.read_tensor("model.llm.attn_res.output_query").float().contiguous()

            cp_q = f.read_tensor("model.llm.middle_cycle_cross_pass_queries").float().contiguous()
            cp_kv = f.read_tensor("model.llm.middle_cycle_cross_pass_kv_queries").float().contiguous()
            n_loop = LOOP_CORE_END - LOOP_CORE_START
            assert tuple(cp_q.shape) == (2 * n_loop, D_MODEL) and tuple(cp_kv.shape) == (2 * n_loop, D_MODEL)
            res["loop_msg_queries"] = torch.stack(
                [torch.stack([cp_q[2 * i], cp_kv[2 * i], cp_kv[2 * i + 1], cp_q[2 * i + 1]], dim=0) for i in range(n_loop)],
                dim=0,
            ).contiguous()

            for li in range(NUM_PHYS_LAYERS):
                pfx = f"model.llm.layers.{li}"
                is_global = IS_GLOBAL_PHYS[li]
                is_loop = LOOP_CORE_START <= li < LOOP_CORE_END

                if li > 0:
                    aq = f.read_tensor(f"model.llm.attn_res.attn_queries.{li - 1}").float().contiguous()
                    expected_aq = (3, D_MODEL) if is_global else (D_MODEL,)
                    assert tuple(aq.shape) == expected_aq, f"L{li} attn_query {aq.shape} != {expected_aq}"
                    res[f"L{li}.attn_res_attn_q"] = aq
                res[f"L{li}.attn_res_mlp_q"] = f.read_tensor(f"model.llm.attn_res.mlp_queries.{li}").float().contiguous()

                if is_global:
                    res[f"L{li}.q_input_norm"] = f.read_tensor(f"{pfx}.q_input_norm.weight").float().contiguous()
                    res[f"L{li}.k_input_norm"] = f.read_tensor(f"{pfx}.k_input_norm.weight").float().contiguous()
                    res[f"L{li}.v_input_norm"] = f.read_tensor(f"{pfx}.v_input_norm.weight").float().contiguous()
                else:
                    res[f"L{li}.attn_norm"] = f.read_tensor(f"{pfx}.attn_norm.weight").float().contiguous()
                res[f"L{li}.mlp_norm"] = f.read_tensor(f"{pfx}.mlp_norm.weight").float().contiguous()

                for short, raw_name in [
                    ("wq", "attn.wq_du.weight"),
                    ("wk", "attn.wk_dv.weight"),
                    ("wv", "attn.wv_dv.weight"),
                    ("wo", "attn.wo_ud.weight"),
                    ("gate_attn", "attn.gate_attn.weight"),
                    ("wr", "attn.wr_du.weight"),
                    ("sink_proj", "attn.attn_sink_proj.weight"),
                ]:
                    res[f"L{li}.{short}"] = f.read_tensor(f"{pfx}.{raw_name}").to(torch.bfloat16).contiguous()

                res[f"L{li}.q_l2_scale"] = f.read_tensor(f"{pfx}.attn.q_l2_clip.scale").float().contiguous()
                res[f"L{li}.rel_l2_scale"] = f.read_tensor(f"{pfx}.attn.rel_l2_clip.scale").float().contiguous()
                res[f"L{li}.rel_proj"] = f.read_tensor(f"{pfx}.attn.rel_logits_proj.proj").float().contiguous()

                # Short convolutions normalized to lag-order [C, 4] FP32 (lag=0 is current token!)
                res[f"L{li}.attn_sconv"] = f.read_tensor(f"{pfx}.attn_sconv.weight").squeeze(1).flip(-1).float().contiguous()
                res[f"L{li}.mlp_sconv"] = f.read_tensor(f"{pfx}.mlp_sconv.weight").squeeze(1).flip(-1).float().contiguous()
                if is_global:
                    res[f"L{li}.k_sconv_static"] = f.read_tensor(f"{pfx}.attn.k_sconv.static_w").T.float().contiguous()
                    res[f"L{li}.v_sconv_static"] = f.read_tensor(f"{pfx}.attn.v_sconv.static_w").T.float().contiguous()
                    res[f"L{li}.k_sconv_proj"] = f.read_tensor(f"{pfx}.attn.k_sconv.weight_proj").float().contiguous()
                    res[f"L{li}.v_sconv_proj"] = f.read_tensor(f"{pfx}.attn.v_sconv.weight_proj").float().contiguous()
                else:
                    res[f"L{li}.k_sconv"] = f.read_tensor(f"{pfx}.attn.k_sconv.weight").squeeze(1).flip(-1).float().contiguous()
                    res[f"L{li}.v_sconv"] = f.read_tensor(f"{pfx}.attn.v_sconv.weight").squeeze(1).flip(-1).float().contiguous()

                res[f"L{li}.router_w"] = f.read_tensor(f"{pfx}.mlp.gate.weight").float().contiguous()
                res[f"L{li}.router_b"] = f.read_tensor(f"{pfx}.mlp.gate.bias").float().contiguous()

                if is_loop:
                    for ci, cname in enumerate(("attn", "k", "v", "mlp")):
                        res[f"L{li}.ctrl{ci}_down"] = f.read_tensor(f"{pfx}.controllers.{cname}.down_weight").to(torch.bfloat16).contiguous()
                        res[f"L{li}.ctrl{ci}_forget"] = f.read_tensor(f"{pfx}.controllers.{cname}.forget_weight").to(torch.bfloat16).contiguous()
                        res[f"L{li}.ctrl{ci}_gain"] = f.read_tensor(f"{pfx}.controllers.{cname}.gain_weight").to(torch.bfloat16).contiguous()

            torch.save(res, str(res_path))
            print(f"  Packed resident_gpu.pt ({res_path.stat().st_size / (1024**2):.2f} MiB, {len(res)} tensors) in {time.perf_counter()-t0:.2f}s", flush=True)
            del res
        else:
            print("  [skip] resident_gpu.pt already packed", flush=True)

        # 3. Per-layer untouched MoE expert binaries (pure raw seek/read per expert -> zero RAM bloat!)
        for li in range(NUM_PHYS_LAYERS):
            out_bin = exp_dir / f"layer_{li:02d}.bin"
            is_nvfp4 = li < MXFP8_FIRST_LAYER
            expected_bytes = (NVFP4_EXPERT_BYTES if is_nvfp4 else MXFP8_EXPERT_BYTES) * NUM_EXPERTS
            if not force and out_bin.is_file() and out_bin.stat().st_size == expected_bytes:
                print(f"  [skip] layer_{li:02d}.bin already packed ({expected_bytes / (1024**2):.2f} MiB)", flush=True)
                continue

            t0 = time.perf_counter()
            pfx = f"model.llm.layers.{li}.mlp.experts"
            k_w13 = f"{pfx}.w13_weight"
            k_w13s = f"{pfx}.w13_weight_scale"
            k_w2 = f"{pfx}.w2_weight"
            k_w2s = f"{pfx}.w2_weight_scale"

            if is_nvfp4:
                w13_amax = f.read_tensor(f"{pfx}.w13_weight_amax").float().numpy()
                w13_denom = float(f.read_tensor(f"{pfx}.w13_weight_outer_scale_denominator").float().item())
                w2_amax = f.read_tensor(f"{pfx}.w2_weight_amax").float().numpy()
                w2_denom = float(f.read_tensor(f"{pfx}.w2_weight_outer_scale_denominator").float().item())
                assert w13_denom > 0.0 and w2_denom > 0.0
                with open(out_bin, "wb") as bf:
                    for e in range(NUM_EXPERTS):
                        bf.write(f.read_raw(k_w13, e * NVFP4_W13_BYTES, NVFP4_W13_BYTES))
                        bf.write(f.read_raw(k_w13s, e * NVFP4_W13_SCALE_BYTES, NVFP4_W13_SCALE_BYTES))
                        bf.write(f.read_raw(k_w2, e * NVFP4_W2_BYTES, NVFP4_W2_BYTES))
                        bf.write(f.read_raw(k_w2s, e * NVFP4_W2_SCALE_BYTES, NVFP4_W2_SCALE_BYTES))
                        bf.write(struct.pack("<ffff", float(w13_amax[e] / w13_denom), float(w2_amax[e] / w2_denom), 0.0, 0.0))
            else:
                with open(out_bin, "wb") as bf:
                    for e in range(NUM_EXPERTS):
                        bf.write(f.read_raw(k_w13, e * MXFP8_W13_BYTES, MXFP8_W13_BYTES))
                        bf.write(f.read_raw(k_w13s, e * MXFP8_W13_SCALE_BYTES, MXFP8_W13_SCALE_BYTES))
                        bf.write(f.read_raw(k_w2, e * MXFP8_W2_BYTES, MXFP8_W2_BYTES))
                        bf.write(f.read_raw(k_w2s, e * MXFP8_W2_SCALE_BYTES, MXFP8_W2_SCALE_BYTES))

            actual = out_bin.stat().st_size
            assert actual == expected_bytes, f"L{li}: wrote {actual} != {expected_bytes}"
            kind = "NVFP4" if is_nvfp4 else "MXFP8"
            print(f"  Packed layer_{li:02d}.bin [{kind}] ({actual / (1024**2):.2f} MiB) in {time.perf_counter()-t0:.2f}s", flush=True)

    # 4. Pack optional DSpark (mtp.safetensors) untouched native BF16 draft head!
    mtp_path = hf_dir / "mtp.safetensors"
    has_dspark = False
    if mtp_path.is_file():
        dspark_pt = out_dir / "dspark_weights.pt"
        dspark_w1 = out_dir / "dspark_markov_w1.bin"
        w1_bytes = VOCAB_SIZE_UNPADDED * 256 * 2
        if force or not (dspark_pt.is_file() and dspark_w1.is_file() and dspark_w1.stat().st_size == w1_bytes):
            t0 = time.perf_counter()
            print(f"  Packing untouched BF16 DSpark draft weights from {mtp_path.name}...", flush=True)
            with SafetensorsStreamReader(mtp_path) as mf:
                # Host-RAM Markov W1 embedding table [200058, 256] BF16 (102.4 MiB, 0 MB VRAM!)
                dspark_w1.write_bytes(mf.read_raw("markov_head.markov_w1.weight", 0, w1_bytes))

                ds: dict[str, torch.Tensor] = {}
                fuse_w = mf.read_tensor("fuse_weight").float()
                ds["fuse_alpha"] = torch.softmax(fuse_w, dim=-1).contiguous()  # [4, 4] FP32
                ds["mask_embed"] = mf.read_tensor("mask_embed").float().contiguous()  # [2304] FP32
                ds["out_norm"] = mf.read_tensor("norm.weight").float().contiguous()   # [2304] FP32
                ds["markov_ctx_norm"] = mf.read_tensor("markov_head.dflare_norm.weight").float().contiguous()
                ds["rnn_proj_w"] = mf.read_tensor("markov_head.rnn_proj.weight").to(torch.bfloat16).contiguous()     # [768, 5120]
                ds["rnn_proj_b"] = mf.read_tensor("markov_head.rnn_proj.bias").float().contiguous()                  # [768]
                ds["hidden_out_w"] = mf.read_tensor("markov_head.hidden_out.weight").to(torch.bfloat16).contiguous() # [2304, 256]
                ds["hidden_out_b"] = mf.read_tensor("markov_head.hidden_out.bias").float().contiguous()              # [2304]

                for il in range(3):
                    p = f"layers.{il}."
                    ds[f"L{il}.dflare_norm"] = mf.read_tensor(p + "dflare_norm.weight").float().contiguous()
                    ds[f"L{il}.input_layernorm"] = mf.read_tensor(p + "input_layernorm.weight").float().contiguous()
                    ds[f"L{il}.post_attention_layernorm"] = mf.read_tensor(p + "post_attention_layernorm.weight").float().contiguous()
                    ds[f"L{il}.q_norm"] = mf.read_tensor(p + "self_attn.q_norm.weight").float().contiguous()
                    ds[f"L{il}.k_norm"] = mf.read_tensor(p + "self_attn.k_norm.weight").float().contiguous()
                    ds[f"L{il}.k_norm_ctx"] = mf.read_tensor(p + "self_attn.k_norm_ctx.weight").float().contiguous()
                    ds[f"L{il}.wq"] = mf.read_tensor(p + "self_attn.q_proj.weight").to(torch.bfloat16).contiguous()
                    ds[f"L{il}.wk"] = mf.read_tensor(p + "self_attn.k_proj.weight").to(torch.bfloat16).contiguous()
                    ds[f"L{il}.wv"] = mf.read_tensor(p + "self_attn.v_proj.weight").to(torch.bfloat16).contiguous()
                    ds[f"L{il}.wo"] = mf.read_tensor(p + "self_attn.o_proj.weight").to(torch.bfloat16).contiguous()
                    ds[f"L{il}.wk_ctx"] = mf.read_tensor(p + "self_attn.k_proj_ctx.weight").to(torch.bfloat16).contiguous()
                    ds[f"L{il}.wv_ctx"] = mf.read_tensor(p + "self_attn.v_proj_ctx.weight").to(torch.bfloat16).contiguous()
                    ds[f"L{il}.w_gate"] = mf.read_tensor(p + "mlp.gate_proj.weight").to(torch.bfloat16).contiguous()
                    ds[f"L{il}.w_up"] = mf.read_tensor(p + "mlp.up_proj.weight").to(torch.bfloat16).contiguous()
                    ds[f"L{il}.w_down"] = mf.read_tensor(p + "mlp.down_proj.weight").to(torch.bfloat16).contiguous()
                torch.save(ds, str(dspark_pt))
                del ds
            print(
                f"  Packed dspark_weights.pt ({dspark_pt.stat().st_size / (1024**2):.2f} MiB) + "
                f"dspark_markov_w1.bin ({w1_bytes / (1024**2):.2f} MiB) in {time.perf_counter()-t0:.2f}s",
                flush=True,
            )
        else:
            print("  [skip] DSpark weights already packed", flush=True)
        has_dspark = True

    manifest = {
        "model": HF_MODEL_REPO,
        "format": "ossinky_v2_untouched_nvfp4_mxfp8_dspark" if has_dspark else "ossinky_v1_untouched_nvfp4_mxfp8",
        "num_phys_layers": NUM_PHYS_LAYERS,
        "num_experts": NUM_EXPERTS,
        "nvfp4_layers": list(range(MXFP8_FIRST_LAYER)),
        "mxfp8_layers": list(range(MXFP8_FIRST_LAYER, NUM_PHYS_LAYERS)),
        "nvfp4_expert_bytes": NVFP4_EXPERT_BYTES,
        "mxfp8_expert_bytes": MXFP8_EXPERT_BYTES,
        "vocab_unpadded": VOCAB_SIZE_UNPADDED,
        "dspark_packed": has_dspark,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Done! Packed untouched Inkling-2-Mini text weights into {out_dir} in {time.perf_counter()-t_all:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Download & pack untouched native NVFP4+MXFP8 weights for OSS-Inky")
    ap.add_argument("--download", action="store_true", help="Download Inkling-2-Mini from Hugging Face first")
    ap.add_argument("--hf-dir", default=HF_MODEL_DIR)
    ap.add_argument("--out-dir", default=WEIGHTS_DIR)
    ap.add_argument("--force", action="store_true", help="Overwrite existing packed files")
    args = ap.parse_args()

    hf_dir = Path(args.hf_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    if args.download:
        download_hf_model(hf_dir)
    pack_weights(hf_dir, out_dir, force=args.force)


if __name__ == "__main__":
    main()
