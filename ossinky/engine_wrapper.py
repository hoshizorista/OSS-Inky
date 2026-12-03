"""Cross-platform ctypes wrapper for the native OSS-Inky C++/CUDA engine."""
from __future__ import annotations

import ctypes
import os
import platform
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

from .config import (
    D_KV,
    D_MODEL,
    ENGINE_DIR,
    IS_GLOBAL_PHYS,
    LOOP_CORE_END,
    LOOP_CORE_START,
    NUM_LOGICAL_LAYERS,
    NUM_PHYS_LAYERS,
    NUM_SWA_KV_SLOTS,
    SCONV_STATE_LEN,
    SLIDING_WINDOW,
    VOCAB_SIZE_UNPADDED,
    WEIGHTS_DIR,
)

SCONV_TOTAL_CH = 2 * D_KV + 2 * D_MODEL  # 6656
SWA_SNAPSHOT_BYTES = NUM_SWA_KV_SLOTS * SLIDING_WINDOW * D_KV * 2  # 80 MiB per K or V (160 MiB total)
CONV_SNAPSHOT_BYTES = NUM_LOGICAL_LAYERS * SCONV_TOTAL_CH * SCONV_STATE_LEN * 4  # 3.66 MiB
DSPARK_LAYERS = 3
DSPARK_BLOCK_SIZE = 8
DSPARK_SWA_RING = 2048


class ProfileStats(ctypes.Structure):
    _fields_ = [
        ("last_tok_total_ms", ctypes.c_double),
        ("last_tok_dma_wait_ms", ctypes.c_double),
        ("last_tok_lmhead_ms", ctypes.c_double),
        ("nvfp4_hits", ctypes.c_uint64),
        ("nvfp4_misses", ctypes.c_uint64),
        ("mxfp8_hits", ctypes.c_uint64),
        ("mxfp8_misses", ctypes.c_uint64),
        ("prefetch_issued", ctypes.c_uint64),
        ("prefetch_hits", ctypes.c_uint64),
        ("nvfp4_cache_slots", ctypes.c_int32),
        ("mxfp8_cache_slots", ctypes.c_int32),
        ("kv_cap_global", ctypes.c_int32),
        ("hybrid_v_enabled", ctypes.c_int32),
        ("total_vram_bytes", ctypes.c_uint64),
        ("pinned_host_bytes", ctypes.c_uint64),
        ("moe_total_routed", ctypes.c_uint64),
        ("moe_kept_experts", ctypes.c_uint64),
    ]


def _find_engine_lib() -> Path:
    env_p = os.environ.get("OSSINKY_ENGINE_LIB")
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    name = "ossinky_engine.dll" if platform.system() == "Windows" else "libossinky_engine.so"
    cand = Path(ENGINE_DIR) / name
    if not cand.is_file():
        raise FileNotFoundError(
            f"Compiled OSS-Inky CUDA library not found at {cand}. "
            f"Compile it first with engine/build_windows.ps1 or engine/build_linux.sh."
        )
    return cand


def _query_nvidia_smi_used_mib() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            timeout=2.0,
            stderr=subprocess.DEVNULL,
        ).decode("utf-8").strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return 0.0


def _u16_ptr(t: torch.Tensor):
    arr = t.contiguous().view(torch.uint16).numpy()
    return arr, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))


def _f32_ptr(t: torch.Tensor):
    arr = t.float().contiguous().numpy()
    return arr, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


class OSSInkyEngine:
    """High-level wrapper around the native C++/CUDA OSS-Inky engine."""

    def __init__(
        self,
        weights_dir: str = WEIGHTS_DIR,
        kv_cap_global: int = 32768,
        hybrid_v: bool | None = None,
        lookahead_prefetch: bool = True,
        max_vram_ceiling_bytes: int | None = None,
        enable_dspark: bool = True,
        dspark_stream_weights: bool | None = None,
        moe_prune: str | None = None,
        spec_relax: float | None = None,
    ):
        self.weights_dir = Path(weights_dir).resolve()
        self.kv_cap_global = int(kv_cap_global)
        self.hybrid_v = (self.kv_cap_global > 16384) if hybrid_v is None else bool(hybrid_v)
        if max_vram_ceiling_bytes is None:
            env_gb = os.environ.get("OSSINKY_VRAM_GB")
            if env_gb:
                self.ceiling_bytes = int(float(env_gb) * 1e9)
            elif platform.system() == "Windows":
                # Windows WDDM-safe ceiling with contiguous slabs + dynamic 448 MiB driver headroom
                # (reclaims ~400-550 MiB previously idle at 32K/64K while keeping 0 Shared RAM paging!)
                self.ceiling_bytes = 5_250_000_000
            else:
                self.ceiling_bytes = 5_200_000_000
        else:
            self.ceiling_bytes = int(max_vram_ceiling_bytes)

        self.enable_dspark = bool(enable_dspark)
        if dspark_stream_weights is None:
            env_ds_stream = os.environ.get("OSSINKY_DSPARK_STREAM")
            if env_ds_stream is not None:
                self.dspark_stream_weights = bool(int(env_ds_stream))
            else:
                # Auto Streamed Pinned on <= 6 GB GPUs (saves 423 MiB VRAM = +76 NVFP4/+12 MXFP8 slots & enables 64K!);
                # Auto Resident VRAM on >= 8 GB GPUs (override with OSSINKY_DSPARK_STREAM=0/1).
                self.dspark_stream_weights = (self.ceiling_bytes <= 5_500_000_000)
        else:
            self.dspark_stream_weights = bool(dspark_stream_weights)
        self.dspark_loaded = False
        self.dspark_active = False

        lib_path = _find_engine_lib()
        if platform.system() == "Windows":
            # Ensure CUDA bin dirs are in DLL search path
            for cand in [
                os.environ.get("CUDA_PATH", ""),
                r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8",
                r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6",
                r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4",
            ]:
                if cand:
                    bdir = Path(cand) / "bin"
                    if bdir.is_dir():
                        os.add_dll_directory(str(bdir))
                        break
        self.lib = ctypes.CDLL(str(lib_path))
        self._bind_abi()

        self.handle = self.lib.ossinky_create()
        if not self.handle:
            raise RuntimeError("ossinky_create() failed")

        try:
            self._load_all_weights()
            rc = self.lib.ossinky_finalize_caches(
                self.handle,
                ctypes.c_int(self.kv_cap_global),
                ctypes.c_int(1 if self.hybrid_v else 0),
                ctypes.c_uint64(self.ceiling_bytes),
            )
            if rc != 0:
                raise RuntimeError(f"ossinky_finalize_caches failed with rc={rc}")
            self.set_lookahead(lookahead_prefetch)
            self.spec_relax: float = 0.0
            self.moe_prune_label: str = "off"
            self.moe_prune_active_preset: str = "off"
            self.moe_prune_phases: tuple[str, str, str] | None = None
            self.moe_prune_think_cap: int = 0
            self.moe_prune_long_think_preset: str | None = None
            if moe_prune is not None:
                self.set_moe_prune(moe_prune)
            elif os.environ.get("OSSINKY_MOE_PRUNE"):
                self.set_moe_prune(os.environ["OSSINKY_MOE_PRUNE"])
            if spec_relax is not None:
                self.set_spec_relax(spec_relax)
            elif os.environ.get("OSSINKY_SPEC_RELAX"):
                self.set_spec_relax(float(os.environ["OSSINKY_SPEC_RELAX"]))
            _mi = self.get_mem_info()
            self.nvfp4_cache_slots = int(_mi["nvfp4_cache_slots"])
            self.mxfp8_cache_slots = int(_mi["mxfp8_cache_slots"])
        except Exception:
            self.close()
            raise

    def _bind_abi(self) -> None:
        vp = ctypes.c_void_p
        fp = ctypes.POINTER(ctypes.c_float)
        up = ctypes.POINTER(ctypes.c_uint16)
        cp = ctypes.c_char_p

        self.lib.ossinky_create.argtypes = []
        self.lib.ossinky_create.restype = vp
        self.lib.ossinky_destroy.argtypes = [vp]
        self.lib.ossinky_destroy.restype = None

        self.lib.ossinky_load_globals.argtypes = [vp, cp, cp, fp, fp, fp, fp]
        self.lib.ossinky_load_globals.restype = ctypes.c_int

        self.lib.ossinky_load_layer_weights.argtypes = [
            vp, ctypes.c_int,
            up, up, up, up, up, up, up,
            fp, fp, fp, fp,
            fp, fp, fp,
            fp, fp, fp, fp, fp, fp,
            fp, fp,
            fp, fp,
        ]
        self.lib.ossinky_load_layer_weights.restype = ctypes.c_int

        self.lib.ossinky_load_loop_controller.argtypes = [vp, ctypes.c_int, ctypes.c_int, up, up, up]
        self.lib.ossinky_load_loop_controller.restype = ctypes.c_int

        self.lib.ossinky_load_expert_layer.argtypes = [vp, ctypes.c_int, cp]
        self.lib.ossinky_load_expert_layer.restype = ctypes.c_int

        self.lib.ossinky_finalize_caches.argtypes = [vp, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
        self.lib.ossinky_finalize_caches.restype = ctypes.c_int

        self.lib.ossinky_set_lookahead.argtypes = [vp, ctypes.c_int]
        self.lib.ossinky_set_lookahead.restype = None

        self.lib.ossinky_set_cpu_moe.argtypes = [vp, ctypes.c_int, ctypes.c_float, ctypes.c_float]
        self.lib.ossinky_set_cpu_moe.restype = None

        self.lib.ossinky_set_moe_prune.argtypes = [vp, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int]
        self.lib.ossinky_set_moe_prune.restype = None

        self.lib.ossinky_set_spec_relax.argtypes = [vp, ctypes.c_float]
        self.lib.ossinky_set_spec_relax.restype = None

        self.lib.ossinky_clear_kv.argtypes = [vp]
        self.lib.ossinky_clear_kv.restype = None

        self.lib.ossinky_forward_token.argtypes = [vp, ctypes.c_int, ctypes.c_int, ctypes.c_int, fp]
        self.lib.ossinky_forward_token.restype = ctypes.c_int

        self.lib.ossinky_prefill_chunk.argtypes = [vp, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.c_int, fp]
        self.lib.ossinky_prefill_chunk.restype = ctypes.c_int

        self.lib.ossinky_export_swa_conv.argtypes = [vp, vp, vp, vp]
        self.lib.ossinky_export_swa_conv.restype = ctypes.c_int

        self.lib.ossinky_import_swa_conv.argtypes = [vp, vp, vp, vp]
        self.lib.ossinky_import_swa_conv.restype = ctypes.c_int

        self.lib.ossinky_restore_global_v_hot.argtypes = [vp, ctypes.c_int]
        self.lib.ossinky_restore_global_v_hot.restype = ctypes.c_int

        self.lib.ossinky_get_stats.argtypes = [vp, ctypes.POINTER(ProfileStats)]
        self.lib.ossinky_get_stats.restype = None

        self.lib.ossinky_get_last_taps.argtypes = [vp, fp]
        self.lib.ossinky_get_last_taps.restype = ctypes.c_int

        self.lib.ossinky_load_dspark_globals.argtypes = [
            vp, cp, fp, fp, fp, fp, up, fp, up, fp, ctypes.c_int
        ]
        self.lib.ossinky_load_dspark_globals.restype = ctypes.c_int

        self.lib.ossinky_load_dspark_layer.argtypes = [
            vp, ctypes.c_int,
            fp, fp, fp, fp, fp, fp,
            up, up, up, up, up, up, up, up, up,
        ]
        self.lib.ossinky_load_dspark_layer.restype = ctypes.c_int

        self.lib.ossinky_set_dspark_active.argtypes = [vp, ctypes.c_int]
        self.lib.ossinky_set_dspark_active.restype = None

        self.lib.ossinky_dspark_draft.argtypes = [
            vp, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int), fp, fp,
        ]
        self.lib.ossinky_dspark_draft.restype = ctypes.c_int

        self.lib.ossinky_verify_batch.argtypes = [vp, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, fp]
        self.lib.ossinky_verify_batch.restype = ctypes.c_int

        self.lib.ossinky_verify_and_sample.argtypes = [
            vp, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), fp,
        ]
        self.lib.ossinky_verify_and_sample.restype = ctypes.c_int

        self.lib.ossinky_forward_and_sample.argtypes = [
            vp, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int), fp,
        ]
        self.lib.ossinky_forward_and_sample.restype = ctypes.c_int

        self.lib.ossinky_get_last_logits.argtypes = [vp, fp]
        self.lib.ossinky_get_last_logits.restype = ctypes.c_int

        self.lib.ossinky_get_verified_logits.argtypes = [vp, ctypes.c_int, fp]
        self.lib.ossinky_get_verified_logits.restype = ctypes.c_int

        self.lib.ossinky_commit_speculative.argtypes = [vp, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        self.lib.ossinky_commit_speculative.restype = ctypes.c_int

        self.lib.ossinky_export_dspark_state.argtypes = [vp, vp, vp, vp]
        self.lib.ossinky_export_dspark_state.restype = ctypes.c_int

        self.lib.ossinky_import_dspark_state.argtypes = [vp, vp, vp, vp]
        self.lib.ossinky_import_dspark_state.restype = ctypes.c_int

        self.lib.ossinky_reset_stats.argtypes = [vp]
        self.lib.ossinky_reset_stats.restype = None

    def _load_all_weights(self) -> None:
        res_path = self.weights_dir / "resident_gpu.pt"
        embed_path = self.weights_dir / "embed_bf16.bin"
        unembed_path = self.weights_dir / "unembed_bf16.bin"
        for p in (res_path, embed_path, unembed_path):
            if not p.is_file():
                raise FileNotFoundError(f"Missing packed weight file: {p}. Run scripts/prepare_weights.py first.")

        res: dict[str, torch.Tensor] = torch.load(str(res_path), map_location="cpu", weights_only=True)

        a_en, p_en = _f32_ptr(res["embed_norm"])
        a_fn, p_fn = _f32_ptr(res["final_norm"])
        a_oq, p_oq = _f32_ptr(res["attn_res_output_query"])
        a_mq, p_mq = _f32_ptr(res["loop_msg_queries"])
        rc = self.lib.ossinky_load_globals(
            self.handle,
            str(embed_path).encode("utf-8"),
            str(unembed_path).encode("utf-8"),
            p_en, p_fn, p_oq, p_mq,
        )
        if rc != 0:
            raise RuntimeError(f"ossinky_load_globals failed rc={rc}")
        del a_en, a_fn, a_oq, a_mq

        null_fp = ctypes.POINTER(ctypes.c_float)()
        for li in range(NUM_PHYS_LAYERS):
            is_g = IS_GLOBAL_PHYS[li]
            keep = []

            def bf(key: str):
                arr, ptr = _u16_ptr(res[f"L{li}.{key}"])
                keep.append(arr)
                return ptr

            def f32(key: str):
                arr, ptr = _f32_ptr(res[f"L{li}.{key}"])
                keep.append(arr)
                return ptr

            if is_g:
                n0, n1, n2 = f32("q_input_norm"), f32("k_input_norm"), f32("v_input_norm")
                ks, vs = f32("k_sconv_static"), f32("v_sconv_static")
                ksp, vsp = f32("k_sconv_proj"), f32("v_sconv_proj")
            else:
                n0, n1, n2 = f32("attn_norm"), null_fp, null_fp
                ks, vs = f32("k_sconv"), f32("v_sconv")
                ksp, vsp = null_fp, null_fp

            aq = f32("attn_res_attn_q") if li > 0 else null_fp
            mq = f32("attn_res_mlp_q")

            rc = self.lib.ossinky_load_layer_weights(
                self.handle, li,
                bf("wq"), bf("wk"), bf("wv"), bf("wo"), bf("gate_attn"), bf("wr"), bf("sink_proj"),
                n0, n1, n2, f32("mlp_norm"),
                f32("q_l2_scale"), f32("rel_l2_scale"), f32("rel_proj"),
                ks, vs, ksp, vsp, f32("attn_sconv"), f32("mlp_sconv"),
                f32("router_w"), f32("router_b"),
                aq, mq,
            )
            if rc != 0:
                raise RuntimeError(f"ossinky_load_layer_weights L{li} failed rc={rc}")

            if LOOP_CORE_START <= li < LOOP_CORE_END:
                for ci in range(4):
                    a_d, p_d = _u16_ptr(res[f"L{li}.ctrl{ci}_down"])
                    a_f, p_f = _u16_ptr(res[f"L{li}.ctrl{ci}_forget"])
                    a_g, p_g = _u16_ptr(res[f"L{li}.ctrl{ci}_gain"])
                    rc = self.lib.ossinky_load_loop_controller(self.handle, li, ci, p_d, p_f, p_g)
                    if rc != 0:
                        raise RuntimeError(f"ossinky_load_loop_controller L{li} c{ci} failed rc={rc}")
                    del a_d, a_f, a_g
            keep.clear()

        del res
        import gc
        gc.collect()

        # Load untouched native BF16 DSpark draft head BEFORE expert layers so Streamed mode (64K)
        # ALWAYS gets pinned DMA memory (12.5 GB/s) and Resident mode reserves VRAM cleanly first!
        ds_pt = self.weights_dir / "dspark_weights.pt"
        ds_w1 = self.weights_dir / "dspark_markov_w1.bin"
        if self.enable_dspark and ds_pt.is_file() and ds_w1.is_file():
            self._load_dspark_weights(ds_pt, ds_w1)

        # Load expert layers in bandwidth-critical priority order so BOTH the 3x-visited Loop Core (7.90 GB)
        # AND the 4 larger MXFP8 coda layers (4.58 GB, 8.94 MB/exp) ALWAYS get direct cudaHostAlloc pinned DMA
        # (12.48 GB total fits cleanly inside 32 GB Windows pinned quota!)
        load_order = (
            list(range(LOOP_CORE_START, LOOP_CORE_END))
            + list(range(20, NUM_PHYS_LAYERS))
            + list(range(0, LOOP_CORE_START))
            + list(range(LOOP_CORE_END, 20))
        )
        for li in load_order:
            epath = self.weights_dir / "experts" / f"layer_{li:02d}.bin"
            if not epath.is_file():
                raise FileNotFoundError(f"Missing expert layer file: {epath}")
            rc = self.lib.ossinky_load_expert_layer(self.handle, li, str(epath).encode("utf-8"))
            if rc != 0:
                raise RuntimeError(f"ossinky_load_expert_layer L{li} failed rc={rc}")

    def _load_dspark_weights(self, ds_pt: Path, ds_w1: Path) -> None:
        ds: dict[str, torch.Tensor] = torch.load(str(ds_pt), map_location="cpu", weights_only=True)
        keep = []

        def f32(key: str):
            arr, ptr = _f32_ptr(ds[key])
            keep.append(arr)
            return ptr

        def bf(key: str):
            arr, ptr = _u16_ptr(ds[key])
            keep.append(arr)
            return ptr

        rc = self.lib.ossinky_load_dspark_globals(
            self.handle,
            str(ds_w1).encode("utf-8"),
            f32("fuse_alpha"),
            f32("mask_embed"),
            f32("out_norm"),
            f32("markov_ctx_norm"),
            bf("rnn_proj_w"),
            f32("rnn_proj_b"),
            bf("hidden_out_w"),
            f32("hidden_out_b"),
            ctypes.c_int(1 if self.dspark_stream_weights else 0),
        )
        if rc != 0:
            raise RuntimeError(f"ossinky_load_dspark_globals failed rc={rc}")
        keep.clear()

        for il in range(DSPARK_LAYERS):
            p = f"L{il}."
            rc = self.lib.ossinky_load_dspark_layer(
                self.handle, il,
                f32(p + "dflare_norm"),
                f32(p + "input_layernorm"),
                f32(p + "post_attention_layernorm"),
                f32(p + "q_norm"),
                f32(p + "k_norm"),
                f32(p + "k_norm_ctx"),
                bf(p + "wq"), bf(p + "wk"), bf(p + "wv"), bf(p + "wo"),
                bf(p + "wk_ctx"), bf(p + "wv_ctx"),
                bf(p + "w_gate"), bf(p + "w_up"), bf(p + "w_down"),
            )
            if rc != 0:
                raise RuntimeError(f"ossinky_load_dspark_layer L{il} failed rc={rc}")
            keep.clear()

        del ds
        import gc
        gc.collect()
        self.dspark_loaded = True
        self.dspark_active = True

    def set_dspark_active(self, active: bool) -> None:
        self.dspark_active = bool(active) and self.dspark_loaded
        self.lib.ossinky_set_dspark_active(self.handle, ctypes.c_int(1 if self.dspark_active else 0))

    def dspark_draft(
        self,
        anchor_tok: int,
        anchor_pos: int,
        k_max: int = 7,
        prob_thresh: float = 0.35,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        seed: int = 0,
        return_logits: bool = False,
    ) -> tuple[list[int], list[float], np.ndarray | None]:
        if not self.dspark_loaded or not self.dspark_active or k_max <= 0:
            return [], [], None
        k_clamped = min(int(k_max), DSPARK_BLOCK_SIZE - 1)
        out_ids = np.empty(DSPARK_BLOCK_SIZE, dtype=np.int32)
        out_probs = np.empty(DSPARK_BLOCK_SIZE, dtype=np.float32)
        need_logits = bool(return_logits and temperature > 0.0)
        if need_logits:
            out_logits = np.empty((k_clamped, VOCAB_SIZE_UNPADDED), dtype=np.float32)
            lg_ptr = out_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            out_logits = None
            lg_ptr = ctypes.POINTER(ctypes.c_float)()

        n_draft = self.lib.ossinky_dspark_draft(
            self.handle,
            ctypes.c_int(int(anchor_tok)),
            ctypes.c_int(int(anchor_pos)),
            ctypes.c_int(k_clamped),
            ctypes.c_float(float(prob_thresh)),
            ctypes.c_float(float(temperature)),
            ctypes.c_float(float(top_p)),
            ctypes.c_int(int(top_k)),
            ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
            out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            out_probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            lg_ptr,
        )
        if n_draft < 0:
            raise RuntimeError(f"ossinky_dspark_draft failed rc={n_draft}")
        ids = [int(out_ids[i]) for i in range(n_draft)]
        probs = [float(out_probs[i]) for i in range(n_draft)]
        return ids, probs, (out_logits[:n_draft] if out_logits is not None else None)

    def verify_batch(self, token_ids: list[int], start_pos: int) -> np.ndarray:
        arr = np.ascontiguousarray(token_ids, dtype=np.int32)
        B = int(arr.shape[0])
        if B <= 0 or B > DSPARK_BLOCK_SIZE:
            raise ValueError(f"verify_batch B={B} out of range 1..{DSPARK_BLOCK_SIZE}")
        out = np.empty((B, VOCAB_SIZE_UNPADDED), dtype=np.float32)
        rc = self.lib.ossinky_verify_batch(
            self.handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            ctypes.c_int(B),
            ctypes.c_int(int(start_pos)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"ossinky_verify_batch failed rc={rc} (B={B}, start={start_pos})")
        return out

    def verify_and_sample(
        self,
        token_ids: list[int],
        start_pos: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        seed: int = 0,
        is_pld: bool = False,
    ) -> tuple[list[int], int, float]:
        """Pure-C++ exact lossless verify + Leviathan rejection sampling (supports both DSpark & 0-ms PLD!)."""
        arr = np.ascontiguousarray(token_ids, dtype=np.int32)
        B = int(arr.shape[0])
        out_emitted = np.empty(B, dtype=np.int32)
        n_acc = ctypes.c_int(0)
        bonus_top1_p = ctypes.c_float(1.0)
        rc = self.lib.ossinky_verify_and_sample(
            self.handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            ctypes.c_int(B),
            ctypes.c_int(int(start_pos)),
            ctypes.c_float(float(temperature)),
            ctypes.c_float(float(top_p)),
            ctypes.c_int(int(top_k)),
            ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
            ctypes.c_int(1 if is_pld else 0),
            out_emitted.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            ctypes.byref(n_acc),
            ctypes.byref(bonus_top1_p),
        )
        if rc != 0:
            raise RuntimeError(f"ossinky_verify_and_sample failed rc={rc} (B={B}, start={start_pos})")
        na = int(n_acc.value)
        return [int(out_emitted[i]) for i in range(na + 1)], na, float(bonus_top1_p.value)

    def forward_and_sample(
        self,
        token_id: int,
        pos: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        seed: int = 0,
    ) -> tuple[int, float]:
        out_tok = ctypes.c_int(0)
        out_top1 = ctypes.c_float(1.0)
        rc = self.lib.ossinky_forward_and_sample(
            self.handle,
            ctypes.c_int(int(token_id)),
            ctypes.c_int(int(pos)),
            ctypes.c_float(float(temperature)),
            ctypes.c_float(float(top_p)),
            ctypes.c_int(int(top_k)),
            ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
            ctypes.byref(out_tok),
            ctypes.byref(out_top1),
        )
        if rc != 0:
            raise RuntimeError(f"ossinky_forward_and_sample failed rc={rc} (tok={token_id}, pos={pos})")
        return int(out_tok.value), float(out_top1.value)

    def get_last_logits(self) -> np.ndarray:
        out = np.empty(VOCAB_SIZE_UNPADDED, dtype=np.float32)
        rc = self.lib.ossinky_get_last_logits(self.handle, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        if rc != 0:
            raise RuntimeError(f"ossinky_get_last_logits failed rc={rc}")
        return out

    def get_verified_logits(self, idx: int) -> np.ndarray:
        out = np.empty(VOCAB_SIZE_UNPADDED, dtype=np.float32)
        rc = self.lib.ossinky_get_verified_logits(
            self.handle, ctypes.c_int(int(idx)), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        )
        if rc != 0:
            raise RuntimeError(f"ossinky_get_verified_logits failed rc={rc} (idx={idx})")
        return out

    def commit_speculative(self, start_pos: int, B: int, n_commit: int) -> None:
        rc = self.lib.ossinky_commit_speculative(
            self.handle, ctypes.c_int(int(start_pos)), ctypes.c_int(int(B)), ctypes.c_int(int(n_commit))
        )
        if rc != 0:
            raise RuntimeError(f"ossinky_commit_speculative failed rc={rc} (start={start_pos}, B={B}, n_commit={n_commit})")

    def export_dspark_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if not self.dspark_loaded:
            return None
        k_buf = np.empty((2, DSPARK_SWA_RING, D_KV), dtype=np.uint16)
        v_buf = np.empty((2, DSPARK_SWA_RING, D_KV), dtype=np.uint16)
        f_buf = np.empty((D_MODEL,), dtype=np.float32)
        rc = self.lib.ossinky_export_dspark_state(self.handle, k_buf.ctypes.data, v_buf.ctypes.data, f_buf.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"ossinky_export_dspark_state failed rc={rc}")
        return k_buf, v_buf, f_buf

    def import_dspark_state(self, k_buf: np.ndarray, v_buf: np.ndarray, f_buf: np.ndarray) -> None:
        if not self.dspark_loaded:
            return
        rc = self.lib.ossinky_import_dspark_state(self.handle, k_buf.ctypes.data, v_buf.ctypes.data, f_buf.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"ossinky_import_dspark_state failed rc={rc}")

    def set_lookahead(self, enabled: bool) -> None:
        self.lib.ossinky_set_lookahead(self.handle, ctypes.c_int(1 if enabled else 0))

    def set_cpu_moe(self, enabled: bool, frac_nv: float = 0.60, frac_mx: float = 0.50) -> None:
        self.lib.ossinky_set_cpu_moe(
            self.handle,
            ctypes.c_int(1 if enabled else 0),
            ctypes.c_float(float(frac_nv)),
            ctypes.c_float(float(frac_mx)),
        )

    ADAPTIVE_MOE_PRUNE_MODES: dict[str, tuple[str, str, str, int, str | None]] = {
        # mode_name: (prefill_preset, thinking_preset, output_preset, long_think_cap_tokens, long_think_preset)
        "smart": ("off", "balanced", "turbo", 0, None),
        "smart-exact": ("off", "off", "ultra", 512, "balanced"),
    }

    def _apply_moe_prune_raw(
        self,
        mode: str | int = "off",
        max_cold: int | None = None,
        cold_ratio: float | None = None,
        protect_coda: bool = False,
        force: bool = False,
    ) -> str:
        presets = {
            "off": (8, 8, 0.0),
            "0": (8, 8, 0.0),
            "none": (8, 8, 0.0),
            "balanced": (5, 2, 0.72),
            "fast": (4, 1, 0.80),
            "turbo": (3, 0, 1.01),
            "ultra": (2, 0, 1.01),
        }
        if isinstance(mode, int):
            min_k = max(1, min(8, mode))
            mc = 1 if max_cold is None else max(0, min(8, int(max_cold)))
            cr = 0.80 if cold_ratio is None else float(cold_ratio)
            lbl = "off" if (min_k >= 8 or cr <= 0.0) else f"{min_k}:{mc}:{cr:.2f}"
        else:
            s = str(mode).strip().lower()
            if s in presets:
                min_k, mc, cr = presets[s]
                lbl = "off" if min_k >= 8 else s
            elif ":" in s:
                parts = s.split(":")
                if len(parts) == 3:
                    min_k, mc, cr = max(1, min(8, int(parts[0]))), max(0, min(8, int(parts[1]))), max(0.0, float(parts[2]))
                elif len(parts) == 2:
                    min_k, mc, cr = max(1, min(8, int(parts[0]))), 1, max(0.0, float(parts[1]))
                else:
                    raise ValueError(f"Invalid moe_prune spec: {mode!r}")
                lbl = "off" if (min_k >= 8 and mc >= 8) or cr <= 0.0 else f"{min_k}:{mc}:{cr:.2f}"
            else:
                raise ValueError(
                    f"Unknown moe_prune preset: {mode!r} "
                    f"(use off|balanced|fast|turbo|ultra|smart|smart-exact|think->out|min_k:max_cold:ratio)"
                )
            if max_cold is not None:
                mc = max(0, min(8, int(max_cold)))
            if cold_ratio is not None:
                cr = max(0.0, float(cold_ratio))
        if (not force) and max_cold is None and cold_ratio is None and (not protect_coda) and lbl == self.moe_prune_active_preset:
            return lbl
        self.moe_prune_active_preset = lbl
        self.lib.ossinky_set_moe_prune(
            self.handle,
            ctypes.c_int(min_k),
            ctypes.c_int(mc),
            ctypes.c_float(cr),
            ctypes.c_int(1 if protect_coda else 0),
        )
        return lbl

    def set_moe_prune(
        self,
        mode: str | int = "off",
        max_cold: int | None = None,
        cold_ratio: float | None = None,
        protect_coda: bool = False,
    ) -> None:
        """Configure opt-in Tier-2 Cold-Budget Cache-Priority MoE tail pruning.
        Always keeps rank 0 (#1 weight) + ALL free VRAM/batch-shared hits, then adds cold misses up to min_k (+ max_cold heavy).
        Static presets: 'off' (exact Top-8), 'balanced' (5/2/0.72), 'fast' (4/1/0.80), 'turbo' (3/0/1.01), 'ultra' (2/0/1.01),
        or custom 'min_k:max_cold:ratio' (e.g. '4:1:0.80').
        Phase-aware adaptive modes (0.1 us zero-cost switching between <|thought|> and code/answer):
          - 'smart':       prefill=off -> thinking=balanced -> code/tools=turbo
          - 'smart-exact': prefill=off -> thinking=off (100% lossless!) -> code/tools=ultra
          - '<think>-><out>' custom pair (e.g. 'off->turbo' or 'fast->ultra', prefill=off)."""
        if isinstance(mode, str):
            s = mode.strip().lower()
            if s in self.ADAPTIVE_MOE_PRUNE_MODES:
                pre_p, thk_p, out_p, t_cap, lt_p = self.ADAPTIVE_MOE_PRUNE_MODES[s]
                self.moe_prune_phases = (pre_p, thk_p, out_p)
                self.moe_prune_think_cap = t_cap
                self.moe_prune_long_think_preset = lt_p
                self.moe_prune_label = s
                self._apply_moe_prune_raw(pre_p, force=True)
                return
            if "->" in s:
                parts = [p.strip() for p in s.split("->", 1)]
                if len(parts) != 2 or not parts[0] or not parts[1]:
                    raise ValueError(f"Invalid adaptive moe_prune pair: {mode!r} (expected e.g. 'off->turbo')")
                # Validate both endpoints before committing
                thk_lbl = self._apply_moe_prune_raw(parts[0], force=True)
                out_lbl = self._apply_moe_prune_raw(parts[1], force=True)
                self.moe_prune_phases = ("off", thk_lbl, out_lbl)
                self.moe_prune_think_cap = 0
                self.moe_prune_long_think_preset = None
                self.moe_prune_label = f"{thk_lbl}->{out_lbl}"
                self._apply_moe_prune_raw("off", force=True)
                return
        self.moe_prune_phases = None
        self.moe_prune_think_cap = 0
        self.moe_prune_long_think_preset = None
        lbl = self._apply_moe_prune_raw(mode, max_cold=max_cold, cold_ratio=cold_ratio, protect_coda=protect_coda, force=True)
        self.moe_prune_label = lbl

    def set_moe_prune_phase(self, phase: str, think_tokens: int = 0) -> str:
        """Apply the appropriate MoE pruning preset for the current generation phase when adaptive mode is active.
        phase: 'prefill' | 'thinking' | 'output'. Supports Long-Thought Auto-Gear when think_tokens >= moe_prune_think_cap!
        Zero-cost no-op for static presets or unchanged preset."""
        if self.moe_prune_phases is None:
            return self.moe_prune_active_preset
        if phase == "prefill":
            target = self.moe_prune_phases[0]
        elif phase == "thinking":
            if self.moe_prune_think_cap > 0 and self.moe_prune_long_think_preset and think_tokens >= self.moe_prune_think_cap:
                target = self.moe_prune_long_think_preset
            else:
                target = self.moe_prune_phases[1]
        else:
            target = self.moe_prune_phases[2]
        return self._apply_moe_prune_raw(target, force=False)

    def set_spec_relax(self, relax: float = 0.0) -> None:
        """Configure opt-in Tier-2 guarded relaxed speculative verify for temp > 0 (0.0 = 100% lossless Leviathan)."""
        r = max(0.0, min(1.0, float(relax)))
        self.spec_relax = r
        self.lib.ossinky_set_spec_relax(self.handle, ctypes.c_float(r))

    def clear_kv(self) -> None:
        self.lib.ossinky_clear_kv(self.handle)

    def forward_token(self, token_id: int, pos: int, compute_logits: bool = True) -> np.ndarray | None:
        if compute_logits:
            out = np.empty(VOCAB_SIZE_UNPADDED, dtype=np.float32)
            rc = self.lib.ossinky_forward_token(
                self.handle, ctypes.c_int(token_id), ctypes.c_int(pos), ctypes.c_int(1),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            if rc != 0:
                raise RuntimeError(f"ossinky_forward_token failed rc={rc} (tok={token_id}, pos={pos})")
            return out
        rc = self.lib.ossinky_forward_token(
            self.handle, ctypes.c_int(token_id), ctypes.c_int(pos), ctypes.c_int(0),
            ctypes.POINTER(ctypes.c_float)(),
        )
        if rc != 0:
            raise RuntimeError(f"ossinky_forward_token failed rc={rc} (tok={token_id}, pos={pos})")
        return None

    def prefill_chunk(self, token_ids: list[int], start_pos: int, compute_last_logits: bool = True) -> np.ndarray | None:
        arr = np.ascontiguousarray(token_ids, dtype=np.int32)
        n = int(arr.shape[0])
        if n == 0:
            return None
        if n == 1:
            return self.forward_token(int(arr[0]), start_pos, compute_logits=compute_last_logits)
        if compute_last_logits:
            out = np.empty(VOCAB_SIZE_UNPADDED, dtype=np.float32)
            rc = self.lib.ossinky_prefill_chunk(
                self.handle,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                ctypes.c_int(n),
                ctypes.c_int(start_pos),
                ctypes.c_int(1),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            if rc != 0:
                raise RuntimeError(f"ossinky_prefill_chunk failed rc={rc} (B={n}, start={start_pos})")
            return out
        rc = self.lib.ossinky_prefill_chunk(
            self.handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            ctypes.c_int(n),
            ctypes.c_int(start_pos),
            ctypes.c_int(0),
            ctypes.POINTER(ctypes.c_float)(),
        )
        if rc != 0:
            raise RuntimeError(f"ossinky_prefill_chunk failed rc={rc} (B={n}, start={start_pos})")
        return None

    def export_swa_conv(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        k_buf = np.empty((NUM_SWA_KV_SLOTS, SLIDING_WINDOW, D_KV), dtype=np.uint16)
        v_buf = np.empty((NUM_SWA_KV_SLOTS, SLIDING_WINDOW, D_KV), dtype=np.uint16)
        c_buf = np.empty((NUM_LOGICAL_LAYERS, SCONV_STATE_LEN, SCONV_TOTAL_CH), dtype=np.float32)
        rc = self.lib.ossinky_export_swa_conv(self.handle, k_buf.ctypes.data, v_buf.ctypes.data, c_buf.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"ossinky_export_swa_conv failed rc={rc}")
        return k_buf, v_buf, c_buf

    def import_swa_conv(self, k_buf: np.ndarray, v_buf: np.ndarray, c_buf: np.ndarray) -> None:
        rc = self.lib.ossinky_import_swa_conv(self.handle, k_buf.ctypes.data, v_buf.ctypes.data, c_buf.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"ossinky_import_swa_conv failed rc={rc}")

    def restore_global_v_hot(self, target_len: int) -> None:
        rc = self.lib.ossinky_restore_global_v_hot(self.handle, ctypes.c_int(target_len))
        if rc != 0:
            raise RuntimeError(f"ossinky_restore_global_v_hot failed rc={rc}")

    def get_stats(self) -> dict[str, Any]:
        st = ProfileStats()
        self.lib.ossinky_get_stats(self.handle, ctypes.byref(st))
        nv_tot = st.nvfp4_hits + st.nvfp4_misses
        mx_tot = st.mxfp8_hits + st.mxfp8_misses
        return {
            "last_tok_total_ms": st.last_tok_total_ms,
            "last_tok_dma_wait_ms": st.last_tok_dma_wait_ms,
            "last_tok_lmhead_ms": st.last_tok_lmhead_ms,
            "nvfp4_hits": st.nvfp4_hits,
            "nvfp4_misses": st.nvfp4_misses,
            "nvfp4_hit_rate": (st.nvfp4_hits / nv_tot) if nv_tot > 0 else 0.0,
            "mxfp8_hits": st.mxfp8_hits,
            "mxfp8_misses": st.mxfp8_misses,
            "mxfp8_hit_rate": (st.mxfp8_hits / mx_tot) if mx_tot > 0 else 0.0,
            "prefetch_issued": st.prefetch_issued,
            "prefetch_hits": st.prefetch_hits,
            "prefetch_precision": (st.prefetch_hits / st.prefetch_issued) if st.prefetch_issued > 0 else 0.0,
            "nvfp4_cache_slots": st.nvfp4_cache_slots,
            "mxfp8_cache_slots": st.mxfp8_cache_slots,
            "kv_cap_global": st.kv_cap_global,
            "hybrid_v_enabled": bool(st.hybrid_v_enabled),
            "total_vram_gb": st.total_vram_bytes / 1e9,
            "pinned_host_gb": st.pinned_host_bytes / 1e9,
            "moe_total_routed": st.moe_total_routed,
            "moe_kept_experts": st.moe_kept_experts,
            "avg_active_experts": (8.0 * st.moe_kept_experts / st.moe_total_routed) if st.moe_total_routed > 0 else 8.0,
        }

    def get_last_taps(self) -> np.ndarray:
        out = np.empty((4, D_MODEL), dtype=np.float32)
        rc = self.lib.ossinky_get_last_taps(self.handle, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        if rc != 0:
            raise RuntimeError(f"ossinky_get_last_taps failed rc={rc}")
        return out

    def reset_stats(self) -> None:
        self.lib.ossinky_reset_stats(self.handle)

    def get_mem_info(self) -> dict[str, Any]:
        st = self.get_stats()
        rss_gb = psutil.Process(os.getpid()).memory_info().rss / 1e9
        smi_mib = _query_nvidia_smi_used_mib()
        return {
            "total_engine_vram_gb": st["total_vram_gb"],
            "nvidia_smi_used_mib": smi_mib,
            "nvfp4_cache_slots": st["nvfp4_cache_slots"],
            "mxfp8_cache_slots": st["mxfp8_cache_slots"],
            "pinned_host_gb": st["pinned_host_gb"],
            "process_ram_rss_gb": rss_gb,
            "dspark_loaded": self.dspark_loaded,
            "dspark_active": self.dspark_active,
            "dspark_mode": ("STREAMED" if self.dspark_stream_weights else "RESIDENT") if self.dspark_loaded else "OFF",
        }

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.lib.ossinky_destroy(self.handle)
            self.handle = None
