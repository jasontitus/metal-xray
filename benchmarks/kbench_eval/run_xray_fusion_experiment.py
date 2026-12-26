#!/usr/bin/env python3
"""Gate 4 Multi-Kernel Subgraph Fusion A/B Experiment on DeepInfra (`DeepSeek` & `GLM-Flash`) + M4 Pro.

Tests whether `Metal X-Ray`'s Subgraph Fusion Planner (`plan_subgraph_fusion`) + `Apple9` Core-Fill
Dossier + Autotuner enables untuned LLMs to synthesize numerically verified (`atol=1e-2, rtol=1e-2`),
genuinely faster fused kernels compared to raw multi-kernel fusion prompts (`arm0_raw_fusion` vs
`arm2_xray_fusion`, max 2 turns, measured via symmetric ABBA GPU hardware timestamps on `Apple M4 Pro`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time
from typing import Any

import os
REPO_ROOT = Path(os.environ.get("INKLING_REPO", Path(__file__).resolve().parents[3] / "inkling-adaptive-loop"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_assisted_baselines import build_msl_hints, clean_compiler_err  # noqa: E402
from eval_openai_kbench import load_api_key, post_chat, split_think_tags  # noqa: E402
from prepare_metal_data import parse_kbench_response  # noqa: E402
from run_xray_ab_experiment import MSL_CHECKLIST_FOOTER, apply_defines_to_msl, strip_tuning_block  # noqa: E402
from metal_xray import (  # noqa: E402
    OpNode,
    SubgraphDAG,
    TensorEdge,
    plan_subgraph_fusion,
    render_chip_idiom_sheet,
    render_fusion_blueprint,
    resolve_chip_profile,
    run_probe_on_remote_mac,
)
from metal_xray.autotuner import host_failure  # noqa: E402

# Placeholder; point it at your own scoring Mac.
MINI_HOST = os.environ.get("METAL_XRAY_SCORING_HOST", "m4-mini.local")
SCORING_ATTEMPTS = 10
SCORING_RETRY_WAIT_S = 30.0


def build_fusion_tasks() -> list[dict[str, Any]]:
    return [
        # Task 1: S=1 Decode RMSNorm + 32-Expert Router QMV + Sigmoid Bias (Tests the 1-TG Core-Starvation Trap!)
        {
            "task_id": "sub1_norm_router_decode_s1",
            "summary": "Fuse S=1 decode RMSNorm ([1, 2048]) + Router Projection ([32, 2048]) + Sigmoid Bias ([1, 32])",
            "seq_len": 1,
            "dag": SubgraphDAG(
                name="sub1_norm_router_decode_s1",
                seq_len=1,
                tensors={
                    "y": TensorEdge("y", [1, 2048], 4.0, is_graph_input=True),
                    "x_norm": TensorEdge("x_norm", [1, 2048], 4.0),
                    "logits": TensorEdge("logits", [1, 32], 4.0),
                    "probs": TensorEdge("probs", [1, 32], 4.0, is_graph_output=True),
                },
                ops=[
                    OpNode("k1_rmsnorm", "row_reduce", ["y"], ["x_norm"], flops=4 * 2048, weight_bytes=2048 * 4, rows=1, cols=2048, reduction_dim=2048),
                    OpNode("k2_router_qmv", "tiny_proj", ["x_norm"], ["logits"], flops=2 * 2048 * 32, weight_bytes=32 * 2048 * 4, rows=1, cols=32, reduction_dim=2048),
                    OpNode("k3_sigmoid_bias", "elementwise", ["logits"], ["probs"], flops=4 * 32, weight_bytes=32 * 4, rows=1, cols=32),
                ],
            ),
            "buffers": [
                {"size_bytes": 1 * 2048 * 4, "init": "f32_rand"},               # 0: y [1, 2048]
                {"size_bytes": 2048 * 4, "init": "f32_rand"},                   # 1: nw [2048]
                {"size_bytes": 32 * 2048 * 4, "init": "f32_rand"},              # 2: rt [32, 2048]
                {"size_bytes": 32 * 4, "init": "f32_rand"},                     # 3: bias [32]
                {"size_bytes": 1 * 32 * 4, "init": "zeros", "writable": True},  # 4: probs [1, 32] (CHECKED OUTPUT)
                {"size_bytes": 1 * 2048 * 4, "init": "zeros", "writable": True},# 5: scratch x_norm (unfused only)
                {"size_bytes": 1 * 32 * 4, "init": "zeros", "writable": True},  # 6: scratch logits (unfused only)
            ],
            "check_buffer_index": 4,
            "fused_buffer_indices": [0, 1, 2, 3, 4],
            "abi_signature": (
                "kernel void fused_main(\n"
                "    device const float* y [[buffer(0)]],      // [1, 2048]\n"
                "    device const float* nw [[buffer(1)]],     // [2048]\n"
                "    device const float* rt [[buffer(2)]],     // [32, 2048] row-major per expert\n"
                "    device const float* bias [[buffer(3)]],   // [32]\n"
                "    device float* probs [[buffer(4)]]         // [1, 32] output\n"
                "    /* plus Metal thread/grid attributes */\n"
                ")"
            ),
            "reference_msl": r"""
#include <metal_stdlib>
using namespace metal;

kernel void ref_k1_rmsnorm(
    device const float* y [[buffer(0)]],
    device const float* nw [[buffer(1)]],
    device float* x_norm [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red[8];
    float ss = 0.0f;
    for (uint i = tid; i < 2048; i += 256) { float v = y[row * 2048 + i]; ss += v * v; }
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < 8) ? red[lane] : 0.0f;
    tot = simd_sum(tot);
    float inv = rsqrt(tot / 2048.0f + 1e-6f);
    for (uint i = tid; i < 2048; i += 256) x_norm[row * 2048 + i] = y[row * 2048 + i] * inv * nw[i];
}

kernel void ref_k2_router_qmv(
    device const float* x_norm [[buffer(0)]],
    device const float* rt [[buffer(1)]],
    device float* logits [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint ex = tgid.x * 4 + sg;
    uint row = tgid.y;
    if (ex >= 32) return;
    float acc = 0.0f;
    for (uint i = lane * 4; i < 2048; i += 128) {
        float4 xv = *reinterpret_cast<device const float4*>(x_norm + row * 2048 + i);
        float4 wv = *reinterpret_cast<device const float4*>(rt + ex * 2048 + i);
        acc += dot(xv, wv);
    }
    acc = simd_sum(acc);
    if (lane == 0) logits[row * 32 + ex] = acc;
}

kernel void ref_k3_sigmoid_bias(
    device const float* logits [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device float* probs [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= 32) return;
    float z = logits[gid.y * 32 + gid.x] + bias[gid.x];
    probs[gid.y * 32 + gid.x] = 1.0f / (1.0f + exp(-z));
}
""",
            "reference_steps": [
                {"function_name": "ref_k1_rmsnorm", "buffer_indices": [0, 1, 5], "grid": [1, 1, 1], "threads": [256, 1, 1]},
                {"function_name": "ref_k2_router_qmv", "buffer_indices": [5, 2, 6], "grid": [8, 1, 1], "threads": [128, 1, 1]},
                {"function_name": "ref_k3_sigmoid_bias", "buffer_indices": [6, 3, 4], "grid": [1, 1, 1], "threads": [32, 1, 1]},
            ],
        },
        # Task 2: Residual Add + Weighted RMSNorm + SiLU Gate (`S=16, D=2048`)
        {
            "task_id": "sub2_res_rmsnorm_silugate_s16",
            "summary": "Fuse Residual Add ([16, 2048]) + Weighted RMSNorm ([16, 2048]) + SiLU Gate ([16, 2048])",
            "seq_len": 16,
            "dag": SubgraphDAG(
                name="sub2_res_rmsnorm_silugate_s16",
                seq_len=16,
                tensors={
                    "x": TensorEdge("x", [16, 2048], 4.0, is_graph_input=True),
                    "res": TensorEdge("res", [16, 2048], 4.0, is_graph_input=True),
                    "gate": TensorEdge("gate", [16, 2048], 4.0, is_graph_input=True),
                    "h": TensorEdge("h", [16, 2048], 4.0),
                    "xn": TensorEdge("xn", [16, 2048], 4.0),
                    "out": TensorEdge("out", [16, 2048], 4.0, is_graph_output=True),
                },
                ops=[
                    OpNode("k1_res_add", "elementwise", ["x", "res"], ["h"], flops=16 * 2048, rows=16, cols=2048),
                    OpNode("k2_rmsnorm", "row_reduce", ["h"], ["xn"], flops=4 * 16 * 2048, weight_bytes=2048 * 4, rows=16, cols=2048, reduction_dim=2048),
                    OpNode("k3_silu_gate", "elementwise", ["xn", "gate"], ["out"], flops=5 * 16 * 2048, rows=16, cols=2048),
                ],
            ),
            "buffers": [
                {"size_bytes": 16 * 2048 * 4, "init": "f32_rand"},              # 0: x
                {"size_bytes": 16 * 2048 * 4, "init": "f32_rand"},              # 1: res
                {"size_bytes": 2048 * 4, "init": "f32_rand"},                   # 2: nw
                {"size_bytes": 16 * 2048 * 4, "init": "f32_rand"},              # 3: gate
                {"size_bytes": 16 * 2048 * 4, "init": "zeros", "writable": True}, # 4: out (CHECKED)
                {"size_bytes": 16 * 2048 * 4, "init": "zeros", "writable": True}, # 5: scratch h
                {"size_bytes": 16 * 2048 * 4, "init": "zeros", "writable": True}, # 6: scratch xn
            ],
            "check_buffer_index": 4,
            "fused_buffer_indices": [0, 1, 2, 3, 4],
            "abi_signature": (
                "kernel void fused_main(\n"
                "    device const float* x [[buffer(0)]],     // [16, 2048]\n"
                "    device const float* res [[buffer(1)]],   // [16, 2048]\n"
                "    device const float* nw [[buffer(2)]],    // [2048]\n"
                "    device const float* gate [[buffer(3)]],  // [16, 2048]\n"
                "    device float* out [[buffer(4)]]          // [16, 2048]\n"
                ")"
            ),
            "reference_msl": r"""
#include <metal_stdlib>
using namespace metal;

kernel void ref_s2_k1(device const float* x [[buffer(0)]], device const float* res [[buffer(1)]], device float* h [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid < 16 * 2048) h[gid] = x[gid] + res[gid];
}
kernel void ref_s2_k2(device const float* h [[buffer(0)]], device const float* nw [[buffer(1)]], device float* xn [[buffer(2)]],
                      uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[8];
    float ss = 0.0f;
    for (uint i = tid; i < 2048; i += 256) { float v = h[row * 2048 + i]; ss += v * v; }
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < 8) ? red[lane] : 0.0f;
    tot = simd_sum(tot);
    float inv = rsqrt(tot / 2048.0f + 1e-6f);
    for (uint i = tid; i < 2048; i += 256) xn[row * 2048 + i] = h[row * 2048 + i] * inv * nw[i];
}
kernel void ref_s2_k3(device const float* xn [[buffer(0)]], device const float* gate [[buffer(1)]], device float* out [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid < 16 * 2048) {
        float g = gate[gid];
        float silu_g = g / (1.0f + exp(-g));
        out[gid] = xn[gid] * silu_g;
    }
}
""",
            "reference_steps": [
                {"function_name": "ref_s2_k1", "buffer_indices": [0, 1, 5], "grid": [128, 1, 1], "threads": [256, 1, 1]},
                {"function_name": "ref_s2_k2", "buffer_indices": [5, 2, 6], "grid": [16, 1, 1], "threads": [256, 1, 1]},
                {"function_name": "ref_s2_k3", "buffer_indices": [6, 3, 4], "grid": [128, 1, 1], "threads": [256, 1, 1]},
            ],
        },
        # Task 3: Per-Head RMSNorm + RoPE + SoftClip (`B_H = 128` heads total `[S=8, H=16, HD=128]`)
        {
            "task_id": "sub3_headnorm_rope_clip_s8",
            "summary": "Fuse Per-Head RMSNorm ([128, 128]) + Interleaved RoPE + Tanh Soft-Clip (Inkling/Gemma head prep)",
            "seq_len": 8,
            "dag": SubgraphDAG(
                name="sub3_headnorm_rope_clip_s8",
                seq_len=8,
                tensors={
                    "q_in": TensorEdge("q_in", [128, 128], 4.0, is_graph_input=True),
                    "q_norm": TensorEdge("q_norm", [128, 128], 4.0),
                    "q_rope": TensorEdge("q_rope", [128, 128], 4.0),
                    "q_out": TensorEdge("q_out", [128, 128], 4.0, is_graph_output=True),
                },
                ops=[
                    OpNode("k1_head_rmsnorm", "row_reduce", ["q_in"], ["q_norm"], flops=4 * 128 * 128, weight_bytes=128 * 4, rows=128, cols=128, reduction_dim=128),
                    OpNode("k2_rope", "elementwise", ["q_norm"], ["q_rope"], flops=6 * 128 * 128, weight_bytes=64 * 8, rows=128, cols=128),
                    OpNode("k3_softclip", "elementwise", ["q_rope"], ["q_out"], flops=4 * 128 * 128, rows=128, cols=128),
                ],
            ),
            "buffers": [
                {"size_bytes": 128 * 128 * 4, "init": "f32_rand"},              # 0: q_in [128, 128]
                {"size_bytes": 128 * 4, "init": "f32_rand"},                    # 1: w [128]
                {"size_bytes": 64 * 4, "init": "f32_rand"},                     # 2: cos_tab [64]
                {"size_bytes": 64 * 4, "init": "f32_rand"},                     # 3: sin_tab [64]
                {"size_bytes": 128 * 128 * 4, "init": "zeros", "writable": True}, # 4: q_out [128, 128] (CHECKED)
                {"size_bytes": 128 * 128 * 4, "init": "zeros", "writable": True}, # 5: scratch q_norm
                {"size_bytes": 128 * 128 * 4, "init": "zeros", "writable": True}, # 6: scratch q_rope
            ],
            "check_buffer_index": 4,
            "fused_buffer_indices": [0, 1, 2, 3, 4],
            "abi_signature": (
                "kernel void fused_main(\n"
                "    device const float* q_in [[buffer(0)]],    // [128, 128] (128 heads of dim 128)\n"
                "    device const float* w [[buffer(1)]],       // [128]\n"
                "    device const float* cos_tab [[buffer(2)]], // [64]\n"
                "    device const float* sin_tab [[buffer(3)]], // [64]\n"
                "    device float* q_out [[buffer(4)]]          // [128, 128]\n"
                ")"
            ),
            "reference_msl": r"""
#include <metal_stdlib>
using namespace metal;

kernel void ref_s3_k1(device const float* q_in [[buffer(0)]], device const float* w [[buffer(1)]], device float* q_norm [[buffer(2)]],
                      uint h [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[4];
    float v = q_in[h * 128 + tid];
    float ss = simd_sum(v * v);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < 4) ? red[lane] : 0.0f;
    tot = simd_sum(tot);
    float inv = rsqrt(tot / 128.0f + 1e-6f);
    q_norm[h * 128 + tid] = v * inv * w[tid];
}
kernel void ref_s3_k2(device const float* q_norm [[buffer(0)]], device const float* cos_tab [[buffer(1)]], device const float* sin_tab [[buffer(2)]], device float* q_rope [[buffer(3)]],
                      uint2 gid [[thread_position_in_grid]]) {
    uint pair = gid.x;
    uint h = gid.y;
    if (pair >= 64 || h >= 128) return;
    float x0 = q_norm[h * 128 + 2 * pair];
    float x1 = q_norm[h * 128 + 2 * pair + 1];
    float c = cos_tab[pair];
    float s = sin_tab[pair];
    q_rope[h * 128 + 2 * pair]     = x0 * c - x1 * s;
    q_rope[h * 128 + 2 * pair + 1] = x0 * s + x1 * c;
}
kernel void ref_s3_k3(device const float* q_rope [[buffer(0)]], device float* q_out [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    if (gid < 128 * 128) {
        float x = q_rope[gid];
        q_out[gid] = 8.0f * tanh(x * 0.125f);
    }
}
""",
            "reference_steps": [
                {"function_name": "ref_s3_k1", "buffer_indices": [0, 1, 5], "grid": [128, 1, 1], "threads": [128, 1, 1]},
                {"function_name": "ref_s3_k2", "buffer_indices": [5, 2, 3, 6], "grid": [2, 128, 1], "threads": [32, 1, 1]},
                {"function_name": "ref_s3_k3", "buffer_indices": [6, 4], "grid": [64, 1, 1], "threads": [256, 1, 1]},
            ],
        },
        # Task 4: Mamba/GDN 4-Tap Depthwise Causal Conv1d + SiLU + Residual Scale (`S=64, D=1024`)
        {
            "task_id": "sub4_conv1d_silu_res_s64",
            "summary": "Fuse 4-Tap Causal Depthwise Conv1d ([64, 1024] from padded [67, 1024]) + SiLU + Scaled Residual Add",
            "seq_len": 64,
            "dag": SubgraphDAG(
                name="sub4_conv1d_silu_res_s64",
                seq_len=64,
                tensors={
                    "x_pad": TensorEdge("x_pad", [67, 1024], 4.0, is_graph_input=True),
                    "res": TensorEdge("res", [64, 1024], 4.0, is_graph_input=True),
                    "conv_y": TensorEdge("conv_y", [64, 1024], 4.0),
                    "act_y": TensorEdge("act_y", [64, 1024], 4.0),
                    "out": TensorEdge("out", [64, 1024], 4.0, is_graph_output=True),
                },
                ops=[
                    OpNode("k1_conv4", "state_conv", ["x_pad"], ["conv_y"], flops=8 * 64 * 1024, weight_bytes=4 * 1024 * 4, rows=64, cols=1024),
                    OpNode("k2_silu", "elementwise", ["conv_y"], ["act_y"], flops=4 * 64 * 1024, rows=64, cols=1024),
                    OpNode("k3_res_scale", "elementwise", ["act_y", "res"], ["out"], flops=2 * 64 * 1024, rows=64, cols=1024),
                ],
            ),
            "buffers": [
                {"size_bytes": 67 * 1024 * 4, "init": "f32_rand"},              # 0: x_pad [67, 1024]
                {"size_bytes": 4 * 1024 * 4, "init": "f32_rand"},               # 1: w_conv [4, 1024]
                {"size_bytes": 64 * 1024 * 4, "init": "f32_rand"},              # 2: res [64, 1024]
                {"size_bytes": 64 * 1024 * 4, "init": "zeros", "writable": True}, # 3: out [64, 1024] (CHECKED)
                {"size_bytes": 64 * 1024 * 4, "init": "zeros", "writable": True}, # 4: scratch conv_y
                {"size_bytes": 64 * 1024 * 4, "init": "zeros", "writable": True}, # 5: scratch act_y
            ],
            "check_buffer_index": 3,
            "fused_buffer_indices": [0, 1, 2, 3],
            "abi_signature": (
                "kernel void fused_main(\n"
                "    device const float* x_pad [[buffer(0)]],   // [67, 1024]\n"
                "    device const float* w_conv [[buffer(1)]],  // [4, 1024]\n"
                "    device const float* res [[buffer(2)]],     // [64, 1024]\n"
                "    device float* out [[buffer(3)]]            // [64, 1024]\n"
                ")"
            ),
            "reference_msl": r"""
#include <metal_stdlib>
using namespace metal;

kernel void ref_s4_k1(device const float* x_pad [[buffer(0)]], device const float* w_conv [[buffer(1)]], device float* conv_y [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    uint c = gid.x;
    uint s = gid.y;
    if (c >= 1024 || s >= 64) return;
    float acc = 0.0f;
    for (uint k = 0; k < 4; k++) acc += x_pad[(s + k) * 1024 + c] * w_conv[k * 1024 + c];
    conv_y[s * 1024 + c] = acc;
}
kernel void ref_s4_k2(device const float* conv_y [[buffer(0)]], device float* act_y [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    if (gid < 64 * 1024) { float v = conv_y[gid]; act_y[gid] = v / (1.0f + exp(-v)); }
}
kernel void ref_s4_k3(device const float* act_y [[buffer(0)]], device const float* res [[buffer(1)]], device float* out [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid < 64 * 1024) out[gid] = res[gid] + 0.5f * act_y[gid];
}
""",
            "reference_steps": [
                {"function_name": "ref_s4_k1", "buffer_indices": [0, 1, 4], "grid": [4, 64, 1], "threads": [256, 1, 1]},
                {"function_name": "ref_s4_k2", "buffer_indices": [4, 5], "grid": [256, 1, 1], "threads": [256, 1, 1]},
                {"function_name": "ref_s4_k3", "buffer_indices": [5, 2, 3], "grid": [256, 1, 1], "threads": [256, 1, 1]},
            ],
        },
    ]


def build_fusion_prompt(ftask: dict[str, Any], arm: str) -> list[dict[str, str]]:
    base_user = (
        f"Optimize and fuse the following 3-kernel Metal Shading Language subgraph (`{ftask['summary']}`) "
        "into a SINGLE high-performance Metal kernel named `fused_main` targeting Apple M4 Pro (14 GPU cores, 273 GB/s).\n\n"
        f"### Unfused Reference Kernels (Exact Mathematical Contract)\n```metal\n{ftask['reference_msl'].strip()}\n```\n\n"
        f"### Required Fused Entry Signature\n```metal\n{ftask['abi_signature']}\n```\n\n"
        "Output brief explanation, ONE complete ```metal ... ``` block defining `fused_main`, and ONE ```json "
        "{\"threads\": [tx, ty, tz], \"grid\": [gx, gy, gz]} ``` block giving integer threadgroup and grid dimensions "
        "(`grid` in Metal `dispatchThreadgroups` is NUMBER OF THREADGROUPS `[gx, gy, gz]`, NOT total threads!)."
    )
    if arm == "arm2_xray_fusion":
        chip = resolve_chip_profile("m4_pro_14c")
        plan = plan_subgraph_fusion(ftask["dag"], chip)
        bp = render_fusion_blueprint(plan, ftask["dag"])
        idioms = render_chip_idiom_sheet(chip, family="reduction", decode_dominant=(ftask["seq_len"] <= 4))
        extra = (
            "\n\n---\n"
            f"### `Metal X-Ray` Subgraph Fusion Plan & Core-Fill Rules\n```text\n{bp}\n\n{idioms}\n```\n"
            "- **CRITICAL `S=1` CORE-STARVATION WARNING**: On Apple M4 Pro (`14` GPU cores), NEVER launch `grid: [1, 1, 1]` "
            "(1 threadgroup total) when computing 32 router experts (`256 KB` weights)! If `S=1` and `grid=[1,1,1]`, 13 of 14 GPU "
            "cores sit 100% idle and your fused kernel will be ~2x SLOWER than unfused! Instead, launch multiple parallel "
            "threadgroups across experts (e.g. `grid: [8, 1, 1]` with `threads: [128, 1, 1]`, 4 experts = 4 SIMD groups per TG; "
            "each TG can cheaply compute the `2048`-float `8 KB` L1-cached RMSNorm `inv` scale in registers with `float4` loads "
            "before dotting its 4 experts!).\n"
            + MSL_CHECKLIST_FOOTER
            + "\nExpose 1–2 `#ifndef` preprocessor macros (do NOT use `[[function_constant]]` attributes; use `#ifndef TG_THREADS` / `#define`!) "
            "and optionally append a ```tuning [ {\"defines\": {...}, \"threads\": [tx,ty,tz], \"grid\": [gx,gy,gz]}, ... ] ``` "
            "array with 2–3 valid integer dispatch/tile specializations so the hardware ABBA sweeper can benchmark them.\n"
            "Keep your reasoning concise so the ```metal``` and ```json``` blocks never truncate.\n"
        )
        base_user += extra
    return [{"role": "user", "content": base_user}]


def _reference_failed(reference: dict[str, Any], candidate: dict[str, Any]) -> bool:
    """Whether only the reference went wrong; the runner then gives the candidate a "reference ..." error."""
    if reference.get("ok") and reference.get("parity_ok"):
        return False
    return bool(candidate.get("ok")) or str(candidate.get("error") or "").startswith("reference ")


def probe_scoring_host(payload: dict[str, Any]) -> dict[str, Any]:
    """Probe the scoring Mac; a busy or broken host is waited for and never becomes a candidate's result."""
    problem = ""
    timed_out = False
    for attempt in range(SCORING_ATTEMPTS):
        if attempt:
            print(f"  [scoring host] {problem}; retrying in {SCORING_RETRY_WAIT_S:.0f}s", flush=True)
            time.sleep(SCORING_RETRY_WAIT_S)
        res = run_probe_on_remote_mac(MINI_HOST, payload, require_free_lock=True)
        rows = res.get("results") or []
        if res.get("error_kind") == "interrupt":
            raise KeyboardInterrupt
        if failure := host_failure(res):
            problem = failure
        elif res.get("error_kind") == "timeout" and not timed_out:
            # The kernel may hang, or the lock queue was long: only a repeated timeout counts.
            timed_out = True
            problem = f"timeout: {res.get('error')}"
        elif res.get("ok") and len(rows) < 2:
            problem = "the probe returned no result for the candidate"
        elif len(rows) >= 2 and _reference_failed(rows[0], rows[1]):
            problem = f"the unfused reference kernels failed: {rows[0].get('error') or rows[1].get('error')}"
        else:
            return res
    raise RuntimeError(f"scoring host {MINI_HOST} gave no usable result, so nothing was scored: {problem}")


def score_fused_candidate_m4(ftask: dict[str, Any], raw_visible: str, allow_sweep: bool) -> dict[str, Any]:
    clean_vis, t_specs = strip_tuning_block(raw_visible)
    try:
        cand_code, cand_disp, _ = parse_kbench_response(clean_vis)
    except Exception as exc:
        return {"status": "parse_error", "error": str(exc), "speedup": 0.0}

    # Strip `#include <metal_stdlib>` / `using namespace metal;` from candidate so we can combine into one MTLLibrary with ref kernels
    cand_variants: list[tuple[str, str, list[int], list[int]]] = []

    def _int_3(arr: Any, default: list[int]) -> list[int]:
        try:
            vals = [max(1, int(x)) for x in list(arr)[:3]]
            while len(vals) < 3:
                vals.append(1)
            return vals
        except Exception:
            return default

    base_t = _int_3(cand_disp.get("threads"), [128, 1, 1])
    base_g = _int_3(cand_disp.get("grid"), [1, 1, 1])
    cand_variants.append(("default", cand_code, base_t, base_g))

    if allow_sweep and t_specs:
        for idx, sp in enumerate(t_specs[:3]):
            defs = sp.get("defines") if isinstance(sp.get("defines"), dict) else {}
            vt = _int_3(sp.get("threads"), base_t)
            vg = _int_3(sp.get("grid"), base_g)
            v_code = apply_defines_to_msl(cand_code, defs)
            cand_variants.append((f"spec_{idx}_{defs}", v_code, vt, vg))

    # Evaluate each specialization in its own isolated MTLLibrary alongside `reference_msl`
    # so top-level `constant constexpr` declarations, structs, and macros NEVER collide!
    valid_par: list[dict[str, Any]] = []
    first_failure: tuple[str, str] | None = None  # (status, error)
    ref_us_list: list[float] = []

    for lbl, vcode, vt, vg in cand_variants:
        body_no_inc = "\n".join(
            ln for ln in vcode.splitlines()
            if not ln.strip().startswith("#include <metal_stdlib>") and ln.strip() != "using namespace metal;"
        )
        isolated_src = ftask["reference_msl"] + "\n\n// --- Candidate Fused Kernel ---\n" + body_no_inc + "\n"
        payload = {
            "mode": "sweep",
            "source": isolated_src,
            "reference_index": 0,
            "check_buffer_index": ftask["check_buffer_index"],
            "check_dtype": "f32",
            "check_elements": ftask["buffers"][ftask["check_buffer_index"]]["size_bytes"] // 4,
            "idempotent": True,
            "atol": 1e-2,
            "rtol": 1e-2,
            "warmup": 4,
            "iters": 12,
            "repeats_per_cb": 8,
            "buffers": ftask["buffers"],
            "candidates": [
                {"label": "unfused_ref", "steps": ftask["reference_steps"]},
                {
                    "label": lbl,
                    "steps": [
                        {
                            "function_name": "fused_main",
                            "buffer_indices": ftask["fused_buffer_indices"],
                            "threads": vt,
                            "grid": vg,
                        }
                    ],
                },
            ],
        }
        res = probe_scoring_host(payload)
        rows = res.get("results") or []
        if res.get("compile_error"):
            first_failure = first_failure or ("compile_error", str(res["compile_error"]))
            continue
        if len(rows) < 2:
            first_failure = first_failure or ("runtime_error", str(res.get("error") or "the probe gave no reason"))
            continue
        r_ref, r_cand = rows[0], rows[1]
        ref_u = float(r_ref.get("median_gpu_us") or 0.0)
        if ref_u > 0:
            ref_us_list.append(ref_u)
        if r_cand.get("ok") and r_cand.get("parity_ok"):
            cand_u = float(r_cand["median_gpu_us"])
            valid_par.append(
                {
                    "label": lbl,
                    "ref_us": ref_u,
                    "cand_us": cand_u,
                    "speedup": ref_u / max(1e-3, cand_u),
                    "max_abs_diff": float(r_cand.get("max_abs_diff") or 0.0),
                    "pso_max_threads": r_cand.get("pso_max_threads_per_tg"),
                    "pso_static_tg_bytes": r_cand.get("pso_static_tg_bytes"),
                    "isolated_src": isolated_src,
                    "threads": vt,
                    "grid": vg,
                }
            )
        elif first_failure is None:
            if r_cand.get("ok"):
                first_failure = ("incorrect", f"incorrect:max_abs_diff={r_cand.get('max_abs_diff')}")
            else:
                first_failure = ("runtime_error", str(r_cand.get("error") or r_cand.get("timing_error")
                                                      or "the probe gave no reason"))

    if not valid_par:
        status, error = first_failure
        return {"status": status, "error": error, "speedup": 0.0}

    best = max(valid_par, key=lambda r: r["speedup"])
    # Also cross-verify the winning fused kernel on the contention-free 8 GB M1 Mac mini (`m1-mini.local`)!
    m1_speedup = None
    try:
        m1_res = run_probe_on_remote_mac(
            "m1-mini.local",
            {
                "mode": "sweep",
                "source": best["isolated_src"],
                "reference_index": 0,
                "check_buffer_index": ftask["check_buffer_index"],
                "check_dtype": "f32",
                "check_elements": ftask["buffers"][ftask["check_buffer_index"]]["size_bytes"] // 4,
                "idempotent": True,
                "atol": 1e-2,
                "rtol": 1e-2,
                "warmup": 4,
                "iters": 12,
                "repeats_per_cb": 8,
                "buffers": ftask["buffers"],
                "candidates": [
                    {"label": "unfused_ref", "steps": ftask["reference_steps"]},
                    {
                        "label": best["label"],
                        "steps": [
                            {
                                "function_name": "fused_main",
                                "buffer_indices": ftask["fused_buffer_indices"],
                                "threads": best["threads"],
                                "grid": best["grid"],
                            }
                        ],
                    },
                ],
            },
            require_free_lock=False,
        )
        if m1_res.get("ok") and len(m1_res.get("results") or []) >= 2:
            m1_r0, m1_r1 = m1_res["results"][0], m1_res["results"][1]
            if m1_r1.get("ok") and m1_r1.get("parity_ok"):
                m1_speedup = round(float(m1_r0["median_gpu_us"]) / max(1e-3, float(m1_r1["median_gpu_us"])), 3)
    except Exception:
        m1_speedup = None

    return {
        "status": "correct",
        "selected_variant": best["label"],
        "ref_unfused_us": round(best["ref_us"], 2),
        "cand_fused_us": round(best["cand_us"], 2),
        "speedup": round(best["speedup"], 3),
        "m1_mini_speedup": m1_speedup,
        "max_abs_diff": round(best["max_abs_diff"], 6),
        "pso_max_threads": best["pso_max_threads"],
        "pso_static_tg_bytes": best["pso_static_tg_bytes"],
    }


def build_fusion_turn2_messages(
    t1_msgs: list[dict[str, str]],
    t1_vis: str,
    sc: dict[str, Any],
    arm: str,
) -> list[dict[str, str]]:
    msgs = list(t1_msgs) + [{"role": "assistant", "content": t1_vis}]
    st = sc.get("status")
    if st == "compile_error":
        err = clean_compiler_err(str(sc.get("error") or ""))
        extra = f"\n{build_msl_hints(err)}\n{MSL_CHECKLIST_FOOTER}" if arm == "arm2_xray_fusion" else ""
        fb = f"Your `fused_main` kernel failed to compile:\n```\n{err}\n```{extra}\nFix and output complete ```metal``` and ```json``` blocks."
    elif st == "runtime_error":
        fb = (
            f"There was no compiler error, but your `fused_main` kernel could not be run on the GPU:\n```\n{sc.get('error')}\n```\n"
            "Check threads per threadgroup against the pipeline limit, threadgroup memory, exact buffer indices, and that every loop ends. "
            "Fix and output complete ```metal``` and ```json``` blocks."
        )
    elif st == "incorrect":
        fb = (
            f"Your `fused_main` kernel compiled, but failed numerical parity (`{sc.get('error')}`). "
            "Check `(lane < NSG)` vs `(tid < NSG)` in `simd_sum` reductions, exact buffer indices, and grid/thread bounds. "
            "Remember `grid` in JSON is NUMBER OF THREADGROUPS (`dispatchThreadgroups`), NOT total threads!"
        )
    elif st == "parse_error":
        fb = f"Failed to parse ```metal``` and ```json``` blocks (`{sc.get('error')}`). Output both blocks cleanly."
    else:
        fb = (
            f"Your `fused_main` kernel is numerically correct (`{sc.get('cand_fused_us')} us` vs unfused `{sc.get('ref_unfused_us')} us` = `{sc.get('speedup')}x`). "
            "Can you push speedup higher (e.g., `float4` vectorized loads, avoiding core underfill by launching >= 8–16 threadgroups across M4 Pro's 14 GPU cores, "
            "and keeping intermediates in registers)? Output complete ```metal``` and ```json``` blocks."
        )
    msgs.append({"role": "user", "content": fb})
    return msgs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", default=["deepseek-ai/DeepSeek-V4.1-Flash-1017", "zai-org/GLM-5.3-Flash"])
    ap.add_argument("--base-url", default="https://api.deepinfra.com/v1/openai")
    ap.add_argument("--env-file", type=Path, default=Path("../pi-review-bot/.env"))
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "configs/xray_gate4_fusion_results.json")
    args = ap.parse_args()

    api_key = load_api_key(args.env_file)
    ftasks = build_fusion_tasks()
    arms = ["arm0_raw_fusion", "arm2_xray_fusion"]
    out_all: dict[str, Any] = {}

    for model_id in args.models:
        print(f"\n=== Running 4-Subgraph Fusion Experiment on {model_id} ===", flush=True)
        reqs_t1 = []
        for arm in arms:
            for ft in ftasks:
                reqs_t1.append({"arm": arm, "task_id": ft["task_id"], "messages": build_fusion_prompt(ft, arm)})

        def _gen(r: dict[str, Any]) -> dict[str, Any]:
            resp, dt = post_chat(
                args.base_url,
                api_key,
                {"model": model_id, "messages": r["messages"], "temperature": 0.0, "max_tokens": 6144, "seed": 1017},
                timeout_s=240.0,
            )
            msg = resp["choices"][0]["message"]
            vis, _ = split_think_tags(msg.get("content") or "", msg.get("reasoning_content") or "")
            return {**r, "visible": vis.strip(), "wall_s": round(dt, 2)}

        with ThreadPoolExecutor(max_workers=8) as ex:
            t1_outs = list(ex.map(_gen, reqs_t1))

        ft_map = {ft["task_id"]: ft for ft in ftasks}
        for o in t1_outs:
            o["t1_score"] = score_fused_candidate_m4(ft_map[o["task_id"]], o["visible"], allow_sweep=(o["arm"] == "arm2_xray_fusion"))
            print(f"  [T1 {model_id.split('/')[-1]}] {o['arm']:18s} {o['task_id']}: {o['t1_score']}", flush=True)

        # Turn 2 for any failed or `< 1.25x` fusion
        reqs_t2 = []
        for o in t1_outs:
            sc = o["t1_score"]
            if sc.get("status") != "correct" or float(sc.get("speedup") or 0.0) < 1.25:
                reqs_t2.append(
                    {
                        "arm": o["arm"],
                        "task_id": o["task_id"],
                        "messages": build_fusion_turn2_messages(o["messages"], o["visible"], sc, o["arm"]),
                    }
                )

        t2_map: dict[tuple[str, str], dict[str, Any]] = {}
        if reqs_t2:
            with ThreadPoolExecutor(max_workers=8) as ex:
                t2_outs = list(ex.map(_gen, reqs_t2))
            for o2 in t2_outs:
                o2["t2_score"] = score_fused_candidate_m4(ft_map[o2["task_id"]], o2["visible"], allow_sweep=(o2["arm"] == "arm2_xray_fusion"))
                t2_map[(o2["arm"], o2["task_id"])] = o2
                print(f"  [T2 {model_id.split('/')[-1]}] {o2['arm']:18s} {o2['task_id']}: {o2['t2_score']}", flush=True)

        model_res: dict[str, Any] = {a: [] for a in arms}
        for o in t1_outs:
            s1 = o["t1_score"]
            o2 = t2_map.get((o["arm"], o["task_id"]))
            s2 = o2["t2_score"] if o2 else None
            # Commit-if-correct-and-faster
            if s2 and s2.get("status") == "correct" and (s1.get("status") != "correct" or float(s2["speedup"]) >= float(s1.get("speedup", 0))):
                final_s = s2
            elif s1.get("status") == "correct":
                final_s = s1
            else:
                final_s = s2 or s1
            model_res[o["arm"]].append({"task_id": o["task_id"], "t1": s1, "t2": s2, "final": final_s})

        summary_arms = {}
        for a in arms:
            recs = model_res[a]
            corr = [r["final"] for r in recs if r["final"].get("status") == "correct"]
            faster = [r for r in corr if float(r.get("speedup", 0)) >= 1.11]
            geomean_sp = 1.0
            if corr:
                import math
                geomean_sp = math.exp(sum(math.log(max(1e-3, float(c["speedup"]))) for c in corr) / len(corr))
            summary_arms[a] = {
                "correct": f"{len(corr)}/{len(recs)}",
                "verified_faster_than_unfused": f"{len(faster)}/{len(recs)}",
                "geomean_fusion_speedup": round(geomean_sp, 3),
                "per_task": {r["task_id"]: r["final"] for r in recs},
            }
        out_all[model_id] = summary_arms
        # After every model: a scoring host that fails later must not cost the finished ones.
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out_all, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("\n=== GATE 4 MULTI-KERNEL SUBGRAPH FUSION SUMMARY ===")
    print(json.dumps(out_all, indent=2))
    print(f"Saved fusion summary to {args.out}")


if __name__ == "__main__":
    main()
