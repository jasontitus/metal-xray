"""Multi-generation Apple Silicon (AGX Apple7..Apple10) architectural profiles and MSL idiom sheets."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ChipProfile:
    chip_id: str
    display_name: str
    gpu_family: str          # "apple7", "apple8", "apple9", "apple10"
    metal_std: str           # "metal3.1", "metal3.2", "metal4.0"
    gpu_cores: int
    dram_bw_gbs: float
    slc_mb: float
    slc_bw_gbs: float
    fp32_tflops: float
    fp16_tflops: float
    mma_tflops: float        # simdgroup_matrix or Metal-4 cooperative_tensor TFLOP/s
    native_bf16: bool
    has_simdgroup_mma: bool
    has_dynamic_caching: bool
    has_metal4_tensor: bool
    max_threads_per_tg: int
    max_tg_mem_kb: float
    sram_pool_per_core_kb: float
    max_simdgroups_per_core: int
    launch_gap_us: float     # Encoder + dispatch serial overhead for tiny decode grids
    safe_bench_ram_mb: int   # Hard buffer allocation cap for live benchmarking


CHIP_PROFILES: dict[str, ChipProfile] = {
    "m1_mini_8c": ChipProfile(
        chip_id="m1_mini_8c",
        display_name="Apple M1 (8-core GPU, 8 GB)",
        gpu_family="apple7",
        metal_std="metal3.1",
        gpu_cores=8,
        dram_bw_gbs=68.25,
        slc_mb=8.0,
        slc_bw_gbs=150.0,
        fp32_tflops=2.6,
        fp16_tflops=5.2,
        mma_tflops=5.2,
        native_bf16=False,
        has_simdgroup_mma=True,
        has_dynamic_caching=False,
        has_metal4_tensor=False,
        max_threads_per_tg=1024,
        max_tg_mem_kb=32.0,
        sram_pool_per_core_kb=32.0,
        max_simdgroups_per_core=24,
        launch_gap_us=3.2,
        safe_bench_ram_mb=512,
    ),
    "m1_ultra_64c": ChipProfile(
        chip_id="m1_ultra_64c",
        display_name="Apple M1 Ultra (64-core GPU, 128 GB)",
        gpu_family="apple7",
        metal_std="metal3.1",
        gpu_cores=64,
        dram_bw_gbs=800.0,
        slc_mb=96.0,
        slc_bw_gbs=1600.0,
        fp32_tflops=21.2,
        fp16_tflops=42.4,
        mma_tflops=42.4,
        native_bf16=False,
        has_simdgroup_mma=True,
        has_dynamic_caching=False,
        has_metal4_tensor=False,
        max_threads_per_tg=1024,
        max_tg_mem_kb=32.0,
        sram_pool_per_core_kb=32.0,
        max_simdgroups_per_core=24,
        launch_gap_us=3.6,
        safe_bench_ram_mb=4096,
    ),
    "m2_max_38c": ChipProfile(
        chip_id="m2_max_38c",
        display_name="Apple M2 Max (38-core GPU, 64 GB)",
        gpu_family="apple8",
        metal_std="metal3.1",
        gpu_cores=38,
        dram_bw_gbs=400.0,
        slc_mb=48.0,
        slc_bw_gbs=900.0,
        fp32_tflops=13.6,
        fp16_tflops=27.2,
        mma_tflops=27.2,
        native_bf16=True,
        has_simdgroup_mma=True,
        has_dynamic_caching=False,
        has_metal4_tensor=False,
        max_threads_per_tg=1024,
        max_tg_mem_kb=32.0,
        sram_pool_per_core_kb=32.0,
        max_simdgroups_per_core=24,
        launch_gap_us=2.8,
        safe_bench_ram_mb=4096,
    ),
    "m4_pro_14c": ChipProfile(
        chip_id="m4_pro_14c",
        display_name="Apple M4 Pro (14-core GPU, 24 GB)",
        gpu_family="apple9",
        metal_std="metal3.2",
        gpu_cores=14,
        dram_bw_gbs=273.0,
        slc_mb=24.0,
        slc_bw_gbs=650.0,
        fp32_tflops=9.2,
        fp16_tflops=18.4,
        mma_tflops=36.8,
        native_bf16=True,
        has_simdgroup_mma=True,
        has_dynamic_caching=True,
        has_metal4_tensor=False,
        max_threads_per_tg=1024,
        max_tg_mem_kb=32.0,
        sram_pool_per_core_kb=64.0,
        max_simdgroups_per_core=32,
        launch_gap_us=2.1,
        safe_bench_ram_mb=2048,
    ),
    "m5_max_40c": ChipProfile(
        chip_id="m5_max_40c",
        display_name="Apple M5 Max (40-core GPU G16S, 128 GB)",
        gpu_family="apple10",
        metal_std="metal4.0",
        gpu_cores=40,
        dram_bw_gbs=614.0,
        slc_mb=64.0,
        slc_bw_gbs=1450.0,
        fp32_tflops=26.0,
        fp16_tflops=52.0,
        mma_tflops=140.0,
        native_bf16=True,
        has_simdgroup_mma=True,
        has_dynamic_caching=True,
        has_metal4_tensor=True,
        max_threads_per_tg=1024,
        max_tg_mem_kb=32.0,
        sram_pool_per_core_kb=96.0,
        max_simdgroups_per_core=32,
        launch_gap_us=1.9,
        safe_bench_ram_mb=4096,
    ),
}

APPLE_SILICON_PROFILES = CHIP_PROFILES

HOST_TO_CHIP: dict[str, str] = {
    "m1-mini.local": "m1_mini_8c",
    "m1": "m1_mini_8c",
    "apple7": "m1_mini_8c",
    "mac-studio": "m1_ultra_64c",
    "mac-studio.local": "m1_ultra_64c",
    "m1_ultra": "m1_ultra_64c",
    "m2-macbook": "m2_max_38c",
    "m2-macbook": "m2_max_38c",
    "m2-macbook": "m2_max_38c",
    "m2_max": "m2_max_38c",
    "apple8": "m2_max_38c",
    "m4-mini": "m4_pro_14c",
    "m4-mini.local": "m4_pro_14c",
    "m4_pro": "m4_pro_14c",
    "apple9": "m4_pro_14c",
    "m5-macbook": "m5_max_40c",
    "m5_max": "m5_max_40c",
    "apple10": "m5_max_40c",
}


def resolve_chip_profile(name_or_host: str | None) -> ChipProfile:
    if not name_or_host:
        return CHIP_PROFILES["m5_max_40c"]
    key = name_or_host.strip()
    if key in CHIP_PROFILES:
        return CHIP_PROFILES[key]
    low = key.lower().split(".")[0] if not key[0].isdigit() else key.lower()
    if low in HOST_TO_CHIP:
        return CHIP_PROFILES[HOST_TO_CHIP[low]]
    if key.lower() in HOST_TO_CHIP:
        return CHIP_PROFILES[HOST_TO_CHIP[key.lower()]]
    if "m5" in low or "apple10" in low:
        return CHIP_PROFILES["m5_max_40c"]
    if "m4" in low or "m3" in low or "apple9" in low:
        return CHIP_PROFILES["m4_pro_14c"]
    if "m2" in low or "apple8" in low:
        return CHIP_PROFILES["m2_max_38c"]
    if "studio" in low or "ultra" in low:
        return CHIP_PROFILES["m1_ultra_64c"]
    if "m1" in low or "apple7" in low:
        return CHIP_PROFILES["m1_mini_8c"]
    return CHIP_PROFILES["m5_max_40c"]


def render_chip_idiom_sheet(chip: ChipProfile, family: str = "", *, decode_dominant: bool = False) -> str:
    """Return concise, verified hardware rules + MSL idioms for the target Apple Silicon generation."""
    lines: list[str] = [
        f"Target Hardware: {chip.display_name} ({chip.gpu_family.upper()}, {chip.gpu_cores} cores, "
        f"{chip.dram_bw_gbs:.0f} GB/s DRAM, {chip.slc_mb:.0f} MB SLC)"
    ]
    target_tgs = chip.gpu_cores * (2 if decode_dominant else 4)
    lines.append(
        f"- Core-Fill Target: Launch >= {chip.gpu_cores} TGs minimum (>= {target_tgs} TGs ideal) on small shapes; "
        f"SIMD width is strictly 32 (`threads_per_tg` must be a multiple of 32, typically 64, 128, or 256)."
    )

    if chip.gpu_family == "apple7":
        lines.append(
            "- Apple7 Register & Precision Rules: Fixed static register file + dedicated 32 KiB `threadgroup` SRAM. "
            "Keep `threadgroup` <= 16 KiB so >= 2 TGs co-reside per core. Native `bfloat` ALU is NOT available "
            "(cast `bfloat` loads immediately to `float` or `half`; accumulate reductions in `float`)."
        )
    elif chip.gpu_family == "apple8":
        lines.append(
            "- Apple8 Register & Precision Rules: Fixed static register file + 32 KiB `threadgroup` SRAM; native `bfloat` "
            "supported (`Metal 3.1`). Keep inner-loop live registers compact (< 64 float regs/lane) to avoid occupancy cliffs."
        )
    elif chip.gpu_family == "apple9":
        lines.append(
            "- Apple9 Dynamic Caching Rules: Registers, L1 cache, and `threadgroup` memory share ONE dynamic hardware SRAM pool. "
            "Do NOT allocate large `threadgroup` staging arrays when `simd_shuffle` / `simd_sum` or register tiling suffices—"
            "excess `threadgroup` bytes directly shrink L1/register occupancy! Native `bfloat4` + `simdgroup_matrix` fast."
        )
    elif chip.gpu_family == "apple10":
        lines.append(
            "- Apple10 / Metal-4 (G16S) Rules: Dynamic Caching active + Metal 4 neural/tensor hardware. "
            "Use low-latency 1-row-per-SG `simd_sum` + `uint4`/`bfloat4` vectorized QMV for `M <= 4` decode, "
            "and switch to `simdgroup_matrix` / Metal-4 `mpp::tensor_ops` cooperative tiles for `M >= 16` prefill."
        )

    fam = family.lower()
    if any(k in fam for k in ("matmul", "moe", "attention", "mla", "gdn")) and not decode_dominant:
        if chip.has_metal4_tensor:
            lines.append(
                "- Matrix / Tensor Idiom (Apple10): Prefer `#include <metal_simdgroup_matrix>` (`simdgroup_float8x8` / "
                "`simdgroup_bfloat8x8` / `simdgroup_half8x8`) or Metal-4 `mpp::tensor_ops::matmul2d` for `M >= 16` tiles; "
                "pad `threadgroup` tile row stride by `+4` floats / `+8` halfs to avoid 32-bank conflicts."
            )
        else:
            lines.append(
                "- Matrix Idiom: Use `#include <metal_simdgroup_matrix>` (`simdgroup_float8x8` accumulators over "
                "`simdgroup_half8x8` / `simdgroup_bfloat8x8` inputs) for `M >= 8`; pad `threadgroup` row stride by `+8` halfs."
            )
    else:
        lines.append(
            "- Bandwidth / Reduction Idiom: Vectorize contiguous global accesses (`float4`, `half4`, `bfloat4`, or `uint4` "
            "for packed quant blocks), reduce within each SIMD group via `simd_sum(val)` first, write 1 float per SG to "
            "`threadgroup float red[8]`, issue ONE `threadgroup_barrier(mem_flags::mem_threadgroup)`, and finish in SG 0."
        )

    lines.append(
        "- Specialization Hook: Expose tunable tile constants via `constant uint ROWS_PER_SG [[function_constant(0)]];` "
        "and `constant uint N_SG [[function_constant(1)]];` with safe defaults so per-chip autotuning can sweep without edits."
    )
    return "\n".join(lines)
