"""Multi-generation Apple Silicon (AGX Apple7..Apple10) architectural profiles and MSL idiom sheets."""
from __future__ import annotations

from dataclasses import dataclass, replace
import re
import subprocess

from .hosts import host_chip_map


@dataclass(frozen=True)
class ChipProfile:
    chip_id: str
    display_name: str
    gpu_family: str          # "apple7", "apple8", "apple9", "apple10"
    metal_std: str           # Default compiler language, not a hardware capability ceiling.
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
    "m1_pro_16c": ChipProfile(
        chip_id="m1_pro_16c",
        display_name="Apple M1 Pro (16-core GPU, 32 GB)",
        gpu_family="apple7",
        metal_std="metal3.1",
        gpu_cores=16,
        dram_bw_gbs=200.0,
        slc_mb=24.0,
        slc_bw_gbs=400.0,
        fp32_tflops=5.2,
        fp16_tflops=10.4,
        mma_tflops=10.4,
        native_bf16=False,
        has_simdgroup_mma=True,
        has_dynamic_caching=False,
        has_metal4_tensor=False,
        max_threads_per_tg=1024,
        max_tg_mem_kb=32.0,
        sram_pool_per_core_kb=32.0,
        max_simdgroups_per_core=24,
        launch_gap_us=3.2,
        safe_bench_ram_mb=2048,
    ),
    "m1_max_32c": ChipProfile(
        chip_id="m1_max_32c",
        display_name="Apple M1 Max (32-core GPU, 64 GB)",
        gpu_family="apple7",
        metal_std="metal3.1",
        gpu_cores=32,
        dram_bw_gbs=400.0,
        slc_mb=48.0,
        slc_bw_gbs=800.0,
        fp32_tflops=10.4,
        fp16_tflops=20.8,
        mma_tflops=20.8,
        native_bf16=False,
        has_simdgroup_mma=True,
        has_dynamic_caching=False,
        has_metal4_tensor=False,
        max_threads_per_tg=1024,
        max_tg_mem_kb=32.0,
        sram_pool_per_core_kb=32.0,
        max_simdgroups_per_core=24,
        launch_gap_us=3.2,
        safe_bench_ram_mb=4096,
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
    "m2_10c": ChipProfile(
        chip_id="m2_10c",
        display_name="Apple M2 (10-core GPU, 16 GB)",
        gpu_family="apple8",
        metal_std="metal3.1",
        gpu_cores=10,
        dram_bw_gbs=100.0,
        slc_mb=8.0,
        slc_bw_gbs=220.0,
        fp32_tflops=3.6,
        fp16_tflops=7.2,
        mma_tflops=7.2,
        native_bf16=True,
        has_simdgroup_mma=True,
        has_dynamic_caching=False,
        has_metal4_tensor=False,
        max_threads_per_tg=1024,
        max_tg_mem_kb=32.0,
        sram_pool_per_core_kb=32.0,
        max_simdgroups_per_core=24,
        launch_gap_us=2.8,
        safe_bench_ram_mb=1024,
    ),
    "m2_pro_19c": ChipProfile(
        chip_id="m2_pro_19c",
        display_name="Apple M2 Pro (19-core GPU, 32 GB)",
        gpu_family="apple8",
        metal_std="metal3.1",
        gpu_cores=19,
        dram_bw_gbs=200.0,
        slc_mb=24.0,
        slc_bw_gbs=450.0,
        fp32_tflops=6.8,
        fp16_tflops=13.6,
        mma_tflops=13.6,
        native_bf16=True,
        has_simdgroup_mma=True,
        has_dynamic_caching=False,
        has_metal4_tensor=False,
        max_threads_per_tg=1024,
        max_tg_mem_kb=32.0,
        sram_pool_per_core_kb=32.0,
        max_simdgroups_per_core=24,
        launch_gap_us=2.8,
        safe_bench_ram_mb=2048,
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
    "m2_ultra_76c": ChipProfile(
        chip_id="m2_ultra_76c",
        display_name="Apple M2 Ultra (76-core GPU, 192 GB)",
        gpu_family="apple8",
        metal_std="metal3.1",
        gpu_cores=76,
        dram_bw_gbs=800.0,
        slc_mb=96.0,
        slc_bw_gbs=1800.0,
        fp32_tflops=27.2,
        fp16_tflops=54.4,
        mma_tflops=54.4,
        native_bf16=True,
        has_simdgroup_mma=True,
        has_dynamic_caching=False,
        has_metal4_tensor=False,
        max_threads_per_tg=1024,
        max_tg_mem_kb=32.0,
        sram_pool_per_core_kb=32.0,
        max_simdgroups_per_core=24,
        launch_gap_us=3.0,
        safe_bench_ram_mb=4096,
    ),
    "m3_10c": ChipProfile(
        chip_id="m3_10c",
        display_name="Apple M3 (10-core GPU, 16 GB)",
        gpu_family="apple9",
        metal_std="metal3.1",
        gpu_cores=10,
        dram_bw_gbs=100.0,
        slc_mb=8.0,
        slc_bw_gbs=250.0,
        fp32_tflops=3.55,
        fp16_tflops=7.1,
        mma_tflops=14.2,
        native_bf16=True,
        has_simdgroup_mma=True,
        has_dynamic_caching=True,
        has_metal4_tensor=False,
        max_threads_per_tg=1024,
        max_tg_mem_kb=32.0,
        sram_pool_per_core_kb=64.0,
        max_simdgroups_per_core=32,
        launch_gap_us=2.3,
        safe_bench_ram_mb=1024,
    ),
    "m3_pro_18c": ChipProfile(
        chip_id="m3_pro_18c",
        display_name="Apple M3 Pro (18-core GPU, 36 GB)",
        gpu_family="apple9",
        metal_std="metal3.1",
        gpu_cores=18,
        dram_bw_gbs=150.0,
        slc_mb=12.0,
        slc_bw_gbs=400.0,
        fp32_tflops=6.4,
        fp16_tflops=12.8,
        mma_tflops=25.6,
        native_bf16=True,
        has_simdgroup_mma=True,
        has_dynamic_caching=True,
        has_metal4_tensor=False,
        max_threads_per_tg=1024,
        max_tg_mem_kb=32.0,
        sram_pool_per_core_kb=64.0,
        max_simdgroups_per_core=32,
        launch_gap_us=2.3,
        safe_bench_ram_mb=2048,
    ),
    "m3_max_40c": ChipProfile(
        chip_id="m3_max_40c",
        display_name="Apple M3 Max (40-core GPU, 128 GB)",
        gpu_family="apple9",
        metal_std="metal3.1",
        gpu_cores=40,
        dram_bw_gbs=400.0,
        slc_mb=48.0,
        slc_bw_gbs=1000.0,
        fp32_tflops=14.2,
        fp16_tflops=28.4,
        mma_tflops=56.8,
        native_bf16=True,
        has_simdgroup_mma=True,
        has_dynamic_caching=True,
        has_metal4_tensor=False,
        max_threads_per_tg=1024,
        max_tg_mem_kb=32.0,
        sram_pool_per_core_kb=64.0,
        max_simdgroups_per_core=32,
        launch_gap_us=2.3,
        safe_bench_ram_mb=4096,
    ),
    "m3_ultra_80c": ChipProfile(
        chip_id="m3_ultra_80c",
        display_name="Apple M3 Ultra (80-core GPU, 256 GB)",
        gpu_family="apple9",
        metal_std="metal3.1",
        gpu_cores=80,
        dram_bw_gbs=819.0,
        slc_mb=96.0,
        slc_bw_gbs=2000.0,
        fp32_tflops=28.4,
        fp16_tflops=56.8,
        mma_tflops=113.6,
        native_bf16=True,
        has_simdgroup_mma=True,
        has_dynamic_caching=True,
        has_metal4_tensor=False,
        max_threads_per_tg=1024,
        max_tg_mem_kb=32.0,
        sram_pool_per_core_kb=64.0,
        max_simdgroups_per_core=32,
        launch_gap_us=2.5,
        safe_bench_ram_mb=4096,
    ),
    "m4_10c": ChipProfile(
        chip_id="m4_10c",
        display_name="Apple M4 (10-core GPU, 16 GB)",
        gpu_family="apple9",
        metal_std="metal3.2",
        gpu_cores=10,
        dram_bw_gbs=120.0,
        slc_mb=8.0,
        slc_bw_gbs=300.0,
        fp32_tflops=6.55,
        fp16_tflops=13.1,
        mma_tflops=26.3,
        native_bf16=True,
        has_simdgroup_mma=True,
        has_dynamic_caching=True,
        has_metal4_tensor=False,
        max_threads_per_tg=1024,
        max_tg_mem_kb=32.0,
        sram_pool_per_core_kb=64.0,
        max_simdgroups_per_core=32,
        launch_gap_us=2.1,
        safe_bench_ram_mb=1024,
    ),
    # No M4 Pro has 14 GPU cores (16 or 20 exist). Kept only so that old commands and reports still resolve.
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
    "m4_pro_16c": ChipProfile(
        chip_id="m4_pro_16c",
        display_name="Apple M4 Pro (16-core GPU, 24 GB)",
        gpu_family="apple9",
        metal_std="metal3.2",
        gpu_cores=16,
        dram_bw_gbs=273.0,
        slc_mb=24.0,
        slc_bw_gbs=750.0,
        fp32_tflops=10.48,
        fp16_tflops=21.04,
        mma_tflops=42.08,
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
    "m4_pro_20c": ChipProfile(
        chip_id="m4_pro_20c",
        display_name="Apple M4 Pro (20-core GPU, 48 GB)",
        gpu_family="apple9",
        metal_std="metal3.2",
        gpu_cores=20,
        dram_bw_gbs=273.0,
        slc_mb=24.0,
        slc_bw_gbs=750.0,
        fp32_tflops=13.1,
        fp16_tflops=26.3,
        mma_tflops=52.6,
        native_bf16=True,
        has_simdgroup_mma=True,
        has_dynamic_caching=True,
        has_metal4_tensor=False,
        max_threads_per_tg=1024,
        max_tg_mem_kb=32.0,
        sram_pool_per_core_kb=64.0,
        max_simdgroups_per_core=32,
        launch_gap_us=2.1,
        safe_bench_ram_mb=4096,
    ),
    "m4_max_40c": ChipProfile(
        chip_id="m4_max_40c",
        display_name="Apple M4 Max (40-core GPU, 128 GB)",
        gpu_family="apple9",
        metal_std="metal3.2",
        gpu_cores=40,
        dram_bw_gbs=546.0,
        slc_mb=48.0,
        slc_bw_gbs=1300.0,
        fp32_tflops=26.3,
        fp16_tflops=52.6,
        mma_tflops=105.2,
        native_bf16=True,
        has_simdgroup_mma=True,
        has_dynamic_caching=True,
        has_metal4_tensor=False,
        max_threads_per_tg=1024,
        max_tg_mem_kb=32.0,
        sram_pool_per_core_kb=64.0,
        max_simdgroups_per_core=32,
        launch_gap_us=2.0,
        safe_bench_ram_mb=4096,
    ),
    "m4_ultra_80c": ChipProfile(
        chip_id="m4_ultra_80c",
        display_name="Apple M4 Ultra (80-core GPU, 256 GB)",
        gpu_family="apple9",
        metal_std="metal3.2",
        gpu_cores=80,
        dram_bw_gbs=1092.0,
        slc_mb=96.0,
        slc_bw_gbs=2600.0,
        fp32_tflops=52.6,
        fp16_tflops=105.2,
        mma_tflops=210.4,
        native_bf16=True,
        has_simdgroup_mma=True,
        has_dynamic_caching=True,
        has_metal4_tensor=False,
        max_threads_per_tg=1024,
        max_tg_mem_kb=32.0,
        sram_pool_per_core_kb=64.0,
        max_simdgroups_per_core=32,
        launch_gap_us=2.2,
        safe_bench_ram_mb=4096,
    ),
    "m5_10c": ChipProfile(
        chip_id="m5_10c",
        display_name="Apple M5 (10-core GPU, 16 GB)",
        gpu_family="apple10",
        metal_std="metal4.0",
        gpu_cores=10,
        dram_bw_gbs=153.6,
        slc_mb=12.0,
        slc_bw_gbs=380.0,
        fp32_tflops=6.5,
        fp16_tflops=13.0,
        mma_tflops=35.0,
        native_bf16=True,
        has_simdgroup_mma=True,
        has_dynamic_caching=True,
        has_metal4_tensor=True,
        max_threads_per_tg=1024,
        max_tg_mem_kb=32.0,
        sram_pool_per_core_kb=96.0,
        max_simdgroups_per_core=32,
        launch_gap_us=1.9,
        safe_bench_ram_mb=1024,
    ),
    "m5_pro_20c": ChipProfile(
        chip_id="m5_pro_20c",
        display_name="Apple M5 Pro (20-core GPU, 48 GB)",
        gpu_family="apple10",
        metal_std="metal4.0",
        gpu_cores=20,
        dram_bw_gbs=307.0,
        slc_mb=32.0,
        slc_bw_gbs=760.0,
        fp32_tflops=13.0,
        fp16_tflops=26.0,
        mma_tflops=70.0,
        native_bf16=True,
        has_simdgroup_mma=True,
        has_dynamic_caching=True,
        has_metal4_tensor=True,
        max_threads_per_tg=1024,
        max_tg_mem_kb=32.0,
        sram_pool_per_core_kb=96.0,
        max_simdgroups_per_core=32,
        launch_gap_us=1.9,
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
    "m5_ultra_80c": ChipProfile(
        chip_id="m5_ultra_80c",
        display_name="Apple M5 Ultra (80-core GPU G16D, 256 GB)",
        gpu_family="apple10",
        metal_std="metal4.0",
        gpu_cores=80,
        dram_bw_gbs=1228.0,
        slc_mb=128.0,
        slc_bw_gbs=2900.0,
        fp32_tflops=52.0,
        fp16_tflops=104.0,
        mma_tflops=280.0,
        native_bf16=True,
        has_simdgroup_mma=True,
        has_dynamic_caching=True,
        has_metal4_tensor=True,
        max_threads_per_tg=1024,
        max_tg_mem_kb=32.0,
        sram_pool_per_core_kb=96.0,
        max_simdgroups_per_core=32,
        launch_gap_us=2.1,
        safe_bench_ram_mb=4096,
    ),
}

APPLE_SILICON_PROFILES = CHIP_PROFILES

# Generic aliases only (note: bare "m3" is deliberately omitted as an ambiguous test guard).
# Map your own host names with METAL_XRAY_HOST_CHIPS (`host=chip_profile,...`, see `metal_xray.hosts`).
HOST_TO_CHIP: dict[str, str] = {
    "m1": "m1_mini_8c",
    "apple7": "m1_mini_8c",
    "m1_pro": "m1_pro_16c",
    "m1_max": "m1_max_32c",
    "m1_ultra": "m1_ultra_64c",
    "m2_pro": "m2_pro_19c",
    "m2_max": "m2_max_38c",
    "m2_ultra": "m2_ultra_76c",
    "apple8": "m2_max_38c",
    "m3_pro": "m3_pro_18c",
    "m3_max": "m3_max_40c",
    "m3_ultra": "m3_ultra_80c",
    "m4_pro": "m4_pro_16c",
    "m4_max": "m4_max_40c",
    "m4_ultra": "m4_ultra_80c",
    "apple9": "m4_pro_16c",
    "m5_pro": "m5_pro_20c",
    "m5_max": "m5_max_40c",
    "m5_ultra": "m5_ultra_80c",
    "apple10": "m5_max_40c",
}

_MODEL_TO_BASE_PROFILE: dict[str, str] = {
    "apple m1": "m1_mini_8c",
    "apple m1 pro": "m1_pro_16c",
    "apple m1 max": "m1_max_32c",
    "apple m1 ultra": "m1_ultra_64c",
    "apple m2": "m2_10c",
    "apple m2 pro": "m2_pro_19c",
    "apple m2 max": "m2_max_38c",
    "apple m2 ultra": "m2_ultra_76c",
    "apple m3": "m3_10c",
    "apple m3 pro": "m3_pro_18c",
    "apple m3 max": "m3_max_40c",
    "apple m3 ultra": "m3_ultra_80c",
    "apple m4": "m4_10c",
    "apple m4 pro": "m4_pro_20c",
    "apple m4 max": "m4_max_40c",
    "apple m4 ultra": "m4_ultra_80c",
    "apple m5": "m5_10c",
    "apple m5 pro": "m5_pro_20c",
    "apple m5 max": "m5_max_40c",
    "apple m5 ultra": "m5_ultra_80c",
}


# Max chips with fewer GPU cores also have a narrower memory bus; other binned chips keep the full one.
_DRAM_BW_BY_CORES: dict[str, dict[int, float]] = {
    "m3_max": {30: 300.0, 40: 400.0},
    "m4_max": {32: 410.0, 40: 546.0},
    "m5_max": {32: 460.0, 40: 614.0},
}


def scale_chip_profile_cores(base: ChipProfile, gpu_cores: int, *, display_model: str | None = None) -> ChipProfile:
    """Scale a tier-matched ChipProfile cleanly to a binned or detected GPU core count."""
    if isinstance(gpu_cores, bool) or not isinstance(gpu_cores, int) or not (1 <= gpu_cores <= 512):
        raise ValueError(f"gpu_cores must be an integer in 1..512, got {gpu_cores!r}")
    if gpu_cores == base.gpu_cores and display_model is None:
        return base
    ratio = gpu_cores / float(base.gpu_cores)
    if display_model:
        norm = re.sub(r"^apple\s+", "", display_model.strip().lower())
        stem = re.sub(r"[^a-z0-9]+", "_", norm).strip("_") or re.sub(r"_\d+c$", "", base.chip_id)
    else:
        stem = re.sub(r"_\d+c$", "", base.chip_id)
    new_id = f"{stem}_{gpu_cores}c"
    title = display_model or re.sub(r"\s*\(.*\)$", "", base.display_name)
    return replace(
        base,
        chip_id=new_id,
        display_name=f"{title} ({gpu_cores}-core GPU)",
        gpu_cores=gpu_cores,
        dram_bw_gbs=_DRAM_BW_BY_CORES.get(stem, {}).get(gpu_cores, base.dram_bw_gbs),
        fp32_tflops=round(base.fp32_tflops * ratio, 2),
        fp16_tflops=round(base.fp16_tflops * ratio, 2),
        mma_tflops=round(base.mma_tflops * ratio, 2),
    )


def detect_local_chip_profile() -> ChipProfile:
    """Auto-detect this Mac's exact Apple Silicon GPU model and `gpu-core-count` via IOKit."""
    try:
        proc = subprocess.run(
            ["/usr/sbin/ioreg", "-r", "-w", "0", "-c", "IOAccelerator", "-d", "2"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"Local GPU auto-detection unavailable: {exc}") from exc
    if proc.returncode != 0:
        raise ValueError(f"ioreg exited with code {proc.returncode} during local GPU detection")
    out = proc.stdout or ""
    m_model = re.search(r'"model"\s*=\s*"([^"]+)"', out)
    m_cores = re.search(r'"gpu-core-count"\s*=\s*(\d+)', out)
    if not m_model or not m_cores:
        raise ValueError("Could not read Apple Silicon GPU model and gpu-core-count from IOKit (pass an explicit --chip)")
    model_str = m_model.group(1).strip()
    cores = int(m_cores.group(1))
    base_key = _MODEL_TO_BASE_PROFILE.get(model_str.lower())
    if base_key is None:
        raise ValueError(f"Unrecognized local GPU model {model_str!r}; pass an explicit --chip")
    return scale_chip_profile_cores(CHIP_PROFILES[base_key], cores, display_model=model_str)


def _resolve_known_token(token: str) -> ChipProfile | None:
    if token in CHIP_PROFILES:
        return CHIP_PROFILES[token]
    if token in HOST_TO_CHIP:
        return CHIP_PROFILES[HOST_TO_CHIP[token]]
    if token in ("local", "auto"):
        return detect_local_chip_profile()
    m_scaled = re.fullmatch(r"([a-z0-9_]+)_(\d+)c", token)
    if m_scaled:
        stem, cores_s = m_scaled.group(1), m_scaled.group(2)
        base: ChipProfile | None = None
        if stem in CHIP_PROFILES:
            base = CHIP_PROFILES[stem]
        elif stem in HOST_TO_CHIP:
            base = CHIP_PROFILES[HOST_TO_CHIP[stem]]
        else:
            base = next((p for cid, p in CHIP_PROFILES.items() if re.sub(r"_\d+c$", "", cid) == stem), None)
        if base is not None:
            return scale_chip_profile_cores(base, int(cores_s))
    return None


def resolve_chip_profile(name_or_host: str | None) -> ChipProfile:
    if name_or_host is None:
        return CHIP_PROFILES["m5_max_40c"]
    key = name_or_host.strip().lower()
    if not key:
        raise ValueError(f"Unknown chip or host {name_or_host!r}; choose one of {', '.join(CHIP_PROFILES)}")

    # Support `<chip_or_host>:<N>c` single-level core-count override (disallow chained `:a:b`)
    if ":" in key:
        m_override = re.fullmatch(r"([a-z0-9_.-]+):(\d+)c?", key)
        if not m_override:
            raise ValueError(f"Invalid chip core-count override syntax {name_or_host!r}; expected <chip>:<cores>c")
        base_prof = resolve_chip_profile(m_override.group(1))
        return scale_chip_profile_cores(base_prof, int(m_override.group(2)))

    if key in CHIP_PROFILES:
        return CHIP_PROFILES[key]

    configured = host_chip_map()
    if key in configured:
        target = configured[key].strip().lower()
        m_cfg = re.fullmatch(r"([a-z0-9_.-]+):(\d+)c?", target)
        if m_cfg:
            base = _resolve_known_token(m_cfg.group(1))
            if base is None:
                raise ValueError(f"METAL_XRAY_HOST_CHIPS maps {name_or_host!r} to unknown chip {configured[key]!r}")
            return scale_chip_profile_cores(base, int(m_cfg.group(2)))
        base = _resolve_known_token(target)
        if base is None:
            raise ValueError(f"METAL_XRAY_HOST_CHIPS maps {name_or_host!r} to unknown chip {configured[key]!r}")
        return base

    direct = _resolve_known_token(key)
    if direct is not None:
        return direct
    raise ValueError(f"Unknown chip or host {name_or_host!r}; choose one of {', '.join(CHIP_PROFILES)}")


def pso_thread_cap_flag(cap: int | None, chip: ChipProfile) -> str | None:
    """A pipeline limit is a reason to investigate, not proof of register spills."""
    if (chip.gpu_family in ("apple7", "apple8") and type(cap) is int
            and 0 < cap < chip.max_threads_per_tg):
        return f"PSO_THREAD_CAP({cap}<{chip.max_threads_per_tg})"
    return None


PSO_THREAD_CAP_ADVICE = (
    "Check explicit thread limits and register pressure. Compare a second PSO with "
    "unroll(disable) or fewer live accumulators per shape. Sushi ROWS=7–8 gained "
    "2.53–4.68x on Apple7/8 but regressed on Apple9/10 (adapter-workflow §6.5)."
)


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

    if chip.gpu_family in ("apple7", "apple8"):
        lines.append("- Target <= 8 KiB threadgroup SRAM for up to 4 TGs/core or <= 16 KiB for up to 2.")
    if chip.gpu_family == "apple7":
        lines.append(
            "- Apple7 Register, Constant-Cache & Precision Rules: Fixed static register file + dedicated 32 KiB `threadgroup` SRAM "
            "+ 8 KiB constant cache (keep `constant` LUT tables <= 4 KiB to avoid thrashing!). Native `bfloat` ALU is NOT available "
            "(cast `bfloat` loads immediately to `float` or `half`; accumulate reductions in `float`). "
            "For fast sub-byte nibble unpack use `as_type<half2>(ushort2(q) | 0x6400u) - 1024.0h` (`mma_1024_plus`) "
            "and `select(h, -h, bool4(...))` for native 1.7x FP16 sign flip."
        )
    elif chip.gpu_family == "apple8":
        lines.append(
            "- Apple8 Register & Precision Rules: Fixed static register file + 32 KiB `threadgroup` SRAM; native `bfloat` "
            "supported (`Metal 3.1`). Keep inner-loop live registers compact (< 64 float regs/lane) to avoid occupancy cliffs; "
            "prefer `as_type<half2>(ushort2(q) | 0x6400u) - 1024.0h` and `select(h, -h, bool4(...))` for quantized unpack."
        )
    elif chip.gpu_family == "apple9":
        lines.append(
            "- Apple9 Dynamic Caching & Metal 4.0 Rules: Registers, L1 cache, and `threadgroup` memory share ONE 64 KiB dynamic SRAM pool. "
            "Do NOT allocate large `threadgroup` staging arrays when `simd_shuffle` / `simd_sum` or register tiling suffices—"
            "excess `threadgroup` bytes directly shrink L1/register occupancy! Native `bfloat4`, `simdgroup_matrix`, and "
            "Metal 4.0 `mpp::tensor_ops::matmul2d` (including `int8_t x int8_t -> int32_t` dual-tile `i8_step2`) supported on macOS 26.2+."
        )
    elif chip.gpu_family == "apple10":
        lines.append(
            "- Apple10 / Metal-4 NAX (G16S) Rules: 96 KiB Dynamic Caching + wide NAX matrix hardware. "
            "Scalar-row dot products lose to MMA at `M >= 3` (`M <= 2` decode only); switch to `mpp::tensor_ops::matmul2d` "
            "(including `INT8 x INT8 -> INT32` dual-tile `i8_step2` overlap before `float4` `fma` scale fold) for `M >= 16` prefill, "
            "and chunk large 40c prefill batches near `4,224` tokens to stay SLC-resident."
        )

    fam = family.lower()
    if any(k in fam for k in ("matmul", "moe", "attention", "mla", "gdn")) and not decode_dominant:
        if chip.has_metal4_tensor:
            lines.append(
                "- Matrix / Tensor Idiom (Apple10): Prefer `#include <metal_simdgroup_matrix>` (`simdgroup_float8x8` / "
                "`simdgroup_bfloat8x8` / `simdgroup_half8x8`) or Metal-4 `mpp::tensor_ops::matmul2d` for `M >= 16` tiles; "
                "test XOR swizzling for verified bank conflicts before growing the tile."
            )
        else:
            lines.append(
                "- Matrix Idiom: Use `#include <metal_simdgroup_matrix>` (`simdgroup_float8x8` accumulators over "
                "`simdgroup_half8x8` / `simdgroup_bfloat8x8` inputs) for `M >= 8`; test XOR swizzling for verified bank conflicts before growing the tile."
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
