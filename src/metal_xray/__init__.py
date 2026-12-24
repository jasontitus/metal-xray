"""Metal X-Ray (`metal_xray` v0.2): Static AIR Forensics, Multi-Silicon Cost Model,
Subgraph Fusion Planner, Differential Micro-Fuzzer, and Specialization Autotuner.
"""
from __future__ import annotations

__version__ = "0.2.0"

from .air_analyzer import (
    AIRBufferArg,
    AIRKernelProfile,
    analyze_msl_source_fallback,
    audit_mlx_fast_kernel_seams,
    compile_msl_batch_to_air,
    compile_msl_to_air,
    extract_function_constants,
    parse_air_llvm_ir,
    wrap_mlx_fast_kernel,
)
from .autotuner import (
    build_local_runner_binary,
    check_remote_worker_status,
    local_gpu_lock_is_free,
    rank_specializations_analytical,
    reflect_pso_local,
    run_probe_local,
    run_probe_on_remote_mac,
    specialize_msl_function_constants,
)
from .chip_profiles import (
    APPLE_SILICON_PROFILES,
    ChipProfile,
    render_chip_idiom_sheet,
    resolve_chip_profile,
)
from .cost_model import (
    KernelCostEstimate,
    WorkloadCost,
    compare_kernels_static,
    eval_grid_dim,
    eval_grid_dim_checked,
    evaluate_kernel_cost,
    render_compact_turn2_digest,
    render_synthesis_dossier,
    render_turn1_guardrails,
)
from .diff_tester import (
    DiffTestVerdict,
    classify_mismatch_forensics,
    emit_multi_silicon_dispatch_table,
    pack_params_struct_hex,
    parse_kernel_buffer_signature,
    run_differential_micro_fuzz,
    synthesize_two_tiny_shapes,
)
from .dispatch_profile import (
    build_dispatch_profiler_dylib,
    compute_dylib_cache_key,
    describe_sram_occupancy,
    parse_dispatch_report,
    render_dispatch_markdown,
    run_dispatch_profile,
)
from .experiments import run_experiment
from .fusion_planner import (
    FusionGroup,
    FusionPlan,
    OpNode,
    SubgraphDAG,
    TensorEdge,
    plan_subgraph_fusion,
    render_fusion_blueprint,
    render_fusion_plan_dossier,
)
from .measurement import controlled_compare
from .search import evaluate_search, rank_hypotheses, run_probe
from .workload import analyze_workload

__all__ = [
    "__version__",
    "APPLE_SILICON_PROFILES",
    "AIRBufferArg",
    "AIRKernelProfile",
    "ChipProfile",
    "DiffTestVerdict",
    "FusionGroup",
    "FusionPlan",
    "KernelCostEstimate",
    "OpNode",
    "SubgraphDAG",
    "TensorEdge",
    "WorkloadCost",
    "analyze_msl_source_fallback",
    "analyze_workload",
    "audit_mlx_fast_kernel_seams",
    "build_dispatch_profiler_dylib",
    "build_local_runner_binary",
    "check_remote_worker_status",
    "classify_mismatch_forensics",
    "compare_kernels_static",
    "compile_msl_batch_to_air",
    "compile_msl_to_air",
    "compute_dylib_cache_key",
    "controlled_compare",
    "describe_sram_occupancy",
    "emit_multi_silicon_dispatch_table",
    "eval_grid_dim",
    "eval_grid_dim_checked",
    "evaluate_kernel_cost",
    "evaluate_search",
    "extract_function_constants",
    "local_gpu_lock_is_free",
    "pack_params_struct_hex",
    "parse_air_llvm_ir",
    "parse_dispatch_report",
    "parse_kernel_buffer_signature",
    "plan_subgraph_fusion",
    "rank_specializations_analytical",
    "rank_hypotheses",
    "reflect_pso_local",
    "render_chip_idiom_sheet",
    "render_compact_turn2_digest",
    "render_dispatch_markdown",
    "render_fusion_blueprint",
    "render_fusion_plan_dossier",
    "render_synthesis_dossier",
    "render_turn1_guardrails",
    "resolve_chip_profile",
    "run_differential_micro_fuzz",
    "run_dispatch_profile",
    "run_experiment",
    "run_probe",
    "run_probe_local",
    "run_probe_on_remote_mac",
    "specialize_msl_function_constants",
    "synthesize_two_tiny_shapes",
    "audit_metal4_kernel_seams",
    "filter_metal4_capable_hosts",
    "host_supports_metal4",
    "requires_metal41_nax",
    "requires_metal4_mpp",
    "wrap_mlx_fast_kernel",
]

from .ir_vault import IR_VAULT_SCHEMA, append_ir_vault_record, is_quarantined_identifier
from .metal4_audit import audit_metal4_kernel_seams, filter_metal4_capable_hosts, host_supports_metal4, requires_metal41_nax, requires_metal4_mpp
from .diff_tester import compare_kernel_forensics_delta, format_diff_test_llm_feedback
from .pick import format_pick_llm_feedback
from .llm_optimizer import run_lazy_best_of_k_metal_optimization
