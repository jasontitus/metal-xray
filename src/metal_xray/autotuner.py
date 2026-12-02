"""Lock-aware Multi-Host Metal Probe, PSO Reflector, and Function-Constant Specialization Autotuner.

Supports:
  1. CPU-only `reflect_pso_local(...)` on any Mac with ZERO GPU queue execution,
     extracting exact AGX backend register-limited `maxTotalThreadsPerThreadgroup`,
     `staticThreadgroupMemoryLength`, and `MTLCounterSet` names.
  2. Lock-aware live ABBA GPU benchmarking across ALL Apple Silicon hosts:
       - `local` (acquiring `gpu-lock.sh` when free)
       - `m4-mini.local` (M4 Pro 24 GB, acquiring remote `gpu-lock.sh` when free)
       - `mac-studio.local` (M1 Ultra 128 GB, acquiring remote `gpu-lock.sh` when free)
       - `m1-mini.local` (M1 Mini 8 GB contention-free `Apple7` worker)
  3. Analytical per-chip specialization ranking with proper `[[function_constant]]` +
     `is_function_constant_defined` folding and hardware thread/SMEM legality checks.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
from typing import Any
import uuid

from .air_analyzer import analyze_msl_source_fallback, compile_msl_batch_to_air, parse_air_llvm_ir
from .chip_profiles import ChipProfile, resolve_chip_profile
from .cost_model import evaluate_kernel_cost

HERE = Path(__file__).resolve().parent
RUNNER_SRC = HERE / "native" / "metal_runner.mm"


def _get_local_bin_cache() -> Path:
    base = os.environ.get("METAL_XRAY_CACHE_DIR")
    root = Path(base) if base else (Path.home() / ".cache" / "metal_xray")
    return root / "bin" / "metal_runner"


def _resolve_default_lock_sh() -> Path:
    env_p = os.environ.get("METAL_XRAY_LOCK_SH")
    if env_p:
        return Path(env_p)
    cand = Path.home() / "experiments" / "sushi" / "scripts" / "gpu-lock.sh"
    try:
        if cand.is_file():
            return cand
    except OSError:
        pass
    return cand


DEFAULT_LOCK_SH = _resolve_default_lock_sh()


def build_local_runner_binary(out_bin: Path | None = None) -> Path:
    """Compile `metal_runner.mm` on CPU ONLY (zero GPU interaction)."""
    target_bin = out_bin or _get_local_bin_cache()
    target_bin.parent.mkdir(parents=True, exist_ok=True)
    if target_bin.is_file() and target_bin.stat().st_mtime >= RUNNER_SRC.stat().st_mtime:
        return target_bin
    subprocess.run(
        [
            "/usr/bin/clang++",
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wno-unused-parameter",
            "-fobjc-arc",
            "-framework",
            "Metal",
            "-framework",
            "Foundation",
            str(RUNNER_SRC),
            "-o",
            str(target_bin),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return target_bin


def local_gpu_lock_is_free(lock_sh: Path = DEFAULT_LOCK_SH) -> tuple[bool, str]:
    """Non-blocking check of local `gpu-lock.sh status`."""
    try:
        if not lock_sh.is_file():
            return True, "no_lock_script"
    except OSError as exc:
        return False, f"sandbox_cannot_stat_lock:{exc}"
    try:
        p = subprocess.run(["/bin/bash", str(lock_sh), "status"], capture_output=True, text=True, timeout=5)
        st = p.stdout.strip().splitlines()[0].strip() if p.stdout.strip() else "free"
        return (st.lower() == "free"), st
    except Exception as exc:
        return False, str(exc)


@contextmanager
def acquire_local_gpu_lock_if_needed(label: str = "xray", max_min: int = 5, lock_sh: Path = DEFAULT_LOCK_SH):
    """Acquire local `gpu-lock.sh` around brief micro-benchmarks."""
    has_lock = False
    try:
        has_lock = lock_sh.is_file()
    except OSError:
        has_lock = False
    if os.environ.get("INKLING_GPU_LOCK_HELD") or not has_lock:
        yield
        return
    owner = f"metal-xray-{label}-{uuid.uuid4().hex[:8]}"
    text = lock_sh.read_text(encoding="utf-8", errors="ignore")
    cmd = ["/bin/bash", str(lock_sh), "acquire", owner]
    if "--pid" in text and "--max-min" in text:
        cmd.extend(["--pid", str(os.getpid()), "--max-min", str(max_min)])
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=30)
    try:
        yield
    finally:
        subprocess.run(["/bin/bash", str(lock_sh), "release", owner], check=True, capture_output=True, text=True, timeout=15)


def reflect_pso_local(
    source: str,
    candidates: list[dict[str, Any]],
    *,
    function_name: str = "kernel_main",
) -> dict[str, Any]:
    """Run CPU-only `MTLComputePipelineState` reflection locally (`mode='reflect'`, zero GPU command queues)."""
    runner = build_local_runner_binary()
    payload = {
        "mode": "reflect",
        "source": source,
        "function_name": function_name,
        "candidates": candidates,
    }
    proc = subprocess.run([str(runner)], input=json.dumps(payload), capture_output=True, text=True, timeout=20)
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"ok": False, "error": (proc.stderr or proc.stdout).strip()[:400]}
    return json.loads(proc.stdout)


def run_probe_local(
    payload: dict[str, Any],
    *,
    require_free_lock: bool = True,
    max_lock_min: int = 5,
) -> dict[str, Any]:
    """Execute a live ABBA Metal benchmark locally under `gpu-lock.sh` ownership."""
    runner = build_local_runner_binary()
    if payload.get("mode") in ("reflect", "device_info"):
        proc = subprocess.run([str(runner)], input=json.dumps(payload), capture_output=True, text=True, timeout=20)
        return json.loads(proc.stdout)

    if require_free_lock and not os.environ.get("INKLING_GPU_LOCK_HELD"):
        is_free, st = local_gpu_lock_is_free()
        if not is_free:
            return {"ok": False, "skipped_busy_lock": True, "lock_status": st}

    with acquire_local_gpu_lock_if_needed("probe", max_min=max_lock_min):
        proc = subprocess.run([str(runner)], input=json.dumps(payload), capture_output=True, text=True, timeout=60)
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"ok": False, "error": (proc.stderr or proc.stdout).strip()[:400]}
        return json.loads(proc.stdout)


def check_remote_worker_status(ssh_target: str, timeout_s: int = 4) -> dict[str, Any]:
    """Probe an SSH Mac worker's reachability, chip name, RAM, and `gpu-lock.sh` status."""
    probe_cmd = (
        "echo CHIP=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown); "
        "echo MEM=$(sysctl -n hw.memsize 2>/dev/null || echo 0); "
        "if [ -x \"$HOME/experiments/sushi/scripts/gpu-lock.sh\" ]; then "
        "  echo LOCK=$(\"$HOME/experiments/sushi/scripts/gpu-lock.sh\" status 2>/dev/null | head -n 1); "
        "else echo LOCK=free; fi"
    )
    try:
        p = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={timeout_s}", ssh_target, probe_cmd],
            capture_output=True,
            text=True,
            timeout=timeout_s + 3,
        )
        if p.returncode != 0:
            return {"host": ssh_target, "reachable": False, "lock_free": False, "error": (p.stderr or p.stdout).strip()[:200]}
        kv = {}
        for line in p.stdout.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                kv[k.strip()] = v.strip()
        lock_st = kv.get("LOCK", "free")
        return {
            "host": ssh_target,
            "reachable": True,
            "chip": kv.get("CHIP", "unknown"),
            "mem_gib": round(int(kv.get("MEM", "0") or 0) / (1024**3), 1),
            "lock_status": lock_st,
            "lock_free": lock_st.lower() in ("free", "no_lock_script", ""),
        }
    except Exception as exc:
        return {"host": ssh_target, "reachable": False, "lock_free": False, "error": str(exc)}


def run_probe_on_remote_mac(
    ssh_target: str,
    payload: dict[str, Any],
    *,
    require_free_lock: bool = True,
    remote_dir: str = "/tmp/metal_xray_worker",
) -> dict[str, Any]:
    """Bootstrap `metal_runner.mm` onto `ssh_target` and execute `payload` safely under remote GPU lock if present."""
    q_dir = shlex.quote(remote_dir)
    src_text = RUNNER_SRC.read_text(encoding="utf-8")

    bootstrap_cmd = (
        f"mkdir -p {q_dir} && "
        f"cat > {q_dir}/metal_runner.mm.new && "
        f"if ! cmp -s {q_dir}/metal_runner.mm.new {q_dir}/metal_runner.mm 2>/dev/null || [ ! -x {q_dir}/metal_runner ]; then "
        f"  mv {q_dir}/metal_runner.mm.new {q_dir}/metal_runner.mm && "
        f"  /usr/bin/clang++ -std=c++17 -O2 -fobjc-arc -framework Metal -framework Foundation "
        f"    {q_dir}/metal_runner.mm -o {q_dir}/metal_runner; "
        f"else rm -f {q_dir}/metal_runner.mm.new; fi"
    )
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", ssh_target, bootstrap_cmd],
        input=src_text,
        text=True,
        check=True,
        capture_output=True,
        timeout=45,
    )

    is_gpu_mode = payload.get("mode", "sweep") not in ("reflect", "device_info")
    if is_gpu_mode and require_free_lock:
        st_info = check_remote_worker_status(ssh_target)
        if not st_info.get("reachable"):
            return {"ok": False, "error": st_info.get("error", "unreachable")}
        if not st_info.get("lock_free"):
            return {"ok": False, "skipped_busy_lock": True, "lock_status": st_info.get("lock_status")}

    owner = shlex.quote(f"metal-xray-{uuid.uuid4().hex[:8]}")
    if is_gpu_mode:
        exec_cmd = (
            f"LOCK_SH=\"$HOME/experiments/sushi/scripts/gpu-lock.sh\"; "
            f"if [ -x \"$LOCK_SH\" ]; then "
            f"  if grep -q -- '--max-min' \"$LOCK_SH\" 2>/dev/null; then "
            f"    \"$LOCK_SH\" acquire {owner} --pid $$ --max-min 5 >/dev/null; "
            f"  else "
            f"    \"$LOCK_SH\" acquire {owner} >/dev/null; "
            f"  fi; "
            f"  trap '\"$LOCK_SH\" release {owner} >/dev/null 2>&1 || true' EXIT; "
            f"fi; "
            f"{q_dir}/metal_runner"
        )
    else:
        exec_cmd = f"{q_dir}/metal_runner"

    run_proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", ssh_target, exec_cmd],
        input=json.dumps(payload),
        text=True,
        check=True,
        capture_output=True,
        timeout=75,
    )
    return json.loads(run_proc.stdout)


def specialize_msl_function_constants(source_template: str, constants: list[dict[str, Any]]) -> str:
    """Fold `[[function_constant(idx)]]` and `is_function_constant_defined(name)` into `constant constexpr`."""
    s = source_template
    defined_names: set[str] = set()
    for c in constants:
        cname = c.get("name")
        cval = c.get("value")
        cidx = c.get("index")
        ctype = c.get("type", "uint")
        if cname is None:
            continue
        defined_names.add(cname)
        lit = ("true" if cval else "false") if ctype == "bool" else str(cval)
        pat = rf"constant\s+[A-Za-z0-9_]+\s+{re.escape(cname)}\s*\[\[\s*function_constant\s*\(\s*{cidx}\s*\)\s*\]\][^;]*;"
        s = re.sub(pat, f"constant constexpr {ctype} {cname} = {lit};", s)

    def _replace_is_defined(m: re.Match[str]) -> str:
        ident = m.group(1).strip()
        return "true" if ident in defined_names else "false"

    s = re.sub(r"\bis_function_constant_defined\s*\(\s*([A-Za-z_]\w*)\s*\)", _replace_is_defined, s)
    return s


def rank_specializations_analytical(
    source_template: str,
    candidates: list[dict[str, Any]],
    workloads: list[dict[str, int]],
    target_chips: list[str | ChipProfile],
    *,
    family: str = "",
    function_name: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Rank Function-Constant specializations per Apple Silicon generation analytically, rejecting illegal configs."""
    chips = [resolve_chip_profile(c) if isinstance(c, str) else c for c in target_chips]
    specialized_sources = [
        specialize_msl_function_constants(source_template, cand.get("constants", []))
        for cand in candidates
    ]

    per_chip_winners: dict[str, dict[str, Any]] = {}
    for ch in chips:
        batch_ir = compile_msl_batch_to_air([(src, ch.metal_std) for src in specialized_sources])
        scored: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []

        for cand, spec_src, (ir_txt, backend, _) in zip(candidates, specialized_sources, batch_ir):
            t_arr = [int(x) for x in (cand.get("threads") or [32, 1, 1])] + [1, 1, 1]
            t_prod = t_arr[0] * t_arr[1] * t_arr[2]
            if t_prod > ch.max_threads_per_tg or t_prod <= 0:
                rejected.append({"label": cand["label"], "reason": f"threads={t_prod} > max_threads_per_tg={ch.max_threads_per_tg}"})
                continue

            fn = cand.get("function_name") or function_name
            air = (
                parse_air_llvm_ir(ir_txt, function_name=fn, backend_tag=backend, metal_std=ch.metal_std, original_msl=spec_src)
                if ir_txt else analyze_msl_source_fallback(spec_src, fn or "spec_fn")
            )
            if air.static_tg_bytes > int(ch.max_tg_mem_kb * 1024):
                rejected.append({"label": cand["label"], "reason": f"static_tg_bytes={air.static_tg_bytes} > {int(ch.max_tg_mem_kb*1024)}"})
                continue

            disp = {"threads": cand["threads"], "grid": cand["grid"]}
            est = evaluate_kernel_cost(air, disp, workloads, ch, family=family)
            scored.append(
                {
                    "label": cand["label"],
                    "constants": cand.get("constants", []),
                    "threads": cand["threads"],
                    "grid": cand["grid"],
                    "geomean_est_us": est.geomean_est_us,
                    "primary_bottleneck": est.primary_bottleneck,
                    "static_tg_bytes": air.static_tg_bytes,
                    "est_live_regs_32b": air.est_live_regs_32b,
                    "flags": est.bottleneck_flags,
                }
            )

        scored.sort(key=lambda r: r["geomean_est_us"])
        per_chip_winners[ch.chip_id] = {
            "chip": ch.display_name,
            "best": scored[0] if scored else None,
            "worst": scored[-1] if scored else None,
            "predicted_gain_over_worst": round(scored[-1]["geomean_est_us"] / max(1e-3, scored[0]["geomean_est_us"]), 3) if len(scored) >= 2 else 1.0,
            "ranked": scored,
            "rejected": rejected,
        }
    return per_chip_winners
