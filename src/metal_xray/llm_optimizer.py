"""Backend-agnostic Two-Stage Lazy Best-of-k + Counterexample Repair Metal Optimizer (`metal-xray optimize`).

Works with any OpenAI-compatible `/v1/chat/completions` server (`Sushi`, `mlx-serve`, `vLLM`, or cloud APIs):
1. Temperature-ladder sampling (`T = 0.0 -> 0.35 -> 0.55 -> 0.80` across `k` rollouts) with `<think>...</think>`
   stripping before code extraction and optional `reasoning_budget_tokens` forwarding.
2. Stage A (Lock-free Pre-Filter):
   - Deduplicates identical normalized MSL sources.
   - Compiles each unique candidate to AIR (`compile_msl_to_air`), runs optional Metal-4 seam lint, rejects
     compile failures, and deduplicates candidates that compile to identical AIR bitcode/IR!
   - Runs fast odd-tail + poison + optional nonfinite/unaligned `diff-test` parity checks.
3. Stage B (Locked Multi-Candidate Palindromic ABBA):
   - Ranks parity-passing distinct survivors by static `evaluate_kernel_cost` when `> max_finalists` (`4` default)
     and executes a single locked multi-variant `pick` / `controlled_compare` ABBA tournament against baseline!
4. Turn 2+ Counterexample / PSO-Cliff Repair:
   - Whenever `0` candidates reach `min_speedup`, feeds structured `format_diff_test_llm_feedback` (exact first
     diverging canary index/coordinates for `wrong_output`, compiler error for `compile_error`, or PSO/AIR
     register/SRAM cliff delta for `correct_but_slow`) into Turn 2!
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
import errno
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import socket
import time
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request

from .air_analyzer import _PROVENANCE_PREFIX, compile_msl_to_air, parse_air_llvm_ir
from .autotuner import host_failure
from .chip_profiles import resolve_chip_profile
from .cost_model import evaluate_kernel_cost, render_turn1_guardrails
from .diff_tester import (
    DiffTestVerdict,
    default_dims,
    format_diff_test_llm_feedback,
    parse_kernel_buffer_signature,
    run_differential_micro_fuzz,
)
from .ir_vault import append_ir_vault_record
from .metal4_audit import audit_metal4_kernel_seams, requires_metal41_nax, requires_metal4_mpp
from .source_loader import load_metal_source

MAX_HTTP_BYTES = 8 * 1024 * 1024
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*\Z", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:metal|msl|cpp|c\+\+|c)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


class ChatEndpointError(RuntimeError):
    """Raised when the OpenAI-compatible chat endpoint fails or returns unusable text."""


def default_temperature_ladder(k: int) -> list[float]:
    """Empirical temperature ladder (`T=0.0` greedy anchor + `0.35`, `0.55`, `0.80` exploration rungs)."""
    if type(k) is not int or not (1 <= k <= 32):
        raise ValueError("k must be an integer in 1..32")
    ladder: list[float] = []
    for idx in range(k):
        if idx == 0:
            ladder.append(0.0)
        elif idx < 4:
            ladder.append(0.35)
        elif idx < 8:
            ladder.append(0.55)
        else:
            ladder.append(0.80)
    return ladder


def strip_thinking_trace(raw_reply: str) -> tuple[str, bool]:
    """Strip `<think>...</think>` blocks; return `(visible_text, think_stalled)`."""
    if not isinstance(raw_reply, str):
        return "", False
    if "<think>" in raw_reply.lower() and "</think>" not in raw_reply.lower():
        cleaned = _UNCLOSED_THINK_RE.sub("", raw_reply).strip()
        return cleaned, True
    cleaned = _THINK_BLOCK_RE.sub("", raw_reply).strip()
    return cleaned, False


def extract_msl_candidate(raw_reply: str, *, expected_function: str | None = None) -> tuple[str | None, dict[str, Any]]:
    """Extract MSL kernel code from visible assistant text (never from inside `<think>`)."""
    visible, stalled = strip_thinking_trace(raw_reply)
    meta: dict[str, Any] = {"think_stalled": stalled, "visible_chars": len(visible)}
    if not visible:
        meta["parse_error"] = "think_truncated_no_visible_answer" if stalled else "empty_reply"
        return None, meta
    blocks = [m.group(1).strip() for m in _CODE_FENCE_RE.finditer(visible) if m.group(1).strip()]
    if blocks:
        if expected_function:
            matching = [b for b in blocks if re.search(rf"\b{re.escape(expected_function)}\s*\(", b)]
            if matching:
                return matching[-1], meta
        kernel_blocks = [b for b in blocks if re.search(r"\bkernel\s+void\b|\[\[\s*kernel\s*\]\]", b)]
        if kernel_blocks:
            return kernel_blocks[-1], meta
        return blocks[-1], meta
    if re.search(r"\bkernel\s+void\b|\[\[\s*kernel\s*\]\]", visible):
        return visible, meta
    meta["parse_error"] = "no_metal_code_block_found"
    return None, meta


def resolve_api_endpoint(api_base: str, api_key_env: str = "") -> tuple[str, str]:
    providers = (
        ("OPENAI_API_KEY", "https://api.openai.com/v1"),
        ("DEEPINFRA_API_KEY", "https://api.deepinfra.com/v1/openai"),
        ("OPENROUTER_API_KEY", "https://openrouter.ai/api/v1"),
    )
    if api_key_env:
        key = os.environ.get(api_key_env, "")
        if not key:
            raise ValueError(f"API key environment variable {api_key_env!r} is empty")
        default_url = next((u for n, u in providers if n == api_key_env), "http://127.0.0.1:8080/v1")
        return (api_base or default_url), key
    if api_base:
        parsed = urllib.parse.urlsplit(api_base)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid --api-base URL: {api_base!r}")
        for env_name, url in providers:
            if parsed.hostname == urllib.parse.urlsplit(url).hostname:
                return api_base, (os.environ.get(env_name) or os.environ.get("API_KEY") or "local")
        return api_base, (os.environ.get("API_KEY") or "local")
    raise ValueError("Specify --api-base (e.g. http://127.0.0.1:11434/v1) or --api-key-env explicitly")


def _retry_delay(retry_after: str | None, attempt: int) -> float:
    delay = float(2 ** attempt)
    if retry_after:
        try:
            delay = float(retry_after)
        except ValueError:
            try:
                delay = parsedate_to_datetime(retry_after).timestamp() - time.time()
            except (TypeError, ValueError, OverflowError):
                pass
    return min(30.0, max(0.0, delay)) if math.isfinite(delay) else 30.0


# Request fields an endpoint refused for a model, so that only the first request finds out.
_REFUSED_FIELDS: dict[tuple[str, str], set[str]] = {}


def chat_request_body(payload: dict[str, Any], api_base: str) -> dict[str, Any]:
    """Fit a request to the endpoint: OpenAI renamed `max_tokens`, and its reasoning
    models accept no `temperature`."""
    refused = _REFUSED_FIELDS.get((api_base, payload["model"]), set())
    body = {key: value for key, value in payload.items() if key == "max_tokens" or key not in refused}
    if "max_tokens" in refused or urllib.parse.urlsplit(api_base).hostname == "api.openai.com":
        body["max_completion_tokens"] = body.pop("max_tokens")
    return body


def note_refused_field(exc: urllib.error.HTTPError, body: dict[str, Any], api_base: str) -> bool:
    """Whether HTTP 400 names an optional field of this request; the next body then omits it."""
    if exc.code != 400:
        return False
    try:
        error = json.loads(exc.read(65536).decode("utf-8"))["error"]
        field, code = error["param"], error["code"]
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        return False
    if field not in ("max_tokens", "temperature", "seed") or field not in body or not str(code).startswith("unsupported_"):
        return False
    _REFUSED_FIELDS.setdefault((api_base, body["model"]), set()).add(field)
    return True


def _sent_temperature(temperature: float, model: str, api_base: str) -> float | None:
    """What to record for a rollout: None if the endpoint refused the field and used its own default."""
    return None if "temperature" in _REFUSED_FIELDS.get((api_base, model), ()) else temperature


def query_chat_completion(
    messages: list[dict[str, str]],
    *,
    model: str,
    api_base: str,
    api_key: str,
    temperature: float = 0.0,
    max_tokens: int = 8192,
    reasoning_budget_tokens: int | None = None,
    seed: int | None = None,
    timeout_s: float = 240.0,
) -> str:
    """Query an OpenAI-compatible `/chat/completions` endpoint safely (unredirected auth, bounded read)."""
    url = api_base.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
    }
    if reasoning_budget_tokens is not None:
        payload["reasoning_budget_tokens"] = int(reasoning_budget_tokens)
    if seed is not None:
        payload["seed"] = int(seed)

    raw = b""
    attempt = 0
    while True:
        request_body = chat_request_body(payload, api_base)
        req = urllib.request.Request(
            url,
            data=json.dumps(request_body, allow_nan=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        req.add_unredirected_header("Authorization", f"Bearer {api_key}")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read(MAX_HTTP_BYTES + 1)
            if len(raw) > MAX_HTTP_BYTES:
                raise ChatEndpointError("Chat endpoint response exceeded 8 MiB safety cap")
            break
        except urllib.error.HTTPError as exc:
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            refused = note_refused_field(exc, request_body, api_base)
            exc.close()
            if refused:
                continue
            if exc.code not in {429, 500, 502, 503, 504} or attempt == 2:
                raise ChatEndpointError(f"Chat endpoint returned HTTP {exc.code}") from exc
            time.sleep(_retry_delay(retry_after, attempt))
        except (OSError, http.client.HTTPException) as exc:
            reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
            transient = isinstance(reason, (
                ConnectionError, TimeoutError, http.client.RemoteDisconnected,
                http.client.IncompleteRead, http.client.BadStatusLine,
            )) or (isinstance(reason, OSError) and reason.errno in {
                errno.EAGAIN, errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ETIMEDOUT,
                errno.ECONNRESET, errno.ECONNABORTED, errno.ECONNREFUSED, errno.EPIPE,
            }) or (isinstance(reason, socket.gaierror) and reason.errno == socket.EAI_AGAIN)
            if not transient or attempt == 2:
                raise ChatEndpointError(f"Chat endpoint connection failed: {exc}") from exc
            time.sleep(_retry_delay(None, attempt))
        attempt += 1

    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ChatEndpointError("Chat endpoint returned invalid JSON") from exc
    choices = body.get("choices") if isinstance(body, dict) else None
    msg = choices[0].get("message") if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
    if not isinstance(msg, dict):
        raise ChatEndpointError("Chat endpoint response lacked choices[0].message")
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    if isinstance(reasoning, str) and reasoning.strip() and "<think>" not in str(content):
        if isinstance(content, str) and content.strip():
            return f"<think>{reasoning}</think>\n{content}"
        return f"<think>{reasoning}"
    if not isinstance(content, str) or not content.strip():
        raise ChatEndpointError("Chat endpoint returned empty message content")
    return content


def _normalize_msl_fingerprint(code: str) -> str:
    from .msl_source import mask_noncode
    stripped = re.sub(r"\s+", " ", mask_noncode(code)).strip()
    return hashlib.sha256(stripped.encode("utf-8")).hexdigest()


def build_metal_turn1_prompt(
    baseline_code: str,
    *,
    function_name: str,
    chip: str = "local",
    dispatch: dict[str, Any] | None = None,
    workload: dict[str, Any] | None = None,
) -> str:
    chip_prof = resolve_chip_profile(chip)
    guardrails = render_turn1_guardrails(chip_prof.chip_id)
    disp_str = json.dumps(dispatch) if dispatch else "preserve baseline grid/threadgroup contract"
    wl_str = json.dumps(workload) if workload else "general production shapes + odd/prime tails"
    return (
        f"{guardrails}\n\n"
        f"### Target Kernel (`{function_name}` on `{chip_prof.display_name}` / `{chip_prof.gpu_family}`)\n"
        f"- Baseline dispatch: `{disp_str}`\n"
        f"- Target workload envelope: `{wl_str}`\n"
        "- Hard Contract:\n"
        f"  1. Keep entry signature `kernel void {function_name}(...)` and all `[[buffer(i)]]` types/indices identical.\n"
        "  2. Handle arbitrary ragged/odd tail dimensions, sub-16B slice offsets (`packed_float4` or `uintptr_t` alignment check), and IEEE NaN/±Inf edge cases.\n"
        "  3. Return ONE complete, self-contained compilable `.metal` code block inside ```metal ... ```.\n\n"
        f"```metal\n{baseline_code.strip()}\n```\n"
    )


def _contract_problem(code: str, function_name: str, base_sig: list[dict[str, Any]]) -> str | None:
    """What makes a reply unusable as a drop-in for the baseline kernel, or None."""
    contract = [[(p["index"], p["type"], p["kind"], p["writable"]) for p in sig]
                for sig in (parse_kernel_buffer_signature(code, function_name), base_sig)]
    if contract[0] == contract[1]:
        return None
    if not contract[0]:
        return f"The reply has no kernel `{function_name}` with a readable buffer signature."
    return f"The buffer parameters of `{function_name}` differ from the baseline."


def _not_tested_reason(verdict: DiffTestVerdict) -> str | None:
    """Why the verdict says nothing about the candidate: the worker or the baseline failed. None if it does."""
    if verdict.bug_category == "INTERRUPTED":
        return verdict.diagnostic_summary
    if verdict.bug_category != "RUNNER_OR_REFERENCE_ERROR" or not verdict.case_results:
        return None
    response = verdict.case_results[-1].get("response")
    if reason := host_failure(response):
        return reason
    rows = response.get("results")
    if isinstance(rows, list) and rows and isinstance(rows[0], dict) and rows[0].get("ok") is False:
        return f"the baseline itself failed: {rows[0].get('error')}"
    return None


def _estimated_gpu_us(
    ir_txt: str, code: str, *, function_name: str, backend: Any, metal_std: str, chip_prof: Any,
    dispatch: dict[str, Any], workload: dict[str, Any],
) -> float:
    air_prof = parse_air_llvm_ir(
        ir_txt, function_name=function_name, backend_tag=backend, metal_std=metal_std, original_msl=code
    )
    estimate = evaluate_kernel_cost(air_prof, dispatch, [workload], chip_prof)
    return estimate.geomean_est_us if estimate.eligible_for_ranking else float("inf")


def run_lazy_best_of_k_metal_optimization(
    baseline_path: str | Path,
    *,
    function_name: str,
    model: str,
    api_base: str,
    api_key: str = "local",
    output_elements: int | str,
    buffer_elements: dict[int, int | str],
    base_dispatch: dict[str, Any],
    workload: dict[str, Any],
    representative_cases: list[dict[str, Any]] | None = None,
    work_contract: dict[str, Any] | None = None,
    params_abi: list[dict[str, str]] | None = None,
    dims: list[str] | None = None,
    k: int = 4,
    turns: int = 2,
    mode: str = "best-of-k",
    max_finalists: int = 4,
    min_speedup: float = 1.15,
    atol: float = 0.0,
    rtol: float = 0.0,
    check_nonfinite: bool = True,
    check_unaligned: bool = True,
    chip: str = "local",
    hosts: tuple[str, ...] | None = None,
    concurrency: int = 4,
    max_tokens: int = 8192,
    reasoning_budget_tokens: int | None = None,
    emit_xray_trace: str | Path | None = None,
    trace_split: str = "unspecified_quarantine",
    chat_fn: Callable[..., str] | None = None,
    diff_fn: Callable[..., DiffTestVerdict] | None = None,
) -> dict[str, Any]:
    """Execute Two-Stage Lazy Best-of-k + Counterexample Repair optimization on a Metal kernel."""
    if mode not in ("best-of-k", "lazy-pass"):
        raise ValueError("mode must be 'best-of-k' or 'lazy-pass'")
    if type(turns) is not int or not (1 <= turns <= 4):
        raise ValueError("turns must be an integer in 1..4")
    if type(max_finalists) is not int or not (1 <= max_finalists <= 8):
        raise ValueError("max_finalists must be an integer in 1..8")
    if not math.isfinite(min_speedup) or min_speedup <= 1.0:
        raise ValueError("min_speedup must be > 1.0")

    baseline_code = load_metal_source(str(baseline_path))
    base_sig = parse_kernel_buffer_signature(baseline_code, function_name)
    if not base_sig:
        raise ValueError(f"Could not parse kernel signature for {function_name!r} in {baseline_path}")

    chip_prof = resolve_chip_profile(chip)
    eff_chat = chat_fn or query_chat_completion
    eff_diff = diff_fn or run_differential_micro_fuzz
    temps = default_temperature_ladder(k)
    eff_cases = representative_cases if representative_cases else [dict(workload)]
    vary_nothing = dims is not None and not dims
    dims = default_dims(workload) if dims is None else dims
    if diff_fn is None:
        if not work_contract:
            raise ValueError(
                "No candidate can be timed without a work contract (--work), and no model was called. Example: "
                '{"work":{"fixed":true,"operations":"M*N"},"execution":{"idempotent":true,"reset":"before_sample"}}. '
                "State idempotence only if it is true for this kernel."
            )
        # Everything that would make the harness refuse every candidate has to come up before the first paid call.
        plan = run_differential_micro_fuzz(
            baseline_code,
            base_dispatch,
            [{"label": "plan", "code": baseline_code, "dispatch": base_dispatch}],
            function_name=function_name,
            params_abi=params_abi,
            dims=dims,
            sample_workload=workload,
            preferred_hosts=hosts,
            output_elements=output_elements,
            buffer_elements=buffer_elements,
            representative_cases=eff_cases,
            work_contract=work_contract,
            check_nonfinite=check_nonfinite,
            check_unaligned_slices=check_unaligned,
            plan_only=True,
        )
        if not plan.ok:
            raise ValueError(f"{plan.diagnostic_summary} No model was called.")
        if not plan.odd_shape and not vary_nothing:
            raise ValueError(
                "Every candidate would be checked on the sample shape only, so a kernel that is wrong on other shapes "
                "could win. Add a case with odd extents to --cases (needed if the workload has stride, group or block "
                "metadata), or name the dimensions with --dims. For a kernel that is only ever used with this shape, "
                "pass --dims ''. No model was called."
            )

    turn1_prompt = build_metal_turn1_prompt(
        baseline_code, function_name=function_name, chip=chip_prof.chip_id, dispatch=base_dispatch, workload=workload
    )
    sys_msg = {
        "role": "system",
        "content": "You are an Apple Silicon Metal GPU compiler and kernel optimization specialist. Emit exact, compilable MSL.",
    }

    all_turns_log: list[dict[str, Any]] = []
    best_winner: dict[str, Any] | None = None
    repair_seed: dict[str, Any] | None = None
    llm_calls = 0
    interrupted = False

    def _evaluate(rec: dict[str, Any], turn: int) -> dict[str, Any] | None:
        """Test and time one compiled candidate, note the outcome in `rec`, and return it if it won.

        A failure here belongs to this candidate; the other paid rollouts must survive it.
        """
        nonlocal interrupted
        label = f"t{turn}_r{rec['rollout']}"
        try:
            verdict = eff_diff(
                baseline_code,
                base_dispatch,
                [{"label": label, "code": rec["code"], "dispatch": base_dispatch}],
                function_name=function_name,
                params_abi=params_abi,
                dims=dims,
                sample_workload=workload,
                preferred_hosts=hosts,
                atol=atol,
                rtol=rtol,
                output_elements=output_elements,
                buffer_elements=buffer_elements,
                representative_cases=eff_cases,
                work_contract=work_contract,
                check_nonfinite=check_nonfinite,
                check_unaligned_slices=check_unaligned,
            )
        except Exception as exc:
            rec["status"] = "evaluation_error"
            rec["error"] = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, ValueError):  # such as a Metal 4 kernel for a worker that cannot run it
                rec["feedback"] = f"### Metal-XRay Turn-2 Feedback\n- **Verdict**: `REJECTED`\n- {exc}"
            return None
        speedup = verdict.measured_speedup_vs_baseline
        rec["parity_passed"] = verdict.parity_passed
        rec["bug_category"] = verdict.bug_category
        rec["speedup_x"] = speedup
        rec["diagnostic_summary"] = verdict.diagnostic_summary
        interrupted = interrupted or verdict.bug_category == "INTERRUPTED"
        not_tested = _not_tested_reason(verdict)
        if not_tested:
            # Not a fault of this kernel, so there is nothing to repair.
            rec["status"] = "not_tested"
            rec["error"] = not_tested
            return None
        sources = {"baseline_source": baseline_code, "candidate_source": rec["code"], "function_name": function_name}
        for options in (sources, {}):  # without the static comparison if that one fails
            try:
                rec["feedback"] = format_diff_test_llm_feedback(
                    verdict, measured_speedup=speedup, min_speedup=min_speedup, chip=chip_prof.chip_id, **options
                )
                break
            except ValueError as exc:
                rec["static_analysis_error"] = str(exc)
        if verdict.parity_passed and isinstance(speedup, (int, float)) and speedup >= min_speedup:
            return {"label": label, "code": rec["code"], "speedup_x": speedup, "turn": turn,
                    "ragged_tails_tested": verdict.odd_ok}
        return None

    for turn_idx in range(1, turns + 1):
        if turn_idx == 1:
            turn_temps = temps
            base_messages = [sys_msg, {"role": "user", "content": turn1_prompt}]
        else:
            if repair_seed is None:
                break
            # Turn 2+: focused repair rollouts (up to min(k, 2) samples: greedy + 0.35)
            turn_temps = temps[: min(len(temps), 2)]
            base_messages = [
                sys_msg,
                {"role": "user", "content": turn1_prompt},
                {"role": "assistant", "content": f"```metal\n{repair_seed['code']}\n```"},
                {
                    "role": "user",
                    "content": repair_seed["feedback"] + "\n\nReturn the repaired complete `.metal` kernel inside ```metal ... ```.",
                },
            ]

        rollout_records: list[dict[str, Any]] = []
        seen_src_hashes: set[str] = {_normalize_msl_fingerprint(baseline_code)}
        seen_air_hashes: set[str] = set()
        compile_survivors: list[dict[str, Any]] = []

        def _sample_one(r_i: int, temp: float) -> tuple[int, float, str | None, str | None]:
            try:
                txt = eff_chat(
                    base_messages,
                    model=model,
                    api_base=api_base,
                    api_key=api_key,
                    temperature=temp,
                    max_tokens=max_tokens,
                    reasoning_budget_tokens=reasoning_budget_tokens,
                    seed=(1000 * turn_idx + r_i) if temp > 0 else None,
                )
                return r_i, temp, txt, None
            except Exception as exc:
                return r_i, temp, None, str(exc)

        batch_indices = list(enumerate(turn_temps))
        if mode == "best-of-k" and len(batch_indices) > 1 and concurrency > 1:
            with ThreadPoolExecutor(max_workers=min(concurrency, len(batch_indices))) as pool:
                raw_samples = list(pool.map(lambda it: _sample_one(it[0], it[1]), batch_indices))
        else:
            raw_samples = []

        for idx_pos, (r_i, temp) in enumerate(batch_indices):
            if raw_samples:
                _, _, reply_txt, err_s = raw_samples[idx_pos]
            else:
                _, _, reply_txt, err_s = _sample_one(r_i, temp)
            llm_calls += 1
            rec: dict[str, Any] = {"rollout": r_i, "temperature": _sent_temperature(temp, model, api_base)}
            if err_s or not reply_txt:
                rec["status"] = "endpoint_error"
                rec["error"] = err_s or "empty_response"
                rollout_records.append(rec)
                continue

            code, parse_meta = extract_msl_candidate(reply_txt, expected_function=function_name)
            rec.update(parse_meta)
            if not code:
                rec["status"] = "parse_failed"
                rollout_records.append(rec)
                continue

            src_fp = _normalize_msl_fingerprint(code)
            if src_fp in seen_src_hashes:
                rec["status"] = "duplicate_source_skipped"
                rollout_records.append(rec)
                continue
            seen_src_hashes.add(src_fp)

            # The harness sends metal4.1 for such kernels too; profiles only name the default standard.
            metal_std = ("metal4.1" if chip_prof.has_metal4_tensor and requires_metal41_nax(code)
                         else chip_prof.metal_std)

            # Metal 4 static seam check (0 GPU cost)
            if requires_metal4_mpp(code):
                m4_audit = audit_metal4_kernel_seams(code, metal_std=metal_std, dispatch=base_dispatch)
                rec["metal4_audit"] = m4_audit
                if not m4_audit["ok"]:
                    rec["status"] = "metal4_seam_error"
                    rec["code"] = code
                    rec["feedback"] = "### Metal-XRay Metal-4 Seam Audit Failed\n" + "\n".join(
                        f"- `{iss['code']}`: {iss['message']} Fix: {iss['fix']}" for iss in m4_audit["issues"]
                    )
                    rollout_records.append(rec)
                    continue

            # Offline AIR compile + AIR deduplication (0 GPU lock cost!)
            ir_txt, backend, comp_err = compile_msl_to_air(code, metal_std=metal_std, allow_remote=False)
            if ir_txt is None and comp_err and "xcrun" not in str(comp_err).lower():
                rec["status"] = "compile_error"
                rec["compile_error"] = comp_err
                rec["code"] = code
                rec["feedback"] = (
                    "### Metal-XRay Turn-2 Compiler Error Feedback\n"
                    f"- **Verdict**: `COMPILE_ERROR`\n```\n{comp_err}\n```\n"
                    "- Fix all MSL syntax/type errors while keeping the exact kernel buffer signature."
                )
                rollout_records.append(rec)
                continue

            contract_problem = _contract_problem(code, function_name, base_sig)
            if contract_problem:
                rec["status"] = "contract_error"
                rec["code"] = code
                rec["feedback"] = (
                    "### Metal-XRay Turn-2 Kernel Contract Feedback\n"
                    f"- **Verdict**: `CONTRACT_ERROR`\n- {contract_problem}\n"
                    f"- Keep the entry name `{function_name}` and every `[[buffer(i)]]` type and index of the baseline."
                )
                rollout_records.append(rec)
                continue

            est_cost_us = float("inf")
            if ir_txt:
                # The first line of compiled AIR names the source, which is different for every candidate.
                air_text = ir_txt.split("\n", 1)[1] if ir_txt.startswith(_PROVENANCE_PREFIX) else ir_txt
                air_hash = hashlib.sha256(air_text.encode("utf-8")).hexdigest()
                if air_hash in seen_air_hashes:
                    rec["status"] = "duplicate_compiled_air_skipped"
                    rollout_records.append(rec)
                    continue
                seen_air_hashes.add(air_hash)
                try:
                    est_cost_us = _estimated_gpu_us(
                        ir_txt, code, function_name=function_name, backend=backend, metal_std=metal_std,
                        chip_prof=chip_prof,
                        dispatch=base_dispatch, workload=workload,
                    )
                except Exception as exc:
                    # The estimate only orders the finalists; the measurement decides.
                    rec["static_analysis_error"] = str(exc)
                rec["est_gpu_us"] = est_cost_us if math.isfinite(est_cost_us) else None

            rec["status"] = "compiled_unique"
            rec["code"] = code
            if mode == "lazy-pass":
                # Evaluate immediately and stop early if >= min_speedup!
                rollout_records.append(rec)
                best_winner = _evaluate(rec, turn_idx)
                if best_winner is not None or interrupted:
                    break
            else:
                compile_survivors.append(rec)
                rollout_records.append(rec)

        # Stage B for `best-of-k`: screen parity & time top `max_finalists` in a single batch!
        if mode == "best-of-k" and compile_survivors:
            compile_survivors.sort(key=lambda r: float(r["est_gpu_us"]) if isinstance(r.get("est_gpu_us"), (int, float)) else float("inf"))
            finalists = compile_survivors[:max_finalists]
            # Evaluate each finalist cleanly so one parity failure still gives exact per-candidate feedback
            # while passing finalists compete for peak measured speedup.
            for fin in finalists:
                if interrupted:
                    break
                won = _evaluate(fin, turn_idx)
                if won is not None and (best_winner is None or won["speedup_x"] > best_winner["speedup_x"]):
                    best_winner = won

        all_turns_log.append({"turn": turn_idx, "rollouts": [
            {k_r: v_r for k_r, v_r in r.items() if k_r != "code"} for r in rollout_records
        ]})

        if best_winner is not None or interrupted:
            break

        # Pick best Turn-1 near-miss (`correct_but_slow` > `parity_failed` > `compile_error`) for Turn-2 repair!
        candidates_with_feedback = [r for r in rollout_records if r.get("code") and r.get("feedback")]
        if candidates_with_feedback:
            def _repair_rank(r: dict[str, Any]) -> tuple[int, float]:
                if r.get("parity_passed"):
                    return (3, float(r.get("speedup_x") or 0.0))
                if r.get("status") == "compiled_unique":
                    return (2, 0.0)
                return (1, 0.0)

            repair_seed = max(candidates_with_feedback, key=_repair_rank)

    vault_receipt = None
    if emit_xray_trace and best_winner is not None:
        vault_receipt = append_ir_vault_record(
            emit_xray_trace,
            domain="metal",
            task_id=f"{Path(baseline_path).stem}::{function_name}",
            baseline_code=baseline_code,
            winner_code=best_winner["code"],
            speedup_x=float(best_winner["speedup_x"]),
            parity_passed=True,
            bit_exact=(atol == 0.0 and rtol == 0.0),
            contended=False,
            split=trace_split,
            min_speedup=min_speedup,
            hardware_id=chip_prof.chip_id,
            source_path=str(baseline_path),
            function_name=function_name,
            repair_trajectory=[
                {"turn": best_winner["turn"], "repaired_from_turn1": best_winner["turn"] > 1}
            ],
            metadata={"model": model, "k": k, "mode": mode, "llm_calls": llm_calls,
                      "ragged_tails_tested": best_winner["ragged_tails_tested"]},
        )

    return {
        "ok": best_winner is not None,
        "interrupted": interrupted,
        "function": function_name,
        "model": model,
        "mode": mode,
        "k": k,
        "turns_executed": len(all_turns_log),
        "llm_calls": llm_calls,
        "min_speedup": min_speedup,
        "best_winner": best_winner,
        "ir_vault": vault_receipt,
        "turns": all_turns_log,
    }
