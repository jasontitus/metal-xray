"""Controlled owned-engine HTTP comparisons, separate from instrumented replay.

Client-observed text chunks are not automatically individual tokens. Build receipts
prove absence of known capture hooks, not absence of arbitrary instrumentation.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
import warnings

from . import engine_adapter as adapter
from .capture import _integer, _json, _object, _save, _sha, _text
from .measurement import paired_uncertainty


_HIGHER_IS_BETTER_METRICS = ("tokens_per_second", "prefill_tok_per_sec", "decode_tok_per_sec")
_LOWER_IS_BETTER_METRICS = ("ttft_ms", "latency_ms")
_SUPPORTED_METRICS = _HIGHER_IS_BETTER_METRICS + _LOWER_IS_BETTER_METRICS
_SECONDARY_METRICS = ("prefill_tok_per_sec", "decode_tok_per_sec", "ttft_ms", "latency_ms", "tokens_per_second")
_LADDER_VOCAB = (
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
    "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
)

def host_state():
    """Read public macOS thermal/power state without dispatching GPU work."""
    if sys.platform != "darwin":
        return {"thermal": "unavailable", "low_power": None}
    ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    pointer = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
    integer = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
    boolean = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
    info = pointer(objc.objc_getClass(b"NSProcessInfo"), objc.sel_registerName(b"processInfo"))
    thermal = integer(info, objc.sel_registerName(b"thermalState"))
    return {"thermal": {0: "nominal", 1: "fair", 2: "serious", 3: "critical"}.get(thermal, "unknown"),
            "low_power": bool(boolean(info, objc.sel_registerName(b"isLowPowerModeEnabled")))}


def stream_completion(endpoint, request, timeout):
    """Bounded SSE with one absolute deadline, mandatory terminal usage and DONE."""
    request = dict(request, stream=True, stream_options={"include_usage": True})
    start = time.monotonic()
    chunks, text, reasoning = [], [], []
    usage, finish, done = None, None, False
    received, event = 0, []
    with adapter.http_transport(endpoint, timeout) as connection:
        connection.request("POST", (endpoint.path.rstrip("/") or "/v1") + "/chat/completions",
                           body=json.dumps(request, allow_nan=False).encode(),
                           headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
        response = connection.getresponse()
        if response.status != 200:
            raise adapter._HTTPStatusError(response.status, response.read(adapter.MAX_RESPONSE_BYTES + 1))
        if response.getheader("Content-Type", "").split(";")[0].strip() != "text/event-stream":
            raise ValueError("streaming endpoint did not return SSE")
        while True:
            line = response.readline(adapter.MAX_RESPONSE_BYTES + 1)
            received += len(line)
            if received > adapter.MAX_RESPONSE_BYTES:
                raise ValueError("stream exceeds response byte budget")
            if not line:
                break
            line = line.rstrip(b"\r\n")
            if line:
                if line.startswith(b"data:"):
                    event.append(line[5:].lstrip(b" "))
                continue
            if not event:
                continue
            raw = b"\n".join(event)
            event = []
            if raw == b"[DONE]":
                done = True
                break
            row = _object(json.loads(raw), "SSE event")
            if row.get("model", request["model"]) != request["model"]:
                raise ValueError("stream model changed")
            if "error" in row:
                raise ValueError("engine returned a streaming error")
            choices = row.get("choices", [])
            if not isinstance(choices, list) or len(choices) > 1:
                raise ValueError("stream must contain one choice")
            if choices:
                if usage is not None:
                    raise ValueError("choice received after terminal stream usage")
                choice = _object(choices[0], "stream choice")
                if type(choice.get("index", 0)) is not int or choice.get("index", 0) != 0:
                    raise ValueError("unexpected stream choice index")
                delta = _object(choice.get("delta", {}), "stream delta")
                if delta.get("tool_calls") or delta.get("function_call"):
                    raise ValueError("served text benchmark does not accept tool-call work")
                emitted = False
                for key, parts in (("content", text), ("reasoning_content", reasoning)):
                    value = delta.get(key)
                    if value is not None:
                        if not isinstance(value, str):
                            raise ValueError("nontext stream delta")
                        if value:
                            if finish is not None:
                                raise ValueError("text received after terminal choice")
                            parts.append(value)
                            emitted = True
                if emitted:
                    chunks.append((time.monotonic() - start) * 1000)
                if choice.get("finish_reason") is not None:
                    if finish is not None:
                        raise ValueError("duplicate terminal stream choice")
                    finish = choice["finish_reason"]
            if row.get("usage") is not None:
                if usage is not None or finish is None:
                    raise ValueError("stream usage must occur once at or after the terminal choice")
                usage = _object(row["usage"], "stream usage")
    elapsed = (time.monotonic() - start) * 1000
    if not done or not chunks:
        raise ValueError("incomplete or empty text stream")
    terminal = {"model": request["model"], "usage": usage,
                "choices": [{"finish_reason": finish, "message": {"role": "assistant"}}]}
    usage = adapter._completion(terminal, request["model"])
    cached = _object(usage.get("prompt_tokens_details"), "stream prompt details").get("cached_tokens")
    _integer(cached, "stream cached tokens", 0, usage["prompt_tokens"])
    output = {"content": "".join(text), "reasoning_content": "".join(reasoning)}
    digest = hashlib.sha256(json.dumps(output, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return {"latency_ms": elapsed, "ttft_ms": chunks[0], "text_chunk_times_ms": chunks,
            "chunk_interarrival_ms": [b - a for a, b in zip(chunks, chunks[1:])],
            "inter_token_latency_ms": None,
            "itl_unavailable_reason": "SSE text chunks have no verified one-token correspondence",
            "tokens_per_second": usage["completion_tokens"] * 1000 / elapsed,
            "usage": usage, "finish_reason": finish, "output_sha256": digest, **output}


def _rss(process):
    result = subprocess.run(["ps", "-axo", "pgid=,rss="],
                            capture_output=True, text=True, timeout=2, check=True)
    kib = 0
    for line in result.stdout.splitlines():
        group, resident = map(int, line.split())
        if group == process.pid:
            kib += _integer(resident, "resident KiB", 0)
    return _integer(kib, "owned process-group resident KiB", 1) * 1024


def _check_artifacts(prepared):
    _, command, _, digest, _, frozen = prepared
    if _sha(command[0]) != digest:
        raise ValueError("served executable changed")
    for original, resolved, expected in frozen:
        if original.resolve(strict=True) != resolved or _sha(resolved) != expected:
            raise ValueError("served dependency changed")


def _suitable(state):
    """Fair is the normal sustained-load state; serious/critical or low-power are not."""
    return state.get("thermal") in ("nominal", "fair") and state.get("low_power") is False


def _wait_nominal(timeout=90):
    """Cool down before a served sample; a persistent unsuitable state is inconclusive."""
    if sys.platform != "darwin":
        raise ValueError("served thermal or power state is unavailable or unsuitable")
    started = time.monotonic()
    while True:
        state = host_state()
        if _suitable(state):
            return
        if time.monotonic() - started >= timeout:
            raise ValueError("served thermal or power state is unavailable or unsuitable")
        time.sleep(2)


def _start_server(prepared, output):
    manifest, command, cwd, _, endpoint, _ = prepared
    adapter._port_free(endpoint)
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    environment = dict(manifest["launch"].get("env", {}))
    _clean_environment(environment)
    _check_artifacts(prepared)
    return adapter.owned_process(command, cwd, environment, output), endpoint


def _cold_prime_request(request):
    """Same roles, shape and decode work, but a prompt that diverges at its first content.

    A cold case must not be primed with its own prompt: a prefix-caching engine
    would then serve the measured request from cache. Only the chat-template
    prefix before the first message content remains shared.
    """
    messages = list(request["messages"])
    first = messages[0]
    if not isinstance(first, dict):
        raise ValueError("served case messages must be objects")
    content = first.get("content")

    def marker(text):
        return ("(" if text.startswith("[") else "[") + "untimed prime] "

    if isinstance(content, str):
        content = marker(content) + content
    elif isinstance(content, list) and content:
        text = next((part.get("text") for part in content if isinstance(part, dict)
                     and part.get("type") == "text" and isinstance(part.get("text"), str)), "")
        content = [{"type": "text", "text": marker(text).rstrip()}, *content]
    else:
        # No text to perturb: prime the exact request, as before this policy existed.
        return request
    messages[0] = dict(first, content=content)
    return dict(request, messages=messages)


def _prime_server(prepared, process, case, output):
    """Warm prefill+decode kernels and allocators with two untimed requests.

    Warm cases, and any case on an engine whose prefix cache is disabled, prime their
    exact request, so prefill warms the measured sequence length. Only a cold case on a
    prefix-caching engine primes a distinct (slightly longer) prompt, since its own
    prompt would be served from cache.
    """
    manifest, _, _, _, endpoint, _ = prepared
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    request = _case_request(manifest, case)
    if case.get("cache_policy") != "warm" and not _cache_disabled(manifest["launch"].get("argv") or []):
        request = _cold_prime_request(request)
    timeout = manifest.get("timeouts", {}).get("request", 60)
    prime_tokens = min(request.get("max_tokens", 2), 2) if isinstance(request.get("max_tokens", 2), int) else 1
    prime_req = dict(request, max_tokens=max(1, prime_tokens))
    prime = None
    for _ in range(2):
        prime = adapter._http(endpoint, "POST", "/chat/completions", prime_req, timeout)
        adapter._completion(prime, manifest["model"])
    _save(output / "prime.json", prime)


def _phase_throughputs(responses, concurrency):
    """Compute honest prefill and decode token rates from observed SSE timings."""
    uncached_per_req = [
        r["usage"]["prompt_tokens"] - r["usage"]["prompt_tokens_details"]["cached_tokens"]
        for r in responses
    ]
    if concurrency == 1:
        r = responses[0]
        uncached = uncached_per_req[0]
        ct = r["usage"]["completion_tokens"]
        chunks = r.get("text_chunk_times_ms") or []
        ttft_ms = r["ttft_ms"]
        prefill_tok_per_sec = (
            uncached / (ttft_ms / 1000.0) if (uncached > 0 and ttft_ms > 0) else None
        )
        decode_ms = r["latency_ms"] - ttft_ms
        decode_tok_per_sec = (
            (ct - 1) / (decode_ms / 1000.0)
            if (ct > 1 and len(chunks) >= 2 and decode_ms > 0)
            else None
        )
        return prefill_tok_per_sec, decode_tok_per_sec
    max_ttft_ms = max(r["ttft_ms"] for r in responses)
    prefill_tok_per_sec = (
        sum(uncached_per_req) / (max_ttft_ms / 1000.0)
        if (all(u > 0 for u in uncached_per_req) and max_ttft_ms > 0)
        else None
    )
    return prefill_tok_per_sec, None

def _request_sample(prepared, process, case, output):
    manifest, command, cwd, _, endpoint, _ = prepared
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    request = _case_request(manifest, case)
    timeout = manifest.get("timeouts", {}).get("request", 60)
    _save(output / "request.json", request)
    if not adapter._owned_listener(endpoint, process):
        raise ValueError("served endpoint ownership changed")
    before = host_state()
    start = time.monotonic()
    if case["concurrency"] == 1:
        responses = [stream_completion(endpoint, request, timeout)]
    else:
        with ThreadPoolExecutor(max_workers=case["concurrency"]) as pool:
            futures = [pool.submit(stream_completion, endpoint, request, timeout)
                       for _ in range(case["concurrency"])]
            responses = [future.result() for future in futures]
    elapsed = time.monotonic() - start
    after = host_state()
    rss = _rss(process)
    if not adapter._owned_listener(endpoint, process):
        raise ValueError("served endpoint ownership changed")
    for response in responses:
        usage = response["usage"]
        if usage["completion_tokens"] != case["completion_tokens"]:
            raise ValueError("served comparison did not perform declared fixed token work")
        if usage["prompt_tokens_details"]["cached_tokens"] != case["cached_tokens"]:
            raise ValueError("served cache state differs from declared case")
    prefill_tok_per_sec, decode_tok_per_sec = _phase_throughputs(responses, case["concurrency"])
    result = {"responses": responses, "host_before": before, "host_after": after,
              "rss_after_bytes": rss, "batch_latency_ms": elapsed * 1000,
              "tokens_per_second": sum(r["usage"]["completion_tokens"] for r in responses) / elapsed,
              "prefill_tok_per_sec": prefill_tok_per_sec,
              "decode_tok_per_sec": decode_tok_per_sec,
              "ttft_ms": statistics.mean(r["ttft_ms"] for r in responses),
              "latency_ms": statistics.mean(r["latency_ms"] for r in responses)}
    _save(output / "sample.json", result)
    return result


def _run_sample(prepared, case, output):
    context, endpoint = _start_server(prepared, output)
    with context as process:
        adapter.ready_engine(process, endpoint, prepared[0], output)
        _prime_server(prepared, process, case, output)
        return _request_sample(prepared, process, case, output)


def _sample_with_retry(run, arm, case, location):
    """Retry a single non-work sample once; consistent divergence still fails."""
    try:
        return run(arm, case, location), False, None
    except ValueError as exc:
        if "declared fixed token work" not in str(exc):
            raise
        return (run(arm, case, location.with_name(location.name + "-retry")), True,
                str(exc)[:4096])


def _robust_cv(values):
    median = statistics.median(values)
    return 1.4826 * statistics.median(abs(value - median) for value in values) / median


def _cache_disabled(argv):
    def value(flag):
        for index, argument in enumerate(argv):
            if argument == flag and index + 1 < len(argv):
                return argv[index + 1]
            if argument.startswith(flag + "="):
                return argument.split("=", 1)[1]
        return None

    return value("--prefix-cache-entries") == "0" and value("--prefix-cache-disk") == "0"


def _inspect_phase(rows, rounds, metric, controls=False):
    ratios, values = [], [[], []]
    identities = set()
    phase_samples = [[], []]
    for round_index in range(rounds):
        order = (0, 1, 1, 0) if round_index % 2 == 0 else (1, 0, 0, 1)
        pair = [[], []]
        for position, arm in enumerate(order):
            row = rows[4 * round_index + position]
            if (row["round"], row["position"], row["arm"]) != (round_index, position, arm):
                raise ValueError("served samples are not complete ABBA/BAAB rounds")
            sample = row["sample"]
            if any(not _suitable(sample[key])
                   for key in ("host_before", "host_after")):
                raise ValueError("served thermal or power state is unavailable or unsuitable")
            for response in sample["responses"]:
                usage = response["usage"]
                identities.add((response["output_sha256"], response["finish_reason"], usage["prompt_tokens"],
                                usage["completion_tokens"], usage["prompt_tokens_details"]["cached_tokens"]))
            value = sample.get(metric)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("invalid served timing sample")
            pair[arm].append(value)
            values[arm].append(value)
            phase_samples[arm].append(sample)
        a, b = (statistics.mean(p) for p in pair)
        ratios.append(b / a if metric in _HIGHER_IS_BETTER_METRICS else a / b)
    if len(identities) != 1:
        raise ValueError("served outputs or actual work differ across comparison arms")
    cvs = [statistics.pstdev(v) / statistics.mean(v) for v in values]
    robust_cvs = [_robust_cv(v) for v in values]
    if max(robust_cvs if controls else cvs) > (0.10 if controls else 0.12):
        raise ValueError("served variability exceeds noise gate")
    interval = paired_uncertainty(ratios)
    robust_interval = paired_uncertainty(ratios, robust=True)
    if controls and (robust_interval["lower"] < 0.98 or robust_interval["upper"] > 1.02):
        raise ValueError("served A/A interval is outside [0.98,1.02]")
    secondary_metrics = {}
    for sec_metric in _SECONDARY_METRICS:
        sec_values = [[], []]
        valid = True
        for arm in (0, 1):
            for sample in phase_samples[arm]:
                sec_value = sample.get(sec_metric)
                if type(sec_value) not in (int, float) or not math.isfinite(sec_value) or sec_value <= 0:
                    valid = False
                    break
                sec_values[arm].append(sec_value)
            if not valid:
                break
        if valid and sec_values[0] and sec_values[1]:
            medians = [statistics.median(v) for v in sec_values]
            b_med, c_med = medians[0], medians[1]
            if (type(b_med) in (int, float) and type(c_med) in (int, float)
                    and math.isfinite(b_med) and math.isfinite(c_med)
                    and b_med > 0 and c_med > 0):
                speedup = c_med / b_med if sec_metric in _HIGHER_IS_BETTER_METRICS else b_med / c_med
            else:
                speedup = None
            secondary_metrics[sec_metric] = {
                "median": medians,
                "min": [min(v) for v in sec_values],
                "speedup": speedup,
            }
    return {"uncertainty": interval, "robust_uncertainty": robust_interval,
            "noise_cv": cvs, "robust_cv": robust_cvs, "paired_ratios": ratios,
            "median": [statistics.median(v) for v in values],
            "min": [min(v) for v in values],
            "max": [max(v) for v in values],
            "secondary_metrics": secondary_metrics,
            "work_identity": list(next(iter(identities)))}

def _warmup_policy(manifest):
    if not manifest.get("warmup", True):
        return None
    return dict(manifest.get("warmup_request", {
        **manifest["request"],
        "messages": [{"role": "user", "content": "Warmup only. Reply with one word."}],
    }), max_tokens=1, stream=False)


def _aggregate_uncertainty(cases):
    # Simultaneous case bounds avoid assuming independent workloads or host noise.
    # Bonferroni controls multiplicity; bootstrap coverage remains approximate.
    lower, upper, estimates = [], [], []
    tail = 0.025 / len(cases)
    for case in cases:
        ratios = case["summaries"]["comparison"]["paired_ratios"]
        logs = [math.log(value) for value in ratios]
        rng = random.Random(0)
        count = len(logs)
        samples = sorted(sum(logs[rng.randrange(count)] for _ in range(count)) / count
                         for _ in range(4096))
        lower.append(samples[int(4096 * tail)])
        upper.append(samples[min(4095, math.ceil(4096 * (1 - tail)) - 1)])
        estimates.append(statistics.mean(logs))
    return {"lower": math.exp(statistics.mean(lower)), "upper": math.exp(statistics.mean(upper)),
            "estimate": math.exp(statistics.mean(estimates)), "confidence": 0.95,
            "method": "bonferroni_casewise_paired_round_log_bootstrap",
            "cases": len(cases)}


def _clean_environment(environment):
    for key in environment:
        if (key.startswith(("METAL_XRAY_", "MTL_CAPTURE"))
                or key in {"DYLD_INSERT_LIBRARIES", "LD_PRELOAD", "METAL_CAPTURE_ENABLED"}):
            raise ValueError("served environment must not enable instrumentation")


def _case_request(manifest, case):
    # Arm-specific capture requests must never add hidden measured work.
    return dict(case["request"], model=manifest["model"], stream=False, temperature=0)


def _bind_receipt(item, receipt):
    manifest, command, cwd, digest, _, frozen = item
    if manifest.get("capture") or receipt.get("instrumentation") != "none":
        raise ValueError("served acceptance requires builds without capture instrumentation")
    if _object(receipt.get("runtime_closure"), "runtime dependency closure").get("verified") is not True:
        raise ValueError("served acceptance requires verified runtime dependency resolution")
    invocation = _object(receipt.get("invocation"), "build invocation")
    environment = manifest["launch"].get("env", {})
    _clean_environment(environment)
    argv = invocation.get("argv")
    if (not isinstance(argv, list) or not argv or len(argv) != len(command)
            or argv[1:] != list(command)[1:]
            or Path(_text(argv[0], "served executable")).resolve(strict=True)
            != Path(command[0]).resolve(strict=True)
            or Path(_text(invocation.get("cwd"), "build invocation cwd")).resolve(strict=True) != cwd
            or invocation.get("environment") != environment):
        raise ValueError("served invocation differs from its verified build receipt")
    executable = _object(_object(receipt.get("artifacts"), "build artifacts").get("executable"),
                         "build executable")
    if (Path(_text(executable.get("path"), "build executable path")).resolve(strict=True)
            != Path(command[0]).resolve(strict=True) or executable.get("sha256") != digest):
        raise ValueError("served command does not match its verified build receipt")
    for artifact in [*receipt["artifacts"].values(),
                     *_object(receipt.get("runtime_libraries"), "runtime libraries").values()]:
        artifact_path = Path(artifact["path"])
        frozen.append((artifact_path, artifact_path.resolve(strict=True), artifact["sha256"]))
    model = _object(receipt.get("model"), "receipt model")
    model_path = Path(_text(model.get("path"), "receipt model path")).resolve(strict=True)
    if model.get("id") != manifest["model"]:
        raise ValueError("served model id differs from its build receipt")
    model_args = [argument.split("=", 1)[1] for argument in command if argument.startswith("--model=")]
    model_args.extend(command[index + 1] for index, argument in enumerate(command[:-1]) if argument == "--model")
    if len(model_args) != 1 or (cwd / model_args[0]).resolve(strict=True) != model_path:
        raise ValueError("served invocation must bind exactly one --model to the verified model")
    if model_path.is_dir():
        records = _object(model.get("files"), "complete model files")
        if not records:
            raise ValueError("empty model identity")
        files = {(model_path / relative).resolve(strict=True): record["sha256"]
                 for relative, record in records.items()}
        identity = records
    else:
        record = _object(model.get("file"), "model file")
        if Path(record["path"]).resolve(strict=True) != model_path:
            raise ValueError("model file identity points elsewhere")
        files = {model_path: record["sha256"]}
        identity = {key: record[key] for key in ("sha256", "bytes")}
    return files, identity


def _load(path):
    path = Path(path).resolve(strict=True)
    value = _object(_json(path), "served experiment")
    if set(value) - {"version", "baseline", "candidate", "rounds", "screen_rounds", "confirm_rounds",
                     "metric", "cases", "model_artifacts", "max_memory_ratio", "server_policy",
                     "sample_cooldown_seconds"}:
        raise ValueError("unknown served experiment field")
    if type(value.get("version")) is not int or value["version"] != 1:
        raise ValueError("unsupported served experiment version")
    rounds = _integer(value.get("rounds", 5), "served rounds", 5, 20)
    for key in ("screen_rounds", "confirm_rounds"):
        if key in value:
            _integer(value[key], "served " + key, 5, 20)
    if value.get("server_policy", "sample") not in ("sample", "arm"):
        raise ValueError("unsupported served server policy")
    metric = value.get("metric", "tokens_per_second")
    if metric not in _SUPPORTED_METRICS:
        raise ValueError("unsupported served objective")
    limit = value.get("max_memory_ratio", 1.05)
    if type(limit) not in (int, float) or not math.isfinite(limit) or not 1 <= limit <= 2:
        raise ValueError("invalid served memory nonregression limit")
    cooldown = value.get("sample_cooldown_seconds", 0.0)
    if type(cooldown) not in (int, float) or not math.isfinite(cooldown) or not 0 <= cooldown <= 30:
        raise ValueError("invalid served sample cooldown")
    from .engine_build import verify_build_receipt
    prepared, receipts, models = [], [], []
    verified_receipts = {}
    for name in ("baseline", "candidate"):
        spec = _object(value.get(name), name)
        item = adapter._manifest(path.parent / _text(spec.get("manifest"), name + " manifest"))
        receipt_path = (path.parent / _text(spec.get("build_receipt"), name + " build receipt")).resolve(strict=True)
        if receipt_path not in verified_receipts:
            receipt_digest = _sha(receipt_path)
            receipt = verify_build_receipt(receipt_path)
            if _sha(receipt_path) != receipt_digest:
                raise ValueError("served build receipt changed during verification")
            verified_receipts[receipt_path] = receipt
            receipts.append({"path": str(receipt_path), "sha256": receipt_digest, "receipt": receipt})
        receipt = verified_receipts[receipt_path]
        models.append(_bind_receipt(item, receipt))
        prepared.append(item)
    if prepared[0][0]["model"] != prepared[1][0]["model"]:
        raise ValueError("served arms must name the same model")
    if models[0][1] != models[1][1]:
        raise ValueError("served arms must use identical complete model identities")
    if _warmup_policy(prepared[0][0]) != _warmup_policy(prepared[1][0]):
        raise ValueError("served arms must use identical effective warmup policies")
    artifacts = value.get("model_artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError("served comparison requires shared model artifact identities")
    frozen = []
    for ref in artifacts:
        ref = _object(ref, "model artifact")
        original = path.parent / _text(ref.get("path"), "model artifact path")
        resolved = original.resolve(strict=True)
        # Full contents were already hashed by receipt verification. Bind these
        # references to that verified inventory, rather than rereading all weights.
        frozen.append((original, resolved, _text(ref.get("sha256"), "model artifact digest")))
    if {resolved: digest for _, resolved, digest in frozen} != {**models[0][0], **models[1][0]}:
        raise ValueError("declared model artifacts must cover exactly both receipt-backed models")
    cases = value.get("cases")
    if not isinstance(cases, list) or not 1 <= len(cases) <= 32:
        raise ValueError("served comparison requires 1..32 cases")
    ids = set()
    for case in cases:
        case = _object(case, "served case")
        ident = _text(case.get("id"), "case id")
        if ident in ids or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in ident):
            raise ValueError("case ids must be unique safe filenames")
        ids.add(ident)
        request = _object(case.get("request"), "case request")
        if request.get("temperature", 0) != 0 or any(k in request for k in ("model", "stream", "n", "metal_xray_request_id")):
            raise ValueError("served text cases require deterministic single-completion requests")
        if not isinstance(request.get("messages"), list) or not request["messages"]:
            raise ValueError("served case needs explicit messages")
        _integer(case.get("completion_tokens"), "fixed completion tokens", 1, 4096)
        if request.get("max_tokens") != case["completion_tokens"]:
            raise ValueError("max_tokens must equal fixed completion work")
        _integer(case.get("concurrency", 1), "concurrency", 1, 16)
        case.setdefault("concurrency", 1)
        _integer(case.get("cached_tokens"), "expected cached tokens", 0)
        if case.get("cache_policy") not in ("cold", "warm"):
            raise ValueError("explicit cold or warm cache policy required")
        if (case["cache_policy"] == "cold") != (case["cached_tokens"] == 0):
            raise ValueError("cache policy and expected cached tokens disagree")
        if metric == "decode_tok_per_sec" and (case["completion_tokens"] < 2 or case["concurrency"] != 1):
            raise ValueError("decode_tok_per_sec requires completion_tokens >= 2 and concurrency == 1")
        if metric == "prefill_tok_per_sec" and case["concurrency"] != 1:
            raise ValueError("prefill_tok_per_sec requires concurrency == 1")
    if value.get("server_policy", "sample") == "arm":
        if any(case.get("cache_policy") != "cold" for case in cases):
            raise ValueError("arm server policy requires cold-cache cases")
        for item in prepared:
            if not _cache_disabled(item[0]["launch"]["argv"]):
                raise ValueError("arm server policy requires disabled engine prefix cache")
    return value, prepared, receipts, frozen, rounds


def run_served_experiment(manifest_path, output):
    """Screen one frozen candidate, then independently confirm every case once."""
    manifest, prepared, receipts, frozen, rounds = _load(manifest_path)
    # Receipt filenames and build metadata are not independent runtime arms.
    control_only = (len({receipt["sha256"] for receipt in receipts}) == 1 or
                    (len(receipts) == 2 and all(
                        receipts[0]["receipt"][key] == receipts[1]["receipt"][key]
                        for key in ("invocation", "artifacts", "runtime_libraries"))))
    output = Path(output).absolute()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    _save(output / "manifest.json", manifest)
    metric = manifest.get("metric", "tokens_per_second")
    report = {"ok": False, "accepted_optimization": False, "verdict": "EVIDENCE_FAILED",
              "metric": metric,
              "evidence_kind": "owned_uninstrumented_http", "builds": receipts, "stages": {},
              "comparison_kind": "same-build-control" if control_only else "candidate",
              "limitations": ["TTFT is first client-observed text, including transport buffering.",
                              "Text chunk intervals are not individual token latencies.",
                              "RSS sums the owned process group after each batch; shared pages may be counted twice and GPU peaks are not measured.",
                              "Receipt model trees are verified; undeclared engine-side model substitution is outside this audit.",
                              "A/A controls and thermal state constrain noise, not exclusive host ownership."]}
    policy = manifest.get("server_policy", "sample")
    servers = {}

    def run_sample(arm, case, location):
        if policy != "arm":
            return _run_sample(prepared[arm], case, location)
        server_dir = output / "servers" / ("arm-%d" % arm)
        if arm not in servers:
            context, endpoint = _start_server(prepared[arm], server_dir)
            process = context.__enter__()
            try:
                adapter.ready_engine(process, endpoint, prepared[arm][0], server_dir)
                _prime_server(prepared[arm], process, case, server_dir / case["id"])
            except BaseException:
                context.__exit__(*sys.exc_info())
                raise
            servers[arm] = (context, process, case["id"])
        else:
            prime_arm(arm, case)
        return _request_sample(prepared[arm], servers[arm][1], case, location)

    def prime_arm(arm, case):
        if servers[arm][2] != case["id"]:
            server_dir = output / "servers" / ("arm-%d" % arm)
            _prime_server(prepared[arm], servers[arm][1], case, server_dir / case["id"])
            servers[arm] = (servers[arm][0], servers[arm][1], case["id"])
    try:
        if policy == "arm":
            _wait_nominal()
            for arm in (0, 1):
                server_dir = output / "servers" / ("arm-%d" % arm)
                context, endpoint = _start_server(prepared[arm], server_dir)
                process = context.__enter__()
                try:
                    adapter.ready_engine(process, endpoint, prepared[arm][0], server_dir)
                except BaseException:
                    context.__exit__(*sys.exc_info())
                    raise
                servers[arm] = (context, process, None)
        for stage in ("screen", "confirm"):
            cases = []
            report["stages"][stage] = cases
            stage_rounds = manifest.get(stage + "_rounds", rounds)
            for case in manifest["cases"]:
                case_report = {"id": case["id"], "phases": {}, "eligible": False}
                cases.append(case_report)
                infos = {}
                if policy == "arm":
                    # Prime both resident servers before any timed sample of this
                    # case, rather than the candidate only at its first comparison.
                    for arm in (0, 1):
                        prime_arm(arm, case)
                cooldown = float(manifest.get("sample_cooldown_seconds", 0.0))
                for phase in ("before", "comparison", "after"):
                    rows = []
                    case_report["phases"][phase] = rows
                    for round_index in range(stage_rounds):
                        order = (0, 1, 1, 0) if round_index % 2 == 0 else (1, 0, 0, 1)
                        for position, arm in enumerate(order):
                            actual_arm = arm if phase == "comparison" else 0
                            location = output / stage / case["id"] / phase / f"{round_index}-{position}"
                            _wait_nominal()
                            sample, retried, retry_error = _sample_with_retry(
                                run_sample, actual_arm, case, location)
                            row = {"round": round_index, "position": position, "arm": arm, "sample": sample}
                            if retried:
                                row["retried"] = True
                                row["retry_error"] = retry_error
                            rows.append(row)
                            if cooldown > 0:
                                time.sleep(cooldown)
                    infos[phase] = _inspect_phase(rows, stage_rounds, metric, controls=phase != "comparison")
                    _save(output / "result.json", report)
                if any(info["work_identity"] != infos["before"]["work_identity"] for info in infos.values()):
                    raise ValueError("actual work changed across served controls")
                drift = statistics.mean(infos["before"]["median"]) / statistics.mean(infos["after"]["median"])
                if not 0.95 <= drift <= 1.05:
                    raise ValueError("served temporal drift exceeds five percent")
                rows = case_report["phases"]["comparison"]
                memory = [max(row["sample"]["rss_after_bytes"] for row in rows if row["arm"] == arm) for arm in (0, 1)]
                if memory[1] / memory[0] > manifest.get("max_memory_ratio", 1.05):
                    # A completed measurement that speaks against the candidate, not a failed one.
                    case_report.update(memory_ratio=memory[1] / memory[0])
                    report.update(ok=True, verdict="NO_VERIFIED_GAIN", reason="served resident memory regression")
                    break
                interval = infos["comparison"]["uncertainty"]
                floor = max(1.0, *(infos[p]["uncertainty"]["upper"] for p in ("before", "after")),
                            *(1 / infos[p]["uncertainty"]["lower"] for p in ("before", "after")))
                case_report.update(eligible=True, summaries=infos, uncertainty=interval,
                                   memory_ratio=memory[1] / memory[0], verified_gain=interval["lower"] > floor)
            if "reason" in report:
                break
            aggregate = _aggregate_uncertainty(cases)
            report.setdefault("aggregate_uncertainty", {})[stage] = aggregate
            eligible = (not control_only and all(c["uncertainty"]["lower"] >= 0.98 for c in cases)
                        and aggregate["lower"] > 1 and any(c["verified_gain"] for c in cases))
            if not eligible:
                report.update(ok=True, verdict="NO_VERIFIED_GAIN")
                break
            if stage == "confirm":
                report.update(ok=True, accepted_optimization=True, verdict="SERVED_VERIFIED_FASTER")
        for original, resolved, _ in frozen:
            if original.resolve(strict=True) != resolved:
                raise ValueError("model artifact path changed during served comparison")
        for receipt in receipts:
            if _sha(receipt["path"]) != receipt["sha256"]:
                raise ValueError("served build receipt changed")
            from .engine_build import verify_build_receipt
            verify_build_receipt(receipt["path"])
    except (OSError, ValueError, TimeoutError, http.client.HTTPException, subprocess.SubprocessError) as exc:
        report.update(ok=False, accepted_optimization=False, verdict="EVIDENCE_FAILED", error=str(exc))
    except KeyboardInterrupt:
        report.update(ok=False, accepted_optimization=False, verdict="INTERRUPTED")
        _save(output / "result.json", report)
        raise
    finally:
        for context, _, _ in servers.values():
            try:
                context.__exit__(None, None, None)
            except Exception as exc:
                try:
                    warnings.warn("served server cleanup failed: " + str(exc), RuntimeWarning)
                except Exception:
                    pass
    _save(output / "result.json", report)
    return report


def context_ladder_cases(*, rungs=(512, 2048, 4096), decode_tokens=128,
                         prefill_completion_tokens=4, cache_policy="cold",
                         cached_tokens=0, concurrency=1) -> list[dict]:
    """Build deterministic served-benchmark cases spanning approximate prompt-token rungs.

    Rung sizes are approximate prompt token targets (one space-delimited ASCII word
    per target token) rather than tokenizer-exact counts, paired with one dedicated
    decode case. Output conforms strictly to _load()'s served-experiment case schema.
    """
    if isinstance(rungs, (str, bytes)) or not hasattr(rungs, "__iter__"):
        raise ValueError("rungs must be a non-empty sequence of positive integers")
    rung_list = list(rungs)
    if not rung_list or len(rung_list) > 31:
        raise ValueError("rungs must contain 1..31 prompt targets")
    seen_rungs = set()
    for rung in rung_list:
        if type(rung) is not int or rung < 1:
            raise ValueError("each rung must be a positive integer")
        if rung in seen_rungs:
            raise ValueError("rungs must be unique")
        seen_rungs.add(rung)
    _integer(decode_tokens, "decode tokens", 1, 4096)
    _integer(prefill_completion_tokens, "prefill completion tokens", 1, 4096)
    _integer(concurrency, "concurrency", 1, 16)
    _integer(cached_tokens, "expected cached tokens", 0)
    if cache_policy not in ("cold", "warm"):
        raise ValueError("explicit cold or warm cache policy required")
    if (cache_policy == "cold") != (cached_tokens == 0):
        raise ValueError("cache policy and expected cached tokens disagree")
    cases = []
    vocab_len = len(_LADDER_VOCAB)
    for rung in rung_list:
        body = " ".join(_LADDER_VOCAB[index % vocab_len] for index in range(rung))
        prompt = (
            f"Context ladder prefill probe (approx {rung} tokens). "
            f"Reply briefly after reading: {body}"
        )
        cases.append({
            "id": f"prefill_approx_{rung}",
            "request": {
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": prefill_completion_tokens,
                "temperature": 0,
            },
            "completion_tokens": prefill_completion_tokens,
            "cached_tokens": cached_tokens,
            "cache_policy": cache_policy,
            "concurrency": concurrency,
        })
    cases.append({
        "id": f"decode_{decode_tokens}",
        "request": {
            "messages": [{
                "role": "user",
                "content": (
                    f"Write a continuous numbered list from 1 to {decode_tokens * 2} "
                    "with one short English sentence per item."
                ),
            }],
            "max_tokens": decode_tokens,
            "temperature": 0,
        },
        "completion_tokens": decode_tokens,
        "cached_tokens": cached_tokens,
        "cache_policy": cache_policy,
        "concurrency": concurrency,
    })
    return cases


def render_markdown_table(report: dict) -> str:
    """Render a PR-ready Markdown comparison table from a served experiment report."""
    if not isinstance(report, dict):
        raise ValueError("served report must be an object")
    lines = [
        "| Case | Stage | Runs/arm | Baseline Median (min) | Candidate Median (min) | Speedup | 95% CI | Verdict |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    stages = report.get("stages")
    if not isinstance(stages, dict):
        stages = {}
    ordered_stages = [name for name in ("screen", "confirm") if name in stages]
    ordered_stages.extend(name for name in stages if name not in ordered_stages)
    overall_verdict = str(report.get("verdict", "UNKNOWN"))
    control_only = report.get("comparison_kind") == "same-build-control"

    def is_finite_num(value):
        return type(value) in (int, float) and math.isfinite(value)

    def fmt_pair(comp, arm):
        if not isinstance(comp, dict):
            return "n/a"
        medians = comp.get("median")
        if not isinstance(medians, (list, tuple)) or len(medians) <= arm or not is_finite_num(medians[arm]):
            return "n/a"
        mins = comp.get("min")
        if isinstance(mins, (list, tuple)) and len(mins) > arm and is_finite_num(mins[arm]):
            return f"{medians[arm]:.2f} ({mins[arm]:.2f})"
        return f"{medians[arm]:.2f}"

    for stage in ordered_stages:
        cases = stages.get(stage)
        if not isinstance(cases, list):
            continue
        for case in cases:
            if not isinstance(case, dict):
                continue
            case_id = str(case.get("id", "unknown")).replace("|", "\\|")
            summaries = case.get("summaries") if isinstance(case.get("summaries"), dict) else {}
            comp = summaries.get("comparison") if isinstance(summaries.get("comparison"), dict) else None
            phases = case.get("phases") if isinstance(case.get("phases"), dict) else {}
            comp_rows = phases.get("comparison") if isinstance(phases.get("comparison"), list) else None
            if comp_rows:
                runs_per_arm = str(sum(1 for row in comp_rows if isinstance(row, dict) and row.get("arm") == 0))
            elif comp and isinstance(comp.get("paired_ratios"), list):
                runs_per_arm = str(2 * len(comp["paired_ratios"]))
            else:
                runs_per_arm = "n/a"
            uncertainty = case.get("uncertainty")
            if not isinstance(uncertainty, dict) and isinstance(comp, dict):
                uncertainty = comp.get("uncertainty")
            estimate = uncertainty.get("estimate") if isinstance(uncertainty, dict) else None
            if is_finite_num(estimate):
                speedup = f"{estimate:.3f}x"
            else:
                speedup = "n/a"
            lower = uncertainty.get("lower") if isinstance(uncertainty, dict) else None
            upper = uncertainty.get("upper") if isinstance(uncertainty, dict) else None
            if is_finite_num(lower) and is_finite_num(upper):
                ci = f"[{lower:.3f}x, {upper:.3f}x]"
            else:
                ci = "n/a"
            if not case.get("eligible"):
                row_verdict = overall_verdict
            elif control_only:
                row_verdict = "SAME_BUILD_CONTROL"
            elif case.get("verified_gain"):
                row_verdict = "VERIFIED_GAIN"
            else:
                row_verdict = "NO_VERIFIED_GAIN"
            lines.append(
                f"| {case_id} | {stage} | {runs_per_arm} | {fmt_pair(comp, 0)} | "
                f"{fmt_pair(comp, 1)} | {speedup} | {ci} | {row_verdict} |"
            )
    lines.append("")
    lines.append(f"Overall verdict: `{overall_verdict}`")
    return "\n".join(lines)
