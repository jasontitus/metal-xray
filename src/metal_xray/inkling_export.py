"""Merge an Inkling Metal-Loop adapter (140 MB) onto a local affine 8-bit MLX base checkpoint.

Why a pack export is required instead of `mlx-serve --lora`:
- The Inkling-2-Mini Metal-Loop adapter (`sliderforthewin/inkling-2-mini-metal-loop-r6`)
  trains 48 recurrent message-gate controller matrices (`layers.6..17.*_message_gate.*`)
  and `message_input.query` in addition to core/coda attention LoRA projections, and sets
  `loop_config.num_passes` (`3`, `6`, `9`, or `12`).
- Only shards containing non-weight overrides are rewritten; untouched multi-GB base
  shards remain symlinks to the local `ddalcu/Inkling-2-Mini-MLX-8bit` directory.
"""
from __future__ import annotations

import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
import platform
import shutil
import struct
import tempfile
from typing import Any

CORE = tuple(range(6, 18))
CODA = tuple(range(18, 24))
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
OVERRIDE_SHARD = "model-loop-override.safetensors"

TRAINING_REPO = "thinkingmachines/Inkling-2-Mini"
TRAINING_REVISION = "ed40e7da625f594fc9c4990f5f66be24873c22d7"
PREFIX = "language_model.model."
TARGET = "model.language_model."
GATES = {"attn": "q", "k": "k", "v": "v", "mlp": "mlp"}
CONTROLLERS = {
    "down_weight": "down_proj",
    "forget_weight": "forget_gate_proj",
    "gain_weight": "message_gate_proj",
}
GROUPS = {"attn", "coda_attn", "controllers", "queries"}
RECEIPT = "adapter-export.json"


def _require_export_deps() -> tuple[Any, Any, Any]:
    try:
        import mlx.core as mx  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]
        from safetensors import safe_open  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ValueError(
            "Adapter export requires `mlx`, `numpy`, and `safetensors`. "
            "Install them with: pip install --isolated -e '.[export,proposals]'"
        ) from exc
    return mx, np, safe_open


def _shard(root: Path, name: str) -> Path:
    if not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors"):
        raise ValueError(f"Unsupported shard name: {name!r}")
    return root / name


def _header(path: Path) -> tuple[int, dict[str, Any]]:
    _, _, safe_open = _require_export_deps()
    try:
        with safe_open(path, framework="numpy"):
            pass  # Validate offsets, dtype sizes, contiguity, and complete file length.
        with path.open("rb") as f:
            raw_len = f.read(8)
            if len(raw_len) != 8:
                raise ValueError(f"Truncated safetensors header in {path.name}")
            length = struct.unpack("<Q", raw_len)[0]
            header = json.loads(f.read(length))
    except (ValueError, OSError):
        raise
    except Exception as exc:
        raise ValueError(f"Invalid safetensors file {path.name}: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"Invalid safetensors JSON header in {path.name}")
    return 8 + length, header


class TensorStore:
    """Read only targeted tensors; never decode whole multi-GB shards."""

    def __init__(self, root: Path, index: dict[str, str]):
        self.root = root.resolve(strict=True)
        self.index = index
        self.headers: dict[Path, tuple[int, dict[str, Any]]] = {}

    def __call__(self, key: str) -> Any:
        mx, np, _ = _require_export_deps()
        if key not in self.index:
            raise ValueError(f"Missing required tensor in base index: {key}")
        path = _shard(self.root, self.index[key])
        if path not in self.headers:
            self.headers[path] = _header(path)
        start, header = self.headers[path]
        if key not in header or not isinstance(header[key], dict):
            raise ValueError(f"Missing tensor {key} in physical shard {path.name}")
        spec = header[key]
        types = {
            "BF16": ("<u2", mx.bfloat16),
            "F32": ("<f4", mx.float32),
            "F16": ("<f2", mx.float16),
            "U32": ("<u4", mx.uint32),
        }
        raw_dtype = spec.get("dtype")
        if raw_dtype not in types:
            raise ValueError(f"Unsupported tensor dtype {raw_dtype!r} for {key}")
        dtype, target = types[raw_dtype]
        offsets = spec.get("data_offsets")
        shape = spec.get("shape")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(type(x) is int and x >= 0 for x in offsets)
            or not isinstance(shape, list)
            or not all(type(x) is int and x >= 0 for x in shape)
        ):
            raise ValueError(f"Invalid tensor shape or offsets metadata for {key}")
        lo, hi = offsets
        expected = math.prod(shape) * np.dtype(dtype).itemsize
        if hi - lo != expected:
            raise ValueError(f"Invalid tensor byte count: {key}")
        with path.open("rb") as f:
            f.seek(start + lo)
            data = f.read(expected)
        if len(data) != expected:
            raise ValueError(f"Truncated tensor: {key}")
        value = mx.array(np.frombuffer(data, dtype=dtype).reshape(shape))
        return value.view(target) if raw_dtype == "BF16" else value


def _inventory(meta: dict[str, Any]) -> dict[str, tuple[Any, ...]]:
    if meta.get("base_model") != "inkling-mini" or meta.get("lora_skip_pass0", False) is not False:
        raise ValueError("Requires a shared-pass Inkling Mini adapter")
    if (meta.get("base_repo"), meta.get("base_revision")) != (TRAINING_REPO, TRAINING_REVISION):
        raise ValueError("Unsupported adapter training base metadata")
    groups = meta.get("train_groups")
    if (
        not isinstance(groups, list)
        or not groups
        or any(not isinstance(g, str) for g in groups)
        or len(set(groups)) != len(groups)
        or set(groups) - GROUPS
    ):
        raise ValueError("Unsupported train_groups metadata")
    known = {
        "base_model", "base_repo", "base_revision", "train_groups", "rank", "alpha",
        "coda_rank", "coda_alpha", "lora_skip_pass0", "objective", "data_dir",
        "data_manifest_sha256", "passes", "passes_curriculum", "length_aware_curriculum",
        "optimization_sft_v2", "loopcd_loss_weight", "loopcd_omega", "checkpoint_mode",
        "cache_prelude", "ce_chunk", "grad_accum", "epochs", "total_updates", "lr",
        "final_lr", "warmup", "clip", "seed", "init_adapter", "memory_limit_gib",
        "n_train_examples", "n_val_examples", "step", "trainable_params", "val",
        "val_before", "best_val_nll", "best_val_step",
    }
    if set(meta) - known:
        raise ValueError(f"Unsupported adapter metadata: {sorted(set(meta) - known)}")
    expected: dict[str, tuple[Any, ...]] = {}
    for group, layers in (("attn", CORE), ("coda_attn", CODA)):
        if group not in groups:
            continue
        rank_key, alpha_key = ("coda_rank", "coda_alpha") if group == "coda_attn" else ("rank", "alpha")
        rank, alpha = meta.get(rank_key), meta.get(alpha_key)
        if type(rank) is not int or rank <= 0 or type(alpha) not in (int, float) or not math.isfinite(alpha):
            raise ValueError("Invalid LoRA rank or alpha metadata")
        for i in layers:
            for projection in PROJECTIONS:
                source = f"{PREFIX}layers.{i}.self_attn.{projection}"
                target = f"{TARGET}layers.{i}.self_attn.{projection}"
                expected[source + ".lora_a"] = ("a", target, rank, alpha)
                expected[source + ".lora_b"] = ("b", target, rank, alpha)
    if "controllers" in groups:
        for i in CORE:
            for controller, gate in GATES.items():
                for name, projection in CONTROLLERS.items():
                    expected[f"{PREFIX}layers.{i}.controllers.{controller}.d_{name}"] = (
                        "controller",
                        f"{TARGET}layers.{i}.{gate}_message_gate.{projection}.weight",
                    )
    if "queries" in groups:
        expected[PREFIX + "message_queries"] = ("query", TARGET + "message_input.query")
    return expected


def _finite(mx: Any, value: Any, key: str) -> None:
    if not bool(mx.all(mx.isfinite(value)).item()):
        raise ValueError(f"Non-finite adapter output: {key}")


def fuse_adapter(
    adapter: dict[str, Any],
    meta: dict[str, Any],
    tensor: Any,
    quant: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    mx, _, _ = _require_export_deps()
    expected = _inventory(meta)
    missing, extra = set(expected) - set(adapter), set(adapter) - set(expected)
    if missing or extra:
        raise ValueError(f"Adapter inventory mismatch: missing={sorted(missing)}, unexpected={sorted(extra)}")
    if quant.get("bits") != 8 or quant.get("mode", "affine") != "affine":
        raise ValueError("Requires an affine 8-bit base")
    if set(quant) - {"bits", "group_size", "mode"}:
        raise ValueError("Per-module quantization overrides are not supported")
    group = quant.get("group_size")
    if type(group) is not int or group not in (32, 64, 128):
        raise ValueError("Unsupported quantization group size")
    over: dict[str, Any] = {}
    report: dict[str, dict[str, Any]] = {}
    for source, spec in expected.items():
        kind, key, *params = spec
        value = adapter[source]
        _finite(mx, value, source)
        if kind == "b":
            continue
        if kind in ("controller", "query"):
            base = tensor(key)
            if value.shape != base.shape:
                raise ValueError(f"Shape mismatch for {source}: {value.shape} != {base.shape}")
            if kind == "query" and (value.ndim != 3 or value.shape[:2] != (len(CORE), 4)):
                raise ValueError("Query shape must match core layers and four message streams")
            merged = base.astype(mx.float32) + value.astype(mx.float32) if kind == "controller" else value
            over[key] = merged.astype(base.dtype)
            _finite(mx, over[key], key)
            continue
        rank, alpha = params
        packed, scales, biases = (tensor(key + suffix) for suffix in (".weight", ".scales", ".biases"))
        if (
            packed.ndim != 2
            or packed.dtype != mx.uint32
            or scales.dtype not in (mx.float32, mx.float16, mx.bfloat16)
            or biases.dtype != scales.dtype
            or packed.shape[1] * 4 % group
            or scales.shape != (packed.shape[0], packed.shape[1] * 4 // group)
            or biases.shape != scales.shape
        ):
            raise ValueError(f"Unsupported quantized projection layout: {key}")
        if scales.dtype == mx.float16:
            scales, biases = scales.astype(mx.bfloat16), biases.astype(mx.bfloat16)
        a, b = value, adapter[source.removesuffix(".lora_a") + ".lora_b"]
        if a.shape != (packed.shape[1] * 4, rank) or b.shape != (rank, packed.shape[0]):
            raise ValueError(f"LoRA shape mismatch: {source}")
        base = mx.dequantize(
            packed,
            scales.astype(mx.float32),
            biases.astype(mx.float32),
            group_size=group,
            bits=8,
            dtype=mx.float32,
        )
        reference = base + (alpha / rank) * (a.astype(mx.float32) @ b.astype(mx.float32)).T
        fused = reference.astype(scales.dtype)
        _finite(mx, reference, source)
        _finite(mx, fused, source)
        q, s, bias = mx.quantize(fused, group_size=group, bits=8)
        mx.eval(q, s, bias)
        _finite(mx, s, key + ".scales")
        _finite(mx, bias, key + ".biases")
        reconstructed = mx.dequantize(
            q,
            s.astype(mx.float32),
            bias.astype(mx.float32),
            group_size=group,
            bits=8,
            dtype=mx.float32,
        )
        _finite(mx, reconstructed, key)
        for suffix, output in ((".weight", q), (".scales", s), (".biases", bias)):
            over[key + suffix] = output
        rounded = fused.astype(mx.float32)
        report[key] = {
            "rounding_dtype": str(scales.dtype),
            "max_total_error": float(mx.max(mx.abs(reconstructed - reference)).item()),
            "max_rounding_error": float(mx.max(mx.abs(rounded - reference)).item()),
            "max_requantization_error": float(mx.max(mx.abs(reconstructed - rounded)).item()),
            "rms_total_error": float(mx.sqrt(mx.mean(mx.square(reconstructed - reference))).item()),
        }
    return over, report


def _layout(
    root: Path,
    weight_map: dict[str, str],
    *,
    overrides: set[str] | None = None,
    shard_names: set[str] | None = None,
    affine_stems: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Check physical ownership, including mlx-serve's weight companion rule."""
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("Missing weight map")
    if affine_stems is None:
        affine_stems = {k.removesuffix(".scales") for k in (overrides or ()) if k.endswith(".scales")}
    names = set(weight_map.values()) if shard_names is None else shard_names
    headers = {name: _header(_shard(root, name))[1] for name in sorted(names)}
    owners: dict[str, list[str]] = {}
    for name, header in headers.items():
        for key in header:
            if key != "__metadata__":
                owners.setdefault(key, []).append(name)
    if set(owners) != set(weight_map):
        raise ValueError("Physical tensor inventory differs from index")
    for key, name in weight_map.items():
        if name not in owners[key]:
            raise ValueError(f"Index owner does not contain tensor: {key}")
        if len(owners[key]) != 1:
            stem = key.rsplit(".", 1)[0]
            weight = stem + ".weight"
            if (
                not overrides
                or key not in overrides
                or not key.endswith((".weight", ".scales", ".biases"))
                or weight_map.get(weight) != OVERRIDE_SHARD
            ):
                raise ValueError(f"Ambiguous tensor ownership: {key}")
        stem = key.rsplit(".", 1)[0]
        if stem in affine_stems:
            companions = [stem + suffix for suffix in (".weight", ".scales", ".biases")]
            if any(weight_map.get(c) != name for c in companions):
                raise ValueError(f"Quantization companions must be co-located: {key}")
            for physical in owners[key]:
                if any(c not in headers[physical] for c in companions):
                    raise ValueError(f"Physical quantization companions must be co-located: {key}")
    return headers


def _rewrite_shard(source: Path, destination: Path, excluded: set[str]) -> None:
    """Copy retained byte ranges with bounded memory and rebuild contiguous offsets."""
    start, header = _header(source)
    retained = sorted(
        (k for k in header if k != "__metadata__" and k not in excluded),
        key=lambda k: (header[k]["data_offsets"][0], k),
    )
    new: dict[str, Any] = {}
    offset = 0
    if "__metadata__" in header:
        new["__metadata__"] = header["__metadata__"]
    for key in retained:
        lo, hi = header[key]["data_offsets"]
        new[key] = {**header[key], "data_offsets": [offset, offset + hi - lo]}
        offset += hi - lo
    encoded = json.dumps(new, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    with source.open("rb") as src, destination.open("xb") as dst:
        dst.write(struct.pack("<Q", len(encoded)))
        dst.write(encoded)
        for key in retained:
            lo, hi = header[key]["data_offsets"]
            src.seek(start + lo)
            remaining = hi - lo
            while remaining:
                chunk = src.read(min(8 * 1024 * 1024, remaining))
                if not chunk:
                    raise ValueError(f"Truncated source shard: {source.name}")
                dst.write(chunk)
                remaining -= len(chunk)
    _header(destination)


def _identity(path: Path) -> tuple[int, int, int, int, int]:
    st = path.stat()
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _binding(path: Path) -> tuple[int, int, int, int, int, int, Path]:
    st = path.lstat()
    return (
        st.st_dev,
        st.st_ino,
        st.st_mode,
        st.st_size,
        st.st_mtime_ns,
        st.st_ctime_ns,
        path.resolve(strict=True),
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _digest(path: Path) -> dict[str, Any]:
    before = _identity(path)
    digest = _sha256_file(path)
    if before != _identity(path):
        raise ValueError(f"Input changed while hashing: {path.name}")
    return {"sha256": digest, "size": before[2]}


def _snapshot(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    before = _identity(path)
    data = path.read_bytes()
    if before != _identity(path):
        raise ValueError(f"Metadata changed while reading: {path.name}")
    parsed = json.loads(data)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object in {path.name}")
    return parsed, {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


def _json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _versions() -> dict[str, str]:
    result = {"python": platform.python_version()}
    for name in ("mlx", "numpy", "safetensors", "mlx-serve"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = "not installed"
    return result


def _assets(root: Path) -> dict[str, Path]:
    excluded = {
        "config.json",
        "model.safetensors.index.json",
        RECEIPT,
        RECEIPT + ".sha256",
        "model-settings.json",
    }
    return {
        p.name: p
        for p in sorted(root.iterdir())
        if p.is_file() and not p.name.startswith(".") and p.name not in excluded and p.suffix != ".safetensors"
    }


def verify_export(output: Path) -> dict[str, Any]:
    """Rehash all bound inputs and outputs and validate loader-safe ownership."""
    logical_output = output.expanduser().absolute()
    bindings: dict[Path, Any] = {logical_output: _binding(logical_output)}
    resolved_out = logical_output.resolve(strict=True)
    receipt_path = resolved_out / RECEIPT
    seal_path = resolved_out / (RECEIPT + ".sha256")
    bindings.update({p: _binding(p) for p in (receipt_path, seal_path)})
    digest = _digest(receipt_path)["sha256"]
    seal_parts = seal_path.read_text(encoding="utf-8").strip().split()
    seal_token = seal_parts[0] if seal_parts else ""
    if seal_token != digest:
        raise ValueError("Export receipt integrity mismatch")
    receipt, receipt_hash = _snapshot(receipt_path)
    if receipt_hash["sha256"] != digest or receipt.get("schema") != 1:
        raise ValueError("Unsupported or changing export receipt")
    if receipt.get("quantized_base_revision") != "UNKNOWN" or receipt.get("cross_baseline_permission") is not True:
        raise ValueError("Missing explicit cross-baseline permission")
    inputs = receipt.get("inputs")
    outputs = receipt.get("outputs")
    if not isinstance(inputs, dict) or not isinstance(outputs, dict):
        raise ValueError("Malformed inputs/outputs in export receipt")
    if not isinstance(receipt.get("base"), str) or not isinstance(receipt.get("adapter"), str):
        raise ValueError("Malformed base/adapter paths in export receipt")
    overrides_raw = receipt.get("override_keys")
    if not isinstance(overrides_raw, list) or any(not isinstance(k, str) for k in overrides_raw):
        raise ValueError("Malformed override_keys in export receipt")
    required_inputs = {
        "adapter/adapter.json",
        "adapter/adapter.safetensors",
        "base/config.json",
        "base/model.safetensors.index.json",
    }
    if not required_inputs <= inputs.keys():
        raise ValueError("Incomplete input provenance")
    if not {"config.json", "model.safetensors.index.json", OVERRIDE_SHARD} <= outputs.keys():
        raise ValueError("Incomplete output provenance")
    cache: dict[Path, dict[str, Any]] = {}
    identities: dict[Path, Any] = {}

    def check(path: Path, expected: dict[str, Any]) -> None:
        binding = _binding(path)
        bindings[path] = binding
        resolved = binding[-1]
        if resolved not in cache:
            identities[resolved] = _identity(resolved)
            cache[resolved] = _digest(resolved)
        if cache[resolved] != expected:
            raise ValueError(f"Artifact integrity mismatch: {path.name}")

    roots = {"base": Path(receipt["base"]), "adapter": Path(receipt["adapter"])}
    for name, expected in inputs.items():
        category, filename = name.split("/", 1)
        if category not in roots or Path(filename).name != filename:
            raise ValueError("Invalid input provenance path")
        check(roots[category] / filename, expected)
    for name, expected in outputs.items():
        if Path(name).name != name:
            raise ValueError("Invalid output provenance path")
        check(resolved_out / name, expected)
    base_index, _ = _snapshot(roots["base"] / "model.safetensors.index.json")
    index, _ = _snapshot(resolved_out / "model.safetensors.index.json")
    base_wm = base_index.get("weight_map")
    out_wm = index.get("weight_map")
    if (
        not isinstance(base_wm, dict)
        or not isinstance(out_wm, dict)
        or any(not isinstance(k, str) or not isinstance(v, str) for wm in (base_wm, out_wm) for k, v in wm.items())
    ):
        raise ValueError("Missing or malformed weight_map in safetensors index")
    assets = set(_assets(roots["base"]))
    if set(inputs) != required_inputs | {"base/" + n for n in base_wm.values()} | {
        "base/" + n for n in assets
    }:
        raise ValueError("Incomplete base shard or asset provenance")
    expected_shards = set(base_wm.values()) | {OVERRIDE_SHARD}
    if set(outputs) != {"config.json", "model.safetensors.index.json"} | expected_shards | assets:
        raise ValueError("Incomplete output shard provenance")
    overrides = set(receipt["override_keys"])
    if {k for k, v in out_wm.items() if v == OVERRIDE_SHARD} != overrides:
        raise ValueError("Override index differs from receipt")
    _layout(resolved_out, out_wm, overrides=overrides, shard_names=expected_shards)
    physical = {p.name for p in resolved_out.glob("*.safetensors")}
    if physical != expected_shards:
        raise ValueError("Unindexed output shard")
    present_entries = {p.name for p in resolved_out.iterdir() if p.name != ".DS_Store"}
    if "model-settings.json" in present_entries and "model-settings.json" not in outputs:
        raise ValueError(
            "Unbound model-settings.json found in pack directory (pass --shutdown-persist-secs 0 to mlx-serve or remove model-settings.json)"
        )
    if present_entries != set(outputs) | {RECEIPT, RECEIPT + ".sha256"}:
        raise ValueError("Unbound output asset")
    for path, identity in identities.items():
        if _identity(path) != identity:
            raise ValueError(f"Artifact changed during verification: {path.name}")
    if _digest(receipt_path)["sha256"] != digest:
        raise ValueError("Export receipt changed during verification")
    for path, binding in bindings.items():
        if _binding(path) != binding:
            raise ValueError(f"Artifact path binding changed during verification: {path.name}")
    return receipt


def export_pack(
    base: Path,
    adapter_dir: Path,
    output: Path,
    passes: int = 3,
    *,
    allow_cross_baseline: bool = True,
) -> dict[str, Any]:
    """Merge a 140 MB Inkling Metal-Loop adapter onto a local quantized base using shard symlinks."""
    mx, _, _ = _require_export_deps()
    base = base.expanduser().resolve(strict=True)
    adapter_dir = adapter_dir.expanduser().resolve(strict=True)
    output = output.expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output directory already exists: {output}")
    if not allow_cross_baseline:
        raise ValueError("Quantized base revision UNKNOWN: explicit cross-baseline permission required")
    if type(passes) is not int or not 1 <= passes <= 16:
        raise ValueError("passes must be an integer between 1 and 16")
    bindings: dict[Path, Any] = {}
    identities: dict[Path, Any] = {}

    def bind(path: Path) -> Path:
        bindings[path] = _binding(path)
        identities[path] = _identity(path)
        return path

    cfg, cfg_hash = _snapshot(bind(base / "config.json"))
    index, index_hash = _snapshot(bind(base / "model.safetensors.index.json"))
    meta, meta_hash = _snapshot(bind(adapter_dir / "adapter.json"))
    text_cfg = cfg.get("text_config")
    loop = text_cfg.get("loop_config") if isinstance(text_cfg, dict) else None
    if not isinstance(text_cfg, dict) or not isinstance(loop, dict):
        raise ValueError("Base config.json is missing Inkling text_config.loop_config")
    if text_cfg.get("num_hidden_layers") != 24 or (loop.get("core_start"), loop.get("core_end")) != (6, 18):
        raise ValueError("Expected 24 physical layers and core 6..17")
    quant_cfg = cfg.get("quantization")
    if not isinstance(quant_cfg, dict):
        raise ValueError("Base config.json is missing quantization object (requires affine 8-bit base)")
    weight_map = index.get("weight_map")
    if (
        not isinstance(weight_map, dict)
        or not weight_map
        or any(not isinstance(k, str) or not isinstance(v, str) for k, v in weight_map.items())
    ):
        raise ValueError("Base model.safetensors.index.json has missing or malformed weight_map")
    inventory = _inventory(meta)
    affine_stems = {spec[1] for spec in inventory.values() if spec[0] == "a"}
    shard_names = set(weight_map.values())
    for name in shard_names:
        bind(_shard(base, name))
    headers = _layout(base, weight_map, shard_names=shard_names, affine_stems=affine_stems)
    if OVERRIDE_SHARD in headers:
        raise ValueError("Base already contains the reserved override shard")
    inputs: dict[str, Any] = {
        "base/config.json": cfg_hash,
        "base/model.safetensors.index.json": index_hash,
        "adapter/adapter.json": meta_hash,
        "adapter/adapter.safetensors": _digest(bind(adapter_dir / "adapter.safetensors")),
    }
    for name in headers:
        inputs["base/" + name] = _digest(_shard(base, name))
    assets = _assets(base)
    for name, path in assets.items():
        inputs["base/" + name] = _digest(bind(path))
    try:
        adapter = mx.load(str(adapter_dir / "adapter.safetensors"))
    except Exception as exc:
        raise ValueError(f"Failed to load adapter.safetensors: {exc}") from exc
    if not isinstance(adapter, dict):
        raise ValueError("adapter.safetensors did not load as a tensor dictionary")
    over, report = fuse_adapter(adapter, meta, TensorStore(base, weight_map), quant_cfg)
    nonweights = {k for k in over if not k.endswith((".weight", ".scales", ".biases"))}
    missing_nw = [k for k in sorted(nonweights) if k not in weight_map]
    if missing_nw:
        raise ValueError(f"Base weight_map missing override targets: {missing_nw}")
    transformed = {weight_map[k] for k in nonweights}
    loop.update(num_passes=passes, is_varloop=False)
    weight_map.update({key: OVERRIDE_SHARD for key in over})
    index.pop("metadata", None)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".inkling-export-", dir=output.parent))
    try:
        for name in sorted(set(headers) | set(assets)):
            src = base / name
            if src.name in transformed:
                _rewrite_shard(src, stage / src.name, nonweights)
            else:
                (stage / src.name).symlink_to(src.resolve(strict=True))
        _json(stage / "config.json", cfg)
        mx.save_safetensors(str(stage / OVERRIDE_SHARD), dict(sorted(over.items())), metadata={"format": "pt"})
        _json(stage / "model.safetensors.index.json", index)
        outputs: dict[str, Any] = {}
        for name in sorted({"config.json", "model.safetensors.index.json", OVERRIDE_SHARD, *headers, *assets}):
            outputs[name] = (
                inputs["base/" + name]
                if (name in headers and name not in transformed) or name in assets
                else _digest(stage / name)
            )
        receipt = {
            "schema": 1,
            "base": str(base),
            "adapter": str(adapter_dir),
            "serve_passes": passes,
            "effective_layer_visits": 12 + 12 * passes,
            "training_base": {"repo": meta["base_repo"], "revision": meta["base_revision"]},
            "quantized_base_revision": "UNKNOWN",
            "cross_baseline_permission": True,
            "inputs": inputs,
            "outputs": outputs,
            "tools": _versions(),
            "exporter_sha256": _digest(Path(__file__))["sha256"],
            "numerical_scope": "FP32 dequantized local affine 8-bit base plus LoRA; NOT original full-precision base equivalence",
            "override_keys": sorted(over),
            "transformed_shards": sorted(transformed),
            "attention_errors": report,
            "drafting": "No inherited MTP or drafter: base draft assets are not validated at this loop depth",
        }
        _json(stage / RECEIPT, receipt)
        (stage / (RECEIPT + ".sha256")).write_text(_digest(stage / RECEIPT)["sha256"] + "\n", encoding="utf-8")
        verify_export(stage)
        for path, identity in identities.items():
            if _identity(path) != identity:
                raise ValueError(f"Input changed during export: {path.name}")
        for path, binding in bindings.items():
            if _binding(path) != binding:
                raise ValueError(f"Input path binding changed during export: {path.name}")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output directory already exists: {output}")
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return {
        "ok": True,
        "output": str(output),
        "serve_passes": passes,
        "effective_layer_visits": 12 + 12 * passes,
        "override_shard": OVERRIDE_SHARD,
        "override_tensors": len(over),
        "transformed_shards": sorted(transformed),
        "symlinked_shards": sorted(set(headers) - transformed),
    }
