"""Request-window native CPU observations, without inferred instruction addresses.

Adapted from CPU-XRay's src/cpu_xray/trace_instructions.py: _TraceTable and
parse_instruction_tables (Copyright (c) 2026 Jason Titus, MIT; see LICENSE).
Retains its raw-PC authority, PID/TID/timestamp joins, periodic Running filter,
and duplicate/conflict semantics. Does not vendor the compiler/DWARF resolver:
trace image metadata and display symbols are explicitly not artifact-verified.
"""
from __future__ import annotations

from collections import Counter
import xml.etree.ElementTree as ET


def _xml_reference_resolver(root):
    refs = {}
    for element in root.iter():
        if element.get("id"):
            if element.get("id") in refs:
                raise ValueError("duplicate native trace ID")
            refs[element.get("id")] = element

    def resolve(element):
        seen = set()
        while element is not None and element.get("ref"):
            ref = element.get("ref")
            if ref in seen or ref not in refs:
                raise ValueError("missing or cyclic native trace reference")
            seen.add(ref)
            replacement = refs[ref]
            if replacement.tag not in (element.tag, "sentinel"):
                raise ValueError("native trace reference changes type")
            element = replacement
        return element

    return resolve


class _TraceTable:
    def __init__(self, text, schema_name):
        self.root = ET.fromstring(text)
        nodes = self.root.findall("node")
        if self.root.tag != "trace-query-result" or len(nodes) != 1:
            raise ValueError("CPU export requires one native schema node")
        self.node = nodes[0]
        schema = self.node.find("schema")
        if schema is None or schema.get("name") != schema_name:
            raise ValueError("unexpected native CPU schema")
        self.columns = [(c.findtext("mnemonic"), c.findtext("engineering-type")) for c in schema.findall("col")]
        if len(dict(self.columns)) != len(self.columns):
            raise ValueError("duplicate native CPU columns")
        self.resolve = _xml_reference_resolver(self.root)

    def rows(self):
        for row in self.node.findall("row"):
            if len(row) != len(self.columns):
                raise ValueError("native CPU row does not match schema")
            values = {}
            for (name, kind), cell in zip(self.columns, row):
                if cell.tag not in (kind, "sentinel"):
                    raise ValueError("native CPU cell type does not match schema")
                value = self.resolve(cell)
                values[name] = None if value.tag == "sentinel" else value
            yield values

    def key(self, row):
        thread, timestamp = row.get("thread"), row.get("time")
        if thread is None or timestamp is None or timestamp.text is None:
            return None
        tid = self.resolve(thread.find("tid"))
        process = self.resolve(thread.find("process"))
        pid = self.resolve(process.find("pid")) if process is not None else None
        if tid is None or pid is None:
            return None
        try:
            key = (int(pid.text), int(tid.text), int(timestamp.text))
        except (TypeError, ValueError):
            return None
        return key if key[0] > 0 and key[1] > 0 and key[2] >= 0 else None


def parse_cpu_samples(raw_xml, profile_xml, expected_pid, window_ns):
    """Keep only target-PID Running/Timer Fired observations in [start, end).

    Tagged time-profile addresses can be biased; they NEVER replace raw user PCs.
    Every unique in-window raw observation stays in the denominator, including
    missing PCs, conflicting duplicates, and missing/ambiguous image metadata.
    """
    start, end = window_ns
    if type(expected_pid) is not int or expected_pid <= 0 or any(type(x) is not int for x in (start, end)) or not 0 <= start < end:
        raise ValueError("CPU samples require a target PID and integer trace window")
    raw = _TraceTable(raw_xml, "time-sample")
    required = {"time", "thread", "thread-state", "cp-user-callstack", "sample-type"}
    if not required.issubset(dict(raw.columns)):
        raise ValueError("raw CPU schema lacks required sample columns")
    derived = {}
    if profile_xml is not None:
        profile = _TraceTable(profile_xml, "time-profile")
        if not {"time", "thread", "stack"}.issubset(dict(profile.columns)):
            raise ValueError("derived CPU schema lacks timestamp/thread/stack")
        for row in profile.rows():
            key = profile.key(row)
            if key is None or key[0] != expected_pid or not start <= key[2] < end:
                continue
            stack = row.get("stack")
            if stack is None:
                continue
            frames = [profile.resolve(frame) for frame in stack.findall("frame")]
            if not frames or any(frame is None or frame.tag == "sentinel" for frame in frames):
                record = None
            else:
                image = profile.resolve(frames[0].find("binary"))
                metadata = (tuple(image.get(name) for name in ("UUID", "arch", "load-addr", "name", "path"))
                            if image is not None and image.tag == "binary"
                            and all(image.get(name) for name in ("UUID", "arch", "load-addr")) else None)
                record = (tuple(frame.get("name") for frame in frames), metadata)
            if key in derived and derived[key] != record:
                derived[key] = None
            else:
                derived[key] = record
    samples = {}
    conflicts = set()
    excluded = Counter()
    for row in raw.rows():
        state, kind = row.get("thread-state"), row.get("sample-type")
        if state is None or state.text != "Running" or kind is None or kind.text != "0":
            excluded["not_running_periodic"] += 1
            continue
        key = raw.key(row)
        if key is None:
            excluded["missing_process_thread_or_timestamp"] += 1
            continue
        if key[0] != expected_pid:
            excluded["other_process"] += 1
            continue
        if not start <= key[2] < end:
            excluded["outside_request_window"] += 1
            continue
        stack = row.get("cp-user-callstack")
        pc_element = raw.resolve(stack.find("text-address")) if stack is not None else None
        try:
            pc = int(pc_element.text, 0) if pc_element is not None and pc_element.text else None
        except ValueError:
            pc = None
        if pc is not None and pc <= 0:
            pc = None
        if key in samples:
            excluded["duplicate_observation"] += 1
            if samples[key] != pc:
                conflicts.add(key)
        samples[key] = pc
    observations = []
    weights = Counter()
    matched = 0
    missing_pc = 0
    for key, pc in sorted(samples.items(), key=lambda item: (item[0][2], item[0][1])):
        if key in conflicts:
            pc = None
        record = derived.get(key)
        labels, image = record if record is not None else (None, None)
        metadata = dict(zip(("uuid", "architecture", "load_address", "name", "path"), image)) if image else None
        if pc is None:
            missing_pc += 1
        else:
            weights[pc] += 1
        if metadata is not None:
            matched += 1
        observations.append({"pid": key[0], "tid": key[1], "trace_timestamp_ns": key[2],
                             "runtime_pc": hex(pc) if pc is not None else None,
                             "pc_status": "conflicting_raw_observations" if key in conflicts else "raw_user_pc" if pc is not None else "unavailable",
                             "trace_stack_labels": list(labels) if labels is not None else None,
                             "matched_image_metadata": metadata,
                             "symbolization_status": "unverified_trace_labels" if labels else "unavailable"})
    total = len(observations)
    return {"status": "available" if total else "unavailable", "target_pid": expected_pid,
            "covered_trace_window_ns": [start, end], "sample_count": total,
            "missing_or_conflicting_pc_samples": missing_pc, "matched_image_metadata_samples": matched,
            "excluded_rows": dict(excluded), "observations": observations,
            "pc_hotspots": [{"runtime_pc": hex(pc), "sample_count": count, "sample_fraction": count / total}
                            for pc, count in sorted(weights.items(), key=lambda pair: (-pair[1], pair[0]))],
            "reason": "Timestamp-filtered native Running/Timer Fired observations" if total else "No running periodic target samples in the request window",
            "artifact_verification": "unavailable: captured image metadata is not independently verified against executable UUID/architecture",
            "source_provenance": "Adapted from CPU-XRay trace_instructions.py (MIT, Jason Titus 2026)",
            "limitations": ["Samples are not CPU time, causal stall events, or latency fractions.",
                            "Derived frame names and image metadata are timestamp joins, not verified symbolization.",
                            "Only raw time-sample user PCs are instruction addresses; return PCs/tagged-frame addresses are not substituted.",
                            "Request window correlation is temporal, not proof of causal request ownership."]}
