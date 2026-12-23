from __future__ import annotations

import json

from .errors import ArtifactRepresentationError


def _json_bytes(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _floats(values) -> list[str]:
    return [float(value).hex() for value in values]


def _decode_floats(values: list[str]) -> list[float]:
    return [float.fromhex(value) for value in values]


def _encode_gate_target(target) -> dict:
    if isinstance(target, int) and not isinstance(target, bool):
        return {
            "kind": "target", "target_type": "qubit", "pauli": None,
            "value": int(target), "inverted": False,
        }
    try:
        inverted = bool(target.is_inverted_result_target)
        combiner = bool(target.is_combiner)
        measurement_record = bool(target.is_measurement_record_target)
        sweep_bit = bool(target.is_sweep_bit_target)
        qubit = bool(target.is_qubit_target)
        paulis = [axis for axis, attribute in (
            ("X", target.is_x_target), ("Y", target.is_y_target), ("Z", target.is_z_target)) if attribute]
        value = int(target.value)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ArtifactRepresentationError(f"Unsupported Stim gate target: {target!r}") from exc
    base_count = sum((measurement_record, sweep_bit, qubit, bool(paulis)))
    if combiner:
        if base_count or inverted:
            raise ArtifactRepresentationError(f"Ambiguous Stim combiner target: {target!r}")
        return {"kind": "combiner"}
    if base_count != 1 or len(paulis) > 1:
        raise ArtifactRepresentationError(f"Ambiguous Stim gate target: {target!r}")
    if measurement_record:
        target_type = "measurement_record"
    elif sweep_bit:
        target_type = "sweep_bit"
    elif paulis:
        target_type = "pauli"
    else:
        target_type = "qubit"
    return {
        "kind": "target",
        "target_type": target_type,
        "pauli": paulis[0] if paulis else None,
        "value": value,
        "inverted": inverted,
    }


def _decode_gate_target(record: dict):
    import stim

    if record["kind"] == "combiner":
        return stim.target_combiner()
    if record["kind"] != "target":
        raise ValueError(f"Unknown Stim gate target record: {record['kind']}")
    target_type = record["target_type"]
    value = record["value"]
    if target_type == "measurement_record":
        text = f"rec[{value}]"
    elif target_type == "sweep_bit":
        text = f"sweep[{value}]"
    elif target_type == "pauli":
        if record["pauli"] not in {"X", "Y", "Z"}:
            raise ValueError(f"Unknown Pauli target: {record['pauli']}")
        text = f"{record['pauli']}{value}"
    elif target_type == "qubit":
        if record["pauli"] is not None:
            raise ValueError("Qubit target cannot carry a Pauli axis")
        text = str(value)
    else:
        raise ValueError(f"Unknown Stim target type: {target_type}")
    if record["inverted"]:
        text = "!" + text
    return stim.GateTarget(text)


def _encode_circuit_body(circuit) -> list[dict]:
    records = []
    for instruction in circuit:
        kind = type(instruction).__name__
        if kind == "CircuitRepeatBlock":
            records.append({
                "kind": "repeat",
                "count": int(instruction.repeat_count),
                "tag": instruction.tag,
                "body": _encode_circuit_body(instruction.body_copy()),
            })
        elif kind == "CircuitInstruction":
            records.append({
                "kind": "instruction",
                "name": instruction.name,
                "tag": instruction.tag,
                "arguments": _floats(instruction.gate_args_copy()),
                "targets": [_encode_gate_target(target) for target in instruction.targets_copy()],
            })
        else:
            raise ArtifactRepresentationError(f"Unsupported Stim circuit item: {kind}")
    return records


def _decode_circuit_body(records: list[dict]):
    import stim

    circuit = stim.Circuit()
    for record in records:
        if record["kind"] == "repeat":
            body = _decode_circuit_body(record["body"])
            circuit.append(stim.CircuitRepeatBlock(record["count"], body, tag=record["tag"]))
        elif record["kind"] == "instruction":
            arguments = _decode_floats(record["arguments"])
            targets = [_decode_gate_target(target) for target in record["targets"]]
            if arguments:
                circuit.append(record["name"], targets, arguments, tag=record["tag"])
            else:
                circuit.append(record["name"], targets, tag=record["tag"])
        else:
            raise ValueError(f"Unknown Stim circuit record: {record['kind']}")
    return circuit


def circuit_to_bytes(circuit) -> bytes:
    return _json_bytes({"format": 2, "instructions": _encode_circuit_body(circuit)})


def circuit_from_bytes(data: bytes):
    record = json.loads(data.decode("utf-8"))
    if record.get("format") != 2:
        raise ValueError("Unsupported Stim circuit payload")
    return _decode_circuit_body(record["instructions"])


def _target_attribute(target, name: str):
    value = getattr(target, name)
    return value() if callable(value) else value


def _encode_dem_target(target) -> dict:
    try:
        if isinstance(target, int) and not isinstance(target, bool):
            return {"kind": "integer", "value": int(target)}
        if _target_attribute(target, "is_separator"):
            return {"kind": "separator"}
        if _target_attribute(target, "is_relative_detector_id"):
            return {"kind": "detector", "value": int(_target_attribute(target, "val"))}
        if _target_attribute(target, "is_logical_observable_id"):
            return {"kind": "observable", "value": int(_target_attribute(target, "val"))}
    except (AttributeError, TypeError, ValueError) as exc:
        raise ArtifactRepresentationError(f"Unsupported Stim DEM target: {target!r}") from exc
    raise ArtifactRepresentationError(f"Unsupported Stim DEM target: {target!r}")


def _dem_repeat_tags(dem) -> list[str]:
    tags = []
    for line in str(dem).splitlines():
        stripped = line.strip()
        if not stripped.startswith("repeat"):
            continue
        header = stripped.split("{", 1)[0].strip()
        if header.startswith("repeat["):
            closing = header.find("]")
            if closing < 0:
                raise ArtifactRepresentationError("Cannot parse tagged DEM repeat block")
            tags.append(header[len("repeat["):closing])
        else:
            tags.append("")
    return tags


def _encode_dem_body(dem, repeat_tags) -> list[dict]:
    records = []
    for instruction in dem:
        kind = type(instruction).__name__
        if kind == "DemRepeatBlock":
            try:
                tag = next(repeat_tags)
            except StopIteration as exc:
                raise ArtifactRepresentationError("Missing DEM repeat tag metadata") from exc
            records.append({
                "kind": "repeat",
                "count": int(instruction.repeat_count),
                "tag": tag,
                "body": _encode_dem_body(instruction.body_copy(), repeat_tags),
            })
        elif kind == "DemInstruction":
            records.append({
                "kind": "instruction",
                "name": instruction.type,
                "tag": instruction.tag,
                "arguments": _floats(instruction.args_copy()),
                "targets": [_encode_dem_target(target) for target in instruction.targets_copy()],
            })
        else:
            raise ArtifactRepresentationError(f"Unsupported Stim DEM item: {kind}")
    return records


def _dem_target_text(record: dict) -> str:
    kind = record["kind"]
    if kind == "integer":
        return str(record["value"])
    if kind == "separator":
        return "^"
    if kind == "detector":
        return f"D{record['value']}"
    if kind == "observable":
        return f"L{record['value']}"
    raise ValueError(f"Unknown Stim DEM target kind: {kind}")


def _dem_records_text(records: list[dict], indentation: int = 0) -> str:
    lines = []
    prefix = " " * indentation
    for record in records:
        tag = f"[{record['tag']}]" if record["tag"] else ""
        if record["kind"] == "repeat":
            lines.append(f"{prefix}repeat{tag} {record['count']} {{")
            lines.append(_dem_records_text(record["body"], indentation + 4).rstrip("\n"))
            lines.append(f"{prefix}}}")
        elif record["kind"] == "instruction":
            arguments = _decode_floats(record["arguments"])
            argument_text = f"({', '.join(repr(value) for value in arguments)})" if arguments else ""
            target_text = " ".join(_dem_target_text(target) for target in record["targets"])
            suffix = f" {target_text}" if target_text else ""
            lines.append(f"{prefix}{record['name']}{tag}{argument_text}{suffix}")
        else:
            raise ValueError(f"Unknown Stim DEM record: {record['kind']}")
    return "\n".join(lines) + "\n"


def dem_to_bytes(dem) -> bytes:
    repeat_tags = iter(_dem_repeat_tags(dem))
    instructions = _encode_dem_body(dem, repeat_tags)
    if list(repeat_tags):
        raise ArtifactRepresentationError("Unused DEM repeat tag metadata")
    return _json_bytes({"format": 2, "instructions": instructions})


def dem_from_bytes(data: bytes):
    import stim

    record = json.loads(data.decode("utf-8"))
    if record.get("format") != 2:
        raise ValueError("Unsupported Stim DEM payload")
    return stim.DetectorErrorModel(_dem_records_text(record["instructions"]))
