from __future__ import annotations

import numpy as np
import pytest
import stim

from tcad_incremental.serialization import artifact_equal, dump_artifact, load_artifact


def circuit_with_nested_blocks(probability: float, repeat_probability: float) -> stim.Circuit:
    circuit = stim.Circuit()
    circuit.append("X_ERROR", [0], [probability], tag="noise")
    circuit.append("CORRELATED_ERROR", [
        stim.target_x(0), stim.target_combiner(), stim.target_y(1)], [probability], tag="pauli")
    circuit.append("M", [0, stim.target_inv(1)], [probability], tag="measurement")
    circuit.append("DETECTOR", [stim.target_rec(-1)], tag="detector")
    circuit.append("CX", [stim.target_sweep_bit(0), 0], tag="sweep")
    inner = stim.Circuit()
    inner.append("DEPOLARIZE2", [0, 1], [repeat_probability], tag="inner-noise")
    body = stim.Circuit()
    body.append("QUBIT_COORDS", [0], [0.123456789, 0.987654321], tag="coordinates")
    body.append(stim.CircuitRepeatBlock(3, inner, tag="inner-repeat"))
    circuit.append(stim.CircuitRepeatBlock(2, body, tag="outer-repeat"))
    return circuit


def target_attribute(target, name):
    value = getattr(target, name)
    return value() if callable(value) else value


def dem_target_signature(target):
    if isinstance(target, int):
        return "integer", target
    if target_attribute(target, "is_separator"):
        return "separator",
    if target_attribute(target, "is_relative_detector_id"):
        return "detector", target_attribute(target, "val")
    return "observable", target_attribute(target, "val")


def dem_signature(dem):
    signature = []
    for instruction in dem:
        if type(instruction).__name__ == "DemRepeatBlock":
            signature.append(("repeat", instruction.repeat_count, dem_signature(instruction.body_copy())))
        else:
            signature.append((
                "instruction", instruction.type, instruction.tag,
                tuple(value.hex() for value in instruction.args_copy()),
                tuple(dem_target_signature(target) for target in instruction.targets_copy()),
            ))
    return tuple(signature)


def test_stim_circuit_roundtrip_preserves_native_structure_and_exact_floats():
    original = circuit_with_nested_blocks(0.0123456789, 0.0987654321)
    restored = load_artifact(dump_artifact(original))
    assert restored == original
    assert artifact_equal(restored, original)
    assert restored[0].gate_args_copy()[0].hex() == (0.0123456789).hex()
    nested = restored[-1].body_copy()[-1].body_copy()[0]
    assert nested.gate_args_copy()[0].hex() == (0.0987654321).hex()
    assert restored[-1].tag == "outer-repeat"


def test_circuit_identity_and_comparator_distinguish_display_equal_probabilities():
    left = circuit_with_nested_blocks(0.01234567891, 0.09876543211)
    right = circuit_with_nested_blocks(0.01234567892, 0.09876543212)
    assert str(left) == str(right)
    assert left != right
    assert not artifact_equal(left, right)
    assert dump_artifact(left) != dump_artifact(right)


def test_stim_dem_roundtrip_preserves_repeat_tags_coordinates_and_targets():
    original = stim.DetectorErrorModel()
    original.append("error", [0.0123456789], [
        stim.target_relative_detector_id(0), stim.target_separator(),
        stim.target_relative_detector_id(1), stim.target_logical_observable_id(0)], tag="fault")
    original.append("detector", [0.123456789, 0.987654321], [
        stim.target_relative_detector_id(0)], tag="coordinate")
    original.append("shift_detectors", [0.123456789], [2], tag="shift")
    body = stim.DetectorErrorModel()
    body.append("error", [0.0987654321], [stim.target_relative_detector_id(2)])
    original.append(stim.DemRepeatBlock(3, body))
    restored = load_artifact(dump_artifact(original))
    assert dem_signature(restored) == dem_signature(original)
    assert artifact_equal(restored, original)


def test_dem_comparator_distinguish_display_equal_probabilities():
    left = stim.DetectorErrorModel()
    right = stim.DetectorErrorModel()
    left.append("error", [0.01234567891], [stim.target_relative_detector_id(0)])
    right.append("error", [0.01234567892], [stim.target_relative_detector_id(0)])
    assert str(left[0]) == str(right[0])
    assert not artifact_equal(left, right)


def test_legacy_display_text_stim_payload_is_rejected():
    legacy = b"TCAD_ARTIFACT\x00stim.Circuit\x00X_ERROR(0.0123457) 0"
    with pytest.raises(ValueError, match="lossy"):
        load_artifact(legacy)


def test_numpy_artifact_comparison_remains_bitwise():
    left = np.array([0.0123456789], dtype=np.float64)
    right = np.array([0.01234567891], dtype=np.float64)
    assert not artifact_equal(left, right)
    assert artifact_equal(load_artifact(dump_artifact(left)), left)
