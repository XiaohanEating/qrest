from __future__ import annotations

from dataclasses import dataclass

import stim


def extend_circuit_round_block(circuit: stim.Circuit, old_rounds: int, new_rounds: int) -> stim.Circuit:
    if new_rounds < old_rounds:
        raise ValueError("Round fragment extension requires nondecreasing rounds")
    result = stim.Circuit()
    replacements = 0
    for instruction in circuit:
        if type(instruction).__name__ == "CircuitRepeatBlock" and instruction.repeat_count == old_rounds - 1:
            result.append(stim.CircuitRepeatBlock(
                new_rounds - 1, instruction.body_copy(), tag=instruction.tag))
            replacements += 1
        else:
            result.append(instruction)
    if replacements != 1:
        raise ValueError(f"Expected one measurement-round block, found {replacements}")
    return result


@dataclass(frozen=True)
class DemCycle:
    prefix: tuple
    segment: tuple
    suffix: tuple

    def build(self, repeat_count: int) -> stim.DetectorErrorModel:
        if repeat_count < 1:
            raise ValueError("DEM repeat count must be positive")
        result = stim.DetectorErrorModel()
        for instruction in self.prefix + self.segment * repeat_count + self.suffix:
            result.append(instruction)
        return result


def _instructions_equal(left, right) -> bool:
    return len(left) == len(right) and all(a == b for a, b in zip(left, right))


def learn_exact_dem_cycle(shorter: stim.DetectorErrorModel,
                          next_round: stim.DetectorErrorModel) -> DemCycle:
    short = list(shorter)
    longer = list(next_round)
    segment_length = len(longer) - len(short)
    if segment_length <= 0 or segment_length > len(short):
        raise ValueError("DEM instruction sequences do not differ by one positive cycle")
    for prefix_length in range(len(short) - segment_length + 1):
        segment = short[prefix_length:prefix_length + segment_length]
        suffix = short[prefix_length + segment_length:]
        candidate = short[:prefix_length] + segment * 2 + suffix
        if _instructions_equal(candidate, longer):
            return DemCycle(tuple(short[:prefix_length]), tuple(segment), tuple(suffix))
    raise ValueError("DEM export has no exact native instruction cycle under this splicing rule")
