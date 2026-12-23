from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pymatching

from ..evidence import DependencyGraph, Producer
from .stim_memory import sample_circuit, summarize_logical_failures

PROJECT = Path(__file__).resolve().parents[3]
PINNED_QUITS = PROJECT / "third_party/quits-0f36b8c5a9b81d6b7be0cef2c81c61b5850c0452/src"

DEFAULT_QUITS_CONFIGURATION = {
    "code": "BB", "extractor": "zxcoloration", "noise": "SD6",
    "rounds": 2, "decompose_errors": True, "shots": 64, "sampler_seed": 7,
    "decoder": "PyMatching", "decoder_seed": 13,
}

NOISE_PARAMETERS = {
    "SD6": dict(idle_error=1e-4, sqgate_error=1e-3, tqgate_error=1e-3, spam_error=1e-3),
    "SI1000": dict(idle_error=2e-5, sqgate_error=2e-4, tqgate_error=2e-4, spam_error=2e-4),
}


def _pinned_quits():
    if str(PINNED_QUITS) not in sys.path:
        sys.path.insert(0, str(PINNED_QUITS))
    module = sys.modules.get("quits")
    if module is not None:
        filename = (getattr(module, "__file__", "") or "").replace("\\", "/")
        if "third_party" not in filename:
            for name in list(sys.modules):
                if name == "quits" or name.startswith("quits."):
                    del sys.modules[name]
    import quits

    filename = Path(quits.__file__).resolve()
    if PINNED_QUITS.resolve() not in filename.parents:
        raise ImportError(f"Quits did not resolve to the pinned source: {filename}")
    return quits


def code_instance(family: str):
    quits = _pinned_quits()
    if family == "BB":
        return quits.qldpc_code.BbCode(
            l=6, m=6, A_x_pows=[3], A_y_pows=[1, 2], B_x_pows=[1, 2], B_y_pows=[3])
    if family == "HGP":
        h = np.array([[1, 1, 0], [0, 1, 1]])
        return quits.qldpc_code.HgpCode(h1=h, h2=h)
    if family == "QLP":
        return quits.qldpc_code.QlpCode(
            b1=np.array([[0, 0], [0, 3]]),
            b2=np.array([[0, 1, 0], [1, 0, 3]]), lift_size=12)
    raise ValueError(f"Unsupported Quits code family: {family}")


def build_code(configuration: dict, inputs: dict) -> dict:
    code = code_instance(configuration["code"])
    return {
        "family": configuration["code"],
        "hz": np.asarray(code.hz), "hx": np.asarray(code.hx),
        "lz": np.asarray(code.lz), "lx": np.asarray(code.lx),
    }


def build_circuit(configuration: dict, inputs: dict):
    quits = _pinned_quits()
    code = code_instance(configuration["code"])
    error_model = quits.ErrorModel(**NOISE_PARAMETERS[configuration["noise"]])
    return code.build_circuit(
        strategy=configuration["extractor"], error_model=error_model,
        num_rounds=configuration["rounds"], basis="Z")


def build_dem(configuration: dict, inputs: dict):
    return inputs["circuit"].detector_error_model(
        decompose_errors=configuration["decompose_errors"])


def decode_samples(configuration: dict, inputs: dict) -> np.ndarray:
    detectors = inputs["samples"]["detectors"]
    dem = inputs["dem"]
    if configuration["decoder"] == "PyMatching":
        matching = pymatching.Matching.from_detector_error_model(dem)
        predictions = np.empty((detectors.shape[0], dem.num_observables), dtype=np.uint8)
        for index in range(detectors.shape[0]):
            predictions[index] = matching.decode(detectors[index])
        return predictions
    if configuration["decoder"] == "BP-OSD":
        quits = _pinned_quits()
        np.random.seed(configuration["decoder_seed"])
        check_matrix, observable_matrix, priors = quits.decoder.detector_error_model_to_matrix(dem)
        decoder = quits.decoder.bposd.BpOsdDecoder(
            check_matrix, channel_probs=priors, max_iter=2,
            bp_method="product_sum", schedule="serial", osd_method="osd_cs", osd_order=0)
        predictions = np.empty((detectors.shape[0], dem.num_observables), dtype=np.uint8)
        for index in range(detectors.shape[0]):
            correction = decoder.decode(detectors[index])
            predictions[index] = np.asarray(observable_matrix @ correction % 2).ravel()
        return predictions
    raise ValueError(f"Unsupported decoder: {configuration['decoder']}")


def make_quits_memory_graph(declaration: str = "complete") -> DependencyGraph:
    if declaration not in {"complete", "missing_noise"}:
        raise ValueError(f"Unknown Quits declaration: {declaration}")
    circuit_reads = ["code", "extractor", "noise", "rounds"]
    if declaration == "missing_noise":
        circuit_reads.remove("noise")
    return DependencyGraph([
        Producer("code", build_code, reads=("code",), implementation="quits-code-v1"),
        Producer("circuit", build_circuit, reads=tuple(circuit_reads), predecessors=("code",),
                 implementation="quits-circuit-v1"),
        Producer("dem", build_dem, reads=("decompose_errors",), predecessors=("circuit",),
                 implementation="quits-dem-v1"),
        Producer("samples", sample_circuit, reads=("shots", "sampler_seed"),
                 predecessors=("circuit",), implementation="quits-samples-v1", stochastic=True),
        Producer("predictions", decode_samples, reads=("decoder", "decoder_seed"),
                 predecessors=("dem", "samples"), implementation="quits-decoder-v1"),
        Producer("logical_failure", summarize_logical_failures,
                 predecessors=("predictions", "samples"), implementation="quits-logical-failure-v1"),
    ])
