from run_rq_experiments_v2 import legal_joint_configuration
from tcad_incremental.workflows.quits_memory import DEFAULT_QUITS_CONFIGURATION


def test_joint_perturbation_preserves_all_coordinate_changes_and_legal_quits_domain():
    configuration = dict(DEFAULT_QUITS_CONFIGURATION, decoder="BP-OSD", decompose_errors=False)
    result = legal_joint_configuration(
        "Quits", configuration, {"code", "extractor", "noise", "rounds"})
    assert result["code"] == "HGP"
    assert result["extractor"] == "cardinal"
    assert result["noise"] == "SI1000"
    assert result["rounds"] == configuration["rounds"] + 1
    assert result["decompose_errors"] is False


def test_joint_perturbation_enforces_decoder_dem_compatibility():
    configuration = dict(DEFAULT_QUITS_CONFIGURATION, code="HGP")
    result = legal_joint_configuration("Quits", configuration, {"code", "decoder"})
    assert result["code"] == "QLP"
    assert result["decoder"] == "BP-OSD"
    assert result["decompose_errors"] is False
