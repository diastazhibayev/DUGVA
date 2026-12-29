"""Separate published-result checks from tests that run on a public checkout.

Keep this policy in pytest. The standalone unittest verifier shipped with a
study remains strict and does not depend on pytest or this file.
"""
import os
from pathlib import Path

import pytest


RESULTS = Path(__file__).resolve().parents[1] / "docs" / "results"
PUBLIC = RESULTS / "public_geolocation"

# These modules only check archived experiments. In mixed suites, list the
# individual checks so synthetic unit tests still run without recorded data.
EVIDENCE_SUITES = {
    "test_anchor_study", "test_audit_evidence", "test_blender_results",
    "test_blender_sweep_evidence", "test_climb_evidence", "test_coverage_diagnostic",
    "test_coverage_evidence", "test_flight_supplement", "test_gps_timing",
    "test_mot_sizes", "test_pose_crosscheck", "test_pose_revision",
    "test_published_results", "test_study_707", "test_supplementary_evidence",
    "test_transfer_extension", "test_visual_audit",
}
EVIDENCE_CHECKS = {
    "test_blender_geometry": {
        "test_scaling_the_box_and_intrinsics_preserves_the_archived_residuals",
    },
    "test_coverage_campaign": {
        "test_new_profile_requires_a_frozen_fit_before_control_access",
        "test_profile_d_checks_actual_simulator_release",
    },
    "test_det_budget": {"test_published_counts_and_splits"},
    "test_shape_evidence": {
        "test_post_hoc_split_bounds_and_counts", "test_post_hoc_scale_only_control",
        "test_retrospective_reconstruction", "test_maneuver_split_and_inputs",
        "test_maneuver_results", "test_source_timing_for_every_attempt",
        "test_transfer_and_regions_use_identical_observations",
    },
    "test_shape_protocol": {
        "test_calibration_rechecks_inputs_before_reading_test_or_stress",
        "test_calibration_filter_precedes_access_to_files",
    },
}
PUBLIC_CHECKS = {
    "test_public_berlin": {
        "test_all_sampled_frames_accounted_for", "test_published_scores_and_exclusions",
        "test_replay_without_reference_then_score_and_detect_tampering",
    },
    "test_public_kim": {"test_archived_metrics_and_fold_membership", "test_zenodo_replay"},
    "test_public_powder": {
        "test_archived_coverage_and_recomputed_summary",
        "test_crosscheck_and_gnss_does_not_change_predictions",
    },
}
# These tests check the presence of their own raw inputs independently.
RECORDING_CHECKS = {
    ("test_blender_replay", "test_archived_geometry"),
    ("test_blender_sweep_inputs", "test_archived_px4_telemetry_at_selected_exposures"),
    ("test_defense_demo", "test_package_both_recorded_flights"),
}


def pytest_configure(config):
    config.addinivalue_line("markers", "archive: requires saved research results or recordings")


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items):
    strict = os.environ.get("DUGVA_REQUIRE_ARCHIVES") == "1"
    for item in items:
        module = item.path.stem
        if (module, item.name) in RECORDING_CHECKS:
            item.add_marker(pytest.mark.archive)
            continue
        if item.name in PUBLIC_CHECKS.get(module, ()):
            folder = PUBLIC
        elif module in EVIDENCE_SUITES or item.name in EVIDENCE_CHECKS.get(module, ()):
            folder = RESULTS
        else:
            continue
        item.add_marker(pytest.mark.archive)
        # A partial or malformed archive must still fail its original assertions.
        if not strict and not folder.exists():
            missing = folder.relative_to(RESULTS.parents[1]).as_posix()
            item.add_marker(pytest.mark.skip(reason=f"Optional archive absent: {missing}"))
