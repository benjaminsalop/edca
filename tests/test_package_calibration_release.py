from scripts.package_calibration_release import PROVENANCE_ROLES


def test_provenance_roles_distinguish_release_commits():
    assert PROVENANCE_ROLES["dirty_historical_generation"]["commit"].startswith("20d09af")
    assert PROVENANCE_ROLES["raw_pipeline_repair"]["commit"].startswith("32f2f7c")
    assert PROVENANCE_ROLES["repaired_release_build"]["commit"].startswith("87ba17d")
    assert len({v["commit"] for v in PROVENANCE_ROLES.values()}) == 3
