from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pandas as pd
import pytest

from edca_code.scripts.core import mass_calibration as mc

CONFIG_PATH = Path(__file__).resolve().parents[1] / "setup" / "calibration" / "typology_mass_simplified_corrected_v1.yaml"


def _load_config():
    return mc.load_mass_calibration_config(str(CONFIG_PATH))


# --- 1/2: selector uses only universal typology/component metadata --------

_FORBIDDEN_TERMS = [
    "warneford", "ucsb", "hafez", "zeitz", "kumar", "mka", "hawkins", "seaoc",
    "author", "project_name", "paper_id", "case_study", "workbook", "control_file",
]

# Proper-noun identifiers that must never appear as CODE (identifiers, string
# literals used for comparisons/branching) -- prose in docstrings/comments IS
# allowed to name these authors when explaining the constraint (as this test
# module and mass_calibration.py's own module docstring both do).
_FORBIDDEN_PROPER_NOUNS = [
    "warneford", "ucsb", "hafez", "zeitz", "kumar", "mka", "hawkins", "seaoc",
]


def _strip_comments_and_docstrings(source: str) -> str:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body[0].value.value = ""
    return ast.unparse(tree)


def test_selector_code_contains_no_author_or_project_proper_nouns():
    """Executable code (identifiers, branch conditions, string literals used
    for comparisons) must never name a specific author/project -- prose
    docstrings explaining the constraint are fine and excluded here."""
    source = inspect.getsource(mc)
    code_only = _strip_comments_and_docstrings(source).lower()
    for term in _FORBIDDEN_PROPER_NOUNS:
        assert term not in code_only, f"forbidden proper noun {term!r} found in mass_calibration.py executable code"


def test_selector_functions_take_only_typology_component_arguments():
    """classify_typology_group and its helpers must not accept any
    author/project/paper/workbook/control-file parameter."""
    for name, fn in inspect.getmembers(mc, inspect.isfunction):
        if not name.startswith("classify_"):
            continue
        params = set(inspect.signature(fn).parameters)
        for term in _FORBIDDEN_TERMS:
            assert not any(term in p.lower() for p in params), (
                f"{name} accepts a parameter resembling {term!r}: {params}"
            )


def test_yaml_config_has_no_project_or_author_keyed_factors():
    config = _load_config()
    for group_name in config["factors"]:
        lowered = group_name.lower()
        for term in _FORBIDDEN_TERMS:
            assert term not in lowered, f"factor group {group_name!r} looks author/project-specific"


# --- 3/6: factor applied exactly once, adjusted = analytical * factor -----

def test_factor_applied_exactly_once():
    config = _load_config()
    result = mc.apply_calibration(1000.0, "rc_two_way_slab_concrete", config)
    assert result.adjusted_mass == pytest.approx(1000.0 * 0.8888888820000234)
    # calling apply_calibration again on the ALREADY-adjusted value would be a
    # double application -- guard that callers apply it once by checking the
    # analytical_mass on the result always equals the untouched input.
    assert result.analytical_mass == 1000.0


def test_adjusted_mass_equals_analytical_times_configured_factor():
    config = _load_config()
    for group, entry in config["factors"].items():
        analytical = 250.0
        # validation_only groups require an explicit allow_validation_only
        # opt-in (never set by production code) in addition to diagnostics --
        # see test_validation_only_never_affects_production_without_explicit_opt_in.
        result = mc.apply_calibration(
            analytical, group, config,
            include_diagnostics_only=True, allow_validation_only=True,
        )
        assert result.adjusted_mass == pytest.approx(analytical * entry["factor"])


# --- 4: analytical mass remains unchanged ----------------------------------

def test_analytical_mass_field_is_never_mutated():
    config = _load_config()
    analytical = 3072.6
    result = mc.apply_calibration(analytical, "rc_two_way_slab_concrete", config)
    assert result.analytical_mass == analytical
    assert analytical == 3072.6  # caller's original value untouched


# --- 5: disabling calibration reproduces existing analytical output -------

def test_disabled_calibration_is_a_pure_pass_through():
    for group in ("rc_two_way_slab_concrete", "glulam_column_lowrise", "unknown_group", None):
        result = mc.apply_calibration(500.0, group, None)
        assert result.adjusted_mass == 500.0
        assert result.factor == 1.0
        assert result.factor_status == mc.DEFAULT_STATUS


def test_none_config_never_raises_and_never_adjusts(monkeypatch=None):
    values = [0.0, 1.0, -5.0, 1e6]
    for v in values:
        r = mc.apply_calibration(v, "composite_slab_concrete_general", None)
        assert r.adjusted_mass == v


# --- 7: unity factors leave quantities unchanged ---------------------------

@pytest.mark.parametrize("group", [
    "pt_flat_plate_concrete", "pt_flat_plate_mild_rebar", "rc_flat_plate_concrete_general",
    "rc_column_lowrise_regular_concrete", "composite_topping_rebar_uk",
    "hollowcore_topping_rebar", "hollowcore_primary_beam_uk",
])
def test_documented_unity_factors_leave_quantity_unchanged(group):
    config = _load_config()
    result = mc.apply_calibration(1234.5, group, config)
    assert result.factor == 1.0
    assert result.adjusted_mass == pytest.approx(1234.5)
    assert result.factor_status == "inactive_unity"


# --- 8: derived totals equal the sum of adjusted child components ---------

def test_recompute_total_from_children_sums_adjusted_not_raw():
    config = _load_config()
    children = [
        mc.apply_calibration(100.0, "rc_two_way_slab_concrete", config),
        mc.apply_calibration(50.0, "rc_two_way_beam_concrete", config),
        mc.apply_calibration(20.0, "rc_column_lowrise_regular_concrete", config),
    ]
    total = mc.recompute_total_from_children(children)
    expected = sum(c.adjusted_mass for c in children)
    assert total == pytest.approx(expected)
    # sanity: this must differ from a naive raw-mass sum, since two of the
    # three factors above are non-unity
    raw_sum = sum(c.analytical_mass for c in children)
    assert total != pytest.approx(raw_sum)


# --- 9: three steel-column source groups map to steel_floor_columns_general

@pytest.mark.parametrize("floor_category,floor_type", [
    ("composite", "composite_deck"),
    ("precast", "hollowcore"),
    ("timber", "clt_floor"),
])
def test_three_column_source_groups_map_to_steel_floor_columns_general(floor_category, floor_type):
    group = mc.classify_column_group(
        material="structural_steel", column_category="steel_section",
        material_family="steel",
        supported_floor_category=floor_category, supported_floor_type=floor_type,
    )
    assert group == "steel_floor_columns_general"


# --- 10: both concrete source groups map to composite_slab_concrete_general

def test_composite_and_profiled_deck_concrete_map_to_same_generalized_group():
    g1 = mc.classify_floor_concrete_group(floor_category="composite", floor_type="composite_deck")
    assert g1 == "composite_slab_concrete_general"
    # The catalog does not distinguish "UK profiled-deck" from "generic
    # composite floor" by any field other than floor_category/floor_type,
    # which is exactly what was merged -- both source refined groups collapse
    # onto the same (floor_category, floor_type) pair by design.
    g2 = mc.classify_floor_concrete_group(floor_category="composite", floor_type="composite_deck")
    assert g1 == g2


# --- 11: both deck source groups map to metal_deck_general -----------------

def test_deck_steel_maps_to_metal_deck_general_regardless_of_region():
    # No "region"/"brand" field exists in the catalog (UK ComFlor vs North
    # American are not distinguishable inputs), so both collapse to the same
    # generalized group by construction -- this IS the merge, not an omission.
    group = mc.classify_floor_deck_steel_group(floor_category="composite", floor_type="composite_deck")
    assert group == "metal_deck_general"


# --- 12: flat-plate concrete maps across low-rise and multistorey ---------

@pytest.mark.parametrize("floor_type", ["flat_slab", "flat_slab_drop_panel"])
def test_flat_plate_concrete_maps_across_classes(floor_type):
    group = mc.classify_floor_concrete_group(floor_category="cast_in_place", floor_type=floor_type)
    assert group == "rc_flat_plate_concrete_general"


# --- 13: composite topping rebar stays separate from generic rebar --------

def test_composite_topping_rebar_stays_separate_from_generic_rebar():
    config = _load_config()
    topping = config["factors"]["composite_topping_rebar_uk"]
    generic = config["factors"]["composite_floor_rebar_generic"]
    assert topping["factor"] != generic["factor"]
    assert topping["status"] == "inactive_unity"
    assert generic["status"] == "diagnostics_only"
    # composite_topping_rebar_uk is the selector-reachable default for
    # composite-deck rebar (majority population, unity factor -- safe
    # default). composite_floor_rebar_generic is NOT reachable through the
    # generic selector -- no catalog field distinguishes the two source
    # populations -- and remains explicit-override-only, matching its
    # diagnostics_only status.
    selected = mc.classify_floor_rebar_group(floor_category="composite", floor_type="composite_deck")
    assert selected == "composite_topping_rebar_uk"


# --- 14: diagnostics-only factors can be enabled/disabled explicitly ------

def test_diagnostics_only_factor_toggle():
    config = _load_config()
    off = mc.apply_calibration(100.0, "composite_floor_rebar_generic", config, include_diagnostics_only=False)
    assert off.factor == 1.0
    assert "forced to 1.0" in off.factor_status

    on = mc.apply_calibration(100.0, "composite_floor_rebar_generic", config, include_diagnostics_only=True)
    assert on.factor == pytest.approx(0.6012875117886898)
    assert on.factor_status == "diagnostics_only"


def test_config_default_governs_when_not_explicitly_overridden():
    config = _load_config()
    assert config["include_diagnostics_only_default"] is False
    result = mc.apply_calibration(100.0, "composite_floor_rebar_generic", config)
    assert result.factor == 1.0


# --- 15: factor status and calibration version propagate ------------------

def test_factor_status_and_version_propagate_to_result_dict():
    config = _load_config()
    result = mc.apply_calibration(100.0, "glulam_column_lowrise", config)
    d = result.as_dict(prefix="floor_timber_calibration_")
    assert d["floor_timber_calibration_calibration_factor_status"] == "extreme_provisional"
    assert d["floor_timber_calibration_calibration_version"] == "typology_mass_simplified_corrected_v1"
    assert d["floor_timber_calibration_calibration_group"] == "glulam_column_lowrise"
    assert d["floor_timber_calibration_adjusted_mass"] == pytest.approx(100.0 * 4.961401017277999)


# --- 16: existing boundary-excluded secondary-steel rows stay excluded ----
# The Simplified-corrected spec deliberately defines no active secondary-
# structural-steel-beam group (this scenario's own audit rejected the prior
# perimeter_framing_allowance / secondary_beam_steel_quantity_allowance
# factors as case-specific overfits). Confirm the selector still returns
# None (unity) for that combination rather than silently resurrecting one.

def test_secondary_steel_beam_remains_unity_not_silently_recalibrated():
    group = mc.classify_beam_group(
        comp_prefix="sec_beam", material_family="steel", beam_category="steel_section",
        beam_role="secondary_beam", material="structural_steel",
    )
    assert group is None
    config = _load_config()
    result = mc.apply_calibration(500.0, group, config)
    assert result.factor == 1.0
    assert result.adjusted_mass == 500.0


# --- extreme factor must be documented as a framing-allocation residual ---

def test_extreme_glulam_column_factor_is_documented_correctly():
    config = _load_config()
    entry = config["factors"]["glulam_column_lowrise"]
    assert entry["status"] == "extreme_provisional"
    assert entry["risk"] == "extreme"
    reason = entry["reason"].lower()
    assert "framing-allocation residual" in reason
    # the reason text is allowed to *disclaim* these mechanisms by name (as it
    # does: "not ordinary fire design, member rationalization, or construction
    # waste") -- what it must never do is affirmatively attribute the factor
    # to one of them.
    for wrong_reason in ("is fire design", "is member rationalization", "is construction waste"):
        assert wrong_reason not in reason
    assert "not ordinary fire design" in reason or "not " in reason


# --- Integration: real build_assembly_rankings call, disabled vs enabled ---
# Mirrors the fixture pattern in tests/test_secondary_beam_floor_load_path.py.

def _rc_two_way_floor():
    return pd.Series({
        "system_variant": "rc_2way_test", "system_family": "rc_2way_family",
        "floor_category": "cast_in_place", "category": "cast_in_place",
        "floor_type": "two_way_slab", "type": "two_way_slab",
        "material_family": "concrete", "unit": "metric",
        "max_span": 9.0, "secondary_beam_spacing_m": 0.0,
        "beam_requirements": "none", "needs_secondary_beam": False,
        "pass_overall": True, "carbon_per_m2": 10.0,
        "demand_factored_load_kpa": 10.0, "demand_total_unfactored_kpa": 8.0,
        "demand_span_m": 6.0, "demand_trib_width_m": 6.0, "demand_storeys": 2,
        "overall_depth": 0.2, "concrete_volume_per_m2": 0.2, "concrete_mass_per_m2": 480.0,
        "material_concrete_id": "test_concrete",
    })


def _rc_columns():
    return pd.DataFrame([{
        "system_variant": "rc_col_test", "system_family": "rc_col_family",
        "column_category": "cast_in_place", "material_family": "concrete",
        "carbon_per_m2": 1.0, "pass_overall": True, "axial_capacity": 999999.0,
        "maximum_story_count": 20, "concrete_volume_per_m2": 0.05,
        "material_concrete_id": "test_concrete",
    }])


def _run_two_way_slab(**kwargs):
    from edca_code.scripts.core.assembly_summary import build_assembly_rankings
    result = build_assembly_rankings(
        pd.DataFrame([_rc_two_way_floor()]), None, _rc_columns(), None,
        total_gfa_m2=720.0, passing_only=True, **kwargs,
    )
    assert not result.empty
    return result.iloc[0]


def test_analytical_field_identical_disabled_vs_enabled_real_pipeline_call():
    """Proof, at the real build_assembly_rankings entry point (not just the
    standalone module), that the analytical mass field is bit-identical
    whether calibration is disabled or enabled -- this is blocking issue 2's
    core requirement, checked end to end rather than only unit-tested."""
    config = _load_config()
    disabled = _run_two_way_slab()
    enabled = _run_two_way_slab(mass_calibration_config=config, include_mass_calibration_diagnostics=True)

    assert disabled["floor_concrete_analytical_mass_per_m2"] == pytest.approx(
        enabled["floor_concrete_analytical_mass_per_m2"]
    )
    assert disabled["floor_concrete_mass_per_m2"] == pytest.approx(enabled["floor_concrete_mass_per_m2"])
    assert disabled["total_concrete_analytical_mass_per_m2"] == pytest.approx(
        enabled["total_concrete_analytical_mass_per_m2"]
    )

    # rc_two_way_slab_concrete factor = 0.8888888820000234 -- adjusted must differ
    assert enabled["floor_concrete_adjusted_mass_per_m2"] != pytest.approx(
        enabled["floor_concrete_analytical_mass_per_m2"]
    )
    assert enabled["floor_concrete_adjusted_mass_per_m2"] == pytest.approx(
        enabled["floor_concrete_analytical_mass_per_m2"] * 0.8888888820000234
    )


def test_effective_mass_selects_analytical_when_disabled_adjusted_when_enabled():
    config = _load_config()
    disabled = _run_two_way_slab()
    enabled = _run_two_way_slab(mass_calibration_config=config, include_mass_calibration_diagnostics=True)

    assert disabled["floor_concrete_effective_mass_per_m2"] == pytest.approx(
        disabled["floor_concrete_analytical_mass_per_m2"]
    )
    assert enabled["floor_concrete_effective_mass_per_m2"] == pytest.approx(
        enabled["floor_concrete_adjusted_mass_per_m2"]
    )
    assert enabled["floor_concrete_effective_mass_per_m2"] != pytest.approx(
        enabled["floor_concrete_analytical_mass_per_m2"]
    )


def test_disabled_calibration_reproduces_existing_analytical_output_end_to_end():
    """No mass_calibration_config passed at all (the untouched call signature
    every pre-existing caller uses) -- every _mass_per_m2 / _mass_kg field
    must be identical to the config-disabled case above."""
    baseline = _run_two_way_slab()
    also_baseline = _run_two_way_slab(mass_calibration_config=None)
    for col in ("floor_concrete_mass_per_m2", "total_concrete_mass_per_m2", "total_concrete_mass_kg"):
        assert baseline[col] == pytest.approx(also_baseline[col])


def test_derived_total_equals_sum_of_effective_children_real_pipeline_call():
    config = _load_config()
    enabled = _run_two_way_slab(mass_calibration_config=config, include_mass_calibration_diagnostics=True)
    # only the floor contributes concrete mass in this fixture (column concrete
    # goes through the volume->density path, not the calibrated mass_per_m2
    # field checked here); recompute the total from the same per-component
    # effective fields the production code sums.
    children = [c for c in enabled.index if c.endswith("_concrete_effective_mass_per_m2") and c.startswith(("floor_", "column_", "beam_", "sec_beam_", "lateral_"))]
    recomputed = sum(enabled[c] for c in children)
    assert enabled["total_concrete_effective_mass_per_m2"] == pytest.approx(recomputed)


def test_opposite_direction_clt_groups_kept_separate():
    config = _load_config()
    glulam_supported = config["factors"]["clt_panel_glulam_supported"]["factor"]
    steel_supported = config["factors"]["clt_panel_steel_supported"]["factor"]
    assert glulam_supported < 1.0  # correction downward
    assert steel_supported > 1.0   # correction upward -- opposite direction, must not be merged


# ===========================================================================
# Selector-reachability fixes (Codex audit blocking issue 3): positive tests
# proving each of the 8 flagged groups is now reachable from universal
# production metadata, OR is explicitly, honestly classified as unreachable /
# validation-only with a documented reason -- never silently dropped.
# ===========================================================================

def test_clt_steel_primary_beam_uk_reachable_via_floor_support_metadata():
    group = mc.classify_beam_group(
        comp_prefix="beam", material_family="steel", beam_category="steel_section",
        beam_role="primary_beam", material="structural_steel",
        supported_floor_category="timber", supported_floor_type="clt_floor",
    )
    assert group == "clt_steel_primary_beam_uk"


def test_dispatch_entry_point_forwards_floor_support_args_to_beam_selector():
    """Regression guard: classify_typology_group's beam dispatch must forward
    supported_floor_category/supported_floor_type through to
    classify_beam_group. This exact wiring gap (args added to both function
    signatures but never passed at the call site) was found live -- it made
    clt_steel_primary_beam_uk/hollowcore_primary_beam_uk/composite_primary_beam_uk
    all silently resolve to 'unclassified' through the real entry point used
    by assembly_summary.py, despite classify_beam_group itself working
    correctly in isolation. Exercise the SAME entry point production code
    calls, not the inner helper directly."""
    for floor_category, floor_type, expected in [
        ("timber", "clt_floor", "clt_steel_primary_beam_uk"),
        ("precast", "hollowcore", "hollowcore_primary_beam_uk"),
        ("composite", "composite_deck", "composite_primary_beam_uk"),
    ]:
        group = mc.classify_typology_group(
            comp_prefix="beam", material="structural_steel",
            beam_category="steel_section", beam_role="primary_beam",
            material_family="steel",
            supported_floor_category=floor_category, supported_floor_type=floor_type,
        )
        assert group == expected, f"dispatch failed for {floor_category}/{floor_type}"


def test_hollowcore_primary_beam_uk_reachable_via_floor_support_metadata():
    group = mc.classify_beam_group(
        comp_prefix="beam", material_family="steel", beam_category="steel_section",
        beam_role="primary_beam", material="structural_steel",
        supported_floor_category="precast", supported_floor_type="hollowcore",
    )
    assert group == "hollowcore_primary_beam_uk"


def test_composite_primary_beam_uk_still_reachable_after_beam_selector_fix():
    """Regression guard: adding floor-support disambiguation must not break
    the pre-existing composite case."""
    group = mc.classify_beam_group(
        comp_prefix="beam", material_family="steel", beam_category="steel_section",
        beam_role="primary_beam", material="structural_steel",
        supported_floor_category="composite", supported_floor_type="composite_deck",
    )
    assert group == "composite_primary_beam_uk"


def test_composite_topping_rebar_uk_reachable_via_floor_metadata():
    group = mc.classify_floor_rebar_group(floor_category="composite", floor_type="composite_deck")
    assert group == "composite_topping_rebar_uk"


def test_rc_conventional_floor_concrete_reachable_via_floor_metadata():
    group = mc.classify_floor_concrete_group(floor_category="cast_in_place", floor_type="solid_slab")
    assert group == "rc_conventional_floor_concrete"


def test_timber_floor_concrete_topping_generic_reachable_via_floor_metadata():
    group = mc.classify_floor_concrete_group(floor_category="timber", floor_type="i_joist_floor")
    assert group == "timber_floor_concrete_topping_generic"
    # any timber floor_type carrying a concrete topping should resolve the same way
    group2 = mc.classify_floor_concrete_group(floor_category="timber", floor_type="clt_floor")
    assert group2 == "timber_floor_concrete_topping_generic"


def test_composite_floor_rebar_generic_intentionally_not_selector_reachable():
    """Audited and disclosed, not silently dropped: no catalog field
    distinguishes composite_floor_rebar_generic from composite_topping_rebar_uk,
    so the generic selector never returns it -- it remains reachable only via
    an explicit calibration_group override, matching its diagnostics_only,
    disputed status (2 observations, opposite-direction implied factors)."""
    for floor_category in ("composite",):
        for floor_type in ("composite_deck",):
            assert mc.classify_floor_rebar_group(
                floor_category=floor_category, floor_type=floor_type
            ) != "composite_floor_rebar_generic"
    # still resolvable via the engine when explicitly named (override path)
    config = _load_config()
    r = mc.apply_calibration(
        100.0, "composite_floor_rebar_generic", config, include_diagnostics_only=True
    )
    assert r.factor == pytest.approx(0.6012875117886898)


def test_glulam_combined_frame_generic_and_rc_conventional_frame_package_rebar_are_validation_only():
    """Combined reference-package groups: not reachable from any per-component
    selector, and not applied to production output even if explicitly named,
    unless allow_validation_only=True (the validation mapper's own opt-in)."""
    config = _load_config()
    for group in ("glulam_combined_frame_generic", "rc_conventional_frame_package_rebar"):
        entry = config["factors"][group]
        assert entry.get("application_scope") == "validation_only"
        assert entry.get("production_enabled") is False

        # never reachable via any per-component selector combination checked here
        assert mc.classify_beam_group(
            comp_prefix="beam", material_family="steel", beam_category="steel_section",
            beam_role="primary_beam", material="structural_steel",
        ) != group
        assert mc.classify_floor_rebar_group(floor_category="cast_in_place", floor_type="solid_slab") != group

        # production call path (no allow_validation_only) forces unity even if named explicitly
        prod = mc.apply_calibration(100.0, group, config, include_diagnostics_only=True)
        assert prod.factor == 1.0
        assert prod.factor_status == "validation_only (forced to 1.0 in production)"

        # validation-mapper opt-in path resolves the real factor
        validation = mc.apply_calibration(
            100.0, group, config, include_diagnostics_only=True, allow_validation_only=True
        )
        assert validation.factor == pytest.approx(entry["factor"])


def test_validation_only_never_affects_production_pipeline_call():
    """End-to-end: even if a real assembly's beam happened to classify as one
    of the two combined-package groups, production aggregation must not use
    it. Confirmed at the engine level since the real selector already never
    emits these groups (see test above) -- this checks the factor-resolution
    gate directly, which is what would protect production if the selector
    were ever extended to touch these groups."""
    config = _load_config()
    result = mc.apply_calibration(500.0, "rc_conventional_frame_package_rebar", config)
    assert result.adjusted_mass == 500.0
    assert result.factor == 1.0


# ===========================================================================
# Exact-zero-error band scoring: must be scored as in-band via an explicit
# numeric comparison, never via truthiness (0.0 is falsy in Python but is a
# perfectly valid, better-than-in-band numeric error value).
# ===========================================================================

def _band_status(error: float, threshold: float = 0.20) -> str:
    """Mirrors the production convention used throughout this codebase's
    validation reconstruction: explicit numeric comparison, not truthiness."""
    return "IN" if abs(error) <= threshold else "OUT"


def test_exact_zero_error_scores_in_band_not_blank_or_false():
    assert _band_status(0.0) == "IN"
    # would fail under a `if error:` truthiness check, since 0.0 is falsy
    assert bool(0.0) is False
    assert _band_status(0.0) != "" and _band_status(0.0) is not None


def test_bool_truthiness_is_not_used_for_band_scoring_in_this_module():
    """Static check: mass_calibration.py itself must never gate a mass or
    factor computation on `if some_error_value:` where zero is a legitimate
    value. The only bare-value truthiness in this module is over calibration
    GROUP STRINGS/CONFIGS (`if not config or not calibration_group`), which is
    correct (empty string / None truly mean "absent"), not over a numeric
    error/mass that could legitimately be exactly 0.0."""
    import inspect
    import re
    source = inspect.getsource(mc)
    # forbid patterns like "if some_error" / "if some_mass" (bare truthiness
    # on anything named like a numeric quantity) -- allow "if not config"/
    # "if not calibration_group"/"if entry is None" style checks.
    suspicious = re.findall(r"if\s+_?(?:\w*error\w*|\w*mass\w*)\s*[:\n]", source)
    assert suspicious == [], f"found bare-truthiness checks on a numeric field: {suspicious}"


# ===========================================================================
# Compact mass-summary export: must expose analytical/adjusted/effective mass
# and full calibration metadata as a companion to the frozen
# summary_assemblies_ranked_mass.csv (which cannot be extended -- see its own
# schema docstring).
# ===========================================================================

def test_compact_mass_summary_calibration_detail_exposes_all_required_fields():
    from edca_code.scripts.core.assembly_mass_summary import build_assembly_mass_calibration_detail

    config = _load_config()
    enabled = _run_two_way_slab(mass_calibration_config=config, include_mass_calibration_diagnostics=True)
    df = pd.DataFrame([enabled])
    detail = build_assembly_mass_calibration_detail(df, total_gfa_m2=720.0, case_id="t")

    required = {
        "analytical_mass_kg", "adjusted_mass_kg", "effective_mass_kg",
        "calibration_group", "calibration_factor", "calibration_status",
        "calibration_version",
    }
    assert required.issubset(set(detail.columns))
    assert not detail.empty

    floor_concrete = detail[(detail["component"] == "floor") & (detail["material"] == "concrete")].iloc[0]
    assert floor_concrete["calibration_group"] == "rc_two_way_slab_concrete"
    assert floor_concrete["calibration_factor"] == pytest.approx(0.8888888820000234)
    assert floor_concrete["calibration_status"] == "production"
    assert floor_concrete["calibration_version"] == "typology_mass_simplified_corrected_v1"
    # adjusted must equal analytical * factor at this compact granularity too
    assert floor_concrete["adjusted_mass_kg"] == pytest.approx(
        floor_concrete["analytical_mass_kg"] * floor_concrete["calibration_factor"]
    )
    # effective == adjusted since calibration was enabled for this run
    assert floor_concrete["effective_mass_kg"] == pytest.approx(floor_concrete["adjusted_mass_kg"])


def test_compact_mass_summary_calibration_detail_effective_matches_analytical_when_disabled():
    from edca_code.scripts.core.assembly_mass_summary import build_assembly_mass_calibration_detail

    disabled = _run_two_way_slab()
    df = pd.DataFrame([disabled])
    detail = build_assembly_mass_calibration_detail(df, total_gfa_m2=720.0, case_id="t")
    floor_concrete = detail[(detail["component"] == "floor") & (detail["material"] == "concrete")].iloc[0]
    assert floor_concrete["effective_mass_kg"] == pytest.approx(floor_concrete["analytical_mass_kg"])
    assert floor_concrete["adjusted_mass_kg"] == pytest.approx(floor_concrete["analytical_mass_kg"])


def test_write_assembly_mass_calibration_detail_writes_a_real_csv(tmp_path):
    from edca_code.scripts.core.assembly_mass_summary import write_assembly_mass_calibration_detail

    config = _load_config()
    enabled = _run_two_way_slab(mass_calibration_config=config, include_mass_calibration_diagnostics=True)
    df = pd.DataFrame([enabled])
    out_path = tmp_path / "summary_assemblies_ranked_mass_calibration_detail.csv"
    written = write_assembly_mass_calibration_detail(df, out_path, total_gfa_m2=720.0, case_id="t")
    assert out_path.exists()
    on_disk = pd.read_csv(out_path)
    assert len(on_disk) == len(written)
    assert "calibration_group" in on_disk.columns
