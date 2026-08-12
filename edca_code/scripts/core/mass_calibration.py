"""Typology-level empirical mass-calibration layer.

Applied strictly after analytical quantities have been finalized and before
final material aggregation / carbon-cost calculation:

    analytical quantity
      -> universal typology/component selector
      -> empirical mass factor
      -> adjusted quantity
      -> final material aggregation

This module never reads or writes carbon, cost, loads, code-check results,
serviceability results, catalog eligibility, or section/assembly selection.
It only ever multiplies an already-finalized mass by a factor keyed on
typology/component metadata (material family, floor/beam/column category and
type). No selector rule in this module may reference an author, project,
paper, workbook, or control-file name -- see test_mass_calibration.py for an
enforced check of that constraint.

See setup/calibration/typology_mass_simplified_corrected_v1.yaml for the
versioned factor specification this module consumes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

DEFAULT_FACTOR = 1.0
DEFAULT_STATUS = "unmapped_default_unity"


@dataclass(frozen=True)
class CalibrationResult:
    """Everything downstream code/tests need to retain per adjusted quantity."""

    analytical_mass: float
    calibration_group: str
    factor: float
    factor_status: str
    adjusted_mass: float
    calibration_version: str

    def as_dict(self, *, prefix: str = "") -> dict[str, Any]:
        return {
            f"{prefix}analytical_mass": self.analytical_mass,
            f"{prefix}calibration_group": self.calibration_group,
            f"{prefix}calibration_factor": self.factor,
            f"{prefix}calibration_factor_status": self.factor_status,
            f"{prefix}adjusted_mass": self.adjusted_mass,
            f"{prefix}calibration_version": self.calibration_version,
        }


def load_mass_calibration_config(
    raw_config: Any, *, base_dir: str | Path | None = None
) -> dict[str, Any]:
    """Load an optional mass-calibration spec from a dict or YAML path.

    Mirrors edca_code.scripts.core.validation_line_items.load_validation_profile
    so both follow the same control-file convention. Returns {} (calibration
    fully inert) when raw_config is None -- this is the default, disabled state.
    """
    if raw_config is None:
        return {}
    if isinstance(raw_config, Mapping):
        return dict(raw_config)
    config_path = Path(str(raw_config)).expanduser()
    if not config_path.is_absolute() and base_dir is not None:
        config_path = Path(base_dir) / config_path
    if not config_path.exists():
        raise FileNotFoundError(f"Mass calibration config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Mass calibration config must be a mapping: {config_path}")
    return data


def resolve_factor(
    calibration_group: str | None,
    config: Mapping[str, Any] | None,
    *,
    include_diagnostics_only: bool | None = None,
    allow_validation_only: bool = False,
) -> tuple[float, str]:
    """Return (factor, status) for a calibration group under the given config.

    - calibration_group is None or not present in config["factors"]: (1.0, "unmapped_default_unity").
    - Present but application_scope == "validation_only" / production_enabled
      is False, and allow_validation_only is not True: forced to (1.0,
      "validation_only (forced to 1.0 in production)"). This is the gate for
      combined reference-package groups (e.g. glulam_combined_frame_generic,
      rc_conventional_frame_package_rebar) that correspond to a summed
      validation-reference total, not any single production component --
      production material aggregation must NEVER apply these; only the
      validation mapper (allow_validation_only=True) may, and only to a
      derived reference-package sum, never to a per-component quantity.
    - Present but status == "diagnostics_only" and include_diagnostics_only is
      not True: forced to (1.0, "diagnostics_only (forced to 1.0 in production)").
    - Otherwise: the configured (factor, status) verbatim.
    """
    if not config or not calibration_group:
        return DEFAULT_FACTOR, DEFAULT_STATUS
    factors = config.get("factors") or {}
    entry = factors.get(calibration_group)
    if entry is None:
        return DEFAULT_FACTOR, DEFAULT_STATUS
    factor = float(entry.get("factor", DEFAULT_FACTOR))
    status = str(entry.get("status", "production"))
    is_validation_only = (
        entry.get("application_scope") == "validation_only"
        or entry.get("production_enabled") is False
    )
    if is_validation_only and not allow_validation_only:
        return DEFAULT_FACTOR, "validation_only (forced to 1.0 in production)"
    if include_diagnostics_only is None:
        include_diagnostics_only = bool(config.get("include_diagnostics_only_default", False))
    if status == "diagnostics_only" and not include_diagnostics_only:
        return DEFAULT_FACTOR, "diagnostics_only (forced to 1.0 in production)"
    return factor, status


def apply_calibration(
    analytical_mass: float,
    calibration_group: str | None,
    config: Mapping[str, Any] | None,
    *,
    include_diagnostics_only: bool | None = None,
    allow_validation_only: bool = False,
    calibration_version: str | None = None,
) -> CalibrationResult:
    """Apply a factor exactly once: adjusted_mass = analytical_mass * factor."""
    factor, status = resolve_factor(
        calibration_group, config,
        include_diagnostics_only=include_diagnostics_only,
        allow_validation_only=allow_validation_only,
    )
    version = calibration_version or (config or {}).get("calibration_version", "none")
    adjusted = float(analytical_mass) * factor
    return CalibrationResult(
        analytical_mass=float(analytical_mass),
        calibration_group=calibration_group or "unclassified",
        factor=factor,
        factor_status=status,
        adjusted_mass=adjusted,
        calibration_version=str(version),
    )


def recompute_total_from_children(children: Iterable[CalibrationResult]) -> float:
    """Combined/option totals must be recomputed from adjusted children, never
    re-multiplied against an already-adjusted total."""
    return sum(c.adjusted_mass for c in children)


# ---------------------------------------------------------------------------
# Universal typology/component selector
# ---------------------------------------------------------------------------
#
# Inputs are the same category/family metadata already produced upstream in
# assembly_summary.py (floor_category, floor_type, beam_category/beam_role,
# column_category, material_family) -- see mass_calibration selector research
# notes. This function NEVER receives or inspects author/project/paper/
# workbook/control-file identity; it is a pure function of typology metadata.
#
# Coverage is deliberately conservative: any combination this function cannot
# confidently classify against a real, distinguishing catalog field returns
# None, which resolve_factor() treats as factor 1.0 (safe no-op). Groups the
# selector does not populate are documented in
# SIMPLIFIED_CORRECTED_IMPLEMENTATION_REPORT.md under "mapping ambiguity" --
# they can still be applied by passing calibration_group explicitly.

_RC_FLAT_PLATE_TYPES = {"flat_slab", "flat_slab_drop_panel"}


def classify_floor_concrete_group(
    *, floor_category: str | None, floor_type: str | None
) -> str | None:
    fc = (floor_category or "").strip().lower()
    ft = (floor_type or "").strip().lower()
    if fc == "cast_in_place" and ft == "two_way_slab":
        return "rc_two_way_slab_concrete"
    if fc == "cast_in_place" and ft in _RC_FLAT_PLATE_TYPES:
        return "rc_flat_plate_concrete_general"
    if fc == "cast_in_place" and ft == "waffle_slab":
        return "rc_waffle_lowrise_concrete"
    if fc == "cast_in_place" and ft == "pt_slab":
        return "pt_flat_plate_concrete"
    if fc == "composite" and ft == "composite_deck":
        return "composite_slab_concrete_general"
    if fc == "precast" and ft == "hollowcore":
        return "hollowcore_floor_concrete"
    if fc == "cast_in_place" and ft == "solid_slab":
        return "rc_conventional_floor_concrete"
    if fc == "timber":
        return "timber_floor_concrete_topping_generic"
    return None


def classify_floor_deck_steel_group(
    *, floor_category: str | None, floor_type: str | None
) -> str | None:
    """The steel-deck sheet within a composite floor (separate material from
    the concrete topping above it)."""
    fc = (floor_category or "").strip().lower()
    ft = (floor_type or "").strip().lower()
    if fc == "composite" and ft == "composite_deck":
        return "metal_deck_general"
    return None


def classify_floor_rebar_group(
    *, floor_category: str | None, floor_type: str | None
) -> str | None:
    fc = (floor_category or "").strip().lower()
    ft = (floor_type or "").strip().lower()
    if fc == "cast_in_place" and ft == "two_way_slab":
        return "rc_two_way_slab_rebar"
    if fc == "cast_in_place" and ft in _RC_FLAT_PLATE_TYPES:
        return "rc_flat_plate_lowrise_rebar"
    if fc == "cast_in_place" and ft == "waffle_slab":
        return "rc_waffle_lowrise_rebar"
    if fc == "cast_in_place" and ft == "pt_slab":
        return "pt_flat_plate_mild_rebar"
    if fc == "precast" and ft == "hollowcore":
        return "hollowcore_topping_rebar"
    # NOTE: rc_conventional_frame_package_rebar is deliberately NOT mapped
    # here (or anywhere in the per-component selector). It is a combined
    # reference-package group (floor + beam + column rebar summed together
    # in the validation reference) with no single production component it
    # corresponds to -- see application_scope: validation_only in the YAML
    # and the "combined reference-package groups" section of the
    # implementation report. Conventional-slab floor rebar on its own uses
    # factor 1.0 (unmapped default) until a genuine floor-only rebar
    # component group is defined.
    if fc == "composite" and ft == "composite_deck":
        # composite_topping_rebar_uk is the default, selector-reachable
        # classification for composite-deck rebar -- it is the majority
        # population (3 Warneford rows) and its own factor is unity, so this
        # is a safe default. The disputed composite_floor_rebar_generic (2
        # observations, opposite-direction implied factors -- see
        # implementation report) is NOT distinguishable from this group by
        # any catalog field currently in the model (no rebar/mesh-type,
        # reinforcement-scope, or topping-detailing field separates the two
        # source populations). It remains reachable only via an explicit
        # calibration_group override, matching its diagnostics_only status;
        # fabricating a distinguishing rule here would be less honest than
        # disclosing the gap. See SIMPLIFIED_CORRECTED_SELECTOR_REACHABILITY.csv.
        return "composite_topping_rebar_uk"
    return None


def classify_floor_timber_panel_group(
    *, floor_category: str | None, floor_type: str | None,
    beam_material_family: str | None, column_material_family: str | None,
) -> str | None:
    fc = (floor_category or "").strip().lower()
    ft = (floor_type or "").strip().lower()
    if fc != "timber" or ft != "clt_floor":
        return None
    beam_mat = (beam_material_family or "").strip().lower()
    col_mat = (column_material_family or "").strip().lower()
    support_mat = beam_mat or col_mat
    if support_mat == "timber":
        return "clt_panel_glulam_supported"
    if support_mat == "steel":
        return "clt_panel_steel_supported"
    return "clt_panel_generic_hybrid"


def classify_floor_screed_group(
    *, floor_category: str | None, floor_type: str | None
) -> str | None:
    fc = (floor_category or "").strip().lower()
    ft = (floor_type or "").strip().lower()
    if fc == "timber" and ft in {"clt_floor", "i_joist_floor", "lvl_joist_floor"}:
        return "timber_floor_screed_uk"
    return None


def classify_beam_group(
    *, comp_prefix: str, material_family: str | None, beam_category: str | None,
    beam_role: str | None, material: str,
    supported_floor_category: str | None = None, supported_floor_type: str | None = None,
) -> str | None:
    mat = (material_family or "").strip().lower()
    cat = (beam_category or "").strip().lower()
    role = (beam_role or "").strip().lower()
    is_secondary = comp_prefix == "sec_beam" or role == "secondary_beam"
    fc = (supported_floor_category or "").strip().lower()
    ft = (supported_floor_type or "").strip().lower()

    if material == "concrete" and mat == "concrete" and cat == "cast_in_place" and not is_secondary:
        return "rc_two_way_beam_concrete"
    if material == "structural_steel" and mat == "steel" and cat == "steel_section" and not is_secondary:
        # Primary steel beams are calibrated by the floor system they support
        # (composite deck / hollowcore / CLT) -- these three groups are kept
        # separate deliberately (their fitted factors move in different
        # directions), not merged like steel_floor_columns_general.
        if fc == "timber" and ft == "clt_floor":
            return "clt_steel_primary_beam_uk"
        if fc == "precast" and ft == "hollowcore":
            return "hollowcore_primary_beam_uk"
        if fc == "composite" and ft == "composite_deck":
            return "composite_primary_beam_uk"
        return None
    if material == "structural_steel" and mat == "steel" and cat == "steel_section" and is_secondary:
        return None  # no active secondary-steel-beam group in this scenario; unity by default
    if material == "timber" and mat == "timber" and cat == "engineered_timber":
        return "glulam_secondary_beam_lowrise" if is_secondary else None
    return None


def classify_column_group(
    *, material: str, column_category: str | None, material_family: str | None,
    supported_floor_category: str | None = None, supported_floor_type: str | None = None,
) -> str | None:
    mat = (material_family or "").strip().lower()
    cat = (column_category or "").strip().lower()
    fc = (supported_floor_category or "").strip().lower()
    ft = (supported_floor_type or "").strip().lower()

    if material == "concrete" and mat == "concrete" and cat == "cast_in_place":
        return "rc_column_lowrise_regular_concrete"
    if material == "rebar" and mat == "concrete" and cat == "cast_in_place":
        return "rc_column_lowrise_regular_rebar"
    if material == "structural_steel" and mat == "steel" and cat == "steel_section":
        if fc == "composite" and ft == "composite_deck":
            return "steel_floor_columns_general"
        if fc == "precast" and ft == "hollowcore":
            return "steel_floor_columns_general"
        if fc == "timber" and ft == "clt_floor":
            return "steel_floor_columns_general"
        return None
    if material == "timber" and mat == "timber" and cat == "engineered_timber":
        return "glulam_column_lowrise"
    return None


def classify_typology_group(
    *,
    comp_prefix: str,
    material: str,
    floor_category: str | None = None,
    floor_type: str | None = None,
    beam_category: str | None = None,
    beam_role: str | None = None,
    column_category: str | None = None,
    material_family: str | None = None,
    supported_floor_category: str | None = None,
    supported_floor_type: str | None = None,
    supporting_beam_material_family: str | None = None,
    supporting_column_material_family: str | None = None,
) -> str | None:
    """Single entry point: classify one (component, material) pair into a
    simplified-corrected calibration group, or None if unclassifiable.

    `comp_prefix` is one of "floor", "beam", "sec_beam", "column", "lateral"
    (the same component roles already produced in assembly_summary.py).
    `material` is one of "concrete", "structural_steel", "rebar", "pt",
    "timber", "screed" (the same _mat_cats keys already used there).
    `supporting_beam_material_family` / `supporting_column_material_family`
    are the assembly's beam/column material (e.g. "timber", "steel") -- used
    only to disambiguate CLT-panel support type; ignored for every other
    component/material pair.
    """
    if comp_prefix == "floor":
        if material == "timber":
            g = classify_floor_timber_panel_group(
                floor_category=floor_category, floor_type=floor_type,
                beam_material_family=supporting_beam_material_family,
                column_material_family=supporting_column_material_family,
            )
            if g:
                return g
        if material == "concrete":
            g = classify_floor_concrete_group(floor_category=floor_category, floor_type=floor_type)
            if g:
                return g
        if material == "structural_steel":
            return classify_floor_deck_steel_group(floor_category=floor_category, floor_type=floor_type)
        if material == "rebar":
            return classify_floor_rebar_group(floor_category=floor_category, floor_type=floor_type)
        if material == "pt":
            if (floor_type or "").strip().lower() == "pt_slab":
                return "pt_flat_plate_tendon"
            return None
        if material == "screed":
            return classify_floor_screed_group(floor_category=floor_category, floor_type=floor_type)
        return None

    if comp_prefix in ("beam", "sec_beam"):
        return classify_beam_group(
            comp_prefix=comp_prefix, material_family=material_family,
            beam_category=beam_category, beam_role=beam_role, material=material,
            supported_floor_category=supported_floor_category,
            supported_floor_type=supported_floor_type,
        )

    if comp_prefix == "column":
        return classify_column_group(
            material=material, column_category=column_category, material_family=material_family,
            supported_floor_category=supported_floor_category, supported_floor_type=supported_floor_type,
        )

    return None
