"""V5.1 span-dependent catalogue generation; no validation/reference inputs.

Admission is concept-stage EDCA screening, not detailed final design. In
particular PT transfer stresses and long-term deflection are not computed.
"""
from __future__ import annotations
import math
import pandas as pd

from edca_code.scripts.early_design_assumptions.independent_rc_pt_space import (
    enumerate_rc_geometry, enumerate_pt_thickness_in, pt_seed_thickness_in,
    reinforcement_fit_width_in,
)
from edca_code.scripts.code_checks.aci_rc_beam import check_aci_rc_beam
from edca_code.scripts.code_checks.pt_slab import (
    check_pt_slab, check_pt_slab_unbalanced_flexure,
    SIGMA_CP_ACI_MIN_MPA, F_PE_MPA_DEFAULT,
)

PT_LIMITATION = ("CONCEPT_STAGE: no explicit transfer-stage stress or long-term "
                  "prestressed-deflection verification; detailed serviceability verification required")
FT = .3048
IN = .0254
PSF_KPA = .04788025898


def _base(d, family):
    if "system_family" not in d:
        return None
    rows = d[d.system_family.eq(family)]
    return None if rows.empty else rows.iloc[0].to_dict()


def _identity(row, component, family):
    row.update(system_family=family, system_variant=family + "_1")
    for col in (f"{component}_family_id", f"{component}_system_id"):
        if col in row:
            row[col] = family
    if f"{component}_variant_id" in row:
        row[f"{component}_variant_id"] = family + "_1"
    row.update(intended_span_min_m=float("nan"), intended_span_max_m=float("nan"),
               unit="imperial", unit_system="imperial", volume_unit="ft3",
               generation_basis="V5.1 independent span-dependent full grid",
               source="INDEPENDENT_ACI_RC_PT_DESIGN_SPACE_SPECIFICATION.md + author release decisions")
    # Templates supply identity/material metadata, never derived quantities.
    for key in tuple(row):
        if key.startswith("rebar_volume_") or key in (
            "rebar_m3_per_m2", "rebar_m3", "rebar_kg_per_m2", "rebar_mass",
            "pt_m3_per_m2", "pt_m3", "pt_mass", "pt_kg_per_m2",
        ):
            row[key] = float("nan")


def add_rc_beams(d, *, span_m=0., tributary_width_m=0., sdl_kpa=0., ll_kpa=0., **_):
    seed = _base(d, "aci_primary_beam_14x30")
    if seed is None or min(span_m, tributary_width_m) <= 0:
        return d
    d = d[~d.system_family.fillna("").str.startswith(("aci_independent_rectangular_", "aci_independent_integral_band_beam_"))]
    rows = []
    for geometry in enumerate_rc_geometry(span_m=span_m, tributary_width_m=tributary_width_m):
        b, h = geometry.width_in * IN, geometry.depth_in * IN
        # Preserve the independently documented existing 8in supported-slab
        # design allowance, bounded below by the independent PT envelope's
        # thickest candidate so generated PT support loads are not understated.
        pt_depths = enumerate_pt_thickness_in(span_m=tributary_width_m)
        supported_h = max(8., max(pt_depths, default=0.)) * IN
        g = (sdl_kpa + supported_h * 23.6) * tributary_width_m + b * h * 23.6
        q = ll_kpa * tributary_width_m
        result = check_aci_rc_beam(
            h_m=h, b_m=b, L_m=span_m, g_k=g, q_k=q,
            f_ck_MPa=34.47, f_yk_MPa=420., c_nom_mm=38.1,
            phi_main_mm=22.225, phi_link_mm=12.7, log_messages=False,
        )
        required = ("success", "deflection_pass", "tension_controlled", "b_min_pass", "cover_pass")
        passed = all(result.get(k) is True for k in required)
        n_bars = max(2, math.ceil(result["As_req_mm2"] / (math.pi * 22.225**2 / 4)))
        fit = reinforcement_fit_width_in(n_bars) <= geometry.width_in
        # Wide bands need transverse stirrup-leg/detailing verification not
        # provided by the existing rectangular checker. Fail closed; no L/h invention.
        family_supported = geometry.family == "rectangular"
        passed = passed and fit and family_supported
        row = dict(seed)
        family = f"aci_independent_{geometry.family}_{geometry.width_in}x{geometry.depth_in}"
        _identity(row, "beam", family)
        row.update(beam_width=b / FT, beam_depth=h / FT, flange_width=b / FT,
                   beam_length=span_m / FT, max_span=span_m / FT,
                   concrete_volume=b*h/FT**2,
                   rebar_volume=(result["rebar_volume_m3_per_m"] + result["link_volume_m3_per_m"])/FT**2,
                   pass_generated_admission=passed,
                   generated_deflection_pass=bool(result["deflection_pass"]),
                   generated_reinforcement_fit=fit, generated_family_supported=family_supported,
                   generated_geometry_family=geometry.family,
                   generated_admission_status="admitted_existing_checks" if passed else "analytical_coverage_existing_checks_not_satisfied",
                   framing_topology="two_way_primary_frame",
                   notes="Full independent grid; current-span strength, depth exemption and single-layer fit; band detailing unavailable.")
        As = result["As_req_mm2"]
        dm = result["d_m"] * 1000
        a = As * 420 / (.85 * 34.47 * b * 1000)
        moment = max(0., .9 * As * 420 * (dm-a/2)/1e6)
        shear = .75*(result["Vc_kN"]+result["Av_s_prov_mm2_per_mm"]*420*dm/1000)
        row.update(moment_capacity=moment/.0013558179483314,
                   shear_capacity=shear/.0044482216152605,
                   load_capacity=(8*moment/span_m**2)/.0044482216152605*FT)
        rows.append(row)
    return pd.concat([d, pd.DataFrame(rows)], ignore_index=True, sort=False)


def add_pt_slabs(d, *, span_m=0., sdl_kpa=0., ll_kpa=0., beam_supported=True, **_):
    seed = _base(d, "pt_flat_10in_aci" if beam_supported else "pt_flat_12in_aci")
    if seed is None or span_m <= 0:
        return d
    prefix = "aci_independent_pt_beam_" if beam_supported else "aci_pt_flatplate_punch_"
    d = d[~d.system_family.fillna("").str.startswith(prefix)]
    rows = []
    for h_in in enumerate_pt_thickness_in(span_m=span_m):
        h = h_in*IN
        base = check_pt_slab(h_m=h, L_m=span_m, w_self_kpa=h*23.6,
                             w_sdl_kpa=sdl_kpa, code_family="ACI", log_messages=False)
        flex = check_pt_slab_unbalanced_flexure(h_m=h, L_m=span_m, w_self_kpa=h*23.6,
                                               w_sdl_kpa=sdl_kpa, q_k_kpa=ll_kpa, log_messages=False)
        passed = bool(base["success"] and flex["success"])
        ap = max(base["A_p_mm2_per_m"], SIGMA_CP_ACI_MIN_MPA*h*1e6/F_PE_MPA_DEFAULT)
        amin = base["As_bonded_min_mm2"]
        ar = max(flex["As_flexure_span_mm2"], amin) + max(flex["As_flexure_support_mm2"], amin) + amin
        row = dict(seed)
        suffix = f"{h_in:g}".replace(".", "p")+"in"
        family = ("aci_independent_pt_beam_" if beam_supported else "aci_pt_flatplate_punch_")+suffix
        _identity(row, "floor", family)
        row.update(slab_depth=h_in, overall_depth=h_in, concrete_volume=h/FT,
                   max_span=span_m/FT, sdl=sdl_kpa/PSF_KPA, ll=ll_kpa/PSF_KPA,
                   swt=h*23.6/PSF_KPA,
                   rebar_volume=ar*1e-6/FT if beam_supported else 0.,
                   pt_volume=ap*1e-6/FT if beam_supported else 0.,
                   beam_requirements="primary" if beam_supported else "none",
                   framing_topology="one_way_primary_band" if beam_supported else "two_way_beamless",
                   pass_generated_admission=passed,
                   generated_geometry_family="pt_beam_supported" if beam_supported else "pt_flat_plate",
                   generated_seed_thickness_in=pt_seed_thickness_in(span_m=span_m),
                   pt_verification_scope=PT_LIMITATION, notes=PT_LIMITATION)
        rows.append(row)
    return pd.concat([d, pd.DataFrame(rows)], ignore_index=True, sort=False)
