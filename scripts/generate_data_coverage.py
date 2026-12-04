#!/usr/bin/env python3
"""Summarise canonical family/variant Parquets without running EDCA.

Usage: python scripts/generate_data_coverage.py [--input-dir DIR] [--output-dir DIR]
Outputs CSV, HTML, LaTeX, PNG/PDF count and completeness heatmaps, and audit notes.
Counts are stored IDs, not unique physical products or independent observations.
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

ROOT = Path(__file__).resolve().parents[1]
COMPONENTS = {'floor': '1 Floors', 'beam': '2 Beams', 'column': '3 Columns',
              'lateral': '4 Lateral systems'}
FACTORS = {'m': 1., 'mm': .001, 'cm': .01, 'ft': .3048, 'in': .0254,
           'metre': 1., 'meter': 1., 'feet': .3048, 'inch': .0254}
GEOMETRY = {
    'floor': [('max_span', 'Span', 'length_unit'), ('slab_depth', 'Slab depth', 'depth_unit'),
              ('overall_depth', 'Overall depth', 'depth_unit'), ('slab_width', 'Width', 'length_unit')],
    'beam': [('max_span', 'Span', 'length_unit'), ('beam_length', 'Length', 'length_unit'),
             ('beam_depth', 'Depth', 'section_dim_unit'), ('beam_width', 'Width', 'section_dim_unit')],
    'column': [('column_height', 'Height', 'length_unit'), ('column_depth', 'Depth', 'section_dim_unit'),
               ('column_width', 'Width', 'section_dim_unit')],
    'lateral': [('wall_thickness', 'Wall thickness', 'length_unit'),
                ('frame_depth', 'Frame depth', 'length_unit'), ('bay_width_default', 'Default bay', 'length_unit')],
}
PRETTY = {'beam_block': 'Beam and block', 'hollowcore': 'Hollowcore', 'clt_floor': 'CLT floor',
          'pt_slab': 'Post-tensioned slab', 'lvl_panel': 'LVL panel',
          'cast_in_place': 'Cast-in-place concrete', 'precast': 'Precast concrete'}


def values(s):
    return sorted({str(x).strip() for x in s.dropna() if str(x).strip().lower() not in
                   {'', 'nan', 'none', 'null', '<na>'}})


def present(d, cols):
    out = pd.Series(False, index=d.index)
    for col in cols:
        if col in d:
            out |= d[col].notna() & d[col].astype(str).str.strip().ne('')
    return out


def label(x):
    return PRETTY.get(str(x), str(x).replace('_', ' ').capitalize())


def subtype(row, component):
    if component in {'floor', 'lateral'}:
        return label(row.get(f'{component}_type', 'Unspecified'))
    material = str(row.get('material_family', '')).lower()
    section = str(row.get('section_type', '')).upper()
    category = str(row.get(f'{component}_category', ''))
    if material == 'steel':
        return {'W': 'Steel I sections', 'UB': 'Steel I sections', 'UC': 'Steel I sections',
                'HFRHS': 'Steel RHS', 'HSS_RECT': 'Steel RHS', 'HFSHS': 'Steel SHS',
                'HSS_SQUARE': 'Steel SHS', 'HFCHS': 'Steel CHS', 'HSS_ROUND': 'Steel CHS'}.get(section, 'Steel ' + section)
    if material == 'timber':
        method = str(row.get('construction_method', '')).lower()
        if 'veneer' in method or 'lvl' in method:
            return 'LVL / laminated veneer timber'
        if 'glulam' in method:
            return 'Glulam'
        return label(method or 'Engineered timber')
    return label(category or row.get(f'{component}_type', 'Unspecified'))


def source_type(source):
    """Heuristic labels describe source strings, not independent verification."""
    s = source.lower()
    if 'expanded' in s and 'example' in s:
        return 'Expanded code-example catalogue'
    if 'aisc' in s or 'secprops' in s or 'blue book' in s:
        return 'Section-property database'
    if 'pci' in s or 'federation' in s:
        return 'Industry design handbook/table'
    if any(x in s for x in ['table', 'catalog', 'handbook', 'guide', 'brochure', 'technical', 'eta', 'dop', 'properties']):
        return 'Product literature / technical data'
    return 'Other / unclassified'


def applicability(f, component):
    result = []
    for col in ['span_behavior', 'support_condition', 'beam_role', 'column_role',
                'lateral_mechanism', 'supports_floor_types', 'supports_beam_types',
                'supports_column_types']:
        if col in f:
            v = values(f[col])
            if v:
                result.append(col.replace('_', ' ') + ': ' + ', '.join(v))
    rises = []
    for rise in ['low', 'mid', 'high']:
        col = f'supports_{rise}_rise'
        if col in f and f[col].astype(str).str.lower().isin(['true', '1', '1.0']).any():
            rises.append(rise + '-rise')
    if rises:
        result.append('recorded support flags: ' + ', '.join(rises))
    if component == 'lateral':
        result.append('screening-level examples; see source notes')
    return '; '.join(result) or 'Not recorded'


def generate(input_dir, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    rows, metrics, ranges, audits, sources, issues = [], [], [], [], [], []
    for component, section in COMPONENTS.items():
        f = pd.read_parquet(input_dir / f'{component}_families.parquet')
        v = pd.read_parquet(input_dir / f'{component}_variants.parquet')
        fid, vid = f'{component}_family_id', f'{component}_variant_id'
        if f[fid].isna().any() or f[fid].duplicated().any() or v[vid].isna().any() or v[vid].duplicated().any():
            raise ValueError(f'{component}: missing or duplicate primary IDs')
        if not v[fid].isin(f[fid]).all():
            raise ValueError(f'{component}: orphan variant family IDs')
        f = f.copy()
        f['subtype'] = f.apply(subtype, axis=1, component=component)
        # Variant columns take precedence, with family metadata filling missing fields.
        d = v.merge(f, on=fid, how='left', suffixes=('', '_family'), validate='many_to_one')
        for col in f.columns:
            if col + '_family' in d:
                d[col] = d[col].combine_first(d[col + '_family'])
        audits.append({'component': component, 'families': len(f), 'variants': len(v),
                       'families_without_variants': int((~f[fid].isin(v[fid])).sum())})
        for name, fg in f.groupby('subtype', sort=True):
            g = d[d['subtype'].eq(name)]
            key = section + ' / ' + name
            geom = []
            geometry_flags = []
            for col, title, unit_col in GEOMETRY[component]:
                if col not in g:
                    continue
                nums = pd.to_numeric(g[col], errors='coerce')
                units = g[unit_col].astype(str).str.strip().str.lower() if unit_col in g else pd.Series('', index=g.index)
                # Explicit fallback only to another applicable dimensional unit field.
                fallback = 'depth_unit' if component == 'floor' and unit_col == 'depth_unit' else 'length_unit'
                if fallback in g:
                    units = units.where(units.isin(FACTORS), g[fallback].astype(str).str.lower())
                factors = units.map(FACTORS)
                invalid = nums.notna() & factors.isna()
                if invalid.any():
                    raise ValueError(f'{key}: unknown units for {col}: {values(units[invalid])}')
                converted = (nums * factors).replace([np.inf, -np.inf], np.nan)
                # Conservative review screens, not design limits or automatic repairs.
                upper = 100. if col in {'max_span', 'beam_length', 'column_height', 'bay_width_default'} else 3.
                lower = .015 if col in {'beam_depth', 'beam_width', 'column_depth', 'column_width'} else 0.
                suspect = converted.gt(upper) | (converted.gt(0) & converted.lt(lower)) | (nums.notna() & ~np.isfinite(nums)) | converted.lt(0)
                if suspect.any():
                    for idx in g.index[suspect]:
                        issues.append({'section': section, 'type': name, 'variant_id': g.at[idx, vid],
                                       'field': col, 'raw_value': nums.at[idx], 'declared_unit': units.at[idx],
                                       'converted_m': converted.at[idx],
                                       'reason': f'Outside review screen ({lower}, {upper}] m; verify source and units'})
                    geometry_flags.append(col)
                    geom.append(f'{title}: withheld (unit/value review)')
                    continue
                positive = converted[converted.gt(0)]
                if len(positive):
                    lo, hi = float(positive.min()), float(positive.max())
                    geom.append(f'{title}: {lo:.3g}–{hi:.3g} m')
                    ranges.append({'section': section, 'type': name, 'field': col, 'min_m': lo,
                                   'max_m': hi, 'positive_records': len(positive),
                                   'missing_or_nonpositive_records': len(g)-len(positive)})
            src = sorted(set(values(fg.get('source', pd.Series(dtype=str)))) |
                         set(values(g.get('source', pd.Series(dtype=str)))))
            for s in src:
                sources.append({'section': section, 'type': name, 'source': s, 'source_type': source_type(s)})
            mats = values(fg['material_family'])
            methods = values(fg.get('construction_method', pd.Series(dtype=str)))
            units = values(g.get('unit_system', pd.Series(dtype=str)))
            notes = ' '.join(values(g.get('notes', pd.Series(dtype=str)))).lower()
            caveats = []
            if geometry_flags:
                caveats.append("Geometry requires review: " + ", ".join(geometry_flags))
            if 'capacities intentionally left blank' in notes:
                caveats.append('Includes intrinsic-property-only records; capacities not supplied')
            if 'screening' in notes:
                caveats.append('Includes screening-level assumptions')
            rows.append({'Section': section, 'Type': name, 'Prevailing material': ', '.join(mats),
                         'Families': len(fg), 'Variants': len(g),
                         'Available geometric range': '; '.join(geom) or 'Not recorded',
                         'Source types': '; '.join(sorted({source_type(s) for s in src})) or 'Not recorded',
                         'Source strings': len(src), 'Construction methods': ', '.join(methods) or 'Not recorded',
                         'Applicability': applicability(fg, component), 'Unit systems': ', '.join(units),
                         'Caveats': '; '.join(caveats)})
            checks = {
                'Geometry': [x[0] for x in GEOMETRY[component]],
                'Material reference': [c for c in g if c.startswith('material_') and c.endswith('_id')],
                'Material quantity': [c for c in g if c.endswith('_volume')],
                'Source': ['source'], 'Span / height': ['max_span', 'beam_length', 'column_height', 'bay_width_default'],
                'Stored capacity': ['load_capacity', 'moment_capacity', 'shear_capacity', 'axial_capacity'],
            }
            metrics.append({'Row': key, **{k: float(present(g, cols).mean()*100) if len(g) else np.nan
                                          for k, cols in checks.items()}})
    table = pd.DataFrame(rows)
    table.to_csv(output_dir / 'data_coverage.csv', index=False)
    pd.DataFrame(issues, columns=['section', 'type', 'variant_id', 'field', 'raw_value', 'declared_unit', 'converted_m', 'reason']).to_csv(output_dir / 'geometry_review.csv', index=False)
    pd.DataFrame(ranges).to_csv(output_dir / 'geometric_ranges.csv', index=False)
    pd.DataFrame(sources).to_csv(output_dir / 'coverage_sources.csv', index=False)
    completeness = pd.DataFrame(metrics).set_index('Row')
    completeness.to_csv(output_dir / 'field_completeness.csv')
    count = table.assign(Row=table.Section + ' / ' + table.Type).pivot(index='Row', columns='Prevailing material', values='Variants').fillna(0)
    count = count.reindex(completeness.index)
    count.to_csv(output_dir / 'variant_heatmap.csv')
    for name, data, title, percent in [
        ('coverage_heatmap', count, 'Catalogue coverage — stored variants by material', False),
        ('completeness_heatmap', completeness, 'Recorded-field coverage — variants with ≥1 populated field in each group', True),
    ]:
        fig, ax = plt.subplots(figsize=(max(9, len(data.columns)*1.65), max(6, len(data)*.33+2)))
        array = data.to_numpy(dtype=float)
        norm = None if percent else LogNorm(vmin=1, vmax=max(2, np.nanmax(array)))
        plot = array if percent else np.ma.masked_where(array <= 0, array)
        cmap = plt.get_cmap('YlGnBu').copy(); cmap.set_bad('#eeeeee')
        im = ax.imshow(plot, aspect='auto', cmap=cmap, norm=norm,
                       **({'vmin': 0, 'vmax': 100} if percent else {}))
        ax.set_xticks(range(len(data.columns)), data.columns, rotation=25, ha='right')
        ax.set_yticks(range(len(data)), data.index, fontsize=8)
        ax.set_title(title, loc='left', pad=18, fontsize=12)
        for i in range(len(data)):
            for j in range(len(data.columns)):
                val = array[i,j]
                text = '—' if not np.isfinite(val) else (f'{val:.0f}%' if percent else f'{val:,.0f}')
                ax.text(j, i, text, ha='center', va='center', fontsize=7,
                        color='white' if np.isfinite(val) and ((percent and val>65) or (not percent and val>np.sqrt(norm.vmax))) else '#222222')
        for i in range(1, len(data)):
            if data.index[i].split(' / ')[0] != data.index[i-1].split(' / ')[0]:
                ax.axhline(i-.5, color='black', lw=1)
        fig.colorbar(im, ax=ax, shrink=.5, label='Populated records (%)' if percent else 'Stored variants (log scale)')
        fig.text(.01, .008, 'Catalogue coverage, not validation or code compliance. Counts include stored unit representations.', fontsize=8)
        fig.tight_layout(rect=(0,.025,1,1))
        for ext in ['png', 'pdf']:
            fig.savefig(output_dir / f'{name}.{ext}', dpi=220, bbox_inches='tight')
        plt.close(fig)
    description = '''Counts use unique stored family and variant IDs. Unit-converted representations are not deduplicated;
these are not counts of independent physical products or validation cases. Families with no variants remain in the table.
Geometry is converted to metres using each record's dimensional-unit metadata. Fields outside conservative review screens
are withheld for the entire subgroup and detailed in geometry_review.csv; these screens are not design limits. No units are guessed.
Ranges include positive finite values only;
min/max envelopes do not imply continuous availability or that all combinations exist. Default bay widths are assumptions.
Source types are heuristic classifications of source text, not assessments of evidence quality. Source-string counts are not
counts of independent documents. Applicability lists recorded metadata and the union of support flags within each group;
it is not a statement that every member supports every listed condition. Not recorded does not mean inapplicable.
Completeness is the percentage of variants with at least one nonblank value in the named field group (zero counts as populated).
Stored capacity availability is not capacity validation; geometry-only sections can be designed by downstream calculations.
The generic system_families/system_variants and flattened *_systems files are excluded to avoid double counting.
Materials and occupancies are separate reference tables, not structural families, and are excluded from these counts.
'''
    (output_dir / 'coverage_notes.txt').write_text(description + '\nInput totals:\n' + json.dumps(audits, indent=2) + '\n')
    style = 'body{font:14px system-ui;margin:32px;color:#172333}table{border-collapse:collapse}th,td{border:1px solid #d4dce4;padding:9px;text-align:left;vertical-align:top}th{background:#e7edf4;position:sticky;top:0}tr:nth-child(even){background:#f6f8fa}td{min-width:80px}pre{white-space:pre-wrap;max-width:1100px}img{max-width:1100px;width:100%}'
    (output_dir / 'data_coverage.html').write_text('<!doctype html><meta charset="utf-8"><title>EDCA data coverage</title><style>'+style+'</style><h1>EDCA data coverage</h1><p>Stored catalogue coverage; not a validation assessment.</p>'+table.to_html(index=False, escape=True)+'<h2>Interpretation</h2><pre>'+html.escape(description)+'</pre><img src="coverage_heatmap.png"><img src="completeness_heatmap.png">')
    # Write a compact paper table without optional pandas Styler/Jinja dependencies.
    paper_cols = ['Section', 'Type', 'Prevailing material', 'Families', 'Variants', 'Available geometric range']
    def tex_escape(value):
        replacements = {'&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#', '_': r'\_',
                        '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}',
                        '^': r'\textasciicircum{}', '\\': r'\textbackslash{}', '–': '--'}
        return ''.join(replacements.get(char, char) for char in str(value))
    lines = [r'% Requires \usepackage{longtable,array}; use landscape for this wide table.',
             r'\begin{longtable}{p{1.5cm}p{2.5cm}p{1.7cm}rrp{7cm}}', r'\hline',
             ' & '.join(map(tex_escape, paper_cols)) + r' \\ \hline', r'\endhead']
    lines += [' & '.join(map(tex_escape, row)) + r' \\' for row in table[paper_cols].itertuples(index=False, name=None)]
    lines += [r'\hline', r'\end{longtable}']
    (output_dir / 'data_coverage.tex').write_text('\n'.join(lines) + '\n')
    print(table[['Section','Type','Families','Variants']].to_string(index=False))
    print(f'\nOutputs: {output_dir.resolve()}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=ROOT/'inputs'/'canonical')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'outputs'/'data_coverage')
    args = parser.parse_args()
    generate(args.input_dir, args.output_dir)


if __name__ == '__main__':
    main()
