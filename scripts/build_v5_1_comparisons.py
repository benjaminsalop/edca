"""Explicit reference ledger and deterministic V5.1 joins; no calibration.

Prepare the reference ledger without opening any new prediction. Build only
after the complete run manifest exists. All joins use observation_id plus an
exact case/assembly selector; rank determines the representative, not the join.
"""
from __future__ import annotations
import ast
import csv
import hashlib
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/validation_v5_1'
OLD = ROOT/'outputs/01a04d7e-5fd3-7180-b7cb-105cd44c60a8/compatibility_recovery'


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def num(x):
    try:
        n=float(x)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError): return None
def read_csv(p):
    if not p.exists() or not p.stat().st_size: return []
    with p.open(newline='', encoding='utf-8-sig') as f: return list(csv.DictReader(f))
def write_csv(p, rows):
    if not rows: return
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def dump(p, obj): p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def oid(parts): return 'V51-'+hashlib.sha256(json.dumps(parts,ensure_ascii=False).encode()).hexdigest()[:20]


def source_cells():
    # Reuse only the independent read-only XML reader, not an old builder.
    from zipfile import ZipFile
    from xml.etree import ElementTree as ET
    namespace=dict(ZipFile=ZipFile,ET=ET,re=re,NS={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'})
    tree=ast.parse((OLD/'analyze.py').read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='xlsx_values')
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<read-only-xlsx-reader>','exec'),namespace)
    return {n:namespace['xlsx_values'](ROOT/'inputs/reference_workbooks'/n) for n in (
        'Calibration_Industry.xlsx','Structural_Literature_Comparison_Long.xlsx','Warneford_Comparison.xlsx')}


def cell(refs, provenance):
    m=re.fullmatch(r'(.*?)·(.*?)!A(\d+)',str(provenance or ''))
    return refs.get(m[1],{}).get(m[2],{}).get(int(m[3]),{}) if m else {}


ALIASES={'Concrete':'concrete','Rebar':'rebar','Structural Steel':'steel','Timber':'timber',
         'PT Tendon':'pt','Metal Deck':'steel','Screed Topping':'screed'}


def fields_for(r):
    if r[23]: return str(r[23]).split('+')
    mat=ALIASES.get(r[6]); part=r[5]
    if not mat: return []
    if part=='Floor': return [f'floor_{mat}_mass_kg']
    if part=='Column': return [f'column_{mat}_mass_kg']
    if part=='Beam': return [f'primary_beam_{mat}_mass_kg',f'secondary_beam_{mat}_mass_kg']
    return []


def prepare():
    dest=OUT/'FROZEN_REFERENCE_LEDGER.json'
    if dest.exists(): raise RuntimeError('Reference ledger exists; never overwrite')
    old=json.loads((OLD/'recovery_data.json').read_text()); refs=source_cells()
    records=[]
    for original in old['rows']:
        r=(list(original)+[None]*25)[:25]
        ref=num(r[7]); fields=fields_for(r); reason=''; provenance=str(r[24] or '')
        c=cell(refs,provenance); source=r[0]; label=str(r[4] or '')
        if source=='Belizario':
            control=ROOT/f'setup/control_files/belizario/control_file_{r[2]}_PROVISIONAL.yaml'
            patterns={'Beams - concrete':r'concrete beams ([\d.]+) m3','Slabs - concrete':r', slabs ([\d.]+) m3',
                      'Columns - concrete':r', columns ([\d.]+) m3','Beams - rebar':r'rebar beams ([\d.]+) kg',
                      'Columns - rebar':r', columns ([\d.]+) kg','Slabs - rebar':r'implied slab rebar ([\d.]+) kg',
                      'Slabs - unbonded tendons':r'unbonded tendons ([\d.]+) kg'}
            m=re.search(patterns.get(label,r'(?!)'),control.read_text())
            if m: ref=float(m[1])*(2.4 if r[6]=='Concrete' else .001)
        elif ref is None and c and not label.upper().startswith('TOTAL'):
            ref=num(c.get('C'))
            if source=='Warneford' and ref is not None: ref*=3
        if r[19] in ('scope_excluded','coverage_only_out_of_scope') or r[5]=='Sub-component (not sized by EDCA)':
            reason='reference_scope_not_sized'
        if label.upper().startswith('TOTAL') or ' + TOTAL' in label:
            reason='overlapping_or_merged_total_not_independent'
        if source=='Hafez': reason='superseded_source_boundary_reconstruction'
        if source=='Hemmati/ADOHI': reason='whole_building_including_foundations_not_gravity_boundary'
        if source=='Zeitz': reason='bay_total_reference_normalization_requires_manual_confirmation'
        if source=='Liang' and label=='Floor CLT + Wall CLT': reason='superseded_floor_wall_merged_reference'
        if source=='Pierobon' and label=='Slabs and beams - reinforcement':
            # Preserve original C and G; choose C as the published total mass,
            # not the differently converted rebar-category helper G.
            ref=num(c.get('C')); fields=['floor_rebar_mass_kg','primary_beam_rebar_mass_kg','secondary_beam_rebar_mass_kg']
        if source=='Pierobon' and label=='Slabs and beams - concrete':
            fields=['floor_concrete_mass_kg','primary_beam_concrete_mass_kg','secondary_beam_concrete_mass_kg']
        if source=='Liang' and 'Post-and-beam' in label:
            m=ALIASES.get(r[6]); fields=[f'{p}_{m}_mass_kg' for p in ('primary_beam','secondary_beam','column')]
            ref=num(c.get('C'))
        record=dict(observation_id=oid([source,r[1],r[2],label,r[6],provenance]),source=source,project=r[1],case_id=r[2],
                    component=label,component_class=r[5],material=r[6],reference_t=ref,
                    inherited_reference_t=num(r[7]),reference_provenance=provenance,
                    reference_basis=r[15],transformation=r[16],fields=fields,prior_status=r[19],
                    pre_exclusion=reason,source_row=r,parents=[],
                    evidence_kind='hypothetical_cross_model' if source=='Belizario' else 'literature_or_design_case',
                    correlation_group=f'{r[2]}::{r[1]}::{r[6]}::{"+".join(fields)}',
                    grade='V5 corpus; not assigned a new A/B/C/D grade',frozen_v3_observation_id=None)
        records.append(record)
    # Hafez source C is concrete+rebar. G is the separate reinforcement mass.
    # Reconstruct distinct unchanged source observations; never sum totals into slabs.
    for p in old['projects']:
        if p['source']!='Hafez': continue
        raw={n:c for n,c in refs['Structural_Literature_Comparison_Long.xlsx']['Hafez'].items() if c.get('A')==p['project'] and not str(c.get('B','')).startswith('TOTAL') and num(c.get('C')) is not None and num(c.get('G')) is not None}
        for n,c in raw.items():
            label=str(c.get('B','')); base=next(r for r in records if r['source']=='Hafez' and r['project']==p['project'])
            for material in ('Concrete','Rebar'):
                v=num(c.get('G')) if material=='Rebar' else num(c.get('C'))-num(c.get('G'))
                part='Floor' if label.startswith('Story') else 'Beam' if label.startswith('Beam') else 'Column' if label.startswith('Columns') else 'Foundation'
                r=list(base['source_row']);r[4]=label+' — '+material.lower();r[5]=part;r[6]=material;r[23]=None
                provenance=f'Structural_Literature_Comparison_Long.xlsx·Hafez!'+(f'G{n}' if material=='Rebar' else f'C{n}-G{n}')
                rec={**base,'observation_id':oid(['Hafez',p['case'],provenance,material]),'component':r[4],
                     'component_class':part,'material':material,'reference_t':v,'inherited_reference_t':None,
                     'reference_provenance':provenance,'reference_basis':'building_total',
                     'transformation':'Source G (rebar) or C-G (concrete); source already includes stated storey multiplication',
                     'fields':fields_for(r),'pre_exclusion':'reference_scope_not_sized' if part=='Foundation' else '',
                     'source_row':r,'parents':[x['observation_id'] for x in records if x['source']=='Hafez' and x['project']==p['project'] and x['material']==material and f'!A{n}' in x['reference_provenance']]}
                records.append(rec)
    # Floor-only Liang source row replaces the inherited floor+wall merge.
    for base in list(records):
        if base['pre_exclusion']!='superseded_floor_wall_merged_reference': continue
        c=refs['Structural_Literature_Comparison_Long.xlsx']['Liang'][11]
        records.append({**base,'observation_id':oid(['Liang','floor-only','C11']),'component':'Floor CLT (wall excluded)',
                        'reference_t':num(c['C']),'inherited_reference_t':None,'reference_provenance':'Structural_Literature_Comparison_Long.xlsx·Liang!C11',
                        'pre_exclusion':'','fields':['floor_timber_mass_kg'],'parents':[base['observation_id']],
                        'transformation':'Unchanged source C11; do not include wall CLT C12'})
    # Approved floor+peripheral-band boundary, disjoint from column comparison.
    for p in old['projects']:
        if not (p['source']=='Hafez' and 'Flat slab' in p['project'] or p['source']=='Belizario' and re.search(r'2025 [EF]-',p['project'])): continue
        for material in ('Concrete','Rebar'):
            members=[r for r in records if r['source']==p['source'] and r['project']==p['project'] and r['material']==material and r['component_class'] in ('Floor','Beam') and not r['pre_exclusion']]
            if len(members)!=2 or any(r['reference_t'] is None for r in members): raise ValueError(('Invalid approved bundle',p['project'],material,len(members)))
            base=members[0]; parents=sorted(r['observation_id'] for r in members)
            for r in members: r['pre_exclusion']='constituent_of_scored_boundary_bundle'
            records.append({**base,'observation_id':oid(['bundle',parents]),'component':'Slab + peripheral band beams — '+material.lower(),
                            'component_class':'Floor bundle','reference_t':sum(r['reference_t'] for r in members),
                            'inherited_reference_t':None,'reference_provenance':' + '.join(r['reference_provenance'] for r in members),
                            'fields':[f'floor_{ALIASES[material]}_mass_kg'],'pre_exclusion':'','parents':parents,
                            'transformation':'Sum unchanged source slab and peripheral-beam quantities to the EDCA floor boundary'})
    # Attach old register metadata only for demonstrably identical coordinates
    # and quantities. Never pretend a newer literature row was frozen in V3.
    registers=[]
    for path in (ROOT/'inputs/validation').glob('*register*.csv'): registers+=read_csv(path)
    for r in records:
        m=re.fullmatch(r'(.*?)·(.*?)!A(\d+)',r['reference_provenance'])
        if not m: continue
        hits=[x for x in registers if x.get('reference_sheet')==m[2] and x.get('reference_cell') in (f'C{m[3]}',f'G{m[3]}')
              and num(x.get('reference_quantity'))==r['reference_t'] and str(x.get('material','')).lower()==str(r['material']).lower()]
        if len({x['observation_id'] for x in hits})==1:
            h=hits[0];r['frozen_v3_observation_id']=h['observation_id'];r['grade']=h['comparability_grade']
            r['correlation_group']=h['correlation_group_id']
            if h['comparability_grade'] in ('C','D') and not r['pre_exclusion']: r['pre_exclusion']='frozen_register_grade_'+h['comparability_grade']
            if h.get('expected_invariant_classification')=='true duplicate' and not r['pre_exclusion']: r['pre_exclusion']='frozen_register_true_duplicate'
    assert len({r['observation_id'] for r in records})==len(records)
    dump(dest,dict(created_utc=datetime.now(timezone.utc).isoformat(),rule='No new predictions opened in reference preparation',
                   source_sha256={str(ROOT/'inputs/reference_workbooks'/n):sha(ROOT/'inputs/reference_workbooks'/n) for n in refs},
                   records=records,project_specs=[{k:p.get(k) for k in ('source','project','case','spec')} for p in old['projects']],
                   prediction_only=[{k:p.get(k) for k in ('source','case','reason')} for p in old['prediction_only']]))
    print(json.dumps({'reference_ledger_records':len(records),'sha256':sha(dest)}))


def floor_kind(text):
    t=str(text or '').lower().replace('_',' ').replace('-',' ')
    groups=[('composite',['composite deck','comflor','smd','composite slab']),('hollowcore',['hollow','coreslab hc','flood hc']),
            ('doubletee',['double tee','durastress','dt10']),('pt',['pt flat','pt slab','pt flatplate','independent pt beam']),
            ('drop',['drop panel','drop slab','drop']),('waffle',['waffle','atex']),('twoway',['2 way','two way','twoway']),
            ('flat',['flat slab','flatplate','flat plate']),('solid',['solid slab','cip solid']),('clt',['clt','klh']),('timber',['timber floor','vlt'])]
    return next((key for key,terms in groups if any(term in t for term in terms)),'unknown')


def physical(r):
    fk=floor_kind(r.get('floor_family','')+' '+r.get('floor_variant',''))
    if fk=='unknown': fk=floor_kind(r.get('structural_class','').split(',')[0])
    def material(part):
        if part=='primary_beam' and not r.get('beam_variant'): return 'none'
        amounts={m:num(r.get(f'{part}_{m}_mass_kg')) or 0 for m in ('concrete','steel','timber')}
        return max(amounts,key=amounts.get) if max(amounts.values())>0 else 'unknown'
    return fk,material('primary_beam'),material('column')


def rank(r): return num(r.get('rank')) or num(r.get('rank_carbon')) or math.inf
def eligible(r): return rank(r)<math.inf and str(r.get('eligible_for_ranking','True')).lower() not in ('false','0') and str(r.get('assembly_complete','True')).lower() not in ('false','0')
def metrics(rows):
    rr=[r for r in rows if r['status']=='comparable']
    if not rr: return dict(observations=0,cases=0,sources=0,observation_mdape=None,case_balanced_error=None,source_balanced_error=None,signed_bias=None,within_20=None)
    med=lambda r:statistics.median(x['ape'] for x in r)
    return dict(observations=len(rr),cases=len({r['case_id'] for r in rr}),sources=len({r['source'] for r in rr}),
                observation_mdape=med(rr),case_balanced_error=statistics.fmean(med([r for r in rr if r['case_id']==c]) for c in sorted({r['case_id'] for r in rr})),
                source_balanced_error=statistics.fmean(med([r for r in rr if r['source']==c]) for c in sorted({r['source'] for r in rr})),
                signed_bias=statistics.fmean(r['signed_error'] for r in rr),within_20=statistics.fmean(r['ape']<=.2 for r in rr))


def build():
    ledger=json.loads((OUT/'FROZEN_REFERENCE_LEDGER.json').read_text())
    manifest=json.loads((OUT/'RAW_RUN_MANIFEST.json').read_text())
    freeze=json.loads((OUT/'PRE_RUN_FREEZE.json').read_text())
    for name,h in freeze['sha256'].items():
        if sha(ROOT/name)!=h: raise ValueError('Frozen input changed: '+name)
    runs={r['case']:r for r in manifest['cases']};cache={};projects=[];candidates=[];selections={}
    for case,r in runs.items():
        if r['exit_status']!=0: raise RuntimeError('Incomplete case '+case)
        path=f'outputs/validation_v5_1/raw_runs/{case}/summary_assemblies_ranked_mass.csv'
        if r['summary_exists']:
            if sha(ROOT/path)!=r['summary_sha256']: raise ValueError('Output hash mismatch '+case)
            cache[case]=read_csv(ROOT/path)
        else: cache[case]=[]
    for p in ledger['project_specs']:
        spec=list(p['spec'])
        if p['source']=='Hawkins' and 'Concrete' in p['project']: spec=['flat','none','concrete']
        rr=cache[p['case']];found=sorted([r for r in rr if eligible(r) and physical(r)==tuple(spec)],key=lambda r:(rank(r),str(r['assembly_id'])))
        selected=found[0] if found else None
        reason='Physical floor/beam/column tuple; minimum production rank then assembly ID; no reference quantity used.' if found else 'Analytical coverage: no eligible exact physical tuple '+ '/'.join(spec)+'. Present: '+('; '.join(sorted({'/'.join(physical(r)) for r in rr})) or 'no completed ranked assemblies')
        path=f"outputs/validation_v5_1/raw_runs/{p['case']}/summary_assemblies_ranked_mass.csv"
        for r in rr:
            candidates.append(dict(source=p['source'],project=p['project'],case_id=p['case'],path=path,
                assembly_id=r.get('assembly_id'),rank=rank(r) if rank(r)<math.inf else None,typology=r.get('structural_class'),
                physical='/'.join(physical(r)),floor_variant=r.get('floor_variant'),beam_variant=r.get('beam_variant'),secondary_beam_variant=r.get('secondary_beam_variant'),
                column_variant=r.get('column_variant'),compatible=physical(r)==tuple(spec),eligible=eligible(r),selected=r is selected))
        projects.append({**p,'spec':spec,'selected':selected,'candidate_count':len(found),'current_rows':len(rr),'current_path':path,'reason':reason})
        selections[(p['source'],p['project'])]=projects[-1]
    observations=[];crosswalk=[];seen=set();leak_scope=[]
    for item in ledger['records']:
        rec={k:v for k,v in item.items() if k!='source_row'};p=selections[(rec['source'],rec['project'])];selected=p['selected'];fields=rec['fields']
        reason=rec['pre_exclusion'];status=reason or 'pending'
        ref=rec['reference_t'];prediction=None
        if not reason:
            if ref is None: reason='reference_quantity_missing'
            elif ref<=0: reason='zero_reference_not_ape_denominator'
            elif selected is None: reason='analytical_coverage_no_equivalent_ranked_assembly'
            elif not fields: reason='reference_boundary_unresolved'
            elif str(selected.get('floor_variant','')).startswith('aci_rc_flatplate_punch_'):
                reason='leakage_excluded_rc_punching_domain'
            elif ('column_steel_mass_kg' in fields or 'total_structural_steel_mass_kg' in fields or 'total_steel_mass_kg' in fields or 'total_material_mass_kg' in fields) and (num(selected.get('column_steel_mass_kg')) or 0)>0:
                reason='leakage_excluded_steel_column_selection'
            else:
                vv=[num(selected.get(f)) for f in fields]
                if any(v is None for v in vv): reason='analytical_quantity_missing'
                elif sum(vv)<=0: reason='analytical_nonpositive_required_material'
                else: prediction=sum(vv)/1000
        if not reason:
            key=(rec['case_id'],rec['project'],tuple(sorted(fields)))
            if key in seen: reason='duplicate_prediction_boundary'
            else: seen.add(key)
        status=reason or 'comparable'
        if reason: prediction=None
        selector={k:selected.get(k,'') for k in ('assembly_id','floor_variant','beam_variant','secondary_beam_variant','column_variant')} if selected else {}
        rec.update(status=status,reason=(p['reason'] if status=='analytical_coverage_no_equivalent_ranked_assembly' else status),
                   prediction_t=prediction,difference_t=prediction-ref if prediction is not None else None,
                   signed_error=(prediction-ref)/ref if prediction is not None else None,
                   ape=abs((prediction-ref)/ref) if prediction is not None else None,
                   normalization_area_m2=num(selected.get('normalization_area_m2') or selected.get('gfa_m2')) if selected else None,
                   output_file=p['current_path'],assembly_selector=selector,assembly_id=selected.get('assembly_id') if selected else None,
                   rank=rank(selected) if selected else None,structural_system=selected.get('structural_class') if selected else '/'.join(p['spec']))
        observations.append(rec)
        crosswalk.append(dict(observation_id=rec['observation_id'],case_id=rec['case_id'],assembly_selector_json=json.dumps(selector,sort_keys=True),
                              output_file=p['current_path'],output_fields='+'.join(fields),mapping_status=status,
                              reference_provenance=rec['reference_provenance'],evidence=p['reason']+' '+rec['transformation'] if rec['transformation'] else p['reason']))
        if status.startswith('leakage_excluded'):
            leak_scope.append(dict(case_id=rec['case_id'],observation_id=rec['observation_id'],selected_assembly=rec['assembly_id'],
                                   beam_variant=selected.get('beam_variant'),generated_candidate=selected.get('floor_variant'),affected_quantity='+'.join(fields),disposition=status))
    strata=[]
    for field in ('source','case_id','material','structural_system','evidence_kind'):
        for value in sorted({str(r[field]) for r in observations}):
            rr=[r for r in observations if str(r[field])==value];strata.append(dict(group_type=field,group=value,**metrics(rr)))
    result=dict(headline=metrics(observations),ledger_records=len(observations),original_reference_rows=856,
                active_reference_boundaries=sum(not r['pre_exclusion'] for r in observations),cases_run=len(runs),
                exclusions=dict(Counter(r['status'] for r in observations if r['status']!='comparable')),
                material_and_system=strata,reference_ledger_sha256=sha(OUT/'FROZEN_REFERENCE_LEDGER.json'),run_manifest_sha256=sha(OUT/'RAW_RUN_MANIFEST.json'))
    dump(OUT/'RAW_ANALYTICAL_METRICS.json',result)
    dump(OUT/'COMPARISON_DATA.json',dict(observations=observations,projects=projects,candidates=candidates,prediction_only=ledger['prediction_only'],metrics=result))
    write_csv(OUT/'observation_crosswalk_v5_1.csv',crosswalk)
    write_csv(OUT/'RAW_COMPARISONS.csv',[{k:(json.dumps(v,sort_keys=True) if isinstance(v,(list,dict)) else v) for k,v in r.items()} for r in observations])
    write_csv(OUT/'LEAKAGE_EXCLUDED_COMPARISONS.csv',leak_scope)
    write_csv(OUT/'CANDIDATE_ASSEMBLY_AUDIT.csv',candidates)
    print(json.dumps(result['headline'],indent=2))


if __name__=='__main__':
    prepare() if '--prepare-references' in sys.argv else build()
