"""Non-production composite wet-stage + EC3 LTB member result sweep.

Sources: S350_normal_weight_3 concrete volume (0.09616667 m3/m2), S350
deck steel volume (0.00127771 m3/m2), 24 kN/m3 wet concrete and the existing
EC4 0.75 kPa construction allowance. C3 models closely spaced temporary
props carrying wet concrete plus construction live load; deck and beam
self-weight remain on each steel secondary, and props do not shorten its
beam span (a deliberately conservative load-allocation sensitivity).
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from scripts.build_serviceability_member_results import RULES
from scripts.core.secondary_member_serviceability import evaluate_member
from scripts.core.secondary_member_ltb import ltb_check

DECK_KPA = .00127771 * 7850 * 9.81 / 1000
WET_KPA = .09616667 * 24
QI_KPA = .75
C = {"C0": None, "C1": (DECK_KPA+WET_KPA,QI_KPA,False), "C2": (DECK_KPA+WET_KPA,QI_KPA,True),
     "C3": (DECK_KPA,0.,True)}
R = {"R0": None, "R1": "full", "R2": 1.5, "R3": "full", "R4": None}

def passing(section, row, cstage, rname):
    final=evaluate_member(section=section,span_m=row.span_m,tributary_m=row.tributary_width_m,
      permanent_kpa=row.permanent_area_kpa,imposed_kpa=row.imposed_area_kpa)
    req=RULES[row.rule_set]
    if not(final['moment_util']<=1 and final['shear_util']<=1 and all(final[k]<=1 for k in req)): return None
    wet=C[cstage]
    c={}
    if wet:
      g,q,defl=wet; cr=evaluate_member(section=section,span_m=row.span_m,tributary_m=row.tributary_width_m,
        permanent_kpa=row.permanent_area_kpa,imposed_kpa=row.imposed_area_kpa,
        construction_permanent_kpa=g,construction_imposed_kpa=q)
      c=cr
      if cr['construction_moment_util']>1 or cr['construction_shear_util']>1: return None
      if defl and cr['construction_total_l250_util']>1: return None
    # R0 is explicitly no LTB; R4 continuous restraint; R1/R3 same physical span but named differently.
    ub=None if rname in {'R0','R4'} else (row.span_m if R[rname]=='full' else float(R[rname]))
    ltb=ltb_check(section,unbraced_length_m=ub)
    # LTB is a construction-stage check.  C0 has no separately defined
    # construction load, so its bare-steel/final-action comparison is retained
    # only as a clearly labelled counterfactual. C1-C3 use their actual wet or
    # propped construction ULS moment, never the final-stage floor demand.
    ltb_demand = final['moment_ed_knm'] if cstage == 'C0' else cr['construction_uls_line_kn_m'] * row.span_m**2 / 8
    if rname not in {'R0','R4'} and ltb_demand/ltb['ltb_resistance_knm']>1: return None
    return final,c,ltb,ltb_demand

def build(members, props):
    sections=props.sort_values('mass_kg_m').to_dict('records'); out=[]
    source=members[(members.family=='Composite') & members.rule_set.isin(['S0','S5','S6'])]
    keys=['family','nominal_span_m','layout_id','lines','rule_set']
    for _,grp in source.groupby(keys,sort=True):
      for cstage in C:
       for rname in R:
        for row in grp.itertuples(index=False):
          ans=next((x for s in sections if (x:=passing(s,row,cstage,rname))),None)
          if ans is None: raise RuntimeError((row.member_id,cstage,rname))
          final,cr,ltb,ltb_demand=ans; s=next(s for s in sections if s['ub_designation']==final['section'])
          wet=C[cstage]; cg=0 if not wet else wet[0]*row.tributary_width_m; cq=0 if not wet else wet[1]*row.tributary_width_m
          out.append({**row._asdict(),'construction_stage':cstage,'restraint_scenario':rname,
            'construction_tributary_width_m':row.tributary_width_m,'deck_load_kpa':DECK_KPA,'wet_concrete_load_kpa':WET_KPA,
            'construction_imposed_kpa':QI_KPA,'deck_line_kn_m':DECK_KPA*row.tributary_width_m,
            'wet_concrete_line_kn_m':WET_KPA*row.tributary_width_m,'construction_imposed_line_kn_m':QI_KPA*row.tributary_width_m,
            'construction_remaining_area_load_kpa':0 if not wet else wet[0],'construction_line_load_kn_m':(cr.get('construction_g_line_kn_m',0)+cr.get('construction_q_line_kn_m',0)),
            'construction_moment_util':cr.get('construction_moment_util',0),'construction_shear_util':cr.get('construction_shear_util',0),
            'construction_deflection_mm':cr.get('construction_deflection_mm',0),'construction_l180_util':0 if not cr else cr['construction_deflection_mm']/(row.span_m*1000/180),
            'construction_l240_util':0 if not cr else cr['construction_deflection_mm']/(row.span_m*1000/240),
            'construction_l300_util':0 if not cr else cr['construction_deflection_mm']/(row.span_m*1000/300),
            'selected_section_construction_ltb':final['section'],'section_mass_kg_m_construction_ltb':s['mass_kg_m'],
            'ltb_stage':'final_action_counterfactual' if cstage=='C0' else 'construction_stage',
            'ltb_moment_ed_knm':ltb_demand,
            'ltb_util':0 if rname in {'R0','R4'} else ltb_demand/ltb['ltb_resistance_knm'],
            **ltb,'physical_member_mass_kg_construction_ltb':s['mass_kg_m']*row.member_length_m})
    return pd.DataFrame(out)

def aggregate(x):
 keys=['family','nominal_span_m','layout_id','lines','rule_set','construction_stage','restraint_scenario']
 return x.groupby(keys).agg(physical_members_per_floor=('member_id','size'),direct_length_m_per_floor=('member_length_m','sum'),
  total_mass_kg=('physical_member_mass_kg_construction_ltb',lambda z:z.sum()*3),average_kg_m=('section_mass_kg_m_construction_ltb','mean'),
  max_construction_l300_util=('construction_l300_util','max'),max_ltb_util=('ltb_util','max')).reset_index()
def main():
 p=argparse.ArgumentParser();p.add_argument('--members',type=Path,required=True);p.add_argument('--properties',type=Path,required=True);p.add_argument('--detailed-out',type=Path,required=True);p.add_argument('--aggregate-out',type=Path,required=True);a=p.parse_args()
 cols=['ub_designation','mass_kg_m','iy_m4','iz_m4','it_m4','iw_m6','wel_y_m3','wpl_y_m3','width_m','depth_m','web_thickness_m','flange_thickness_m']
 x=build(pd.read_csv(a.members),pd.read_csv(a.properties)[cols]);a.detailed_out.parent.mkdir(parents=True,exist_ok=True);x.to_csv(a.detailed_out,index=False);aggregate(x).to_csv(a.aggregate_out,index=False)
if __name__=='__main__':main()
