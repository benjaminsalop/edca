"""Reconstruct Packages A--D from frozen Warneford assembly summaries only."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

AREA=5690.; FLOORS=3
FAMILY_CLASS={'Composite':'Composite Deck Floor','Hollowcore':'Precast Hollowcore Floor','CLT':'Timber CLT Floor'}
REF={('Composite',6.6):840.,('Composite',7.5):1064.862,('Composite',9.):1367.488,('Hollowcore',6.6):1008.,('Hollowcore',7.5):1014.208,('Hollowcore',9.):1179.390,('CLT',6.6):1380.,('CLT',7.5):2021.694,('CLT',9.):2841.930}
def main():
 p=argparse.ArgumentParser();p.add_argument('--frozen-root',type=Path,required=True);p.add_argument('--scope-audit',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 dense=pd.read_csv(a.scope_audit).set_index(['family','nominal_grid_m']);out=[]
 for grid in (6.6,7.5,9.):
  x=pd.read_csv(a.frozen_root/f'warneford_{grid:.1f}'/'summary_assemblies_ranked_mass.csv',low_memory=False)
  for fam,klass in FAMILY_CLASS.items():
   candidates=x[x.structural_class.fillna('').str.startswith(klass)]
   # The same floor family also appears with RC/timber/no-beam alternatives.
   # Package C uses the released all-steel primary+secondary assembly only.
   candidates=candidates[candidates.structural_class.str.contains('Steel Primary Beams, Steel Secondary Beams', na=False)]
   row=candidates.iloc[0]; ref=REF[fam,grid]*1000
   secondary=float(row.secondary_beam_steel_mass_kg); primary=float(row.primary_beam_steel_mass_kg); deck=float(row.floor_steel_mass_kg); lateral=float(row.lateral_steel_mass_kg)
   # Package D is every existing non-column steel gravity category.  Floor
   # steel is named separately, because it is deck/product steel, not a beam.
   C=secondary+primary; D=C+deck
   da=dense.loc[fam,grid]
   packages={'A':secondary,'A_S':float(da.package_a_s6_dense_t_3_floors)*1000,'C':C,'D':D}
   closest=min(packages,key=lambda k:abs(1-packages[k]/ref))
   for package,mass in packages.items(): out.append({'family':fam,'nominal_grid_m':grid,'package':package,'mass_kg_3_floors':mass,'t_per_floor':mass/FLOORS/1000,'kg_m2_per_floor':mass/FLOORS/AREA,'literal_kg_3_floors':ref,'literal_difference_kg':ref-mass,'literal_package_ratio':ref/mass if mass else float('inf'),'closest_package':closest,'secondary_kg':secondary,'primary_kg':primary,'floor_deck_steel_kg':deck,'lateral_steel_kg':lateral,'components':{'A':'secondary beam only (frozen normalized takeoff)','A_S':'explicit interior secondary S6 dense mechanics','C':'primary + secondary beams','D':'primary + secondary beams + floor deck steel'}[package]})
 a.out.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(out).to_csv(a.out,index=False)
if __name__=='__main__':main()
