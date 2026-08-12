"""Prepare, but never overwrite, a scope-aware Warneford validation proposal."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
CELLS={('Composite',6.6):'6.6x6.6!C36',('Composite',7.5):'6.6x7.5!C36',('Composite',9.):'6.6x9.0!C36',
 ('Hollowcore',6.6):'6.6x6.6!C45',('Hollowcore',7.5):'6.6x7.5!C45',('Hollowcore',9.):'6.6x9.0!C45',
 ('CLT',6.6):'6.6x6.6!C51',('CLT',7.5):'6.6x7.5!C51',('CLT',9.):'6.6x9.0!C51'}
def main():
 p=argparse.ArgumentParser();p.add_argument('--packages',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();x=pd.read_csv(a.packages)
 rows=[]
 for (fam,g),d in x.groupby(['family','nominal_grid_m']):
  d=d.set_index('package'); recommended=d.loc[d.closest_package.iloc[0]]
  ratio=recommended.literal_package_ratio
  rows.append({'family':fam,'nominal_grid_m':g,'source_cell':CELLS[fam,g],'source_label':'Secondary steel beam','source_unit_basis':'C column: t per level; user comparison target: three levels',
   'literal_t_3_floors':recommended.literal_kg_3_floors/1000,'currently_compared_edca':'secondary beam steel only (normalized released assembly)',
   'recommended_edca_package':recommended.name,'recommended_package_components':recommended.components,
   'recommended_package_t_3_floors':recommended.mass_kg_3_floors/1000,'literal_package_ratio':ratio,'remaining_error_pct':100*(1/ratio-1),
   'comparability_classification':'Comparable to a broader EDCA package; source scope remains insufficient for direct validation' if ratio<=1.65 else 'Irreconcilable from disclosed source at component level',
   'uncertainty_note':'No formula precedents; literal requires 1.33--2.42 times closest existing broader package. Do not report as secondary-member design error.'})
 a.out.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(a.out,index=False)
if __name__=='__main__':main()
