"""Dimensionally reconstruct literal Warneford secondary-steel observations.

This is a scope audit only: it preserves literal values and labels unavailable
packages rather than inventing perimeter/support steel.
"""
from __future__ import annotations
from pathlib import Path
import argparse
import pandas as pd

AREA=5690.; FLOORS=3
REF={('Composite',6.6):840.,('Composite',7.5):1064.862,('Composite',9.):1367.488,
     ('Hollowcore',6.6):1008.,('Hollowcore',7.5):1014.208,('Hollowcore',9.):1179.390,
     ('CLT',6.6):1380.,('CLT',7.5):2021.694,('CLT',9.):2841.930}
HIST={('Composite',6.6):270.4,('Composite',7.5):237.9,('Composite',9.):425.2,
      ('Hollowcore',6.6):270.4,('Hollowcore',7.5):237.9,('Hollowcore',9.):425.2,
      ('CLT',6.6):405.7,('CLT',7.5):475.9,('CLT',9.):708.7}
def main():
 p=argparse.ArgumentParser();p.add_argument('--sweep',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 s=pd.read_csv(a.sweep); rows=[]
 for key,ref_t in REF.items():
  family,grid=key; # S6 densest = greatest actual line count available
  d=s[(s.family==family)&(s.nominal_span_m==grid)&(s.rule_set=='S6')].sort_values('lines').iloc[-1]
  ref_kg=ref_t*1000; kg_floor=ref_kg/FLOORS; length=d.physical_length_m_per_floor; kgm=d.mean_kg_m
  implied_length=kg_floor/kgm
  rows.append({'family':family,'nominal_grid_m':grid,'reference_t_3_floors':ref_t,
   'reference_t_per_floor':ref_t/FLOORS,'reference_kg_m2_per_floor':kg_floor/AREA,
   'historical_normalized_t_3_floors':HIST[key],'historical_ratio_to_literal':HIST[key]/ref_t,
   'package_a_s6_dense_t_3_floors':d.total_mass_kg/1000,'package_a_s6_dense_length_m_per_floor':length,
   'package_a_s6_dense_mean_kg_m':kgm,'package_a_error_pct':100*(d.total_mass_kg/ref_kg-1),
   'implied_length_m_per_floor_at_package_a_kgm':implied_length,
   'implied_average_kg_m_at_package_a_length':kg_floor/length,
   'implied_interior_lines_per_bay_at_package_a_kgm':implied_length*grid/AREA,
   'package_b_product_support_status':'not_generated: catalog lacks directional/boundary support metadata',
   'package_c_all_floor_beams_status':'unavailable: frozen selected primary-beam member geometry not in diagnostic takeoff',
   'package_d_gravity_ex_columns_status':'unavailable: scope needs independently reconstructed primary/support geometry'})
 a.out.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(a.out,index=False)
if __name__=='__main__':main()
