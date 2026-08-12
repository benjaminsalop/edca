"""Write the section-by-section EC3 classification ledger for the SCI UB set."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from scripts.core.secondary_member_classification import classify_ub
def main():
 p=argparse.ArgumentParser();p.add_argument('--properties',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 x=pd.read_csv(a.properties); c=pd.DataFrame([classify_ub(r) for r in x.to_dict('records')]); out=pd.concat([x[['ub_designation','mass_kg_m','width_m','depth_m','web_thickness_m','flange_thickness_m','wel_y_m3','wpl_y_m3']],c],axis=1);a.out.parent.mkdir(parents=True,exist_ok=True);out.to_csv(a.out,index=False)
if __name__=='__main__':main()
