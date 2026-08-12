"""EC3 plate-element classification for rolled symmetric UB sections.

SCI's export gives b, h, tw and tf but not root radii.  The resulting clear
widths deliberately ignore favourable root-radius reductions, making this a
conservative geometry-only classification for the diagnostic selector.
"""
from __future__ import annotations
import math
from typing import Mapping

def classify_ub(section: Mapping[str, float | str], fy_mpa: float = 355.) -> dict[str, float | str]:
    b=1000*float(section['width_m']); h=1000*float(section['depth_m']); tw=1000*float(section['web_thickness_m']); tf=1000*float(section['flange_thickness_m'])
    eps=math.sqrt(235/fy_mpa)
    flange_c=(b-tw)/2 # no root-radius deduction (conservative)
    web_c=h-2*tf
    fr=flange_c/tf; wr=web_c/tw
    def cls(x, limits): return next((str(i+1) for i,v in enumerate(limits) if x<=v),'4')
    fc=cls(fr,[9*eps,10*eps,14*eps]) # outstand compression flange, EC3 Table 5.2
    wc=cls(wr,[72*eps,83*eps,124*eps]) # internal web in major-axis bending, psi=-1
    return {'fy_mpa':fy_mpa,'epsilon':eps,'flange_outstand_mm':flange_c,'flange_slenderness':fr,
      'web_clear_depth_mm':web_c,'web_slenderness':wr,'flange_class':fc,'web_class':wc,
      'section_class':str(max(int(fc),int(wc))),'resistance_basis':'plastic' if max(int(fc),int(wc))<=2 else ('elastic' if max(int(fc),int(wc))==3 else 'exclude_class_4')}
