"""Auditable preliminary reinforcement allowances (not code provisions).

These values represent early-design allowances for bar layout, laps and
constructability.  They are not validation fits and are never embedded in a
resistance equation.
"""

BEAM_DETAILING_FACTOR = 1.30
COLUMN_DETAILING_FACTOR = 1.60
COLUMN_PRACTICAL_LONGITUDINAL_RATIO = 0.01
COLUMN_PRACTICAL_MINIMUM_BAR_AREA_MM2 = 804.0  # four 16 mm bars
COLUMN_LINK_TO_LONGITUDINAL_VOLUME_RATIO = 0.20

ASSUMPTION_LAYER = "early_design_engineering_assumptions"
CALIBRATED_TO_INDUSTRY_DATA = False

