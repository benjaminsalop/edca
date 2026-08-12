# Authoritative metric population

Official metrics and any future fitting must consume `AUTHORITATIVE_VALIDATION_POPULATION.csv`, never re-decide exclusions. Fields `included_in_metrics`, `included_in_fitting`, and `included_in_cross_validation` are the only eligibility gates. Derived option totals remain visible as consistency checks, but cannot enter metrics or fitting when their component rows are separately observed.
