# Warneford column trace

Compared completed production outputs:

- pre-weekend: `outputs/final_summaries_6f2e913/warneford_6.6`
- post-weekend: `outputs/summaries/warneford_6.6`

There is no material column regression in these two production outputs. The
first different fields are the intentionally corrected RC capacity metadata:
`axial_design_capacity_kn=3781.684869565218` and
`axial_utilization=0.3612832499597142`. The selected 350x350 mm section,
169 positions, three supported levels, 1366.2594 kN demand, concrete and rebar
volumes, and aggregate masses are unchanged.

Accordingly, no Warneford-specific column correction is justified from the
available completed production outputs. A different claimed regression requires
the exact new output directory and its selected-row trace; it must not be
guessed from an accepted capacity-reporting change.
