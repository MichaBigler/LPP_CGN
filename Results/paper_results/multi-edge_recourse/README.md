# Restricted Operational Recourse

These results correspond to Section 5.2.5 and Table 6 of the paper. The experiments investigate the consequences of making frequency replanning, line rerouting, or both unavailable after a disruption. Passenger rerouting remains available throughout.

## Implementation

Rather than explicitly fixing the corresponding recourse decisions to zero, the experiments assign very large cost coefficients to discourage them:
- No frequency replanning: cost_repl_freq = 5000000.
- No line rerouting: cost_repl_line = 200000.
- No operational recourse: both cost coefficients are increased to those values.

These coefficients are finite penalties, not hard constraints. Consequently, the optimisation solver can formally return a feasible (even OPTIMAL) solution that still uses a penalised recourse action and pays the very high cost.

## Interpretation of feasibility
For the analysis, any solution that still uses a recourse action intended to be switched off is classified as infeasible under that recourse restriction. This is an operational interpretation, not the solver's mathematical feasibility status. In particular, a nominal or expected-value plan that can only be operated after making such an adjustment is not regarded as feasible without that recourse, even if the penalised model produces an OPTIMAL result.

The stochastic (integrated) and perfect-information (wait_and_see) solutions used for the objective comparisons in Table 6 do not use the recourse actions penalised in their respective experiments. Their reported objective increases therefore represent solutions respecting the intended restrictions.

The final column of Table 6 instead reports the probability that the nominal line concept violates the disrupted infrastructure capacities if its planned frequencies are left unchanged. Those cases are classified as infeasible without operational replanning, irrespective of whether the penalised optimisation could restore feasibility by making an expensive adjustment.
