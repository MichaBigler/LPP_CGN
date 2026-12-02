# Results accompanying the paper

This folder contains the computational results reported in
"Line Planning Problem with Stochastic Infrastructure
Capacity Reductions".

The results are organised by experiment type.

## Single-edge disruptions (Section 5.1)

- `single-edge/`: Individual-edge disruption analysis at the reference first-stage weight, $\lambda = 0.75$; supports Figures 3–5 and Table 2.
- `single-edge_lambda/`: Additional single-edge experiments at $\lambda = 0.25$ and $0.50$ for the ranking sensitivity analysis (Appendix C.1, Figure 8).

## Multi-edge disruptions (Section 5.2)

- `multi-edge/`: Main corridor, hub and dispersed experiments; supports the benchmark analysis and cost decomposition (Table 4 and Figure 6).
- `multi-edge_cost-sensitivity/`: Replanning-cost sensitivity experiments (Section 5.2.6 and Appendix C.2, Table 7).
- `multi-edge_interaction/`: Separate and simultaneous disruptions, and the value of knowing the affected-edge set (Section 5.2.4; Tables 5, 8 and 9; Appendix D).
- `multi-edge_recourse/`: Experiments with restricted operational adjustment (Section 5.2.5, Table 6). See the additional README in this folder for the penalty-based implementation and infeasibility interpretation.

## Runtime experiments (Appendix B, Figure 7)

The runtime results are distributed across
`multi-edge_runtime1/`, `multi-edge_runtime2/`, and
`multi-edge_runtime3/`.

The computing server terminated running processes during
its scheduled weekly shutdown, so some experiment batches
had to be restarted.

Figure 7 uses five complete repetitions for each disruption
case. Each repetition consists of 15 consecutive runs,
covering the first-stage weights from 0 to 1.

## Structure of the result files

Each experiment folder contains summary files such as
`base_log.csv`, `bounds_summary.csv`, and
`cost_breakdown.csv`.

Individual run outputs are stored in `row_NNN/`,
where NNN corresponds to the run number in
`run_group_id` (for example, `g_011` corresponds
to `row_011/`).

For the multi-edge experiments, the scenario IDs are:
- 1428: Corridor case
- 716: Hub case
- 2030: Dispersed case

## Notes

The results were generated using the computational code
provided in this repository. The folder names have been
adapted for clarity; the underlying experimental results
have not been modified.
