# Line Planning Problem with Stochastic Infrastructure Capacity Reductions

This repository contains the Python implementation, input data, and computational results accompanying the paper *Line Planning Problem with Stochastic Infrastructure Capacity Reductions*.

The paper investigates public transport line planning under uncertain infrastructure capacity reductions using a two-stage stochastic optimisation model.

## Computational Results

The results reported in the paper are collected in [`Results/paper_results/`](Results/paper_results/).

The subfolders are organised according to the analyses presented in the paper, including single-edge disruptions, multi-edge disruptions, operational recourse, sensitivity analyses, and computational runtimes.

The README within `paper_results` provides a detailed overview of the experiments and their correspondence to the paper's tables and figures.

## Input Data

The computational experiments use the publicly available Sioux Falls network from the LinTim project, considering the 55 origin–destination pairs with the highest passenger demand.

The input data, including infrastructure disruption scenarios and their probabilities, are located in `Data/SiouxFalls/` and its `generated/` subfolder.

## Computational Setup

The optimisation models were implemented in Python and solved using **Gurobi 13.0.2**, with the following settings:

- **Hardware:** 16 physical CPU cores
- **Python:** 3.12.10
- **Solver threads:** 32
- **Relative MIP optimality gap tolerance:** \(10^{-5}\)

A valid Gurobi licence is required to execute the optimisation models. The experiments can be executed by running `run.py` in a Python environment with the required dependencies installed.
Before execution, the configuration file in the Data folder must be adjusted to specify the desired experiment settings.

For the computational runtime analysis, each instance was solved five times. The corresponding measurements are available in `Results/paper_results/`.

## Licence

The code is provided for academic reproducibility purposes.
See the [LICENSE](LICENSE) file for the applicable usage conditions.
