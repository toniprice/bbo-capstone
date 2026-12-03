# Data management strategy

Last updated: 09/11/2026

## Context

*High-level requirements:*

- Be able to establish, for documentation purposes, which model was used for fitting at each iteration (including its metadata), and what the fitted model was.
- Be able to reconstruct the data available at each iteration, including next suggestions and objective evaluations, for (inter alia) visualising how the posterior and acquisition function evolve.

Note that this does *not* imply exact reproducibility (i.e., refitting from the original settings) as this would require a more complex persistence strategy - including, but not limited to, preserving software versions and optimiser settings. See [Experiment Management](#a-side-note-about-experiment-management).

*Approach:* \
Store the observations in a cumulative dataset, with an iteration number identifying when each observation was obtained. Also store optimisation metadata.

## Terminology

### Budget

The *budget* (evaluation budget) is the maximum total number of times you are allowed to query or evaluate the objective (black-box) function.

- *Total evaluation budget:* Includes the initial observations and all subsequent evaluations.
- *Additional evaluation budget:* Counts only the new evaluations performed by BO.

For example,

| Measure                    | Value |
| -------------------------- | ----- |
| Initial evaluations        | 10    |
| Additional BO evaluations* | 20    |
| Total evaluations          | 30    |

\* Corresponds to BO iterations, see the [definitiion of Iteration](#iteration).

A suitable variable name for this could be `max_new_evals`.

*Note:* \
In practice, budgets can also be expressed in terms of time, money or other resources rather than simply the number of evaluations.

### Iteration

A *BO iteration* is one proposal/evaluation cycle. The supplied initial dataset is the starting state, numbered 0; it is not itself a BO iteration. BO iterations are numbered from 1:

1. Fit a GP using the initial observations and all completed observations from earlier BO iterations.
2. Use an acquisition function to suggest the next input.
3. Evaluate the black-box function at that input.
4. Once the output is available, add the input/output pair to the observation history with the current BO iteration number.

Thus, BO iteration 1 fits on dataset state 0 and proposes the first new evaluation. When that evaluation completes, the resulting dataset is state 1. Iteration 2 fits using all observations through state 1, and so on. If an evaluation is pending, it is recorded in the optimisation history but is not yet part of the observations.

## Data spec

Distinguish between:

- **Observation history**: The inputs evaluated, their corresponding outputs and the iteration in which they were obtained.
- **Optimisation history**: Information about the fitted GP, acquisition function and suggested next evaluation at each iteration.

*Guiding principle:*

Keep the observation history as the authoritative record of evaluations, and keep the GP metadata, acquisition-function history and configuation choices separately.

***Iteration numbering:***

- **iteration = 0**: Original, supplied observations (dataset state 0).
- **BO iteration = $k$**: Fit using observations through state $k-1$, then suggest/evaluate one new input.
- A completed evaluation from BO iteration $k$ is added to the observation history with **iteration = $k$**, producing dataset state $k$.

*Notes:*

- Original numerical precision must be preserved.
- Initial observations all belong to dataset state 0 ('iteration 0').
- The first GP fit uses state 0 and makes proposal 1; it is not itself numbered as iteration 0.

- *observations.csv*: Complete history of inputs and outputs (including objective function evaluations)
- *iterations.csv*: Progression of the optimisation, i.e., what the BO iteration recommended in each iteration
- *iteration_nnn.json*: (per-iteration) Model configuration and metadata for model fit
- *timestamps.csv*: Timestamps (e.g. for evaluation completion time)

### Distinction between model configuration and metadata

|                 | Configuration                                                         | Metadata                                                                |
| --------------- | --------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| Purpose         | Describes how the model should be constructed and fitted              | Describes the model or fitting process                                  |
| Examples        | Kernel type, length-scale bounds, `alpha`, `normalize_y`, random seed | Fitted kernel parameters, log-marginal likelihood, convergence warnings |
| When determined | Before fitting                                                        | Usually during or after fitting                                         |
| Used for        | Documenting the model choices                                         | Examining, comparing and auditing fitted models                         |

### Implementation

Original data:

```text
src/
└── bbo/
    └── initial_data/
        ├── function_1/
        │   ├── initial_inputs.npy
        │   └── initial_outputs.npy
        ├── function_2/
        │   ├── initial_inputs.npy
        │   └── initial_outputs.npy
        ├── function_3/
        │   ├── initial_inputs.npy
        │   └── initial_outputs.npy
        ├── function_4/
        │   ├── initial_inputs.npy
        │   └── initial_outputs.npy
        ├── function_5/
        │   ├── initial_inputs.npy
        │   └── initial_outputs.npy
        ├── function_6/
        │   ├── initial_inputs.npy
        │   └── initial_outputs.npy
        ├── function_7/
        │   ├── initial_inputs.npy
        │   └── initial_outputs.npy
        └── function_8/
            ├── initial_inputs.npy
            └── initial_outputs.npy
```

Additional data is stored in a `results` directory:

```text
project/
├── src/
│   └── bbo/
│       └── initial_data/
│           ├── function_1/
│           ├── ...
│           └── function_8/
│
├── evaluations/
│   ├── inputs_iteration_001.txt
│   ├── outputs_iteration_001.txt
│   ├── inputs_iteration_002.txt
│   ├── outputs_iteration_002.txt
│   └── ...
│
├── results/
│   ├── function_1/
│   │   ├── observations.csv
│   │   ├── iterations.csv
│   │   └── models/
│   │       ├── iteration_001.json
│   │       ├── iteration_002.json
│   │       └── iteration_003.json
│   │
│   ├── function_2/
│   │   ├── observations.csv
│   │   ├── iterations.csv
│   │   └── models/
│   │       └── iteration_001.json
│   │
│   │ ...
│   └── timestamps.csv
│ ...
<snip>
```

*Note:*
If, at a later stage, independent optimisation experiments are performed for a particular function, subdirectories named `run_01/`, `run_02/`, etc. could be added, for example:

```text
project/
├── src/
│   └── bbo/
│       └── initial_data/
│           ├── function_1/
│           ├── function_2/
│           ├── ...
│           └── function_8/
│
├── evaluations/
│   ├── inputs_iteration_001.txt
│   ├── outputs_iteration_001.txt
│   ├── inputs_iteration_002.txt
│   ├── outputs_iteration_002.txt
│   └── ...
│
├── results/
│   ├── function_1/
│   │   ├── run_01/
│   │   │   ├── observations.csv
│   │   │   ├── iterations.csv
│   │   │   └── models/
│   │   │       ├── iteration_001.json
│   │   │       ├── iteration_002.json
│   │   │       ├── ...
│   │   │       └── iteration_nnn.json
│   │   └── run_02/
│   │       ├── observations.csv
│   │       ├── iterations.csv
│   │       └── models/
│   │           ├── iteration_001.json
│   │           ├── iteration_002.json
│   │           ├── ...
│   │           └── iteration_nnn.json
│   │
│   ├── function_2/
│   │   ├── run_01/
│   │   │   ├── observations.csv
│   │   │   ├── iterations.csv
│   │   │   └── models/
│   │   │       ├── iteration_001.json
│   │   │       ├── iteration_002.json
│   │   │       ├── ...
│   │   │       └── iteration_nnn.json
│   │   └── run_02/
│   ├── ...
│   │
│   └── function_8/
│   │   ├── run_01/
│   │   │   └── ...
│   │   └── run_02/
│   │       ├── observations.csv
│   │       ├── iterations.csv
│   │       └── models/
│   │           ├── iteration_001.json
│   │           ├── iteration_002.json
│   │           ├── ...
│   │           └── iteration_nnn.json
│   └── timestamps_run_01.csv
│   │ ...
│   └── timestamps_run_mm.csv
│ ...
<snip>
```

### A side-note about experiment management

More elaborate BO frameworks such as `Ax` offer experiment management and storage, but that complexity is not warranted at this stage. For information on `Ax`, see [Ax](https://ax.dev/) and [Using BoTorch with Ax](https://github.com/meta-pytorch/botorch/blob/main/docs/botorch_and_ax.md); see also
[Basic tour of the Bayesian Optimization package](https://bayesian-optimization.github.io/BayesianOptimization/3.4.0/basic-tour.html).

### observations.csv (observations as the optimisation progresses)

#### CSV file structure for `observations.csv`

*Example: 2D data with one output 5 observations in the initial dataset:*

| function_id | iteration | x1   | x2   | y       |
|-------------|-----------|------|------|---------|
| function_1  | 0         | 0.12 | 0.73 | 0.0012  |
| function_1  | 0         | 0.46 | 0.21 | -0.0356 |
| function_1  | 0         | 0.81 | 0.58 | 0.0013  |
| function_1  | 0         | 0.25 | 0.44 | 0.0024  |
| function_1  | 0         | 0.63 | 0.19 | 0.0000  |
| function_1  | 1         | 0.35 | 0.62 | 0.0012  |
| function_1  | 2         | 0.39 | 0.66 | 0.0025  |

Iteration 0 identifies the supplied initial observations. Each later row is a completed evaluation, labelled with the BO iteration that proposed it.

The CSV includes `function_id` to identify its source independently of its directory.

Advantages:

- You can reconstruct the dataset at any iteration.
- You can easily plot the progression of observations over time.

### iteration_nnn.json (model configuration and fitting metadata)

Keep a separate record of the metadata used at each iteration.

*Illustrative JSON structure for `iteration_nnn.json`, where `nnn = 004`:*

```json
{
  "function_id": "function_2",
  "objective": "maximise",
  "iteration": 4,

  "notes": "<Add any relevant notes here>",

  "preprocessing": {
    "input_scaling": "none"
  },

  "surrogate": {
    "type": "GaussianProcessRegressor",
    "kernel": "1**2 * Matern(length_scale=0.3, nu=2.5) + WhiteKernel(noise_level=0.01)",
    "length_scale_bounds": [0.05, 2.0],
    "alpha": 1e-08,
    "normalize_y": true,
    "n_restarts_optimizer": 10,
    "random_state": 0
  },

  "acquisition": {
    "method": "PI",
    "xi": 0.05
  },

  "candidates": {
    "method": "grid",
    "grid_size": 100
  },

  "candidate_pool_summary": {
    "count": 9997,
    "acquisition_min": 0.0,
    "acquisition_max": 0.42
  },

  "fit": {
    "kernel_": "1.05**2 * Matern(length_scale=0.134, nu=2.5) + WhiteKernel(noise_level=1e-05)",
    "log_marginal_likelihood": -12.73,
    "warnings": [
      "The optimal value found for parameter k2__length_scale is close to the specified upper bound."
    ]
  },

  "versions": {
    "python": "3.14.8",
    "numpy": "2.5.4",
    "scikit-learn": "1.9.1",
    "scipy": "1.18.1"
  }
}
```

*Note: This is an illustrative example and does not correspond to an actual iteration.*

Here, `surrogate.kernel` is a JSON-serialized description of the model's kernel, and `fit.kernel_` is the effective kernel after fitting, including its type and parameter values. `log_marginal_likelihood` is the fitted GP's log marginal likelihood for the training observations used in this iteration (this is a model-fit diagnostic, not the objective value or acquisition score).

Note: For Sobol candidates, the top-level `candidates` object would be:

```json
{
  "function_id": "function_2",

  <snip>

  "candidates": {
    "method": "sobol",
    "n_sobol": 16384,
    "seed": 0
  },

  <snip>
}
```

#### Candidate-pool acquisition summary

Saved runs include a required `candidate_pool_summary` object in the model JSON with `count`, `acquisition_min` and `acquisition_max`. These describe the eligible candidate rows at their original coordinates, after excluding matches with observations at six-decimal submission precision and before local refinement. Remaining duplicate rows are counted separately. The summary uses the same acquisition and uncertainty convention recorded in `acquisition`, and is computed from the existing selection scores without refitting or rescoring.

The pool maximum is distinct from `iterations.csv`'s `acquisition_value`, which is evaluated at the final rounded/refined submission point. These are acquisition scores, not black-box evaluations or extrema over the continuous domain. Their range can reveal a flat sampled score surface, but does not measure model quality or describe the full distribution. Scores are not directly comparable across functions, acquisition choices or objective transformations.

### iterations.csv (iteration results and next suggestions)

*Data Fields in `iterations.csv`:*

```text
- iteration
- fit_data_up_to_iteration
- suggested_x1
- suggested_x2
- acquisition_value
- posterior_mean_at_suggestion
- posterior_sd_at_suggestion
- status
```

In the `.csv` file, each row corresponds to one BO iteration, not one observation in the initial dataset. Iteration 1's GP fit uses the initial data (state 0); after its evaluation completes, that observation is added to `observations.csv` with iteration 1. A pending proposal remains in this table and is not added to `observations.csv` until its output is available.

The columns record information such as the suggested input, the acquisition-function value at that input, and whether the black-box evaluation has been completed.

The status column gives a way of distinguishing between the stages where a query has been submitted and where an evaluation has been obtained.

### timestamps.csv (iteration computation times)

*Data Fields in `timestamps.csv`:*

```text
- iteration
- submitted_at_utc
- evaluations_received_at_utc
```

## Suggested implementation details

For example, in 2D, to reconstruct the observations available after BO iteration 2 has completed (dataset state 2):

```python
data_at_step_2 = df[df["iteration"] <= 2]

X = data_at_step_2[["x1", "x2"]].to_numpy()
y = data_at_step_2["y"].to_numpy()
```

Higher-dimensional inputs would be stored as columns `x3`, `x4`, etc.

### Use a pandas DataFrame for the data

When a new evaluation becomes available, it would be added to the observation data:

```python
import pandas as pd

new_eval = pd.DataFrame(
    {
        "x1": [0.35],
        "x2": [0.62],
        "y": [0.0012],
        "iteration": [1],
    }
)

df = pd.concat([df, new_eval], ignore_index=True)
df.to_csv("observations.csv", index=False)
```
