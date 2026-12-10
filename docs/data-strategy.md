# Data management strategy

See the [main repository README](../README.md) for context.

## Terminology and current status

- *Observation history* records the inputs actually evaluated and their returned outputs.
- An *experiment* uses a particular set of observations and modelling and selection settings to identify or assess a proposed input.
  Planned *experiment records* will save those settings, the training-data reference and results such as proposed coordinates, predictions, scores and fitting diagnostics.
  These records must remain separate from observations: predictions are not returned black-box evaluations.
- Several experiments may use the same training data before one proposal is selected for submission to be evaluated.

Currently, the project loads bundled initial data and CSV observation histories, and returns GP fitting diagnostics in memory.
The project-root `results/` directory contains initial observations and empty submission history and timestamps files.
Saving experiments, recording submissions and evaluations, and replaying saved experiments are not yet implemented.
See the [user guide](usage.md) for current functionality.

## Iterations and evaluation budgets

A BO iteration is one proposal/evaluation cycle, numbered from 1.
The supplied initial observations have iteration 0; they are the starting dataset, not a BO iteration.
For iteration `k`, training normally includes initial observations and completed evaluations through iteration `k - 1`.
Once evaluation `k` is returned, its input/output pair is added to observation history with iteration `k`.
A pending submission is not an observation and must not be included in training.

The total evaluation budget includes the supplied initial observations and subsequent evaluations.
An additional evaluation budget counts only new evaluations.
For example, 10 initial observations and 12 additional evaluations give a total budget of 22.
Trying several modelling configurations on the same observations does not consume additional black-box evaluations.

## Storage and preservation

Bundled original data is in `src/bbo/initial_data/function_1/` through `function_8/`, with `initial_inputs.npy` and `initial_outputs.npy` in each directory.
These files provide the initial arrays independently of CSV history.

The current history layout is:

```text
results/
├── function_1/
│   ├── observations.csv
│   └── iterations.csv
├── ...
├── function_8/
│   ├── observations.csv
│   └── iterations.csv
└── timestamps.csv
```

 Supplied input values, submitted coordinates and returned evaluations are preserved at their original precision.
 Original input values should not be rounded to submission precision, nor should observations be replaced with predictions.
`load_observations()` treats the CSV history as its complete source; it does not merge the history with the bundled NumPy files.

## Observation history

`observations.csv` has exactly these columns, in this order:

```text
function_id,iteration,x1,...,xd,y
```

Here, `d` is the number of input dimensions and `y` is the returned scalar objective value.
There must be at least one initial row and exactly one completed observation for each positive iteration through the requested training cutoff.

Illustrative two-dimensional history:

| function_id | iteration | x1 | x2 | y |
| --- | --- | --- | --- | --- |
| function_1 | 0 | 0.12 | 0.73 | 0.0012 |
| function_1 | 0 | 0.46 | 0.21 | -0.0356 |
| function_1 | 1 | 0.35 | 0.62 | 0.0018 |

These values are examples, not actual data.
For positive cutoffs, the loader checks each included observation against a matching completed submission with identical coordinates in `iterations.csv`.
See [loading observation history](usage.md#loading-observation-history) for validation details and a runnable example.

## Submission history

The supplied `iterations.csv` files have these columns:

```text
function_id,iteration,fit_through_iteration,x1,...,xd,status
```

Each row represents one submitted proposal, rather than one modelling experiment.
`fit_through_iteration` identifies the training cutoff used to produce that proposal.
Coordinates record the submitted input; `status` distinguishes a pending submission from a completed evaluation.
The current loader requires `status` to be `completed` for every included positive iteration.
It checks `function_id`, `iteration`, coordinates and status, but does not currently validate `fit_through_iteration` or other extra columns.

Acquisition scores and predicted means or standard deviations are stored with the experiment diagnostics, not the observation values or the submission history.
The complete saved-experiment format and its link to a submission will be introduced later with persistence support.

## Configuration and fitted diagnostics

Configuration describes choices made before fitting: kernel settings, `alpha`, `normalize_y`, optimiser settings and random seeds.
Fitted diagnostics describe the resulting model: fitted kernel parameters, log marginal likelihood, effective normalisation and fitting warnings.
These should be kept distinct so that fitted values are not mistaken for the original settings.

The [GP fitting guide](gp-fitting.md) documents the current configuration and `FittedSurrogate.fit` diagnostics.
These diagnostics are JSON-compatible, but no save/load API or complete experiment record is currently provided.
The fitted estimator itself remains in memory.

Saved experiment records are intended to support inspection, comparison and reproduction of proposals within a constrained context (on the same machine with the same package dependency versions).
That requires the original configuration, training-data cutoff, random seeds, selection settings and dependency versions, as well as derived diagnostics.
Exact reproduction across different environments is not required, nor is it likely to be achieved with only the saved metadata.

## Timestamps

The supplied `timestamps.csv` has columns:

```text
iteration,submitted_at_utc,evaluations_received_at_utc
```

These describe submission and evaluation-receipt times, not model computation durations.
The file is currently empty apart from its header, and no timestamp-writing helper is currently planned.
