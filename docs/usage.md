# User guide

This guide covers the currently implemented data-loading and GP-fitting workflow.
Follow [installation](installation.md) first.
The Python code blocks below demonstrate loading initial data and observation history; the [GP fitting guide](gp-fitting.md) provides a complete fitting and prediction example.
To try an example, start an interactive Python session from the project root with `uv run python` and paste its code block, or save the block to a Python file and run it with `uv run python <filename>.py`.

## Introduction

The `bbo` project uses Bayesian Optimisation to find inputs that maximise each of eight black-box functions. See [Overview](../README.md#overview) in the repository `README` for more information.

### Terminology

An *experiment* is one attempt to identify a promising next input, given a particular set of observations and a specified set of modelling and selection settings.
Typically, it fits a surrogate model to those observations and uses an acquisition function to score possible inputs.
An experiment may also assess a deliberately chosen input rather than search for one.

The term 'experiment' was chosen to emphasise that identifying a useful strategy for the next iteration involves experimentation rather than being a predetermined choice.

The intended workflow is to compare experiments using different settings before selecting a proposal for external evaluation.
Several experiments can use the same observations and target the same iteration; running an experiment does not imply submitting a proposal for evaluation or adding an observation to the historical dataset.

Once a selected proposal has been evaluated, its returned value becomes part of the training data for subsequent experiments.
Saved experiment records are intended to facilitate inspection, comparison and reporting on these choices.

Currently, the workflow covers loading observations and fitting a GP for prediction and scoring.
Proposal selection, experiment saving and submission recording are still to be implemented, as detailed under [Current development status](#current-development-status).

## Training data

### Loading bundled initial data

For the supplied initial observations, use the NumPy data bundled with the package:

```python
from bbo.bo_data import load_data

X, y = load_data("function_1")
print(X.shape, y.shape)
```

Use identifiers `"function_1"` through `"function_8"`.
This reads only the initial data; it does not load later evaluations or create observation-history files.

### Loading observation history

To include completed evaluations, supply an existing history directory explicitly (`'results'`):

```python
from pathlib import Path

from bbo.bo_history import load_observations

# Load the initial observations from the project history
X, y = load_observations(
    "function_1",
    through_iteration=0,
    results_dir=Path("results"),
)
print(X.shape, y.shape)
```

The project-root `results` directory currently contains initial observations only.
Once completed evaluations are available, set `through_iteration` to the last evaluation to include (for example, `2` for training at iteration `3`).
Replace this path with your chosen history root if using another dataset.
The loader reads files from `results_dir / function_id`.
The current implementation does not include a helper to initialise history or add newly returned evaluations to it.

Both `through_iteration` and `results_dir` are required keyword arguments.
Use cutoff zero for initial CSV observations only; this does not need `iterations.csv` but does require `observations.csv` as the history loader uses the CSV as its complete source and does not fall back to, or combine it with, the bundled NumPy data.

The expected columns are:

- `observations.csv`: exactly `function_id,iteration,x1,...,xd,y`, in that order.
  Initial rows have iteration zero; each positive iteration through the cutoff must have one observation.
- `iterations.csv`: required for positive cutoffs, with at least `function_id,iteration,x1,...,xd,status`.
  Additional diagnostic columns are currently ignored.

Here, `d` is the number of input dimensions; for example, a two-dimensional function has columns `x1,x2`.

For positive cutoffs, the loader checks that each included evaluation matches exactly one submission with status `completed` and identical coordinates.
It rejects missing or duplicate evaluations, mismatched submissions and nonfinite training values.
Later rows are not included in training data (nor do they undergo completion checks), though iteration labels must be valid throughout each file read.
Returned arrays retain the loaded values without rounding or transformation, preserving initial CSV row order followed by ascending iteration order.
Neither loading operation writes files.

## Fitting and inspecting a GP

The [Gaussian Process fitting guide](gp-fitting.md) contains a complete runnable example and the supported settings.
`fit_gp(settings, X, y)` accepts arrays from either `load_data()` or `load_observations()`, or arrays supplied directly.
Pass exactly the `model`, `preprocessing` and `proposal_scoring` sections, with every supported setting explicit.

The returned `FittedSurrogate` exposes the raw fitted model, named array predictions, UCB scores, a description and fitting diagnostics including warnings.
Prediction points must have shape `(n_points, n_features)`, with the same feature count as the training data.

The current fitting path supports

- a scalar Matérn signal kernel,
- identity preprocessing, and
- UCB on the target scale.

It performs no candidate search or file writes.

## Current development status

Grid/Sobol candidate generation and standalone UCB/EI/PI acquisition helpers are available, but GP fitting currently supports only UCB.
Submission rounding, duplicate exclusion, proposal selection/refinement and a combined experiment runner are not yet implemented.
Saving runs, replaying records and recording official submissions or evaluations will also be implemented in later increments.
The current `function_1` entry point only loads and displays initial data, it does not run a BO iteration.
