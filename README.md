# Black Box Optimisation (Capstone project)

This repository houses my Capstone project code for the
[Professional Certificate in Machine Learning and Artificial Intelligence](https://execed-online.imperial.ac.uk/professional-certificate-ml-ai)
at
[Imperial College, London, UK](https://www.imperial.ac.uk/).

## Overview

The goal is to develop and fine-tune an ML model in a simulated black-box setting: maximising 8 unknown functions using a limited number of queries.

The approach is to use a Gaussian Process (GP) for Bayesian Optimisation (BO).
The GP learns from observed input/output pairs and an acquisition function is then used to propose the next suggested point for evaluation.
This mirrors the practical problem of choosing a next set of coordinates to evaluate when the underlying process is unavailable, for example in hyperparameter tuning.

The project's intention is to build skills in modelling, machine learning, reproducibility and communication of results with uncertainty, all of which are useful in the context of applied machine learning.

## Inputs and outputs

- Functions 1-8 take 2, 2, 3, 4, 4, 5, 6 and 8 input coordinates respectively.
  For example, Function 2 receives a 2-dimensional input (x1, x2) whilst Function 7 receives a 6-dimensional input (x1, x2, ..., x6).

- The inputs all lie in a unit hypercube; i.e. $[0, 1)^d$, where $d$ is the number of input dimensions.

- The output of each function evaluation is one scalar objective value.

- Initial input and output datasets have been provided together with minimal information about each dataset.

- Initial inputs are NumPy arrays of shape `(n_samples, d)`; outputs are vectors of shape `(n_samples,)`.

### Outputs from an iteration

The BO workflow fits a GP to completed observations, scores candidate inputs with an acquisition function and selects a coordinate vector for external evaluation.
Submission coordinates are rounded to six decimal places.
The returned black-box value then becomes a new observation for subsequent iterations.

Currently, the implementation supports loading data, fitting a GP, predicting means and standard deviations, and computing acquisition scores.
Candidate-generation helpers are available, but proposal selection, submission rounding and experiment persistence are not yet implemented.
See the [user guide](docs/usage.md) for the current scope and [GP fitting guide](docs/gp-fitting.md) for a runnable example.

## Objectives and constraints

All problems are framed as maximisation problems, so larger is better.

Queries are limited and evaluations are only obtained after a delay to mimic a real-world experiment;
each iteration round uses completed observations from earlier rounds.
Since nothing is known about the function structure or smoothness, modelling decisions could have a large impact on the final result.
This is because with few observations (especially in higher dimensions), predictions will depend more on the model assumptions - for example, how smooth it is and how noisy its outputs are.

## Use of AI

I am using [Codex](https://chatgpt.com/codex/) and [GitHub Copilot](https://github.com/features/copilot) to help me develop this code.
I am being careful to use these as tools which support my development process, rather than having them write all the code for me:
I see these tools as aids during development to explore design options, ask questions about things I don't understand, draft code & tests, and address bugs.
The final architectural decisions and code review remain with me.
For this codebase I review all changes (whether hand-written or generated with AI-assistance) line by line, and ensure that tests and code quality checks pass before comitting.
I have a number of years' software engineering experience to help me with this.

I have found quite notably that this does *not* speed up the overall development process; it involves a significant amount of engagement.
I need to take great care to avoid an explosion of code which is too expansive to review and hard to maintain.
The advantage is that I believe this approach results in code which is better designed, better tested and more consistent than if I had written it entirely by hand.

## Repository and documentation

- `src/bbo/`: \
  Code modules

- `results/`: \
  Initial observations, submission history and timestamps

- `tests/`: \
  Automated behaviour checks for the code

- `docs/`: \
  [installation](docs/installation.md), [data management strategy](docs/data-strategy.md), [usage](docs/usage.md), [GP fitting](docs/gp-fitting.md) and [development](docs/development.md)
