# Development guide

To install the project, see the [Installation guide](installation.md).

## Testing and code quality checks

Run tests:

```bash
uv run pytest
```

Run code quality checks:

```bash
uv run ruff check .
uv run pylint src tests
uv run pyright
```

Run code formatting checks:

```bash
uv run ruff format --check src tests
```

If you want to accept ruff format suggestions:

```bash
uv run ruff format
```

Run commands from the repository root.
Use `uv run --locked` if you want to prevent potential implicit lockfile updates.
The Bash script `./scripts/check-code-qual.sh` runs the same types of checks and checks formatting across the repository.

## Running code

To display the initial data and summary statistics for Function 1:

```bash
uv run python -m bbo.function_1
```

This entry point does not fit a model or run a BO iteration.
For fitting and prediction, see the [GP fitting guide](gp-fitting.md).
