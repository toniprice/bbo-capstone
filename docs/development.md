# Development guide

To install the project, see the [Installation guide](docs/installation.md).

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

Note that the script `./scripts/check-code-qual.sh` provides a wrapper for these commands.

## Running code

To run a module, e.g. `function_1`:

Directly:

```bash
python src/bbo/function_1.py
```

As a module:

```bash
python -m bbo.function_1
```
