# Installation guide

The project requires Python 3.14 or later, as declared in `pyproject.toml`.
The commands below use [uv](https://docs.astral.sh/uv/) and should be run from the repository root after cloning.

*Note:* \
There is no requirement to use `uv` (you could use any equivalent) though the instructions here assume it.

1. Install uv using the instructions in the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).

2. Clone the repository and `cd` into it:

   ```bash
   git clone https://github.com/toniprice/capstone-bbo.git
   cd capstone-bbo
   ```

3. Create the environment and install the project and its dependencies:

   ```bash
   uv sync
   ```

   This uses the existing `uv.lock` and creates the project environment in `.venv`.
   The default development dependency group includes `pytest` and various code-quality tools.
   See [uv locking and syncing](https://docs.astral.sh/uv/concepts/projects/sync/) for lockfile and dependency-group behaviour.
   There is no `.python-version` file; the Python version requirement is specified in `pyproject.toml`.

4. Check that the package can be imported successfully:

   ```bash
   uv run python -c "from bbo.bo_gp import fit_gp"
   ```

See the [user guide](usage.md) to load data and fit a GP, or the [development guide](development.md) to run tests and code quality checks.
