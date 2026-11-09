# Installation guide

This project uses [uv](https://github.com/astral-sh/uv) to manage Python dependencies and to run project commands, though there is no specific requirement to do so. This does make things easier, and the following instructions assume `uv`.

1. **Install uv**

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   See [Installing uv in the Astral Docs](https://docs.astral.sh/uv/getting-started/installation/).

2. **Clone the repository**

   ```bash
   git clone https://github.com/toniprice/capstone-bbo.git
   ```

3. **Verify your Python version** \
   Check the `.python-version` file in the project root:

   ```bash
   cat .python-version
   ```

   *Notes:*

   - Running `uv sync` or `uv sync --dev` should download and install the required
     Python version if necessary, so you shouldn't need to do this explicitly (see
     [Create or restore the virtual environment](#create-or-restore-the-virtual-environment)).

   - An alternative is to use [`pyenv`](https://github.com/pyenv/pyenv) to install
     specific versions of Python (e.g. with `pyenv install <version-number>`).

   <!-- markdownlint-disable MD033 -->
   <details>
   <summary>Installing Python with `uv`</summary>

   List available Python versions:

   ```bash
   uv python list
   ```

   To install the version specified in `.python-version`:

   ```bash
   uv python install
   ```

   Or, explicitly:

   ```bash
   uv python install <version-number>
   ```

   See [Installing Python in the `uv` docs](https://docs.astral.sh/uv/guides/install-python/) for more information/further options.

   </details>
   <!-- markdownlint-enable MD033 -->

   <a id="create-or-restore-the-virtual-environment"></a> <!-- markdownlint-disable MD033 -->
4. **Create or restore the virtual environment**

   ```bash
   uv sync
   ```

   This should:

   - Create a virtual environment at `.venv
   - Download and install the required version of Python (if required)
   - Install all dependencies (with versions specified in `uv.lock`) defined in `pyproject.toml`

   For a development environment:

   ```bash
   uv sync --dev
   ```

   See the Python docs on lockfiles at [How to use a uv lockfile for reproducible Python environments](https://pydevtools.com/handbook/how-to/how-to-use-a-uv-lockfile-for-reproducible-python-environments/).

5. **Validate the installation**

   Check that a module can be successfully loaded, e.g.:

   ```bash
   uv sync
   uv run python -c "import bbo.function_1"
   ```

   Run code quality checks. From the project root:

   ```bash
      ./scripts/check-code-qual.sh
   ```
