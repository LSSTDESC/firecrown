# Contributing to Firecrown

Thank you for your interest in contributing to Firecrown! This document provides guidelines and workflows to help you get started.

## Development Environment Setup

We recommend using `conda` (or `mamba`/`miniforge`) to manage your development environment.

1. **Clone the repository:**

   ```bash
   git clone https://github.com/LSSTDESC/firecrown.git
   cd firecrown
   ```

2. **Create the environment and install Firecrown in development mode**, from
   `environment.yml` or from a lockfile. A lockfile gives you the same package
   versions as the CI test jobs, but needs `conda-lock`, supports only
   `linux-64` and `osx-arm64`, and lacks new releases until the lockfiles are
   regenerated. `environment.yml` needs only `conda` and installs the newest
   compatible releases, which can differ from what CI tests and can
   occasionally fail to solve or build.

   Using `environment.yml`:

   ```bash
   # On macOS, prefix the next command with
   #     MAKEFLAGS=SFFLAGS=-dynamiclib PIP_NO_CACHE_DIR=1
   # or isitgr may be installed with a Linux library that cannot be loaded.
   conda env create --name firecrown_developer --file environment.yml
   conda activate firecrown_developer
   make install
   ```

   This does not build the CosmoSIS Standard Library; see the
   [developer installation](docs/developer_installation.rst) for those steps.

   Using a lockfile (also needs `git`):

   ```bash
   ./tools/create-worktree-environment  # includes CosmoSIS and Firecrown
   conda activate ./.conda-env
   ```

## Recommended Developer Workflow

To maintain high code quality and consistency, we use several automated tools. We recommend following this workflow during development:

| Target | Description | When to run |
| :--- | :--- | :--- |
| `make format` | Automatically format all code using `black` | Frequently during development |
| `make lint` | Run all linters (`black`, `flake8`, `mypy`, `pylint`) in parallel | Before every commit |
| `make test` | Run fast unit tests in parallel | Regularly during development |
| `make unit-tests` | Run all unit tests with 100% per-component coverage check | Before pushing |
| `make test-ci` | Run the full test suite exactly as the CI system does | Final check before pushing |
| `make docs` | Build and verify all documentation (tutorials + API) | When changing tutorials or docstrings |
| `make pre-commit` | A comprehensive check: format, lint, docs-verify, and full tests | Recommended pre-push check |

### Cleaning generated files

`make clean` removes only the outputs listed below.
Local conda environments, including `.conda-env`, and unrelated ignored or
untracked files outside those outputs are left alone. Do not keep personal files
inside the listed output directories, which are removed entirely.

- `make clean-build`: `build`, `dist`, and `firecrown.egg-info`.
- `make clean-docs`: `docs/_build`, `docs/_static`, `docs/autoapi`,
  `docs/warnings.txt`, `tutorial/.quarto`, and `tutorial/_site`.
- `make clean-coverage`: `.coverage`, `.coverage.*`, `coverage.xml`, `covdata`,
  `coverage.json`, `coverage_*.json`, `htmlcov`, and `htmlcov_*`, including
  reports for all `COVERAGE_ID` values that produce these names.
- `make clean-cache`: the top-level `.pytest_cache`, `.mypy_cache`,
  `.ruff_cache`, `.hypothesis`, and `__pycache__` directories, plus nested
  `__pycache__` directories under `firecrown`, `tests`, `tools`,
  `pylint_plugins`, `docs`, `tutorial`, and `.github/scripts`. Hidden
  directories, symbolic links, and recognized virtual or conda environments
  are not traversed.

### Dependencies

`environment.yml`, `requires-python`, and the `dependencies` list in
`pyproject.toml` are generated from [`dependencies.yaml`](dependencies.yaml),
which is the single source of truth for dependency requirements and the declared
Python requirement. Add or change a dependency or Python requirement there and
regenerate:

```bash
make deps-sync
```

`make deps-check` checks the generated environment, project dependency list,
and Python requirement without changing files or solving the environment. It
fails with a diff when any generated declaration has drifted, and rejects
missing or incompatible direct locked selections for all six supported
Python/platform environments. It checks runtime, workaround, and development
requirements with their mapped conda/pip identities and ecosystem version rules.
Run it through `conda run --prefix .conda-env make deps-check` to provide access
to conda's version library; pip checks use `packaging` in the invoking environment.
`make pre-commit` runs this check for you.

Pull request CI runs the dependency consistency check on every PR, independent
of canary routing. Routing examines the PR diff and conservatively includes
dependency declarations, Python/project requirements, locks, generators,
build/check entry points, and GitHub configuration. An unrelated change skips
the fresh rebuild with a reason; a routing error fails visibly. A failed
consistency check remains mandatory and the admission report explains why the
fresh rebuild did not run. The rebuild itself remains advisory: authors must
investigate failures, and reviewers must accept any unresolved canary risk
before merge. A workflow check does not establish that the repository's GitHub
required-check settings include the consistency gate. Those settings are
managed separately.

The manifest has three groups.

`runtime` is what it takes to finish an installation and run everything
firecrown ships — the package, its command line tools and the examples. That is
broader than what firecrown imports: `compilers` is there for the two-phase
`cosmosis-standard-library` installation, `pip` because cobaya is not packaged
on conda-forge and has to come from PyPI to complete the environment, and
`camb` and `isitgr` because the examples need them.

`devenv` is what developing, testing and documenting needs — the link checker's
`bs4` and `requests` live here, since `make docs-linkcheck` is the only thing
that runs it.

`workarounds` is packages firecrown does not import and does not need present,
but has to constrain anyway, either to route around an upstream bug or because
whatever pulls them in does not bound them itself. What separates it from
`runtime` is that firecrown needs those present, and merely needs these bounded.
Give every `workarounds` entry a `note` saying what it works around, so the
constraint can be retired when the upstream fix lands instead of outliving the
bug.

One trap when moving an entry between groups: the `pip` field is consulted for
`runtime` but not for `devenv`, so a conda-only package that was harmless in
`devenv` will be written into `pyproject.toml` once it moves. Give it
`pip: false` — `compilers`, for one, is a 0.0.0 placeholder on PyPI, not the
conda-forge metapackage.

`dependencies-validated.yaml`, the version ranges the committed lockfiles
resolve to, belongs to a later stage and is regenerated by `make conda-lock`,
right after the lockfiles it reads. It is generated, but committed and
reviewed: changes to the pins should be legible in a pull request rather than
buried in a lockfile regeneration.

The ordering matters, because the manifest generates the environment that the
lockfiles are solved from, and the pins are read back out of those lockfiles:

```
dependencies.yaml -> environment.yml -> lockfiles -> dependencies-validated.yaml
       \____ make deps-sync ____/       \______ make conda-lock ______/
```

`make deps-check` checks that the committed validated constraints reproduce
from the committed compatible lock selections. The historical environment
digest and lock input hashes do not invalidate compatible locks, and checking
does not solve an environment or rewrite artifacts. An incompatible selection
still fails even if a digest is current. These checks establish agreement with
direct requirements, not environment rebuildability or Firecrown runtime
compatibility. Conda-lock owns transitive solving, and runtime tests supply a
separate signal.

A validated range is derived from the committed selections; it does not claim
that every version inside the range was runtime-tested. `make conda-lock` still
regenerates the pins and their historical digest after lockfiles are solved.

The same manifest generates the requirement lists of the [conda-forge
recipe](https://github.com/conda-forge/firecrown-feedstock), which builds the
`firecrown`, `firecrown-deps`, `firecrown-deps-validated`, `firecrown-validated`
and `firecrown-devenv` packages. With a feedstock checkout available:

```bash
make feedstock-sync FEEDSTOCK=../firecrown-feedstock
```

This refuses to run unless the checked-out tree is the release the recipe
builds, so that a development manifest cannot be written onto a released
recipe; check out the release tag first. `ALLOW_VERSION_MISMATCH=1` overrides
it, which is for introducing the generated blocks to a recipe, not for routine
use. Either way each block records the version it came from:

```yaml
# BEGIN GENERATED firecrown-deps (firecrown 1.15.2)
```

The manifest, the validated pins and `sync_deps.py` ship in the sdist, and the
recipe's test sections run `sync_deps.py --check-installed` against the
metapackage that was just built. A version bump that leaves the generated
blocks behind therefore fails in conda-forge CI instead of silently shipping
the previous release's dependencies.

### Conda Lockfiles

After changing dependencies, regenerate the lockfiles:

```bash
make conda-lock
```

Before pushing, verify the lockfiles are up to date:

```bash
make conda-lock-check
```

This ensures CI can install the environment from the committed lockfiles. The lockfiles are stored in `.github/conda-lock/` as unified format files (`py{version}.conda-lock.yml`) that support Python versions 3.12-3.14 on both Linux and macOS.

> [!TIP]
> The `Makefile` automatically runs targets in parallel and detects the number of available CPUs. Use `make -j1 <target>` to run serially (useful for debugging), or `JOBS=N make <target>` to override the number of jobs.

For detailed diagrams of how `Makefile` targets relate to each other, how parallelism
works, and how the CI pipeline is structured, see
[CONTRIBUTING_ADVANCED.md](CONTRIBUTING_ADVANCED.md).

To regenerate lockfiles and manage the lockfile generation process, see
[CONTRIBUTING_ADVANCED.md#conda-lock](CONTRIBUTING_ADVANCED.md#conda-lock).

## Pull Request Process

If your change affects Firecrown's public Python API, use the
[API checking guide](CONTRIBUTING_API_CHECKING.md) to preview the changes and
interpret the API report in pull-request CI.

1. **Create a Branch**: Always work on a new branch for your feature or bug fix.
2. **Write Tests**: Ensure your changes are covered by unit tests. We aim for 100% coverage on new code.
3. **Verify Locally**: Run `make pre-commit` to ensure everything is in order. If you modified `dependencies.yaml`, also run `make deps-sync`, then `make conda-lock`, and commit the regenerated files.
4. **Submit PR**: Once your tests pass locally, submit a Pull Request to the `master` branch.
5. **CI Pipeline**: Our CI system will run the full test matrix on Ubuntu and macOS with various Python versions. Your PR must pass all CI checks before it can be merged.

## Coding Style

- Use `black` for formatting.
- Follow PEP 8 guidelines (enforced by `flake8`).
- Use type hints wherever possible (checked by `mypy`).
- Ensure `pylint` passes without warnings in the relevant packages.

## Conda Lockfiles

Developers must have `conda-lock` installed to regenerate lockfiles. Install it with:

```bash
pip install conda-lock==4.0.5
```

The `CONTRIBUTING_ADVANCED.md` file contains detailed information about lockfile management and the CI system.
