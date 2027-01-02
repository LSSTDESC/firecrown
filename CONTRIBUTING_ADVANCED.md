# Firecrown Build System and CI Internals

This document describes the internal structure of the `Makefile` build system
and the CI pipeline.
It is intended for maintainers and contributors who need to understand or
modify these systems.
For general contribution guidance, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Target Relationships

The following diagram shows how the key `Makefile` targets depend on each other:

```mermaid
graph TD
    classDef main fill:#f9f,stroke:#333,stroke-width:2px;
    
    pre-commit["make pre-commit"]:::main
    test-ci["make test-ci"]:::main
    docs["make docs"]:::main
    unit-tests["make unit-tests"]:::main
    
    %% Pre-commit dependencies
    pre-commit --> format["make format"]
    pre-commit --> lint["make lint"]
    pre-commit --> docs-verify["make docs-verify"]
    pre-commit --> test-ci
    
    %% Test-CI dependencies
    test-ci --> test-all-coverage["make test-all-coverage"]
    test-ci --> test-slow["make test-slow"]
    test-ci --> test-integration["make test-integration"]
    test-ci --> test-example["make test-example"]
    
    %% Test coverage dependencies
    test-all-coverage --> unit-tests-core["unit-tests-core"]
    test-all-coverage --> unit-tests-post["unit-tests-post"]
    
    %% Unit tests dependencies
    unit-tests --> unit-tests-post
    
    %% Unit tests post dependencies
    unit-tests-post --> test-updatable["test-updatable"]
    unit-tests-post --> test-utils["test-utils"]
    unit-tests-post --> test-parameters["test-parameters"]
    unit-tests-post --> test-modeling-tools["test-modeling-tools"]
    unit-tests-post --> test-models-cluster["test-models-cluster"]
    unit-tests-post --> test-models-two-point["test-models-two-point"]
    
    %% Lint dependencies
    lint --> lint-black["lint-black"]
    lint --> lint-flake8["lint-flake8"]
    lint --> lint-mypy["lint-mypy"]
    lint --> lint-pylint["lint-pylint"]
    
    %% Documentation dependencies
    docs --> docs-verify
    
    docs-build --> api-docs["make api-docs"]
    
    docs-verify --> docs-code-check["docs-code-check"]
    docs-verify --> docs-symbol-check["docs-symbol-check"]
    docs-verify --> docs-linkcheck["make docs-linkcheck"]
    
    tutorials --> docs-generate-symbol-map
    api-docs --> tutorials
    docs-code-check --> tutorials
    docs-symbol-check --> tutorials
    docs-symbol-check --> docs-generate-symbol-map
    docs-linkcheck --> docs-build
```

## Parallelism Architecture

The Makefile supports two levels of parallelism:

- **Make-level**: Multiple independent targets run simultaneously (enabled by default with `-j`)
- **Pytest-level**: Test suites use `pytest -n auto` to parallelize individual test execution

The following diagram shows which targets support parallel execution of their subtargets:

```mermaid
graph TD
    classDef parallel fill:#c7f5c7,stroke:#2d8e2d,stroke-width:2px;
    classDef sequential fill:#ffd9b3,stroke:#cc6600,stroke-width:2px;
    classDef pytest fill:#d4e6f1,stroke:#2874a6,stroke-width:2px;
    
    pre-commit["make pre-commit<br/>(parallel)"]:::parallel
    
    %% Pre-commit parallel branches
    pre-commit --> format["make format"]:::sequential
    pre-commit --> lint["make lint<br/>(parallel)"]:::parallel
    pre-commit --> docs-verify["make docs-verify<br/>(parallel)"]:::parallel
    pre-commit --> test-ci["make test-ci<br/>(parallel)"]:::parallel
    
    %% Lint parallelism
    lint --> lint-black["lint-black"]:::sequential
    lint --> lint-flake8["lint-flake8"]:::sequential
    lint --> lint-mypy["lint-mypy"]:::sequential
    lint --> lint-pylint["lint-pylint<br/>(parallel)"]:::parallel
    
    lint-pylint --> pylint-fc["pylint-firecrown"]:::sequential
    lint-pylint --> pylint-plug["pylint-plugins"]:::sequential
    lint-pylint --> pylint-test["pylint-tests"]:::sequential
    
    %% Test-CI parallelism (after unit-tests-pre barrier)
    test-ci --> barrier["🚧 unit-tests-pre<br/>(runs first)"]:::sequential
    barrier -.->|then parallel| test-all-cov["test-all-coverage<br/>(pytest -n auto)"]:::pytest
    barrier -.->|then parallel| test-slow["test-slow<br/>(pytest -n auto)"]:::pytest
    barrier -.->|then parallel| test-int["test-integration"]:::sequential
    barrier -.->|then parallel| test-ex["test-example"]:::sequential
    
    %% Unit tests post parallelism
    test-all-cov --> unit-post["unit-tests-post<br/>(parallel)"]:::parallel
    
    unit-post --> t-upd["test-updatable<br/>(100% cov)"]:::sequential
    unit-post --> t-util["test-utils<br/>(100% cov)"]:::sequential
    unit-post --> t-param["test-parameters<br/>(100% cov)"]:::sequential
    unit-post --> t-model["test-modeling-tools<br/>(100% cov)"]:::sequential
    unit-post --> t-clus["test-models-cluster<br/>(100% cov)"]:::sequential
    unit-post --> t-two["test-models-two-point<br/>(100% cov)"]:::sequential
    
    %% Docs verify parallelism
    docs-verify --> d-code["docs-code-check"]:::sequential
    docs-verify --> d-sym["docs-symbol-check"]:::sequential
    docs-verify --> d-link["docs-linkcheck"]:::sequential
    
    %% Legend
    subgraph legend["Legend"]
        leg-par["Parallel: subtargets run simultaneously"]:::parallel
        leg-seq["Sequential: single-threaded"]:::sequential
        leg-pytest["Pytest: uses pytest -n auto internally"]:::pytest
    end
```

**Key Points:**

- **Green boxes**: Run subtargets in parallel
- **Orange boxes**: Run sequentially (no internal parallelism)
- **Blue boxes**: Use pytest's `-n auto` for parallel test execution
- **Barrier (🚧)**: `unit-tests-pre` runs first, then its dependent targets run in parallel
- **Tutorials**: Specifically run sequentially due to Quarto's shared asset limitations

## CI System Architecture

Firecrown's CI is split across three files in `.github/`.
This structure keeps all job definitions in one place
and the list of supported long-lived branches in exactly one place,
while allowing both PR and nightly scheduled runs
to target multiple branches without any duplication.

| File | Purpose |
| :--- | :--- |
| `.github/ci-branches.json` | **The single source of truth** for which long-lived branches are tested nightly. Edit only this file to add or remove a branch. |
| `.github/workflows/ci-reusable.yml` | The single source of truth for all CI job definitions. Called by the other two workflows. Never triggered directly by GitHub events. |
| `.github/workflows/ci.yml` | Triggered on every `pull_request` event. Calls `ci-reusable.yml` for main PR validation and also defines a non-blocking, path-filtered rebuild-drift canary job for dependency-impacting changes. There is no push trigger: all commits to long-lived branches arrive via merged PRs (which have already run CI), and the nightly workflow covers ongoing health checks. |
| `.github/workflows/nightly.yml` | Triggered by the daily cron schedule. Reads `ci-branches.json` at runtime to build the branch matrix, then calls `ci-reusable.yml` once per branch. |
| `.github/conda-lock/` | Contains unified lockfiles (`py{version}.conda-lock.yml`) for all supported Python versions (3.12-3.14). |
| `.github/scripts/generate_conda_locks.sh` | Script to regenerate lockfiles. Run via `make conda-lock`. |
| `dependencies.yaml` | Dependency manifest; the single source of truth. Generates `environment.yml`, the `pyproject.toml` dependencies and the conda-forge recipe. |
| `dependencies-validated.yaml` | Version ranges read back out of the lockfiles. Regenerated by `make conda-lock`; becomes the `firecrown-deps-validated` metapackage. |
| `.github/scripts/sync_deps.py` | Generator for all of the above. Run via `make deps-sync`, `make feedstock-sync` and `make deps-check`. |

### Jobs in the reusable workflow

| Job | Runs on | Purpose |
| :--- | :--- | :--- |
| Quick validation | Ubuntu, Python 3.12 | Linting and formatting. |
| Compatibility matrix | Ubuntu and macOS, Python 3.12-3.14 | Lint and tests; Ubuntu with Python 3.12 also measures coverage. |
| Documentation verification | Ubuntu, Python 3.13 | `make docs-verify`. |
| Downstream tests | Ubuntu, Python 3.13 | Smokescreen, then Augur. |

None of these jobs waits for another, so documentation and downstream failures
appear without waiting for the matrix.
Smokescreen runs before Augur because Augur's unpinned installs alter the
locked environment.
Smokescreen and Augur are tested on Ubuntu only, not on macOS.

The documentation and downstream jobs restore the matrix's Ubuntu/Python 3.13
environment cache and never save it, so the matrix is the only writer of that
key.
On a cache miss, for example just after a lockfile change, each job builds a
complete environment for its own use and so takes longer.

### How it works

`ci-reusable.yml` accepts an optional `ref` string input.
When `ref` is empty (the default), `actions/checkout` falls back to the commit
that triggered the calling workflow.
When `ref` is a branch name (as supplied by `nightly.yml`),
all checkout steps test that specific branch's code.

Because GitHub always executes scheduled workflows from the repository's
**default branch** (`master`), `nightly.yml` must explicitly supply `ref`
to test any branch other than `master`.
The reusable workflow definition used is always the one on `master`,
but the source code and `environment.yml` checked out during testing
come from the branch named in `ref`.

### Conda lockfiles

Firecrown uses `conda-lock` to generate reproducible lockfiles stored in `.github/conda-lock/`. The lockfiles use the unified multi-platform format (`py{version}.conda-lock.yml`) which bundles all supported Python versions (3.12-3.14) and platforms (linux-64, osx-arm64) in a single file per Python version.

**Generating lockfiles**: Run `make conda-lock` to regenerate all lockfiles and, from them, the validated pins in `dependencies-validated.yaml`. Because the lockfiles are solved from the generated `environment.yml`, run `make deps-sync` first whenever `dependencies.yaml` has changed; `make deps-check` reports it if you forget. This requires `conda-lock==4.0.5` installed in your development environment:

```bash
pip install conda-lock==4.0.5
```

**Verifying lockfiles**: Before pushing, run `make conda-lock-check` to confirm the lockfiles and `dependencies-validated.yaml` match the current `environment.yml` and git HEAD.

**CI behavior**: CI jobs install `conda-lock` via `python -m pip install conda-lock==4.0.5` and use `conda-lock install` to create environments from the lockfiles. This ensures pip dependencies (`cobaya`, `isitgr`, `lsstdesc-crow`, `pygobject-stubs`) are resolved and installed as part of the locked environment, not as a separate step.

**Cache keys**: CI uses lockfile hashes in cache keys (e.g., `conda-Linux-X64-py3.12-lock-{hash}-v34-lint`) to invalidate caches when dependencies change.

### Nightly mode and rebuild-drift jobs

The nightly workflow in `.github/workflows/nightly.yml`
calls the reusable CI workflow with `ci_mode` set to `nightly`.
In nightly mode, primary CI jobs in `.github/workflows/ci-reusable.yml`
prefer lockfile-based environment creation and lock-hash cache keys,
which reduces repeated full conda solves in routine nightly validation.

Nightly also runs advisory rebuild-drift jobs on Linux and macOS.
These jobs intentionally regenerate `env_tmp.yml` via `.github/update_ci.py`
and rebuild the environment from that file,
so they do exercise a fresh conda solve against current channels.

These drift jobs are non-blocking by design.
They set `continue-on-error` to `true` and use a 45-minute timeout.
If a solve fails or times out, the jobs upload logs and a step summary
so drift can be diagnosed without failing the core nightly signal.

### Pull request mode and drift canary

Pull request runs also use lockfile-based environment creation and lock-hash
cache keys in `.github/workflows/ci-reusable.yml`.
This avoids routine conda solves on standard pull request cache misses and
aligns pull request environment behavior with nightly mode.

The PR entry workflow in `.github/workflows/ci.yml` sets a per-PR
`concurrency` group with `cancel-in-progress` enabled only for `pull_request`
events.
Pushing a new commit to a pull request cancels any superseded in-progress CI
run for that PR, so only the latest push is guaranteed a complete result.
Manually dispatched (`workflow_dispatch`) runs use `github.run_id` in the
concurrency group and keep `cancel-in-progress` disabled, and neither
`.github/workflows/ci-reusable.yml` nor `.github/workflows/nightly.yml`
configures run cancellation, so manual and nightly runs are never cancelled.

To preserve dependency-drift signal in pull request context,
`.github/workflows/ci.yml` defines a routing and admission job plus a
non-blocking rebuild-drift canary. The routing job uses the production
`.github/scripts/route_pr_rebuild_canary.py` decision logic against the PR diff.
It conservatively routes dependency declarations, Python/project requirements,
locks, generators, build/check entry points, and GitHub configuration changes.
An irrelevant change produces an explained skip, and a routing error fails the
decision job instead of appearing as an irrelevant-change skip. If mandatory
dependency consistency fails, the decision report explains that the rebuild
was not admitted while the consistency job remains failed independently.

For relevant changes with consistent inputs, the canary performs a fresh
Linux/Python 3.12 rebuild from `environment.yml`-derived `env_tmp.yml`. The
rebuild is advisory: authors investigate failures and reviewers accept
unresolved canary risk before merge. Its sample does not establish behavior on
other environments, Firecrown runtime compatibility, or agreement with locked
versions.

### Adding or removing a supported branch

Edit `.github/ci-branches.json` only — for example, to add `v1.15`:

```json
["master", "v1.14", "v1.15"]
```

No changes to any workflow file are needed.

### Updating the lockfile version

When `conda-lock` is updated to a new version:

1. Update `CONDA_LOCK_VERSION` in `.github/workflows/ci-reusable.yml`
2. Update `PINNED_CONDA_LOCK_VERSION` in `.github/scripts/generate_conda_locks.sh`
3. Run `make conda-lock` to regenerate all lockfiles with the new version
4. Commit the updated lockfiles and version pins
