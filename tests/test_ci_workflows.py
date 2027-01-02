"""Workflow configuration tests for CI job layout and run cancellation."""

from pathlib import Path
from typing import Any

import pytest
import yaml

WORKFLOWS_DIR = Path(__file__).resolve().parents[1] / ".github/workflows"
INDEPENDENT_JOBS = ["docs-verification", "downstream-tests"]


def _reusable_job(job_id: str) -> dict[str, Any]:
    """Return one parsed job from the reusable CI workflow.

    :param job_id: Job identifier in ``ci-reusable.yml``.
    """
    workflow = yaml.safe_load(
        (WORKFLOWS_DIR / "ci-reusable.yml").read_text(encoding="utf-8")
    )
    return workflow["jobs"][job_id]


@pytest.mark.parametrize("job_id", INDEPENDENT_JOBS)
def test_docs_and_downstream_jobs_start_without_the_matrix(job_id: str) -> None:
    """Documentation and downstream failures appear without waiting for the matrix.

    :param job_id: Job identifier in ``ci-reusable.yml``.
    """
    job = _reusable_job(job_id)

    assert "needs" not in job
    assert job["runs-on"] == "ubuntu-latest"
    (miniforge,) = [
        step for step in job["steps"] if "setup-miniconda" in step.get("uses", "")
    ]
    assert miniforge["with"]["python-version"] == "3.13"


def test_smokescreen_runs_before_augur_alters_the_environment() -> None:
    """Augur's unpinned installs cannot change what Smokescreen is tested against."""
    scripts = [
        step.get("run", "") for step in _reusable_job("downstream-tests")["steps"]
    ]
    (smokescreen,) = [i for i, run in enumerate(scripts) if "cd smokescreen" in run]
    augur_installs = [
        i
        for i, run in enumerate(scripts)
        if "cd augur" in run or "conda install jinja2" in run
    ]

    assert augur_installs
    assert smokescreen < min(augur_installs)


@pytest.mark.parametrize("job_id", INDEPENDENT_JOBS)
def test_docs_and_downstream_jobs_restore_the_matrix_cache_only(job_id: str) -> None:
    """Only the matrix writes the shared key; a miss still builds a full environment.

    :param job_id: Job identifier in ``ci-reusable.yml``.
    """
    steps = _reusable_job(job_id)["steps"]
    cache_steps = [
        step for step in steps if step.get("uses", "").startswith("actions/cache")
    ]

    (restore,) = cache_steps
    assert restore["uses"].startswith("actions/cache/restore@")
    (matrix_restore,) = [
        step
        for step in _reusable_job("firecrown-miniforge")["steps"]
        if step.get("uses", "").startswith("actions/cache/restore@")
    ]
    matrix_key = matrix_restore["with"]["key"].replace(
        "${{ matrix.python-version }}", "3.13"
    )
    assert "".join(restore["with"]["key"].split()) == "".join(matrix_key.split())
    assert restore["with"]["path"] == matrix_restore["with"]["path"]

    on_miss = "".join(
        step.get("run", "")
        for step in steps
        if "cache-hit != 'true'" in step.get("if", "")
    )
    assert "conda-lock install" in on_miss
    assert "cosmosis-build-standard-library" in on_miss


@pytest.mark.parametrize("job_id", INDEPENDENT_JOBS)
def test_docs_and_downstream_jobs_test_the_requested_ref(job_id: str) -> None:
    """Nightly can point each job at a branch, with full history and a timeout.

    :param job_id: Job identifier in ``ci-reusable.yml``.
    """
    job = _reusable_job(job_id)
    (checkout,) = [
        step
        for step in job["steps"]
        if step.get("uses", "").startswith("actions/checkout@")
        and "repository" not in step.get("with", {})
    ]

    assert checkout["with"] == {"ref": "${{ inputs.ref }}", "fetch-depth": 0}
    assert job["timeout-minutes"] == "${{ inputs.ci_mode == 'nightly' && 60 || 360 }}"


def test_pr_ci_cancels_only_superseded_pull_request_runs() -> None:
    """PR entry workflow cancels superseded PR runs without cancelling manual runs."""
    workflow = yaml.safe_load((WORKFLOWS_DIR / "ci.yml").read_text(encoding="utf-8"))

    assert workflow["concurrency"] == {
        "group": (
            "${{ github.workflow }}-"
            "${{ github.event.pull_request.number || github.run_id }}"
        ),
        "cancel-in-progress": "${{ github.event_name == 'pull_request' }}",
    }
    for job_name, job in workflow["jobs"].items():
        assert "concurrency" not in job, f"Job {job_name!r} should not set concurrency"


@pytest.mark.parametrize(
    "workflow_file",
    ["ci-reusable.yml", "nightly.yml"],
)
def test_reusable_and_nightly_workflows_do_not_cancel_runs(
    workflow_file: str,
) -> None:
    """Reusable and nightly workflows do not declare concurrency cancellation.

    :param workflow_file: Workflow filename under ``.github/workflows/``.
    """
    workflow = yaml.safe_load(
        (WORKFLOWS_DIR / workflow_file).read_text(encoding="utf-8")
    )

    assert "concurrency" not in workflow
    for job_name, job in workflow["jobs"].items():
        assert (
            "concurrency" not in job
        ), f"Job {job_name!r} in {workflow_file} should not set concurrency"
