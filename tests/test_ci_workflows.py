"""Workflow configuration tests for CI concurrency and run cancellation."""

from pathlib import Path

import pytest
import yaml

WORKFLOWS_DIR = Path(__file__).resolve().parents[1] / ".github/workflows"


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
