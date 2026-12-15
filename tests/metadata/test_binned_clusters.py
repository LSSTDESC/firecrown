"""Tests for the binned cluster metadata, data types and SACC extraction."""

import re
from dataclasses import replace

import numpy as np
import pytest
import sacc
from pydantic import TypeAdapter, ValidationError

from firecrown.data_functions import extract_all_binned_cluster_data
from firecrown.data_functions._utils import cov_hash
from firecrown.data_types import BinnedClusterMeasurement
from firecrown.metadata_functions import extract_all_binned_cluster_metadata_indices
from firecrown.metadata_types import (
    BinnedClusterMetadata,
    BinnedClusterObservable,
    ClusterBin,
    ClusterSurvey,
)

COUNTS = BinnedClusterObservable.COUNTS
MEAN_LOG_MASS = BinnedClusterObservable.MEAN_LOG_MASS


def cluster_bin(i_z: int, i_proxy: int) -> ClusterBin:
    """Return bin (i_z, i_proxy) of the cluster_sacc_data fixture."""
    return ClusterBin(
        z_tracer=f"z_bin_tracer_{i_z}",
        z_edges=(2.0 * (i_z - 1), 2.0 * i_z),
        proxy_tracer=f"mass_bin_tracer_{i_proxy}",
        proxy_edges=(2.0 * (i_proxy - 1), 2.0 * i_proxy),
    )


SURVEY = ClusterSurvey(name="my_survey", sky_area=4000.0)
OTHER_SURVEY = ClusterSurvey(name="not_my_survey", sky_area=4000.0)
METADATA = BinnedClusterMetadata(
    survey=SURVEY, observable=COUNTS, bins=(cluster_bin(1, 1), cluster_bin(1, 2))
)


def measurement(**overrides: object) -> BinnedClusterMeasurement:
    """Return a two-bin counts measurement, with fields replaced by overrides."""
    base = BinnedClusterMeasurement(
        data=np.array([1.0, 2.0]),
        indices=np.array([0, 1], dtype=np.int64),
        covariance_name="cov",
        metadata=METADATA,
    )
    return replace(base, **overrides)


def one_point_sacc(tracers: tuple[str, ...]) -> sacc.Sacc:
    """Return a SACC object with one cluster_counts data point on tracers."""
    s = sacc.Sacc()
    s.add_tracer("survey", "survey", 4000.0)
    s.add_tracer("bin_z", "z", 0.2, 0.4)
    s.add_tracer("bin_richness", "proxy", 1.0, 1.5)
    s.add_data_point(COUNTS.value, tracers, 1.0)
    return s


@pytest.mark.parametrize(
    "observable,survey,indices,bins",
    [
        (COUNTS, SURVEY, [0, 1], (cluster_bin(1, 1), cluster_bin(1, 2))),
        (COUNTS, OTHER_SURVEY, [2, 3], (cluster_bin(2, 1), cluster_bin(2, 2))),
        (MEAN_LOG_MASS, SURVEY, [4, 5], (cluster_bin(1, 1), cluster_bin(1, 2))),
        (MEAN_LOG_MASS, OTHER_SURVEY, [6, 7], (cluster_bin(2, 1), cluster_bin(2, 2))),
    ],
)
def test_extract_metadata_indices(
    cluster_sacc_data: sacc.Sacc,
    observable: BinnedClusterObservable,
    survey: ClusterSurvey,
    indices: list[int],
    bins: tuple[ClusterBin, ...],
) -> None:
    """Data points are grouped by observable and survey, in SACC order."""
    result = extract_all_binned_cluster_metadata_indices(cluster_sacc_data)
    assert len(result) == 4
    by_key = {(m.observable, m.survey.name): (m, idx) for m, idx in result}
    metadata, found = by_key[(observable, survey.name)]
    assert metadata == BinnedClusterMetadata(
        survey=survey, observable=observable, bins=bins
    )
    assert metadata.n_observations() == len(indices)
    np.testing.assert_array_equal(found, indices)
    assert found.dtype == np.int64


@pytest.mark.parametrize(
    "tracers,match",
    [
        (("survey", "z"), "should have 3 tracers"),
        (("z", "z", "proxy"), "should be a SurveyTracer, found BinZTracer"),
        (
            ("survey", "proxy", "proxy"),
            "should be a BinZTracer, found BinRichnessTracer",
        ),
        (("survey", "z", "z"), "should be a BinRichnessTracer, found BinZTracer"),
    ],
)
def test_extract_metadata_indices_errors(tracers: tuple[str, ...], match: str) -> None:
    """Data points need (SurveyTracer, BinZTracer, BinRichnessTracer) tracers."""
    with pytest.raises(ValueError, match=match):
        extract_all_binned_cluster_metadata_indices(one_point_sacc(tracers))


def test_extract_cluster_data(cluster_sacc_data: sacc.Sacc) -> None:
    """Each measurement holds the SACC values of its indices and the cov hash."""
    values = np.arange(float(len(cluster_sacc_data.mean)))
    for point, value in zip(cluster_sacc_data.data, values):
        point.value = value
    cluster_sacc_data.add_covariance(np.diag(values + 1.0))
    measurements = extract_all_binned_cluster_data(cluster_sacc_data)
    expected = extract_all_binned_cluster_metadata_indices(cluster_sacc_data)
    assert len(measurements) == len(expected)
    for found, (metadata, indices) in zip(measurements, expected):
        assert found == BinnedClusterMeasurement(
            data=values[indices],
            indices=indices,
            covariance_name=cov_hash(cluster_sacc_data),
            metadata=metadata,
        )


def test_extract_cluster_data_without_covariance(
    cluster_sacc_data: sacc.Sacc,
) -> None:
    """Extracting measurements needs a covariance matrix."""
    with pytest.raises(ValueError, match="should contain a covariance"):
        extract_all_binned_cluster_data(cluster_sacc_data)


def test_cluster_survey_validation() -> None:
    """A survey needs a name and a positive area."""
    with pytest.raises(ValueError, match="The survey name should not be empty."):
        ClusterSurvey(name="", sky_area=4000.0)

    with pytest.raises(ValueError, match="The survey sky_area should be positive."):
        ClusterSurvey(name="my_survey", sky_area=0.0)


def test_cluster_bin_validation() -> None:
    """Both pairs of bin edges must be increasing."""
    with pytest.raises(
        ValueError, match=re.escape("The z_edges (1.0, 1.0) should be increasing.")
    ):
        replace(cluster_bin(1, 1), z_edges=(1.0, 1.0))

    with pytest.raises(
        ValueError, match=re.escape("The proxy_edges (2.0, 1.0) should be increasing.")
    ):
        replace(cluster_bin(1, 1), proxy_edges=(2.0, 1.0))


def test_binned_cluster_metadata_validation() -> None:
    """Metadata needs at least one bin and no repeated bins."""
    with pytest.raises(ValueError, match="should have at least one bin."):
        replace(METADATA, bins=())

    with pytest.raises(ValueError, match="should not repeat a bin."):
        replace(METADATA, bins=(cluster_bin(1, 1), cluster_bin(1, 1)))


def test_binned_cluster_measurement_validation() -> None:
    """Data, indices and bins must have matching lengths."""
    with pytest.raises(ValueError, match="Data should be a 1D array."):
        measurement(data=np.ones((2, 1)))

    with pytest.raises(
        ValueError, match="Data and indices should have the same shape."
    ):
        measurement(indices=np.array([0], dtype=np.int64))

    with pytest.raises(
        ValueError, match="Data and metadata should have the same length."
    ):
        measurement(data=np.ones(3), indices=np.arange(3, dtype=np.int64))


def test_binned_cluster_measurement_eq() -> None:
    """Measurements built from the same fields are equal."""
    assert measurement() == measurement()


@pytest.mark.parametrize(
    "field,value",
    [
        ("data", np.array([1.0, 3.0])),
        ("indices", np.array([1, 2], dtype=np.int64)),
        ("covariance_name", "other"),
        ("metadata", replace(METADATA, survey=OTHER_SURVEY)),
    ],
)
def test_binned_cluster_measurement_neq(field: str, value: object) -> None:
    """Measurements differing in any one field are not equal."""
    assert measurement() != measurement(**{field: value})


def test_binned_cluster_measurement_neq_other_type() -> None:
    """A measurement is never equal to another type."""
    assert measurement() != METADATA


def test_metadata_yaml_round_trip() -> None:
    """Metadata survives a YAML round trip."""
    assert BinnedClusterMetadata.from_yaml(METADATA.to_yaml()) == METADATA


@pytest.mark.parametrize(
    "value,expected",
    [
        ("cluster_counts", COUNTS),
        ("cluster_mean_log_mass", MEAN_LOG_MASS),
        (MEAN_LOG_MASS, MEAN_LOG_MASS),
    ],
)
def test_observable_pydantic_validation(
    value: str | BinnedClusterObservable, expected: BinnedClusterObservable
) -> None:
    """Pydantic reads an observable from its SACC data type or the enum."""
    adapter = TypeAdapter(BinnedClusterObservable)
    assert adapter.validate_python(value) is expected
    assert adapter.dump_python(expected) == expected.value


def test_observable_pydantic_invalid() -> None:
    """Pydantic rejects unknown SACC data types."""
    with pytest.raises(ValidationError):
        TypeAdapter(BinnedClusterObservable).validate_python("cluster_shear")
