# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Unknown CI-test keyword arguments are reported instead of silently ignored."""

import warnings

import numpy as np
import pytest

from causalts.ci_tests import _REGISTRY, create_ci_test, register_ci_test
from causalts.ci_tests.cit_test import CIT_Base


@pytest.fixture
def data():
    rng = np.random.default_rng(2)
    data = rng.normal(size=(150, 3))
    data[:, 1] += 0.3 * data[:, 0]
    return data


def _build(name, data, **kwargs):
    """Construct the test and return it with the UserWarnings raised."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        test = create_ci_test(name, data, **kwargs)
    return test, [w for w in caught if issubclass(w.category, UserWarning)]


def _unknown_warnings(caught):
    return [w for w in caught if "unknown keyword argument" in str(w.message)]


@pytest.mark.parametrize(
    ("name", "kwargs", "key", "suggestion"),
    [
        (
            "rcot",
            {"device": "cpu", "approx": "perm", "nperms": 5000},
            "nperms",
            "nperm",
        ),
        ("kci", {"device": "cpu", "approx": "perm", "nperm": 7}, "nperm", "nperms"),
        ("kci", {"device": "cpu", "widht_x": 0.01}, "widht_x", "width_x"),
        ("pcm", {"regressor": "tree"}, "regressor", "regressors"),
    ],
)
def test_unknown_keyword_is_reported(data, name, kwargs, key, suggestion):
    _test, caught = _build(name, data, **kwargs)
    unknown = _unknown_warnings(caught)
    assert len(unknown) == 1
    message = str(unknown[0].message)
    assert repr(key) in message
    assert repr(suggestion) in message


def test_unknown_keyword_keeps_the_default(data):
    test, _caught = _build("rcot", data, device="cpu", approx="perm", nperms=5000)
    assert test.nperm == 200


def test_kci_without_extra_options_is_quiet(data):
    _test, caught = _build("kci", data, device="cpu")
    assert _unknown_warnings(caught) == []


@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("rcot", {"device": "cpu", "approx": "perm", "nperm": 7}),
        (
            "kci",
            {
                "device": "cpu",
                "approx": "perm",
                "nperms": 7,
                "width_x": 0.5,
                "width_y": 0.5,
                "width_xz": 0.5,
                "width_z": 0.5,
                "lamda": 0.01,
                "thresh": 1e-4,
            },
        ),
        ("pcm", {"regressors": ("spline_select",), "projection": "spline_select"}),
        (
            "pcm",
            {"device": "cpu", "seed": 3, "min_samples": 20, "order_independent": True},
        ),
        ("parcorr-gpu", {"device": "cpu", "seed": 3, "cache_dir": None}),
    ],
)
def test_valid_options_are_quiet(data, name, kwargs):
    _test, caught = _build(name, data, **kwargs)
    assert _unknown_warnings(caught) == []


def test_valid_kci_options_still_apply(data):
    test, _caught = _build(
        "kci", data, device="cpu", approx="perm", nperms=7, width_x=0.5
    )
    assert test.nperms == 7
    assert test.kci_ci_kwargs["nperms"] == 7
    assert test.width_x == 0.5


def test_cpu_only_test_still_drops_device(data):
    test, caught = _build("parcorr", data, device="cpu")
    assert type(test).__name__ == "PartialCorr"
    assert _unknown_warnings(caught) == []


def test_registered_custom_test_is_checked_and_can_declare_options(data):
    @register_ci_test("_unknown_kwargs_probe")
    class Probe(CIT_Base):
        _kwarg_options = frozenset({"bandwidth"})

        def __init__(self, data, **kwargs):
            super().__init__(data=data, method="probe", **kwargs)
            self.bandwidth = kwargs.get("bandwidth", 1.0)

    try:
        test, caught = _build("_unknown_kwargs_probe", data, bandwidth=2.0)
        assert test.bandwidth == 2.0
        assert _unknown_warnings(caught) == []

        _test, caught = _build("_unknown_kwargs_probe", data, band_width=2.0)
        unknown = _unknown_warnings(caught)
        assert len(unknown) == 1
        assert "'band_width'" in str(unknown[0].message)
        assert "'bandwidth'" in str(unknown[0].message)
    finally:
        _REGISTRY.pop("_unknown_kwargs_probe", None)


def test_unrelated_type_error_still_propagates(data):
    @register_ci_test("_unknown_kwargs_raises")
    class Raises(CIT_Base):
        def __init__(self, data, **kwargs):
            super().__init__(data=data, method="raises", **kwargs)
            raise TypeError("something else went wrong")

    try:
        with pytest.raises(TypeError, match="something else went wrong"):
            create_ci_test("_unknown_kwargs_raises", data, device="cpu")
    finally:
        _REGISTRY.pop("_unknown_kwargs_raises", None)
