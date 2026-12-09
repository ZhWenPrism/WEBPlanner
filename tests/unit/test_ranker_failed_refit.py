from types import SimpleNamespace

import numpy as np
import pytest

from ranking_cases import make_cases
from webplanner.ranking import conditional_logit as module


@pytest.mark.parametrize("failure", ["exception", "nonfinite", "shape"])
def test_failed_refit_keeps_previous_scaling_and_predictions(monkeypatch, failure):
    original = make_cases()
    model = module.ConditionalLogit().fit(original)
    saved = model.to_dict()
    before = model.predict_proba(original[0]).copy()

    def failed(*args, **kwargs):
        if failure == "exception":
            raise RuntimeError("synthetic optimizer failure")
        return SimpleNamespace(x=np.array([float("nan"), 0.]) if failure == "nonfinite" else np.zeros(1),
                               fun=.1, nit=1, success=False, message="synthetic result")

    monkeypatch.setattr(module, "minimize", failed)
    with pytest.raises(RuntimeError if failure == "exception" else ValueError):
        model.fit(make_cases(scale=3., shift=4.))
    assert model.to_dict() == saved
    np.testing.assert_array_equal(model.predict_proba(original[0]), before)


def test_successful_refit_updates_scaling_and_keeps_predictions_normalised():
    model = module.ConditionalLogit().fit(make_cases())
    old = model.scale_.copy()
    cases = make_cases(scale=3., shift=4.)
    model.fit(cases)
    assert not np.array_equal(model.scale_, old)
    for case in cases:
        assert np.isclose(model.predict_proba(case).sum(), 1.)
