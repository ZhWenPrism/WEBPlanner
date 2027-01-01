import numpy as np
import pytest
from unittest.mock import Mock
from ranking_cases import make_cases
from webplanner.ranking.conditional_logit import ConditionalLogit
from webplanner.ranking import model_selection as module

@pytest.mark.parametrize("key", ["l2", "tol"])
@pytest.mark.parametrize("value", [np.complex64(1+1j), np.complex128(1+0j), np.array([.1])])
def test_ranker_requires_real_scalar_settings(key, value):
    with pytest.raises(ValueError, match=key):
        ConditionalLogit(**{key: value})

@pytest.mark.parametrize("kind", ["select", "nested", "loco"])
def test_complex_search_grid_fails_before_fit(kind, monkeypatch):
    fit = Mock(side_effect=AssertionError("fitting started"))
    monkeypatch.setattr(module.ConditionalLogit, "fit", fit)
    cases = make_cases()
    groups = [case.patient_id for case in cases]
    grid = np.array([.1+1j, 1+0j])
    with pytest.raises(ValueError, match="l2 grid"):
        if kind == "select":
            module.select_l2(cases, None, groups, grid, n_splits=2)
        elif kind == "nested":
            module.nested_cv(cases, None, groups, grid, n_outer=2, n_inner=2)
        else:
            module.leave_one_centre_out(cases, None, [case.centre for case in cases], groups, grid, n_inner=2)
    fit.assert_not_called()

def test_numpy_real_scalars_remain_valid():
    fitted = ConditionalLogit(l2=np.float32(.1), tol=np.float64(1e-6))
    assert fitted.l2 == float(np.float32(.1)) and fitted.tol == 1e-6
