import numpy as np
import pytest
from webplanner.ranking.review_flag import ReviewFlag, fit_tau, flag

@pytest.mark.parametrize("updates", [
    {"tau": -1.}, {"tau": np.nan}, {"tau": np.complex128(.3+.1j)},
    {"quantile": 2.}, {"quantile": np.nan}, {"quantile": [.2]},
    {"n_development": -1}, {"n_development": 1.5}, {"n_development": True},
])
@pytest.mark.parametrize("encoded", [False, True])
def test_invalid_review_state_is_rejected_before_use(updates, encoded):
    saved = dict(tau=.3, quantile=.2, n_development=10)
    saved.update(updates)
    with pytest.raises(ValueError):
        ReviewFlag.from_dict(saved) if encoded else ReviewFlag(**saved)

@pytest.mark.parametrize("value", [np.complex128(.3+.1j), "0.3"])
def test_complex_and_text_probabilities_are_not_silently_coerced(value):
    with pytest.raises(ValueError, match="probabilit"):
        fit_tau(np.asarray([value]))
    with pytest.raises(ValueError, match="probabilit"):
        flag(value, .5)

def test_review_state_roundtrip_preserves_quantile_and_strict_flags(tmp_path):
    probabilities = np.array([.1, .3, .8, .9])
    fitted = ReviewFlag.fit(probabilities, .25)
    loaded = ReviewFlag.load(fitted.save(tmp_path / "review.json"))
    assert loaded.to_dict() == fitted.to_dict()
    assert fitted.tau == float(np.quantile(probabilities, .25))
    np.testing.assert_array_equal(loaded(probabilities), probabilities < fitted.tau)
    assert loaded(loaded.tau) is False
