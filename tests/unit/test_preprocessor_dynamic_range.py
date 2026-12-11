import numpy as np
import pytest
from webplanner.data.preprocessing import Preprocessor
from webplanner.types import Volume


@pytest.mark.parametrize("raw", [[-3e38, -1e38, 1e38, 3e38] * 2, [-3e38, 3e38] * 4])
def test_large_finite_training_values_do_not_overflow_statistics(raw):
    values = np.array(raw, dtype=np.float32).reshape(2, 2, 2)
    volume = Volume(values, (1., 1., 1.))
    pre = Preprocessor(spacing=1., lower_percentile=0, upper_percentile=100).fit(
        [volume], [np.ones_like(values)])
    expected = (values.astype(float) - values.mean(dtype=float)) / values.std(dtype=float)
    assert np.isfinite([pre.clip_low, pre.clip_high, pre.mean, pre.std]).all()
    actual = pre.transform(volume).array
    assert actual.dtype == np.float32 and np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_inference_values_are_not_clipped_into_valid_features(bad):
    pre = Preprocessor(spacing=1., clip_low=0, clip_high=10, mean=5, std=2)
    values = np.ones((2, 2, 2))
    values.flat[0] = bad
    with pytest.raises(ValueError, match="finite"):
        pre.transform(Volume(values, (1., 1., 1.)))
