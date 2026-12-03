import numpy as np
import pytest
from webplanner.evaluation.agreement import fleiss_components, fleiss_kappa, fleiss_kappa_bootstrap


@pytest.mark.parametrize("table", [
    [[1.5, 1.5], [2.5, .5]], [[-1, 4], [2, 1]], [[np.nan, 3], [1, 2]],
    [[np.inf, 0], [1, 2]], [1, 2], np.empty((0, 2)), np.empty((2, 0)),
    [[1, 2], [2, 2]], [[50_000_000, 50_000_000], [50_000_001, 50_000_000]],
])
def test_invalid_count_tables_fail_before_agreement_or_bootstrap(table):
    for call in (fleiss_components, fleiss_kappa,
                 lambda t: fleiss_kappa_bootstrap(t, n_boot=3)):
        with pytest.raises(ValueError, match="table|raters"):
            call(table)


def test_integer_count_tables_keep_the_existing_components_and_results():
    table = np.array([[3, 0], [1, 2], [2, 1]])
    pi, share, raters = fleiss_components(table)
    np.testing.assert_allclose(pi, [1., 1/3, 1/3])
    np.testing.assert_allclose(share, table / 3)
    assert raters == 3
    np.testing.assert_allclose(fleiss_kappa(table), fleiss_kappa(table.astype(float)), equal_nan=True)
