import numpy as np
from webplanner.ranking.conditional_logit import pack, penalised_nll, resolve_chosen
from webplanner.ranking.features import CandidateSet
from webplanner.types import DeviceSize

def test_variable_catalogues_preserve_masked_objective_and_gradient():
    sizes = [DeviceSize(4, 2), DeviceSize(5, 3), DeviceSize(6, 3)]
    cases = [
        CandidateSet("first", sizes[:2], [[1., 2.], [-1., 0.]], [True, True], ["a", "b"], 1),
        CandidateSet("second", sizes, [[0., 1.], [10., 10.], [2., -1.]],
                     [True, False, True], ["a", "b"], 2),
    ]
    X, mask = pack(cases)
    chosen = resolve_chosen(cases, [sizes[1], np.int64(2)])
    np.testing.assert_array_equal(mask, [[True, True, False], [True, False, True]])
    np.testing.assert_array_equal(X[0, 2], [0., 0.])
    X = np.where(mask[..., None], X, 0.)
    beta, l2 = np.array([.2, -.3]), .7
    loss, gradient = penalised_nll(beta, X, mask, chosen, l2)
    expected = .5 * l2 * float(beta @ beta)
    for features, allowed, index in zip(X, mask, chosen):
        utilities = features @ beta
        expected -= utilities[index] - np.log(np.exp(utilities[allowed]).sum())
    assert np.isclose(loss, expected)
    step = 1e-6
    numerical = []
    for column in np.eye(2):
        high = penalised_nll(beta + step * column, X, mask, chosen, l2)[0]
        low = penalised_nll(beta - step * column, X, mask, chosen, l2)[0]
        numerical.append((high - low) / (2 * step))
    np.testing.assert_allclose(gradient, numerical, rtol=1e-8, atol=1e-9)
    np.testing.assert_array_equal(cases[1].X[1], [10., 10.])
