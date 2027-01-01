import numpy as np
from ranking_cases import make_cases
from webplanner.ranking.conditional_logit import ConditionalLogit

class ExtendedRanker(ConditionalLogit):
    pass

def test_ranker_files_preserve_subclass_factory_predictions_and_wire_fields(tmp_path):
    cases = make_cases()
    model = ExtendedRanker().fit(cases)
    expected = model.to_dict()
    assert set(expected) == {
        "model", "l2", "standardize", "max_iter", "tol", "infeasible_chosen", "names",
        "beta", "mean", "scale", "n_cases", "n_iter", "converged", "n_added_chosen"}
    restored = ExtendedRanker.load(model.save(tmp_path / "ranker.json"))
    assert type(restored) is ExtendedRanker
    assert restored.to_dict() == expected
    for case in cases:
        np.testing.assert_array_equal(restored.predict_proba(case), model.predict_proba(case))
    assert restored.coef_ == model.coef_
    legacy = {key: value for key, value in expected.items()
              if key not in ("n_cases", "n_iter", "converged", "n_added_chosen", "infeasible_chosen")}
    restored = ExtendedRanker.from_dict(legacy)
    assert restored.n_cases_ == restored.n_iter_ == restored.n_added_chosen_ == 0
    assert restored.converged_ is True and restored.infeasible_chosen == "add"
    np.testing.assert_array_equal(restored.predict_proba(cases[0]), model.predict_proba(cases[0]))
