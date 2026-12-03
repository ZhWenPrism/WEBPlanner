import numpy as np
import pytest
from webplanner.evaluation.agreement import cohen_kappa, ratings_to_table


@pytest.mark.parametrize("categories", [[0, 0, 1], [0, np.nan, 1], [0, None, 1], [[0], 1]])
@pytest.mark.parametrize("method", ["cohen", "fleiss"])
def test_declared_categories_must_be_unique_hashable_and_observed_values(categories, method):
    with pytest.raises(ValueError, match="categories"):
        if method == "cohen":
            cohen_kappa([0, 1, 0], [1, 0, 0], labels=categories, weights="linear")
        else:
            ratings_to_table([[0, 1], [1, 0]], categories)


@pytest.mark.parametrize("missing", [np.float32(np.nan), float("inf"), None])
def test_missing_object_ratings_cannot_be_encoded_as_a_category(missing):
    values = np.array([0, missing, 1], dtype=object)
    with pytest.raises(ValueError, match="missing"):
        cohen_kappa(values, np.array([0, 1, 1], dtype=object))
    with pytest.raises(ValueError, match="missing"):
        ratings_to_table(np.array([[0, missing], [1, 0]], dtype=object))


def test_custom_category_order_and_string_ratings_keep_their_encoding():
    labels = ["high", "low", "mid"]
    ratings = [["high", "mid"], ["low", "low"]]
    table, actual = ratings_to_table(ratings, labels)
    assert actual == labels and table.tolist() == [[1, 0, 1], [0, 2, 0]]
    result = cohen_kappa(["high", "mid", "low"], ["mid", "mid", "high"],
                         weights="linear", labels=labels)
    reference = cohen_kappa([0, 2, 1], [2, 2, 0], weights="linear", labels=[0, 1, 2])
    assert result.kappa == pytest.approx(reference.kappa)
