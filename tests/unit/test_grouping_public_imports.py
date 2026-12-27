from webplanner.ranking.grouping import check_no_overlap, group_kfold
from webplanner.ranking.model_selection import check_no_overlap as old_check, group_kfold as old_fold

def test_existing_grouped_split_imports_remain_available():
    assert group_kfold is old_fold
    assert check_no_overlap is old_check
