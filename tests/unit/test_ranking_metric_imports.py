from webplanner.ranking.metrics import ranking_metrics
from webplanner.ranking.model_selection import ranking_metrics as old_metrics

def test_existing_ranking_metric_imports_remain_available():
    assert ranking_metrics is old_metrics
