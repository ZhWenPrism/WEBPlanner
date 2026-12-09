import numpy as np

from webplanner.ranking.features import CandidateSet
from webplanner.types import DeviceSize


def make_cases(n=12, scale=1., shift=0.):
    sizes = [DeviceSize(4., 3.), DeviceSize(5., 3.)]
    return [CandidateSet(
        case_id=f"case-{i}", sizes=sizes,
        X=np.array([[-1., i / max(n, 1)], [1., -i / max(n, 1)]]) * scale + shift,
        feasible=np.array([True, True]), names=["width", "shape"], chosen_index=i % 2,
        patient_id=f"patient-{i}", centre=f"centre-{i % 3}") for i in range(n)]
