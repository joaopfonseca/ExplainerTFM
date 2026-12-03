"""Training-data generation for ExplainerTFM.

Online synthetic datasets with exact do-Shapley labels (Witter et al., 2026),
built on a copy of the DiffusionExplainerPFN generator. Restored to the
exact-label regime only (d <= 15); permutation-MC labels at d > 15 are
DiffusionExplainerPFN's scaling mechanism.
"""

from explainertfm.train.dag_generators import DAGGenerator
from explainertfm.train.do_shapley import DoShapley
from explainertfm.train.scm import StructuralCausalModel
from explainertfm.train.synthetic_data import SyntheticDataGenerator, TrainingBatchIterator

__all__ = [
    "SyntheticDataGenerator",
    "TrainingBatchIterator",
    "DAGGenerator",
    "DoShapley",
    "StructuralCausalModel",
]
