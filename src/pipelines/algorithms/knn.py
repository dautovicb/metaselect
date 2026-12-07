from sklearn.neighbors import KNeighborsClassifier

from ..base import CandidatePipeline


class KNNPipeline(CandidatePipeline):
    # distances depend on units, so a large salary range could drown out age differences.
    scale = True

    def make_estimator(self, n_classes):
        # each of the five nearest training rows gets one vote. five stays fixed
        # so the rule is the same across datasets.
        return KNeighborsClassifier(
            n_neighbors=5, weights="uniform", algorithm="brute", metric="euclidean", n_jobs=1,
        )
