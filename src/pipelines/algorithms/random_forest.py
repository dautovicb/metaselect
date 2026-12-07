from sklearn.ensemble import RandomForestClassifier

from ..base import CandidatePipeline


class RandomForestPipeline(CandidatePipeline):
    def make_estimator(self, n_classes):
        # the fixed seed makes the random choices of rows and features repeatable.
        # different samples give the trees different views of the data. combining
        # their predictions makes the result less dependent on any single tree.
        return RandomForestClassifier(
            n_estimators=100, criterion="gini", max_depth=None, min_samples_split=2,
            min_samples_leaf=1, max_features="sqrt", bootstrap=True, class_weight=None,
            random_state=42, n_jobs=1,
        )
