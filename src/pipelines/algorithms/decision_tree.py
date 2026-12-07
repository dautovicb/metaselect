from sklearn.tree import DecisionTreeClassifier

from ..base import CandidatePipeline


class DecisionTreePipeline(CandidatePipeline):
    def make_estimator(self, n_classes):
        # a tree can ask "is age under 30?" and then ask another question on each
        # branch. measuring age in months changes the cutoff to 360 but sends the
        # same people down each branch, so the benchmark skips scaling here.
        return DecisionTreeClassifier(
            criterion="gini", splitter="best", max_depth=None, min_samples_split=2,
            min_samples_leaf=1, max_features=None, class_weight=None, random_state=42,
        )
