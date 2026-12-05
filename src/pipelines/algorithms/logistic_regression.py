from sklearn.linear_model import LogisticRegression

from ..base import CandidatePipeline


class LogisticRegressionPipeline(CandidatePipeline):
    # scaling keeps the penalty on coefficients comparable across different input units.
    scale = True

    def make_estimator(self, n_classes):
        # each input gets a weight. limiting large weights helps keep one input
        # from having too much influence just because it fits these training rows.
        return LogisticRegression(
            solver="lbfgs", C=1.0, l1_ratio=0, fit_intercept=True, max_iter=1000,
            tol=0.0001, class_weight=None, random_state=42,
        )
