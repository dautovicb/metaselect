from xgboost import XGBClassifier

from ..base import CandidatePipeline


class XGBoostPipeline(CandidatePipeline):
    def make_estimator(self, n_classes):
        # for stay/cancel, one probability is enough. for low/medium/high we
        # need three probabilities so the model can choose the most likely answer.
        # the objective guides learning. log loss measures how much probability
        # went to the true answer. the runner scores the final labels with macro-f1.
        if n_classes == 2:
            target_settings = {"objective": "binary:logistic", "eval_metric": "logloss"}
        else:
            target_settings = {
                "objective": "multi:softprob", "eval_metric": "mlogloss", "num_class": n_classes,
            }

        # a task with three possible answers needs the three-class settings even if
        # the caller accidentally passes settings from a yes/no task.
        for name, value in (self.config or {}).items():
            if name in ("objective", "eval_metric", "num_class") and value != target_settings.get(name):
                raise ValueError(f"{name} must agree with the observed training classes")

        # trees learn in order. if early trees give some customers too high a score,
        # a later tree can learn a correction for customers with similar inputs.
        return XGBClassifier(
            booster="gbtree", device="cpu", tree_method="hist", n_estimators=100,
            learning_rate=0.1, max_depth=6, min_child_weight=1, subsample=1,
            colsample_bytree=1, gamma=0, reg_alpha=0, reg_lambda=1, n_jobs=1,
            random_state=42, **target_settings,
        )
