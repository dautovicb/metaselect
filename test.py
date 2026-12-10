import pandas as pd
from src.pipelines import build_pipeline

train = pd.DataFrame({
    0: [0, 1, 0, 1, 0, 1],
    1: [1, 0, 1, 0, 1, 0],
})
model = build_pipeline("decision_tree").fit(train, train[0])
prep = model.pipeline_["preprocess"]

for test in (train, train[[1, 0]]):
    print("Column order:", test.columns.tolist())
    print("First two transformed rows:", prep.transform(test)[:2].tolist())
    print("Predictions:", model.predict(test).tolist())