import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from patterns.clinical_builder import ClinicalDiagnosisSystem, ClinicalModelBuilder


def test_builder_trains_and_predicts(tmp_path):
    rng = np.random.default_rng(42)
    n = 120
    data = pd.DataFrame({
        "Pregnancies": rng.integers(0, 8, n),
        "Glucose": rng.normal(120, 25, n),
        "BloodPressure": rng.normal(75, 10, n),
        "BMI": rng.normal(28, 5, n),
        "Age": rng.integers(18, 75, n),
    })
    data["Outcome"] = (data["Glucose"] > 120).astype(int)
    path = tmp_path / "patients.csv"
    data.to_csv(path, index=False)
    builder = ClinicalModelBuilder(path).prepare_data().build_model().train().evaluate()
    result = builder.build().predict({
        "Pregnancies": 2, "Glucose": 150, "BloodPressure": 75, "BMI": 29, "Age": 40
    })
    assert result["prediction"] in (0, 1)
    assert 0 <= result["probability"] <= 1
    assert "accuracy" in builder.metrics


def test_save_and_load(tmp_path):
    x = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    scaler = StandardScaler().fit(x)
    model = LogisticRegression().fit(scaler.transform(x), y)
    product = ClinicalDiagnosisSystem(model, scaler, feature_names=("Glucose",))
    mp, sp = tmp_path / "model.pkl", tmp_path / "scaler.pkl"
    product.save(mp, sp)
    restored = ClinicalDiagnosisSystem.load(mp, sp)
    assert restored.predict({"Glucose": 2.5})["prediction"] == 1
