"""Builder pattern for assembling the clinical diabetes diagnosis system."""
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

from utils.preprocessing import prepare_data


@dataclass
class ClinicalDiagnosisSystem:
    """Product: trained classifier and fitted scaler used for patient diagnosis."""

    model: object
    scaler: object
    feature_names: tuple = ("Pregnancies", "Glucose", "BloodPressure", "BMI", "Age")

    def predict(self, patient_data):
        """Return the predicted class and diabetes probability for one patient."""
        if hasattr(patient_data, "to_dict"):
            patient_data = patient_data.to_dict()
        values = np.asarray([[patient_data[name] for name in self.feature_names]], dtype=float)
        scaled = self.scaler.transform(values)
        prediction = int(self.model.predict(scaled)[0])
        probability = (
            float(self.model.predict_proba(scaled)[0][1])
            if hasattr(self.model, "predict_proba") else None
        )
        return {
            "prediction": prediction,
            "result": "Diabétique" if prediction == 1 else "Non diabétique",
            "probability": probability,
        }

    def save(self, model_path, scaler_path):
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        Path(scaler_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, model_path)
        joblib.dump(self.scaler, scaler_path)

    @classmethod
    def load(cls, model_path, scaler_path):
        return cls(model=joblib.load(model_path), scaler=joblib.load(scaler_path))


class ClinicalModelBuilder:
    """Construct a diagnosis system through explicit, chainable steps."""

    def __init__(self, data_path, model=None):
        self.data_path = str(data_path)
        self.model = model or LogisticRegression(max_iter=1000, random_state=42)
        self.scaler = None
        self.X_train = self.X_test = self.y_train = self.y_test = None
        self.metrics = {}

    def prepare_data(self):
        (self.X_train, self.X_test, self.y_train,
         self.y_test, self.scaler) = prepare_data(self.data_path)
        return self

    def build_model(self, model=None):
        if model is not None:
            self.model = model
        return self

    def train(self):
        if self.X_train is None:
            raise ValueError("Call prepare_data() before train().")
        self.model.fit(self.X_train, self.y_train)
        return self

    def evaluate(self):
        if self.X_test is None:
            raise ValueError("Call prepare_data() before evaluate().")
        predictions = self.model.predict(self.X_test)
        self.metrics["accuracy"] = float(accuracy_score(self.y_test, predictions))
        if hasattr(self.model, "predict_proba") and len(set(self.y_test)) == 2:
            self.metrics["roc_auc"] = float(
                roc_auc_score(self.y_test, self.model.predict_proba(self.X_test)[:, 1])
            )
        return self

    def build(self):
        if self.scaler is None:
            raise ValueError("Prepare data and train the model before build().")
        return ClinicalDiagnosisSystem(model=self.model, scaler=self.scaler)

    def save(self, model_path, scaler_path):
        self.build().save(model_path, scaler_path)
        return self
