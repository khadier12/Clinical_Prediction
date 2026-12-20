import os
from patterns.clinical_builder import ClinicalDiagnosisSystem


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "Data", "model.pkl")
    scaler_path = os.path.join(base_dir, "Data", "scaler.pkl")
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        print("Train first with: python -m pipeline.trainer")
        return

    system = ClinicalDiagnosisSystem.load(model_path, scaler_path)
    patients = [
        {"Pregnancies": 1, "Glucose": 85, "BloodPressure": 66, "BMI": 22.0, "Age": 25},
        {"Pregnancies": 5, "Glucose": 160, "BloodPressure": 85, "BMI": 34.5, "Age": 50},
    ]
    for i, patient in enumerate(patients, 1):
        result = system.predict(patient)
        print(f"Patient {i}: {result['result']} (probabilité: {result['probability']:.2%})")


if __name__ == "__main__":
    main()
