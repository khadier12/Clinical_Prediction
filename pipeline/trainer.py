import os

from patterns.clinical_builder import ClinicalModelBuilder


def train_model():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "Data")
    os.makedirs(data_dir, exist_ok=True)

    builder = (
        ClinicalModelBuilder(os.path.join(data_dir, "patient.csv"))
        .prepare_data()
        .build_model()
        .train()
        .evaluate()
    )
    system = builder.build()
    system.save(os.path.join(data_dir, "model.pkl"), os.path.join(data_dir, "scaler.pkl"))

    print("========== TRAINING / EVALUATION ==========")
    for name, value in builder.metrics.items():
        print(f"{name}: {value:.4f}")
    return system, builder.metrics


if __name__ == "__main__":
    train_model()
