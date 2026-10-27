from pathlib import Path
import joblib
import torch
from torch import nn
from ipgd.paths import DEFAULT_OUTPUT_DIR
HIDDEN_DIMS = [128,64,32,16,8]


class DNN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        layers = []
        previous_dim = input_dim

        for hidden_dim in HIDDEN_DIMS:
            layers.extend(
                [
                    nn.Linear(previous_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                ]
            )
            previous_dim = hidden_dim

        layers.append(nn.Linear(previous_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def save_artifacts(
    model,
    preprocessor,
    label_encoder,
    dataset_name,
    input_dim,
    categorical_columns,
    numerical_columns,
    output_dir,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / f"{dataset_name}_model.pt"
    preprocessor_path = output_dir / f"{dataset_name}_preprocessor.joblib"
    label_encoder_path = output_dir / f"{dataset_name}_label_encoder.joblib"

    torch.save(
        {
            "dataset_name": dataset_name,
            "input_dim": input_dim,
            "categorical_columns": categorical_columns,
            "numerical_columns": numerical_columns,
            "classes": label_encoder.classes_.tolist(),
            "hidden_dims": HIDDEN_DIMS,
            "linear_layer_count": len(HIDDEN_DIMS) + 1,
            "model_state_dict": model.state_dict(),
        },
        model_path,
    )
    joblib.dump(preprocessor, preprocessor_path)
    joblib.dump(label_encoder, label_encoder_path)

    print("\nSaved artifacts:")
    print(f"Model       : {model_path}")
    print(f"Preprocessor: {preprocessor_path}")
    print(f"LabelEncoder: {label_encoder_path}")


def load_saved_artifacts(dataset_name, models_dir, device):
    models_dir = Path(models_dir)
    model_path = models_dir / f"{dataset_name}_model.pt"
    preprocessor_path = models_dir / f"{dataset_name}_preprocessor.joblib"
    label_encoder_path = models_dir / f"{dataset_name}_label_encoder.joblib"

    missing_paths = [
        path
        for path in [model_path, preprocessor_path, label_encoder_path]
        if not path.exists()
    ]
    if missing_paths:
        missing = ", ".join(str(path) for path in missing_paths)
        raise FileNotFoundError(f"Missing model artifact(s): {missing}")

    checkpoint = torch.load(model_path, map_location=device)
    input_dim = checkpoint["input_dim"]

    model = DNN(input_dim=input_dim)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    preprocessor = joblib.load(preprocessor_path)
    label_encoder = joblib.load(label_encoder_path)

    return model, preprocessor, label_encoder, checkpoint
