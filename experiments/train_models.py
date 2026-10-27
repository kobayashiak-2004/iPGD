import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import argparse
import traceback
import numpy as np
import torch
import torch.optim as optim
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from ipgd.data import OPENML_DATASETS, load_openml_dataset
from ipgd.models import DNN, save_artifacts
from ipgd.preprocessing import split_columns, encode_target, build_preprocessor
from ipgd.paths import RESULTS_DIR
DEFAULT_OUTPUT_DIR = RESULTS_DIR / 'trained_models'


def train(dataset_name, epochs=20, batch_size=64, lr=0.001, output_dir=DEFAULT_OUTPUT_DIR):
    print(f"Dataset: {dataset_name}")

    X, y = load_openml_dataset(dataset_name)

    categorical_columns, numerical_columns = split_columns(X)

    print("Categorical columns:", categorical_columns)
    print("Numerical columns:", numerical_columns)

    y_encoded, label_encoder = encode_target(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded
    )

    preprocessor = build_preprocessor(
        categorical_columns=categorical_columns,
        numerical_columns=numerical_columns
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    X_train_tensor = torch.tensor(X_train_processed, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test_processed, dtype=torch.float32)

    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    input_dim = X_train_tensor.shape[1]
    model = DNN(input_dim)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for inputs, labels in train_loader:
            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch + 1}/{epochs}, Loss: {total_loss:.4f}")

    model.eval()

    with torch.no_grad():
        logits = model(X_test_tensor)
        pred = (torch.sigmoid(logits) > 0.5).float()

    y_test_np = y_test_tensor.numpy()
    pred_np = pred.numpy()

    accuracy = accuracy_score(y_test_np, pred_np)
    precision = precision_score(y_test_np, pred_np, zero_division=0)
    recall = recall_score(y_test_np, pred_np, zero_division=0)
    f1 = f1_score(y_test_np, pred_np, zero_division=0)
    conf_matrix = confusion_matrix(y_test_np, pred_np)

    print("\n評価結果")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1       : {f1:.4f}")
    print("Confusion Matrix:")
    print(conf_matrix)

    save_artifacts(
        model=model,
        preprocessor=preprocessor,
        label_encoder=label_encoder,
        dataset_name=dataset_name,
        input_dim=input_dim,
        categorical_columns=categorical_columns,
        numerical_columns=numerical_columns,
        output_dir=output_dir,
    )

    return model, preprocessor, label_encoder


def train_all_datasets(
    dataset_names,
    epochs,
    batch_size,
    lr,
    output_dir,
    continue_on_error=True,
):
    results = {}

    for index, dataset_name in enumerate(dataset_names, start=1):
        print("=" * 80)
        print(f"[{index}/{len(dataset_names)}] Training dataset: {dataset_name}")
        print("=" * 80)

        try:
            train(
                dataset_name=dataset_name,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                output_dir=output_dir,
            )
        except Exception as exc:
            results[dataset_name] = f"failed: {exc}"
            print(f"\nFailed to train {dataset_name}: {exc}")
            traceback.print_exc()

            if not continue_on_error:
                break
        else:
            results[dataset_name] = "success"

    print("\nTraining summary:")
    for dataset_name, status in results.items():
        print(f"- {dataset_name}: {status}")

    return results


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and save models for all configured OpenML datasets."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(OPENML_DATASETS.keys()),
        default=list(OPENML_DATASETS.keys()),
        help="Datasets to train. Defaults to all datasets.",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop immediately if one dataset fails.",
    )
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    train_all_datasets(args.datasets, args.epochs, args.batch_size, args.lr,
                      args.output_dir, continue_on_error=not args.stop_on_error)
