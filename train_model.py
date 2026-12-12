from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from ml.data import process_data
from ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    performance_on_categorical_slice,
    save_model,
    train_model,
)


# Locate project directories dynamically.
project_path = Path(__file__).resolve().parent
data_path = project_path / "data" / "census.csv"
model_dir = project_path / "model"
model_dir.mkdir(exist_ok=True)

# Load the original census dataset.
data = pd.read_csv(data_path)

print(f"Original records: {len(data):,}")

# Remove whitespace from column names and categorical values.
data.columns = data.columns.str.strip()

for col in data.select_dtypes(include="object"):
    data[col] = data[col].str.strip()

# Preserve missing categorical information explicitly.
data = data.replace("?", "Unknown")

# Remove exact duplicate records before splitting.
data = data.drop_duplicates().reset_index(drop=True)

print(f"Cleaned records: {len(data):,}")

# Preserve the salary distribution in both datasets.
train, test = train_test_split(
    data,
    test_size=0.20,
    random_state=42,
    stratify=data["salary"],
)

print(f"Training records: {len(train):,}")
print(f"Testing records: {len(test):,}")

# Categorical features provided by Udacity.
cat_features = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]

# Fit preprocessing objects using training data only.
X_train, y_train, encoder, lb = process_data(
    train,
    categorical_features=cat_features,
    label="salary",
    training=True,
)

# Transform testing data using the fitted objects.
X_test, y_test, _, _ = process_data(
    test,
    categorical_features=cat_features,
    label="salary",
    training=False,
    encoder=encoder,
    lb=lb,
)

print(f"Processed training shape: {X_train.shape}")
print(f"Processed testing shape: {X_test.shape}")

# Train the Random Forest classifier.
model = train_model(X_train, y_train)

# Save the trained model and preprocessing objects.
save_model(model, model_dir / "model.pkl")
save_model(encoder, model_dir / "encoder.pkl")
save_model(lb, model_dir / "lb.pkl")

# Reload saved artifacts to verify serialization.
model = load_model(model_dir / "model.pkl")
encoder = load_model(model_dir / "encoder.pkl")
lb = load_model(model_dir / "lb.pkl")

print(f"Label classes: {lb.classes_}")

# Evaluate the model on unseen testing data.
preds = inference(model, X_test)

p, r, fb = compute_model_metrics(y_test, preds)

print("\n===== OVERALL MODEL PERFORMANCE =====")
print(f"Precision: {p:.4f}")
print(f"Recall:    {r:.4f}")
print(f"F1:        {fb:.4f}")

# Evaluate every categorical feature and its unique values.
slice_path = project_path / "slice_output.txt"

with open(slice_path, "w") as file:
    for col in cat_features:
        for slicevalue in sorted(test[col].unique()):

            count = test[test[col] == slicevalue].shape[0]

            p, r, fb = performance_on_categorical_slice(
                test,
                col,
                slicevalue,
                cat_features,
                "salary",
                encoder,
                lb,
                model,
            )

            print(
                f"{col}: {slicevalue}, Count: {count:,}",
                file=file,
            )

            print(
                f"Precision: {p:.4f} | "
                f"Recall: {r:.4f} | F1: {fb:.4f}",
                file=file,
            )

            print(file=file)

print(f"\nSlice report saved to: {slice_path}")
print(f"Model artifacts saved to: {model_dir}")
