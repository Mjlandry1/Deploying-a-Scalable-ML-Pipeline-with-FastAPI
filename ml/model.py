import pickle

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import fbeta_score, precision_score, recall_score

from ml.data import process_data


def train_model(X_train, y_train):
    """Train a Random Forest classifier."""

    # Limit tree depth to reduce overfitting.
    # Balance class weights to account for income imbalance.
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )

    model.fit(X_train, y_train)
    return model


def compute_model_metrics(y, preds):
    """Calculate precision, recall, and F1."""

    precision = precision_score(y, preds, zero_division=0)
    recall = recall_score(y, preds, zero_division=0)
    fbeta = fbeta_score(y, preds, beta=1, zero_division=0)

    return precision, recall, fbeta


def inference(model, X):
    """Generate predictions using a trained model."""

    return model.predict(X)


def save_model(model, path):
    """Serialize a trained model or preprocessing object."""

    with open(path, "wb") as file:
        pickle.dump(model, file)


def load_model(path):
    """Load a previously saved trusted model artifact."""

    with open(path, "rb") as file:
        return pickle.load(file)


def performance_on_categorical_slice(
    data, column_name, slice_value,
    categorical_features, label, encoder, lb, model
):
    """Evaluate model performance on a categorical subgroup."""

    # Select records belonging to the requested subgroup.
    slice_data = data.loc[
        data[column_name] == slice_value
    ].copy()

    # Reuse the fitted encoder without retraining it.
    X_slice, y_slice, _, _ = process_data(
        slice_data,
        categorical_features=categorical_features,
        label=label,
        training=False,
        encoder=encoder,
        lb=lb,
    )

    # Generate predictions and evaluate the subgroup.
    preds = inference(model, X_slice)

    return compute_model_metrics(y_slice, preds)
