from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from ml.data import apply_label, process_data
from ml.model import inference, load_model


# Input schema provided by Udacity.
class Data(BaseModel):
    age: int = Field(..., example=37)
    workclass: str = Field(..., example="Private")
    fnlgt: int = Field(..., example=178356)
    education: str = Field(..., example="HS-grad")
    education_num: int = Field(..., example=10, alias="education-num")
    marital_status: str = Field(
        ..., example="Married-civ-spouse", alias="marital-status"
    )
    occupation: str = Field(..., example="Prof-specialty")
    relationship: str = Field(..., example="Husband")
    race: str = Field(..., example="White")
    sex: str = Field(..., example="Male")
    capital_gain: int = Field(..., example=0, alias="capital-gain")
    capital_loss: int = Field(..., example=0, alias="capital-loss")
    hours_per_week: int = Field(..., example=40, alias="hours-per-week")
    native_country: str = Field(..., example="United-States", alias="native-country")


# Locate and load trained artifacts.
model_dir = Path(__file__).resolve().parent / "model"

encoder = load_model(model_dir / "encoder.pkl")
model = load_model(model_dir / "model.pkl")

# Initialize the REST API.
app = FastAPI(
    title="Census Income Prediction API",
    description="Predict income categories using a Random Forest classifier.",
    version="1.0.0",
)


@app.get("/")
async def get_root():
    """Return a welcome message."""

    return {"message": "Welcome to the Census Income Prediction API!"}


@app.post("/data/")
async def post_inference(data: Data):
    """Process census information and predict an income category."""

    # Convert the Pydantic model into a dictionary.
    data_dict = data.dict()

    # Restore the original census column names.
    data = {k.replace("_", "-"): [v] for k, v in data_dict.items()}
    data = pd.DataFrame.from_dict(data)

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

    # Apply the same cleaning rules used during training.
    for col in cat_features:
        data[col] = data[col].str.strip()

    data = data.replace("?", "Unknown")

    # Reuse the trained encoder without fitting it again.
    data_processed, _, _, _ = process_data(
        data,
        categorical_features=cat_features,
        training=False,
        encoder=encoder,
    )

    # Generate a prediction using the saved model.
    prediction = inference(model, data_processed)

    # Convert the binary prediction into a readable income category.
    return {"result": apply_label(prediction)}
