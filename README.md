Working in a command line environment is recommended for ease of use with git and dvc. If on Windows, WSL1 or 2 is recommended.

# Environment Set up (pip or conda)
* Option 1: use the supplied file `environment.yml` to create a new environment with conda
* Option 2: use the supplied file `requirements.txt` to create a new environment with pip
    
## Repositories
* Create a directory for the project and initialize git.
    * As you work on the code, continually commit changes. Trained models you want to use in production must be committed to GitHub.
* Connect your local git repo to GitHub.
* Setup GitHub Actions on your repo. You can use one of the pre-made GitHub Actions if at a minimum it runs pytest and flake8 on push and requires both to pass without error.
    * Make sure you set up the GitHub Action to have the same version of Python as you used in development.

# Data
* Download census.csv and commit it to dvc.
* This data is messy, try to open it in pandas and see what you get.
* To clean it, use your favorite text editor to remove all spaces.

# Model
* Using the starter code, write a machine learning model that trains on the clean data and saves the model. Complete any function that has been started.
* Write unit tests for at least 3 functions in the model code.
* Write a function that outputs the performance of the model on slices of the data.
    * Suggestion: for simplicity, the function can just output the performance on slices of just the categorical features.
* Write a model card using the provided template.

# API Creation
*  Create a RESTful API using FastAPI this must implement:
    * GET on the root giving a welcome message.
    * POST that does model inference.

# Project Implementation

Developer: Marcus Landry

GitHub repository:
https://github.com/Mjlandry1/Deploying-a-Scalable-ML-Pipeline-with-FastAPI

## Dataset Attribution

The supplied census.csv appears to be adapted from:

Becker, B. & Kohavi, R. (1996). Adult [Dataset].
UCI Machine Learning Repository.
https://doi.org/10.24432/C5XW20

Original dataset license: CC BY 4.0.
https://creativecommons.org/licenses/by/4.0/

## Reproduce the Pipeline

Python 3.10 is recommended.

Install the dependencies:

    python -m pip install -r requirements.txt
    python -m pip install flake8 httpx dvc

Retrieve the DVC-tracked dataset:

    dvc pull

Train and evaluate the model:

    python train_model.py

Run the unit tests:

    python -m pytest -v

Check code quality:

    python -m flake8 . --max-line-length=127

## Run the API

Start the local server:

    python -m uvicorn main:app --host 127.0.0.1 --port 42239

In a separate terminal:

    python local_api.py

Interactive API documentation:

http://127.0.0.1:42239/docs

## Project Documentation

- model_card.md: Model details and evaluation.
- slice_output.txt: Categorical performance analysis.
- model/: Serialized model and preprocessing artifacts.
- screenshots/: Submission evidence.
- dvc_storage/: Repository-contained DVC storage.

