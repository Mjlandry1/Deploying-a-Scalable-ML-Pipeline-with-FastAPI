import requests


# Address of the locally running API.
base_url = "http://127.0.0.1:42239"

# Test the GET endpoint.
response = requests.get(base_url, timeout=10)

print("===== GET REQUEST =====")
print(f"Status code: {response.status_code}")
print(f"Response: {response.json()}")

response.raise_for_status()

# Sample census information provided by Udacity.
data = {
    "age": 37,
    "workclass": "Private",
    "fnlgt": 178356,
    "education": "HS-grad",
    "education-num": 10,
    "marital-status": "Married-civ-spouse",
    "occupation": "Prof-specialty",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}

# Send census information to the inference endpoint.
response = requests.post(
    f"{base_url}/data/",
    json=data,
    timeout=10,
)

print("\n===== POST REQUEST =====")
print(f"Status code: {response.status_code}")
print(f"Response: {response.json()}")

response.raise_for_status()
