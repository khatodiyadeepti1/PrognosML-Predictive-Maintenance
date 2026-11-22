import json
from urllib.request import urlopen
from urllib.error import URLError, HTTPError

BASE_URL = "http://127.0.0.1:8000"

def test_api(endpoint):

    url = BASE_URL + endpoint

    print(f"\nTesting: {endpoint}")

    try:
        with urlopen(url) as response:
            result = json.loads(response.read().decode())

            print("Status:", response.status)
            print("Response:")
            print(json.dumps(result, indent=4))

    except HTTPError as error:
        print("HTTP Error:", error.code)
        print(error.read().decode())

    except URLError as error:
        print("Connection Error:", error.reason)


print("\n========== PROGNOSML RUL API TEST ==========")

# Test available datasets
test_api("/api/rul/datasets")

# Test engine availability
test_api("/api/rul/FD001/engines")

# Test RUL prediction for all four datasets
for dataset in ["FD001", "FD002", "FD003", "FD004"]:
    test_api(f"/api/rul/{dataset}/predict/1")

print("\n========== API TEST COMPLETED ==========")