import json
from urllib.request import urlopen
from urllib.error import HTTPError, URLError

BASE_URL = "http://127.0.0.1:8000"

endpoints = [
    "/api/rul/FD001/predict/1",
    "/api/rul/FD002/predict/1",
    "/api/rul/FD003/predict/1",
    "/api/rul/FD004/predict/1",

    "/api/failure-risk/FD001/predict/1",
    "/api/failure-risk/FD002/predict/1",
    "/api/failure-risk/FD003/predict/1",
    "/api/failure-risk/FD004/predict/1",

    "/api/degradation/1st_test",
    "/api/degradation/2nd_test",
    "/api/degradation/3rd_test",

    "/api/anomaly/1st_test",
    "/api/anomaly/2nd_test",
    "/api/anomaly/3rd_test",

    "/api/fault-diagnosis?filename=100_Normal_3.mat"
]

print("\n========== PROGNOSML API TESTING ==========\n")

passed = 0
failed = 0

for endpoint in endpoints:

    print("\nTesting:", endpoint)

    try:
        with urlopen(BASE_URL + endpoint) as response:

            result = json.loads(response.read().decode())

            print("Status:", response.status)
            print(json.dumps(result, indent=2))

            if response.status == 200:
                passed += 1

    except (HTTPError, URLError, Exception) as error:

        failed += 1
        print("FAILED:", error)

print("\n========== FINAL API SUMMARY ==========")
print("Passed:", passed)
print("Failed:", failed)
print("Total:", len(endpoints))