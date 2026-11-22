from app.services.prediction_service import (
    get_available_engines,
    predict_rul
)

print("\n========== PROGNOSML RUL TEST ==========\n")

# Test all four C-MAPSS datasets
for dataset in ["FD001", "FD002", "FD003", "FD004"]:

    print(f"\nTesting {dataset}...")

    try:
        # Get available engines
        engines = get_available_engines(dataset)

        print("Available engines:", len(engines))

        # Select first engine
        engine_id = engines[0]

        # Generate RUL prediction
        result = predict_rul(dataset, engine_id)

        print("Prediction successful!")
        print("Dataset:", result["dataset"])
        print("Engine:", result["engine_id"])
        print("Latest cycle:", result["cycle"])
        print("Predicted RUL:", result["predicted_rul"], "cycles")

    except Exception as error:
        print("ERROR:", error)

print("\n========== TEST COMPLETED ==========")