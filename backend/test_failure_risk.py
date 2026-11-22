from app.services.prediction_service import predict_failure_risk

print("\n========== PROGNOSML FAILURE RISK TEST ==========\n")

for dataset in ["FD001", "FD002", "FD003", "FD004"]:

    print(f"\nTesting {dataset}...")

    try:
        result = predict_failure_risk(dataset, 1)

        print("Prediction successful!")
        print("Dataset:", result["dataset"])
        print("Engine:", result["engine_id"])
        print("Cycle:", result["cycle"])
        print("Predicted Risk:", result["predicted_risk"])

        print("Risk Probabilities:")

        for risk, probability in result["probabilities"].items():
            print(f"  {risk}: {probability * 100:.2f}%")

    except Exception as error:
        print("ERROR:", error)

print("\n========== TEST COMPLETED ==========")