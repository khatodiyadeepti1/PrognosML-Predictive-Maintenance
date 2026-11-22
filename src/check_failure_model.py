from pathlib import Path
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "failure_risk_classifier.pkl"

saved = joblib.load(MODEL_PATH)

print("Loaded object type:", type(saved))

if isinstance(saved, dict):
    print("\nSaved keys:", saved.keys())

    for key, value in saved.items():
        if key == "model":
            print("Model:", type(value))
        elif hasattr(value, "__len__"):
            print(f"{key}: {value}")
        else:
            print(f"{key}: {type(value)}")
else:
    print("Model:", saved)