from pathlib import Path
import joblib

# Main project directory
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Models directory
MODELS_DIR = PROJECT_ROOT / "models"

# Store loaded models
loaded_models = {}


def load_model(model_path):
    """Load a saved ML model."""

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    return joblib.load(model_path)


def get_model(model_name, relative_path):
    """Load a model once and reuse it."""

    if model_name not in loaded_models:
        model_path = MODELS_DIR / relative_path

        loaded_models[model_name] = load_model(model_path)

    return loaded_models[model_name]