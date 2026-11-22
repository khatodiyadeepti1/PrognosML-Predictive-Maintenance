from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

folders = [
    ROOT / "data" / "processed" / "feature_engineered" / "C-MAPSS",
    ROOT / "data" / "processed" / "C-MAPSS",
    ROOT / "data" / "raw" / "C-MAPSS"
]

for folder in folders:
    print(f"\nFolder: {folder}")
    print("Exists:", folder.exists())

    if folder.exists():
        for file in folder.iterdir():
            print(" ", file.name)