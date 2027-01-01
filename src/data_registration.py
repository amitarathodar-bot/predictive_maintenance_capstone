import os
import json
from datetime import datetime
import pandas as pd

EXPECTED_COLUMNS = [
    "Engine_RPM",
    "Lub_Oil_Pressure",
    "Fuel_Pressure",
    "Coolant_Pressure",
    "Lub_Oil_Temperature",
    "Coolant_Temperature",
    "Engine_Condition"
]

def main():
    csv_path = os.path.join("data", "engine_data.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    df = pd.read_csv(csv_path)
    column_mapping = {
        "Engine_rpm": "Engine_RPM",
        "Lub_oil_pressure": "Lub_Oil_Pressure",
        "Fuel_pressure": "Fuel_Pressure",
        "Coolant_pressure": "Coolant_Pressure",
        "lub_oil_temp": "Lub_Oil_Temperature",
        "Coolant_temp": "Coolant_Temperature",
        "Engine_Condition": "Engine_Condition"
    }
    df.columns = [column_mapping.get(c.strip().replace(" ", "_"), c.strip().replace(" ", "_")) for c in df.columns]

    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    metadata = {
        "dataset_path": csv_path,
        "registered_at": datetime.now().isoformat(),
        "status": "VALIDATED",
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1])
    }
    with open(os.path.join("data", "dataset_registry.json"), "w") as f:
        json.dump(metadata, f, indent=4)

    print(f"Data Registration PASSED: {df.shape[0]} rows x {df.shape[1]} columns verified.")

if __name__ == "__main__":
    main()
