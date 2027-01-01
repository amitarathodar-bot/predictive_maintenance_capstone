import os
import json
import pandas as pd
from sklearn.model_selection import train_test_split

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
    os.makedirs("artifacts", exist_ok=True)
    df = pd.read_csv(os.path.join("data", "engine_data.csv"))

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
    df = df[EXPECTED_COLUMNS].dropna().drop_duplicates().reset_index(drop=True)

    sensor_cols = [c for c in EXPECTED_COLUMNS if c != "Engine_Condition"]
    df = df[(df[sensor_cols] >= 0).all(axis=1)].reset_index(drop=True)
    df["Engine_Condition"] = df["Engine_Condition"].astype(int)

    X = df.drop(columns=["Engine_Condition"])
    y = df["Engine_Condition"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)

    train_path = os.path.join("artifacts", "train_engine_data.csv")
    test_path = os.path.join("artifacts", "test_engine_data.csv")
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    manifest = {
        "stage": "data_preparation",
        "status": "SUCCESS",
        "artifacts": {
            "train_dataset": {"path": train_path, "rows": len(train_df)},
            "test_dataset": {"path": test_path, "rows": len(test_df)}
        }
    }
    with open(os.path.join("artifacts", "data_prep_artifacts.json"), "w") as f:
        json.dump(manifest, f, indent=4)

    print(f"Data Preparation COMPLETE: Train={train_df.shape}, Test={test_df.shape}")

if __name__ == "__main__":
    main()
