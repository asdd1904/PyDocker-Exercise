import sys
import os
import re
import pandas as pd
from sklearn.model_selection import train_test_split

HELP = (
    "Usage: python src/node.py <input_path> <output_path> <train_fraction>\n"
    "Example: python src/node.py data/raw/iris.csv data/intermediate 0.8"
)

def validate_train_fraction(s: str) -> float:
    if not re.fullmatch(r"0\.[0-9]", s) and s != "1.0" and s != "0.0":
        raise ValueError("train_fraction must be between 0.0 and 1.0 with ONE decimal place (e.g., 0.8).")
    val = float(s)
    if not (0.0 <= val <= 1.0):
        raise ValueError("train_fraction must be between 0.0 and 1.0.")
    return val

def main():
    if len(sys.argv) != 4:
        print(HELP)
        sys.exit(1)

    input_path, output_path, train_fraction_str = sys.argv[1], sys.argv[2], sys.argv[3]
    train_fraction = validate_train_fraction(train_fraction_str)

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    os.makedirs(output_path, exist_ok=True)

    # Lê o CSV
    df = pd.read_csv(input_path)
    if df.shape[1] < 2:
        raise ValueError("Dataset must have at least one feature column and one target column.")

    # Features = colunas sem 'Id' nem 'Species'
    X = df.drop(columns=["Id", "Species"])
    # Target = Species
    y = df["Species"]

    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=train_fraction, shuffle=True, random_state=42, stratify=y
    )

    # Guardar resultados
    X_train.to_csv(os.path.join(output_path, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(output_path, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(output_path, "Y_train.csv"), index=False)
    y_test.to_csv(os.path.join(output_path, "Y_test.csv"), index=False)

    print("Data engineering done. Files written to", output_path)

if __name__ == "__main__":
    main()