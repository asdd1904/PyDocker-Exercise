import sys
import os
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score

HELP = (
    "Usage:\n"
    "  python src/node.py <input_path> <output_path>\n"
    "  python src/node.py <input_path> <output_path> <num_train_iter> <learning_rate>\n"
    "Examples:\n"
    "  python src/node.py data/intermediate data/final\n"
    "  python src/node.py data/intermediate data/final 1000 0.1"
)

def main():
    if len(sys.argv) not in (3, 5):
        print(HELP); sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]
    if len(sys.argv) == 5:
        num_train_iter = int(sys.argv[3])
        learning_rate = float(sys.argv[4])
    else:
        num_train_iter = 1000
        learning_rate = 0.1

    X_train_fp = os.path.join(input_path, "X_train.csv")
    X_test_fp  = os.path.join(input_path, "X_test.csv")
    y_train_fp = os.path.join(input_path, "Y_train.csv")
    y_test_fp  = os.path.join(input_path, "Y_test.csv")

    for p in (X_train_fp, X_test_fp, y_train_fp, y_test_fp):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing input file: {p}")

    os.makedirs(output_path, exist_ok=True)

    X_train = pd.read_csv(X_train_fp)
    X_test  = pd.read_csv(X_test_fp)
    y_train = pd.read_csv(y_train_fp).squeeze()
    y_test  = pd.read_csv(y_test_fp).squeeze()

    clf = make_pipeline(
        StandardScaler(with_mean=True, with_std=True),
        SGDClassifier(
            loss="log_loss",
            learning_rate="constant",
            eta0=learning_rate,
            max_iter=num_train_iter,
            tol=None,
            random_state=42
        )
    )

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    pd.Series(y_pred, name="prediction").to_csv(
        os.path.join(output_path, "y_pred_test.csv"), index=False
    )

    acc = accuracy_score(y_test, y_pred)
    with open(os.path.join(output_path, "metrics.txt"), "w") as f:
        f.write(f"accuracy={acc:.4f}\n")
        f.write(f"num_train_iter={num_train_iter}\n")
        f.write(f"learning_rate={learning_rate}\n")

    print(f"Data science done. accuracy={acc:.4f}. Files written to {output_path}")

if __name__ == "__main__":
    main()