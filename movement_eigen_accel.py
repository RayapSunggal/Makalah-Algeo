import argparse
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.ensemble import RandomForestClassifier

def sliding_windows(X: np.ndarray, window_size: int, step: int) -> np.ndarray:
    if X.ndim != 2 or X.shape[1] != 3:
        raise ValueError("Incomplete Data")

    N = X.shape[0]
    if N < window_size:
        return np.empty((0, window_size, 3), dtype=float)

    starts = np.arange(0, N - window_size + 1, step)
    return np.stack([X[s:s + window_size] for s in starts], axis=0)

def window_labels(y: np.ndarray, window_size: int, step: int) -> np.ndarray:
    N = len(y)
    if N < window_size:
        return np.array([], dtype=y.dtype)

    starts = np.arange(0, N - window_size + 1, step)
    out = []
    for s in starts:
        chunk = y[s:s + window_size]
        vals, cnt = np.unique(chunk, return_counts=True)
        out.append(vals[np.argmax(cnt)])
    return np.array(out)

def eigen_features_from_window(w: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    wc = w - w.mean(axis=0, keepdims=True)
    C = np.cov(wc.T, bias=False)

    eigvals = np.linalg.eigvalsh(C)
    eigvals = np.sort(eigvals)[::-1]
    l1, l2, l3 = eigvals

    trace = l1 + l2 + l3 + eps
    p1, p2, p3 = l1 / trace, l2 / trace, l3 / trace

    anisotropy = (l1 - l3) / trace
    planar = (l2 - l3) / trace
    linearity = (l1 - l2) / (l1 + eps)

    p = np.array([p1, p2, p3])
    entropy = -(p * np.log(p + eps)).sum()

    r12 = l1 / (l2 + eps)
    r23 = l2 / (l3 + eps)
    r13 = l1 / (l3 + eps)

    log_l = np.log(eigvals + eps)

    feats = np.concatenate([
        eigvals,
        np.array([p1, p2, p3]),
        np.array([anisotropy, planar, linearity, entropy]),
        np.array([r12, r23, r13]),
        log_l
    ])
    return feats

def extract_features(X: np.ndarray, window_size: int, step: int) -> np.ndarray:
    wins = sliding_windows(X, window_size, step)
    if wins.shape[0] == 0:
        return np.empty((0, 0), dtype=float)

    return np.stack([eigen_features_from_window(w) for w in wins], axis=0)

def load_csv(path: str) -> tuple[np.ndarray, np.ndarray | None]:
    df = pd.read_csv(path)

    required = {"ax", "ay", "az"}
    if not required.issubset(df.columns):
        raise ValueError(f"Incomplete column")

    X = df[["ax", "ay", "az"]].astype(float).to_numpy()
    y = df["label"].to_numpy() if "label" in df.columns else None
    return X, y

def build_pipeline(pca_components: int, random_state: int = 42):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=pca_components, random_state=random_state)),
        ("rf", RandomForestClassifier(
            n_estimators=400,
            random_state=random_state,
            class_weight="balanced_subsample"
        ))
    ])

def prepare_window_dataset(X: np.ndarray, y: np.ndarray, window_size: int, step: int):
    XF = extract_features(X, window_size, step)
    yw = window_labels(y, window_size, step)

    if XF.shape[0] == 0:
        raise ValueError("Insufficient sample")
    if XF.shape[0] != len(yw):
        raise ValueError("Count mismatch")

    return XF, yw

def train_model(X_train: np.ndarray, y_train: np.ndarray, pca_components: int, random_state: int = 42):
    n_features = X_train.shape[1]
    pca_components = max(1, min(int(pca_components), n_features))

    model = build_pipeline(pca_components=pca_components, random_state=random_state)
    model.fit(X_train, y_train)
    return model

def test_model(model, X_test: np.ndarray, y_test: np.ndarray):
    pred = model.predict(X_test)

    print("Test Evaluation (window-level):")
    print(f"Accuracy: {accuracy_score(y_test, pred):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, pred))
    print("\nClassification Report:")
    print(classification_report(y_test, pred, digits=4))

def cv_evaluate(model, X_all: np.ndarray, y_all: np.ndarray, random_state: int = 42, k: int = 5):
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state)
    scores = cross_val_score(model, X_all, y_all, cv=cv, scoring="accuracy")
    print(f"{k}-Fold CV Accuracy:")
    print(f"Mean: {scores.mean():.4f}  Std: {scores.std():.4f}")

def train_and_evaluate(
    X: np.ndarray,
    y: np.ndarray,
    window_size: int,
    step: int,
    pca_components: int,
    test_size: float,
    random_state: int
):
    XF, yw = prepare_window_dataset(X, y, window_size, step)

    X_train, X_test, y_train, y_test = train_test_split(
        XF, yw, test_size=test_size, random_state=random_state, stratify=yw
    )

    model = train_model(X_train, y_train, pca_components=pca_components, random_state=random_state)
    test_model(model, X_test, y_test)
    cv_evaluate(model, XF, yw, random_state=random_state, k=5)

    return model

def predict_file(model, X: np.ndarray, window_size: int, step: int) -> pd.DataFrame:
    XF = extract_features(X, window_size, step)
    if XF.shape[0] == 0:
        raise ValueError("Insufficient sample")

    yhat = model.predict(XF)
    return pd.DataFrame({"window_index": np.arange(len(yhat)), "pred_label": yhat})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, required=True, help="Training CSV with ax,ay,az,label")
    ap.add_argument("--predict_csv", type=str, default=None, help="Unlabeled CSV with ax,ay,az")
    ap.add_argument("--window_size", type=int, default=128)
    ap.add_argument("--step", type=int, default=64)
    ap.add_argument("--pca_components", type=int, default=8)
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    X, y = load_csv(args.csv)
    if y is None:
        raise SystemExit("Label required")

    model = train_and_evaluate(
        X, y,
        window_size=args.window_size,
        step=args.step,
        pca_components=args.pca_components,
        test_size=args.test_size,
        random_state=args.seed
    )

    if args.predict_csv:
        Xp, _ = load_csv(args.predict_csv)
        preds = predict_file(model, Xp, args.window_size, args.step)
        print("\nPredictions (window-level):")
        print(preds.head(100).to_string(index=False))
        preds = predict_file(model, Xp, args.window_size, args.step)
        print("Total predicted windows:", len(preds))

if __name__ == "__main__":
    main()
