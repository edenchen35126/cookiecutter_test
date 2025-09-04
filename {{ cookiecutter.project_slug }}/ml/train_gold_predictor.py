#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gold Thickness Predictor - Training Script (Modular)
---------------------------------------------------
- 自動辨識欄位（中文/英文皆可）
- 清洗資料、特徵工程（日期展開、One-Hot、標準化、IQR 裁切）
- RandomForest 迴歸 + 隨機搜尋調參（交叉驗證）
- 產出 artifacts/: model.pkl, features.json, metrics.json, permutation_importance.csv

用法：
    python train_gold_predictor.py --input qa.xlsx --target 金 --time_col DateCode --test_size 0.2
    python train_gold_predictor.py --input qa.xlsx --target 金 --model rf
    python train_gold_predictor.py --input qa.xlsx --target 金 --save_csv cleaned_training_data.csv
"""

# ==== [Imports] ===============================================================
import argparse
import json
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split, KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import joblib

warnings.filterwarnings("ignore", category=UserWarning)


# ==== [Utils / Helpers] ======================================================
def safe_str(s):
    try:
        return str(s)
    except Exception:
        return ""


def find_cols(df: pd.DataFrame, pattern: str, flags=re.IGNORECASE):
    return [c for c in df.columns if re.search(pattern, safe_str(c), flags)]


def parse_dates(df: pd.DataFrame, date_cols):
    out = df.copy()
    for c in date_cols:
        try:
            out[c] = pd.to_datetime(out[c], errors="coerce")
        except Exception:
            out[c] = pd.NaT
    return out


def add_date_features(df: pd.DataFrame, date_col: str):
    out = df.copy()
    col = date_col
    out[f"{col}_year"] = out[col].dt.year
    out[f"{col}_month"] = out[col].dt.month
    out[f"{col}_day"] = out[col].dt.day
    out[f"{col}_dow"] = out[col].dt.dayofweek
    out[f"{col}_hour"] = out[col].dt.hour
    return out


def iqr_clip(series, q1=0.25, q3=0.75, k=3.0):
    """Robustly clip outliers; default k=3 (比 1.5 寬鬆、較穩定)"""
    s = pd.Series(series)
    q_low, q_hi = s.quantile(q1), s.quantile(q3)
    iqr = q_hi - q_low
    lo = q_low - k * iqr
    hi = q_hi + k * iqr
    return s.clip(lower=lo, upper=hi)


def robust_resolve_path(arg_path: str) -> Path:
    """更耐用的檔案路徑解析：嘗試 CWD、腳本目錄與其子目錄"""
    in_path = Path(arg_path)
    if in_path.exists():
        return in_path

    script_dir = Path(__file__).resolve().parent
    candidates = [
        Path.cwd() / arg_path,
        script_dir / arg_path,
    ]
    for p in candidates:
        if p.exists():
            return p

    hits = list(script_dir.rglob(Path(arg_path).name))
    if hits:
        return hits[0]

    raise FileNotFoundError(
        f"File not found: {arg_path}\n"
        f"Tried:\n - {Path.cwd() / arg_path}\n - {script_dir / arg_path}\n"
        f"Hint: pass an absolute path like --input \"D:\\data\\qa.xlsx\""
    )


def to_serializable(obj):
    """將 numpy / pandas 型別轉為原生 JSON 可序列化型別"""
    import numpy as _np
    if isinstance(obj, ( _np.integer, )):
        return int(obj)
    if isinstance(obj, ( _np.floating, )):
        return float(obj)
    if isinstance(obj, ( _np.ndarray, )):
        return obj.tolist()
    return str(obj)


# ==== [Feature Detection] =====================================================
def detect_feature_groups(df: pd.DataFrame, target_name: str):
    """偵測可用欄位群組，並排除洩漏欄位"""
    gold_cols = find_cols(df, r"(?:^|_)(金)(?:$|_)|金厚度|Gold")

    date_like = find_cols(df, r"date|time|建立日期|製作時間|Build|Make|DateCode")
    id_like = find_cols(df, r"Lot|批|Part|料|Layer|層|子批|短批")
    temp_like = find_cols(df, r"溫|temp|temperature")
    curr_like = find_cols(df, r"電流|current")
    mto_like = find_cols(df, r"\bmto\b|MTO")

    leak_like = set(find_cols(df, r"金厚下限|金厚上限|鎳厚下限|鎳厚上限|Au.*limit|Ni.*limit"))
    leak_like |= set(find_cols(df, r"^(鎳|Nickel)$"))  # 謹慎排除「鎳」實測

    target_like = set(find_cols(df, r"^(金|Gold)$"))

    features_pref = list(dict.fromkeys(temp_like + curr_like + mto_like + id_like + date_like))
    features = [c for c in features_pref if c not in target_like and c not in leak_like]
    features = [c for c in features if not df[c].isna().all()]  # 全為空的欄位剔除

    # 若使用者沒有明確指定 target，但表內存在「金」，就自動指向第一個
    if (target_name not in df.columns) and gold_cols:
        target_name = gold_cols[0]

    return {
        "features": features,
        "date_like": date_like,
        "target": target_name
    }


# ==== [Preprocess & Model Builders] ==========================================
def build_preprocessor(df: pd.DataFrame, features: list):
    """建構 ColumnTransformer 前處理管線"""
    cat_cols = [c for c in features if df[c].dtype == "object"]
    num_cols = [c for c in features if c not in cat_cols]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ]
    )
    return preprocessor, cat_cols, num_cols


def build_model(model_name: str, random_state: int):
    """目前只提供 RF，保守穩定且少相依"""
    if model_name == "rf":
        base_model = RandomForestRegressor(random_state=random_state, n_jobs=-1)
        return base_model
    raise NotImplementedError("Only RandomForest is implemented to minimize dependencies.")


def get_param_dist():
    """RandomizedSearch 的參數空間（已移除 'auto'，避免新版 sklearn 錯誤）"""
    return {
        "model__n_estimators": np.linspace(200, 800, 7, dtype=int),
        "model__max_depth": [None, 10, 15, 20, 25, 30],
        "model__min_samples_split": [2, 5, 10, 20],
        "model__min_samples_leaf": [1, 2, 4, 8],
        "model__max_features": ["sqrt", "log2", 0.3, 0.5, 0.7],
        "model__bootstrap": [True, False],
    }


# ==== [Training / Evaluation] ================================================
def train_and_evaluate(X: pd.DataFrame,
                       y: pd.Series,
                       preprocessor: ColumnTransformer,
                       base_model,
                       n_iter: int,
                       cv_splits: int,
                       random_state: int):

    pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", base_model)])

    cv = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=get_param_dist(),
        n_iter=n_iter,
        cv=cv,
        scoring="neg_mean_absolute_error",
        verbose=1,
        n_jobs=-1,
        random_state=random_state,
        refit=True,
        # error_score="raise",  # 若想遇錯立刻中止可打開
    )
    # 訓練
    search.fit(X, y)
    return search


def compute_permutation_importance(best_model: Pipeline,
                                   X_test: pd.DataFrame,
                                   y_test: pd.Series,
                                   n_repeats: int,
                                   random_state: int):
    """以 Holdout 資料做 permutation importance；最佳努力取得易讀的特徵名"""
    try:
        pi = permutation_importance(best_model, X_test, y_test,
                                    n_repeats=n_repeats,
                                    random_state=random_state,
                                    n_jobs=-1)

        preprocess = best_model.named_steps["preprocess"]
        # 嘗試從 ColumnTransformer 直接取完整的特徵名稱
        try:
            feat_names = preprocess.get_feature_names_out()
            feat_names = [safe_str(f) for f in feat_names]
        except Exception:
            # 退而求其次
            feat_names = [f"f{i}" for i in range(len(pi.importances_mean))]

        imp_df = pd.DataFrame({
            "feature": feat_names[:len(pi.importances_mean)],
            "importance_mean": pi.importances_mean,
            "importance_std": pi.importances_std
        }).sort_values("importance_mean", ascending=False)
        return imp_df
    except Exception:
        return pd.DataFrame(columns=["feature", "importance_mean", "importance_std"])


# ==== [Artifacts] ============================================================
def save_artifacts(artifacts_dir: Path,
                   best_model: Pipeline,
                   preprocessor: ColumnTransformer,
                   features: list,
                   cat_cols: list,
                   num_cols: list,
                   used_time_col: str,
                   search_obj: RandomizedSearchCV,
                   holdout_mae: float,
                   holdout_r2: float,
                   n_train: int,
                   n_test: int,
                   imp_df: pd.DataFrame):

    artifacts_dir.mkdir(exist_ok=True, parents=True)
    joblib.dump(best_model, artifacts_dir / "model.pkl")
    joblib.dump(preprocessor, artifacts_dir / "preprocessor.pkl")

    (artifacts_dir / "features.json").write_text(
        json.dumps({
            "features": features,
            "categorical": cat_cols,
            "numerical": num_cols,
            "time_col": used_time_col
        }, ensure_ascii=False, indent=2, default=to_serializable),
        encoding="utf-8"
    )

    (artifacts_dir / "metrics.json").write_text(
        json.dumps({
            "best_params": search_obj.best_params_,
            "cv_best_score_mae": -float(search_obj.best_score_),
            "holdout_mae": float(holdout_mae),
            "holdout_r2": float(holdout_r2),
            "n_train": int(n_train),
            "n_test": int(n_test)
        }, ensure_ascii=False, indent=2, default=to_serializable),
        encoding="utf-8"
    )

    if not imp_df.empty:
        imp_df.to_csv(artifacts_dir / "permutation_importance.csv",
                      index=False, encoding="utf-8-sig")


# ==== [Main] =================================================================
def main():
    # ---- CLI args ----
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to Excel/CSV file")
    ap.add_argument("--sheet", default=0, help="Excel sheet name or index")
    ap.add_argument("--target", default="金", help="Target column name for gold thickness")
    ap.add_argument("--time_col", default=None, help="Optional date/time column to extract features (e.g., DateCode)")
    ap.add_argument("--test_size", type=float, default=0.2, help="Holdout ratio")
    ap.add_argument("--random_state", type=int, default=42)
    ap.add_argument("--model", choices=["rf"], default="rf", help="Model type (currently only rf supported)")
    ap.add_argument("--n_iter", type=int, default=30, help="RandomizedSearch iterations")
    ap.add_argument("--cv", type=int, default=5, help="KFold splits for CV")
    ap.add_argument("--save_csv", default=None, help="Optional path to save cleaned training table")
    args = ap.parse_args()

    # ---- Load ----
    in_path = robust_resolve_path(args.input)
    if in_path.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(in_path, sheet_name=args.sheet)
    else:
        df = pd.read_csv(in_path)

    df = df.copy()
    df.columns = [safe_str(c).strip() for c in df.columns]

    # ---- Detect features ----
    groups = detect_feature_groups(df, args.target)
    features = groups["features"]
    date_like = groups["date_like"]
    target = groups["target"]

    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found. Candidates detected: {find_cols(df, r'(?:^|_)(金)(?:$|_)|金厚度|Gold')}")

    # 目標先轉數值並濾掉 NaN
    df[target] = pd.to_numeric(df[target], errors="coerce")
    df = df[~df[target].isna()].copy()

    # ---- Date features ----
    used_time_col = None
    if args.time_col and args.time_col in df.columns:
        used_time_col = args.time_col
    elif date_like:
        used_time_col = date_like[0]

    if used_time_col:
        df = parse_dates(df, [used_time_col])
        df = add_date_features(df, used_time_col)
        features.extend([
            f"{used_time_col}_year", f"{used_time_col}_month", f"{used_time_col}_day",
            f"{used_time_col}_dow", f"{used_time_col}_hour"
        ])

    # ---- Split cat/num ----
    cat_cols = [c for c in features if df[c].dtype == "object"]
    num_cols = [c for c in features if c not in cat_cols]

    # ---- Numeric cleanup ----
    for c in num_cols:
        try:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            df[c] = iqr_clip(df[c])
        except Exception:
            pass

    # ---- X/y ----
    X = df[features].copy()
    y = df[target].astype(float)

    # ---- Preprocess & Model ----
    preprocessor, cat_cols, num_cols = build_preprocessor(df, features)
    base_model = build_model(args.model, args.random_state)

    # ---- Train/Test split ----
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state
    )

    # ---- Search & Fit ----
    search = train_and_evaluate(X_train, y_train, preprocessor, base_model,
                                n_iter=args.n_iter, cv_splits=args.cv,
                                random_state=args.random_state)

    best_model = search.best_estimator_
    y_pred = best_model.predict(X_test)
    mae = float(mean_absolute_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))

    # ---- Permutation importance ----
    imp_df = compute_permutation_importance(best_model, X_test, y_test,
                                            n_repeats=5, random_state=args.random_state)

    # ---- Save artifacts ----
    artifacts = Path("artifacts")
    save_artifacts(artifacts, best_model, preprocessor,
                   features, cat_cols, num_cols, used_time_col,
                   search, mae, r2, len(X_train), len(X_test), imp_df)

    # ---- Optional export cleaned training table ----
    if args.save_csv:
        out_df = df[features + [target]].copy()
        out_df.to_csv(args.save_csv, index=False, encoding="utf-8-sig")

    # ---- Console summary ----
    print("\nTraining completed.")
    print("Best params:", search.best_params_)
    print(f"Holdout MAE: {mae:.6f}")
    print(f"Holdout R2:  {r2:.6f}")
    print("Artifacts saved to:", artifacts.resolve())


if __name__ == "__main__":
    main()
