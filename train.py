from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = PROJECT_DIR / "data" / "daily_product_sales.csv"
EXPERIMENT_NAME = "smart-shop-restock-planner"
LAG_DAYS = 28
HORIZON_DAYS = 7
TOP_PRODUCTS = 20


class DemandMLP(nn.Module):
    def __init__(self, n_features: int, hidden_size: int, dropout: float):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(n_features, hidden_size), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, HORIZON_DAYS),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def load_daily_sales(csv_path: str | None):
    path = Path(csv_path).resolve() if csv_path else DEFAULT_DATA
    if not path.exists():
        raise FileNotFoundError(f"Sales data not found: {path}")
    frame = pd.read_csv(path)
    original_columns = {str(c).strip().lower(): c for c in frame.columns}

    # Accept the included daily format or common transaction exports.
    date_col = next((original_columns[k] for k in ("date", "invoicedate", "invoice date") if k in original_columns), None)
    product_col = next((original_columns[k] for k in ("product_id", "stockcode", "stock code", "product") if k in original_columns), None)
    qty_col = next((original_columns[k] for k in ("units_sold", "quantity", "qty") if k in original_columns), None)
    name_col = next((original_columns[k] for k in ("product_name", "description", "product_name") if k in original_columns), None)
    if not date_col or not product_col or not qty_col:
        raise ValueError(
            "CSV needs date, product ID, and quantity columns. Accepted examples: "
            "date/product_id/units_sold or InvoiceDate/StockCode/Quantity."
        )

    clean = pd.DataFrame({
        "date": pd.to_datetime(frame[date_col], errors="coerce").dt.floor("D"),
        "product_id": frame[product_col].astype("string").str.strip(),
        "units_sold": pd.to_numeric(frame[qty_col], errors="coerce"),
    })
    clean["product_name"] = frame[name_col].astype("string").fillna("").str.strip() if name_col else clean["product_id"]
    clean = clean.dropna(subset=["date", "product_id", "units_sold"])
    # Returns and cancellations should not be treated as demand.
    clean = clean[(clean["product_id"] != "") & (clean["units_sold"] > 0)]
    if clean.empty:
        raise ValueError("No positive sales rows remained after cleaning the CSV.")
    line_count = len(clean)
    grouped = clean.groupby(["date", "product_id"], as_index=False).agg(
        units_sold=("units_sold", "sum"),
        product_name=("product_name", "first"),
    )
    data_source = "UCI Online Retail historical transactions" if path == DEFAULT_DATA else str(path)
    return grouped, data_source, line_count


def make_sales_matrix(daily: pd.DataFrame):
    totals = daily.groupby("product_id")["units_sold"].sum().sort_values(ascending=False)
    product_ids = totals.head(TOP_PRODUCTS).index.astype(str).tolist()
    names = (
        daily.drop_duplicates("product_id").set_index("product_id")["product_name"].astype(str).to_dict()
    )
    daily = daily[daily["product_id"].isin(product_ids)].copy()
    dates = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")
    wide = daily.pivot_table(index="date", columns="product_id", values="units_sold", aggfunc="sum", fill_value=0)
    wide = wide.reindex(index=dates, columns=product_ids, fill_value=0).fillna(0)
    matrix = wide.to_numpy(dtype=np.float32).T
    if len(dates) < LAG_DAYS + HORIZON_DAYS + 70:
        raise ValueError("Please provide at least 105 days of daily sales history to train a weekly forecast.")
    products = [
        {"product_id": sku, "product_name": names.get(sku, sku), "total_units": float(totals[sku])}
        for sku in product_ids
    ]
    return dates, matrix, products


def make_features(history: np.ndarray, product_index: int, future_dates, n_products: int):
    product_code = np.zeros(n_products, dtype=np.float32)
    product_code[product_index] = 1.0
    weekdays = np.eye(7, dtype=np.float32)[pd.DatetimeIndex(future_dates).day_of_week].reshape(-1)
    return np.concatenate([np.log1p(np.maximum(history, 0)), product_code, weekdays]).astype(np.float32)


def make_windows(dates, matrix):
    n_products, n_days = matrix.shape
    cut1, cut2 = int(n_days * 0.70), int(n_days * 0.85)
    features, targets, baselines, split_names = [], [], [], []
    for product_idx in range(n_products):
        series = matrix[product_idx]
        for first_target in range(LAG_DAYS, n_days - HORIZON_DAYS + 1):
            history = series[first_target - LAG_DAYS:first_target]
            target_dates = dates[first_target:first_target + HORIZON_DAYS]
            target = series[first_target:first_target + HORIZON_DAYS]
            features.append(make_features(history, product_idx, target_dates, n_products))
            targets.append(np.log1p(np.maximum(target, 0)))
            baselines.append(np.full(HORIZON_DAYS, float(np.mean(history)), dtype=np.float32))
            if first_target + HORIZON_DAYS <= cut1:
                split_names.append("train")
            elif first_target >= cut1 and first_target + HORIZON_DAYS <= cut2:
                split_names.append("validation")
            elif first_target >= cut2:
                split_names.append("test")
            else:
                split_names.append("gap")
    x = np.stack(features)
    y = np.stack(targets)
    baseline = np.stack(baselines)
    split_names = np.asarray(split_names)
    splits = {
        name: (x[split_names == name], y[split_names == name], baseline[split_names == name])
        for name in ("train", "validation", "test")
    }
    if any(len(splits[k][0]) == 0 for k in ("train", "validation", "test")):
        raise ValueError("Not enough history to create chronological train, validation, and test periods.")
    return splits


def predictions_in_units(model, x, device):
    model.eval()
    with torch.no_grad():
        pred_log = model(torch.from_numpy(x).to(device)).cpu().numpy()
    return np.maximum(np.expm1(pred_log), 0.0)


def score_forecast(model, x, y_log, baseline):
    y_true = np.maximum(np.expm1(y_log), 0.0)
    y_pred = predictions_in_units(model, x, DEVICE)
    mae = float(mean_absolute_error(y_true.reshape(-1), y_pred.reshape(-1)))
    denominator = max(float(np.sum(y_true)), 1.0)
    wape = float(np.sum(np.abs(y_true - y_pred)) / denominator)
    baseline_wape = float(np.sum(np.abs(y_true - baseline)) / denominator)
    return {"mae_units_per_day": mae, "wape": wape, "baseline_wape": baseline_wape}


def train_trial(params, train_data, val_data, device, seed):
    torch.manual_seed(seed)
    x_train, y_train, _ = train_data
    x_val, y_val, baseline_val = val_data
    model = DemandMLP(x_train.shape[1], int(params["hidden_size"]), float(params["dropout"])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(params["learning_rate"]),
                                  weight_decay=float(params["weight_decay"]))
    loss_fn = nn.SmoothL1Loss()
    loader = DataLoader(TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
                        batch_size=int(params["batch_size"]), shuffle=True)
    x_val_t = torch.from_numpy(x_val).to(device)
    y_val_units = np.maximum(np.expm1(y_val), 0.0)
    best_wape, best_state, best_epoch, stale = float("inf"), None, 0, 0
    for epoch in range(int(params["epochs"])):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            pred = np.maximum(np.expm1(model(x_val_t).cpu().numpy()), 0.0)
        wape = float(np.sum(np.abs(y_val_units - pred)) / max(float(np.sum(y_val_units)), 1.0))
        if wape < best_wape:
            best_wape = wape
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch + 1
            stale = 0
        else:
            stale += 1
            if stale >= 8:
                break
    model.load_state_dict(best_state)
    model.eval()
    scores = score_forecast(model, x_val, y_val, baseline_val)
    return model, scores, best_epoch


def refit_selected(params, trainval_data, device, seed, epochs):
    torch.manual_seed(seed)
    x, y, _ = trainval_data
    model = DemandMLP(x.shape[1], int(params["hidden_size"]), float(params["dropout"])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(params["learning_rate"]),
                                  weight_decay=float(params["weight_decay"]))
    loss_fn = nn.SmoothL1Loss()
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
                        batch_size=int(params["batch_size"]), shuffle=True)
    for _ in range(max(int(epochs), 1)):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
    model.eval()
    return model


def suggest_params(trial, epochs):
    return {
        "hidden_size": trial.suggest_categorical("hidden_size", [32, 64, 128]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.35),
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
        "epochs": epochs,
    }


def main():
    parser = argparse.ArgumentParser(description="Forecast product demand and track experiments with MLflow.")
    parser.add_argument("--data", help="Optional sales CSV; defaults to the bundled UCI-derived daily sales data.")
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    args = parser.parse_args()
    if args.trials < 1 or args.epochs < 1:
        parser.error("--trials and --epochs must be at least 1")

    global DEVICE
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    daily, source, cleaned_lines = load_daily_sales(args.data)
    dates, matrix, products = make_sales_matrix(daily)
    splits = make_windows(dates, matrix)
    train_data, val_data, test_data = splits["train"], splits["validation"], splits["test"]
    trainval_data = tuple(np.concatenate([train_data[i], val_data[i]], axis=0) for i in range(3))

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name="weekly-demand-forecast") as parent:
        mlflow.log_params({
            "data_source": source, "cleaned_sales_lines": cleaned_lines,
            "products_modelled": len(products), "date_start": str(dates.min().date()),
            "date_end": str(dates.max().date()), "lag_days": LAG_DAYS,
            "forecast_horizon_days": HORIZON_DAYS, "device": str(DEVICE),
            "requested_trials": args.trials, "seed": args.seed,
        })
        try:
            import optuna
        except ImportError as exc:
            raise SystemExit("Optuna is required for tuning. Install requirements.txt first.") from exc

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=args.seed))
        best = {"wape": float("inf"), "params": None, "epochs": None}
        for number in range(args.trials):
            trial = study.ask()
            params = suggest_params(trial, args.epochs)
            with mlflow.start_run(run_name=f"forecast-trial-{number + 1:02d}", nested=True):
                mlflow.log_params(params)
                model, scores, best_epoch = train_trial(params, train_data, val_data, DEVICE, args.seed + number)
                mlflow.log_metrics({f"validation_{k}": v for k, v in scores.items()})
                mlflow.log_metric("best_epoch", best_epoch)
                mlflow.set_tag("optuna_trial_number", trial.number)
            study.tell(trial, scores["wape"])
            print(f"Trial {number + 1}/{args.trials}: validation demand error {scores['wape']:.1%}", flush=True)
            if scores["wape"] < best["wape"]:
                best = {"wape": scores["wape"], "params": params, "epochs": best_epoch}

        model = refit_selected(best["params"], trainval_data, DEVICE, args.seed, best["epochs"])
        test_scores = score_forecast(model, *test_data)
        mlflow.log_params({f"selected_{k}": v for k, v in best["params"].items()})
        mlflow.log_metric("selected_validation_wape", float(best["wape"]))
        mlflow.log_metrics({f"test_{k}": v for k, v in test_scores.items()})
        mlflow.log_metric("selected_fit_epochs", int(best["epochs"]))
        mlflow.set_tag("model_type", "pytorch_7_day_product_demand_mlp")
        mlflow.pytorch.log_model(
            model, name="model", input_example=splits["train"][0][:2]
        )

        history = {
            product["product_id"]: matrix[i].round(4).tolist()
            for i, product in enumerate(products)
        }
        preprocessing = {
            "lag_days": LAG_DAYS, "horizon_days": HORIZON_DAYS,
            "last_date": str(dates[-1].date()), "products": products,
            "daily_history": history, "history_start": str(dates[0].date()),
        }
        mlflow.log_dict(preprocessing, "planner_data.json")
        mlflow.log_dict({
            "dataset": source, "sales_rows_after_cleaning": cleaned_lines,
            "products_in_model": products,
            "train_windows": int(len(train_data[0])),
            "validation_windows": int(len(val_data[0])),
            "test_windows": int(len(test_data[0])),
            "forecast_errors": test_scores,
        }, "run_summary.json")

        summary = {
            "experiment": EXPERIMENT_NAME, "run_id": parent.info.run_id,
            "dataset": source, "products": len(products), "trials": args.trials,
            "best_settings": best["params"], "test_scores": test_scores,
            "last_data_date": str(dates[-1].date()),
        }
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
