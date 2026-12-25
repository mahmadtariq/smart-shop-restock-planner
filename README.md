# Smart Shop Restock Planner

An interactive sales-planning demo. It uses a PyTorch model to estimate the next 7 days of demand for a product, compares that forecast with recent sales, and calculates a suggested reorder amount after you enter current stock.

The bundled example is real historical transaction data from one UK retailer. It covers 2010–2011, so it is useful for demonstrating the workflow, not for making current purchasing decisions. Use recent sales from your own shop to get relevant forecasts. The model does not know supplier lead times, incoming orders, promotions, or profit margins.

## Run on Windows

Open this folder in VS Code and select **Terminal → New Terminal**. Then run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
```

Training tries 12 model settings by default. Optuna selects the setting with the lowest validation forecast error, then the chosen model is evaluated on later dates that were held aside. MLflow saves each trial, its settings and scores, and the final model in `mlflow.db` and the local artifact folder.

On the bundled historical data, one 12-trial run had **78.8% weighted forecast error**, compared with **90.8%** for a simple 28-day-average baseline. That improved on the baseline, but the miss is still large; the sample is old and comes from one retailer. It is not suitable for real orders without retraining on recent shop data.

When training finishes, launch the graphical app:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local address Streamlit prints, usually `http://localhost:8501`. In **Plan a restock**, choose a product, enter how many units you have, then click **Forecast this product**. The app displays the estimated demand for the next seven days and a suggested quantity to consider ordering. **Explore sales** shows the strongest selling products. **Neural network** draws the trained model's input, hidden, and output layers and explains what flows through them. **About the forecast** explains the model's held-out results.

## Use your own sales history

To train on a shop's data, prepare a CSV with at least 105 days of records. It can contain one row per product per day:

```text
date,product_id,product_name,units_sold
2025-01-01,ITEM-01,Example product,4
```

Or provide transaction-level columns named `InvoiceDate`, `StockCode`, and `Quantity` (optionally `Description`). Returns or negative quantities are excluded. The app forecasts the 20 products with the most recorded unit sales.

```powershell
.\.venv\Scripts\python.exe train.py --data .\data\my_shop_sales.csv --trials 12
```

After training completes, restart or refresh Streamlit to see the newest model. Keep your sales file private; it stays on your computer unless you choose to share it.

To inspect the nested MLflow trial runs directly, start the optional MLflow UI in another terminal:

```powershell
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open `http://127.0.0.1:5000`.

## Dataset credit and preparation

Chen, D. (2015). [Online Retail](https://archive.ics.uci.edu/dataset/352/online%2Bretail). UCI Machine Learning Repository. DOI: [10.24432/C5BW33](https://doi.org/10.24432/C5BW33). Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The bundled `data/daily_product_sales.csv` is a prepared subset: canceled invoices, non-positive quantities, and non-positive prices were excluded; sales were summed by day and product; and the 20 products with the largest total positive quantity were retained. It includes zero-sales days for those products.
