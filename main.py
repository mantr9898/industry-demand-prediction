import matplotlib
matplotlib.use("Agg") # Not open GUI windows
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse # return html pages
from fastapi.staticfiles import StaticFiles # serve css
from fastapi.templating import Jinja2Templates # render html
import pandas as pd
import matplotlib.pyplot as plt
import joblib # load html file
from datetime import datetime
import sqlite3

app = FastAPI()

# Static & Templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Load dataset
df = pd.read_csv("dataset/industry_demand_1500_rows_with_prediction.csv")
industries = df["Industry_Name"].unique().tolist()

def get_db_connection():
    conn = sqlite3.connect("predictions.db")
    conn.row_factory = sqlite3.Row
    return conn


def create_table():
    conn = get_db_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            industry TEXT,
            historical_demand REAL,
            future_demand REAL,
            trend TEXT,
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()


create_table()   # VERY IMPORTANT (runs once)


# Load ML Model
model = joblib.load("model/demand_model.pkl")

@app.get("/", response_class=HTMLResponse) # Handles homepage request , Shows form + dropdown
def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "result": None, "industries": industries}
    )

@app.post("/predict", response_class=HTMLResponse)
def predict_demand(request: Request, industry: str = Form(...)):
    industry_data = df[df["Industry_Name"].str.lower() == industry.lower()] # Reads selected industry from form

    if industry_data.empty:
        result = {"error": "No data found"}
    else:
        historical = industry_data["Historical_Demand"].mean()

        # ML Prediction
        
        future = model.predict(
            pd.DataFrame([[historical]], columns=["Historical_Demand"])
        )[0]
        if future > historical:
            trend = "Increasing"
        elif future < historical:
            trend = "Decreasing"
        else:
            trend = "Stable"

        max_historical = industry_data["Historical_Demand"].max()
        historical_pct = (historical / max_historical) * 100
        future_pct = (future / max_historical) * 100
        difference_pct = round(future_pct - historical_pct, 2)



        # Graph
        labels = ["Historical Demand", "Predicted Future Demand"]
        values = [historical, future]

        plt.figure(figsize=(5, 4))
        plt.bar(labels, values)
        plt.title(f"{industry} Demand Prediction")
        plt.ylabel("Demand")
        plt.tight_layout()

        plot_path = "static/demand_plot.png"
        plt.savefig(plot_path)
        plt.close()

        # SAVE TO DATABASE
        conn = get_db_connection()
        conn.execute("""
            INSERT INTO predictions
            (industry, historical_demand, future_demand, trend, created_at)
            VALUES (?, ?, ?, ?, ?)
        """, (
            industry,
            round(historical, 2),
            round(future, 2),
            trend,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))
        conn.commit()
        conn.close()
        
        result = {
            "industry": industry,
            "historical_pct": round(historical_pct, 2),
            "future_pct": round(future_pct, 2),
            "difference": difference_pct,
            "trend": trend,
            "plot": "/static/demand_plot.png"
        }

    return templates.TemplateResponse(  # Render html again
        "index.html",
        {"request": request, "result": result, "industries": industries}
    )

from fastapi.responses import FileResponse

@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse("static/favicon.ico")

