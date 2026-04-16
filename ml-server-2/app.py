# app.py
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

MODEL_PATH = "./duckdam_real_model2.joblib"  # 파일 경로
model = joblib.load(MODEL_PATH)

app = FastAPI()

class PredictRequest(BaseModel):
    age: int
    gender: str
    comment_level: int
    category: str
    difficulty: int
    reward_point: int
    scheduled_hour: int
    step_order: int
    goal_duration_days: int
    goal_title: str
    step_content: str

@app.post("/predict")
def predict(req: PredictRequest):
    # 모델이 학습한 컬럼 그대로 DataFrame 구성
    X = pd.DataFrame([req.model_dump()])

    p = float(model.predict_proba(X)[0, 1])
    return {
        "success_probability": p,
        "success_percent": round(p * 100, 1)
    }
