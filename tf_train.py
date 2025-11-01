import pandas as pd
import sys
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report
import pickle 

from model_sklearn import build_sklearn_model

TRAIN_PATH = "data/train2.csv"
VAL_PATH = "data/validation2.csv"
MODEL_SAVE_PATH = "models/sklearn_model.pkl"

LABEL_TO_IDX = {"real": 0, "fake": 1}
IDX_TO_LABEL = {0: "real", 1: "fake"}

def compose_record_text(row: pd.Series) -> str:
    title = str(row.get("title", ""))
    text = str(row.get("text", ""))
    
    title_str = ""
    if title.strip():
        title_str = f"<title> {title.strip()} </title>"
    else:
        title_str = "<title> </title>"
    
    text_str = ""
    if text.strip():
        text_str = f"<text> {text.strip()} </text>"
    else:
        text_str = "<text> </text>"

    return f"{title_str} {text_str}".strip()

print("데이터 로드 중...")
try:
    train_df = pd.read_csv(TRAIN_PATH, sep=';')
    val_df = pd.read_csv(VAL_PATH, sep=';')
except FileNotFoundError as e:
    print(f"오류: {e}")
    print(f"먼저 'prepare_data.py'를 실행하여 '{TRAIN_PATH}'와 '{VAL_PATH}'를 생성했는지 확인하세요.")
    sys.exit(1)

print("텍스트 데이터 전처리 중...")
X_train = train_df.apply(compose_record_text, axis=1)
y_train = train_df['label'].map(LABEL_TO_IDX)

X_val = val_df.apply(compose_record_text, axis=1)
y_val = val_df['label'].map(LABEL_TO_IDX)

print(f"학습 데이터: {len(X_train)}개, 검증 데이터: {len(X_val)}개")

print("모델 파이프라인 생성...")
model = build_sklearn_model(
    max_features=20000, 
    ngram_range=(1, 2),
    solver='liblinear',
    random_state=42
)

print("모델 학습 시작...")
model.fit(X_train, y_train)
print("모델 학습 완료.")

print("\n--- 학습 데이터 성능 ---")
train_preds = model.predict(X_train)
train_acc = accuracy_score(y_train, train_preds)
print(f"Accuracy: {train_acc:.4f}")
print(classification_report(y_train, train_preds, target_names=["real (0)", "fake (1)"]))

print("\n--- 검증 데이터 성능 ---")
val_preds = model.predict(X_val)
val_acc = accuracy_score(y_val, val_preds)
print(f"Accuracy: {val_acc:.4f}")
print(classification_report(y_val, val_preds, target_names=["real (0)", "fake (1)"]))

print(f"\n모델 저장 완료: {MODEL_SAVE_PATH}")

