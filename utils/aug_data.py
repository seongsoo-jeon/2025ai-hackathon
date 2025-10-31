import pandas as pd
import numpy as np
import sys

# --- 1. 파일 경로 설정 ---
DATA_PATH_1 = "data/dataset_1.csv"
DATA_PATH_2 = "data/dataset_2.csv"
DATA_PATH_3 = "data/dataset_3.csv"

TRAIN_SAVE_PATH = "data/train1.csv"
VAL_SAVE_PATH = "data/validation1.csv"

# --- 2. 데이터셋 로드 ---
try:
    df1 = pd.read_csv(DATA_PATH_1, sep=';')
    print(f"데이터 로드  완료: {DATA_PATH_1} (총 {len(df1)}개 샘플)")
except FileNotFoundError:
    print(f"오류: '{DATA_PATH_1}' 파일을 찾을 수 없습니다.")
    sys.exit()

try:
    df2 = pd.read_csv(DATA_PATH_2, sep=',')
    print(f"데이터 로드 완료: {DATA_PATH_2} (총 {len(df2)}개 샘플)")
except FileNotFoundError:
    print(f"오류: '{DATA_PATH_2}' 파일을 찾을 수 없습니다.")
    sys.exit()

try:
    df3 = pd.read_csv(DATA_PATH_3, sep=',')
    print(f"데이터 로드 완료: {DATA_PATH_3} (총 {len(df3)}개 샘플)")
except FileNotFoundError:
    print(f"오류: '{DATA_PATH_3}' 파일을 찾을 수 없습니다.")
    sys.exit()

# --- 3. dataset_1 가공 (A + C + D 로직) ---
print("dataset_1 가공 (A+C+D 로직) 시작...")
df1['title'] = df1['title'].fillna("")
df1['text'] = df1['text'].fillna("")

# 1. df1 (32k) -> df_A (16k) + df_B (16k)
grouped_1 = df1.groupby('label')
df_A = grouped_1.sample(frac=0.5, random_state=42) # A (원본)
df_B = df1.drop(df_A.index) # B (가공 대상)

df_A = df_A.sample(frac=1, random_state=42).reset_index(drop=True)
df_B = df_B.sample(frac=1, random_state=42).reset_index(drop=True)

# 2. df_B (16k) -> df_C (8k) + df_D (8k)
grouped_B = df_B.groupby('label')
df_C = grouped_B.sample(frac=0.5, random_state=42) # C (title only)
df_D = df_B.drop(df_C.index) # D (text only)

df_C = df_C.sample(frac=1, random_state=42).reset_index(drop=True)
df_D = df_D.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"dataset_1 분할 완료: A(원본, {len(df_A)}개), C(Title, {len(df_C)}개), D(Text, {len(df_D)}개)")

# 3. C, D 가공
df_C_processed = df_C.copy()
df_C_processed['text'] = "" # C: title만

df_D_processed = df_D.copy()
df_D_processed['title'] = "" # D: text만

# 4. A + C + D 결합
df1_processed = pd.concat([df_A, df_C_processed, df_D_processed])
df1_processed = df1_processed[['title', 'text', 'label']]
print(f"dataset_1 가공 완료: {len(df1_processed)}개 샘플")


# --- 4. dataset_2, dataset_3 표준화 ---
print("dataset_2, dataset_3 표준화 시작...")
df2['title'] = df2['title'].fillna("")
df2['text'] = df2['text'].fillna("")
df2_processed = df2[['title', 'text', 'label']]

df3['text'] = df3['text'].fillna("")
df3['title'] = "" 
df3_processed = df3[['title', 'text', 'label']]
print("dataset_2, dataset_3 표준화 완료")


# --- 5. 모든 데이터셋 병합 및 셔플 ---
df_total = pd.concat([df1_processed, df2_processed, df3_processed])
df_total = df_total.sample(frac=1, random_state=42).reset_index(drop=True)
print(f"모든 데이터 병합 완료: (총 {len(df_total)}개 샘플)")

# --- 6. 최종 train / validation 분할 (80:20) ---
TRAIN_RATIO = 0.8
VAL_RATIO = 0.2

grouped_total = df_total.groupby('label')
train_df = grouped_total.sample(frac=TRAIN_RATIO, random_state=42)
val_df = df_total.drop(train_df.index)

train_df = train_df.sample(frac=1, random_state=42).reset_index(drop=True)
val_df = val_df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"Train/Validation 분할 완료: Train {len(train_df)}개, Validation {len(val_df)}개")

# --- 7. 파일로 저장 ---
train_df.to_csv(TRAIN_SAVE_PATH, sep=';', index=False, encoding='utf-8-sig')
val_df.to_csv(VAL_SAVE_PATH, sep=';', index=False, encoding='utf-8-sig')

print(f"파일 저장 완료:")
print(f"- 학습 데이터: {TRAIN_SAVE_PATH}")
print(f"- 검증 데이터: {VAL_SAVE_PATH}")

