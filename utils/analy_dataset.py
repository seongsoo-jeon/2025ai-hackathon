"""
저장된 train.csv와 validation.csv 파일의
컬럼 구성과 레이블 분포(distribution)를 분석합니다.
"""
import logging
import sys
from pathlib import Path
import pandas as pd
from typing import Optional

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 프로젝트 루트 경로 설정 (split_data.py와 동일한 로직)
try:
    BASE_DIR = Path(__file__).resolve().parent.parent
except NameError:
    # 스크립트가 아닌 환경(예: Jupyter)에서 실행될 경우
    BASE_DIR = Path.cwd() 
    
DATA_DIR = BASE_DIR / "data"

# 분석할 파일 경로
TRAIN_PATH = DATA_DIR / "train.csv"
VAL_PATH = DATA_DIR / "validation.csv"


def read_csv_file(path: Path) -> pd.DataFrame:
    """CSV 파일을 읽어서 DataFrame으로 반환"""
    # 다양한 구분자 시도
    print("dataset path: ", str(path))
    try:
        df = pd.read_csv(path, encoding='utf-8', sep=',')
    except:
        try:
            df = pd.read_csv(path, encoding='utf-8', sep=';')
        except:
            df = pd.read_csv(path, encoding='utf-8', sep=',', engine='python', quoting=3)
    
    # 컬럼명 정리
    df.columns = [col.strip() for col in df.columns]
    
    # Unnamed 컬럼 제거
    drop_cols = [col for col in df.columns if col.lower().startswith("unnamed")]
    if drop_cols:
        df = df.drop(columns=drop_cols)
    
    return df

def analyze_label_distribution(
    df: pd.DataFrame, 
    dataset_name: str
) -> Optional[pd.Series]:
    """
    주어진 데이터프레임의 컬럼을 확인하고 'label' 컬럼의 분포를 분석합니다.
    """
    logger.info(f"\n--- {dataset_name} Analysis ---")
    
    total_samples = len(df)
    if total_samples == 0:
        logger.warning(f"'{dataset_name}' (이)가 비어있습니다. 분석을 건너뜁니다.")
        return None
        
    logger.info(f"Total samples: {total_samples}")

    # [수정] 1. 파일에 포함된 모든 컬럼 이름 출력
    all_columns = list(df.columns)
    logger.info(f"Columns found: {all_columns}")
    
    if 'label' not in df.columns:
        logger.error(f"'{dataset_name}'에 'label' 컬럼이 없습니다. 레이블 분포 분석을 건너뜁니다.")
        return None
    
    # 레이블 분포 계산
    label_dist = df['label'].value_counts()
    
    # [수정] 2. 'label' 컬럼의 모든 고유값(unique labels) 출력
    unique_labels = label_dist.index.sort_values().tolist()
    logger.info(f"Unique values in 'label' column: {unique_labels}")
    
    # 3. 'label' 컬럼의 값별 개수 및 비율 출력
    logger.info("Label distribution (count & %):")
    for label, count in label_dist.items():
        percentage = (count / total_samples) * 100
        logger.info(f"  - {label}: {count:6d} 샘플 ({percentage:5.2f}%)")
        
    return label_dist


def compare_distributions(dist1: pd.Series, dist2: pd.Series):
    """
    Train과 Validation의 분포를 비교하여 요약합니다.
    (이 함수는 이미 동적으로 모든 레이블을 처리하므로 수정 필요 없음)
    """
    logger.info("\n--- Distribution Comparison (Train vs Validation) ---")
    
    # 전체 분포 계산
    total_dist = dist1.add(dist2, fill_value=0)
    
    all_labels = total_dist.index.sort_values()
    
    logger.info(f"{'Label':<10} | {'Train (%)':<12} | {'Validation (%)':<15} | {'Original (%)':<12}")
    logger.info("-" * 55)
    
    for label in all_labels:
        train_count = dist1.get(label, 0)
        val_count = dist2.get(label, 0)
        total_count = total_dist.get(label, 0)
        
        train_pct = (train_count / dist1.sum()) * 100 if dist1.sum() > 0 else 0
        val_pct = (val_count / dist2.sum()) * 100 if dist2.sum() > 0 else 0
        total_pct = (total_count / total_dist.sum()) * 100 if total_dist.sum() > 0 else 0
        
        logger.info(f"{label:<10} | {train_pct:10.2f}% | {val_pct:13.2f}% | {total_pct:10.2f}%")
        
    logger.info("-" * 55)
    logger.info("NOTE: 'Original (%)'은 train.csv와 validation.csv를 합친 전체 데이터셋의 분포입니다.")


def main():
    """
    데이터셋 로드 및 분석 실행
    """
    logger.info("Starting analysis of train.csv and validation.csv...")
    
    try:
        # 데이터 로드
        logger.info(f"Loading {TRAIN_PATH}...")
        train_df = pd.read_csv(TRAIN_PATH)
        
        logger.info(f"Loading {VAL_PATH}...")
        val_df = pd.read_csv(VAL_PATH)
        
    except FileNotFoundError as e:
        logger.error(f"파일을 찾을 수 없습니다: {e.filename}")
        logger.error("먼저 'python utils/split_data.py'를 실행하여 train/validation 파일을 생성해주세요.")
        return 1
    except Exception as e:
        logger.error(f"파일 로드 중 오류 발생: {e}")
        return 1
        

    test_df = read_csv_file(DATA_DIR / "validation.csv")
    for index, row in test_df.head(15).iterrows():
        print(f"\n--- 인덱스 {index} ---")
        print(f"Title: {row['title']}")
        print(f"Label: {row['label']}")    # 각 데이터셋 분석
    train_dist = analyze_label_distribution(train_df, "Train Set (train.csv)")
    val_dist = analyze_label_distribution(val_df, "Validation Set (validation.csv)")
    
    # 분포 비교
    if train_dist is not None and val_dist is not None:
        compare_distributions(train_dist, val_dist)
    
    logger.info("\n✓ Analysis complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())