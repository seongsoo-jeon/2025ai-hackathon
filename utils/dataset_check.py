"""
*원본* 데이터셋 파일 (dataset_1.csv, dataset_2.csv, dataset_3.csv)의
컬럼 구성, 결측치, 레이블 분포를 분석합니다.
"""
import logging
import sys
from pathlib import Path
import pandas as pd
import argparse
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

# 분석할 원본 데이터셋 파일 경로
RAW_DATASETS = {
    "1": DATA_DIR / "dataset_1.csv",
    "2": DATA_DIR / "dataset_2.csv",
    "3": DATA_DIR / "dataset_3.csv",
}


def load_raw_file(path: Path, dataset_id: str) -> pd.DataFrame:
    """
    설명에 기반하여 원본 데이터셋 파일을 로드합니다.
    - dataset_1: 세미콜론(;) 구분자
    - dataset_2, 3: 쉼표(,) 구분자
    """
    # dataset_1.csv는 구분자가 세미콜론(;)임
    separator = ';' if dataset_id == '1' else ','
    
    logger.info(f"Loading {path.name} (separator='{separator}')...")
    
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
        
    try:
        # read_csv_file 함수를 직접 구현 (split_data.py의 utils.dataset.read_csv_file 대체)
        df = pd.read_csv(path, sep=separator)
        return df
    except Exception as e:
        logger.error(f"Failed to load {path.name}: {e}")
        raise


def analyze_raw_dataset(df: pd.DataFrame, dataset_name: str):
    """
    로드된 원본 데이터프레임의 컬럼, 결측치, 레이블 분포를 분석합니다.
    """
    logger.info(f"\n--- Analysis for {dataset_name} ---")
    
    total_samples = len(df)
    if total_samples == 0:
        logger.warning(f"'{dataset_name}' (이)가 비어있습니다. 분석을 건너뜁니다.")
        return

    logger.info(f"Total samples: {total_samples}")

    # 1. 파일에 포함된 모든 컬럼 이름 출력
    all_columns = list(df.columns)
    logger.info(f"Columns found: {all_columns}")
    
    # 2. 결측치(Missing Values) 확인
    missing_values = df.isnull().sum()
    non_zero_missing = missing_values[missing_values > 0]
    if not non_zero_missing.empty:
        logger.warning("Missing values found:")
        for col, count in non_zero_missing.items():
            percentage = (count / total_samples) * 100
            logger.warning(f"  - {col}: {count} missing ({percentage:.1f}%)")
    else:
        logger.info("No missing values found.")

    # 3. 'label' 컬럼 분석
    if 'label' not in df.columns:
        logger.error(f"'label' column not found in '{dataset_name}'. Cannot analyze distribution.")
        return

    # NaN 값이 레이블에 포함되어 있을 경우를 대비해 'NaN_LABEL'로 명시적 처리
    label_dist = df['label'].fillna('NaN_LABEL').value_counts()
    
    unique_labels = label_dist.index.sort_values().tolist()
    logger.info(f"Unique values in 'label' column: {unique_labels}")
    
    logger.info("Label distribution (count & %):")
    for label, count in label_dist.items():
        percentage = (count / total_samples) * 100
        logger.info(f"  - {label}: {count:6d} 샘플 ({percentage:5.2f}%)")


def main():
    """
    CLI 인터페이스를 통해 분석할 데이터셋을 선택받아 실행
    """
    parser = argparse.ArgumentParser(
        description="Analyze raw dataset files (1, 2, or 3) before processing.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # 모든 원본 데이터셋 분석
  python utils/analyze_raw.py --datasets all
  
  # 특정 데이터셋만 분석 (e.g., 2, 3)
  python utils/analyze_raw.py --datasets 2,3
        """
    )
    
    parser.add_argument(
        "--datasets",
        type=str,
        default="all",
        help="Datasets to analyze (comma-separated IDs or 'all'). Available: 1,2,3 (default: all)"
    )
    
    args = parser.parse_args()
    
    # 데이터셋 ID 파싱
    if args.datasets.lower() == "all":
        dataset_ids = list(RAW_DATASETS.keys())
    else:
        dataset_ids = [id.strip() for id in args.datasets.split(",")]
        
    logger.info(f"Selected raw datasets to analyze: {dataset_ids}")
    
    for dataset_id in dataset_ids:
        if dataset_id not in RAW_DATASETS:
            logger.error(f"\n[SKIP] Invalid dataset ID: {dataset_id}. Available: {list(RAW_DATASETS.keys())}")
            continue
        
        path = RAW_DATASETS[dataset_id]
        
        try:
            # 1. 원본 파일 로드
            df = load_raw_file(path, dataset_id)
            
            # 2. 데이터셋 분석
            analyze_raw_dataset(df, path.name)
            
        except FileNotFoundError:
            logger.error(f"\n[SKIP] File not found: {path}. (파일이 {DATA_DIR}에 있는지 확인하세요.)")
        except Exception as e:
            logger.error(f"\n[SKIP] Failed to process {path.name}: {e}.")
    
    logger.info("\n✓ Raw data analysis complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())