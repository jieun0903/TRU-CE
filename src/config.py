"""프로젝트 경로와 공통 설정을 한 곳에서 관리한다."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / 'data'
PROCESSED_DIR = DATA_DIR / 'processed'
FIGURE_DIR = ROOT / 'figures'

# 공공데이터포털에서 받은 원본 (실제 데이터, 수정 금지)
RAW_PRICE_FILE = DATA_DIR / '한국소비자원_생필품 가격 정보_20261120.csv'
RAW_ENCODING = 'cp949'          # 공공데이터포털 CSV는 cp949(EUC-KR 계열)

RANDOM_STATE = 42
