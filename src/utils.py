"""
utils.py
---------
Định nghĩa các đường dẫn, hàm tiện ích đọc dữ liệu, và tạo thư mục cần thiết cho project.
"""

import os
from pathlib import Path
import pandas as pd


# === Định nghĩa cấu trúc thư mục ===
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / 'data'
DATA_PROCESSED = PROJECT_ROOT / 'data_processed'
OUTPUTS = PROJECT_ROOT / 'outputs'
FIGURES = OUTPUTS / 'figures'


# === Đảm bảo các thư mục tồn tại ===
for path in [DATA_PROCESSED, OUTPUTS, FIGURES]:
    os.makedirs(path, exist_ok=True)


def read_raw_csv(filename: str = 'daily-website-visitors.csv') -> pd.DataFrame:
    """
    Đọc file CSV gốc từ thư mục data/.
    Args:
        filename (str): Tên file CSV, mặc định 'daily-website-visitors.csv'
    Returns:
        pd.DataFrame: Dữ liệu gốc dạng DataFrame
    """
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"❌ Không tìm thấy file: {path}")
    return pd.read_csv(path)
