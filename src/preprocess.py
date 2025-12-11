import pandas as pd
import numpy as np
from utils import DATA_PROCESSED, read_raw_csv

def to_int_remove_comma(s):
    """Chuyển giá trị có dấu phẩy thành int."""
    if pd.isna(s):
        return np.nan
    if isinstance(s, (int, float)):
        return int(s)
    return int(str(s).replace(',', ''))
def preprocess(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Tiền xử lý dữ liệu raw thành dạng sạch dùng cho phân tích."""
    df = raw_df.copy()
    # Chuẩn hóa tên cột
    df.columns = [c.strip() for c in df.columns]
    # Chuyển Date về datetime
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    # Chuyển các cột số liệu (loại dấu phẩy)
    numeric_cols = ['Page.Loads', 'Unique.Visits', 'First.Time.Visits', 'Returning.Visits']
    for c in numeric_cols:
        if c in df.columns:
            df[c] = df[c].apply(to_int_remove_comma)
    # Sắp xếp theo Date và reset index
    df = df.sort_values('Date').reset_index(drop=True)

    # Tạo các feature thời gian
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day
    df['WeekOfYear'] = df['Date'].dt.isocalendar().week
    df['DayOfWeek'] = df['Date'].dt.dayofweek  # 0 = Monday
    df['IsWeekend'] = df['DayOfWeek'].isin([5, 6]).astype(int)

    # Xử lý missing values trong Date
    df = df.dropna(subset=['Date'])
    
    # In thông tin về DataFrame
    print("Thông tin về DataFrame:")
    df.info()  # In thông tin tổng quan về DataFrame
    print("\nSố lượng giá trị thiếu trong mỗi cột:")
    print(df.isna().sum())  # In số lượng giá trị missing trong từng cột
    
    return df

if __name__ == '__main__':
    # Đọc dữ liệu thô từ file
    raw = read_raw_csv('daily-website-visitors.csv')

    # Tiền xử lý dữ liệu
    clean = preprocess(raw)

    # Lưu dữ liệu đã qua xử lý
    out_path = DATA_PROCESSED / 'data_clean.csv'
    clean.to_csv(out_path, index=False)

    print(f"✅ Saved cleaned data to {out_path}")
