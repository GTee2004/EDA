# 📊 Phân tích & Trực quan hóa dữ liệu Lượt truy cập Website

**Dữ liệu gốc:** `data/daily-website-visitors.csv`

Project này thực hiện quy trình: tiền xử lý dữ liệu → phân tích khám phá (EDA) → trực quan hóa → dự báo bằng Prophet → xuất dữ liệu cho Tableau.

---

## 📁 1. Cấu trúc dự án

```
project/
│
├── data/
│   └── daily-website-visitors.csv
│
├── data_processed/
│   └── data_clean.csv
│
├── figures/
│   ├── eda/
│   │   ├── heatmap.png
│   │   ├── hist_unique_visits.png
│   │   ├── month_avg.png
│   │   ├── month_boxplot.png
│   │   ├── rolling_mean_7d.png
│   │   ├── ts_unique_visits.png
│   │   ├── weekday_avg.png
│   │   └── weekday_boxplot.png
│   │
│   └── forecast/
│       ├── comparison_in_sample_test.png
│       ├── dashboard.png
│       ├── forecast_14_days.csv
│       ├── forecast_14_days.png
│       ├── forecast_components.png
│       └── full_forecast.png
│
├── src/
│   ├── eda.py
│   ├── forecast_prophet.py
│   ├── preprocess.py
│   └── utils.py
│
└── README.md
```

---

## 🧹 2. Tiền xử lý dữ liệu – `preprocess.py`

- Chuẩn hóa tên cột
- Chuyển kiểu ngày (`Date → datetime`)
- Loại bỏ dấu phẩy trong các cột số
- Tạo các feature thời gian: `Year`, `Month`, `Day`, `WeekOfYear`, `DayOfWeek`, `IsWeekend`
- Xuất dữ liệu sạch: `data_processed/data_clean.csv`

Chạy:

```bash
python src/preprocess.py
```

---

## 📊 3. Phân tích & trực quan hóa dữ liệu – `eda.py`

Các biểu đồ được lưu tại `figures/eda/`:

- Time series
  ![](./outputs/figures/ts_unique_visits.png)
- Rolling mean  
  ![](./outputs/figures/rolling_mean_7d.png)
- Histogram  
  ![](./outputs/figures/hist_unique_visits.png)
- Weekday average  
  ![](./outputs/figures/weekday_avg.png)
- Weekday boxplot  
  ![](./outputs/figures/weekday_boxplot.png)
- Month average  
  ![](./outputs/figures/month_avg.png)
- Month boxplot  
  ![](./outputs/figures/month_boxplot.png)
- Heatmap
  ![](./outputs/figures/heatmap.png)

Chạy:

```bash
python src/eda.py
```

---

## 🤖 4. Mô hình dự báo Prophet – `forecast_prophet.py`

- Train/Test 14 ngày
- Mô hình Prophet với daily/weekly/yearly seasonality
- MAE & RMSE
- Dự báo toàn chuỗi & 14 ngày tương lai

Output lưu trong `figures/forecast/`:

- `comparison_in_sample_test.png`
  ![](./figures/comparison_in_sample_test.png)
- `forecast_components.png`
  ![](./figures/forecast_components.png)
- `full_forecast.png`
  ![](./figures/full_forecast.png)
- `forecast_14_days.png`
  ![](./figures/forecast_14_days.png)
- `dashboard.png`
  ![](./figures/dashboard.png)

Chạy:

```bash
python src/forecast_prophet.py
```

---

## 📈 5. Xuất dữ liệu cho Tableau

Xuất file:

```
data_processed/app_visitors_prophet_for_tableau.csv
```

---

## 🔄 6. Quy trình chạy toàn project

```bash
python src/preprocess.py
python src/eda.py
python src/forecast_prophet.py
```

---

## 🛠 7. Công nghệ sử dụng

- Python 3
- Pandas, NumPy
- Matplotlib, Seaborn
- Facebook Prophet
- Tableau

---

## 🙌 Tác giả

Bài nộp môn: **Phân tích & Trực quan hóa Dữ liệu**
