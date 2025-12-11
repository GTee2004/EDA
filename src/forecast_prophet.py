import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from prophet import Prophet
from pathlib import Path
from utils import read_raw_csv, DATA_PROCESSED

warnings.filterwarnings("ignore")

FIGURES = Path('.') / 'figures'

def calculate_mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

def calculate_rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred)**2))

def plot_comparison(true_values, forecasted_values, save_path):
    plt.figure(figsize=(14, 6))
    plt.plot(true_values.index, true_values.values, label='Thực tế (Test)', color='blue')
    plt.plot(forecasted_values.index, forecasted_values.values, label='Dự báo (Prophet) - Test', color='orange')
    plt.title('So sánh thực tế vs dự báo Prophet (Tập Test)', fontsize=14)
    plt.xlabel('Ngày')
    plt.ylabel('Lượt truy cập')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_forecast_with_prophet(model, full_forecast, df_history, save_path):
    plt.figure(figsize=(14, 6))
    df_history['Date'] = pd.to_datetime(df_history['Date'])
    plt.plot(df_history['Date'], df_history['Unique.Visits'], 'k.', label='Dữ liệu thực tế')
    plt.plot(full_forecast['ds'], full_forecast['yhat'], 'b-', label='Dự báo')
    plt.fill_between(full_forecast['ds'], full_forecast['yhat_lower'], full_forecast['yhat_upper'], color='orange', alpha=0.2, label="Khoảng tin cậy (95%)")
    plt.title('Dự báo lượt truy cập app với Prophet (Toàn bộ dữ liệu)', fontsize=14)
    plt.xlabel('Ngày')
    plt.ylabel('Lượt truy cập')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_14_day_forecast(future_forecast_14d, save_path):
    plt.figure(figsize=(14, 6))
    plt.plot(future_forecast_14d['ds'], future_forecast_14d['yhat'], marker='o', linestyle='-', color='green', label="Dự báo 14 ngày tới")
    plt.fill_between(future_forecast_14d['ds'], future_forecast_14d['yhat_lower'], future_forecast_14d['yhat_upper'], color='lightgreen', alpha=0.4, label="Khoảng tin cậy (95%)")
    plt.title('Dự báo 14 ngày tới (Prophet)', fontsize=14)
    plt.xlabel('Ngày')
    plt.ylabel('Lượt truy cập')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_dashboard(full_forecast, true_values_history, in_sample_forecast, future_forecast_14d, save_path):
    plt.figure(figsize=(14, 6))
    plt.plot(true_values_history.index, true_values_history.values, label='Actual', color='blue', linewidth=1)
    plt.fill_between(full_forecast['ds'], full_forecast['yhat_lower'], full_forecast['yhat_upper'], color='lightblue', alpha=0.5, label="Khoảng tin cậy")
    plt.plot(in_sample_forecast.index, in_sample_forecast.values, linestyle='--', color='orange', label='Prophet (trên tập test)')
    plt.plot(future_forecast_14d['ds'], future_forecast_14d['yhat'], linestyle='-', color='green', linewidth=2, label="Prophet forecast (14 ngày tới)")
    plt.title('Dashboard dự báo lượt truy cập (Prophet)', fontsize=14)
    plt.xlabel('Ngày')
    plt.ylabel('Lượt truy cập')
    plt.legend(loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def export_for_tableau(df_history, df_future_forecast):
    history = df_history[['Date', 'Unique.Visits']].rename(columns={'Date': 'date', 'Unique.Visits': 'value'})
    history["type"] = "actual"
    prophet_future_out = df_future_forecast[['ds', 'yhat']].rename(columns={"ds": "date", "yhat": "value"})
    prophet_future_out["type"] = "prophet_forecast"
    tableau_out = pd.concat([history, prophet_future_out], ignore_index=True)
    tableau_out["value"] = tableau_out["value"].astype(float)
    output_filename = DATA_PROCESSED / "app_visitors_prophet_for_tableau.csv"
    tableau_out.to_csv(output_filename, index=False)
    print(f"Đã xuất file '{output_filename}' cho Tableau.")
    print(tableau_out.tail().to_markdown(index=False))

def prepare_data_for_prophet(df):
    df['Date'] = pd.to_datetime(df['Date'])
    return df.rename(columns={"Date": "ds", "Unique.Visits": "y"})[["ds", "y"]].dropna()

def train_and_forecast_prophet(df, test_periods=14):
    prophet_df = prepare_data_for_prophet(df)
    df_train = prophet_df.iloc[:-test_periods]
    df_test = prophet_df.iloc[-test_periods:]
    model = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=True, changepoint_prior_scale=0.5)
    model.fit(df_train)
    total_periods_to_predict = test_periods * 2
    future = model.make_future_dataframe(periods=total_periods_to_predict)
    full_forecast = model.predict(future)
    return model, full_forecast, df_train, df_test

def save_14_day_forecast(future_forecast_14d, file_path):
    forecast_data = future_forecast_14d[['ds', 'yhat', 'yhat_lower', 'yhat_upper']]
    forecast_data.columns = ['Ngày', 'Dự báo', 'Khoảng tin cậy dưới', 'Khoảng tin cậy trên']
    forecast_data.to_csv(file_path, index=False)
    print(f"Đã lưu dữ liệu dự báo 14 ngày vào: {file_path}")

if __name__ == "__main__":
    try:
        FIGURES.mkdir(exist_ok=True)
        df = read_raw_csv(DATA_PROCESSED / 'data_clean.csv')
        TEST_DAYS = 14
        model, full_forecast, df_train, df_test = train_and_forecast_prophet(df, test_periods=TEST_DAYS)
        true_values_history = df.rename(columns={"Date": "ds"}).set_index('ds')['Unique.Visits']
        true_values_test = df_test.set_index('ds')['y']
        test_forecast = full_forecast.set_index('ds')['yhat'].iloc[len(df_train):len(df_train) + TEST_DAYS]
        future_forecast_14d = full_forecast.tail(TEST_DAYS).reset_index(drop=True)
        in_sample_forecast_full = full_forecast.set_index('ds')['yhat'].iloc[:len(true_values_history)]

        save_path_1 = FIGURES / "comparison_in_sample_test.png"
        plot_comparison(true_values_test, test_forecast, save_path_1)

        mae = calculate_mae(true_values_test.values, test_forecast.values)
        rmse = calculate_rmse(true_values_test.values, test_forecast.values)
        print(f"MAE: {mae:.2f}")
        print(f"RMSE: {rmse:.2f}")

        forecast_display = future_forecast_14d[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
        forecast_display['yhat'] = forecast_display['yhat'].round(0).astype(int)
        forecast_display['yhat_lower'] = forecast_display['yhat_lower'].round(0).astype(int)
        forecast_display['yhat_upper'] = forecast_display['yhat_upper'].round(0).astype(int)
        forecast_display.columns = ['Ngày', 'Dự báo', 'Khoảng tin cậy dưới', 'Khoảng tin cậy trên']
        print(forecast_display.to_markdown(index=False))

        save_path_2 = FIGURES / "full_forecast.png"
        plot_forecast_with_prophet(model, full_forecast, df, save_path_2)

        save_path_3 = FIGURES / "forecast_components.png"
        fig_components = model.plot_components(full_forecast)
        plt.tight_layout()
        plt.savefig(save_path_3)
        plt.close(fig_components)

        save_path_4 = FIGURES / "forecast_14_days.png"
        plot_14_day_forecast(future_forecast_14d, save_path_4)

        save_path_5 = FIGURES / "dashboard.png"
        plot_dashboard(full_forecast, true_values_history, in_sample_forecast_full, future_forecast_14d, save_path_5)

        export_for_tableau(df.copy(), future_forecast_14d.copy())

        forecast_14d_file_path = FIGURES / "forecast_14_days.csv"
        save_14_day_forecast(future_forecast_14d, forecast_14d_file_path)

    except FileNotFoundError as e:
        print(f"Lỗi: Không tìm thấy file {e}.")
    except Exception as e:
        print(f"Đã xảy ra lỗi: {e}")
