import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from utils import DATA_PROCESSED, FIGURES

def load_clean() -> pd.DataFrame:
    """Đọc file dữ liệu đã làm sạch."""
    return pd.read_csv(DATA_PROCESSED / 'data_clean.csv', parse_dates=['Date'])

def ts_plot(df: pd.DataFrame):
    """Vẽ biểu đồ chuỗi thời gian số lượt truy cập theo ngày."""
    plt.figure(figsize=(14, 6))
    plt.plot(df['Date'], df['Unique.Visits'], color='steelblue')
    plt.title('Chuỗi thời gian lượt truy cập app theo ngày', fontsize=14)
    plt.xlabel('Ngày')
    plt.ylabel('Lượt truy cập')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(FIGURES / 'ts_unique_visits.png')
    plt.close()

def rolling_mean_plot(df: pd.DataFrame):
    """Vẽ biểu đồ chuỗi thời gian và trung bình trượt 7 ngày."""
    df['rolling_7d'] = df['Unique.Visits'].rolling(window=7, center=True).mean()
    
    plt.figure(figsize=(14, 6))
    plt.plot(df['Date'], df['Unique.Visits'], alpha=0.4, label='Hàng ngày')
    plt.plot(df['Date'], df['rolling_7d'], label='Trung bình trượt 7 ngày', color='orange')
    plt.title('Lượt truy cập app & trung bình trượt 7 ngày', fontsize=14)
    plt.xlabel('Ngày')
    plt.ylabel('Lượt truy cập')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(FIGURES / 'rolling_mean_7d.png')
    plt.close()

def hist_plot(df: pd.DataFrame):
    """Vẽ biểu đồ phân bố lượt truy cập."""
    plt.figure(figsize=(10, 6))
    plt.hist(df['Unique.Visits'], bins=20, color='steelblue')
    plt.title('Phân bố lượt truy cập app', fontsize=14)
    plt.xlabel('Lượt truy cập')
    plt.ylabel('Tần suất')
    plt.tight_layout()
    plt.savefig(FIGURES / 'hist_unique_visits.png')
    plt.close()

def weekday_avg_plot(df: pd.DataFrame):
    """Vẽ biểu đồ lượt truy cập trung bình theo thứ trong tuần."""
    weekday_avg = df.groupby("DayOfWeek")['Unique.Visits'].mean().reindex(
        [0, 1, 2, 3, 4, 5, 6]
    )
    
    plt.figure(figsize=(10, 6))
    weekday_avg.plot(kind="bar", color='steelblue')
    plt.title('Lượt truy cập trung bình theo thứ trong tuần', fontsize=14)
    plt.xlabel('Ngày trong tuần')
    plt.ylabel('Lượt truy cập trung bình')
    plt.xticks(ticks=range(7), labels=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], rotation=45)
    plt.tight_layout()
    plt.savefig(FIGURES / 'weekday_avg.png')
    plt.close()

def weekday_boxplot(df: pd.DataFrame):
    """Vẽ biểu đồ Boxplot theo thứ trong tuần."""
    plt.figure(figsize=(12, 6))
    sns.boxplot(x='DayOfWeek', y='Unique.Visits', data=df, palette='Set2')
    plt.title('Phân phối lượt truy cập theo thứ trong tuần (Boxplot)', fontsize=14)
    plt.xlabel('Thứ trong tuần')
    plt.ylabel('Lượt truy cập')
    plt.xticks(ticks=range(7), labels=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], rotation=45)
    plt.tight_layout()
    plt.savefig(FIGURES / 'weekday_boxplot.png')
    plt.close()

def month_avg_plot(df: pd.DataFrame):
    """Vẽ biểu đồ lượt truy cập trung bình theo tháng."""
    month_avg = df.groupby("Month")['Unique.Visits'].mean()
    
    plt.figure(figsize=(10, 6))
    month_avg.plot(kind="bar", color='steelblue')
    plt.title('Lượt truy cập trung bình theo tháng', fontsize=14)
    plt.xlabel('Tháng')
    plt.ylabel('Lượt truy cập trung bình')
    plt.tight_layout()
    plt.savefig(FIGURES / 'month_avg.png')
    plt.close()

def month_boxplot(df: pd.DataFrame):
    """Vẽ biểu đồ Boxplot theo tháng."""
    plt.figure(figsize=(12, 6))
    sns.boxplot(x='Month', y='Unique.Visits', data=df, palette='coolwarm')
    plt.title('Phân phối lượt truy cập theo tháng (Boxplot)', fontsize=14)
    plt.xlabel('Tháng')
    plt.ylabel('Lượt truy cập')
    plt.tight_layout()
    plt.savefig(FIGURES / 'month_boxplot.png')
    plt.close()

def heatmap_plot(df: pd.DataFrame):
    """Vẽ Heatmap trung bình lượt truy cập theo tháng và thứ trong tuần."""
    pivot = df.pivot_table(
        index='DayOfWeek',
        columns='Month',
        values='Unique.Visits',
        aggfunc='mean'
    ).reindex(index=[0, 1, 2, 3, 4, 5, 6], columns=range(1, 13))

    plt.figure(figsize=(12, 6))
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlGnBu", cbar_kws={'label': 'Lượt truy cập'})
    plt.title('Heatmap: Lượt truy cập trung bình theo Tháng và Thứ trong tuần', fontsize=14)
    plt.xlabel('Tháng')
    plt.ylabel('Thứ trong tuần')
    plt.tight_layout()
    plt.savefig(FIGURES / 'heatmap.png')
    plt.close()

if __name__ == '__main__':
    df = load_clean()
    ts_plot(df)
    rolling_mean_plot(df)
    hist_plot(df)
    weekday_avg_plot(df)
    weekday_boxplot(df)
    month_avg_plot(df)
    month_boxplot(df)
    heatmap_plot(df)
    print('✅ EDA plots saved to outputs/figures')
