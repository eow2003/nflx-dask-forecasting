import dask
import dask.dataframe as dd
import dask.array as da
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from dask.distributed import Client, LocalCluster
from dask_ml.model_selection import train_test_split
from dask_ml.linear_model import LinearRegression
from dask_ml.metrics import mean_squared_error, mean_absolute_error
from dask import delayed
import warnings

warnings.filterwarnings('ignore')

def build_features(df):
    """Hàm xử lý và trích xuất đặc trưng"""
    # Tạo giá trễ
    df['Lag_1'] = df['Close'].shift(1)
    df['Lag_2'] = df['Close'].shift(2)

    # Tạo các chỉ báo Moving Averages (SMA)
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()

    # Tạo đặc trưng biến động (Volatility)
    df['Volatility_20'] = df['Close'].rolling(window=20).std()

    # Xóa giá trị NaN
    return df.dropna()

@delayed
def real_time_forecast(model, data_dict):
    """Mô phỏng pipeline dự báo thời gian thực"""
    input_data = np.array([list(data_dict.values())])
    input_dask = da.from_array(input_data, chunks=(1, len(data_dict)))
    
    prediction = model.predict(input_dask).compute()
    return prediction[0]

def main():
    print("🚀 Khởi động Hệ thống Phân tích Dữ liệu Dask...")
    
    # 1. Thiết lập Cụm Dask Cục bộ (Local Cluster)
    cluster = LocalCluster(n_workers=4, threads_per_worker=2, memory_limit='4GB')
    client = Client(cluster)
    
    print(f"✅ Dask Cluster đã sẵn sàng!")
    print(f"📊 Mở link này trên trình duyệt để xem Dask Dashboard: {client.dashboard_link}")
    print("-" * 50)

    # 2. Tải và Tiền xử lý dữ liệu
    print("Đang tải dữ liệu NFLX.csv...")
    df = dd.read_csv('NFLX.csv')
    df['Date'] = dd.to_datetime(df['Date'])
    df = df.set_index('Date')
    df = df.dropna()

    # 3. Kỹ thuật đặc trưng
    df = build_features(df)
    features = ['Lag_1', 'Lag_2', 'SMA_20', 'SMA_50', 'Volatility_20']
    X = df[features]
    y = df['Close']

    # 4. Phân chia Train/Test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    X_train_arr = X_train.to_dask_array(lengths=True)
    y_train_arr = y_train.to_dask_array(lengths=True)
    X_test_arr = X_test.to_dask_array(lengths=True)
    y_test_arr = y_test.to_dask_array(lengths=True)

    # 5. Huấn luyện Mô hình
    print("⚙️ Đang huấn luyện mô hình Hồi quy Tuyến tính Phân tán...")
    model = LinearRegression(fit_intercept=True)
    model.fit(X_train_arr, y_train_arr)
    print("✅ Huấn luyện hoàn tất!")

    # 6. Đánh giá Mô hình
    y_pred = model.predict(X_test_arr)
    mse = mean_squared_error(y_test_arr, y_pred)
    mae = mean_absolute_error(y_test_arr, y_pred)
    rmse = np.sqrt(mse)

    print("-" * 50)
    print("📈 KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH:")
    print(f"   - Mean Absolute Error (MAE): {mae:.2f}")
    print(f"   - Root Mean Squared Error (RMSE): {rmse:.2f}")
    print("-" * 50)

    # Trực quan hóa
    y_test_pd = y_test.compute()
    y_pred_pd = pd.Series(y_pred.compute(), index=y_test_pd.index)

    plt.figure(figsize=(14, 6))
    plt.plot(y_test_pd.index, y_test_pd.values, label='Giá trị Thực tế (Netflix Close Price)', color='blue')
    plt.plot(y_test_pd.index, y_pred_pd.values, label='Giá trị Dự báo', color='orange', alpha=0.7)
    plt.title('Dự báo Giá Cổ phiếu Netflix bằng Dask-ML')
    plt.xlabel('Thời gian')
    plt.ylabel('Giá (USD)')
    plt.legend()
    plt.grid(True)
    
    print("Đang hiển thị biểu đồ. Đóng cửa sổ biểu đồ để tiếp tục chạy Pipeline thời gian thực...")
    plt.show()

    # 7. Mô phỏng Pipeline Thời gian thực
    print("-" * 50)
    print("🔄 Kích hoạt Pipeline Cảnh báo Thời gian thực...")
    latest_data = {
        'Lag_1': y_test_pd.iloc[-1], 
        'Lag_2': y_test_pd.iloc[-2],
        'SMA_20': y_test_pd.iloc[-20:].mean(),
        'SMA_50': y_test_pd.iloc[-50:].mean(),
        'Volatility_20': y_test_pd.iloc[-20:].std()
    }

    future_prediction = real_time_forecast(model, latest_data)
    predicted_price = future_prediction.compute()
    
    print(f"💰 [SYSTEM ALERT] Giá dự báo cho phiên tiếp theo của NFLX: {predicted_price:.2f} USD")
    if predicted_price < latest_data['Lag_1']:
        print("📉 Cảnh báo: Mô hình dự đoán giá cổ phiếu sẽ GIẢM.")
    else:
        print("📈 Tín hiệu: Mô hình dự đoán giá cổ phiếu sẽ TĂNG.")

    # Dọn dẹp tài nguyên
    client.close()
    cluster.close()
    print("🏁 Đã đóng Dask Cluster và hoàn thành chương trình.")

if __name__ == '__main__':
    main()