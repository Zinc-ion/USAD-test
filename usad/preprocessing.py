import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from Util import setseed
from anomaly_util import AnomalyUtil

# 新增一个函数来创建滑动窗口
def create_sliding_windows(data, window_size):
    sequences = []
    data_len = len(data)
    for i in range(data_len - window_size + 1):
        window = data[i:i + window_size]
        sequences.append(window)
    # 将窗口展平 (flatten)
    # 注意：确保输入是numpy array
    sequences = np.array(sequences)
    return sequences.reshape(sequences.shape[0], -1)


def generate_data_for_ad(node_id, data_type=torch.float32, window_size=10): 
    setseed(42)
    # 构建文件路径
    base_dir = "/data/xinjia/data/netModel"
    train_path = f"{base_dir}/train/{node_id}.csv"
    test_path = f"{base_dir}/eval/{node_id}.csv"

    print(f"train_path: {train_path}")
    print(f"test_path: {test_path}")

    # 读取CSV文件
    with open(train_path, "r") as r:
        train_logs = [AnomalyUtil.row_data_to_log(row) for row in r]
    with open(test_path, "r") as r:
        test_logs = [AnomalyUtil.row_data_to_log(row) for row in r]
    # 提取标签
    train_labels = AnomalyUtil.extract_field_values(train_logs, "label")

    # print(f"train_labels: {train_labels}")

    test_labels = AnomalyUtil.extract_field_values(test_logs, "label")

    # print(f"test_labels: {test_labels}")

    # 提取特征
    fields = AnomalyUtil.get_field_names(train_logs[0])
    train_features = np.array([
        [AnomalyUtil.extract_field_value(log, field) for field in fields]
        for log in train_logs
    ])
    test_features = np.array([
        [AnomalyUtil.extract_field_value(log, field) for field in fields]
        for log in test_logs
    ])
    # 标准化
    scaler = StandardScaler()
    scaler.fit(train_features)
    train_norm = scaler.transform(train_features)
    test_norm = scaler.transform(test_features)


    '''
    windows修改1
    '''
    # ！！！窗口化核心修改在这里 ！！！
    # 对标准化后的数据应用滑动窗口
    train_windows = create_sliding_windows(train_norm, window_size)
    test_windows = create_sliding_windows(test_norm, window_size)
    
    # 注意：标签也需要对齐。通常，一个窗口的标签由该窗口的最后一个点决定。
    train_labels_windows = train_labels[window_size - 1:]
    test_labels_windows = test_labels[window_size - 1:]

    # print(f"train_windows: {train_windows}")
    # print(f"train_labels_windows: {train_labels_windows}")
    # print(f"test_windows: {test_windows}")
    # print(f"test_labels_windows: {test_labels_windows}")

# 划分训练集和验证集 (现在使用窗口化后的数据)
    X_train, X_val, y_train, y_val = train_test_split(train_windows, train_labels_windows, test_size=0.2, random_state=42,
                                                      stratify=train_labels_windows)
    '''
    windows修改2
    '''
    # 转换为torch张量
    X_train = torch.tensor(X_train, dtype=data_type)
    y_train = torch.tensor(y_train, dtype=data_type)

    X_val = torch.tensor(X_val, dtype=data_type)
    y_val = torch.tensor(y_val, dtype=data_type)

    '''
    windows修改1
    '''
    X_test = torch.tensor(test_windows, dtype=data_type)
    y_test = torch.tensor(test_labels_windows, dtype=data_type)
    '''
    windows修改2
    '''

    return X_train, X_val, y_train, y_val, X_test, y_test
