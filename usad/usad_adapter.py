# usad_adapter.py (新建文件)

import torch
from torch.utils.data import DataLoader, TensorDataset
import os # 需要导入 os 模块来创建目录

# 从原始文件中导入所有需要的模块和函数
from usad import UsadModel, training, testing
from utils import get_default_device, to_device

class USAD_Adapter:
    """
    这是一个适配器类，它封装了USAD模型的训练和测试过程，
    使其拥有.fit()和.decision_function()方法，
    从而可以无缝对接到您的实验框架中。
    """
    def __init__(self, w_size=12, z_size=38, epochs=100, batch_size=128):
        self.device = get_default_device()
        self.epochs = epochs
        self.batch_size = batch_size
        
        # 在内部创建USAD模型
        self.model = UsadModel(w_size, z_size)
        to_device(self.model, self.device)

    def fit(self, X_train, X_val):
        """
        这个方法会调用原始的 training 函数。
        """
        print("Starting USAD model training...")
        # 创建DataLoader以匹配原始函数的输入要求
        train_loader = DataLoader(TensorDataset(X_train), batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(TensorDataset(X_val), batch_size=self.batch_size, shuffle=False)
        
        # 直接调用原始的 training 函数
        self.history = training(self.epochs, self.model, train_loader, val_loader)
        print("Training complete.")

    # +++ 新增的方法 +++
    def save_model(self, file_path):
        """
        保存训练好的模型的状态字典。
        """
        # 确保存储模型的目录存在
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        # 保存模型的状态字典
        torch.save(self.model.state_dict(), file_path)
        print(f"Model saved to {file_path}")

    def decision_function(self, X_test):
        """
        这个方法会调用原始的 testing 函数，并返回异常分数。
        这完全符合您框架中 model_inferences_ad 的要求。
        """
        print("Calculating anomaly scores using testing function...")
        # 创建DataLoader
        test_loader = DataLoader(TensorDataset(X_test), batch_size=self.batch_size, shuffle=False)
        
        # 直接调用原始的 testing 函数
        results_list = testing(self.model, test_loader)
        
        # 将返回的批次结果拼接成一个完整的张量
        anomaly_scores = torch.cat(results_list).cpu()
        print("Score calculation complete.")
        return anomaly_scores