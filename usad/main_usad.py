# main_usad.py (使用这个版本)
import os
import gc
import torch
import numpy as np

from preprocessing import generate_data_for_ad
from evaluate_and_store import model_inferences_ad
from usad_adapter import USAD_Adapter # 导入我们新建的适配器

# --- 配置参数 ---
DATASET_PATH = "/data/xinjia/data/netModel"
MODEL_NAME = "USAD_baseline"
test_set_name = "test"
WINDOW_SIZE = 10 # 论文中在SWaT数据集上使用了K=10或12，10是一个很好的起点
Z_SIZE = 38 # 潜在空间维度，可以根据需要调整
CHECKPOINTS_DIR = "Checkpoints" # 新增：定义保存模型的目录
EPOCHS = 25
BATCH_SIZE = 128


def get_node_ids(data_dir):
    """获取数据目录下所有节点ID"""
    _node_ids = []
    csv_dir = os.path.join(data_dir, "train")

    print(f"Scanning directory for node IDs: {csv_dir}")

    if os.path.exists(csv_dir):
        for filename in os.listdir(csv_dir):
            if filename.endswith(".csv") and filename.split(".")[0].isdigit():
                _node_ids.append(int(filename.split(".")[0]))
    return sorted(_node_ids)


if __name__ == '__main__':
    node_ids = get_node_ids(DATASET_PATH)
    print(f"总共找到{len(node_ids)}个节点的数据")
    
    all_precisions, all_recalls, all_f1s = [], [], []
    
    for node_id in node_ids:
        print(f"\n===== 开始处理节点: {node_id} =====")
        
        X_train, X_val, y_train, y_val, X_test, y_test = generate_data_for_ad(node_id, torch.float32, window_size=WINDOW_SIZE)
        
        print(f"训练集形状: {X_train.shape}, 验证集形状: {X_val.shape}, 测试集形状: {X_test.shape}")
        print(f"训练集标签形状: {y_train.shape}, 验证集标签形状: {y_val.shape}, 测试集标签形状: {y_test.shape}")
        print(f"window_size: {WINDOW_SIZE}, w_size={X_train.shape[1]}，特征维度: {X_train.shape[1] // WINDOW_SIZE}")
        print(f"z_size: {Z_SIZE}")
        print(f"epochs: {EPOCHS}, batch_size: {BATCH_SIZE}")

        # 1. 初始化我们的适配器
        clf = USAD_Adapter(w_size=X_train.shape[1], z_size=Z_SIZE, epochs=EPOCHS, batch_size=BATCH_SIZE)

        # 2. 训练模型 (调用 .fit 方法)
        clf.fit(X_train, X_val)

        # +++ 新增的步骤：保存模型文件 +++
        model_dir = os.path.join(CHECKPOINTS_DIR, MODEL_NAME)
        model_file_path = os.path.join(model_dir, f"usad_model_node_{node_id}.pt")
        clf.save_model(model_file_path)
        
        # 3. 在测试集上进行推理 (调用您框架的函数)
        # 这里的调用方式和您的 TriP-LLM-Test/main.py 完全一致！
        precision, recall, f1 = model_inferences_ad(
            X_test, y_test,
            file_key=f"_node{node_id}_{test_set_name}",
            clf=clf, # 传入适配器实例
            model_name=MODEL_NAME
        )
        
        all_precisions.append(precision)
        all_recalls.append(recall)
        all_f1s.append(f1)
        
        del clf, X_train, X_val, X_test, y_train, y_val, y_test
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        print(f"=== 完成节点: {node_id} ===\n")

    print("\n===== 所有节点处理完毕, 平均指标如下 =====")
    print(f"平均 Precision: {np.mean(all_precisions):.4f}")
    print(f"平均 Recall:    {np.mean(all_recalls):.4f}")
    print(f"平均 F1-Score:   {np.mean(all_f1s):.4f}")