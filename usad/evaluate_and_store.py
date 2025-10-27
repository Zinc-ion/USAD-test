# evaluate_and_store.py (使用这个版本)
import os
import torch
from sklearn.metrics import precision_score, recall_score, f1_score
import torch.nn.functional as F
import numpy as np

def evaluate_and_store(test_score, truth_labels, file_key="result", model_name="model", threshold=0.5):
    if truth_labels.dtype == torch.bfloat16:
        truth_labels = truth_labels.to(torch.float32)
    truth_labels = truth_labels.cpu().numpy().astype(int)
    test_score = test_score.cpu().numpy() if isinstance(test_score, torch.Tensor) else test_score

    # 将test_score记录到日志中，方便调试，前面带上列号,单独存放在一个文件夹
    os.makedirs(f"{model_name}/logs", exist_ok=True)
    with open(f"{model_name}/logs/_{file_key}_初始test_score.log", "w") as f:
        for i, score in enumerate(test_score):
            f.write(f"{i}: {score}\n")

    print(f"test_score个数: {len(test_score)}, truth_labels个数: {len(truth_labels)}")

    # 使用减去均值和除以标准差来标准化分数
    # 为防止标准差为0导致除零错误，增加一个极小值 epsilon

    # epsilon = 1e-8
    # mean_score = test_score.mean()
    # std_score = test_score.std() 
    # test_score = (test_score - mean_score) / (std_score + epsilon)

    # 将标准化后的分数使用 sigmoid 将分数转换为概率,然后转换为 NumPy 数组，以适配0.5的阈值

    # test_score = F.sigmoid(torch.tensor(test_score, dtype=torch.float32)).numpy()

    # 将转换后的分数记录到日志中，前面带上列号，单独存放在一个文件夹

    # os.makedirs(f"{model_name}/logs", exist_ok=True)
    # with open(f"{model_name}/logs/_{file_key}_转换后test_score.log", "w") as f:
    #     for i, score in enumerate(test_score):
    #         f.write(f"{i}: {score}\n")


    print(f"_{file_key}_前五十个转换后的test_score: {test_score[:50]} ...")

    # 取门控值为中位数
    threshold = np.median(test_score)
    
    print(f"_{file_key}_使用的阈值 (中位数): {threshold}")

    y_pred = (test_score >= threshold).astype(int)

    print(f"_{file_key}_前五十个y_pred: {y_pred[:50]} ...")

    precision = precision_score(truth_labels, y_pred)
    recall = recall_score(truth_labels, y_pred)
    f1 = f1_score(truth_labels, y_pred)
    
    # 打印当前节点的评估指标
    print(f"节点 {file_key} -> Precision: {round(precision, 4)}, Recall: {round(recall, 4)}, F1: {round(f1, 4)}")

    if not os.path.exists(model_name):
        os.makedirs(model_name, exist_ok=True)
        
    file_name = os.path.join(model_name, f"{model_name}_{file_key}.txt")
    with open(file_name, 'w') as file:
        file.write(f"Precision: {round(precision, 4)}\n")
        file.write(f"Recall: {round(recall, 4)}\n")
        file.write(f"F1: {round(f1, 4)}\n")
        file.write(f"结果标识: {file_key}\n")
        file.write(f"测试样本数: {len(truth_labels)}\n")
        file.write(f"异常样本数: {int(sum(truth_labels))}\n")
        file.write(f"门控值 (中位数): {threshold}\n")
        
    return precision, recall, f1

# 这个函数现在和您框架中的版本完全一样
def model_inferences_ad(test_set, truth_label, file_key, clf, model_name, threshold=0.5):
    # 获取异常分数 (通过调用适配器的 .decision_function)
    scores = clf.decision_function(test_set)
    # 评估并存储结果
    precision, recall, f1 = evaluate_and_store(scores, truth_label, file_key=file_key, model_name=model_name, threshold=threshold)
    print(f"{model_name}_{file_key} 处理完成!!")
    return precision, recall, f1