import numpy as np
from scipy._lib.array_api_compat import torch
from scipy.special import softmax


def select_samples(unlabeled_data, model, budget):
    """基于熵选择最有价值的样本进行标注"""
    entropies = []

    for sample in unlabeled_data:
        # 获取模型预测概率
        probs = model.predict_proba(sample)
        # 计算熵
        entropy = -np.sum(probs * np.log(probs + 1e-8))
        entropies.append(entropy)

    # 选择熵最高的样本（最不确定的）
    high_entropy_indices = np.argsort(entropies)[-budget:]
    return unlabeled_data[high_entropy_indices]


def entropy_guided_distillation(teacher_logits, student_logits,
                                temperature, entropy_threshold):
    """熵引导的知识蒸馏"""

    # 计算教师模型输出的熵
    teacher_probs = softmax(teacher_logits / temperature)
    teacher_entropy = -torch.sum(teacher_probs * torch.log(teacher_probs + 1e-8))

    # 根据熵调整蒸馏强度
    if teacher_entropy > entropy_threshold:
        # 高熵：教师也不确定，降低蒸馏权重
        distill_weight = 0.3
    else:
        # 低熵：教师确定，增加蒸馏权重
        distill_weight = 0.7

    # 计算蒸馏损失
    distill_loss = KL_divergence(
        softmax(student_logits / temperature),
        teacher_probs
    )

    return distill_weight * distill_loss


class EntropyGuidedActiveLearning:
    pass


