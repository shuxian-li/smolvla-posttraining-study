"""含EOS的完整回答DPO，参考分数必须来自冻结模型或经SHA绑定的缓存。"""
import torch
import torch.nn.functional as F


def completion_logps(logits: torch.Tensor, labels: torch.Tensor) -> tuple:
    """汇总下一token回答logp，排除prompt/padding而保留EOS。

    Args:
        logits: (B,T,V)因果解码logits。
        labels: (B,T)目标ID；prompt及pad位置为-100，回答和EOS为真实ID。
    Returns:
        (B,)完整回答logp之和及(B,)有效token计数，不使用长度平均冒充标准DPO。
    Raises:
        ValueError: 维度不匹配或某条回答没有任何监督token。
    """
    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError('Expected logits B,T,V and labels B,T')
    target = labels[:, 1:]  # 第t位置logits预测第t+1位置标签。
    mask = target != -100  # prompt和pad不参与偏好概率。
    counts = mask.sum(dim=-1)
    if torch.any(counts == 0):
        raise ValueError('Empty supervised completion')
    safe_target = target.masked_fill(~mask, 0)  # gather只接收合法ID，掩码位置随后归零。
    logp = logits[:, :-1].float().log_softmax(dim=-1).gather(-1, safe_target.unsqueeze(-1)).squeeze(-1)
    return (logp * mask).sum(dim=-1), counts


def dpo_loss(policy_scores: torch.Tensor, reference_scores: torch.Tensor, beta: float = .1) -> torch.Tensor:
    """计算标准参考相对chosen/rejected排序损失。

    Args:
        policy_scores: (N,2)当前策略完整回答logp，列依次为chosen/rejected。
        reference_scores: (N,2)相同输入/完整回答的冻结参考logp，不允许梯度。
        beta: 正的参考相对排序尺度，不等同实际KL硬约束。
    Returns:
        标量平均负logsigmoid损失。
    Raises:
        ValueError: 形状、参考梯度或beta不满足约定。
    """
    if policy_scores.ndim != 2 or policy_scores.shape[-1] != 2 or reference_scores.shape != policy_scores.shape:
        raise ValueError('Expected N,2 aligned scores')
    if reference_scores.requires_grad or beta <= 0:
        raise ValueError('Reference must be frozen and beta positive')
    relative = (policy_scores[:, 0]-policy_scores[:, 1])-(reference_scores[:, 0]-reference_scores[:, 1])
    return -F.logsigmoid(beta*relative).mean()
