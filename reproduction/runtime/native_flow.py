"""把两个语言视图连接至既有 FormalData 和原生 Flow 损失。

本适配器不加载数据、模型或检查点，也不更新模型。绑定及噪声由训练
协议提供；同一 source 的两个视图使用相同观测、动作标签、噪声与时间。
视觉缓存必须来自已经验证且冻结的原项目 CachedVision。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.data import default_collate


@dataclass(frozen=True)
class FlowBinding:
    """一条指令来源与某个原始训练观测及随机输入的显式绑定。"""

    dataset_id: str
    episode_id: str
    trajectory_ref: str
    task_id: int
    record_index: int
    noise: torch.Tensor
    flow_time: torch.Tensor


class NativeFlowAdapter:
    """根据原项目的 sample→处理器→策略调用，保留原 Flow 计算路径。"""

    def __init__(self, runtime: tuple, data: Any, cache: Any,
                 bindings: dict[str, FlowBinding], device: str):
        self.policy, self.preprocess = runtime[:2]
        self.data, self.cache, self.bindings, self.device = data, cache, bindings, device

    def __call__(self, view: dict[str, Any]) -> torch.Tensor:
        binding = self.bindings[view['source_id']]
        if view.get('split') != 'train' or view.get('decision') != 'EXECUTE':
            raise ValueError('只允许可执行训练样本计算动作损失')
        if any(view.get(k) != getattr(binding, k) for k in ('dataset_id', 'episode_id', 'trajectory_ref')):
            raise ValueError('视图与绑定的动作示范不一致')
        if not 0 <= binding.record_index < len(self.data.records):
            raise ValueError('观测索引超出训练数据范围')
        record = self.data.records[binding.record_index]
        if (record['split'] != 'train' or str(record['episode']) != binding.episode_id
                or record['task_id'] != binding.task_id):
            raise ValueError('绑定的观测不是指定训练轨迹和任务')
        if tuple(binding.noise.shape) != (1, 50, 32) or binding.flow_time.numel() != 1:
            raise ValueError('Flow 噪声或时间维度不正确')
        # 每次重建输入：只替换任务文字，图像索引、状态和专家动作由同一条观测提供。
        sample = self.data.sample(binding.record_index, view['instruction'], False)
        batch = self.preprocess(default_collate([sample]))
        self.cache.set(binding.record_index)
        noise = binding.noise.detach().clone().to(self.device)
        flow_time = binding.flow_time.detach().clone().reshape(1).to(self.device)
        loss, _ = self.policy(batch, noise=noise, time=flow_time)
        return loss
