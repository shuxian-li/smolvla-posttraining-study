"""Fixed observation, frozen visual cache and offline loss from the historical protocol."""

from pathlib import Path
import numpy as np
import torch
from torch.utils.data import default_collate
from reproduction.assets import read


class FormalData:
    """读取共享平铺数据，保留原始动作尺度和完整episode边界。

    Attributes:
        records: 每个可用观测的split/task/episode/frame/end索引。
        numeric: 原始state/action完整train+validation轨迹数组。
        images: uint8只读memmap，(16071,2,3,256,256)。
        language: 已审核train/validation及官方表达。
    """
    def __init__(self, root):
        """只读取已冻结正式数据，不加载test图像或最终初始化。"""
        self.records = read(Path(root)/'records.json')
        self.numeric = np.load(Path(root)/'numeric.npz')
        self.images = np.load(Path(root)/'images.npy',mmap_mode='r')
        self.language = read(Path(root)/'language.json')
        # canonical：每任务固定官方表达，不按输入文字推断环境身份。
        self.canonical = {row['gold_task_id']:row for row in self.language['canonical.jsonl']}



    def sample(self,index: int,text: str,real_images: bool=True) -> dict:
        """构造单个真实state/专家动作窗口，缓存路径可用同形状图像占位。

        Args:
            index: 观测索引，只能是已准备train或固定validation。
            text: 原始已审核正例。
            real_images: False仅允许已设定视觉缓存时使用；不是新的训练图像。
        Returns:
            dict: 原尺度state8/action(50,7)、pad mask和CHW[0,1]图像。
        """
        # row/indices/pad：在本episode末尾截断，不从下一条episode补标签。
        row = self.records[index]
        indices = np.arange(row['numeric_index'],row['numeric_index']+50)
        pad = indices>=row['episode_end']
        # sample：标签和状态使用浮点副本，防止处理器原地修改共享源。
        sample = {'observation.state':torch.tensor(self.numeric['state'][row['numeric_index']]),
            'action':torch.tensor(self.numeric['action'][np.minimum(indices,row['episode_end']-1)]),
            'action_is_pad':torch.tensor(pad),'task':text}
        for camera_id,camera in enumerate(('observation.images.image','observation.images.image2')):
            sample[camera] = torch.tensor(np.array(self.images[index,camera_id])).float()/255 if real_images else torch.zeros(3,256,256)
        return sample

class CachedVision:
    """为单线程训练提供逐观测固定视觉embedding，使用前必须set。

    Attributes:
        cache: 原dtype逐位保存的视觉输出memmap。
        descriptor: dtype/shape/来源哈希。
        original: 原embed_image方法，close时恢复。
        current: 当前观测两路CUDA tensor。
        calls: 当前样本已消费相机数，必须恰好2。
    """
    def __init__(self, policy, root):
        """安装本进程局部包装，不修改上游源码或模型权重。

        Args:
            policy: 当前VLA，视觉和connector必须全部冻结。
        """
        self.descriptor = read(Path(root)/'vision_cache.json')
        self.cache = np.load(Path(root)/'vision.npy',mmap_mode='r')
        self.module = policy.model.vlm_with_expert
        assert all(not p.requires_grad for p in self.module.get_vlm_model().vision_model.parameters())
        assert all(not p.requires_grad for p in self.module.get_vlm_model().connector.parameters())
        self.original = self.module.embed_image
        self.current = None
        self.calls = 0
        self.module.embed_image = self.embed

    def set(self,index: int) -> None:
        """设置下一次前向的固定两路视觉输出，拒绝跨样本漏调用。

        Args:
            index: 原观测索引。
        """
        assert self.current is None or self.calls==2
        # value：原缓存uint16表示BF16字节，或FP32数值；不做有损量化。
        value = torch.from_numpy(np.array(self.cache[index],copy=True))
        self.current = value.view(torch.bfloat16).to('cuda') if self.descriptor['dtype']=='torch.bfloat16' else value.to('cuda')
        self.calls = 0

    def embed(self,image: torch.Tensor) -> torch.Tensor:
        """按原prepare_images顺序返回原视觉结果，其余prefix流程保持原实现。

        Args:
            image: 原模型prepare_images的同形状占位，不作为新数据使用。
        Returns:
            torch.Tensor: (1,N,D)当前相机原始冻结视觉embedding。
        """
        assert self.current is not None and self.calls<2 and image.shape[0]==1
        # result：返回未缩放embedding；原embed_prefix仍执行原缩放和mask逻辑。
        result = self.current[self.calls:self.calls+1]
        self.calls += 1
        return result

    def close(self) -> None:
        """恢复原视觉函数，禁止缓存包装进入实际机器人推理。"""
        self.module.embed_image = self.original

def offline_validation(policy,pre,data: FormalData,cache: CachedVision,seed: int) -> dict:
    """固定36验证观测×5表达，用固定noise/time只测动作Flow Matching损失。

    Args:
        policy: 当前候选，不修改权重。
        pre: 同P0 checkpoint预处理。
        data: 共享验证观测和家族隔离开发表达。
        cache: 已验证固定视觉缓存。
        seed: 每个观测独立噪声种子，同观测所有表达相同。
    Returns:
        dict: 每单元损失、各task/language均值及等权macro loss。
    """
    policy.eval()
    # records/groups：只含validation观测，最终test不加载。
    records,groups = [],{}
    with torch.no_grad():
        for index,row in enumerate(data.records):
            if row['split']!='validation':
                continue
            texts = [data.canonical[row['task_id']]]+[text for text in data.language['validation.jsonl'] if text['gold_task_id']==row['task_id']]
            for text in texts:
                batch = pre(default_collate([data.sample(index,text['text'],False)]))
                cache.set(index)
                generator = torch.Generator(device='cuda').manual_seed(seed+index)
                noise = torch.randn((1,50,32),generator=generator,device='cuda')
                loss,_ = policy(batch,noise=noise,time=torch.tensor([0.5],device='cuda'))
                category = 'canonical' if text['id'].startswith('canonical') else text['language']
                groups.setdefault(f"task{row['task_id']}_{category}",[]).append(float(loss))
                records.append(dict(index=index,episode=row['episode'],frame=row['frame'],text_id=text['id'],loss=float(loss)))
    assert len(records)==180 and len(groups)==9
    means = {name:float(np.mean(values)) for name,values in groups.items()}
    return dict(cases=records,stratum_means=means,macro_loss=float(np.mean(list(means.values()))))
