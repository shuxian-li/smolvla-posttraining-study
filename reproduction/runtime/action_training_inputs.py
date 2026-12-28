"""用户授权6000次更新的原文/改写曝光方案及真实动作绑定。

只使用原动作训练曝光和审核过的27条示范指令，不将其他语言正例映射为动作。
"""
import hashlib


def view_name(position,phase):
    """用固定位置哈希打散视图，第二遍相同位置必取相反视图。

    Args:
        position: 原24000曝光内的0起始位置。
        phase: 0或1，每阶段3000更新；不由模型输赢决定。
    Returns:
        str: original或rewrite；两遍总曝光各24000。
    """
    if not isinstance(position,int) or not 0<=position<24000 or phase not in (0,1):
        raise ValueError('位置或阶段超出预注册范围')
    first=hashlib.sha256(f'shared-rewrite-view-v1:{position}'.encode()).digest()[0]&1
    return ('original','rewrite')[first^phase]


class ActionInputs:
    """将冻结曝光、噪声、时间及助手审核改写接到原生Flow接口。"""

    def __init__(self,runtime,data,cache,reviewed_train,shared_root,device='cuda'):
        """绑定真实只读数据；不执行模型前向。

        Args:
            runtime: 本轮模型及原生处理器。
            data: 原项目FormalData。
            cache: 经验证的CachedVision。
            reviewed_train: 本轮已审核语言训练记录。
            shared_root: 原24000曝光数据根目录。
            device: 实际计算设备。
        """
        import json
        import numpy as np
        from pathlib import Path
        self.runtime,self.data,self.cache,self.device=runtime,data,cache,device
        root=Path(shared_root)
        self.order=np.load(root/'order.npy')
        self.exposures=json.loads((root/'A2/exposures.json').read_text())
        self.noise=np.load(root/'flow_noise.npy',mmap_mode='r')
        self.times=np.load(root/'flow_times.npy',mmap_mode='r')
        self.rows={r['source_id']:r for r in reviewed_train if r['action_demonstration_available']}
        assert len(self.rows)==27 and len(self.exposures)==len(self.order)==24000
        for position,entry in enumerate(self.exposures):
            assert entry['position']==position and entry['index']==int(self.order[position])
            row=self.rows[entry['text_id']]
            assert row['original']==entry['text'] and row['target']['decision']=='EXECUTE'
            assert row['review']['approved'] and row['split']=='train'
            record=data.records[entry['index']]
            assert record['split']=='train' and record['episode']==entry['episode'] and record['frame']==entry['frame']

    def loss(self,position,phase):
        """取指定曝光的一个视图，保持原观测/动作/噪声/Flow时间。

        Args:
            position: 本阶段0..23999曝光位置。
            phase: 0或1；同位置两阶段各训练一种视图。
        Returns:
            tuple: 可微原生Flow损失及可追溯曝光记录。
        """
        import torch
        import numpy as np
        from .native_flow import FlowBinding,NativeFlowAdapter
        entry=self.exposures[position]
        source=self.rows[entry['text_id']]
        kind=view_name(position,phase)
        instruction=source['original'] if kind=='original' else source['target']['rewrite']
        ident=f"{entry['text_id']}@{position}"
        binding=FlowBinding('original_formal_action_v1',str(entry['episode']),f"record:{entry['index']}",
            self.data.records[entry['index']]['task_id'],entry['index'],
            torch.from_numpy(np.array(self.noise[position:position+1])),torch.tensor([self.times[position]]))
        view=dict(source_id=ident,split='train',decision='EXECUTE',dataset_id=binding.dataset_id,
            episode_id=binding.episode_id,trajectory_ref=binding.trajectory_ref,instruction=instruction)
        adapter=NativeFlowAdapter(self.runtime,self.data,self.cache,{ident:binding},self.device)
        value=adapter(view)
        return value,dict(position=position,phase=phase,source_id=entry['text_id'],record_index=entry['index'],
            view=kind,instruction=instruction,noise_position=position,time_position=position)
