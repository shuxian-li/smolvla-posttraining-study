"""验证损失早停：显著改善重置耐心，另记真实最低损失检查点。"""
from dataclasses import dataclass
import math


@dataclass
class LossEarlyStop:
    """保存确定性的早停状态；没有模型生成或优化器副作用。

    Attributes:
        min_epoch: 允许停止的最早总轮次，包含已完成的前5轮。
        patience: 连续未达显著改善阈值的轮数。
        min_delta: 相对上次显著改善锚点所需的绝对CE下降量。
        best_loss: 实际最低验证平均CE，不受min_delta限制。
        best_epoch: 实际最低CE轮次，平局保持较早轮次。
        anchor_loss: 用于重置耐心的最近显著改善损失。
        bad_epochs: 自锚点以来未显著改善的轮数。
    """

    min_epoch: int=10
    patience: int=5
    min_delta: float=.001
    best_loss: float=math.inf
    best_epoch: int=-1
    anchor_loss: float=math.inf
    bad_epochs: int=0

    def observe(self,epoch,loss):
        """记录一次完整验证集损失，返回是否应提前停止。"""
        if not math.isfinite(loss):
            raise ValueError('验证损失非有限，属于技术失败而不是正常早停')
        if loss<self.best_loss:
            self.best_loss,self.best_epoch=loss,epoch
        if loss<self.anchor_loss-self.min_delta:
            self.anchor_loss,self.bad_epochs=loss,0
        else:
            self.bad_epochs+=1
        return epoch>=self.min_epoch and self.bad_epochs>=self.patience
