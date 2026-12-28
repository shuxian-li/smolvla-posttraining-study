"""将已装配的 SmolVLA 共享语言辅助解码器连接到语言前端。

本模块不加载模型、不启动训练；调用方负责提供已加载的策略、辅助解码器、
分词器和现有 encode_reply 函数。本桥接只提供严格的对象身份及输出边界检查。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

try:
    from .frontend import build_prompt
except ImportError:
    from frontend import build_prompt


SYSTEM = '你是机器人指令处理模块。按照用户消息中的协议输出结果，不添加解释。'


class BridgeError(ValueError):
    """共享身份、上下文长度或生成终止条件无效。"""


def chat_messages(prompt: str) -> list[dict]:
    """返回 SmolVLM 官方聊天模板所需的 system/user 消息。

    Args:
        prompt: 前端固定提示，内部以 JSON 字符串表达原始指令。

    Returns:
        list[dict]: content 采用官方多模态模板的文本项格式。
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise BridgeError('提示必须为非空文本')
    return [{'role': 'system', 'content': [{'type': 'text', 'text': SYSTEM}]},
            {'role': 'user', 'content': [{'type': 'text', 'text': prompt}]}]


def _prompt_ids(tokenizer, prompt: str) -> list[int]:
    """不截断地应用官方聊天模板并验证 token 边界。"""
    ids = tokenizer.apply_chat_template(chat_messages(prompt), tokenize=True,
                                        add_generation_prompt=True, return_dict=False)
    if not isinstance(ids, list) or not ids or any(not isinstance(i, int) for i in ids):
        raise BridgeError('聊天模板必须返回非空 token ID 列表')
    return ids


def verify_shared_objects(policy, auxiliary) -> object:
    """验证 VLA 与辅助解码器共享真实语言对象，而不依赖名字或哈希。

    Args:
        policy: 已加载的 SmolVLA 策略。
        auxiliary: 已装配的 SharedLanguageAuxiliary 实例。

    Returns:
        object: VLA 真正使用的 text_model 对象，可用于前端身份检查。

    Raises:
        BridgeError: 任一语言层、嵌入、归一化、旋转嵌入或输出头不共享。
    """
    try:
        vlm = policy.model.vlm_with_expert.vlm
        shared = vlm.model.text_model
        decoder = auxiliary.decoder
        layers = decoder.model.layers
        if len(shared.layers) != 16 or len(layers) != 32:
            raise BridgeError('预期 VLA 16 层及文本解码器 32 层')
        if any(layers[i] is not shared.layers[i] for i in range(16)):
            raise BridgeError('前 16 语言层没有逐对象共享')
        for actual, expected, name in ((decoder.model.embed_tokens, shared.embed_tokens, 'embedding'),
                                       (decoder.model.norm, shared.norm, 'norm'),
                                       (decoder.model.rotary_emb, shared.rotary_emb, 'rotary_emb'),
                                       (decoder.lm_head, vlm.lm_head, 'lm_head')):
            if actual is not expected:
                raise BridgeError(name + ' 对象没有共享')
    except (AttributeError, IndexError, TypeError) as exc:
        raise BridgeError('模型结构不匹配 SmolVLA 共享语言路径') from exc
    return shared


@dataclass(frozen=True)
class GenerationTrace:
    """单条推理生成的原始 token 和真实 EOS 证据。"""

    prompt_tokens: tuple[int, ...]
    completion_tokens: tuple[int, ...]
    eos_token_id: int
    text: str


class SmolVLABridge:
    """连接共享的 VLA 语言对象与辅助文本生成头。"""

    def __init__(self, policy, auxiliary, tokenizer, max_context_tokens: int,
                 max_new_tokens: int):
        """保存已经装配好的对象，不创建或复制模型。

        Args:
            policy: VLA 策略，拥有 16 层语言子模块。
            auxiliary: 前 16 层和 VLA 真正共享的 32 层文本解码器。
            tokenizer: 与模型匹配且提供官方聊天模板的分词器。
            max_context_tokens: 包括 prompt 和生成部分的最大 token 数。
            max_new_tokens: 生成 token 上限，结束前耗尽视为截断。
        """
        if not isinstance(max_context_tokens, int) or not isinstance(max_new_tokens, int) or min(max_context_tokens, max_new_tokens) <= 0:
            raise BridgeError('token 预算必须为正整数')
        if not isinstance(tokenizer.eos_token_id, int):
            raise BridgeError('分词器必须配置真实 EOS token')
        self.policy, self.auxiliary, self.tokenizer = policy, auxiliary, tokenizer
        self.max_context_tokens, self.max_new_tokens = max_context_tokens, max_new_tokens
        self._shared = verify_shared_objects(policy, auxiliary)
        self.last_trace: GenerationTrace | None = None

    @property
    def shared_language_module(self) -> object:
        """每次重新验证前端和 VLA 引用没有发生分离。"""
        current = verify_shared_objects(self.policy, self.auxiliary)
        if current is not self._shared:
            raise BridgeError('共享语言对象在初始化后发生变化')
        return current

    def generate(self, prompt: str) -> str:
        """贪心生成一条回复；未产生真实 EOS 时阻断输出。

        Args:
            prompt: frontend.build_prompt 生成的完整用户消息文本。

        Returns:
            str: 不含 EOS 与其他特殊 token 的原始回复。

        Raises:
            BridgeError: 共享身份、长度或 EOS/特殊 token 检查失败。
        """
        import torch
        shared = self.shared_language_module
        ids = _prompt_ids(self.tokenizer, prompt)
        if len(ids) + self.max_new_tokens > self.max_context_tokens:
            raise BridgeError('上下文或生成预算过长，不允许截断')
        decoder = self.auxiliary.decoder
        if getattr(decoder, 'training', False):
            raise BridgeError('生成前请显式设置解码器为评测模式')
        prompt_tensor = torch.tensor([ids], dtype=torch.long, device=shared.embed_tokens.weight.device)
        eos = self.tokenizer.eos_token_id
        pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else eos
        self.last_trace = None
        with torch.inference_mode():
            output = decoder.generate(input_ids=prompt_tensor, attention_mask=torch.ones_like(prompt_tensor),
                                      do_sample=False, max_new_tokens=self.max_new_tokens,
                                      use_cache=True, eos_token_id=eos, pad_token_id=pad)
        if output.ndim != 2 or output.shape[0] != 1 or output.shape[1] < len(ids):
            raise BridgeError('解码器输出形状不合法')
        if output[0, :len(ids)].tolist() != ids:
            raise BridgeError('生成序列没有保留原 prompt 前缀')
        tokens = output[0, len(ids):].tolist()
        if eos not in tokens:
            raise BridgeError('回复缺少真实 EOS，可能被截断')
        end = tokens.index(eos)
        if any(t != pad for t in tokens[end + 1:]):
            raise BridgeError('EOS 后包含非 padding token')
        special = set(self.tokenizer.all_special_ids)
        if any(t in special for t in tokens[:end]):
            raise BridgeError('回复含意外特殊 token')
        raw = self.tokenizer.decode(tokens[:end], skip_special_tokens=False)
        self.last_trace = GenerationTrace(tuple(ids), tuple(tokens), eos, raw)
        return raw


def encode_training_reply(original: str, reply: str, sample_id: str, tokenizer,
                          max_context_tokens: int, encode_reply: Callable) -> dict:
    """调用项目原有 encode_reply 并核实与推理的模板前缀一致。

    Args:
        original: 用户原指令。
        reply: 审核后的结构化目标文本。
        sample_id: 训练样本唯一 ID。
        tokenizer: 推理使用的同一个分词器。
        max_context_tokens: 完整输入及答案的 token 长度上限。
        encode_reply: 注入 experiments.runtime.vla_language_auxiliary.encode_reply。

    Returns:
        dict: 原 encode_reply 的 input_ids、labels 和边界信息。

    Raises:
        BridgeError: 模板前缀、监督掩码、真实 EOS 或长度不一致。
    """
    if not isinstance(reply, str) or not reply or not isinstance(sample_id, str) or not sample_id:
        raise BridgeError('回复及样本 ID 必须为非空文本')
    prompt = build_prompt(original)
    prefix = _prompt_ids(tokenizer, prompt)
    row = {'id': sample_id, 'text': prompt,
           'prompt': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}],
           'chosen': reply}
    encoded = encode_reply(row, tokenizer, max_context_tokens, member='chosen')
    try:
        ids, labels = encoded['input_ids'], encoded['labels']
        if (not ids or len(ids) > max_context_tokens or len(ids) != len(labels)
                or ids[:len(prefix)] != prefix or encoded['prompt_tokens'] != len(prefix)
                or labels[:len(prefix)] != [-100] * len(prefix)
                or labels[len(prefix):] != ids[len(prefix):]
                or ids[-1] != tokenizer.eos_token_id):
            raise BridgeError('训练编码与推理模板、掩码或 EOS 不一致')
    except (KeyError, TypeError, IndexError) as exc:
        raise BridgeError('训练编码结果结构不合法') from exc
    return encoded
