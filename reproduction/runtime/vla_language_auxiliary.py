"""共享 SmolVLA 语言层的辅助因果解码器，仅用于文本训练与审计。

动作路径保留原有16层；文本路径追加冻结的原始16层。两种路径引用同一
组语言LoRA，不生成或传递在线路由文本。该结构的效果必须通过实验验证。
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import torch
from torch import nn


def align_head_dtype(module: nn.Module, inputs: tuple) -> tuple:
    """将隐藏状态转为冻结LM head的dtype，保留反向传播。

    Args:
        module: 原始语言输出Linear，权重可能保持FP32而主干为BF16。
        inputs: Linear位置参数，首项为(B,L,960)隐藏状态。

    Returns:
        tuple: dtype与head权重一致的输入，不改变任何参数字节。
    """
    return (inputs[0].to(module.weight.dtype), *inputs[1:])


def parameter_digest(module: nn.Module, frozen_only: bool = True) -> str:
    """流式计算模块参数字节哈希，包含名称、尺寸与dtype。

    Args:
        module: 待核验模块；共享参数由named_parameters自动去重。
        frozen_only: True时跳过可训练LoRA，检测底座是否被改变。

    Returns:
        str: SHA256摘要；仅对相同参数命名结构进行前后比较。
    """
    # digest/name/parameter：哈希状态、有序参数名和当前参数张量。
    digest = hashlib.sha256()
    for name, parameter in module.named_parameters():
        if frozen_only and parameter.requires_grad:
            continue
        digest.update(f'{name}|{tuple(parameter.shape)}|{parameter.dtype}'.encode())
        digest.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def inject_language_lora(policy: nn.Module, config: dict) -> dict:
    """只在共享语言层0—14的q/v投影注入FP32 LoRA。

    Args:
        policy: 严格恢复的SmolVLA策略，调用前不应带任何适配器。
        config: 含lora_r/lora_alpha的冒烟配置。

    Returns:
        dict: 模块、参数名、数量及dtype审计。

    Raises:
        ValueError: 注入范围或张量数与预先固定的结构不符。
    """
    from peft import LoraConfig, inject_adapter_in_model
    # parameter：先冻结整个策略，随后仅由PEFT启用指定适配器。
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    # targets：显式列出15层×2个模块，禁止命中视觉或动作专家。
    # layer/projection：语言层索引和注意力投影类型。
    targets = [f'model.vlm_with_expert.vlm.model.text_model.layers.{layer}.self_attn.{projection}'
               for layer in range(15) for projection in ('q_proj', 'v_proj')]
    # settings：只增加LoRA A/B，不更新bias或额外保存模块。
    settings = LoraConfig(r=config['lora_r'], lora_alpha=config['lora_alpha'],
                          lora_dropout=0.0, target_modules=targets, bias='none')
    inject_adapter_in_model(settings, policy)
    # trainable：实际可训练参数；name/parameter是规范VLA名称和对应张量。
    trainable = {name: parameter for name, parameter in policy.named_parameters() if parameter.requires_grad}
    if len(trainable) != 60 or any('vlm.model.text_model.layers.' not in name or 'lora_' not in name for name in trainable):
        raise ValueError('Unexpected language adapter scope')
    for parameter in trainable.values():
        parameter.data = parameter.data.float()
    return {'targets': targets, 'names': list(trainable), 'tensors': len(trainable),
            'parameters': sum(parameter.numel() for parameter in trainable.values()), 'dtype': 'float32'}


class SharedLanguageAuxiliary(nn.Module):
    """以同一份VLA下半语言层构建32层文本训练路径。

    Attributes:
        decoder: 标准LlamaForCausalLM；0—15层与VLA共享，16—31层冻结。
        identity_audit: 共享对象身份、总层数和冻结设置的核验记录。
    """

    def __init__(self, policy: nn.Module, vlm_snapshot: Path):
        """装配辅助解码器，不修改VLA的层列表或动作接口。

        Args:
            policy: 已注入共享语言LoRA的SmolVLA，参数位于目标设备。
            vlm_snapshot: 固定revision的完整原始SmolVLM缓存目录。

        Raises:
            ValueError: checkpoint层数、绑权关系或共享身份不符合协议。
        """
        super().__init__()
        from safetensors import safe_open
        from transformers import AutoModelForCausalLM
        # vlm/shared：策略内部多模态模块及实际保留的16层语言模块。
        vlm = policy.model.vlm_with_expert.vlm
        shared = vlm.model.text_model
        if len(shared.layers) != 16:
            raise ValueError('Expected 16 retained VLA language layers')
        # config：独立文本配置；不能改变VLA配置中的层数或绑权关系。
        config = copy.deepcopy(vlm.config.text_config)
        config.num_hidden_layers = 32
        config.tie_word_embeddings = False
        config.use_cache = False
        config._attn_implementation = 'eager'
        # decoder：meta初始化避免先分配完整32层再复制共享权重。
        with torch.device('meta'):
            self.decoder = AutoModelForCausalLM.from_config(config, torch_dtype=torch.bfloat16)
        # parameter：初始化时冻结全部占位参数，替换后共享LoRA仍保留可训练标记。
        for parameter in self.decoder.parameters():
            parameter.requires_grad_(False)
        self.decoder.model.embed_tokens = shared.embed_tokens
        # index：前16层直接引用对象，不复制权重；VLA层列表长度保持16。
        for index in range(16):
            self.decoder.model.layers[index] = shared.layers[index]
        self.decoder.model.norm = shared.norm
        self.decoder.model.rotary_emb = shared.rotary_emb
        self.decoder.lm_head = vlm.lm_head
        # _head_dtype_hook：只转换文本head输入；该head不参与动作路径。
        self._head_dtype_hook = self.decoder.lm_head.register_forward_pre_hook(align_head_dtype)
        # device/dtype：辅助上半层沿用VLA底座的设备和精度。
        device = shared.embed_tokens.weight.device
        dtype = shared.embed_tokens.weight.dtype
        # handle/index/prefix/state/key：只读取原始缓存的上半层，所有参数冻结。
        with safe_open(str(vlm_snapshot / 'model.safetensors'), framework='pt', device='cpu') as handle:
            for index in range(16, 32):
                prefix = f'model.text_model.layers.{index}.'
                state = {key[len(prefix):]: handle.get_tensor(key).to(device=device, dtype=dtype)
                         for key in handle.keys() if key.startswith(prefix)}
                self.decoder.model.layers[index].load_state_dict(state, strict=True, assign=True)
                self.decoder.model.layers[index].requires_grad_(False)
        # name/parameter：确保不存在未实化meta参数，避免第一次forward才报错。
        if any(parameter.is_meta for parameter in self.decoder.parameters()):
            raise ValueError('Unmaterialized auxiliary parameters')
        if self.decoder.lm_head.weight is self.decoder.model.embed_tokens.weight:
            raise ValueError('Unexpected tied language head')
        self.identity_audit = {
            'shared_layers': [index for index in range(16) if self.decoder.model.layers[index] is shared.layers[index]],
            'shared_embedding': self.decoder.model.embed_tokens is shared.embed_tokens,
            'shared_head': self.decoder.lm_head is vlm.lm_head,
            'vla_layers_unchanged': len(shared.layers), 'text_layers': len(self.decoder.model.layers),
            'tail_frozen': all(not parameter.requires_grad for layer in self.decoder.model.layers[16:] for parameter in layer.parameters()),
            'head_untied': self.decoder.lm_head.weight is not shared.embed_tokens.weight,
            'head_weight_dtype': str(self.decoder.lm_head.weight.dtype),
            'shared_embedding_dtype': str(shared.embed_tokens.weight.dtype),
            'head_input_cast_preserves_autograd': True,
        }
        if self.identity_audit['shared_layers'] != list(range(16)):
            raise ValueError('Language layers are not shared')
        self.eval()

    def forward(self, batch: dict) -> torch.Tensor:
        """执行因果语言前向，保留穿过冻结上半层的反向计算图。

        Args:
            batch: input_ids/attention_mask形状(B,L)，labels由外部损失使用。

        Returns:
            Tensor: logits形状(B,L,49280)，不含动作输出。
        """
        return self.decoder(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'],
                            use_cache=False, return_dict=True).logits


def encode_reply(row: dict, tokenizer, max_length: int, member: str = 'chosen') -> dict:
    """使用SmolVLM官方多模态聊天格式编码纯文本，只监督回答至EOS。

    Args:
        row: 已审核偏好记录，含prompt/id及chosen/rejected字符串。
        tokenizer: 固定原始SmolVLM分词器与chat_template。
        max_length: 完整序列上限，超长报错，不截断答案。
        member: chosen或rejected，决定assistant监督答案。

    Returns:
        dict: input_ids/labels、prompt/completion长度及原始样本ID。

    Raises:
        ValueError: prompt身份、公共前缀、EOS或长度不合法。
    """
    if member not in ('chosen', 'rejected') or [message['role'] for message in row['prompt']] != ['system', 'user']:
        raise ValueError('Invalid preference structure')
    if row['prompt'][1]['content'] != row['text']:
        raise ValueError('Prompt does not match original request')
    # messages/message：SmolVLM模板要求content为带type/text的列表。
    messages = [{'role': message['role'], 'content': [{'type': 'text', 'text': message['content']}]}
                for message in row['prompt']]
    # prefix/full：官方assistant提示和含正确结束标记的完整序列。
    prefix = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
    messages.append({'role': 'assistant', 'content': [{'type': 'text', 'text': row[member]}]})
    full = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, return_dict=False)
    if full[:len(prefix)] != prefix or tokenizer.eos_token_id not in full[len(prefix):]:
        raise ValueError('Invalid completion boundary or missing EOS')
    # stop：只保留回答首个真实EOS；模板其后的换行不参与监督。
    stop = full.index(tokenizer.eos_token_id, len(prefix)) + 1
    if tokenizer.decode(full[stop:]).strip():
        raise ValueError('Non-whitespace content after answer EOS')
    full = full[:stop]
    if len(full) > max_length:
        raise ValueError(f'Sequence too long: {len(full)} > {max_length}')
    return {'id': row['id'], 'input_ids': full, 'labels': [-100] * len(prefix) + full[len(prefix):],
            'prompt_tokens': len(prefix), 'completion_tokens': len(full) - len(prefix)}


def adapter_state(policy: nn.Module) -> dict[str, torch.Tensor]:
    """按VLA规范参数名取得适配器CPU副本，不依赖PEFT静默映射。

    Args:
        policy: 已注入固定语言LoRA的策略。

    Returns:
        dict: 仅含可训练LoRA的名称与独立CPU张量。
    """
    # name/parameter：只允许导出LoRA，clone防止后续优化修改快照。
    return {name: parameter.detach().cpu().clone() for name, parameter in policy.named_parameters() if parameter.requires_grad}


def restore_adapter(policy: nn.Module, state: dict) -> None:
    """严格按完整VLA名称恢复全部适配器，拒绝缺失和多余键。

    Args:
        policy: 已注入同配置LoRA的目标策略。
        state: adapter_state或safetensors读取的60张量字典。

    Raises:
        ValueError: 键、尺寸、dtype不符合固定适配器结构。
    """
    # parameters/name/parameter：目标共享参数集合，必须与保存集合完全一致。
    parameters = {name: parameter for name, parameter in policy.named_parameters() if parameter.requires_grad}
    if parameters.keys() != state.keys():
        raise ValueError('Adapter key mismatch')
    with torch.no_grad():
        for name, parameter in parameters.items():
            if parameter.shape != state[name].shape or parameter.dtype != state[name].dtype:
                raise ValueError(f'Adapter tensor mismatch: {name}')
            parameter.copy_(state[name].to(parameter.device))
