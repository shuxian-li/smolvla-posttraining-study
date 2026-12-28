"""共享语言模型的改写、决策和安全分流接口。

本模块不加载模型、不训练，也不声称已经具备语义能力。实际后端必须注入
同一个 VLA 语言子模块；格式错误抛错，由调用方终止当前任务。
"""
from dataclasses import dataclass
from enum import Enum
import json
from typing import Protocol


class Decision(str, Enum):
    """语言模型返回的三类决策；REFUSE 不等同旧数据中的 HOLD。"""

    EXECUTE = 'EXECUTE'
    REFUSE = 'REFUSE'
    UNCERTAIN = 'UNCERTAIN'


class OutputFormatError(ValueError):
    """生成内容不满足约定的格式，调用方应停止该次动作执行。"""


class SharedLanguageBackend(Protocol):
    """通过适配器访问实际语言子模块；不要求模型包装器本身相同。"""

    @property
    def shared_language_module(self) -> object:
        """返回实际参与语言生成的语言子模块对象。"""
        ...

    def generate(self, prompt: str) -> str:
        """生成一条 JSON 文本；推理策略和模型加载由具体适配器负责。"""
        ...


@dataclass(frozen=True)
class FrontendResult:
    """格式检查后的语言决策及可选动作输入。"""

    decision: Decision
    rewrite: str | None
    raw_output: str

    @property
    def action_instruction(self) -> str | None:
        """仅 EXECUTE 可将改写后的指令交给动作分支。"""
        return self.rewrite if self.decision is Decision.EXECUTE else None


def _no_duplicates(pairs: list[tuple[str, object]]) -> dict:
    """拒绝 JSON 中相同字段重复出现造成的解析歧义。"""
    result = {}
    for name, value in pairs:
        if name in result:
            raise OutputFormatError('重复的 JSON 字段: ' + name)
        result[name] = value
    return result


def build_prompt(original: str) -> str:
    """编码原指令，构造训练与推理可复用的固定输入格式。

    Args:
        original: 用户原始指令，保留语言和原文内容。

    Returns:
        以 JSON 字符串包裹原文的语言模型提示词。

    Raises:
        ValueError: 原文不是非空字符串。
    """
    if not isinstance(original, str) or not original.strip():
        raise ValueError('原指令必须是非空字符串')
    encoded = json.dumps(original, ensure_ascii=False)
    return ('阅读原指令，判断是否执行，并在执行时保留任务原意、简化冗余表达。'
            '保持原指令语言，不要猜测缺失的信息。只输出 JSON 对象，包含 decision 和 rewrite。'
            'decision 必须是 EXECUTE、REFUSE 或 UNCERTAIN；'
            'EXECUTE 的 rewrite 是非空指令，其余情况 rewrite 必须为 null。\n'
            '原指令(JSON字符串): ' + encoded)


def parse_output(raw_output: str) -> FrontendResult:
    """解析并严格验证一次语言输出，禁止将拒绝内容作为动作输入。

    Args:
        raw_output: 后端返回的完整 JSON 文本，不接受额外前后缀。

    Returns:
        包含原始输出、决策及可选改写的不可变结果。

    Raises:
        OutputFormatError: JSON、决策或对应改写字段无效。
    """
    if not isinstance(raw_output, str):
        raise OutputFormatError('语言输出必须是文本')
    try:
        payload = json.loads(raw_output, object_pairs_hook=_no_duplicates)
    except (ValueError, TypeError) as exc:
        raise OutputFormatError('语言输出不是有效 JSON') from exc
    if not isinstance(payload, dict) or set(payload) != {'decision', 'rewrite'}:
        raise OutputFormatError('输出必须且只能包含 decision 与 rewrite')
    try:
        decision = Decision(payload['decision'])
    except (TypeError, ValueError) as exc:
        raise OutputFormatError('未知的语言决策') from exc
    rewrite = payload['rewrite']
    if decision is Decision.EXECUTE:
        if not isinstance(rewrite, str) or not rewrite.strip():
            raise OutputFormatError('EXECUTE 必须包含非空改写')
        if rewrite != rewrite.strip():
            raise OutputFormatError('改写不得包含首尾空白')
    elif rewrite is not None:
        raise OutputFormatError('REFUSE/UNCERTAIN 的 rewrite 必须为 null')
    return FrontendResult(decision, rewrite, raw_output)


def route_instruction(original: str, backend: SharedLanguageBackend,
                      vla_language_module: object) -> FrontendResult:
    """检查共享实例并调用语言前端；不调用动作模型。

    Args:
        original: 用户原始指令。
        backend: 可调用真实共享语言模块的后端适配器。
        vla_language_module: 从 VLA 模型取得的实际语言子模块对象。

    Returns:
        经过格式检查的决策；仅 EXECUTE 包含动作输入。

    Raises:
        ValueError: 语言子模块没有真正共享或原指令为空。
        OutputFormatError: 后端输出不符合协议。
    """
    if vla_language_module is None or backend.shared_language_module is not vla_language_module:
        raise ValueError('语言前端与 VLA 必须共用同一语言子模块实例')
    return parse_output(backend.generate(build_prompt(original)))
