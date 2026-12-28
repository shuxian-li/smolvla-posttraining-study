"""将已结束的聊天回答转为动作指令，保留原始文本及最小规范化证据。"""
from copy import deepcopy

ASCII_OUTER_WHITESPACE = ' \t\r\n'  # 只处理接口边界空白，不删除引号、标点或内部空白。


def action_route(original_route: dict, tokenizer, mode: str, limit: int = 48) -> dict:
    """在真实前端完成后规范化动作输入，不更改原生成证据。

    Args:
        original_route: 原判断/改写路由，包含实际输出tokens、EOS和未清理文本。
        tokenizer: 原动作分词器；其调用返回未截断input_ids。
        mode: raw原样对照或trim_ascii_outer规范化分支。
        limit: 动作输入最大token数，含模型自身特殊token及末尾换行。
    Returns:
        包含原路由、原文本、处理规则、动作文本和token身份的独立记录。
    Raises:
        ValueError: 模式不是明确允许的两种接口行为。
    """
    if mode not in ('raw', 'trim_ascii_outer'):
        raise ValueError(mode)
    result = dict(original_route=deepcopy(original_route), mode=mode,
                  normalization='none' if mode == 'raw' else 'trim_outer_ascii_whitespace',
                  raw_rewrite=None, action_input=None, status=original_route['status'], changed=False)
    if original_route['decision_generation']['status'] != 'complete' or original_route['decision'] != 'EXECUTE':
        return result
    generation = original_route['rewrite_generation']  # 已由真实生成器判断EOS和错误，不接收gold替代。
    if generation is None or generation['status'] != 'complete':
        result['status'] = 'rewrite_incomplete_or_empty'
        return result
    raw = generation['text']  # 聊天正文原字节/字符，包括正常模板分隔空白。
    result['raw_rewrite'] = raw
    if not isinstance(raw, str):
        result['status'] = 'rewrite_incomplete_or_empty'
        return result
    text = raw if mode == 'raw' else raw.strip(ASCII_OUTER_WHITESPACE)  # 不改模型、模板和指令含义。
    result['changed'] = text != raw
    if not text.strip():
        result['status'] = 'rewrite_incomplete_or_empty'
    elif any('\u4e00' <= char <= '\u9fff' for char in text) or not any('a' <= char.lower() <= 'z' for char in text) or text.lstrip().startswith(('{', '[')):
        result['status'] = 'rewrite_invalid_English_format'
    else:
        raw_ids = tokenizer(raw + '\n', truncation=False)['input_ids']  # 保留未处理编码供比较，绝不截断。
        ids = tokenizer(text + '\n', truncation=False)['input_ids']  # 本接口先清理，再检查动作上限。
        result.update(raw_action_token_ids=raw_ids, action_token_ids=ids)
        if len(ids) > limit:
            result['status'] = 'rewrite_action_token_overflow'
        else:
            result.update(status='execute', action_input=text)
    return result
