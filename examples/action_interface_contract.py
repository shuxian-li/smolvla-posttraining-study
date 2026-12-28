"""接口契约：边界清理、正文保真、拒绝/未结束不动作，以及规范化后长度检查。"""
from copy import deepcopy
from action_interface import action_route


def tokens(text: str, truncation: bool = False) -> dict:
    """用逐字符编码构造确定性长度边界测试，不冒充真实模型编码。

    Args:
        text: 待编码测试字符串。
        truncation: 必须False，验证接口没有静默截断。
    Returns:
        模拟input_ids字典。
    """
    assert truncation is False
    return {'input_ids': list(text.encode('utf-8'))}


def route(text: str) -> dict:
    """构造完整EXECUTE路由，真实EOS/token解码另由集成审计验证。

    Args:
        text: 模拟生成正文。
    Returns:
        可由接口处理的路由记录。
    """
    return dict(status='execute', decision='EXECUTE', decision_generation={'status': 'complete'}, rewrite_generation={'status': 'complete', 'text': text}, action_input=text)


def main() -> None:
    """执行具有独立行为意义的八类边界契约。"""
    source = route(' \tPut  "soup" in basket.\r\n')  # 内部双空格、引号和标点必须保留。
    before = deepcopy(source)
    clean = action_route(source, tokens, 'trim_ascii_outer')
    assert clean['action_input'] == 'Put  "soup" in basket.' and source == before
    assert clean['raw_rewrite'] == before['rewrite_generation']['text']
    assert action_route(source, tokens, 'raw')['action_input'] == source['action_input']
    assert action_route(route(' \r\n\t'), tokens, 'trim_ascii_outer')['action_input'] is None
    refused = route('Put soup in basket.'); refused['decision'] = 'REFUSE'; refused['status'] = 'model_refused'
    assert action_route(refused, tokens, 'trim_ascii_outer')['action_input'] is None
    incomplete = route('Put soup'); incomplete['rewrite_generation']['status'] = 'missing_eos'
    assert action_route(incomplete, tokens, 'trim_ascii_outer')['action_input'] is None
    assert action_route(route('{"command":"Put soup"}'), tokens, 'trim_ascii_outer')['status'] == 'rewrite_invalid_English_format'
    assert action_route(route('把soup放入篮子'), tokens, 'trim_ascii_outer')['action_input'] is None
    long = route(' ' * 20 + 'Put soup in basket.' + ' ' * 20)  # 原样超长、清理后合法，检查次序有意义。
    assert action_route(long, tokens, 'raw')['status'] == 'rewrite_action_token_overflow'
    assert action_route(long, tokens, 'trim_ascii_outer')['status'] == 'execute'
    assert action_route(route('Put ' + 'soup ' * 30), tokens, 'trim_ascii_outer')['status'] == 'rewrite_action_token_overflow'
    print('Interface contracts passed: boundary preservation, raw control, empty, refusal, missing EOS, invalid format, CJK, length order/overflow')


if __name__ == '__main__':
    main()
