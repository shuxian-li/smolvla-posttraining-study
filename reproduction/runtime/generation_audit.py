"""单次生成审计：保留截断输出，不重试，不把模型失败伪装为拒绝。"""
from .smolvla_bridge import BridgeError


def generate_recorded(backend, prompt):
    """记录一次真实生成及原始token，区分输出失败与技术异常。

    Args:
        backend: 已装配SmolVLABridge；本函数只用于单线程审计。
        prompt: 不含参考答案的实际提示。
    Returns:
        dict: 原始回复、token和生成状态。缺EOS时不返回可执行文本。
    Raises:
        BridgeError: 结构、共享或长度等调用错误；不吞掉。
        RuntimeError: 模型／GPU故障；不吞掉也不重试。
    """
    decoder=backend.auxiliary.decoder
    original=decoder.generate
    captured={}

    def observed(*args,**kwargs):
        # 委托原函数一次，完整保留输入及参数，不产生额外前向。
        output=original(*args,**kwargs)
        captured['output']=output.detach().cpu()
        captured['prefix_length']=kwargs['input_ids'].shape[1]
        return output

    decoder.generate=observed
    failure=None
    try:
        text=backend.generate(prompt)
    except BridgeError as exc:
        if '回复缺少真实 EOS' not in str(exc) or 'output' not in captured:
            raise
        text=None
        failure=str(exc)
    finally:
        decoder.generate=original
    tokens=captured['output'][0,captured['prefix_length']:].tolist()
    return dict(status='model_output_incomplete' if failure else 'complete',text=text,
        raw_completion=backend.tokenizer.decode(tokens,skip_special_tokens=False),
        token_ids=tokens,output_error=failure,action_allowed=failure is None,
        note='action_allowed仅代表生成结束完整，仍须严格解析decision/rewrite和实际执行授权')
