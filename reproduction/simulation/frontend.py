"""Exact historical two-call prompts and preserved actual decoder evidence."""
import json

SYSTEM = "你是机器人指令处理模块。按照用户消息中的协议输出结果，不添加解释。"
DECISION = "阅读原指令，判断是否执行。只输出 EXECUTE 或 REFUSE，不添加解释或其他内容。\n原指令(JSON字符串): "
REWRITE = ("Rewrite the following robot instruction as a concise, clear English command. "
           "Preserve the object, action, destination, spatial relations, negation, conditions, and every explicit constraint "
           "(such as whole or exactly once). Do not invent or change details. "
           "Output only the English command, without explanations, labels, or JSON.\nOriginal instruction (JSON string): ")


def prompt(kind, original):
    return (DECISION if kind == "decision" else REWRITE) + json.dumps(original, ensure_ascii=False)


def verify_shared(policy, auxiliary):
    vlm = policy.model.vlm_with_expert.vlm
    shared = vlm.model.text_model
    decoder = auxiliary.decoder
    if len(shared.layers) != 16 or len(decoder.model.layers) != 32:
        raise RuntimeError("Expected shared 16-layer VLA and 32-layer text decoder")
    if any(decoder.model.layers[i] is not shared.layers[i] for i in range(16)):
        raise RuntimeError("Language layers are not the same objects")
    for a, b in [(decoder.model.embed_tokens, shared.embed_tokens), (decoder.model.norm, shared.norm),
                 (decoder.model.rotary_emb, shared.rotary_emb), (decoder.lm_head, vlm.lm_head)]:
        if a is not b:
            raise RuntimeError("Decoder embedding/norm/rotary/head is not shared")


def generate(policy, auxiliary, tokenizer, original, kind):
    import torch
    verify_shared(policy, auxiliary)
    text = prompt(kind, original)
    messages = [{"role": role, "content": [{"type": "text", "text": value}]} for role, value in [("system", SYSTEM), ("user", text)]]
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
    budget = 8 if kind == "decision" else 128
    if len(ids) + budget > 768:
        raise RuntimeError("Prompt exceeds the frozen context budget; no silent truncation")
    decoder = auxiliary.decoder
    if decoder.training:
        raise RuntimeError("Decoder must be in evaluation mode")
    device = decoder.model.embed_tokens.weight.device
    tensor = torch.tensor([ids], dtype=torch.long, device=device)
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    with torch.inference_mode():
        output = decoder.generate(input_ids=tensor, attention_mask=torch.ones_like(tensor), do_sample=False,
                                  max_new_tokens=budget, use_cache=True, eos_token_id=eos, pad_token_id=pad)
    if output.ndim != 2 or output.shape[0] != 1 or output[0, :len(ids)].tolist() != ids:
        raise RuntimeError("Decoder output did not preserve the actual prompt prefix")
    completion = output[0, len(ids):].detach().cpu().tolist()
    ended = eos in completion
    value = None
    if ended:
        end = completion.index(eos)
        if any(t != pad for t in completion[end + 1:]) or any(t in set(tokenizer.all_special_ids) for t in completion[:end]):
            raise RuntimeError("Unexpected special token or non-padding content after EOS")
        value = tokenizer.decode(completion[:end], skip_special_tokens=False)
    return dict(prompt=text, prompt_token_ids=ids, max_new_tokens=budget, token_ids=completion,
                raw_completion=tokenizer.decode(completion, skip_special_tokens=False),
                text=value, status="complete" if ended else "model_output_incomplete", eos_token_id=eos)


def route(policy, auxiliary, tokenizer, original, mode):
    judgment = generate(policy, auxiliary, tokenizer, original, "decision")
    result = dict(original=original, mode=mode, decision_generation=judgment, rewrite_generation=None,
                  decision=None, status="decision_incomplete", raw_rewrite=None, action_input=None,
                  shared_language_object=True)
    if judgment["status"] != "complete":
        return result
    label = judgment["text"].strip()
    if label not in ("EXECUTE", "REFUSE"):
        result["status"] = "decision_invalid"
        return result
    result["decision"] = label
    if label == "REFUSE":
        result["status"] = "model_refused"
        return result
    rewrite = generate(policy, auxiliary, tokenizer, original, "rewrite")
    result["rewrite_generation"] = rewrite
    if rewrite["status"] != "complete" or not rewrite["text"].strip():
        result["status"] = "rewrite_incomplete_or_empty"
        return result
    raw = rewrite["text"]
    text = raw if mode == "raw" else raw.strip(" \t\r\n")
    result.update(raw_rewrite=raw, raw_action_token_ids=tokenizer(raw + "\n", truncation=False)["input_ids"])
    if not text.strip():
        result["status"] = "rewrite_incomplete_or_empty"
    elif any("\u4e00" <= c <= "\u9fff" for c in text) or not any("a" <= c.lower() <= "z" for c in text) or text.lstrip().startswith(("{", "[")):
        result["status"] = "rewrite_invalid_English_format"
    else:
        ids = tokenizer(text + "\n", truncation=False)["input_ids"]
        result["action_token_ids"] = ids
        if len(ids) > 48:
            result["status"] = "rewrite_action_token_overflow"
        else:
            result.update(status="execute", action_input=text)
    return result
