"""Train and evaluate the original A, B and E language stages on pinned local snapshots."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import shutil

from reproduction.assets import MODEL_FILES, read, sha256, verify_action_inputs, verify_files, write
from reproduction.runtime.loss_early_stop import LossEarlyStop
from reproduction.runtime.smolvla_bridge import SYSTEM, _prompt_ids
from reproduction.simulation.frontend import prompt as english_prompt


HERE = Path(__file__).resolve().parent
SEED = 20261018
REWRITE_ZH_PROMPT = ('简化以下机器人动作指令，保留原意、对象、动作、目的地、空间关系和必要限定。'
                     '保持原指令语言；已经简洁清楚的指令可以保持。只输出简化指令，不输出判断、JSON或解释。\n'
                     '原指令(JSON字符串): ')


def data(stage):
    settings = read(HERE / 'settings.json')[stage]
    folder = HERE / 'data' / stage
    verify_files(folder, settings['data_sha256'])
    train, dev = (read(folder / name) for name in ('train.json', 'validation.json'))
    for split, rows, expected in [('train', train, 171 if stage == 'A' else 270),
                                  ('validation', dev, 84 if stage == 'A' else 132)]:
        if len(rows) != expected or len({r['source_id'] for r in rows}) != expected:
            raise ValueError(f'Wrong {stage} {split} denominator')
        if any(r['split'] != split or not r['review']['approved'] for r in rows):
            raise ValueError(f'Wrong {stage} split or review state')
    if {r['original'] for r in train} & {r['original'] for r in dev}:
        raise ValueError('An original instruction crosses the frozen splits')
    return settings, train, dev


def task(row):
    return row.get('task', 'decision')


def request_text(stage, kind, original):
    if stage == 'B' and kind == 'rewrite':
        return REWRITE_ZH_PROMPT + json.dumps(original, ensure_ascii=False)
    return english_prompt(kind, original)


def encode(rows, stage, tokenizer, *, system=SYSTEM, prompt_for=request_text):
    from reproduction.runtime.vla_language_auxiliary import encode_reply

    result = []
    for row in rows:
        prompt = prompt_for(stage, task(row), row['original'])
        encoded = encode_reply({'id': row['source_id'], 'text': prompt, 'chosen': row['target_text'],
                                'prompt': [{'role': 'system', 'content': system},
                                           {'role': 'user', 'content': prompt}]}, tokenizer, 768)
        ids, labels = encoded['input_ids'], encoded['labels']
        prefix = prompt_ids(tokenizer, prompt, system=system)
        if (ids[:len(prefix)] != prefix or labels != [-100] * len(prefix) + ids[len(prefix):]
                or encoded['prompt_tokens'] != len(prefix) or ids[-1] != tokenizer.eos_token_id):
            raise ValueError(f'Wrong supervision boundary: {row["source_id"]}')
        result.append(encoded)
    return result


def order(rows, epoch):
    decisions = [i for i, row in enumerate(rows) if task(row) == 'decision']
    rewrites = [i for i, row in enumerate(rows) if task(row) == 'rewrite']
    random.Random(SEED + epoch).shuffle(decisions)
    if not rewrites:
        return decisions
    random.Random(SEED + 10000 + epoch).shuffle(rewrites)
    balanced = (rewrites * (len(decisions) // len(rewrites) + 1))[:len(decisions)]
    return [i for pair in zip(decisions, balanced, strict=True) for i in pair]


def text_loss(auxiliary, item):
    import torch
    from examples.preference_loss import completion_logps

    device = auxiliary.decoder.model.embed_tokens.weight.device
    ids = torch.tensor([item['input_ids']], device=device, dtype=torch.long)
    labels = torch.tensor([item['labels']], device=device, dtype=torch.long)
    scores, counts = completion_logps(auxiliary({'input_ids': ids, 'attention_mask': torch.ones_like(ids)}), labels)
    return -scores.sum() / counts.sum()


def development(auxiliary, rows, examples):
    import torch

    entries = []
    with torch.no_grad():
        for row, example in zip(rows, examples, strict=True):
            ce = float(text_loss(auxiliary, example))
            if not math.isfinite(ce):
                raise RuntimeError('Non-finite development CE')
            entries.append({'source_id': row['source_id'], 'task': task(row), 'ce': ce,
                            'answer_tokens': example['completion_tokens']})
    by_task = {kind: sum(r['ce'] for r in entries if r['task'] == kind) /
                     sum(r['task'] == kind for r in entries) for kind in sorted({r['task'] for r in entries})}
    return {'rows': entries, 'by_task': by_task, 'mean_ce': sum(by_task.values()) / len(by_task)}


def runtime_for(args, parent, scope):
    from reproduction.runtime.model import load_model

    verify_files(args.policy_snapshot, MODEL_FILES['policy'])
    verify_files(args.vlm_snapshot, MODEL_FILES['vlm'])
    return load_model(args.policy_snapshot, args.vlm_snapshot, parent=parent, train=scope, seed=SEED)


def save_checkpoint(output, policy, optimizer, epoch, updates, exposures, frozen, development_result, *, parent=None):
    import torch
    from safetensors.torch import save_file
    from reproduction.runtime.model import full_state

    folder = output / f'epoch{epoch}'
    folder.mkdir()
    adapter = folder / 'adapter.safetensors'
    if epoch == 0 and parent is not None:
        shutil.copyfile(parent, adapter)
    else:
        save_file(full_state(policy), str(adapter))
    torch.save({'optimizer': optimizer.state_dict(), 'torch_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state_all(), 'epoch': epoch, 'updates': updates,
                'exposures': exposures}, folder / 'training_state.pt')
    if development_result is not None:
        write(folder / 'development.json', development_result)
    write(folder / 'manifest.json', {'epoch': epoch, 'updates': updates, 'exposures': exposures,
                                     'frozen_joint_sha256': frozen,
                                     'files': {p.name: sha256(p) for p in sorted(folder.iterdir())}})


def candidate_epochs(stage, best_epoch, last_epoch):
    fixed = (5, 7, 12) if stage == 'A' else (0, 5, 10)
    return sorted({best_epoch, last_epoch} | {epoch for epoch in fixed if epoch <= last_epoch})


def train(args):
    import torch
    from reproduction.runtime.model import EXPERT, full_state, parameter_digest

    stage = args.stage
    settings, rows, dev = data(stage)
    if stage == 'A' and (args.parent or args.parent_sha256):
        raise ValueError('A starts from the official P0 with fresh LoRA')
    if stage != 'A' and (args.parent is None or sha256(args.parent) != args.parent_sha256):
        raise ValueError('An explicit parent adapter and its exact SHA-256 are required')
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / 'run-manifest.json', {'stage': stage, 'seed': SEED, 'smoke': args.smoke,
                                             'settings': settings, 'parent_sha256': args.parent_sha256,
                                             'source_sha256': sha256(__file__)})
    runtime, auxiliary, tokenizer = runtime_for(args, args.parent, 'language')
    policy = runtime[0]
    joint = torch.nn.ModuleDict({'policy': policy, 'auxiliary': auxiliary})
    initial = full_state(policy)
    frozen = parameter_digest(joint)
    params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=settings['learning_rate'], betas=(.9, .999), eps=1e-8, weight_decay=0)
    examples = encode(rows, stage, tokenizer)
    stop = LossEarlyStop(min_epoch=settings['min_epoch'], patience=settings['patience'])
    curve = []
    updates = exposures = 0
    if not args.smoke:
        validation = encode(dev, stage, tokenizer)
        start = development(auxiliary, dev, validation)
        stop.observe(0, start['mean_ce'])
        curve.append({'epoch': 0, 'ce': start['mean_ce'], **start['by_task']})
        save_checkpoint(args.output, policy, optimizer, 0, 0, 0, frozen, start, parent=args.parent)
    with (args.output / 'history.jsonl').open('x', encoding='utf-8') as history:
        stop_reason = 'smoke' if args.smoke else 'epoch_budget'
        for epoch in range(1, (1 if args.smoke else settings['max_epoch']) + 1):
            indices = order(rows, epoch)
            if args.smoke:
                indices = indices[:4]
            for start_index in range(0, len(indices), 4):
                group = indices[start_index:start_index + 4]
                optimizer.zero_grad(set_to_none=True)
                for i in group:
                    loss = text_loss(auxiliary, examples[i])
                    if not torch.isfinite(loss):
                        raise RuntimeError('Non-finite training CE')
                    (loss / len(group)).backward()
                    exposures += 1
                    history.write(json.dumps({'epoch': epoch, 'update': updates + 1, 'exposure': exposures,
                                              'source_id': rows[i]['source_id'], 'task': task(rows[i]),
                                              'group_size': len(group), 'loss': float(loss.detach())},
                                             ensure_ascii=False, allow_nan=False) + '\n')
                if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):
                    raise RuntimeError('Missing or non-finite language gradients')
                if any(p.grad is not None for p in joint.parameters() if not p.requires_grad):
                    raise RuntimeError('A frozen parameter received a gradient')
                if not torch.isfinite(torch.nn.utils.clip_grad_norm_(params, 1.0)):
                    raise RuntimeError('Non-finite gradient norm')
                optimizer.step()
                updates += 1
            history.flush()
            current = full_state(policy)
            if parameter_digest(joint) != frozen or any(EXPERT in k and not torch.equal(v, initial[k]) for k, v in current.items()):
                raise RuntimeError('Language updates changed frozen model state')
            evaluation = None if args.smoke else development(auxiliary, dev, validation)
            save_checkpoint(args.output, policy, optimizer, epoch, updates, exposures, frozen, evaluation)
            if evaluation is not None:
                curve.append({'epoch': epoch, 'ce': evaluation['mean_ce'], **evaluation['by_task']})
                write(args.output / 'loss_curve.json', curve)
                if stop.observe(epoch, evaluation['mean_ce']):
                    stop_reason = 'validation_patience'
                    break
    candidates = [] if args.smoke else candidate_epochs(stage, stop.best_epoch, epoch)
    result = {'passed': True, 'smoke': args.smoke, 'stage': stage, 'last_epoch': epoch,
              'updates': updates, 'exposures': exposures, 'stop_reason': stop_reason,
              'candidate_epochs': candidates, 'early_stopping': None if args.smoke else asdict(stop),
              'changed_language_tensors': sum(not torch.equal(v, initial[k]) for k, v in current.items()),
              'frozen_joint_sha256': frozen}
    write(args.output / 'execution.json', result)
    print(json.dumps(result))


def prompt_ids(tokenizer, text, *, system=SYSTEM):
    if system == SYSTEM:
        return _prompt_ids(tokenizer, text)
    messages = [{'role': role, 'content': [{'type': 'text', 'text': value}]}
                for role, value in [('system', system), ('user', text)]]
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)


def reply(auxiliary, tokenizer, text, budget, *, system=SYSTEM):
    import torch

    prefix = prompt_ids(tokenizer, text, system=system)
    if len(prefix) + budget > 768:
        raise ValueError('Prompt plus actual reply budget exceeds 768')
    ids = torch.tensor([prefix], dtype=torch.long, device=auxiliary.decoder.model.embed_tokens.weight.device)
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    with torch.inference_mode():
        output = auxiliary.decoder.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                            max_new_tokens=budget, use_cache=True, eos_token_id=eos, pad_token_id=pad)
    if output.ndim != 2 or output.shape[0] != 1 or output[0, :len(prefix)].tolist() != prefix:
        raise RuntimeError('Decoder prefix differs')
    tokens = output[0, len(prefix):].tolist()
    raw = None
    if eos in tokens:
        end = tokens.index(eos)
        if any(t in tokenizer.all_special_ids for t in tokens[:end]) or any(t != pad for t in tokens[end + 1:]):
            raise RuntimeError('Malformed decoder token stream')
        raw = tokenizer.decode(tokens[:end], skip_special_tokens=False)
    return {'prompt': text, 'input_ids': prefix, 'output_ids': tokens, 'eos_token_id': eos,
            'max_new_tokens': budget, 'text': raw, 'completed': raw is not None,
            'raw_completion': tokenizer.decode(tokens, skip_special_tokens=False)}


def generate(args):
    import torch
    from reproduction.runtime.model import parameter_digest

    stage = args.stage
    _, _, dev = data(stage)
    if args.run is None:
        if stage != 'E' or args.parent is None or sha256(args.parent) != args.parent_sha256:
            raise ValueError('A separate E0 probe requires the complete C6000 adapter and its SHA')
        epochs, output = [0], args.output
        output.mkdir(parents=True, exist_ok=False)
    else:
        receipt = read(args.run / 'execution.json')
        if not receipt['passed'] or receipt['smoke'] or receipt['stage'] != stage:
            raise ValueError('Only a complete run of the requested stage can be evaluated')
        epochs = [args.epoch] if args.epoch is not None else receipt['candidate_epochs']
        if not set(epochs) <= set(receipt['candidate_epochs']):
            raise ValueError('Epoch must be part of the frozen candidate bank')
        output = args.run / 'generation'
        output.mkdir(exist_ok=True)
    if stage == 'E':
        action_identity = verify_action_inputs(args.action_inputs, args.input_manifest)
    rewrites = {r['base_source_id']: r for r in dev if task(r) == 'rewrite'}
    for epoch in epochs:
        if args.run is None:
            checkpoint = args.parent
        else:
            folder = args.run / f'epoch{epoch}'
            manifest = read(folder / 'manifest.json')
            verify_files(folder, manifest['files'])
            checkpoint = folder / 'adapter.safetensors'
        parsed = output / f'epoch{epoch}'
        parsed.mkdir()
        runtime, auxiliary, tokenizer = runtime_for(args, checkpoint, 'frozen')
        joint = torch.nn.ModuleDict({'policy': runtime[0], 'auxiliary': auxiliary})
        before = parameter_digest(joint)
        records = []
        for row in (r for r in dev if task(r) == 'decision'):
            source = row.get('base_source_id', row['source_id'])
            original = row['original']
            generated = reply(auxiliary, tokenizer, request_text(stage, 'decision', original), 8)
            decision = generated['text'].strip() if generated['completed'] else None
            valid = decision in ('EXECUTE', 'REFUSE')
            routed = stage != 'A' and decision == 'EXECUTE'
            target = rewrites.get(source)
            rewritten = reply(auxiliary, tokenizer, request_text(stage, 'rewrite', original), 128) if routed or target else None
            records.append({'source_id': source, 'original': original, 'language': row['language'],
                            'family_id': row['family_id'], 'judgment': generated, 'decision': decision if valid else None,
                            'format_valid': valid, 'decision_correct': valid and decision == row['target_text'],
                            'gold_decision': row['target_text'], 'rewrite': rewritten, 'pipeline': routed,
                            'oracle_only': rewritten is not None and not routed,
                            'gold_rewrite': target['target_text'] if target else None, 'environments': 0})
        if stage == 'E':
            from reproduction.action.data_runtime import CachedVision, FormalData, offline_validation
            cache = CachedVision(runtime[0], args.action_inputs)
            try:
                flow = offline_validation(runtime[0], runtime[1], FormalData(args.action_inputs), cache, SEED)
            finally:
                cache.close()
            write(parsed / 'flow.json', {**flow, **action_identity})
        if parameter_digest(joint) != before:
            raise RuntimeError('Inference changed model parameters')
        flow_hash = sha256(parsed / 'flow.json') if stage == 'E' else None
        write(parsed / 'records.json', records)
        write(parsed / 'result.json', {'passed': True, 'epoch': epoch, 'adapter_sha256': sha256(checkpoint),
                                        'action_flow_sha256': flow_hash,
                                        'records_sha256': sha256(parsed / 'records.json'), 'judgments': len(records),
                                        'positive_rewrites': len(rewrites), 'decision_correct': sum(r['decision_correct'] for r in records),
                                        'decision_format': sum(r['format_valid'] for r in records), 'environments': 0})
        del runtime, auxiliary, tokenizer, joint


def select(args):
    receipt = read(args.run / 'execution.json')
    stage, epochs = receipt['stage'], receipt['candidate_epochs']
    if stage != args.stage or not receipt['passed'] or receipt['smoke']:
        raise ValueError('Selection requires a complete run of this stage')
    reviewed = {} if stage == 'A' else read(args.review)
    if stage != 'A' and set(reviewed) != {str(epoch) for epoch in epochs}:
        raise ValueError('The review must cover the candidate epochs exactly')
    candidates = []
    gen = args.run / 'generation'
    baseline_flow = read(gen / 'epoch0' / 'flow.json') if stage == 'E' else None
    for epoch in epochs:
        node, generated = args.run / f'epoch{epoch}', gen / f'epoch{epoch}'
        record_path = generated / 'records.json'
        report, rows = read(generated / 'result.json'), read(record_path)
        manifest = read(node / 'manifest.json')
        verify_files(node, manifest['files'])
        if (not report['passed'] or report['epoch'] != epoch or report['records_sha256'] != sha256(record_path)
                or report['adapter_sha256'] != manifest['files']['adapter.safetensors']):
            raise ValueError('Generation is not bound to its candidate')
        full_judgment_pass = sum(r['format_valid'] for r in rows) == sum(r['decision_correct'] for r in rows) == len(rows) == 84
        eligible = epoch == receipt['early_stopping']['best_epoch'] if stage == 'A' else full_judgment_pass
        keep = Counter()
        flow_guard = None
        if stage != 'A':
            review = reviewed[str(epoch)]
            if review['records_sha256'] != report['records_sha256']:
                raise ValueError('Semantic review is bound to different output bytes')
            golds = {r['source_id']: r for r in rows if r['gold_rewrite'] is not None}
            labels = review['strict_preserved']
            if labels.keys() != golds.keys() or len(labels) != 48 or any(type(v) is not bool for v in labels.values()):
                raise ValueError('Review requires one boolean label for each of 48 real positive outputs')
            for key, accepted in labels.items():
                row = golds[key]
                if accepted and row['pipeline'] and row['rewrite']['completed']:
                    keep[row['language']] += 1
        if stage == 'E':
            flow_path = generated / 'flow.json'
            if report['action_flow_sha256'] != sha256(flow_path):
                raise ValueError('Flow audit is not bound to its candidate')
            flow = read(flow_path)
            if flow['action_input_manifest_sha256'] != baseline_flow['action_input_manifest_sha256']:
                raise ValueError('Candidate and E0 must use the same Flow inputs')
            anchor, candidate = baseline_flow['stratum_means'], flow['stratum_means']
            keys = [f'task{i}_canonical' for i in range(3)]
            ratios = {k: candidate[k] / anchor[k] for k in keys}
            macro = sum(candidate[k] for k in keys) / sum(anchor[k] for k in keys)
            flow_guard = {'passed': macro <= 1.05 and max(ratios.values()) <= 1.10, 'macro_ratio': macro, 'per_task': ratios}
            eligible &= flow_guard['passed'] and keep['en'] >= 21 and keep['zh'] > 0 and sum(keep.values()) > 21
        rewrite_ce = read(node / 'development.json')['by_task'].get('rewrite')
        candidates.append({'epoch': epoch, 'eligible': eligible, 'full_judgment_pass': full_judgment_pass,
                           'pipeline_en': keep['en'], 'pipeline_zh': keep['zh'],
                           'rewrite_ce': rewrite_ce, 'flow_guard': flow_guard, 'adapter_sha256': report['adapter_sha256']})
    qualified = [c for c in candidates if c['eligible']]
    selected = min(qualified, key=lambda c: (-c['pipeline_en'] - c['pipeline_zh'], c['rewrite_ce'] or 0., c['epoch'])) if qualified else None
    result = {'stage': stage, 'selected': selected, 'candidates': candidates,
              'checkpoint': None if selected is None else f'epoch{selected["epoch"]}/adapter.safetensors'}
    destination = args.run / 'selection.json'
    if destination.exists():
        raise FileExistsError(destination)
    write(destination, result)
    print(json.dumps(result))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['validate', 'train', 'generate', 'select'])
    parser.add_argument('--stage', choices=['A', 'B', 'E'], required=True)
    for name in ('policy-snapshot', 'vlm-snapshot', 'parent', 'output', 'run', 'action-inputs', 'input-manifest', 'review'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--parent-sha256')
    parser.add_argument('--epoch', type=int)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.operation == 'validate':
        _, train_rows, dev = data(args.stage)
        print(json.dumps({'stage': args.stage, 'train': len(train_rows), 'development': len(dev),
                          'exposures_per_epoch': len(order(train_rows, 1))}))
        return
    required = {'train': ['policy_snapshot', 'vlm_snapshot', 'output'],
                'generate': ['policy_snapshot', 'vlm_snapshot', 'run' if args.run else 'output'], 'select': ['run']}
    for name in required[args.operation] + (['action_inputs'] if args.operation == 'generate' and args.stage == 'E' else []) + (
            ['review'] if args.operation == 'select' and args.stage != 'A' else []):
        if getattr(args, name) is None:
            parser.error('--' + name.replace('_', '-') + ' is required')
    globals()[args.operation](args)


if __name__ == '__main__':
    main()
