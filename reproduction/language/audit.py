"""Audit A/B/E training artifacts on CPU without constructing the model or simulator."""

from argparse import ArgumentParser
from dataclasses import asdict
from itertools import cycle
import json
import math
from pathlib import Path
import random

from reproduction.assets import MODEL_FILES, read, sha256, verify_files
from reproduction.runtime.loss_early_stop import LossEarlyStop
from reproduction.runtime.model import EXPERT, LANGUAGE
from .run import SEED, candidate_epochs, data, prompt_ids, request_text, task


def require(ok, message):
    if not ok:
        raise ValueError(message)


def expected_schedule(rows, epoch, smoke):
    judgments = [row for row in rows if task(row) == 'decision']
    rewrites = [row for row in rows if task(row) == 'rewrite']
    random.Random(SEED + epoch).shuffle(judgments)
    random.Random(SEED + 10000 + epoch).shuffle(rewrites)
    sequence = ([row for pair in zip(judgments, cycle(rewrites)) for row in pair]
                if rewrites else judgments)
    return sequence[:4] if smoke else sequence


def audit_history(run, rows, last, smoke):
    totals = [(0, 0)]
    updates = exposures = 0
    with (run / 'history.jsonl').open(encoding='utf-8') as stream:
        for epoch in range(1, last + 1):
            schedule = expected_schedule(rows, epoch, smoke)
            for offset in range(0, len(schedule), 4):
                group = schedule[offset:offset + 4]
                updates += 1
                for gold in group:
                    stored = json.loads(next(stream, '{}'))
                    exposures += 1
                    expected = {'epoch': epoch, 'update': updates, 'exposure': exposures,
                                'source_id': gold['source_id'], 'task': task(gold), 'group_size': len(group)}
                    require(all(stored.get(k) == v for k, v in expected.items())
                            and math.isfinite(stored.get('loss', math.nan)), f'Schedule mismatch at exposure {exposures}')
            totals.append((updates, exposures))
        require(next(stream, None) is None, 'Extra training history records')
    return totals


def audit_optimizer(path, epoch, totals, settings):
    import torch

    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    updates, exposures = totals
    require((checkpoint['epoch'], checkpoint['updates'], checkpoint['exposures']) == (epoch, updates, exposures),
            f'Optimizer counters differ at epoch {epoch}')
    groups = checkpoint['optimizer']['param_groups']
    require(len(groups) == 1, 'Expected one optimizer group')
    group = groups[0]
    require((group['lr'], tuple(group['betas']), group['eps'], group['weight_decay'])
            == (settings['learning_rate'], (.9, .999), 1e-8, 0), 'Optimizer settings differ')
    params = set(group['params'])
    states = checkpoint['optimizer']['state']
    require(len(group['params']) == len(params) == 62 and set(states) == (params if updates else set()),
            f'Expected all 62 optimized parameters at epoch {epoch}')
    require(all(float(state['step']) == updates for state in states.values()), 'Optimizer steps differ')
    rng = [checkpoint['torch_rng'], *checkpoint['cuda_rng']]
    require(len(rng) > 1 and all(value.dtype == torch.uint8 and value.ndim == 1 and value.numel()
                                 for value in rng), 'Missing CPU or CUDA RNG state')


def audit_development(folder, dev):
    evaluation = read(folder / 'development.json')
    rows = evaluation['rows']
    require(len(rows) == len(dev), 'Wrong development denominator')
    for raw, gold in zip(rows, dev, strict=True):
        require((raw['source_id'], raw['task']) == (gold['source_id'], task(gold))
                and math.isfinite(raw['ce']) and raw['answer_tokens'] >= 1, 'Invalid development CE row')
    measures = {kind: [row['ce'] for row in rows if row['task'] == kind] for kind in sorted({r['task'] for r in rows})}
    means = {kind: sum(values) / len(values) for kind, values in measures.items()}
    mean = sum(means.values()) / len(means)
    require(evaluation['by_task'] == means and evaluation['mean_ce'] == mean, 'Development means differ')
    return means, mean


def audit(run, parent):
    import torch
    from safetensors.torch import load_file

    setup, result = (read(run / name) for name in ('run-manifest.json', 'execution.json'))
    stage, smoke = setup['stage'], setup['smoke']
    settings, rows, dev = data(stage)
    last = result['last_epoch']
    require(result['passed'] is True and (result['stage'], result['smoke']) == (stage, smoke)
            and setup['seed'] == SEED and setup['settings'] == settings and 1 <= last <= settings['max_epoch']
            and (not smoke or last == 1), 'Run setup or completion differs from the protocol')
    if stage == 'A':
        require(parent is None and setup['parent_sha256'] is None, 'A must start from fresh P0')
    else:
        require(parent is not None and sha256(parent) == setup['parent_sha256'], 'Wrong parent adapter')
    totals = audit_history(run, rows, last, smoke)
    require(totals[-1] == (result['updates'], result['exposures']), 'Execution totals differ')

    initial = load_file(str(parent), device='cpu') if parent else None
    stop = LossEarlyStop(min_epoch=settings['min_epoch'], patience=settings['patience'])
    curve = []
    changed = None
    should_stop = False
    for epoch in range(1 if smoke else 0, last + 1):
        folder = run / f'epoch{epoch}'
        checkpoint = read(folder / 'manifest.json')
        expected_files = {'adapter.safetensors', 'training_state.pt'} | (set() if smoke else {'development.json'})
        require(set(checkpoint['files']) == expected_files, f'Missing checkpoint artifact at epoch {epoch}')
        verify_files(folder, checkpoint['files'])
        require((checkpoint['epoch'], checkpoint['updates'], checkpoint['exposures']) == (epoch, *totals[epoch])
                and checkpoint['frozen_joint_sha256'] == result['frozen_joint_sha256'],
                f'Checkpoint counters or recorded frozen digest differ at epoch {epoch}')
        current = load_file(str(folder / 'adapter.safetensors'), device='cpu')
        experts = {key for key in current if EXPERT in key}
        language = {key for key in current if LANGUAGE in key}
        require(len(current) == 126 and len(experts) == 64 and len(language) == 62
                and experts.isdisjoint(language) and all(v.dtype == torch.float32 for v in current.values()),
                f'Unexpected adapter layout at epoch {epoch}')
        if initial is None and epoch == 0:
            require(all(torch.count_nonzero(v).item() == 0 for k, v in current.items() if 'lora_B' in k),
                    'P0 LoRA matrices B must initialize at zero')
            initial = current
        if initial is not None:
            require(current.keys() == initial.keys()
                    and all(current[k].shape == v.shape for k, v in initial.items())
                    and all(torch.equal(current[k], initial[k]) for k in (current if epoch == 0 else experts)),
                    f'Parent adapter or frozen expert tensors differ at epoch {epoch}')
            changed = sum(not torch.equal(current[k], initial[k]) for k in language)
        audit_optimizer(folder / 'training_state.pt', epoch, totals[epoch], settings)
        if not smoke:
            means, mean = audit_development(folder, dev)
            require(not should_stop, 'Training continued after the declared stopping condition')
            should_stop = stop.observe(epoch, mean)
            curve.append({'epoch': epoch, 'ce': mean, **means})

    if smoke:
        require(result['candidate_epochs'] == [] and result['early_stopping'] is None
                and result['stop_reason'] == 'smoke', 'One-update smoke mislabeled as a full run')
    else:
        require((should_stop or last == settings['max_epoch'])
                and result['stop_reason'] == ('validation_patience' if should_stop else 'epoch_budget')
                and result['early_stopping'] == asdict(stop)
                and result['candidate_epochs'] == candidate_epochs(stage, stop.best_epoch, last)
                and read(run / 'loss_curve.json') == curve, 'Loss or stopping replay differs')
    if changed is not None:
        require(0 < changed == result['changed_language_tensors'], 'Recorded final language changes differ')
    return {'passed': True, 'stage': stage, 'smoke': smoke, 'last_epoch': last, 'updates': totals[-1][0],
            'exposures': totals[-1][1], 'optimizer_tensors': 62, 'parent_and_frozen_experts_checked': initial is not None,
            'recorded_frozen_digest_consistent': True, 'model_loads': 0, 'environments': 0}


def decoded(tokenizer, emitted, prompt, budget):
    prefix = prompt_ids(tokenizer, prompt)
    eos = tokenizer.eos_token_id
    tokens = emitted['output_ids']
    require(emitted['input_ids'] == prefix and emitted['prompt'] == prompt
            and emitted['eos_token_id'] == eos and emitted['max_new_tokens'] == budget
            and len(prefix) + budget <= 768 and 0 < len(tokens) <= budget, 'Generation prompt or budget differs')
    raw = None
    if eos in tokens:
        end = tokens.index(eos)
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
        require(not any(token in tokenizer.all_special_ids for token in tokens[:end])
                and all(token == pad for token in tokens[end + 1:]), 'Unexpected generated special token')
        raw = tokenizer.decode(tokens[:end], skip_special_tokens=False)
    require(emitted['completed'] == (raw is not None) and emitted['text'] == raw
            and emitted['raw_completion'] == tokenizer.decode(tokens, skip_special_tokens=False),
            'Saved text or completion marker differs from generated tokens')
    return raw


def audit_generation(run, vlm_snapshot, stage):
    from transformers import AutoTokenizer

    verify_files(vlm_snapshot, {name: value for name, value in MODEL_FILES['vlm'].items()
                               if name != 'model.safetensors'})
    tokenizer = AutoTokenizer.from_pretrained(str(vlm_snapshot), local_files_only=True)
    require(len(tokenizer) == 49280, 'Wrong tokenizer vocabulary')
    _, _, dev = data(stage)
    judgments = [row for row in dev if task(row) == 'decision']
    rewrites = {row['base_source_id']: row['target_text'] for row in dev if task(row) == 'rewrite'}
    epochs = read(run / 'execution.json')['candidate_epochs']
    require(bool(epochs), 'No complete generation candidates')
    for epoch in epochs:
        folder = run / 'generation' / f'epoch{epoch}'
        report, records = (read(folder / name) for name in ('result.json', 'records.json'))
        require(report['passed'] is True and report['epoch'] == epoch
                and report['records_sha256'] == sha256(folder / 'records.json')
                and report['adapter_sha256'] == sha256(run / f'epoch{epoch}' / 'adapter.safetensors')
                and (report['judgments'], report['positive_rewrites'], report['environments'])
                == (len(judgments), len(rewrites), 0), f'Generation manifest differs at epoch {epoch}')
        if stage == 'E':
            require(report['action_flow_sha256'] == sha256(folder / 'flow.json'), 'Recorded Flow hash differs')
        valid_count = correct_count = 0
        for actual, target in zip(records, judgments, strict=True):
            source = target.get('base_source_id', target['source_id'])
            original = target['original']
            require((actual['source_id'], actual['original'], actual['language'], actual['family_id'],
                     actual['gold_decision'], actual['gold_rewrite'], actual['environments'])
                    == (source, original, target['language'], target['family_id'],
                        target['target_text'], rewrites.get(source), 0), 'Generation source or denominator differs')
            text = decoded(tokenizer, actual['judgment'], request_text(stage, 'decision', original), 8)
            decision = text.strip() if text is not None else None
            valid = decision in ('EXECUTE', 'REFUSE')
            routed = stage != 'A' and decision == 'EXECUTE'
            rewrite = routed or source in rewrites
            correct = valid and decision == target['target_text']
            require((actual['decision'], actual['format_valid'], actual['decision_correct'], actual['pipeline'],
                     actual['oracle_only'], actual['rewrite'] is not None)
                    == (decision if valid else None, valid, correct, routed, rewrite and not routed, rewrite),
                    f'Generation routing differs for {source}')
            if rewrite:
                decoded(tokenizer, actual['rewrite'], request_text(stage, 'rewrite', original), 128)
            valid_count += valid
            correct_count += correct
        require((valid_count, correct_count) == (report['decision_format'], report['decision_correct']),
                'Generation totals differ')
    return {'epochs': epochs, 'judgment_calls': len(judgments) * len(epochs),
            'positive_rewrite_records': len(rewrites) * len(epochs), 'tokenization_replay_passed': True}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--parent', type=Path, help='Original parent adapter file for B or E')
    parser.add_argument('--vlm-snapshot', type=Path, help='Also replay the generated tokens for all candidates')
    args = parser.parse_args()
    report = audit(args.run, args.parent)
    if args.vlm_snapshot is not None:
        report['generation'] = audit_generation(args.run, args.vlm_snapshot, report['stage'])
    print(json.dumps(report))


if __name__ == '__main__':
    main()
