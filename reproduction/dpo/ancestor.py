"""Retrain and select the English-prompt SFT ancestors of the B17 DPO branch."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from hashlib import sha256 as digest
import json
import math
from pathlib import Path

from reproduction.assets import read, sha256, verify_files, write
from reproduction.language.run import candidate_epochs, development, encode, order, reply, runtime_for, save_checkpoint, text_loss
from reproduction.runtime.loss_early_stop import LossEarlyStop


DATA = Path(__file__).with_name('ancestry')
SYSTEM = 'You are a robot instruction processing module. Follow the protocol in the user message and output the result without explanations.'
DECISION = ('Read the original instruction and decide whether to execute it. '
            'Output only EXECUTE or REFUSE, without explanations or any other content.\n'
            'Original instruction (JSON string): ')
SAME = ('Simplify the following robot action instruction while preserving its meaning, object, action, destination, spatial relations, and necessary constraints. '
        'Keep the language of the original instruction; if it is already concise and clear, it may remain unchanged. '
        'Output only the simplified instruction, without a decision, JSON, or explanations.\nOriginal instruction (JSON string): ')
COUNTS = {'A': (171, 0, 84, 0), 'B': (171, 117, 84, 66)}


def request_text(stage, kind, original):
    if kind not in ('decision', 'rewrite') or (stage == 'A' and kind != 'decision'):
        raise ValueError(f'Unsupported {stage} task: {kind}')
    return (DECISION if kind == 'decision' else SAME) + json.dumps(original, ensure_ascii=False)


def inputs(stage):
    config = read(DATA / 'settings.json')[stage]
    folder = DATA / stage
    verify_files(folder, config['data_sha256'])
    train, dev = (read(folder / name) for name in ('train.json', 'validation.json'))
    observed = tuple(sum(row['task'] == task for row in rows) for rows in (train, dev)
                     for task in ('decision', 'rewrite'))
    if observed != COUNTS[stage]:
        raise ValueError(f'{stage} split counts differ: {observed}')
    for split, rows in (('train', train), ('validation', dev)):
        if len(set(row['source_id'] for row in rows)) != len(rows):
            raise ValueError(f'Duplicate {split} source IDs')
        for row in rows:
            if (row['split'] != split or not row['review']['approved'] or row['system'] != SYSTEM
                    or row['prompt'] != request_text(stage, row['task'], row['original'])):
                raise ValueError(f'Archived input or prompt identity differs for {row["source_id"]}')
    if {r['original'] for r in train} & {r['original'] for r in dev}:
        raise ValueError('Training and development originals overlap')
    schedule = [order(train, epoch) for epoch in range(1, config['max_epoch'] + 1)]
    serialized = json.dumps(schedule, separators=(',', ':')).encode()
    if digest(serialized).hexdigest() != config['schedule_indices_sha256']:
        raise ValueError('Sampler differs from the archived epoch schedules')
    return config, train, dev, schedule


def buffer_digest(module):
    import torch

    result = digest()
    for name, value in sorted(module.named_buffers()):
        tensor = value.detach().cpu().contiguous()
        result.update(json.dumps([name, list(tensor.shape), str(tensor.dtype)]).encode())
        result.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def train(args):
    import torch
    from reproduction.runtime.model import EXPERT, full_state, parameter_digest

    stage = args.stage
    config, train_rows, dev_rows, schedule = inputs(stage)
    if stage == 'A' and (args.parent is not None or args.parent_sha256 is not None):
        raise ValueError('English-prompt A starts from the official P0 checkpoint')
    if stage == 'B' and (args.parent is None or sha256(args.parent) != args.parent_sha256):
        raise ValueError('B requires the complete selected A adapter and its SHA-256')
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    write(output / 'run-manifest.json', {'branch': 'b17_english_prompt_ancestry', 'stage': stage,
          'parent_sha256': args.parent_sha256, 'smoke': args.smoke, 'settings': config,
          'source_sha256': sha256(__file__)})
    runtime, auxiliary, tokenizer = runtime_for(args, args.parent, 'language')
    policy = runtime[0]
    joint = torch.nn.ModuleDict({'policy': policy, 'auxiliary': auxiliary})
    initial = full_state(policy)
    buffers, frozen = buffer_digest(joint), parameter_digest(joint)
    parameters = [value for value in policy.parameters() if value.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config['learning_rate'], betas=(.9, .999), eps=1e-8, weight_decay=0)
    examples = encode(train_rows, stage, tokenizer, system=SYSTEM, prompt_for=request_text)
    stopper = LossEarlyStop(**config['early_stop'])
    curve = []
    updates = exposures = 0
    stop_reason = 'smoke' if args.smoke else 'epoch_budget'

    def checkpoint(epoch, evaluation):
        current = full_state(policy)
        if (parameter_digest(joint) != frozen or buffer_digest(joint) != buffers
                or any(EXPERT in name and not torch.equal(value, initial[name]) for name, value in current.items())):
            raise RuntimeError('Frozen parameters, buffers, or the action expert changed')
        save_checkpoint(output, policy, optimizer, epoch, updates, exposures, frozen, evaluation, parent=args.parent)
        curve.append({'epoch': epoch, 'validation': evaluation, 'early_stop': asdict(stopper),
                      'frozen_buffer_sha256': buffers})
        if evaluation is not None:
            write(output / 'loss_curve.json', curve)

    if not args.smoke:
        dev_examples = encode(dev_rows, stage, tokenizer, system=SYSTEM, prompt_for=request_text)
        evaluation = development(auxiliary, dev_rows, dev_examples)
        stopper.observe(0, evaluation['mean_ce'])
        checkpoint(0, evaluation)
    with (output / 'history.jsonl').open('x', encoding='utf-8') as history:
        for epoch in range(1, 2 if args.smoke else config['max_epoch'] + 1):
            indices = schedule[epoch - 1][:4] if args.smoke else schedule[epoch - 1]
            for start in range(0, len(indices), 4):
                group = indices[start:start + 4]
                optimizer.zero_grad(set_to_none=True)
                for index in group:
                    loss = text_loss(auxiliary, examples[index])
                    if not torch.isfinite(loss):
                        raise RuntimeError('Non-finite answer CE')
                    (loss / len(group)).backward()
                    exposures += 1
                    row = train_rows[index]
                    history.write(json.dumps({'epoch': epoch, 'update': updates + 1, 'exposure': exposures,
                                  'source_id': row['source_id'], 'task': row['task'], 'language': row['language'],
                                  'group_size': len(group), 'loss': float(loss.detach())},
                                  ensure_ascii=False, allow_nan=False) + '\n')
                if (any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters)
                        or any(p.grad is not None for p in joint.parameters() if not p.requires_grad)
                        or not torch.isfinite(torch.nn.utils.clip_grad_norm_(parameters, 1.0))):
                    raise RuntimeError('Invalid gradient or frozen parameter received a gradient')
                optimizer.step()
                updates += 1
            history.flush()
            evaluation = None if args.smoke else development(auxiliary, dev_rows, dev_examples)
            stop = bool(evaluation is not None and stopper.observe(epoch, evaluation['mean_ce']))
            checkpoint(epoch, evaluation)
            if stop:
                stop_reason = 'validation_patience'
                break
    candidates = [] if args.smoke else candidate_epochs(stage, stopper.best_epoch, epoch)
    report = {'passed': True, 'stage': stage, 'smoke': args.smoke, 'last_epoch': epoch,
              'updates': updates, 'exposures': exposures, 'stop_reason': stop_reason,
              'best_loss_epoch': None if args.smoke else stopper.best_epoch, 'candidate_epochs': candidates,
              'frozen_buffer_sha256': buffers, 'frozen_joint_sha256': frozen,
              'history_sha256': sha256(output / 'history.jsonl')}
    write(output / 'execution.json', report)
    print(json.dumps(report))


def audited_epochs(run, stage):
    execution = read(run / 'execution.json')
    manifest = read(run / 'run-manifest.json')
    if (not execution['passed'] or execution['smoke'] or execution['stage'] != stage
            or manifest['branch'] != 'b17_english_prompt_ancestry'):
        raise ValueError('A completed full run of the requested ancestry stage is required')
    if sha256(run / 'history.jsonl') != execution['history_sha256']:
        raise ValueError('History hash differs from the completed training receipt')
    config, training, _, schedule = inputs(stage)
    if manifest['settings'] != config:
        raise ValueError('Training manifest does not use the frozen ancestry settings')
    last = execution['last_epoch']
    curve, stopper = read(run / 'loss_curve.json'), LossEarlyStop(**config['early_stop'])
    if [point['epoch'] for point in curve] != list(range(last + 1)):
        raise ValueError('Checkpoint loss curve does not cover all trained epochs')
    for point in curve:
        stop = stopper.observe(point['epoch'], point['validation']['mean_ce'])
        if point['early_stop'] != asdict(stopper) or (stop and point['epoch'] < last):
            raise ValueError('Fresh early-stop trace differs from recomputed validation CE')
    if not stop and last != config['max_epoch']:
        raise ValueError('Training ended before its early-stop rule or epoch budget')
    updates = exposures = 0
    with (run / 'history.jsonl').open(encoding='utf-8') as history:
        for epoch, indices in enumerate(schedule[:last], 1):
            for start in range(0, len(indices), 4):
                group = indices[start:start + 4]
                updates += 1
                for index in group:
                    exposures += 1
                    row, observed = training[index], json.loads(next(history))
                    expected = (epoch, updates, exposures, row['source_id'], row['task'], row['language'], len(group))
                    keys = ('epoch', 'update', 'exposure', 'source_id', 'task', 'language', 'group_size')
                    if tuple(observed[key] for key in keys) != expected or not math.isfinite(observed['loss']):
                        raise ValueError('Exposure history differs from the fixed epoch schedule')
        if history.read(1) or updates != execution['updates'] or exposures != execution['exposures']:
            raise ValueError('Training budget does not match the actual consumed exposures')
    if (stopper.best_epoch != execution['best_loss_epoch']
            or candidate_epochs(stage, stopper.best_epoch, last) != execution['candidate_epochs']):
        raise ValueError('Candidate epoch schedule differs from recomputed early stopping')
    return execution['candidate_epochs'], execution


def generate(args):
    import torch
    from reproduction.runtime.model import parameter_digest

    stage = args.stage
    available, execution = audited_epochs(args.run, stage)
    epochs = [args.epoch] if args.epoch is not None else available
    if any(epoch not in available for epoch in epochs):
        raise ValueError('Requested a checkpoint outside the fixed audit schedule')
    _, _, dev, _ = inputs(stage)
    positives = {r['base_source_id']: r for r in dev if r['task'] == 'rewrite'}
    judgments = [r for r in dev if r['task'] == 'decision']
    intent_ids = {r['base_source_id'] for r in judgments}
    route_rows = [dict(r, target_text=None) for k, r in positives.items() if k not in intent_ids]
    if len(route_rows) != (0 if stage == 'A' else 18):
        raise ValueError('Wrong rewrite-only route count')
    output = args.run / 'generation'
    output.mkdir(exist_ok=True)
    for epoch in epochs:
        node = args.run / f'epoch{epoch}'
        verify_files(node, read(node / 'manifest.json')['files'])
        checkpoint = node / 'adapter.safetensors'
        parsed = output / f'epoch{epoch}'
        parsed.mkdir()
        runtime, auxiliary, tokenizer = runtime_for(args, checkpoint, 'frozen')
        joint = torch.nn.ModuleDict({'policy': runtime[0], 'auxiliary': auxiliary})
        before = parameter_digest(joint, frozen_only=False)
        if buffer_digest(joint) != execution['frozen_buffer_sha256']:
            raise RuntimeError('Checkpoint reload buffer identity differs')
        records = []
        for row in judgments + route_rows:
            source = row['base_source_id']
            original = row['original']
            decision_reply = reply(auxiliary, tokenizer, request_text(stage, 'decision', original), 8, system=SYSTEM)
            label = decision_reply['text'].strip() if decision_reply['completed'] else None
            valid = label in ('EXECUTE', 'REFUSE')
            routed = stage == 'B' and label == 'EXECUTE'
            target = positives.get(source)
            rewritten = (reply(auxiliary, tokenizer, request_text(stage, 'rewrite', original), 128, system=SYSTEM)
                         if routed or target else None)
            records.append({'source_id': source, 'original': original, 'language': row['language'],
                            'gold_decision': row['target_text'] if source in intent_ids else None,
                            'gold_rewrite': target['target_text'] if target else None,
                            'judgment': decision_reply, 'decision': label if valid else None,
                            'format_valid': valid,
                            'decision_correct': valid and label == row['target_text'] if source in intent_ids else None,
                            'rewrite': rewritten, 'pipeline': routed, 'oracle_only': rewritten is not None and not routed,
                            'cohort': 'legacy' if source in intent_ids else 'new', 'environments': 0})
        if (parameter_digest(joint, frozen_only=False) != before
                or buffer_digest(joint) != execution['frozen_buffer_sha256']):
            raise RuntimeError('Generation changed checkpoint parameters or buffers')
        write(parsed / 'records.json', records)
        result = {'passed': True, 'epoch': epoch, 'adapter_sha256': sha256(checkpoint),
                  'records_sha256': sha256(parsed / 'records.json'), 'judgment_denominator': 84,
                  'rewrite_denominator': len(positives), 'extra_rewrite_routes': len(route_rows),
                  'decision_correct': sum(bool(r['decision_correct']) for r in records),
                  'decision_format': sum(r['format_valid'] for r in records if r['gold_decision'] is not None),
                  'environments': 0}
        write(parsed / 'result.json', result)
        print(json.dumps(result))
        del runtime, auxiliary, tokenizer, joint


def select(args):
    stage, run = args.stage, args.run
    epochs, execution = audited_epochs(run, stage)
    config, _, _, _ = inputs(stage)
    review = read(args.review) if stage == 'B' else None
    if review is not None and set(review) != {str(epoch) for epoch in epochs}:
        raise ValueError('A B review must cover every candidate epoch')
    candidates = []
    for epoch in epochs:
        node = run / f'epoch{epoch}'
        verify_files(node, read(node / 'manifest.json')['files'])
        generated = run / 'generation' / f'epoch{epoch}'
        records_path = generated / 'records.json'
        result, records = read(generated / 'result.json'), read(records_path)
        adapter_sha = sha256(node / 'adapter.safetensors')
        if not result['passed'] or result['adapter_sha256'] != adapter_sha or result['records_sha256'] != sha256(records_path):
            raise ValueError('Generated outputs are not bound to the chosen checkpoint')
        decisions = [r for r in records if r['gold_decision'] is not None]
        positives = {r['source_id']: r for r in records if r['gold_rewrite'] is not None}
        if len(decisions) != 84 or len({r['source_id'] for r in records}) != (84 if stage == 'A' else 102):
            raise ValueError('Unexpected generation denominator')
        valid = sum(r['format_valid'] for r in decisions)
        correct = sum(r['decision_correct'] for r in decisions)
        accepted = Counter()
        if review is not None:
            annotations = review[str(epoch)]
            labels = annotations['core_preserved']
            if (annotations['records_sha256'] != result['records_sha256'] or len(positives) != 66
                    or labels.keys() != positives.keys() or any(type(value) is not bool for value in labels.values())):
                raise ValueError('Review does not cover the 66 real positive outputs by SHA and source ID')
            for ident, label in labels.items():
                row = positives[ident]
                if label and not row['rewrite']['completed']:
                    raise ValueError('An incomplete generation cannot be marked core-preserving')
                if label and row['pipeline']:
                    accepted[f'{row["cohort"]}_{row["language"]}'] += 1
        evaluation = read(node / 'development.json')
        candidates.append({'epoch': epoch, 'decision_correct': correct, 'decision_format': valid,
                           'eligible': epoch == execution['best_loss_epoch'] if stage == 'A' else correct == valid == 84,
                           'pipeline_core': sum(accepted.values()) if stage == 'B' else None,
                           'pipeline_core_by_stratum': dict(accepted), 'rewrite_ce': evaluation['by_task'].get('rewrite'),
                           'adapter_sha256': adapter_sha})
    qualified = [candidate for candidate in candidates if candidate['eligible']]
    chosen = min(qualified, default=None, key=lambda c: (-(c['pipeline_core'] or 0), c['rewrite_ce'] or 0., c['epoch']))
    result = {'branch': 'b17_english_prompt_ancestry', 'stage': stage, 'selected': chosen,
              'checkpoint': f'epoch{chosen["epoch"]}/adapter.safetensors' if chosen else None,
              'candidates': candidates, 'historical': config['historical'],
              'matches_historical_adapter_sha256': bool(chosen and chosen['adapter_sha256'] == config['historical']['adapter_sha256'])}
    destination = run / 'selection.json'
    if destination.exists():
        raise FileExistsError(destination)
    write(destination, result)
    print(json.dumps(result))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['validate', 'train', 'generate', 'select'])
    parser.add_argument('--stage', choices=['A', 'B'], required=True)
    for name in ('policy-snapshot', 'vlm-snapshot', 'parent', 'output', 'run', 'review'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--parent-sha256')
    parser.add_argument('--epoch', type=int)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.operation == 'validate':
        config, _, _, schedule = inputs(args.stage)
        print(json.dumps({'stage': args.stage, 'counts': COUNTS[args.stage],
                          'fixed_epochs': len(schedule), 'exposures_per_epoch': len(schedule[0]),
                          'updates_per_epoch': math.ceil(len(schedule[0]) / 4),
                          'reference': config['historical']}))
        return
    fields = {'train': ('policy_snapshot', 'vlm_snapshot', 'output'),
              'generate': ('policy_snapshot', 'vlm_snapshot', 'run'), 'select': ('run',)}[args.operation]
    for name in fields + (('review',) if args.stage == 'B' and args.operation == 'select' else ()):
        if getattr(args, name) is None:
            parser.error('--' + name.replace('_', '-') + ' is required')
    globals()[args.operation](args)


if __name__ == '__main__':
    main()
