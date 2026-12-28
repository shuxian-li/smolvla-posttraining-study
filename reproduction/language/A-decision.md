# A: execution judgment from official P0

## Design

Start from the pinned official SmolVLA P0, with a fresh rank-32/alpha-16 LoRA and a fresh AdamW. Train only the 62 shared-language LoRA tensors. Keep the 64 expert tensors, pretrained backbone, vision, connector, embedding, language head and auxiliary text tail frozen. Save the complete 126-tensor adapter, optimizer and RNG state.

The historical bank has 171 training judgments (EN 87 / ZH 84; EXECUTE 99 / REFUSE 72) and 84 development judgments (EN 42 / ZH 42; EXECUTE 48 / REFUSE 36). Use the original Chinese system and judgment prompts and the unchanged 49,280-token tokenizer. Only answer tokens plus EOS receive cross-entropy; prompt and padding labels are -100.

| Setting | Historical value |
|---|---|
| Optimizer | AdamW, LR 1e-4, betas (0.9, 0.999), epsilon 1e-8 |
| Weight decay / clipping | 0 / 1 |
| Microbatch / accumulation | 1 / 4; average final group by actual size |
| Seed / context | 20261018 / 768 |
| Per epoch | 171 exposures, 43 updates |
| Stopping | maximum 50, minimum 10, patience 5, improvement 0.001 |
| Development loss | mean answer-plus-EOS CE over all 84 judgments |
| Selection | lowest actual development CE; earlier epoch breaks ties |
| Generation checkpoints | epochs 5, 7, 12 within budget, actual best CE and final checkpoint |
| Inference | greedy; at most 8 new tokens; strict EXECUTE/REFUSE parsing |

Missing EOS or an illegal output is a model failure, not a request to regenerate. A refusal remains text-only.

## Fresh execution

Run from the repository root. Set `P0` and `VLM` to both pinned local snapshot directories and `RUNS` to an output parent directory. This stage has no trained parent adapter.

```sh
python -m reproduction.language.run validate --stage A
python -m reproduction.language.run train --stage A --policy-snapshot "$P0" --vlm-snapshot "$VLM" --output "$RUNS/A-smoke" --smoke
python -m reproduction.language.run train --stage A --policy-snapshot "$P0" --vlm-snapshot "$VLM" --output "$RUNS/A"
python -m reproduction.language.run generate --stage A --policy-snapshot "$P0" --vlm-snapshot "$VLM" --run "$RUNS/A"
python -m reproduction.language.audit --run "$RUNS/A" --vlm-snapshot "$VLM"
python -m reproduction.language.run select --stage A --run "$RUNS/A"
```

The smoke and full runs need separate new directories. A local smoke completed one real update from official P0. It exposed four original samples and changed the 31 shared-language LoRA B matrices. The CPU audit verified the schedule and all 62 optimizer states. Full training and generation from a fresh repository setup remain pending. [Validation record](../validation.json)

## Historical conclusion and acceptance

The original run stopped at epoch 14 after 602 updates / 2,394 exposures. Epoch 10 was selected and contributes 430 updates / 1,710 exposures to the downstream lineage. Its actual development judgment and format scores were both **84/84**: all 48 executable and 36 refusal cases were correct. This is a small, used development bank, not a blind test of general intent understanding.

The CPU audit checks every scheduled exposure, checkpoint and optimizer state, frozen expert tensors against the full run's epoch-0 state, and the complete development curve. With `--vlm-snapshot` it also reproduces prompt tokenization and re-decodes the saved tokens to verify output boundaries, EOS and parsed decisions. In `selection.json`, check the minimum-CE checkpoint's `full_judgment_pass` alongside its selected epoch and adapter digest.

The retained settings and deidentified historical replay are documented in [language SFT](../../docs/language-sft.md) and [language selection evidence](../../results/language-selection.json). B consumes the selected complete A10 checkpoint; it does not inherit the stopped A14 checkpoint or its optimizer.
