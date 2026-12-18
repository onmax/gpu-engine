---
title: Rules for agents
description: Follow the five tuning rules for coding agents, use the scaffolded AGENTS.md, and read raw Markdown docs.
navigation.order: 3
icon: i-lucide-bot
---

Coding agents directed by a developer are the main users of `gpu-engine`. The API has no presets. Pick explicit layers in `net`, run `gpu-engine loop` on dev, log every try, and let `promote` guard `data/test/`.

## The five rules

Every scaffolded `AGENTS.md` carries these five rules:

- Tune on dev.
- Read scores from the promoted report, never from memory.
- Make one change per try.
- Log every try, kept or dropped.
- Never open the test set.

## Agent workflow

```sh
npx gpu-engine loop --log "add biScan"
npx gpu-engine loop --fail
npx gpu-engine loop --mark kept
```

1. Make one change to the model, eval or data, then run `gpu-engine loop --log "<change>"`.
2. Read the dev table and use `gpu-engine loop --fail` to inspect misses.
3. Keep or revert the change, then run `gpu-engine loop --mark kept` or `gpu-engine loop --mark dropped`.

Never edit `tries.jsonl`, `reads.jsonl`, `data.lock.json`, `report.json`, `gate.json`, `MODEL_CARD.md` or `RESULTS.md` by hand.

The harness guards `data/test/` with level 1 static scans, a guarded file module, counted reads in `reads.jsonl`, output muting during test scoring, outgoing text screening, a commit-file scan (at the end of `promote` and via `gpu-engine promote --scan`), and optional level 3 encryption (`gpu-engine promote --seal`). See [Evaluate and promote](/docs/build/evaluate-and-promote).

## Scaffolded files and shipped docs

- `gpu-engine new <name> --head tag|pooled|retrieve` writes `AGENTS.md`, pointing to `SPEC.md` and the library's docs, with the five rules.
- The `gpu-engine` package ships `docs/*.md` (with starting layouts and tuning advice in `docs/layers.md`), `docs/measurements/`, `llms.txt`, `SPEC.md`, `dist/`, `templates/` and `THIRD_PARTY_NOTICES.md`.

## Markdown docs

Every page on this site has a raw Markdown copy, with absolute links using `https://gpu-engine.dev`:

| Endpoint                           | Returns                                 |
| ---------------------------------- | --------------------------------------- |
| [`/llms.txt`](/llms.txt)           | Index of every page on the site         |
| [`/llms-full.txt`](/llms-full.txt) | All docs pages in one Markdown document |
| `/raw/<page>.md`                   | Plain Markdown source for one page      |
