---
title: Model playground
description: Run two trained gpu-engine models in the browser on the CPU. Edit the input and the output changes.
layout: playground
render: app/playground/render.ts
examples:
  - id: recipe-quantities
    label: Recipe quantities
    description: A tag model that marks the amounts and units in a recipe line.
    dir: playground/recipe-quantities
    open: input.txt
    readonly: [recipe-quantities.model.ts]
  - id: command-search
    label: Command search
    description: A retrieve model that ranks editor commands for a typed query.
    dir: playground/command-search
    open: input.txt
    readonly: [command-search.model.ts]
tabs:
  - { value: notes, label: Notes }
---

Each example runs its trained weights on the CPU in your browser. Write one input per line in `input.txt`. The model file is read-only: it shows the definition the weights were trained from. The playground does not train, never runs `promote` and holds no `data/test/` files. See [Train and tune](/docs/build/train-and-tune) to train a model on your machine.
