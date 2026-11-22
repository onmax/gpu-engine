// Turns a definition into the ordered ops, their tensors and the totals, and checks it at define time. Owner: K2.
// Tensor names, shapes and multiply-adds live here, not in the ops, so `defineModel` can check budgets before an op
// is built and an external exporter has one table to follow (SPEC.md section 5, Tensors).

import { engineError } from '../runtime-errors.ts'
import { rowLayout } from './featurize.ts'
import { hashBytes } from './hash.ts'
import type {
  Activation,
  Budgets,
  CanonicalDefinition,
  Head,
  Layer,
  ModelPlan,
  OpPlan,
  OpSpec,
  RowLayout,
  TensorShape,
  TensorSpec,
} from '../types.ts'

const encoder = new TextEncoder()
const activations: readonly Activation[] = ['relu', 'tanh', 'none']

/**
 * A model name: lowercase letters, digits and `-`, starting with a letter, at most 64 characters. It names
 * `weights/<name>.bin` and the package, so a name can never leave the `weights/` folder. `gpu-engine new` applies it too.
 */
export const MODEL_NAME_PATTERN = /^[a-z][a-z0-9-]{0,63}$/u

function checkName(name: unknown): void {
  if (typeof name === 'string' && MODEL_NAME_PATTERN.test(name)) return
  const text = typeof name === 'string' ? `'${name}'` : String(name)
  throw engineError(
    'DEFINE_NAME_INVALID',
    `name is ${text}, expected lowercase letters, digits and '-', starting with a letter, at most 64 characters`,
  )
}

/**
 * Packed int6 bytes outside the embedding table above this many times `budgets.brotliBytes` cannot fit the budget.
 * Measured in test/kit/quant.test.ts: Brotli shrinks packed int6 of trained-like tensors to 0.97 (Gaussian), 0.87
 * (Laplace) and 0.57 (Student t, 3 degrees of freedom) of its size. The embedding table is left out: hashed rows no
 * token reaches stay zero, and a table with two thirds of its rows zero shrinks to 0.39.
 */
export const BROTLI_BUDGET_FACTOR = 2

/** The part of a definition the weights file carries: `name`, `input`, `net`, `head` and `quant` when present. */
export function canonicalDefinition(definition: CanonicalDefinition): CanonicalDefinition {
  const { name, input, net, head, quant } = definition
  return quant === undefined ? { name, input, net, head } : { name, input, net, head, quant }
}

function sortKeys(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(sortKeys)
  if (typeof value !== 'object' || value === null) return value
  return Object.fromEntries(
    Object.entries(value)
      .toSorted(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
      .map(([key, child]) => [key, sortKeys(child)]),
  )
}

/** The canonical definition JSON: keys sorted at every level, no whitespace. Hashed and stored in the weights file. */
export function definitionJson(definition: CanonicalDefinition): string {
  return JSON.stringify(sortKeys(canonicalDefinition(definition)))
}

/** The definition hash: two FNV-1a 32-bit lanes over the UTF-8 bytes of `definitionJson`, as 16 hex characters. */
export function definitionHash(definition: CanonicalDefinition): string {
  return hashBytes(encoder.encode(definitionJson(definition)))
}

/** The value of `key` on an object, for checking definitions that came from JSON or plain JavaScript. */
function field(value: unknown, key: string): unknown {
  return typeof value === 'object' && value !== null
    ? Object.entries(value).find(([name]) => name === key)?.[1]
    : undefined
}

/** The `kind` of a spec the switch did not recognise, as text for the message. */
export function kindOf(value: unknown): string {
  return String(field(value, 'kind'))
}

function isPositiveInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value > 0
}

function checkLayer(layer: Layer, index: number): void {
  const where = `net[${index}]`
  switch (layer.kind) {
    case 'embed':
    case 'biScan':
      if (!isPositiveInteger(layer.size)) {
        throw engineError('DEFINE_LAYER_SHAPE', `${where} ${layer.kind} has size ${String(layer.size)}`)
      }
      return
    case 'dense':
      if (!isPositiveInteger(layer.size)) {
        throw engineError('DEFINE_LAYER_SHAPE', `${where} dense has size ${String(layer.size)}`)
      }
      if (!activations.includes(layer.activation)) {
        throw engineError('DEFINE_LAYER_SHAPE', `${where} dense has activation '${layer.activation}'`)
      }
      return
    case 'conv':
      if (!isPositiveInteger(layer.taps) || layer.taps % 2 === 0) {
        throw engineError('DEFINE_LAYER_SHAPE', `${where} conv has taps ${String(layer.taps)}`)
      }
      return
    default:
      throw engineError('DEFINE_LAYER_SHAPE', `${where} has kind '${kindOf(layer)}'`)
  }
}

function checkLabels(labels: unknown): void {
  if (!Array.isArray(labels) || labels.length < 2) {
    throw engineError('DEFINE_HEAD_LABELS', `head.labels has ${Array.isArray(labels) ? labels.length : 0} labels`)
  }
  const seen = new Set<unknown>()
  for (const [index, label] of labels.entries()) {
    if (typeof label !== 'string' || label === '') {
      throw engineError('DEFINE_HEAD_LABELS', `head.labels[${index}] is not a non-empty string`)
    }
    if (seen.has(label)) throw engineError('DEFINE_HEAD_LABELS', `head.labels[${index}] repeats an earlier label`)
    seen.add(label)
  }
}

function checkHead(head: Head): void {
  const labels = field(head, 'labels')
  const outputs = field(head, 'outputs')
  switch (head.kind) {
    case 'tag':
      if (outputs !== undefined) throw engineError('DEFINE_HEAD_LABELS', 'a tag head has `outputs`')
      checkLabels(labels)
      return
    case 'pooled':
      if ((labels === undefined) === (outputs === undefined)) {
        throw engineError('DEFINE_HEAD_LABELS', 'a pooled head needs exactly one of `labels` and `outputs`')
      }
      if (labels !== undefined) checkLabels(labels)
      else if (!isPositiveInteger(outputs)) {
        throw engineError('DEFINE_HEAD_LABELS', `head.outputs is ${String(outputs)}`)
      }
      return
    case 'retrieve':
      if (!isPositiveInteger(head.size)) {
        throw engineError('DEFINE_LAYER_SHAPE', `the retrieve head has size ${String(head.size)}`)
      }
      return
    default:
      throw engineError('DEFINE_HEAD_LABELS', `head.kind is '${kindOf(head)}'`)
  }
}

function checkQuant(definition: CanonicalDefinition): void {
  if (!Object.hasOwn(definition, 'quant') || definition.quant === undefined) return
  const quant: unknown = definition.quant
  if (typeof quant !== 'object' || quant === null)
    throw engineError('DEFINE_QUANT_INVALID', `quant is ${String(quant)}`)
  const kind = field(quant, 'kind')
  if (kind !== 'int6') throw engineError('DEFINE_QUANT_INVALID', `quant.kind is '${String(kind)}', expected 'int6'`)
  const qatFrom = field(quant, 'qatFrom')
  if (typeof qatFrom !== 'number' || !Number.isFinite(qatFrom) || qatFrom < 0 || qatFrom > 1) {
    throw engineError('DEFINE_QUANT_INVALID', `quant.qatFrom is ${String(qatFrom)}, expected a number from 0 to 1`)
  }
}

/**
 * Throws `DEFINE_NAME_INVALID`, `DEFINE_NET_ORDER`, `DEFINE_LAYER_SHAPE`, `DEFINE_HEAD_LABELS` or
 * `DEFINE_QUANT_INVALID` for a definition that cannot be planned or named.
 */
export function checkDefinition(definition: CanonicalDefinition): void {
  checkName(definition.name)
  checkQuant(definition)
  const { net, head } = definition
  if (!Array.isArray(net) || net.length === 0) throw engineError('DEFINE_NET_ORDER', '`net` is empty')
  for (const [index, layer] of net.entries()) {
    if (index === 0 && layer.kind !== 'embed') {
      throw engineError('DEFINE_NET_ORDER', `net[0] is '${layer.kind}', expected 'embed'`)
    }
    if (index > 0 && layer.kind === 'embed') throw engineError('DEFINE_NET_ORDER', `net[${index}] is a second 'embed'`)
    checkLayer(layer, index)
  }
  if (typeof head !== 'object' || head === null) throw engineError('DEFINE_HEAD_LABELS', '`head` is missing')
  checkHead(head)
}

/** What one op needs from the plan: its output width, its tensors in order and its multiply-adds per token. */
export interface OpShape {
  readonly outWidth: number
  readonly tensors: readonly TensorShape[]
  readonly macs: number
}

function linear(out: number, inWidth: number): TensorShape[] {
  return [
    { name: 'weight', shape: [out, inWidth] },
    { name: 'bias', shape: [out] },
  ]
}

/** Width, tensors and multiply-adds per token of one op (SPEC.md section 5, Tensors). */
export function opShape(spec: OpSpec, inWidth: number, layout: RowLayout): OpShape {
  switch (spec.kind) {
    case 'embed':
      return {
        outWidth: spec.size,
        tensors: [
          { name: 'table', shape: [layout.rows, spec.size] },
          { name: 'bias', shape: [spec.size] },
        ],
        macs: layout.slots * spec.size,
      }
    case 'conv':
      return {
        outWidth: inWidth,
        tensors: [
          { name: 'kernel', shape: [spec.taps, inWidth] },
          { name: 'bias', shape: [inWidth] },
        ],
        macs: spec.taps * inWidth,
      }
    case 'biScan':
      return {
        outWidth: 2 * spec.size,
        tensors: ['forward', 'backward'].flatMap((direction) => [
          { name: `${direction}.gateWeight`, shape: [spec.size, inWidth] },
          { name: `${direction}.gateBias`, shape: [spec.size] },
          { name: `${direction}.candidateWeight`, shape: [spec.size, inWidth] },
          { name: `${direction}.candidateBias`, shape: [spec.size] },
        ]),
        macs: 4 * spec.size * inWidth + 2 * spec.size,
      }
    case 'dense':
      return { outWidth: spec.size, tensors: linear(spec.size, inWidth), macs: spec.size * inWidth }
    case 'tag':
      return {
        outWidth: spec.labels.length,
        tensors: linear(spec.labels.length, inWidth),
        macs: inWidth * spec.labels.length,
      }
    case 'pooled':
    case 'retrieve': {
      const out = spec.kind === 'retrieve' ? spec.size : 'labels' in spec ? spec.labels.length : spec.outputs
      return { outWidth: out, tensors: linear(out, 2 * inWidth), macs: 2 * inWidth + 2 * inWidth * out }
    }
    default:
      throw new Error(`no shape for op kind '${kindOf(spec)}'`)
  }
}

/**
 * Plans op `index` on an input of `inWidth`: its tensors named `<index>.<kind>.<tensor>` and placed contiguously from
 * `offset`. Returns the op and the offset after its last tensor.
 */
export function planOp<S extends OpSpec>(
  spec: S,
  inWidth: number,
  layout: RowLayout,
  index: number,
  offset: number,
): { readonly op: OpPlan<S>; readonly end: number } {
  const shape = opShape(spec, inWidth, layout)
  let end = offset
  const tensors = shape.tensors.map((tensor): TensorSpec => {
    const length = tensor.shape.reduce((product, dim) => product * dim, 1)
    const placed = { name: `${index}.${spec.kind}.${tensor.name}`, shape: tensor.shape, offset: end, length }
    end += length
    return placed
  })
  return { op: { index, spec, inWidth, outWidth: shape.outWidth, tensors, macs: shape.macs }, end }
}

/** The plan of a definition: ops, tensor offsets, parameter count, multiply-adds and hash. Checks the definition first. */
export function plan(definition: CanonicalDefinition): ModelPlan {
  checkDefinition(definition)
  const canonical = canonicalDefinition(definition)
  const layout = rowLayout(canonical.input)
  const specs: readonly OpSpec[] = [...canonical.net, canonical.head]
  let inWidth = layout.slots
  let offset = 0
  let macsPerToken = 0
  const ops = specs.map((spec, index): OpPlan => {
    const { op, end } = planOp(spec, inWidth, layout, index, offset)
    inWidth = op.outWidth
    offset = end
    macsPerToken += op.macs
    return op
  })
  return {
    definition: canonical,
    layout,
    ops,
    size: offset,
    macsPerToken,
    slots: layout.slots,
    rows: layout.rows,
    maxTokens: canonical.input.max,
    outWidth: inWidth,
    hash: definitionHash(canonical),
  }
}

/** Every tensor of the plan in file order. */
export function planTensors(modelPlan: ModelPlan): TensorSpec[] {
  return modelPlan.ops.flatMap((op) => op.tensors)
}

/** Packed int6 bytes of every tensor except the embedding table: a floor under the Brotli size of any trained file. */
export function budgetFloorBytes(modelPlan: ModelPlan): number {
  return planTensors(modelPlan)
    .filter((tensor) => !tensor.name.endsWith('.embed.table'))
    .reduce((total, tensor) => total + Math.ceil((tensor.length * 6) / 8), 0)
}

/**
 * Throws `DEFINE_BUDGET_INVALID` when a budget is not a positive integer, then `DEFINE_BUDGET_EXCEEDED` when the plan
 * already exceeds a budget before any training.
 */
export function checkBudgets(modelPlan: ModelPlan, budgets: Budgets): void {
  for (const key of ['brotliBytes', 'macsPerToken'] as const) {
    const value = field(budgets, key)
    if (!isPositiveInteger(value)) {
      const text = typeof value === 'string' ? `'${value}'` : String(value)
      throw engineError('DEFINE_BUDGET_INVALID', `budgets.${key} is ${text}, expected a positive integer`)
    }
  }
  if (modelPlan.macsPerToken > budgets.macsPerToken) {
    throw engineError(
      'DEFINE_BUDGET_EXCEEDED',
      `the layers need ${modelPlan.macsPerToken} multiply-adds per token, budgets.macsPerToken is ${budgets.macsPerToken}`,
    )
  }
  const floor = budgetFloorBytes(modelPlan)
  if (floor > BROTLI_BUDGET_FACTOR * budgets.brotliBytes) {
    throw engineError(
      'DEFINE_BUDGET_EXCEEDED',
      `the tensors after the embedding table pack to ${floor} int6 bytes, more than ${BROTLI_BUDGET_FACTOR} times budgets.brotliBytes (${budgets.brotliBytes}), and Brotli shrinks packed int6 to no less than about 0.57 of its size`,
    )
  }
}
