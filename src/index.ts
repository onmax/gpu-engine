// The runtime entry: browser-safe, re-exports only. Nothing reachable from here imports a `node:` module or another
// package (test/dependencies.test.ts). It exports the types a model file, an eval file and an app use, listed by name
// (SPEC.md section 11); the plan, weights, training and harness file types come from `gpu-engine/harness`.

export type {
  Activation,
  Availability,
  AvailabilityOptions,
  Backend,
  BackendRequest,
  BiScanLayer,
  Budgets,
  ConvLayer,
  DatasetDefinition,
  DatasetGenerator,
  DenseLayer,
  Diagnostic,
  EmbedLayer,
  EvalDefinition,
  EvalGate,
  EvalInput,
  EvalSets,
  Example,
  FeatureRow,
  FlagRow,
  Gold,
  GpuDevice,
  GpuEntryPoint,
  HashRow,
  Head,
  HeadKind,
  HeadOutput,
  Inspection,
  Int6Quantization,
  Layer,
  LayerKind,
  LoadOptions,
  Model,
  ModelDefinition,
  ModelInput,
  ModelOutput,
  ParityOptions,
  PooledClassHead,
  PooledValuesHead,
  Random,
  RetrieveHead,
  RetrieveMatch,
  RunError,
  RunOptions,
  RunResult,
  SealedSet,
  SetKind,
  ShapeRow,
  ShipOptions,
  TableRow,
  TagHead,
  Token,
  TokensInput,
  TrainOptions,
} from './types.ts'
export type { DiagnosticCode } from './errors.ts'
export type { RunCode } from './runtime-errors.ts'
export { GpuEngineError } from './runtime-errors.ts'
export { defineDataset, defineEval, defineModel, features, heads, int6, layers, sealed } from './define.ts'
export { tokenize } from './kit/tokenize.ts'
export { availability } from './runtime/availability.ts'
export { loadModel } from './runtime/load.ts'
