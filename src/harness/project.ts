// Finds and loads the model package. Owner: H1.
// Node strips the types of the user's files, so they load with a plain dynamic import (plan section 3.8).

import { readdir } from 'node:fs/promises'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { defineEval, defineModel } from '../define.ts'
import { engineError, GpuEngineError } from '../errors.ts'
import type { EvalDefinition, ModelDefinition, Project } from '../types.ts'
import { readTable } from './dataset.ts'

async function packageFile(dir: string, suffix: string): Promise<string> {
  let entries
  try {
    entries = await readdir(dir, { withFileTypes: true })
  } catch {
    throw engineError('PROJECT_FILE_MISSING', `${dir} is not a folder that can be listed`)
  }
  const names = entries
    .filter((entry) => !entry.isDirectory() && entry.name.endsWith(suffix))
    .map((entry) => entry.name)
    .toSorted()
  const [name] = names
  if (name === undefined) throw engineError('PROJECT_FILE_MISSING', `no *${suffix} file in ${dir}`)
  if (names.length > 1) {
    throw engineError('PROJECT_FILE_AMBIGUOUS', `${names.length} *${suffix} files in ${dir}: ${names.join(', ')}`)
  }
  return join(dir, name)
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isModelDefinition(value: unknown): value is ModelDefinition {
  return (
    isRecord(value) &&
    typeof value.name === 'string' &&
    isRecord(value.input) &&
    Array.isArray(value.net) &&
    isRecord(value.head) &&
    isRecord(value.budgets)
  )
}

function isEvalDefinition(value: unknown): value is EvalDefinition {
  return (
    isRecord(value) &&
    isRecord(value.sets) &&
    isRecord(value.sets.test) &&
    value.sets.test.kind === 'sealed' &&
    isRecord(value.data) &&
    isRecord(value.train) &&
    typeof value.metric === 'function'
  )
}

/** The file's default export. A `DEFINE_*` error keeps its code; anything else thrown by the import is `PROJECT_IMPORT_FAILED`. */
async function defaultExport(file: string): Promise<unknown> {
  let module: unknown
  try {
    module = await import(pathToFileURL(file).href)
  } catch (error) {
    if (error instanceof GpuEngineError) throw error
    const message = error instanceof Error ? error.message : String(error)
    throw engineError('PROJECT_IMPORT_FAILED', `${file} threw while it was imported: ${message}`)
  }
  return isRecord(module) ? module.default : undefined
}

/**
 * Loads the one `*.model.ts` and one `*.eval.ts` in `dir`. Throws `PROJECT_FILE_MISSING`, `PROJECT_FILE_AMBIGUOUS`,
 * `PROJECT_IMPORT_FAILED`, `PROJECT_EXPORT_INVALID`, or a `DEFINE_*` code when an export skipped `defineModel` or `defineEval`, or when a
 * retrieve head's eval has no `train.negatives`. A retrieve head
 * also gets the rows of its `eval.table` that parse (RH1); the data step reports a missing or broken table.
 */
export async function loadProject(dir: string): Promise<Project> {
  const root = resolve(dir)
  const modelFile = await packageFile(root, '.model.ts')
  const evalFile = await packageFile(root, '.eval.ts')
  const model = await defaultExport(modelFile)
  if (!isModelDefinition(model)) {
    throw engineError('PROJECT_EXPORT_INVALID', `${modelFile} does not default-export a model definition`)
  }
  const evaluation = await defaultExport(evalFile)
  if (!isEvalDefinition(evaluation)) {
    throw engineError('PROJECT_EXPORT_INVALID', `${evalFile} does not default-export an eval definition`)
  }
  // defineEval returns its argument unchanged, so the checked export is kept as the harness types it.
  defineEval(model, evaluation)
  const project = { dir: root, modelFile, evalFile, model: defineModel(model), evaluation }
  const table = await readTable(project.model, project.evaluation, root)
  return table === undefined ? project : { ...project, table }
}
