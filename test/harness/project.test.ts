import { cp, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vite-plus/test'
import { loadProject } from '../../src/harness/project.ts'

const fixture = join(import.meta.dirname, '../fixtures/project-tag')
const temps: string[] = []

async function tempPackage(files: Record<string, string>): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), 'gpu-engine-project-'))
  temps.push(dir)
  for (const [name, text] of Object.entries(files)) await writeFile(join(dir, name), text)
  return dir
}

afterEach(async () => {
  await Promise.all(temps.splice(0).map((dir) => rm(dir, { recursive: true, force: true })))
})

describe('loadProject', () => {
  it('loads the one model file and the one eval file through a dynamic import', async () => {
    const project = await loadProject(fixture)
    expect(project.dir).toBe(fixture)
    expect(project.modelFile).toBe(join(fixture, 'tag.model.ts'))
    expect(project.evalFile).toBe(join(fixture, 'tag.eval.ts'))
    expect(project.model.name).toBe('project-tag')
    expect(project.model.head).toEqual({ kind: 'tag', labels: ['number', 'name', 'other'] })
    expect(project.evaluation.sets.test).toEqual({ kind: 'sealed', path: 'data/test/*.jsonl' })
  })

  it('reports DEFINE_TRAIN_INVALID for a retrieve head whose eval has no train.negatives', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'gpu-engine-project-'))
    temps.push(dir)
    await cp(join(import.meta.dirname, '../fixtures/project-retrieve'), dir, { recursive: true })
    const evalFile = join(dir, 'retrieve.eval.ts')
    await writeFile(evalFile, (await readFile(evalFile, 'utf8')).replace(', negatives: 6 }', ' }'))
    await expect(loadProject(dir)).rejects.toThrow(
      'DEFINE_TRAIN_INVALID: train.negatives is undefined, expected a positive integer (a retrieve head needs it)',
    )
  })

  it('loads a package whose files re-export another package (the poison fixture)', async () => {
    const project = await loadProject(join(fixture, 'poison'))
    expect(project.model.name).toBe('project-tag')
  })

  it.each([
    ['an empty folder', {}, 'no *.model.ts file'],
    ['a folder without an eval file', { 'a.model.ts': '' }, 'no *.eval.ts file'],
    ['a folder without a model file', { 'a.eval.ts': '' }, 'no *.model.ts file'],
  ])('reports PROJECT_FILE_MISSING for %s', async (_name, files, message) => {
    const dir = await tempPackage(files)
    await expect(loadProject(dir)).rejects.toThrow(`PROJECT_FILE_MISSING: ${message} in ${dir}`)
  })

  it('reports PROJECT_FILE_MISSING for a folder that does not exist', async () => {
    await expect(loadProject(join(tmpdir(), 'gpu-engine-no-such-package'))).rejects.toThrow('PROJECT_FILE_MISSING')
  })

  it('reports PROJECT_FILE_AMBIGUOUS with the file names', async () => {
    const dir = await tempPackage({ 'a.model.ts': '', 'b.model.ts': '', 'a.eval.ts': '' })
    await expect(loadProject(dir)).rejects.toThrow(
      `PROJECT_FILE_AMBIGUOUS: 2 *.model.ts files in ${dir}: a.model.ts, b.model.ts`,
    )
    const evals = await tempPackage({ 'a.model.ts': '', 'a.eval.ts': '', 'b.eval.ts': '' })
    await expect(loadProject(evals)).rejects.toThrow('PROJECT_FILE_AMBIGUOUS: 2 *.eval.ts files')
  })

  it('reports PROJECT_IMPORT_FAILED with the file and message when a file throws while it is imported', async () => {
    const model = await readFile(join(fixture, 'tag.model.ts'), 'utf8')
    const dir = await tempPackage({ 'a.model.ts': model, 'a.eval.ts': "throw new Error('no eval today')\n" })
    await expect(loadProject(dir)).rejects.toThrow(
      `PROJECT_IMPORT_FAILED: ${join(dir, 'a.eval.ts')} threw while it was imported: no eval today`,
    )
    const syntax = await tempPackage({ 'a.model.ts': 'export default {\n', 'a.eval.ts': '' })
    await expect(loadProject(syntax)).rejects.toThrow(`PROJECT_IMPORT_FAILED: ${join(syntax, 'a.model.ts')} threw`)
  })

  it('keeps the DEFINE_* code of a definition that defineModel refuses while the file is imported', async () => {
    const model = (await readFile(join(fixture, 'tag.model.ts'), 'utf8')).replace('taps: 3', 'taps: 2')
    const dir = await tempPackage({ 'a.model.ts': model, 'a.eval.ts': '' })
    await expect(loadProject(dir)).rejects.toThrow('DEFINE_LAYER_SHAPE')
  })

  it('reports PROJECT_EXPORT_INVALID when a file has no definition as its default export', async () => {
    const dir = await tempPackage({ 'a.model.ts': 'export const name = 1\n', 'a.eval.ts': 'export default {}\n' })
    await expect(loadProject(dir)).rejects.toThrow(`PROJECT_EXPORT_INVALID: ${join(dir, 'a.model.ts')}`)
  })
})
