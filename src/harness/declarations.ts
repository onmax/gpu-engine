// `dist/index.d.mts` for `gpu-engine build`: the exports of `src/index.ts` and every named type they use, declared in
// one file that imports nothing, from TypeScript's checker. SPEC.md section 6 (Build).
//
// TypeScript is not a dependency: the package's own `typescript` runs, else the one gpu-engine finds. Each export is
// printed from its type, so a type from another file or from gpu-engine is declared here under its own name and an
// app that installs only the built package can name it. Types of the standard library stay references.

import { createRequire } from 'node:module'
import { join, relative, sep } from 'node:path'
import type * as TypeScript from 'typescript'
import { engineError } from '../errors.ts'

type Ts = typeof TypeScript

function isTypeScript(value: unknown): value is Ts {
  return typeof value === 'object' && value !== null && 'createProgram' in value && 'createPrinter' in value
}

/** A checker type: the operand of `keyof`, or the parts of `T[K]`, which the public API types as properties. */
function isType(value: unknown): value is TypeScript.Type {
  return typeof value === 'object' && value !== null && 'flags' in value && 'getSymbol' in value
}

function isNode(value: unknown): value is TypeScript.Node {
  return typeof value === 'object' && value !== null && 'kind' in value && 'pos' in value && 'end' in value
}

/** The type's object flags, 0 for a type that is not an object. */
function objectFlags(type: TypeScript.Type): number {
  const flags: unknown = Reflect.get(type, 'objectFlags')
  return typeof flags === 'number' ? flags : 0
}

/** The `typescript` module the package installs, else the one gpu-engine finds, or `undefined`. */
function loadTypeScript(dir: string): Ts | undefined {
  for (const base of [join(dir, 'package.json'), import.meta.filename]) {
    const require = createRequire(base)
    let path: string
    try {
      path = require.resolve('typescript')
    } catch {
      continue
    }
    const loaded: unknown = require(path)
    if (isTypeScript(loaded)) return loaded
  }
  return undefined
}

function failed(message: string): never {
  throw engineError('BUILD_TYPES_FAILED', message)
}

const DEFAULT_OPTIONS = {
  target: 'es2023',
  lib: ['es2023', 'dom'],
  module: 'nodenext',
  moduleResolution: 'nodenext',
  strict: true,
  allowImportingTsExtensions: true,
  skipLibCheck: true,
}

function compilerOptions(ts: Ts, dir: string): TypeScript.CompilerOptions {
  const configFile = join(dir, 'tsconfig.json')
  const read = ts.sys.fileExists(configFile)
    ? ts.readConfigFile(configFile, (file) => ts.sys.readFile(file))
    : { config: { compilerOptions: DEFAULT_OPTIONS } }
  if (read.error !== undefined) {
    failed(`tsconfig.json: ${ts.flattenDiagnosticMessageText(read.error.messageText, '\n')}`)
  }
  const parsed = ts.parseJsonConfigFileContent(read.config, ts.sys, dir)
  // TS18003: no input files. The program's one root is the entry, so the config's `include` does not matter.
  const [problem] = parsed.errors.filter((error) => error.code !== 18003)
  if (problem !== undefined) {
    failed(`tsconfig.json: ${ts.flattenDiagnosticMessageText(problem.messageText, '\n')}`)
  }
  // The program only typechecks. `composite` would make every file the entry imports an error unless it were a root,
  // and `incremental` needs the config's path, so both are off. `declaration` stays as the project emits: options
  // such as `declarationMap` need it, and the project's `tsc` reports what declaration emit finds.
  const { composite, declaration } = parsed.options
  return {
    ...parsed.options,
    noEmit: true,
    declaration: declaration === true || composite === true,
    composite: false,
    incremental: false,
  }
}

/** `file:line: TSxxxx message` of a diagnostic, the file relative to `dir`. */
function describe(ts: Ts, dir: string, diagnostic: TypeScript.Diagnostic): string {
  const message = ts.flattenDiagnosticMessageText(diagnostic.messageText, ' ')
  const { file, start } = diagnostic
  if (file === undefined) return `TS${diagnostic.code} ${message}`
  const line = start === undefined ? 1 : file.getLineAndCharacterOfPosition(start).line + 1
  return `${relative(dir, file.fileName).split(sep).join('/')}:${line}: TS${diagnostic.code} ${message}`
}

function isOwnFile(dir: string, file: string): boolean {
  const path = relative(dir, file)
  return !path.startsWith('..') && !path.split(sep).includes('node_modules')
}

class Printer {
  private readonly ts: Ts
  private readonly program: TypeScript.Program
  private readonly checker: TypeScript.TypeChecker
  private readonly printer: TypeScript.Printer
  private readonly file: TypeScript.SourceFile
  private readonly flags: TypeScript.NodeBuilderFlags
  /** `flags` for the body of a type alias. */
  private readonly aliasFlags: TypeScript.NodeBuilderFlags
  /** Every symbol to declare, by the name it is declared under. */
  private readonly named = new Map<string, TypeScript.Symbol>()
  /** Each symbol to declare, with the name it is declared under: its own, or a free name for `export default`. */
  private readonly queue: [TypeScript.Symbol, string][] = []
  private readonly seen = new Set<TypeScript.Type>()

  constructor(ts: Ts, program: TypeScript.Program, file: TypeScript.SourceFile) {
    this.ts = ts
    this.program = program
    this.checker = program.getTypeChecker()
    this.printer = ts.createPrinter({ removeComments: true })
    this.file = file
    this.flags =
      ts.NodeBuilderFlags.NoTruncation |
      ts.NodeBuilderFlags.MultilineObjectLiterals |
      ts.NodeBuilderFlags.UseSingleQuotesForStringLiteralType |
      ts.NodeBuilderFlags.IgnoreErrors
    this.aliasFlags = this.flags | ts.NodeBuilderFlags.InTypeAlias
  }

  private isReference(type: TypeScript.Type): type is TypeScript.TypeReference {
    return (objectFlags(type) & this.ts.ObjectFlags.Reference) !== 0
  }

  private print(node: TypeScript.Node | undefined, what: string): string {
    if (node === undefined) failed(`cannot print the type of ${what}`)
    return this.printer.printNode(this.ts.EmitHint.Unspecified, node, this.file)
  }

  /** True for a symbol of the standard library or another global: it stays a reference. */
  private isGlobal(symbol: TypeScript.Symbol): boolean {
    return (symbol.declarations ?? []).every((declaration) => {
      const source = declaration.getSourceFile()
      if (this.program.isSourceFileDefaultLibrary(source) || !this.ts.isExternalModule(source)) return true
      for (let node: TypeScript.Node = declaration; node.parent !== undefined; node = node.parent) {
        if (this.ts.isModuleDeclaration(node) && node.flags & this.ts.NodeFlags.GlobalAugmentation) return true
      }
      return false
    })
  }

  /** Declares `symbol` too, unless it is global. Two different symbols under one name are `BUILD_TYPES_FAILED`. */
  private want(symbol: TypeScript.Symbol, name = symbol.name): void {
    if (this.isGlobal(symbol)) return
    const known = this.named.get(name)
    if (known === symbol) return
    if (known !== undefined) failed(`two different types are named \`${name}\`; rename one`)
    this.named.set(name, symbol)
    this.queue.push([symbol, name])
  }

  /**
   * Walks the type nodes a conditional or a mapped type prints from: `T extends A ? B : C` and `{ [K in A]: B }` print
   * their branches as written, so the names in those nodes are declared too.
   */
  private visitNodes(type: TypeScript.Type): void {
    const { ts, checker } = this
    const root: unknown = Reflect.get(type, 'root')
    const node: unknown =
      typeof root === 'object' && root !== null ? Reflect.get(root, 'node') : Reflect.get(type, 'declaration')
    if (!isNode(node) || !(ts.isConditionalTypeNode(node) || ts.isMappedTypeNode(node))) return
    const parts = ts.isConditionalTypeNode(node)
      ? [node.checkType, node.extendsType, node.trueType, node.falseType]
      : [node.typeParameter.constraint, node.nameType, node.type]
    for (const part of parts) if (part !== undefined) this.visitType(checker.getTypeFromTypeNode(part))
  }

  private visitSignature(signature: TypeScript.Signature): void {
    const { checker } = this
    for (const parameter of signature.getTypeParameters() ?? []) this.visitType(parameter)
    if (signature.thisParameter !== undefined) this.visitType(checker.getTypeOfSymbol(signature.thisParameter))
    for (const parameter of signature.getParameters()) this.visitType(checker.getTypeOfSymbol(parameter))
    const predicate = checker.getTypePredicateOfSignature(signature)
    if (predicate?.type !== undefined) this.visitType(predicate.type)
    this.visitType(checker.getReturnTypeOfSignature(signature))
  }

  /** Finds the named types a type prints with. `own` is the alias being declared, whose body is walked instead. */
  private visitType(type: TypeScript.Type, own?: TypeScript.Symbol): void {
    const { ts, checker } = this
    if (this.seen.has(type) && own === undefined) return
    this.seen.add(type)
    if (type.aliasSymbol !== undefined && type.aliasSymbol !== own) {
      this.want(type.aliasSymbol)
      for (const argument of type.aliasTypeArguments ?? []) this.visitType(argument)
      return
    }
    if (type.isUnionOrIntersection()) {
      for (const member of type.types) this.visitType(member)
      return
    }
    if (type.flags & ts.TypeFlags.TypeParameter) {
      const constraint = checker.getBaseConstraintOfType(type)
      if (constraint !== undefined && constraint !== type) this.visitType(constraint)
      const fallback = checker.getDefaultFromTypeParameter(type)
      if (fallback !== undefined) this.visitType(fallback)
      return
    }
    if (type.flags & ts.TypeFlags.Conditional) {
      this.visitNodes(type)
      return
    }
    if (type.flags & (ts.TypeFlags.Index | ts.TypeFlags.IndexedAccess)) {
      for (const part of ['type', 'objectType', 'indexType']) {
        const value: unknown = Reflect.get(type, part)
        if (isType(value)) this.visitType(value)
      }
      return
    }
    if (!(type.flags & ts.TypeFlags.Object)) return
    if (objectFlags(type) & ts.ObjectFlags.Mapped) this.visitNodes(type)
    if (this.isReference(type)) {
      const target = type.target
      if (!(target.objectFlags & ts.ObjectFlags.Tuple) && target.symbol !== undefined && target !== type) {
        this.want(target.symbol)
      }
      for (const argument of checker.getTypeArguments(type)) this.visitType(argument)
      if (target !== type) return
    }
    if (objectFlags(type) & (ts.ObjectFlags.Interface | ts.ObjectFlags.Class) && type.symbol !== undefined) {
      if (own === undefined || type.symbol !== own) {
        this.want(type.symbol)
        return
      }
    }
    for (const property of checker.getPropertiesOfType(type)) this.visitType(checker.getTypeOfSymbol(property))
    for (const signature of [...type.getCallSignatures(), ...type.getConstructSignatures()]) {
      this.visitSignature(signature)
    }
    for (const info of checker.getIndexInfosOfType(type)) {
      this.visitType(info.keyType)
      this.visitType(info.type)
    }
  }

  private docs(symbol: TypeScript.Symbol, indent: string): string[] {
    const text = this.ts.displayPartsToString(symbol.getDocumentationComment(this.checker)).trim()
    const tags = symbol
      .getJsDocTags(this.checker)
      .map((tag) => `@${tag.name}${tag.text === undefined ? '' : ` ${this.ts.displayPartsToString(tag.text)}`}`)
    const lines = [...(text === '' ? [] : text.split('\n')), ...tags].map((line) => line.replaceAll('*/', '* /'))
    if (lines.length === 0) return []
    if (lines.length === 1) return [`${indent}/** ${lines[0]} */`]
    return [`${indent}/**`, ...lines.map((line) => `${indent} * ${line}`.trimEnd()), `${indent} */`]
  }

  private typeText(type: TypeScript.Type, what: string, alias = false): string {
    const flags = alias ? this.aliasFlags : this.flags
    return this.print(this.checker.typeToTypeNode(type, undefined, flags), what)
  }

  /** `(a: A): R` or `<T>(a: T): R`: a signature without its name, for a function, a method or a call signature. */
  private signatureText(signature: TypeScript.Signature, what: string): string {
    this.visitSignature(signature)
    const node = this.checker.signatureToSignatureDeclaration(
      signature,
      this.ts.SyntaxKind.CallSignature,
      undefined,
      this.flags,
    )
    return this.print(node, what).replace(/;$/u, '')
  }

  private typeParameters(parameters: readonly TypeScript.TypeParameter[] | undefined, what: string): string {
    if (parameters === undefined || parameters.length === 0) return ''
    const printed = parameters.map((parameter) => {
      this.visitType(parameter)
      return this.print(this.checker.typeParameterToDeclaration(parameter, undefined, this.flags), what)
    })
    return `<${printed.join(', ')}>`
  }

  /**
   * The key of a member as the declarations write it. A symbol key is `[Symbol.iterator]`, from the name the checker
   * gives the symbol; any other symbol is `BUILD_SOURCE_UNSUPPORTED`. A string key is the string, even `'__@iterator@8'`, which TypeScript escapes to
   * `___@iterator@8` so it never starts with `__@` as a symbol key does.
   */
  private propertyName(property: TypeScript.Symbol, what: string): string {
    const { ts, checker } = this
    if (!String(property.escapedName).startsWith('__@')) {
      const name = property.name
      return /^[\p{L}_$][\p{L}\p{N}_$]*$/u.test(name) ? name : JSON.stringify(name)
    }
    const links: unknown = Reflect.get(property, 'links')
    const nameType: unknown = typeof links === 'object' && links !== null ? Reflect.get(links, 'nameType') : undefined
    const symbol = isType(nameType) && nameType.flags & ts.TypeFlags.UniqueESSymbol ? nameType.getSymbol() : undefined
    // Only a global symbol keeps its identity under the name it prints as: a package's own symbol printed as
    // `Symbol.iterator` (through `import * as Symbol`) would bind to the global one once the imports are gone.
    if (symbol === undefined || !this.isGlobal(symbol)) {
      const key = symbol === undefined ? 'a symbol' : `the symbol \`${symbol.name}\``
      throw engineError(
        'BUILD_SOURCE_UNSUPPORTED',
        `src/index.ts exports \`${what}\`, which has a member keyed by ${key} that dist/index.d.mts cannot name; ` +
          'key it by a string or a well-known symbol such as `Symbol.iterator`',
      )
    }
    // Named from the entry file, as TypeScript names the key of an object type: `Symbol.iterator`, not `iterator`.
    const key = checker.symbolToExpression(symbol, ts.SymbolFlags.Value, this.file, this.flags)
    return `[${this.print(key, `${what}.${property.name}`)}]`
  }

  private members(type: TypeScript.Type, what: string): string[] {
    const { ts, checker } = this
    const lines: string[] = []
    for (const signature of type.getCallSignatures()) lines.push(`  ${this.signatureText(signature, what)};`)
    for (const signature of type.getConstructSignatures()) lines.push(`  new ${this.signatureText(signature, what)};`)
    for (const info of checker.getIndexInfosOfType(type)) {
      this.visitType(info.keyType)
      this.visitType(info.type)
      lines.push(`  ${this.print(checker.indexInfoToIndexSignatureDeclaration(info, undefined, this.flags), what)}`)
    }
    for (const property of checker.getPropertiesOfType(type)) {
      const name = this.propertyName(property, what)
      const declaration = property.valueDeclaration ?? property.declarations?.[0]
      const optional = property.flags & ts.SymbolFlags.Optional ? '?' : ''
      const propertyType = checker.getTypeOfSymbol(property)
      lines.push(...this.docs(property, '  '))
      if (declaration !== undefined && (ts.isMethodSignature(declaration) || ts.isMethodDeclaration(declaration))) {
        // Under `strictNullChecks` an optional method's type is its overloads or `undefined`, a union without call
        // signatures: they are read from the type without `undefined`, and `optional` keeps the `?`.
        const signatures = checker.getNonNullableType(propertyType).getCallSignatures()
        if (signatures.length === 0) failed(`cannot print the signatures of ${what}.${property.name}`)
        for (const signature of signatures) {
          lines.push(`  ${name}${optional}${this.signatureText(signature, `${what}.${property.name}`)};`)
        }
        continue
      }
      const readonly =
        declaration !== undefined && ts.getCombinedModifierFlags(declaration) & ts.ModifierFlags.Readonly
          ? 'readonly '
          : ''
      this.visitType(propertyType)
      lines.push(`  ${readonly}${name}${optional}: ${this.typeText(propertyType, `${what}.${property.name}`)};`)
    }
    return lines
  }

  /** The declaration of one symbol under `name`, from its type. */
  private declarationOf(symbol: TypeScript.Symbol, name: string): string[] {
    const { ts, checker } = this
    const lines: string[] = [...this.docs(symbol, '')]
    if (symbol.flags & (ts.SymbolFlags.Class | ts.SymbolFlags.Enum | ts.SymbolFlags.Module)) {
      failed(`\`${name}\` is a class, an enum or a namespace, which the declarations cannot hold`)
    }
    if (symbol.flags & ts.SymbolFlags.Interface) {
      const type = checker.getDeclaredTypeOfSymbol(symbol)
      const parameters = this.typeParameters(type.isClassOrInterface() ? type.typeParameters : undefined, name)
      lines.push(`interface ${name}${parameters} {`, ...this.members(type, name), '}')
    }
    if (symbol.flags & ts.SymbolFlags.TypeAlias) {
      const type = checker.getDeclaredTypeOfSymbol(symbol)
      const declaration = symbol.declarations?.find(ts.isTypeAliasDeclaration)
      const parameters = (declaration?.typeParameters ?? []).map((parameter) => checker.getTypeAtLocation(parameter))
      this.visitType(type, symbol)
      lines.push(`type ${name}${this.typeParameters(parameters, name)} = ${this.typeText(type, name, true)};`)
    }
    if (symbol.flags & ts.SymbolFlags.Function) {
      for (const signature of checker.getTypeOfSymbol(symbol).getCallSignatures()) {
        lines.push(`declare function ${name}${this.signatureText(signature, name)};`)
      }
    } else if (symbol.flags & ts.SymbolFlags.Variable) {
      const type = checker.getTypeOfSymbol(symbol)
      this.visitType(type)
      lines.push(`declare const ${name}: ${this.typeText(type, name)};`)
    } else {
      // `export default <expression>`: a value with no declaration of its own, declared as a constant of its type.
      const assignment = symbol.declarations?.find(ts.isExportAssignment)
      if (assignment !== undefined) {
        const type = checker.getTypeAtLocation(assignment.expression)
        this.visitType(type)
        lines.push(`declare const ${name}: ${this.typeText(type, name)};`)
      }
    }
    return lines
  }

  /** The text of `dist/index.d.mts`; `entry` names the entry file in messages. */
  render(entry: string): string {
    const { ts, checker } = this
    const moduleSymbol = checker.getSymbolAtLocation(this.file)
    if (moduleSymbol === undefined) failed('src/index.ts is not a module')
    const exported: [string, string][] = []
    let anonymous: TypeScript.Symbol | undefined
    for (const symbol of checker.getExportsOfModule(moduleSymbol)) {
      const target = symbol.flags & ts.SymbolFlags.Alias ? checker.getAliasedSymbol(symbol) : symbol
      if (this.isGlobal(target)) failed(`\`${symbol.name}\` re-exports a global, which the declarations cannot hold`)
      if (target.name === 'default' && symbol.name !== 'default') {
        // The bundle exports it under the new name, and the declarations would export it as `default`.
        throw engineError(
          'BUILD_SOURCE_UNSUPPORTED',
          `${entry} exports \`${symbol.name}\`, an anonymous ` +
            'default export under another name, which the declarations cannot name; give the default a name where ' +
            'it is declared',
        )
      }
      if (target.name === 'default') anonymous = target
      else {
        this.want(target, target.name)
        exported.push([target.name, symbol.name])
      }
    }
    const blocks: string[] = []
    const declareQueued = () => {
      for (let next = this.queue.shift(); next !== undefined; next = this.queue.shift()) {
        blocks.push(this.declarationOf(...next).join('\n'))
      }
    }
    declareQueued()
    if (anonymous !== undefined) {
      // An anonymous `export default` is named `default`, which no declaration can take as its name: it is declared
      // under the first of `_default`, `_default1`, ... that no other declaration has taken.
      let name = '_default'
      for (let suffix = 1; this.named.has(name); suffix++) name = `_default${suffix}`
      this.want(anonymous, name)
      exported.push([name, 'default'])
      declareQueued()
    }
    const list = exported.map(([inner, outer]) => (inner === outer ? inner : `${inner} as ${outer}`))
    return [
      '// The declarations of dist/index.mjs, written by `gpu-engine build` from src/index.ts.',
      '',
      blocks.join('\n\n'),
      '',
      `export { ${list.join(', ')} };`,
      '',
    ].join('\n')
  }
}

/**
 * Pre-emit diagnostics for the package's own files only, avoiding semantic and declaration checks on default libraries
 * and installed packages (`node_modules`) that would be discarded immediately.
 */
function ownDiagnostics(ts: Ts, program: TypeScript.Program, dir: string): readonly TypeScript.Diagnostic[] {
  const options = program.getCompilerOptions()
  const emitDeclarations = options.declaration === true || options.composite === true
  const ownFiles = program.getSourceFiles().filter((source) => isOwnFile(dir, source.fileName))
  const diagnostics: TypeScript.Diagnostic[] = [
    ...program.getConfigFileParsingDiagnostics(),
    ...program.getOptionsDiagnostics(),
    ...program.getGlobalDiagnostics(),
  ]
  for (const source of ownFiles) {
    diagnostics.push(...program.getSyntacticDiagnostics(source))
    diagnostics.push(...program.getSemanticDiagnostics(source))
    if (emitDeclarations) diagnostics.push(...program.getDeclarationDiagnostics(source))
  }
  return ts.sortAndDeduplicateDiagnostics(
    diagnostics.filter((diagnostic) => diagnostic.file === undefined || isOwnFile(dir, diagnostic.file.fileName)),
  )
}

/**
 * The declarations of `entry` as one file that imports nothing. Throws `BUILD_TYPES_FAILED` without TypeScript, on a
 * type error in the package's own files, or for a class, an enum or a namespace, and `BUILD_SOURCE_UNSUPPORTED` when
 * the file it wrote does not typecheck.
 */
export function declarations(entry: string, dir: string): string {
  const ts = loadTypeScript(dir)
  if (ts === undefined) failed('no `typescript` is installed in the package or next to gpu-engine')
  const program = ts.createProgram([entry], compilerOptions(ts, dir))
  const problems = ownDiagnostics(ts, program, dir)
  const [first] = problems
  if (first !== undefined) {
    failed(`${problems.length} type error(s) in the package; the first: ${describe(ts, dir, first)}`)
  }
  const file = program.getSourceFile(entry)
  if (file === undefined) failed(`TypeScript did not load ${entry}`)
  const text = new Printer(ts, program, file).render(relative(dir, entry).split(sep).join('/'))
  checkDeclarations(ts, dir, text, program)
  return text
}

/**
 * How an app checks the declarations: `strict`, `skipLibCheck: false`, and no types but the standard library's.
 * `skipDefaultLibCheck: true` avoids re-checking TypeScript's own built-in `lib.*.d.ts` files while still checking
 * `dist/index.d.mts` itself under `skipLibCheck: false`.
 */
const APP_OPTIONS = {
  target: 'es2023',
  lib: ['es2023', 'dom'],
  module: 'nodenext',
  moduleResolution: 'nodenext',
  strict: true,
  exactOptionalPropertyTypes: true,
  skipDefaultLibCheck: true,
  skipLibCheck: false,
  noEmit: true,
  types: [],
}

/**
 * Typechecks `text` on its own, as an app that installs the package would. A type the printer wrote by a name it did
 * not declare, such as `typeof` a value the package does not export, is `BUILD_SOURCE_UNSUPPORTED`: the file must
 * always typecheck, so a form it cannot declare stops the build.
 */
export function checkDeclarations(ts: Ts, dir: string, text: string, sourceProgram?: TypeScript.Program): void {
  const name = join(dir, 'dist', 'index.d.mts')
  const { options } = ts.convertCompilerOptionsFromJson(APP_OPTIONS, dir)
  const base = ts.createCompilerHost(options)
  const libs = new Map<string, TypeScript.SourceFile>()
  if (sourceProgram !== undefined) {
    for (const source of sourceProgram.getSourceFiles()) {
      if (sourceProgram.isSourceFileDefaultLibrary(source)) {
        libs.set(base.getCanonicalFileName(source.fileName), source)
      }
    }
  }
  const host: TypeScript.CompilerHost = {
    ...base,
    getSourceFile: (file, language, ...rest) =>
      file === name
        ? ts.createSourceFile(file, text, language)
        : (libs.get(base.getCanonicalFileName(file)) ?? base.getSourceFile(file, language, ...rest)),
    fileExists: (file) => file === name || base.fileExists(file),
    readFile: (file) => (file === name ? text : base.readFile(file)),
  }
  const program = ts.createProgram([name], options, host)
  const [first, ...rest] = ts.getPreEmitDiagnostics(program)
  if (first === undefined) return
  throw engineError(
    'BUILD_SOURCE_UNSUPPORTED',
    `src/index.ts exports a type that dist/index.d.mts cannot declare, so the file would not typecheck ` +
      `(${rest.length + 1} error(s); the first: ${describe(ts, dir, first)})`,
  )
}
