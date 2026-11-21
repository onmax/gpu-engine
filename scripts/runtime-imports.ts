import ts from 'typescript'

/** Every module specifier a file loads at run time. `import type` and `export type` are erased and skipped. */
export function runtimeSpecifiers(fileName: string, text: string): string[] {
  const file = ts.createSourceFile(fileName, text, ts.ScriptTarget.Latest, true)
  const found: string[] = []
  const literal = (node: ts.Node | undefined, site: ts.Node): void => {
    if (node !== undefined && ts.isStringLiteralLike(node)) {
      found.push(node.text)
    } else {
      const { line, character } = file.getLineAndCharacterOfPosition(site.getStart(file))
      throw new Error(`${fileName}:${line + 1}:${character + 1} uses a non-literal module specifier`)
    }
  }
  const visit = (node: ts.Node): void => {
    if (ts.isImportDeclaration(node)) {
      if (node.importClause?.isTypeOnly !== true) literal(node.moduleSpecifier, node)
    } else if (ts.isExportDeclaration(node)) {
      if (!node.isTypeOnly && node.moduleSpecifier !== undefined) literal(node.moduleSpecifier, node)
    } else if (ts.isImportEqualsDeclaration(node)) {
      if (!node.isTypeOnly && ts.isExternalModuleReference(node.moduleReference))
        literal(node.moduleReference.expression, node)
    } else if (ts.isCallExpression(node)) {
      const dynamic = node.expression.kind === ts.SyntaxKind.ImportKeyword
      const required = ts.isIdentifier(node.expression) && node.expression.text === 'require'
      if (dynamic || required) literal(node.arguments[0], node)
    }
    ts.forEachChild(node, visit)
  }
  visit(file)
  return found
}
