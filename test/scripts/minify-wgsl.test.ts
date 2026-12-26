import { describe, expect, it } from 'vite-plus/test'
import { minifyWgsl, minifyWgslTemplates } from '../../scripts/minify-wgsl.ts'

describe('minifyWgsl', () => {
  it('strips comments, blank lines, indentation and redundant spaces while keeping line breaks and word boundaries', () => {
    const input = `
// Leading comment
const SIZE: u32 = 16u;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  // Inside body
  let index = id.x;
  if (index >= SIZE) {
    return;
  }
  var z = weights[index] + 1.0; // trailing comment
}
`
    expect(minifyWgsl(input)).toBe(
      [
        'const SIZE:u32=16u;',
        '@compute@workgroup_size(64)',
        'fn main(@builtin(global_invocation_id)id:vec3<u32>){',
        'let index=id.x;',
        'if(index>=SIZE){',
        'return;',
        '}',
        'var z=weights[index]+1.0;',
        '}',
      ].join('\n'),
    )
  })

  it('preserves spaces that would otherwise merge tokens or start a comment', () => {
    expect(minifyWgsl('let x = a - -b;\nlet y = a + +b;\nlet z = a / *p;')).toBe(
      'let x=a- -b;\nlet y=a+ +b;\nlet z=a/ *p;',
    )
  })
})

describe('minifyWgslTemplates', () => {
  it('minifies only /* wgsl */ tagged templates and preserves interpolations', () => {
    const source = [
      'const msg = `keep   this\n\n  exact`;',
      'const code = /* wgsl */ `',
      '  // drop comment',
      '  const N: u32 = ${count}u;',
      '  let x = ${fn({ a: `nested ${1}` })};',
      '`;',
    ].join('\n')
    expect(minifyWgslTemplates(source)).toBe(
      [
        'const msg = `keep   this\n\n  exact`;',
        'const code = `const N:u32=${count}u;',
        'let x=${fn({ a: `nested ${1}` })};`;',
      ].join('\n'),
    )
  })
})
