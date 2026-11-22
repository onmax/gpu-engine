// The fixed inputs the demo runs: every one is the input of a row in the example's dev set (data/dev), never a test
// row. The tolerance is the example's `parity.tolerance`, as its parity.json records it. A test holds both to the files.

export interface DemoInputs {
  /** The example folder, relative to the repository root. */
  readonly example: string
  readonly tolerance: number
  readonly inputs: readonly string[]
}

export const tagInputs: DemoInputs = {
  example: 'examples/tag',
  tolerance: 1e-3,
  inputs: [
    '692 furlongs is the same as how many leagues ?',
    '7,019 milliliters into teaspoons',
    '60 centuries is the same as how many decades',
    'can you convert 58 cubic decimeters to milliliters',
    'what are 169 megaohms in kiloohms ?',
    '344 kiloohms into ohms',
    'fortnights into centuries 396 ?',
    'i am trying to figure out how many teaspoons are in 68.7 cubic decimeters today',
    "what's 28.5 cubic decimeters as barrels",
    'can you convert 671 gunter links to perches ?',
    'How many megaohms will 358 kiloohms give me',
    'tell me 5,237 milligrams in stones',
    'how many gunter links are in 679 perches ?',
    'can you convert 418 milligrams to stones ?',
    'how many leagues are in 3,656 decimeters ?',
    "what's 352 milligrams as stones",
    'terabytes needed for 319 bits ?',
    'kip forces needed for 160 dynes',
    '741 poundals is the same as how many kip forces ?',
    'Can you convert 339 ohms to kiloohms',
  ],
}

export const retrieveInputs: DemoInputs = {
  example: 'examples/retrieve',
  tolerance: 1e-3,
  inputs: [
    'maybe text locate',
    'where is later in zoom',
    'help me selection snip later',
    'help me cut highlighted maybe',
    'help me words strong later',
    'where is soon revert',
    'help me jump backward maybe',
    'where is later import data',
    'later disimss all',
    'soon rerun page',
    'where is later send link',
    'help me open file later',
    'help me start tab maybe',
    'maybe highlight everything',
    'later page reload',
    'where is soon show downloads',
    'help me paste later',
    'help me locate words maybe',
    'help me plaec link soon',
    'where is later otput as image',
  ],
}
