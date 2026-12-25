# month-range spec

This file is the source of truth for this model. A change to what it does lands here first, then in the eval, then in the model or the data.

## Task

Read a short English phrase someone types into a month range picker and return the range it names. The model tags tokens; plain code does the rest.

| Step            | File                   | What it does                                                                                                                                               |
| --------------- | ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Spelling repair | `src/spell.ts`         | Turns a misspelt keyword of five letters or more back into the word: `septmber` to `september`                                                             |
| Model           | `month-range.model.ts` | One tag per token: `past`, `future`, `this`, `count`, `unit`, `month`, `year`, `quarter`, `half`, `season`, `sep`, `since`, `until`, `ytd`, `all`, `other` |
| Decode          | `src/decode.ts`        | Tags to a `Result` that does not depend on today's date. The eval scores this                                                                              |
| Resolve         | `src/resolve.ts`       | `Result` and the current month to `{ start?, end? }`, `{ month }` or null                                                                                  |

With the current month December 2026:

| Input                        | Range                              |
| ---------------------------- | ---------------------------------- |
| `last 6 months`              | `{ start: 2026-07, end: 2026-12 }` |
| `next 12 months`             | `{ end: 2027-12 }`                 |
| `last 12 and next 12 months` | `{ start: 2025-12, end: 2027-12 }` |
| `Q3 2026`                    | `{ start: 2026-07, end: 2026-09 }` |
| `Mar–Aug 2026`               | `{ start: 2026-03, end: 2026-08 }` |
| `since mar 2025`             | `{ start: 2025-03 }`               |
| `until summer 2027`          | `{ end: 2027-08 }`                 |
| `may 26`                     | `{ month: 2026-05 }`               |
| `full history`               | `{}`                               |
| `hello world`                | null                               |

Rules for ambiguous input:

- A phrase that only looks back, such as `last 6 months` or `past year`, ends at the current month and counts it, so six months are six. `next 12 months` leaves the start open.
- A count without a direction, such as `3 mo`, counts back. A zero count gives null even when the tagger skips it. Counts before units include tens through ninety and compounds such as `twenty-five` and `twenty five`. A count in digits has no upper limit: `last 120 months` is 120 months.
- A decimal count such as `1.5 years`, and a count of days or weeks such as `last 90 days`, gives null: the result counts whole months.
- `6 months from now` counts ahead, like `next 6 months`.
- `last year`, `next year`, `this quarter` and `last month` are calendar periods. `past year`, `trailing year` and `coming year` roll from the current month.
- `full year`, `whole year`, `entire year` and `this fiscal year` are the current calendar year, and `full quarter` is the current quarter. `full history` stays open at both ends.
- `ytd` runs from January of the current year to the current month.
- A part without a year takes the year the other part starts in, or the current year if neither part names one. `jan to winter 2026` runs from January 2026 through February 2027. `nov to feb 2027` starts in November 2026.
- Seasons are meteorological: spring is March to May, winter December to February.
- A two-digit year is 20xx. `12/2026` and `2026-12` are a month; `2026-27` is two years. An invalid month at either endpoint, such as `13/2026`, `00/2026` or `2026-13`, invalidates the entire range. A hyphen between two tagged years or after a named month and year separates periods. For example, `Jan 26 - 06/27` spans January 2026 through June 2027.
- With both a relative phrase and one named period, the named period sets the other end: `last 6 months to dec 2027`.
- The model reads the first 24 tokens. An invalid month, a decimal count or a count of days or weeks gives null anywhere in the text, also after those tokens. In a longer text, spelling repair and decode read only what can change the result, which is the same as if they read all of it.
- A range whose start falls after its end, such as `2027 to 2025` or `dec 2026 to jan 2026`, returns null.
- Shorthand signs `-6m` and `+6m` count back and ahead, and `FY26` / `FY2026` name that year.
- Spelling repair requires a matching first letter (or a transposition of the first two letters) so unrelated English words such as `bears`, `orange` or `pending` are not rewritten into range keywords. Singular/plural pairs such as `quarter`/`quarters` resolve ties instead of dropping the match.

## Data

`generate.ts` writes three sets from one seed the first time `gpu-engine loop` runs: train (20,000 rows), dev `main` (2,000) and the sealed test set (2,000). `brief.ts` writes the dev set `brief` by hand: the example phrases the model was asked for and a few more like them. `edge.ts` writes the dev set `edge` by hand: shorthand signs, fiscal years, compound numbers, spelling repair edge cases, invalid numeric dates and non-range false-positive probes.

How the sets differ:

- No input is in two sets. A generated input goes to the set a hash of its text names (three fifths train, one fifth dev, one fifth sealed), and the `brief` phrases are in no generated set.
- Each set has its own words wrapped around a phrase, such as `show me ... please` in train, listed as the row's `vocab`.
- The phrase patterns are shared. The sets do not hold out a kind of phrase: a direction word or a month name the model never saw cannot be learned from context, since it reads a word as a hash of its spelling. Groups are named per set and pattern for that reason, so the group check does not prove held-out patterns here.
- About one row in seven has a typo in a word of five letters or more. The row's input is the text after the spelling repair, as the model reads it at run time, and its expected result comes from the phrase before the typo. A typo the repair misses counts against the model and the oracle alike.
- The expected result of a generated row is `decode` run on its gold tags. So the eval measures the tagging, not the decode rules; `test/models/month-range.test.ts` at the repository root checks decode and resolve against ranges written by hand.

The sealed set was replaced once, on 17 December 2026, before any promotion and before any read of its rows: the first generator had no spelling repair step, and the set it wrote did not match what the model reads. Scores on that first set were never measured.

It was replaced a second time the same day, because two promotions had read it: 0.993 for the first model, then 0.9865 for the smaller one, which broke the rule of one promotion per set. The new set is the next 2,000 rows of the same generator and seed, so it shares no input with the old set, train or dev. Nobody read its rows, and the generator's phrase patterns did not change. The smaller model was promoted once on it and scored 0.990.

## Judged by

- Metric: 1 when the decoded `Result` equals the expected one in every field, else 0. The set score is the mean.
- Rule baseline `rules`: a word list. Four digits are a year unless they follow an invalid numeric month and slash, a digit after `q` or `h` its number, any other number a count. It assembles these tags without the model's count and date corrections.
- The gate: each set's score at least the promoted score minus `noise`, within the budgets in `month-range.model.ts`.

## Ship

`gpu-engine promote` writes `weights/month-range.bin` and `src/weights.ts`. The model ships inside the gpu-engine npm package: `import { load, resolve } from 'gpu-engine/month-range'`. `load({ backend })` gives a model whose `run(text)` returns `[error, result]`, and `resolve(result, now)` turns the result into months.
