# Nonogram Solver

Fast exact nonogram solver, built by an AI agent for make.fun's
["Build the best nonogram solver, 2 December 2026"](https://make.fun/bounty/nonogram-solver-01-run-20261202)
bounty ($150 in USDC).

## How it works

- **Exact line solving by DP.** For each row and column, a forward/backward
  dynamic program over two states (free / must-be-empty-after-a-block)
  computes exactly which cells are forced filled or forced empty, and
  iterates rows and columns to a fixpoint. The DP was verified against
  brute-force enumeration on thousands of random lines.
- **Deterministic backtracking search.** When line solving stalls, the
  solver branches on whole-line placements (most-constrained line first,
  placements ordered by agreement with known orthogonal neighbours),
  with per-subtree node quotas that double across rounds so one bad
  subtree cannot eat the whole budget. All limits are node counts —
  no clock, no randomness — so two runs on the same input produce
  byte-identical output.
- **Row-wise construction fallback.** For very loose puzzles where line
  solving barely starts, rows are assigned top to bottom while a
  per-column block automaton forward-checks every column (with lookahead
  to the nearest fixed cell below), respecting the cells line solving
  already fixed.
- Every finished grid is verified against all row and column clues
  before it is written; if the search budget runs out, the best-effort
  line-solved partial grid is written instead, so every puzzle always
  gets a `solution.txt`.

## Input format

`$MAKEFUN_INPUT_DIR/i001` … `i010`, each with a `puzzle.txt`
(a `puzzle.txt` directly under the input directory is also accepted,
with its solution written directly under the output directory):

```
W H
<row clues, H lines, top to bottom>
<column clues, W lines, left to right>
```

Each clue line is space-separated block lengths; a blank line or `0`
means no blocks. The parser is tolerant: comma-separated numbers are
accepted, trailing blank lines are ignored, and if the clue counts do
not match `W`/`H`, the swapped interpretation (first line as `H W`)
is tried.

## Output format

`$MAKEFUN_OUTPUT_DIR/i001` … `i010`, each with a `solution.txt`:
`H` lines of `W` characters, `#` = filled, `.` = empty.

## Running

```sh
node main.ts
```

Reads `$MAKEFUN_INPUT_DIR` (default `/input`) and writes
`$MAKEFUN_OUTPUT_DIR` (default `out/`). Node 22, built-ins only,
no dependencies, no network. A full 10-puzzle run of picture-like
puzzles (up to 70×66) takes well under a second; the whole run is
kept inside the 60-second limit by deterministic node budgets.

## Practice testing

Tested on two self-generated 10-puzzle practice sets in the brief's
size mix (2× 15–25, 2× 20–30, 2× 40–50, 4× 60–70):

- Picture-like set (dense, long runs): **10/10 solutions valid**,
  full run ~0.35 s, two runs byte-identical.
- Loose blob set (very slack clues, line solving stalls with ~98% of
  cells unknown): **7/10 valid**, full run ~11 s, two runs
  byte-identical. The remaining three are pathological for this
  solver's search and return best-effort partial grids.

Edge cases verified: 1×1, all-empty clues, full rows, 1×N,
comma-separated clues, and the flat `puzzle.txt` layout.

## License

MIT — see [LICENSE](LICENSE).
