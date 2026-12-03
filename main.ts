// Nonogram solver entry for make.fun — "Build the best nonogram solver,
// 2 December 2026" (nonogram-solver-01-run-20261202).
//
// Reads $MAKEFUN_INPUT_DIR/i001..i010/puzzle.txt (fallback: puzzle.txt
// directly under the input dir) and writes
// $MAKEFUN_OUTPUT_DIR/i001..i010/solution.txt ('#' filled, '.' empty).
//
// Solver: exact line solving by DP (forward/backward feasibility, forced
// cells by intersection) iterated to a fixpoint, plus deterministic
// backtracking over whole-line placements when line solving stalls.
// All search limits are node-count budgets only — no clock, no randomness
// — so two runs on the same input produce byte-identical output.
// Node built-ins only. Node 22 type-stripping: erasable syntax only.
import * as fs from "node:fs";
import * as path from "node:path";

const inputDir: string = process.env.MAKEFUN_INPUT_DIR || "/input";
const outputDir: string = process.env.MAKEFUN_OUTPUT_DIR || "out/";

// Deterministic node budgets (a "node" is one line-placement branch).
// Per-puzzle cap so one hard puzzle cannot starve the rest.
const NODES_PER_PUZZLE: number = 12000;
// Global caps across all 10 puzzles (deterministic node counts, never
// wall-clock): they bound the total run well inside the 60s wall even
// on a slower grader CPU, since one search node costs ~1-3ms here.
const GLOBAL_SEARCH_LIMIT: number = 12000;
const GLOBAL_CONSTRUCT_LIMIT: number = 20000;
let globalSearchNodes: number = 0;
let globalConstructNodes: number = 0;
const COUNT_CAP: number = 200;

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

type Clues = number[][];

interface Puzzle {
  w: number;
  h: number;
  rows: Clues;
  cols: Clues;
}

function parseClueLine(line: string): number[] {
  const t: string = line.trim();
  if (t === "" || t === "0") return [];
  const parts: string[] = t.split(/[,\s]+/).filter((s: string): boolean => s.length > 0);
  const out: number[] = [];
  for (const p of parts) {
    const v: number = parseInt(p, 10);
    if (!Number.isNaN(v) && v > 0) out.push(v);
  }
  return out;
}

function tryParse(w: number, h: number, lines: string[]): Puzzle | null {
  if (lines.length < h + w) return null;
  const rows: Clues = [];
  const cols: Clues = [];
  for (let i = 0; i < h; i++) rows.push(parseClueLine(lines[i]));
  for (let j = 0; j < w; j++) cols.push(parseClueLine(lines[h + j]));
  // Sanity: every block must fit its line.
  for (const c of rows) {
    let need: number = 0;
    for (const b of c) need += b + 1;
    if (c.length > 0 && need - 1 > w) return null;
  }
  for (const c of cols) {
    let need: number = 0;
    for (const b of c) need += b + 1;
    if (c.length > 0 && need - 1 > h) return null;
  }
  return { w, h, rows, cols };
}

function parsePuzzle(text: string): Puzzle {
  const rawLines: string[] = text.split(/\r?\n/);
  // Drop trailing blank lines (they carry no clue).
  while (rawLines.length > 0 && rawLines[rawLines.length - 1].trim() === "") rawLines.pop();
  if (rawLines.length === 0) throw new Error("empty puzzle.txt");
  const first: string[] = rawLines[0].trim().split(/[,\s]+/).filter((s: string): boolean => s.length > 0);
  if (first.length < 2) throw new Error("bad puzzle header");
  const a: number = parseInt(first[0], 10);
  const b: number = parseInt(first[1], 10);
  const rest: string[] = rawLines.slice(1);
  const normal: Puzzle | null = tryParse(a, b, rest);
  if (normal !== null) return normal;
  const swapped: Puzzle | null = tryParse(b, a, rest);
  if (swapped !== null) return swapped;
  // Last resort: accept the stated dimensions even if a block looks long.
  const rows: Clues = [];
  const cols: Clues = [];
  for (let i = 0; i < b; i++) rows.push(parseClueLine(rest[i] || ""));
  for (let j = 0; j < a; j++) cols.push(parseClueLine(rest[b + j] || ""));
  return { w: a, h: b, rows, cols };
}

// ---------------------------------------------------------------------------
// Line solver (DP, exact)
// ---------------------------------------------------------------------------
//
// grid cells: -1 unknown, 0 empty, 1 filled. A line is a view over the grid.
// Two DP states are needed because a block consumes its following
// separator cell: prefFree[i][k] = prefix [0,i) satisfiable with the
// first k clues and cell i free to start a block or stay empty;
// prefNeed[i][k] = prefix [0,i) satisfiable with k clues, the k-th block
// ending exactly at i, so cell i MUST be empty (the separator).
// suffFree / suffNeed are the mirror images over the suffix [i,n).
// A cell is forced filled iff it is filled in every feasible placement,
// forced empty iff it is empty in every feasible placement.

interface LineResult {
  feasible: boolean;
  forced: Int8Array; // -1 unknown, 0 empty, 1 filled (per cell)
}

// Shared scratch buffers for the line DPs (single-threaded, reused
// across calls to avoid per-line allocations on the hot path).
let dpStride: number = 0;
let dpPrefFree: Uint8Array = new Uint8Array(0);
let dpPrefNeed: Uint8Array = new Uint8Array(0);
let dpSuffFree: Uint8Array = new Uint8Array(0);
let dpSuffNeed: Uint8Array = new Uint8Array(0);
let dpWaysFree: Int32Array = new Int32Array(0);
let dpWaysNeed: Int32Array = new Int32Array(0);

function ensureDp(n: number, m: number): void {
  const need: number = (n + 1) * (m + 1);
  if (dpStride < m + 1 || dpPrefFree.length < need) {
    const size: number = (n + 1) * (m + 1);
    dpPrefFree = new Uint8Array(size);
    dpPrefNeed = new Uint8Array(size);
    dpSuffFree = new Uint8Array(size);
    dpSuffNeed = new Uint8Array(size);
    dpWaysFree = new Int32Array(size);
    dpWaysNeed = new Int32Array(size);
    dpStride = m + 1;
  }
}

function solveLine(known: Int8Array, clues: number[]): LineResult {
  const n: number = known.length;
  const m: number = clues.length;
  // Fast path: a fully-known line needs no DP, just a clue check.
  let hasUnknown: boolean = false;
  for (let i = 0; i < n; i++) if (known[i] === -1) { hasUnknown = true; break; }
  if (!hasUnknown) {
    return lineMatches(known, clues)
      ? { feasible: true, forced: Int8Array.from(known) }
      : { feasible: false, forced: new Int8Array(n).fill(-1) };
  }
  // Prefix counts of known-empty for O(1) block checks.
  const emptyPref: Int32Array = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (known[i] === 0 ? 1 : 0);
  const blockOk = (s: number, len: number): boolean =>
    emptyPref[s + len] - emptyPref[s] === 0;

  ensureDp(n, m);
  const stride: number = m + 1;
  const size: number = (n + 1) * stride;
  const prefFree: Uint8Array = dpPrefFree;
  const prefNeed: Uint8Array = dpPrefNeed;
  const suffFree: Uint8Array = dpSuffFree;
  const suffNeed: Uint8Array = dpSuffNeed;
  prefFree.fill(0, 0, size);
  prefNeed.fill(0, 0, size);
  suffFree.fill(0, 0, size);
  suffNeed.fill(0, 0, size);
  const at = (pos: number, k: number): number => pos * stride + k;
  prefFree[at(0, 0)] = 1;
  for (let pos = 0; pos < n; pos++) {
    for (let k = 0; k <= m; k++) {
      if (prefFree[at(pos, k)]) {
        if (known[pos] !== 1) prefFree[at(pos + 1, k)] = 1;
        if (k < m) {
          const len: number = clues[k];
          const end: number = pos + len;
          if (end <= n && blockOk(pos, len)) {
            if (end === n) prefFree[at(end, k + 1)] = 1;
            else prefNeed[at(end, k + 1)] = 1;
          }
        }
      }
      if (prefNeed[at(pos, k)] && known[pos] !== 1) {
        prefFree[at(pos + 1, k)] = 1;
      }
    }
  }
  suffFree[at(n, m)] = 1;
  suffNeed[at(n, m)] = 1;
  for (let pos = n - 1; pos >= 0; pos--) {
    for (let k = 0; k <= m; k++) {
      suffNeed[at(pos, k)] = known[pos] !== 1 && suffFree[at(pos + 1, k)] ? 1 : 0;
      let ok: boolean = false;
      if (k === m) {
        ok = known[pos] !== 1 && suffFree[at(pos + 1, k)] === 1;
      } else {
        if (known[pos] !== 1 && suffFree[at(pos + 1, k)] === 1) ok = true;
        if (!ok) {
          const len: number = clues[k];
          const end: number = pos + len;
          if (end <= n && blockOk(pos, len)) {
            if (end === n) ok = k + 1 === m;
            else if (suffNeed[at(end, k + 1)] === 1) ok = true;
          }
        }
      }
      suffFree[at(pos, k)] = ok ? 1 : 0;
    }
  }
  if (!prefFree[at(n, m)]) return { feasible: false, forced: new Int8Array(n).fill(-1) };

  const forced: Int8Array = new Int8Array(n).fill(-1);
  const fillDiff: Int32Array = new Int32Array(n + 1);
  for (let k = 0; k < m; k++) {
    const len: number = clues[k];
    for (let s = 0; s + len <= n; s++) {
      if (!prefFree[at(s, k)]) continue;
      if (!blockOk(s, len)) continue;
      const end: number = s + len;
      let afterOk: boolean = false;
      if (end === n) afterOk = k + 1 === m;
      else afterOk = suffNeed[at(end, k + 1)] === 1;
      if (!afterOk) continue;
      fillDiff[s] += 1;
      fillDiff[end] -= 1;
    }
  }
  let running: number = 0;
  for (let j = 0; j < n; j++) {
    running += fillDiff[j];
    const canFill: boolean = running > 0;
    let canEmpty: boolean = false;
    if (known[j] !== 1) {
      for (let k = 0; k <= m; k++) {
        if ((prefFree[at(j, k)] === 1 || prefNeed[at(j, k)] === 1) && suffFree[at(j + 1, k)] === 1) {
          canEmpty = true;
          break;
        }
      }
    }
    if (canFill && !canEmpty) forced[j] = 1;
    else if (!canFill && canEmpty) forced[j] = 0;
    else if (!canFill && !canEmpty) forced[j] = known[j];
  }
  return { feasible: true, forced };
}

// Count feasible placements of a line, capped at cap+1 (deterministic).
// Two states, mirroring solveLine: waysFree[pos][k] = ways to fill suffix
// [pos,n) with clues k..m-1 when cell pos is free; waysNeed[pos][k] =
// same when cell pos must be empty (it separates the previous block).
function countPlacements(known: Int8Array, clues: number[], cap: number): number {
  const n: number = known.length;
  const m: number = clues.length;
  const emptyPref: Int32Array = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (known[i] === 0 ? 1 : 0);
  ensureDp(n, m);
  const stride: number = m + 1;
  const size: number = (n + 1) * stride;
  const waysFree: Int32Array = dpWaysFree;
  const waysNeed: Int32Array = dpWaysNeed;
  waysFree.fill(0, 0, size);
  waysNeed.fill(0, 0, size);
  const at = (pos: number, k: number): number => pos * stride + k;
  waysFree[at(n, m)] = 1;
  waysNeed[at(n, m)] = 1;
  for (let pos = n - 1; pos >= 0; pos--) {
    for (let k = 0; k <= m; k++) {
      waysNeed[at(pos, k)] = known[pos] !== 1 ? waysFree[at(pos + 1, k)] : 0;
      let total: number = 0;
      if (k === m) {
        if (known[pos] !== 1) total += waysFree[at(pos + 1, k)];
      } else {
        if (known[pos] !== 1) total += waysFree[at(pos + 1, k)];
        const len: number = clues[k];
        const end: number = pos + len;
        if (end <= n && emptyPref[end] - emptyPref[pos] === 0) {
          if (end === n) total += k + 1 === m ? 1 : 0;
          else total += waysNeed[at(end, k + 1)];
        }
      }
      waysFree[at(pos, k)] = total > cap ? cap + 1 : total;
      if (waysNeed[at(pos, k)] > cap) waysNeed[at(pos, k)] = cap + 1;
    }
  }
  return waysFree[at(0, 0)];
}

// Enumerate all placements of a line consistent with known cells, in a
// fixed order (empty cell tried before starting a block at each step).
// Caller must cap the count first; enumeration is bounded by that count.
function enumeratePlacements(known: Int8Array, clues: number[]): Int8Array[] {
  const n: number = known.length;
  const m: number = clues.length;
  const out: Int8Array[] = [];
  const cur: Int8Array = new Int8Array(n).fill(0);
  const rec = (pos: number, k: number): void => {
    if (k === m) {
      for (let i = pos; i < n; i++) {
        if (known[i] === 1) return;
        cur[i] = 0;
      }
      out.push(Int8Array.from(cur));
      return;
    }
    if (pos >= n) return;
    // Option 1: cell pos empty.
    if (known[pos] !== 1) {
      cur[pos] = 0;
      rec(pos + 1, k);
    }
    // Option 2: place block k at pos.
    const len: number = clues[k];
    const end: number = pos + len;
    if (end <= n) {
      let ok: boolean = true;
      for (let i = pos; i < end; i++) if (known[i] === 0) { ok = false; break; }
      if (ok && (end === n || known[end] !== 1)) {
        for (let i = pos; i < end; i++) cur[i] = 1;
        if (end < n) cur[end] = 0;
        rec(end === n ? end : end + 1, k + 1);
        for (let i = pos; i < end; i++) cur[i] = 0;
      }
    }
  };
  rec(0, 0);
  return out;
}

// ---------------------------------------------------------------------------
// Grid + propagation
// ---------------------------------------------------------------------------

type Grid = Int8Array; // length w*h, row-major, -1/0/1

function getLine(grid: Grid, w: number, h: number, isRow: boolean, idx: number): Int8Array {
  const len: number = isRow ? w : h;
  const line: Int8Array = new Int8Array(len);
  for (let i = 0; i < len; i++) line[i] = isRow ? grid[idx * w + i] : grid[i * w + idx];
  return line;
}

function setLine(grid: Grid, w: number, isRow: boolean, idx: number, line: Int8Array): void {
  for (let i = 0; i < line.length; i++) {
    if (isRow) grid[idx * w + i] = line[i];
    else grid[i * w + idx] = line[i];
  }
}

// Propagate line solving to a fixpoint. `queue` holds [isRow, idx] pairs
// to (re)check; on entry it should list every line. Returns false on
// contradiction, true otherwise. Mutates grid in place.
function propagate(grid: Grid, p: Puzzle, queue: Array<[boolean, number]>): boolean {
  const inQueue: boolean[][] = [
    new Array<boolean>(p.h).fill(false),
    new Array<boolean>(p.w).fill(false),
  ];
  const push = (isRow: boolean, idx: number): void => {
    const arr: boolean[] = inQueue[isRow ? 0 : 1];
    if (!arr[idx]) {
      arr[idx] = true;
      queue.push([isRow, idx]);
    }
  };
  for (const item of queue) inQueue[item[0] ? 0 : 1][item[1]] = true;
  let head: number = 0;
  while (head < queue.length) {
    const item: [boolean, number] = queue[head++];
    const [isRow, idx] = item;
    inQueue[isRow ? 0 : 1][idx] = false;
    const clues: number[] = isRow ? p.rows[idx] : p.cols[idx];
    const known: Int8Array = getLine(grid, p.w, p.h, isRow, idx);
    const res: LineResult = solveLine(known, clues);
    if (!res.feasible) return false;
    for (let i = 0; i < known.length; i++) {
      if (known[i] === -1 && res.forced[i] !== -1) {
        if (isRow) grid[idx * p.w + i] = res.forced[i];
        else grid[i * p.w + idx] = res.forced[i];
        // Only the orthogonal line through this newly-fixed cell can
        // deduce more; re-queue just that one.
        if (isRow) push(false, i);
        else push(true, i);
      } else if (known[i] !== -1 && res.forced[i] !== -1 && known[i] !== res.forced[i]) {
        return false;
      }
    }
  }
  return true;
}

function allLinesQueue(p: Puzzle): Array<[boolean, number]> {
  const q: Array<[boolean, number]> = [];
  for (let r = 0; r < p.h; r++) q.push([true, r]);
  for (let c = 0; c < p.w; c++) q.push([false, c]);
  return q;
}

function isSolved(grid: Grid): boolean {
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) return false;
  return true;
}

function countUnknown(grid: Grid): number {
  let n: number = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) n++;
  return n;
}

// Verify a completed grid against every clue.
function lineMatches(line: Int8Array, clues: number[]): boolean {
  const blocks: number[] = [];
  let run: number = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === 1) run++;
    else if (run > 0) {
      blocks.push(run);
      run = 0;
    }
  }
  if (run > 0) blocks.push(run);
  if (blocks.length !== clues.length) return false;
  for (let i = 0; i < blocks.length; i++) if (blocks[i] !== clues[i]) return false;
  return true;
}

function gridValid(grid: Grid, p: Puzzle): boolean {
  for (let r = 0; r < p.h; r++) {
    if (!lineMatches(getLine(grid, p.w, p.h, true, r), p.rows[r])) return false;
  }
  for (let c = 0; c < p.w; c++) {
    if (!lineMatches(getLine(grid, p.w, p.h, false, c), p.cols[c])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------

interface SearchState {
  nodes: number;
  budget: number;
}

// Search returns 1 = solution found (grid filled), 0 = subtree proved
// to have no solution, -1 = aborted (node quota for this subtree hit).
// Each call may spend at most subtreeQuota nodes below its entry point;
// the quota doubles across rounds at the top level, so one bad subtree
// cannot eat the whole budget and a later round explores deeper.
function search(grid: Grid, p: Puzzle, st: SearchState, deadline: number, subtreeQuota: number): number {
  if (globalSearchNodes >= GLOBAL_SEARCH_LIMIT) return -1;
  if (st.nodes >= st.budget || st.nodes >= deadline) return -1;
  const myEnd: number = Math.min(deadline, st.nodes + subtreeQuota);
  if (isSolved(grid)) return gridValid(grid, p) ? 1 : 0;
  // Pick a branching line: among lines with unknowns, take the ones with
  // the fewest unknowns, score them by placement count, branch on the
  // smallest count (>= 2). Deterministic tie-breaking throughout.
  const candidates: Array<{ isRow: boolean; idx: number; unk: number }> = [];
  for (let r = 0; r < p.h; r++) {
    let unk: number = 0;
    const base: number = r * p.w;
    for (let i = 0; i < p.w; i++) if (grid[base + i] === -1) unk++;
    if (unk > 0) candidates.push({ isRow: true, idx: r, unk });
  }
  for (let c = 0; c < p.w; c++) {
    let unk: number = 0;
    for (let i = 0; i < p.h; i++) if (grid[i * p.w + c] === -1) unk++;
    if (unk > 0) candidates.push({ isRow: false, idx: c, unk });
  }
  if (candidates.length === 0) return gridValid(grid, p) ? 1 : 0;
  candidates.sort((a, b): number => a.unk - b.unk || (a.isRow === b.isRow ? a.idx - b.idx : a.isRow ? -1 : 1));
  // Score candidates by placement count, fewest unknowns first; a
  // 2-3 placement line is as good as it gets, so stop there. Checking
  // at most 20 lines bounds the per-node cost.
  let best: { isRow: boolean; idx: number; count: number } | null = null;
  const toCheck: number = Math.min(candidates.length, 20);
  for (let ci = 0; ci < toCheck; ci++) {
    const cand: { isRow: boolean; idx: number; unk: number } = candidates[ci];
    const line: Int8Array = getLine(grid, p.w, p.h, cand.isRow, cand.idx);
    const clues: number[] = cand.isRow ? p.rows[cand.idx] : p.cols[cand.idx];
    const count: number = countPlacements(line, clues, COUNT_CAP);
    if (count >= 2 && (best === null || count < best.count)) {
      best = { isRow: cand.isRow, idx: cand.idx, count };
      if (count <= 3) break;
    }
  }
  if (best === null) {
    // Every checked line has 0/1 placements (0 = contradiction, which
    // propagation should have caught) — fall back to the fewest-unknown
    // line and branch on a single cell.
    best = { isRow: candidates[0].isRow, idx: candidates[0].idx, count: 0 };
  }
  const clues: number[] = best.isRow ? p.rows[best.idx] : p.cols[best.idx];
  const line: Int8Array = getLine(grid, p.w, p.h, best.isRow, best.idx);

  if (best.count >= 2 && best.count <= COUNT_CAP) {
    const placements: Int8Array[] = enumeratePlacements(line, clues);
    // Order placements by agreement with the already-known orthogonal
    // neighbours: filled cells cluster with filled neighbours, empty
    // cells with empty ones. Stable order for equal scores.
    const scored: Array<{ placement: Int8Array; score: number; order: number }> = [];
    for (let pi = 0; pi < placements.length; pi++) {
      const placement: Int8Array = placements[pi];
      let score: number = 0;
      for (let i = 0; i < placement.length; i++) {
        const v: number = placement[i];
        if (best.isRow) {
          const up: number = best.idx > 0 ? grid[(best.idx - 1) * p.w + i] : -1;
          const down: number = best.idx + 1 < p.h ? grid[(best.idx + 1) * p.w + i] : -1;
          if (up !== -1) score += up === v ? 1 : -1;
          if (down !== -1) score += down === v ? 1 : -1;
        } else {
          const left: number = best.idx > 0 ? grid[i * p.w + best.idx - 1] : -1;
          const right: number = best.idx + 1 < p.w ? grid[i * p.w + best.idx + 1] : -1;
          if (left !== -1) score += left === v ? 1 : -1;
          if (right !== -1) score += right === v ? 1 : -1;
        }
      }
      scored.push({ placement, score, order: pi });
    }
    scored.sort((a, b): number => b.score - a.score || a.order - b.order);
    let aborted: boolean = false;
    for (const entry of scored) {
      if (globalSearchNodes >= GLOBAL_SEARCH_LIMIT) return -1;
      if (st.nodes >= st.budget || st.nodes >= myEnd) return -1;
      st.nodes += 1;
      globalSearchNodes += 1;
      const child: Grid = Int8Array.from(grid);
      setLine(child, p.w, best.isRow, best.idx, entry.placement);
      // Only orthogonal lines through newly-fixed cells can change.
      const q: Array<[boolean, number]> = [];
      for (let i = 0; i < entry.placement.length; i++) {
        if (line[i] !== -1) continue;
        if (best.isRow) q.push([false, i]);
        else q.push([true, i]);
      }
      if (!propagate(child, p, q)) continue;
      const r: number = search(child, p, st, myEnd, subtreeQuota);
      if (r === 1) {
        grid.set(child);
        return 1;
      }
      if (r === -1) aborted = true;
    }
    return aborted ? -1 : 0;
  }

  // Cell branch: first unknown cell of the chosen line, filled first.
  let cellPos: number = -1;
  for (let i = 0; i < line.length; i++) if (line[i] === -1) { cellPos = i; break; }
  if (cellPos === -1) return gridValid(grid, p) ? 1 : 0;
  let aborted: boolean = false;
  for (const value of [1, 0]) {
    if (globalSearchNodes >= GLOBAL_SEARCH_LIMIT) return -1;
    if (st.nodes >= st.budget || st.nodes >= myEnd) return -1;
    st.nodes += 1;
    globalSearchNodes += 1;
    const child: Grid = Int8Array.from(grid);
    if (best.isRow) child[best.idx * p.w + cellPos] = value;
    else child[cellPos * p.w + best.idx] = value;
    const q: Array<[boolean, number]> = best.isRow
      ? [[true, best.idx], [false, cellPos]]
      : [[false, best.idx], [true, cellPos]];
    if (!propagate(child, p, q)) continue;
    const r: number = search(child, p, st, myEnd, subtreeQuota);
    if (r === 1) {
      grid.set(child);
      return 1;
    }
    if (r === -1) aborted = true;
  }
  return aborted ? -1 : 0;
}

// ---------------------------------------------------------------------------
// Row-wise construction (fallback for loose puzzles where line solving
// stalls with most cells unknown). Rows are assigned top to bottom;
// each column carries the set of automaton states reachable so far.
// Automaton state for a column: (k, run) — k blocks completed, run =
// length of the currently open block (0 = between blocks). A row
// placement is only tried if every column stays alive after it, so
// contradictions surface within a few rows instead of thousands of
// single-cell decisions.
// ---------------------------------------------------------------------------

// Lazy placement generator: yields placements one at a time (never
// builds the full list, which can be astronomically large on loose
// lines). Fixed order: empty cell tried before starting a block.
function* genPlacements(known: Int8Array, clues: number[]): Generator<Int8Array> {
  const n: number = known.length;
  const m: number = clues.length;
  const cur: Int8Array = new Int8Array(n).fill(0);
  const rec = function* (pos: number, k: number): Generator<Int8Array> {
    if (k === m) {
      for (let i = pos; i < n; i++) {
        if (known[i] === 1) return;
        cur[i] = 0;
      }
      yield Int8Array.from(cur);
      return;
    }
    if (pos >= n) return;
    if (known[pos] !== 1) {
      cur[pos] = 0;
      yield* rec(pos + 1, k);
    }
    const len: number = clues[k];
    const end: number = pos + len;
    if (end <= n) {
      let ok: boolean = true;
      for (let i = pos; i < end; i++) if (known[i] === 0) { ok = false; break; }
      if (ok && (end === n || known[end] !== 1)) {
        for (let i = pos; i < end; i++) cur[i] = 1;
        if (end < n) cur[end] = 0;
        yield* rec(end === n ? end : end + 1, k + 1);
        for (let i = pos; i < end; i++) cur[i] = 0;
      }
    }
  };
  yield* rec(0, 0);
}

interface ColAuto {
  clues: number[];
  stride: number; // max block length + 1
  size: number; // (clues.length + 1) * stride
}

function makeColAuto(clues: number[]): ColAuto {
  let maxRun: number = 0;
  for (const b of clues) if (b > maxRun) maxRun = b;
  const stride: number = maxRun + 1;
  return { clues, stride, size: (clues.length + 1) * stride };
}

// States reachable after the rows assigned so far; index k*stride+run.
function colInitial(auto: ColAuto): Uint8Array {
  const s: Uint8Array = new Uint8Array(auto.size);
  s[0] = 1;
  return s;
}

// Which cell values (0/1) keep this column alive, given its states.
function colAllowed(states: Uint8Array, auto: ColAuto): [boolean, boolean] {
  const clues: number[] = auto.clues;
  const m: number = clues.length;
  let allow0: boolean = false;
  let allow1: boolean = false;
  for (let idx = 0; idx < auto.size; idx++) {
    if (states[idx] === 0) continue;
    const k: number = Math.floor(idx / auto.stride);
    const run: number = idx % auto.stride;
    if (run === 0) {
      allow0 = true;
      if (k < m) allow1 = true;
    } else if (run < clues[k]) {
      allow1 = true;
    } else {
      // run === clues[k]: the block must end here.
      allow0 = true;
    }
    if (allow0 && allow1) break;
  }
  return [allow0, allow1];
}

// Advance a column's states by one cell value; null if it dies.
function colStep(states: Uint8Array, auto: ColAuto, v: number): Uint8Array | null {
  const clues: number[] = auto.clues;
  const m: number = clues.length;
  const out: Uint8Array = new Uint8Array(auto.size);
  let any: boolean = false;
  for (let idx = 0; idx < auto.size; idx++) {
    if (states[idx] === 0) continue;
    const k: number = Math.floor(idx / auto.stride);
    const run: number = idx % auto.stride;
    if (run === 0) {
      if (v === 0) {
        out[idx] = 1;
        any = true;
      } else if (k < m) {
        out[k * auto.stride + 1] = 1;
        any = true;
      }
    } else if (v === 1) {
      if (run < clues[k]) {
        out[k * auto.stride + run + 1] = 1;
        any = true;
      }
    } else {
      if (run === clues[k]) {
        out[(k + 1) * auto.stride] = 1;
        any = true;
      }
    }
  }
  return any ? out : null;
}

// Can the column, from these states, survive `dist` free cells and then
// a cell of the given value? Used as lookahead: a value placed now must
// keep the nearest fixed cell below reachable.
function colCanReach(states: Uint8Array, auto: ColAuto, dist: number, value: number): boolean {
  let cur: Uint8Array = states;
  for (let i = 0; i < dist; i++) {
    const s0: Uint8Array | null = colStep(cur, auto, 0);
    const s1: Uint8Array | null = colStep(cur, auto, 1);
    if (s0 === null && s1 === null) return false;
    const merged: Uint8Array = new Uint8Array(auto.size);
    if (s0 !== null) for (let j = 0; j < auto.size; j++) merged[j] |= s0[j];
    if (s1 !== null) for (let j = 0; j < auto.size; j++) merged[j] |= s1[j];
    cur = merged;
  }
  const [allow0, allow1] = colAllowed(cur, auto);
  return value === 0 ? allow0 : allow1;
}

function colFinished(states: Uint8Array, auto: ColAuto): boolean {
  const m: number = auto.clues.length;
  if (states[m * auto.stride] === 1) return true;
  // A final block may run to the very last cell with no trailing empty:
  // state (m-1, full length of the last block) also accepts.
  if (m > 0 && states[(m - 1) * auto.stride + auto.clues[m - 1]] === 1) return true;
  return false;
}

interface ConstructState {
  nodes: number;
  budget: number;
}

// Depth-first row assignment. Returns true when grid holds a solution.
function constructDfs(
  r: number,
  p: Puzzle,
  autos: ColAuto[],
  colStates: Uint8Array[],
  grid: Grid,
  base: Grid,
  st: ConstructState,
): boolean {
  if (r === p.h) {
    for (let c = 0; c < p.w; c++) if (!colFinished(colStates[c], autos[c])) return false;
    return true;
  }
  if (globalConstructNodes >= GLOBAL_CONSTRUCT_LIMIT) return false;
  if (st.nodes >= st.budget) return false;
  // Column-allowed values for this row, tightened by the row line solver
  // and by the cells line solving already fixed (base). A value placed
  // here must also keep the nearest fixed cell below (within 6 rows)
  // reachable through the column automaton — without this, thousands of
  // placements die only at the next row.
  const known: Int8Array = new Int8Array(p.w).fill(-1);
  for (let c = 0; c < p.w; c++) {
    const fixed: number = base[r * p.w + c];
    const states: Uint8Array = colStates[c];
    const auto: ColAuto = autos[c];
    if (fixed !== -1) {
      known[c] = fixed;
      continue;
    }
    const [allow0, allow1] = colAllowed(states, auto);
    if (!allow0 && !allow1) return false;
    // Nearest fixed cell below in this column (within 6 rows).
    let dist: number = -1;
    let below: number = -1;
    for (let dd = 1; dd <= 6 && r + dd < p.h; dd++) {
      const fv: number = base[(r + dd) * p.w + c];
      if (fv !== -1) {
        dist = dd;
        below = fv;
        break;
      }
    }
    const reachable = (u: number): boolean => {
      const stepped: Uint8Array | null = colStep(states, auto, u);
      if (stepped === null) return false;
      if (dist < 0) return true;
      return colCanReach(stepped, auto, dist - 1, below);
    };
    if (allow0 && !allow1) {
      if (!reachable(0)) return false;
      known[c] = 0;
    } else if (allow1 && !allow0) {
      if (!reachable(1)) return false;
      known[c] = 1;
    } else {
      const ok0: boolean = reachable(0);
      const ok1: boolean = reachable(1);
      if (!ok0 && !ok1) return false;
      if (ok0 && !ok1) known[c] = 0;
      else if (ok1 && !ok0) known[c] = 1;
    }
  }
  const res: LineResult = solveLine(known, p.rows[r]);
  if (!res.feasible) return false;
  for (let c = 0; c < p.w; c++) if (known[c] === -1 && res.forced[c] !== -1) known[c] = res.forced[c];
  const gen: Generator<Int8Array> = genPlacements(known, p.rows[r]);
  for (const placement of gen) {
    if (globalConstructNodes >= GLOBAL_CONSTRUCT_LIMIT) return false;
    if (st.nodes >= st.budget) return false;
    st.nodes += 1;
    globalConstructNodes += 1;
    const nextStates: Uint8Array[] = new Array<Uint8Array>(p.w);
    let alive: boolean = true;
    for (let c = 0; c < p.w; c++) {
      const stepped: Uint8Array | null = colStep(colStates[c], autos[c], placement[c]);
      if (stepped === null) {
        alive = false;
        break;
      }
      nextStates[c] = stepped;
    }
    if (!alive) continue;
    for (let c = 0; c < p.w; c++) grid[r * p.w + c] = placement[c];
    if (constructDfs(r + 1, p, autos, nextStates, grid, base, st)) return true;
    for (let c = 0; c < p.w; c++) grid[r * p.w + c] = base[r * p.w + c];
  }
  return false;
}

// Build a solution row by row (transposing first when the puzzle is
// taller than wide, so the DFS depth is the shorter side). Returns a
// verified grid, or null when the budget runs out / no solution found.
// `partial` is the line-solved grid (may be all -1); its fixed cells are
// respected as constraints. When transposing, the partial grid is
// transposed with the puzzle.
function constructRows(puzzleIn: Puzzle, budget: number, partial: Grid | null): Grid | null {
  const transposed: boolean = puzzleIn.w < puzzleIn.h;
  const p: Puzzle = transposed
    ? { w: puzzleIn.h, h: puzzleIn.w, rows: puzzleIn.cols, cols: puzzleIn.rows }
    : puzzleIn;
  const autos: ColAuto[] = p.cols.map((c: number[]): ColAuto => makeColAuto(c));
  const colStates: Uint8Array[] = autos.map((a: ColAuto): Uint8Array => colInitial(a));
  const grid: Grid = new Int8Array(p.w * p.h).fill(-1);
  const base: Grid = new Int8Array(p.w * p.h).fill(-1);
  if (partial !== null) {
    if (!transposed) {
      base.set(partial);
      grid.set(partial);
    } else {
      for (let r = 0; r < puzzleIn.h; r++) {
        for (let c = 0; c < puzzleIn.w; c++) {
          base[c * p.w + r] = partial[r * puzzleIn.w + c];
          grid[c * p.w + r] = partial[r * puzzleIn.w + c];
        }
      }
    }
  }
  const st: ConstructState = { nodes: 0, budget };
  const found: boolean = constructDfs(0, p, autos, colStates, grid, base, st);
  if (!found) return null;
  if (transposed) {
    const out: Grid = new Int8Array(puzzleIn.w * puzzleIn.h).fill(-1);
    for (let r = 0; r < p.h; r++) {
      for (let c = 0; c < p.w; c++) out[c * puzzleIn.w + r] = grid[r * p.w + c];
    }
    return gridValid(out, puzzleIn) ? out : null;
  }
  return gridValid(grid, puzzleIn) ? grid : null;
}

function solvePuzzle(p: Puzzle): Grid {
  const grid: Grid = new Int8Array(p.w * p.h).fill(-1);
  const ok: boolean = propagate(grid, p, allLinesQueue(p));
  if (!ok) {
    // Contradictory clues (should not happen): return an all-empty grid.
    return new Int8Array(p.w * p.h).fill(0);
  }
  if (isSolved(grid)) return grid;
  const unknownFrac: number = countUnknown(grid) / grid.length;
  if (unknownFrac > 0.4) {
    // Loose puzzle: line solving barely started. Row-wise construction
    // with column forward-checking finds a solution where single-cell
    // search would thrash; it runs first and the line search below is
    // only a short fallback if construction runs out of budget.
    const built: Grid | null = constructRows(p, 8000, grid);
    if (built !== null) return built;
    const st: SearchState = { nodes: 0, budget: 2000 };
    let quota: number = 250;
    while (st.nodes < st.budget) {
      const before: number = st.nodes;
      const found: number = search(grid, p, st, st.budget, quota);
      if (found === 1) break;
      if (found === 0) break;
      if (st.nodes === before) break; // global budget hit: no progress
      quota *= 4;
    }
    return grid;
  }
  // Rounds with doubling per-subtree quotas: an early round can only
  // spend a little in any one subtree, so a bad branch is abandoned
  // cheaply; later rounds dig deeper. All deterministic.
  const st: SearchState = { nodes: 0, budget: NODES_PER_PUZZLE };
  let quota: number = 250;
  while (st.nodes < st.budget) {
    const before: number = st.nodes;
    const found: number = search(grid, p, st, st.budget, quota);
    if (found === 1) break;
    if (found === 0) break; // proved unsolvable; keep partial grid
    if (st.nodes === before) break; // global budget hit: no progress
    quota *= 4;
  }
  // Budget exhausted or no solution found by search: keep the
  // line-solved partial grid (unknowns become '.' below).
  return grid;
}

// ---------------------------------------------------------------------------
// Main / I/O
// ---------------------------------------------------------------------------

function gridToText(grid: Grid, p: Puzzle): string {
  const lines: string[] = [];
  for (let r = 0; r < p.h; r++) {
    let s: string = "";
    for (let c = 0; c < p.w; c++) s += grid[r * p.w + c] === 1 ? "#" : ".";
    lines.push(s);
  }
  return lines.join("\n") + "\n";
}

function solveFile(inFile: string, outFile: string): void {
  const text: string = fs.readFileSync(inFile, "utf8");
  const puzzle: Puzzle = parsePuzzle(text);
  const grid: Grid = solvePuzzle(puzzle);
  // Self-check: only trust a fully solved grid that verifies; otherwise
  // still write the best-effort grid (line-solved cells + '.' unknowns).
  if (isSolved(grid) && !gridValid(grid, puzzle)) {
    // Defensive: should not happen; fall back to line-solved partial.
    const partial: Grid = new Int8Array(puzzle.w * puzzle.h).fill(-1);
    propagate(partial, puzzle, allLinesQueue(puzzle));
    fs.mkdirSync(path.dirname(outFile), { recursive: true, mode: 0o755 });
    fs.writeFileSync(outFile, gridToText(partial, puzzle), { mode: 0o644 });
    return;
  }
  fs.mkdirSync(path.dirname(outFile), { recursive: true, mode: 0o755 });
  fs.writeFileSync(outFile, gridToText(grid, puzzle), { mode: 0o644 });
}

function main(): void {
  fs.mkdirSync(outputDir, { recursive: true, mode: 0o755 });
  const flatIn: string = path.join(inputDir, "puzzle.txt");
  if (fs.existsSync(flatIn)) {
    solveFile(flatIn, path.join(outputDir, "solution.txt"));
    return;
  }
  for (let i = 1; i <= 10; i++) {
    const id: string = "i" + String(i).padStart(3, "0");
    const inFile: string = path.join(inputDir, id, "puzzle.txt");
    if (!fs.existsSync(inFile)) continue;
    solveFile(inFile, path.join(outputDir, id, "solution.txt"));
  }
}

main();
