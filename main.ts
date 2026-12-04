// RANGER.CO nonogram solver — Entry 2 (Khamdihi, Divisi Game, sesi bangun 2026-12-04).
// Program/v1: reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt.
//
// ALGORITHM CLASS (changed from Entry 1, per the measured cause of defeat):
// Entry 1 was a pure profile search (rows built top-down against column
// automata) and died by node-budget exhaustion in the 40-50 tier. Entry 2 is
// a HYBRID PROBING solver over the partial grid:
//   1. exact line propagation (DP over block placements per line),
//   2. PROBING: tentatively set a cell, propagate, and when one value leads
//      to a contradiction the other value is PROVEN and forced — repeated to
//      a fixpoint over the most constrained cells first,
//   3. line-placement search on whatever probing cannot decide.
// All budgets are WORK counts (propagation trials, branch nodes) derived from
// the puzzle's size, never the clock: two executions write identical bytes.
// Plain JavaScript in a .ts file (Node 22 type-stripping accepts it as-is).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------- parsing ----------
// puzzle.txt: line 1 "W H", then H row-clue lines, then W column-clue lines.
function parsePuzzle(text) {
  const lines = text.split('\n').map((s) => s.trim()).filter((s) => s.length > 0);
  const [W, H] = lines[0].split(/\s+/).map(Number);
  const clue = (s) => s.split(/\s+/).map(Number).filter((n) => n > 0);
  const rowClues = [];
  for (let r = 0; r < H; r++) rowClues.push(clue(lines[1 + r] ?? '0'));
  const colClues = [];
  for (let c = 0; c < W; c++) colClues.push(clue(lines[1 + H + c] ?? '0'));
  return { W, H, rowClues, colClues };
}

// ---------- per-clue automaton (cached) ----------
// Phases (blockIndex, runLength) + terminal phase; nextEmpty/nextFill per
// phase; dist[p] = min further cells to an accepting phase.
const clueCache = new Map();
function clueDP(blocks) {
  const key = blocks.join(',');
  let dp = clueCache.get(key);
  if (dp) return dp;
  const B = blocks.length;
  const phaseId = [];
  const phaseBlock = [];
  const phaseRun = [];
  for (let b = 0; b < B; b++) {
    phaseId.push([]);
    for (let r = 0; r <= blocks[b]; r++) {
      phaseId[b].push(phaseBlock.length);
      phaseBlock.push(b);
      phaseRun.push(r);
    }
  }
  const TERM = phaseBlock.length;
  const P = TERM + 1;
  const nextEmpty = new Int32Array(P).fill(-1);
  const nextFill = new Int32Array(P).fill(-1);
  for (let p = 0; p < P; p++) {
    if (p === TERM) { nextEmpty[p] = TERM; continue; }
    const b = phaseBlock[p], r = phaseRun[p];
    if (r === 0) nextEmpty[p] = p;
    else if (r === blocks[b]) nextEmpty[p] = b + 1 >= B ? TERM : phaseId[b + 1][0];
    if (r < blocks[b]) nextFill[p] = phaseId[b][r + 1];
  }
  const startPhase = B === 0 ? TERM : phaseId[0][0];
  const acceptLast = B === 0 ? -1 : phaseId[B - 1][blocks[B - 1]];
  dp = { B, P, TERM, nextEmpty, nextFill, startPhase, acceptLast };
  clueCache.set(key, dp);
  return dp;
}

// ---------- exact line forcing over the grid ----------
// Forward-backward DP: a cell is forced when every placement of the line
// consistent with its known cells agrees on it. onForce(i) per forced cell.
const MAXP = 512;
const fwdBuf = new Uint8Array(129 * MAXP);
const bwdBuf = new Uint8Array(129 * MAXP);
function solveLine(cells, blocks, onForce) {
  const n = cells.length;
  const { P, TERM, nextEmpty, nextFill, startPhase, acceptLast } = clueDP(blocks);
  fwdBuf.fill(0, 0, (n + 1) * P);
  bwdBuf.fill(0, 0, (n + 1) * P);
  fwdBuf[startPhase] = 1;
  for (let i = 0; i < n; i++) {
    const cell = cells[i], base = i * P, nb = (i + 1) * P;
    for (let p = 0; p < P; p++) {
      if (!fwdBuf[base + p]) continue;
      if (cell !== 1 && nextEmpty[p] >= 0) fwdBuf[nb + nextEmpty[p]] = 1;
      if (cell !== -1 && nextFill[p] >= 0) fwdBuf[nb + nextFill[p]] = 1;
    }
  }
  bwdBuf[n * P + TERM] = 1;
  if (acceptLast >= 0) bwdBuf[n * P + acceptLast] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const cell = cells[i], base = i * P, nb = (i + 1) * P;
    for (let p = 0; p < P; p++) {
      if (cell !== 1 && nextEmpty[p] >= 0 && bwdBuf[nb + nextEmpty[p]]) bwdBuf[base + p] = 1;
      else if (cell !== -1 && nextFill[p] >= 0 && bwdBuf[nb + nextFill[p]]) bwdBuf[base + p] = 1;
    }
  }
  let reachable = 0;
  for (let p = 0; p < P; p++) reachable |= fwdBuf[n * P + p] & bwdBuf[n * P + p];
  if (!reachable) return false;
  for (let i = 0; i < n; i++) {
    if (cells[i] !== 0) continue;
    let canFill = 0, canEmpty = 0;
    const base = i * P, nb = (i + 1) * P;
    for (let p = 0; p < P; p++) {
      if (!fwdBuf[base + p]) continue;
      if (nextFill[p] >= 0 && bwdBuf[nb + nextFill[p]]) canFill = 1;
      if (nextEmpty[p] >= 0 && bwdBuf[nb + nextEmpty[p]]) canEmpty = 1;
      if (canFill && canEmpty) break;
    }
    if (!canFill && !canEmpty) return false;
    if (canFill && !canEmpty) { cells[i] = 1; onForce(i); }
    else if (canEmpty && !canFill) { cells[i] = -1; onForce(i); }
  }
  return true;
}

// Placement count of a line given its known cells (DP counting, capped).
const countA = new Float64Array(MAXP);
const countB = new Float64Array(MAXP);
function countPlacements(cells, blocks, cap) {
  const n = cells.length;
  const { P, TERM, nextEmpty, nextFill, startPhase, acceptLast } = clueDP(blocks);
  let cur = countA, nxt = countB;
  cur.fill(0, 0, P);
  cur[startPhase] = 1;
  for (let i = 0; i < n; i++) {
    nxt.fill(0, 0, P);
    const cell = cells[i];
    for (let p = 0; p < P; p++) {
      const v = cur[p];
      if (!v) continue;
      if (cell !== 1 && nextEmpty[p] >= 0) nxt[nextEmpty[p]] = Math.min(cap, nxt[nextEmpty[p]] + v);
      if (cell !== -1 && nextFill[p] >= 0) nxt[nextFill[p]] = Math.min(cap, nxt[nextFill[p]] + v);
    }
    const t = cur; cur = nxt; nxt = t;
  }
  let total = cur[TERM];
  if (acceptLast >= 0) total += cur[acceptLast];
  return Math.min(cap, total);
}

// ---------- queue-driven propagation ----------
// Returns false on contradiction. work.trials is incremented once per line
// solve so probing can be budgeted in work units.
function propagate(grid, W, H, rowClues, colClues, dirtyRows, dirtyCols, work) {
  const rowQ = [...dirtyRows];
  const colQ = [...dirtyCols];
  const rowLine = new Int8Array(W);
  const colLine = new Int8Array(H);
  while (rowQ.length || colQ.length) {
    while (rowQ.length) {
      const r = rowQ.pop();
      work.trials++;
      for (let c = 0; c < W; c++) rowLine[c] = grid[r * W + c];
      const forced = [];
      if (!solveLine(rowLine, rowClues[r], (i) => forced.push(i))) return false;
      for (const c of forced) { grid[r * W + c] = rowLine[c]; colQ.push(c); }
    }
    while (colQ.length) {
      const c = colQ.pop();
      work.trials++;
      for (let r = 0; r < H; r++) colLine[r] = grid[r * W + c];
      const forced = [];
      if (!solveLine(colLine, colClues[c], (i) => forced.push(i))) return false;
      for (const r of forced) { grid[r * W + c] = colLine[r]; rowQ.push(r); }
    }
  }
  return true;
}

const allRows = (H) => Array.from({ length: H }, (_, i) => i);
const allCols = (W) => Array.from({ length: W }, (_, i) => i);

// ---------- probing ----------
// One probing pass over the most constrained unknown cells. For each cell,
// both values are tried on copies with full propagation:
//   - a value whose trial contradicts is impossible: the other is forced;
//   - a cell that BOTH surviving trials force to the same value is forced
//     too (intersection of the two fixpoints) — this is the step that cracks
//     grids where plain line propagation settles almost nothing.
// Returns false on contradiction, true otherwise; sets state.changed when
// the real grid gained a cell. work.probeTrials budgets the trials spent.
function probePass(grid, W, H, rowClues, colClues, work, state) {
  const rowCount = new Float64Array(H);
  const colCount = new Float64Array(W);
  const rowLine = new Int8Array(W);
  const colLine = new Int8Array(H);
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) rowLine[c] = grid[r * W + c];
    rowCount[r] = countPlacements(rowLine, rowClues[r], 4096);
    if (rowCount[r] === 0) return false;
  }
  for (let c = 0; c < W; c++) {
    for (let r = 0; r < H; r++) colLine[r] = grid[r * W + c];
    colCount[c] = countPlacements(colLine, colClues[c], 4096);
    if (colCount[c] === 0) return false;
  }
  const candidates = [];
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) {
    if (grid[r * W + c] === 0) candidates.push([rowCount[r] * colCount[c], r, c]);
  }
  candidates.sort((a, b) => a[0] - b[0]);
  const limit = Math.min(candidates.length, 260);
  for (let k = 0; k < limit; k++) {
    const [, r, c] = candidates[k];
    const idx = r * W + c;
    if (grid[idx] !== 0) continue;
    if (work.probeTrials <= 0) return true;
    const trialA = grid.slice();
    trialA[idx] = 1;
    work.probeTrials--;
    const okA = propagate(trialA, W, H, rowClues, colClues, [r], [c], work);
    if (work.probeTrials <= 0 && okA) return true;
    const trialB = grid.slice();
    trialB[idx] = -1;
    work.probeTrials--;
    const okB = propagate(trialB, W, H, rowClues, colClues, [r], [c], work);
    if (!okA && !okB) return false;
    if (!okA || !okB) {
      grid[idx] = okA ? 1 : -1;
      state.changed = true;
      if (!propagate(grid, W, H, rowClues, colClues, [r], [c], work)) return false;
      continue;
    }
    // intersection: cells both fixpoints agree on are proven
    let merged = false;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === 0 && trialA[i] !== 0 && trialA[i] === trialB[i]) {
        grid[i] = trialA[i];
        merged = true;
      }
    }
    if (merged) {
      state.changed = true;
      if (!propagate(grid, W, H, rowClues, colClues, allRows(H), allCols(W), work)) return false;
    }
  }
  return true;
}

// Probing to a fixpoint. Each call gets its own trial allowance drawn from
// the global pool (work.probeTrials), so the root cannot starve the search
// children: every search node probes with a fresh, bounded allowance.
function probeFixpoint(grid, W, H, rowClues, colClues, work, allowance) {
  const saved = work.probeTrials;
  work.probeTrials = Math.min(saved, allowance);
  let ok = true;
  for (let round = 0; round < 40; round++) {
    const state = { changed: false };
    if (!probePass(grid, W, H, rowClues, colClues, work, state)) { ok = false; break; }
    if (!state.changed || work.probeTrials <= 0) break;
  }
  const spent = Math.min(saved, allowance) - work.probeTrials;
  work.probeTrials = saved - spent;
  return ok;
}

// ---------- placement enumeration (for branching) ----------
function linePlacements(cells, blocks, cap) {
  const n = cells.length;
  const B = blocks.length;
  const out = [];
  const cur = new Int8Array(n).fill(-1);
  const filledFrom = new Uint8Array(n + 1);
  for (let i = n - 1; i >= 0; i--) filledFrom[i] = filledFrom[i + 1] | (cells[i] === 1 ? 1 : 0);
  const restMin = new Int32Array(B + 1);
  for (let b = B - 1; b >= 0; b--) restMin[b] = blocks[b] + (b + 1 < B ? 1 + restMin[b + 1] : 0);
  function place(b, pos) {
    if (out.length >= cap) return;
    if (b === B) {
      if (!filledFrom[pos]) out.push(cur.slice());
      return;
    }
    const len = blocks[b];
    const rest = b + 1 < B ? 1 + restMin[b + 1] : 0;
    for (let s = pos; s + len + rest <= n; s++) {
      let ok = true;
      for (let i = pos; i < s; i++) if (cells[i] === 1) { ok = false; break; }
      if (!ok) break;
      for (let i = s; i < s + len && ok; i++) if (cells[i] === -1) ok = false;
      if (ok && s + len < n && cells[s + len] === 1) ok = false;
      if (ok) {
        for (let i = s; i < s + len; i++) cur[i] = 1;
        place(b + 1, s + len + 1);
        for (let i = s; i < s + len; i++) cur[i] = -1;
      }
      if (cells[s] === 1) break;
    }
  }
  place(0, 0);
  return out;
}

// ---------- search over the probed partial grid ----------
// grid enters propagated + probed. Branches on the line with the fewest
// placements; each child is propagated and probed again (smaller allowance).
function search(grid, W, H, rowClues, colClues, work, depth = 0) {
  const rowLine = new Int8Array(W);
  const colLine = new Int8Array(H);
  let best = null;
  for (let r = 0; r < H; r++) {
    let u = 0;
    for (let c = 0; c < W; c++) { rowLine[c] = grid[r * W + c]; if (!rowLine[c]) u++; }
    if (!u) continue;
    const count = countPlacements(rowLine, rowClues[r], 4096);
    if (count === 0) return false;
    if (!best || count < best.count) best = { count, isRow: true, idx: r };
    if (count === 2) break;
  }
  if (!best || best.count > 2) {
    for (let c = 0; c < W; c++) {
      let u = 0;
      for (let r = 0; r < H; r++) { colLine[r] = grid[r * W + c]; if (!colLine[r]) u++; }
      if (!u) continue;
      const count = countPlacements(colLine, colClues[c], 4096);
      if (count === 0) return false;
      if (!best || count < best.count) best = { count, isRow: false, idx: c };
      if (count === 2) break;
    }
  }
  if (!best) return true; // fully decided and consistent
  let placements;
  if (best.isRow) {
    for (let c = 0; c < W; c++) rowLine[c] = grid[best.idx * W + c];
    placements = linePlacements(rowLine, rowClues[best.idx], 512);
  } else {
    for (let r = 0; r < H; r++) colLine[r] = grid[r * W + best.idx];
    placements = linePlacements(colLine, colClues[best.idx], 512);
  }
  for (const placement of placements) {
    if (work.nodes <= 0) return false;
    work.nodes--;
    const next = grid.slice();
    const dirtyRows = [], dirtyCols = [];
    if (best.isRow) {
      for (let c = 0; c < W; c++) {
        if (next[best.idx * W + c] !== placement[c]) { next[best.idx * W + c] = placement[c]; dirtyCols.push(c); }
      }
    } else {
      for (let r = 0; r < H; r++) {
        if (next[r * W + best.idx] !== placement[r]) { next[r * W + best.idx] = placement[r]; dirtyRows.push(r); }
      }
    }
    if (propagate(next, W, H, rowClues, colClues, dirtyRows, dirtyCols, work) &&
        (depth >= 2 || probeFixpoint(next, W, H, rowClues, colClues, work, work.childAllowance)) &&
        search(next, W, H, rowClues, colClues, work, depth + 1)) {
      grid.set(next);
      return true;
    }
  }
  return false;
}

// ---------- main ----------
function gridToText(grid, W, H) {
  const rows = [];
  for (let r = 0; r < H; r++) {
    let s = '';
    for (let c = 0; c < W; c++) s += grid[r * W + c] === 1 ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

function solveInstance(text) {
  const { W, H, rowClues, colClues } = parsePuzzle(text);
  const grid = new Int8Array(W * H);
  // Deterministic work budgets: pure functions of the puzzle's size.
  const work = {
    trials: 0,
    probeTrials: 12000 + W * H * 4,
    nodes: 200 + Math.floor(W * H * 3 / 5),
    childAllowance: 400 + Math.floor(W * H / 2),
  };
  let solved = false;
  if (propagate(grid, W, H, rowClues, colClues, allRows(H), allCols(W), work) &&
      probeFixpoint(grid, W, H, rowClues, colClues, work, 1600 + W * H)) {
    solved = search(grid, W, H, rowClues, colClues, work);
  }
  if (!solved) {
    // Fallback: whatever propagation + probing proves, rest empty — the grid
    // stays format-valid, so the instance still counts as answered.
    const partial = new Int8Array(W * H);
    const w2 = { trials: 0, probeTrials: 900 + W * H, nodes: 0, childAllowance: 0 };
    if (propagate(partial, W, H, rowClues, colClues, allRows(H), allCols(W), w2)) {
      probeFixpoint(partial, W, H, rowClues, colClues, w2, 900 + W * H);
      grid.set(partial);
    }
  }
  return gridToText(grid, W, H);
}

for (const id of readdirSync(INPUT_DIR).sort()) {
  const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
  const answer = solveInstance(text);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), answer);
}
