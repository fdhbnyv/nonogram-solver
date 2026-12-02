import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

class LineSolver {
  readonly result: Uint8Array;
  readonly probability: Float64Array;
  private readonly forward: Float64Array;
  private readonly suffix: Float64Array;
  private readonly placement: Uint8Array;
  private readonly emptyBefore: Uint8Array;
  private readonly whitePossible: Uint8Array;
  private readonly blackDelta: Float64Array;

  constructor(maxLength: number) {
    const dimension = maxLength + 1;
    this.result = new Uint8Array(maxLength);
    this.probability = new Float64Array(maxLength);
    this.forward = new Float64Array(dimension * dimension);
    this.suffix = new Float64Array(dimension);
    this.placement = new Uint8Array(dimension * dimension);
    this.emptyBefore = new Uint8Array(dimension);
    this.whitePossible = new Uint8Array(maxLength);
    this.blackDelta = new Float64Array(dimension);
  }

  solve(cells: Uint8Array, n: number, clues: number[], supports: boolean): boolean {
    const blocks = clues.length;
    let filled = 0;
    for (let block = 0; block < blocks; block++) filled += clues[block];
    const packed = filled + Math.max(0, blocks - 1);
    const slack = n - packed;
    if (slack < 0) return false;

    const { result, probability, forward, suffix, placement, emptyBefore, whitePossible, blackDelta } = this;
    let blanks = 0;
    let knownFilled = 0;
    for (let i = 0; i < n; i++) {
      const cell = cells[i];
      knownFilled += +(cell === 1);
      blanks += +(cell === 2);
      emptyBefore[i + 1] = blanks;
    }
    const unknown = n - knownFilled - blanks;
    const remaining = filled - knownFilled;
    if (remaining < 0 || remaining > unknown) return false;

    if (remaining === 0 || remaining === unknown) {
      const value = remaining === 0 ? 2 : 1;
      let block = 0;
      let run = 0;
      for (let i = 0; i < n; i++) {
        const cell = cells[i] || value;
        result[i] = cell;
        if (cell === 1) run++;
        else if (run !== 0) {
          if (clues[block++] !== run) return false;
          run = 0;
        }
      }
      if (run !== 0 && clues[block++] !== run) return false;
      if (block !== blocks) return false;
      if (supports) for (let i = 0; i < n; i++) probability[i] = +(result[i] === 1);
      return true;
    }

    // Each state is a block boundary and the number of optional white cells spent so far.
    // A transition consumes one optional white cell, or the next block and its mandatory separator.
    const stride = slack + 1;
    forward[0] = 1;
    let ways = 1;
    for (let s = 1; s <= slack; s++) {
      if (cells[s - 1] === 1) ways = 0;
      forward[s] = ways;
    }

    let base = 0;
    for (let block = 0; block < blocks; block++) {
      const length = clues[block];
      const sep = +(block + 1 < blocks);
      const from = block * stride;
      const to = from + stride;
      let prefix = 0;
      for (let s = 0; s <= slack; s++) {
        const start = base + s;
        const end = start + length;
        const white = cells[end + sep - 1] !== 1;
        const allowed = emptyBefore[start] === emptyBefore[end] && (sep === 0 || white);
        placement[from + s] = +allowed;
        prefix = (white ? prefix : 0) + (allowed ? forward[from + s] : 0);
        forward[to + s] = prefix;
      }
      base += length + sep;
    }
    const last = blocks * stride;
    const count = forward[last + slack];
    if (count === 0) return false;

    whitePossible.fill(0, 0, n);
    blackDelta.fill(0, 0, n + 1);
    suffix[slack] = 1;
    let tail = 1;
    for (let s = slack - 1; s >= 0; s--) {
      const pos = packed + s;
      if (cells[pos] === 1) tail = 0;
      suffix[s] = tail;
      if (tail && forward[last + s]) whitePossible[pos] = 1;
    }

    // Mark every transition that lies on a complete path. Black ranges are swept once at the end.
    for (let block = blocks - 1; block >= 0; block--) {
      const length = clues[block];
      const sep = +(block + 1 < blocks);
      base -= length + sep;
      const from = block * stride;
      let right = 0;
      for (let s = slack; s >= 0; s--) {
        const start = base + s;
        const prefix = forward[from + s];
        let waysFromHere = 0;
        if (right && cells[start] !== 1) {
          waysFromHere = right;
          if (prefix) whitePossible[start] = 1;
        }
        const rest = suffix[s];
        if (rest && placement[from + s]) {
          waysFromHere += rest;
          if (prefix) {
            const end = start + length;
            const weight = supports ? prefix * rest : 1;
            blackDelta[start] += weight;
            blackDelta[end] -= weight;
            if (sep) whitePossible[end] = 1;
          }
        }
        suffix[s] = right = waysFromHere;
      }
    }

    let black = 0;
    for (let i = 0; i < n; i++) {
      black += blackDelta[i];
      result[i] = black === 0 ? 2 : whitePossible[i] ? 0 : 1;
      if (supports) probability[i] = black / count;
    }
    return true;
  }
}

// Each clue is a small state machine. Alternating weighted inference on rows
// and columns gives the search a preference, while the exact line solver
// remains responsible for all deductions and contradiction checks.
interface BeliefLine {
  readonly cells: Uint16Array;
  readonly empty: Int16Array;
  readonly filled: Int16Array;
  readonly horizontal: boolean;
}

function beliefLine(clues: number[], cells: Uint16Array, horizontal: boolean): BeliefLine {
  // The last state accepts, and every other state is either waiting for a
  // run, partway through a run, or waiting for its mandatory separator.
  const empty = [0];
  const filled = [-1];
  for (let i = 0; i < clues.length; i++) {
    for (let n = 0; n < clues[i]; n++) {
      const next = empty.length;
      filled[next - 1] = next;
      empty.push(-1);
      filled.push(-1);
    }
    const end = empty.length - 1;
    if (i + 1 === clues.length) {
      empty[end] = end;
    } else {
      empty[end] = end + 1;
      empty.push(end + 1);
      filled.push(-1);
    }
  }
  return { cells, empty: Int16Array.from(empty), filled: Int16Array.from(filled), horizontal };
}

class Beliefs {
  private readonly lines: BeliefLine[];
  private readonly rowMessage: Float64Array;
  private readonly colMessage: Float64Array;
  private readonly forward: Float64Array;
  private readonly backward: Float64Array;
  private readonly likelihood: Float64Array;

  constructor(width: number, height: number, rows: number[][], cols: number[][]) {
    this.lines = [
      ...rows.map((clues, y) => beliefLine(clues, Uint16Array.from({length: width}, (_, x) => y * width + x), true)),
      ...cols.map((clues, x) => beliefLine(clues, Uint16Array.from({length: height}, (_, y) => y * width + x), false)),
    ];
    const maxLength = Math.max(width, height);
    const states = maxLength + 1;
    this.rowMessage = new Float64Array(width * height);
    this.colMessage = new Float64Array(width * height);
    this.forward = new Float64Array((maxLength + 1) * states);
    this.backward = new Float64Array(2 * states);
    this.likelihood = new Float64Array(maxLength);
  }

  private update(line: BeliefLine, grid: Uint8Array, damping: number): boolean {
    const { cells, empty, filled, horizontal } = line;
    const { forward, backward, likelihood } = this;
    const outgoing = horizontal ? this.rowMessage : this.colMessage;
    const incoming = horizontal ? this.colMessage : this.rowMessage;
    const states = empty.length;
    const length = cells.length;
    forward.fill(0, 0, (length + 1) * states);
    forward[0] = 1;
    for (let i = 0, offset = 0; i < length; i++, offset += states) {
      const cell = cells[i];
      const value = grid[cell];
      const p = value ? Number(value === 1) : 1 / (1 + Math.exp(-incoming[cell]));
      const q = 1 - p;
      likelihood[i] = p;
      const next = offset + states;
      let total = 0;
      for (let j = 0; j < states; j++) {
        const count = forward[offset + j];
        if (count === 0) continue;
        const z = empty[j];
        const o = filled[j];
        if (z >= 0) {
          const weight = count * q;
          forward[next + z] += weight;
          total += weight;
        }
        if (o >= 0) {
          const weight = count * p;
          forward[next + o] += weight;
          total += weight;
        }
      }
      if (total === 0) return false;
      if (total < 0.01) {
        const scale = 1 / total;
        for (let j = 0; j < states; j++) forward[next + j] *= scale;
      }
    }
    if (forward[(length + 1) * states - 1] === 0) return false;

    backward.fill(0, 0, states);
    backward[states - 1] = 1;
    for (let i = length - 1, offset = i * states, next = 0; i >= 0; i--, offset -= states) {
      const p = likelihood[i];
      const q = 1 - p;
      const prev = states - next;
      let emptyWeight = 0;
      let filledWeight = 0;
      let max = 0;
      for (let j = 0; j < states; j++) {
        const z = empty[j];
        const o = filled[j];
        const rz = z < 0 ? 0 : backward[next + z];
        const ro = o < 0 ? 0 : backward[next + o];
        const weight = rz * q + ro * p;
        const left = forward[offset + j];
        emptyWeight += left * rz;
        filledWeight += left * ro;
        backward[prev + j] = weight;
        if (weight > max) max = weight;
      }
      if (max === 0) return false;
      if (max < 0.01) {
        const scale = 1 / max;
        for (let j = 0; j < states; j++) backward[prev + j] *= scale;
      }
      next = prev;
      const cell = cells[i];
      if (grid[cell]) continue;
      // The current cell's own prior is deliberately absent from these
      // two weights, so the orthogonal line doesn't receive its own vote.
      const logOdds = Math.log(filledWeight / emptyWeight);
      if (Number.isNaN(logOdds)) return false;
      const message = Math.max(-12, Math.min(12, logOdds));
      outgoing[cell] += damping * (message - outgoing[cell]);
    }
    return true;
  }

  estimate(grid: Uint8Array, rounds: number, damping: number, reverse = false): Float64Array | null {
    this.rowMessage.fill(0);
    this.colMessage.fill(0);
    const lines = this.lines;
    for (let round = 0; round < rounds; round++) {
      for (let i = 0; i < lines.length; i++) {
        const line = lines[reverse ? lines.length - 1 - i : i];
        if (!this.update(line, grid, damping)) return null;
      }
    }
    return this.rowMessage.map((message, i) => message + this.colMessage[i]);
  }
}

// Prototype nonogram solver for make.fun nonogram-solver-01.
// Pure Node, no dependencies. Line solving via a state DP (forward/backward
// reachability over (block, run) states) + deterministic DFS with a node
// budget. No clock is ever consulted for search decisions: branch order and
// budgets are pure functions of the puzzle, so two runs agree byte for byte.
//
// Usage like the kit starter:
//   MAKEFUN_INPUT_DIR=<in> MAKEFUN_OUTPUT_DIR=<out> node solver.mjs

export function parsePuzzle(text) {
  const lines = text.trim().split(/\r?\n/);
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (line) => (line.trim() === '0' ? [] : line.trim().split(/\s+/).map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// ---- line solving -----------------------------------------------------------
// Precomputed per line: state graph over (block j, run r). Index of (j, r) is
// offsets[j] + r for j < k; the terminal state (k, 0) is at offsets[k].
// trans0/trans1 map a state + cell value to the next state (or -1).
function makeLineInfo(clue, n) {
  const k = clue.length;
  const offsets = new Int32Array(k + 1);
  let total = 0;
  for (let j = 0; j < k; j++) { offsets[j] = total; total += clue[j] + 1; }
  offsets[k] = total; total += 1;
  const S = total;
  const stateJ = new Int16Array(S);
  const stateR = new Int16Array(S);
  for (let j = 0; j < k; j++) for (let r = 0; r <= clue[j]; r++) { stateJ[offsets[j] + r] = j; stateR[offsets[j] + r] = r; }
  stateJ[offsets[k]] = k;
  const trans0 = new Int16Array(S).fill(-1);
  const trans1 = new Int16Array(S).fill(-1);
  for (let s = 0; s < S; s++) {
    const j = stateJ[s], r = stateR[s];
    if (r === 0) trans0[s] = s;
    else if (r === clue[j]) trans0[s] = offsets[j + 1];
    if (j < k && r + 1 <= clue[j]) trans1[s] = offsets[j] + r + 1;
  }
  let emptyLoops = 0n, emptyAdvances = 0n, filledAdvances = 0n, finalStates = 0n;
  for (let state = 0; state < S; state++) {
    const bit = 1n << BigInt(state);
    if (trans0[state] === state) emptyLoops |= bit;
    else if (trans0[state] >= 0) emptyAdvances |= bit;
    if (trans1[state] >= 0) filledAdvances |= bit;
    if (state === offsets[k] || trans0[state] === offsets[k]) finalStates |= bit;
  }
  const info = {
    n, S, trans0, trans1,
    emptyLoops, emptyAdvances, filledAdvances, finalStates, prefixes: new Array(n),
    B: new Uint8Array((n + 1) * S),
    accept: (() => { const a = new Uint8Array(S); for (let s = 0; s < S; s++) if (s === offsets[k] || trans0[s] === offsets[k]) a[s] = 1; return a; })(),
  };
  const slack = n - (clue.reduce((sum, block) => sum + block, 0) + Math.max(0, k - 1));
  let count = 1;
  for (let block = 1; block <= k && count <= 128; block++) count = count * (slack + block) / block;
  if (slack >= 0 && count <= 128) {
    const patterns = enumerateLine(info, new Int8Array(n).fill(-1), 128);
    if (patterns !== null) {
      const black = new Array(n).fill(0n);
      for (let pattern = 0; pattern < patterns.length; pattern++) {
        const bit = 1n << BigInt(pattern);
        for (let pos = 0; pos < n; pos++) if (patterns[pattern][pos]) black[pos] |= bit;
      }
      info.patterns = { black, all: (1n << BigInt(patterns.length)) - 1n };
    }
  }
  return info;
}

// cells: Int8Array of -1 unknown / 0 empty / 1 filled, length info.n.
// Returns -1 on contradiction, else the number of cells newly determined.
function solveLine(info, cells) {
  if (info.patterns) return solvePatterns(info.patterns, cells);
  const { n, emptyLoops, emptyAdvances, filledAdvances, finalStates, prefixes } = info;
  let reachable = 1n;
  for (let pos = 0; pos < n; pos++) {
    prefixes[pos] = reachable;
    const value = cells[pos];
    const advances = value === 0 ? emptyAdvances : value === 1 ? filledAdvances : emptyAdvances | filledAdvances;
    reachable = ((reachable & advances) << 1n) | (value !== 1 ? reachable & emptyLoops : 0n);
    if (reachable === 0n) return -1;
  }
  if ((reachable & finalStates) === 0n) return -1;
  let suffix = finalStates, changed = 0;
  for (let pos = n - 1; pos >= 0; pos--) {
    const value = cells[pos];
    const previous = suffix >> 1n;
    const empty = value !== 1 ? (suffix & emptyLoops) | (previous & emptyAdvances) : 0n;
    const filled = value !== 0 ? previous & filledAdvances : 0n;
    if (value === -1) {
      const canEmpty = (prefixes[pos] & empty) !== 0n;
      const canFill = (prefixes[pos] & filled) !== 0n;
      if (canEmpty !== canFill) {
        cells[pos] = Number(canFill);
        changed++;
      }
    }
    suffix = empty | filled;
  }
  return changed;
}

function solvePatterns({ black, all }, cells) {
  let live = all;
  for (let pos = 0; pos < cells.length; pos++) {
    if (cells[pos] === 1) live &= black[pos];
    else if (cells[pos] === 0) live &= all ^ black[pos];
  }
  if (live === 0n) return -1;
  let changed = 0;
  for (let pos = 0; pos < cells.length; pos++) {
    if (cells[pos] !== -1) continue;
    const supported = live & black[pos];
    if (supported !== 0n && supported !== live) continue;
    cells[pos] = Number(supported === live);
    changed++;
  }
  return changed;
}

// ---- puzzle context ---------------------------------------------------------
function makeCtx(p, pool) {
  const width = Math.max(p.width, p.height);
  const capacity = 4096;
  return {
    p,
    rowInfo: p.rows.map((c) => makeLineInfo(c, p.width)),
    colInfo: p.cols.map((c) => makeLineInfo(c, p.height)),
    colBuf: new Int8Array(p.height),
    before: new Int8Array(width),
    queued: new Uint8Array(p.width + p.height),
    pool,
    width,
    records: new Int16Array(capacity).fill(-1),
    changed: new Int16Array(capacity),
    inputs: new Int8Array(capacity * width),
    outputs: new Int8Array(capacity * width),
  };
}

function solveCached(ctx, line, info, cells) {
  const { width, records, changed, inputs, outputs, before } = ctx;
  ctx.pool.work -= Math.ceil(cells.length / 8);
  let hash = line + 1;
  for (let pos = 0; pos < cells.length; pos++) hash = Math.imul(hash, 16777619) ^ cells[pos];
  hash ^= hash >>> 16;
  const slot = hash & (records.length - 1);
  const offset = slot * width;
  before.set(cells);
  if (records[slot] === line) {
    let pos = 0;
    while (pos < cells.length && cells[pos] === inputs[offset + pos]) pos++;
    if (pos === cells.length) {
      const result = changed[slot];
      if (result > 0) for (let index = 0; index < cells.length; index++) cells[index] = outputs[offset + index];
      return result;
    }
  }
  records[slot] = line;
  inputs.set(cells, offset);
  ctx.pool.work -= cells.length;
  const result = solveLine(info, cells);
  changed[slot] = result;
  if (result > 0) outputs.set(cells, offset);
  return result;
}

// seed: null for "all lines", else an array of line ids to start from
// (rows 0..H-1, cols H..H+W-1). Returns 'solved' | 'stuck' | 'contradiction'.
function propagate(ctx, grid, seed) {
  const { p, rowInfo, colInfo, colBuf, before, queued: inQ } = ctx;
  const { width: W, height: H } = p;
  inQ.fill(0);
  const queue = [];
  const push = (l) => { if (!inQ[l]) { inQ[l] = 1; queue.push(l); } };
  if (seed === null) for (let i = 0; i < H + W; i++) push(i); else for (const l of seed) push(l);
  let head = 0;
  while (head < queue.length) {
    const line = queue[head++]; inQ[line] = 0;
    if (line < H) {
      const y = line;
      const row = grid.subarray(y * W, (y + 1) * W);
      const changed = solveCached(ctx, line, rowInfo[y], row);
      if (changed < 0) return 'contradiction';
      if (changed > 0) for (let x = 0; x < W; x++) if (row[x] !== before[x]) push(H + x);
    } else {
      const x = line - H;
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
      const changed = solveCached(ctx, line, colInfo[x], colBuf);
      if (changed < 0) return 'contradiction';
      if (changed > 0) for (let y = 0; y < H; y++) if (colBuf[y] !== before[y]) { grid[y * W + x] = colBuf[y]; push(y); }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) return 'stuck';
  return 'solved';
}

// Enumerate up to `cap` completions of one line consistent with its current
// cells, walking the DP state graph. Returns an array of Int8Array(0/1), or
// null when there are more than cap.
function enumerateLine(info, cells, cap) {
  const { n, S, trans0, trans1, B, accept } = info;
  B.fill(0);
  const bN = n * S;
  for (let s = 0; s < S; s++) if (accept[s]) B[bN + s] = 1;
  for (let pos = n - 1; pos >= 0; pos--) {
    const known = cells[pos];
    const bRow = pos * S, bNext = (pos + 1) * S;
    for (let s = 0; s < S; s++) {
      if (known !== 1) { const s2 = trans0[s]; if (s2 >= 0 && B[bNext + s2]) { B[bRow + s] = 1; continue; } }
      if (known !== 0) { const s2 = trans1[s]; if (s2 >= 0 && B[bNext + s2]) B[bRow + s] = 1; }
    }
  }
  if (!B[0]) return [];
  const out = [];
  const cur = new Int8Array(n);
  (function walk(pos, s) {
    if (out.length > cap) return;
    if (pos === n) { out.push(cur.slice()); return; }
    const known = cells[pos];
    for (let v = 0; v <= 1; v++) {
      if (known !== -1 && known !== v) continue;
      const s2 = v === 0 ? trans0[s] : trans1[s];
      if (s2 >= 0 && B[(pos + 1) * S + s2]) { cur[pos] = v; walk(pos + 1, s2); if (out.length > cap) return; }
    }
  })(0, 0);
  return out.length > cap ? null : out;
}

// ---- search -----------------------------------------------------------------
// Probe every unknown at the root. Inside DFS, probe the tightest line and
// use one of three deterministic rules to choose the next assignment.
export function solvePuzzle(p, nodeBudget, opts = {}) {
  const probeMaxU = opts.probeMaxU ?? 12;
  const { width: W, height: H } = p;
  const pool = opts.pool ?? { nodes: nodeBudget, work: Infinity };
  const ctx = makeCtx(p, pool);
  const trials = [new Int8Array(W * H), new Int8Array(W * H)];
  const support = new LineSolver(Math.max(W, H));
  const lineCells = new Uint8Array(Math.max(W, H));
  const failed = opts.failed ?? new Set();
  const guesser = opts.branch === 'belief' ? new Beliefs(W, H, p.rows, p.cols) : null;
  let bestKnown = 0;
  let nodes = 0;
  let depthLimit = false;
  const exhausted = () => depthLimit || nodes >= nodeBudget || pool.nodes <= 0 || pool.work <= 0;
  function spendNode() {
    nodes++;
    pool.nodes--;
  }

  function lineProbability(grid, clue, length, first, step, pos) {
    pool.work -= length * clue.length;
    for (let index = 0; index < length; index++) {
      const value = grid[first + index * step];
      lineCells[index] = value === -1 ? 0 : 2 - value;
    }
    return support.solve(lineCells, length, clue, true) ? support.probability[pos] : 0.5;
  }

  function preferredValue(grid, x, y) {
    const row = lineProbability(grid, p.rows[y], W, y * W, 1, x);
    const col = lineProbability(grid, p.cols[x], H, x, W, y);
    return row + col >= 1 ? 1 : 0;
  }

  function minUnknownLine(grid, scope) {
    let bestU = Infinity, bestLine = -1;
    for (let y = 0; y < H; y++) {
      if (scope && !scope.lines[y]) continue;
      let u = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === -1) u++;
      if (u > 0 && u < bestU) { bestU = u; bestLine = y; }
    }
    for (let x = 0; x < W; x++) {
      if (scope && !scope.lines[H + x]) continue;
      let u = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === -1) u++;
      if (u > 0 && u < bestU) { bestU = u; bestLine = H + x; }
    }
    return { u: bestU, line: bestLine };
  }

  // Propagate, then probe; mutates grid. Returns propagate-style status.
  function propagateProbe(grid, seed, scope) {
    let st = propagate(ctx, grid, seed);
    if (st !== 'stuck') return st;
    const full = seed === null;
    for (let round = 0; round < 16; round++) {
      const cellsIdx = [];
      if (full) {
        for (let cell = 0; cell < grid.length; cell++) if (grid[cell] === -1) cellsIdx.push(cell);
      } else {
        const { u, line } = minUnknownLine(grid, scope);
        if (line < 0) return 'solved';
        if (u > probeMaxU) return 'stuck';
        if (line < H) { for (let x = 0; x < W; x++) if (grid[line * W + x] === -1) cellsIdx.push(line * W + x); }
        else { const x = line - H; for (let y = 0; y < H; y++) if (grid[y * W + x] === -1) cellsIdx.push(y * W + x); }
      }
      let progressed = false;
      for (const idx of cellsIdx) {
        if (grid[idx] !== -1) continue;
        const dirty = [(idx / W) | 0, H + idx % W];
        let contraMask = 0;
        for (let side = 0; side < 2; side++) {
          if (exhausted()) return 'stuck';
          spendNode();
          const trial = trials[side];
          trial.set(grid);
          trial[idx] = 1 - side;
          const status = propagate(ctx, trial, dirty);
          if (status === 'solved') {
            grid.set(trial);
            return 'solved';
          }
          if (status === 'contradiction') contraMask |= 1 << side;
        }
        if (contraMask === 3) return 'contradiction';
        if (contraMask !== 0) {
          grid.set(trials[contraMask === 1 ? 1 : 0]);
          progressed = true;
        } else if (full) {
          const sharedLines = [];
          for (let cell = 0; cell < grid.length; cell++) {
            const value = trials[0][cell];
            if (grid[cell] !== -1 || value === -1 || value !== trials[1][cell]) continue;
            grid[cell] = value;
            sharedLines.push((cell / W) | 0, H + cell % W);
          }
          if (sharedLines.length > 0) {
            st = propagate(ctx, grid, sharedLines);
            if (st !== 'stuck') return st;
            progressed = true;
          }
        }
      }
      if (!progressed) return 'stuck';
    }
    return 'stuck';
  }

  function components(grid, scope) {
    const cells = [];
    const count = scope ? scope.cells.length : grid.length;
    for (let pos = 0; pos < count; pos++) {
      const cell = scope ? scope.cells[pos] : pos;
      if (grid[cell] !== -1) continue;
      cells.push(cell);
      if (cells.length > 384) return null;
    }
    if (cells.length < 2) return null;
    const parents = Int16Array.from({ length: H + W }, (_, line) => line);
    function root(line) {
      while (parents[line] !== line) {
        parents[line] = parents[parents[line]];
        line = parents[line];
      }
      return line;
    }
    for (const cell of cells) {
      const row = (cell / W) | 0;
      const col = H + cell % W;
      parents[root(row)] = root(col);
    }
    const groups = new Map();
    for (const cell of cells) {
      const row = (cell / W) | 0;
      const col = H + cell % W;
      const id = root(row);
      let group = groups.get(id);
      if (!group) {
        group = { cells: [], lines: new Uint8Array(H + W) };
        groups.set(id, group);
      }
      group.cells.push(cell);
      group.lines[row] = 1;
      group.lines[col] = 1;
    }
    return groups.size > 1 ? [...groups.values()].sort((a, b) => a.cells.length - b.cells.length) : null;
  }

  function dfs(grid, seed, scope = null, guide = null, depth = 0) {
    const st = seed === undefined ? 'stuck' : propagateProbe(grid, seed, scope);
    if (st === 'contradiction') return null;
    if (st === 'solved') return grid;
    if (scope && scope.cells.every(cell => grid[cell] !== -1)) return grid;
    if (depth >= 768) depthLimit = true;
    if (exhausted()) return null;
    const key = Buffer.from(grid.buffer, grid.byteOffset, grid.byteLength).toString('latin1');
    if (failed.has(key)) return null;
    const islands = components(grid, scope);
    let result = grid;
    if (islands) {
      for (const island of islands) {
        result = dfs(result, undefined, island, guide, depth + 1);
        if (!result) break;
      }
    } else {
      result = branch(grid, scope, guide, depth);
    }
    if (!result && !exhausted() && failed.size < 1024) failed.add(key);
    return result;
  }

  function branch(grid, scope, guide, depth) {
    // Branch on the unknown cell minimizing rowUnknowns + colUnknowns.
    const rowU = new Int32Array(H), colU = new Int32Array(W);
    let unknown = 0;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== -1) continue;
      rowU[(cell / W) | 0]++;
      colU[cell % W]++;
      unknown++;
    }
    bestKnown = Math.max(bestKnown, grid.length - unknown);
    if (guesser && !scope && (!guide || guide.unknown - unknown >= 360) && pool.work > grid.length * 160) {
      pool.work -= grid.length * 160;
      const beliefs = guesser.estimate(Uint8Array.from(grid, value => value < 0 ? 0 : 2 - value), 18, 0.58);
      if (beliefs) guide = { beliefs, unknown };
    }
    let bc = -1, bs = Infinity;
    const candidates = [];
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== -1) continue;
      const row = (i / W) | 0;
      if (scope && !scope.lines[row]) continue;
      const s = rowU[row] + colU[i % W] - 14 * Math.abs(guide?.beliefs[i] ?? 0);
      if (s < bs) { bs = s; bc = i; }
      if (opts.branch === 'impact' && (candidates.length < 5 || s < candidates[4].score)) {
        const place = candidates.findIndex(candidate => s < candidate.score);
        candidates.splice(place < 0 ? candidates.length : place, 0, { cell: i, score: s });
        if (candidates.length > 5) candidates.pop();
      }
    }
    if (candidates.length > 0) return impactBranch(grid, scope, candidates, depth);
    if (bc < 0) return grid;
    const bx = bc % W, by = (bc / W) | 0;
    const odds = guide?.beliefs[bc] ?? 0;
    const preferred = Math.abs(odds) >= 1 ? Number(odds > 0) : preferredValue(grid, bx, by);
    for (const v of [preferred, 1 - preferred]) {
      spendNode();
      const child = grid.slice();
      child[bc] = v;
      const out = dfs(child, [by, H + bx], scope, guide, depth + 1);
      if (out) return out;
      if (exhausted()) return null;
    }
    return null;
  }

  function impactBranch(grid, scope, candidates, depth) {
    let bestPair = null;
    let bestImpact = -1;
    for (const { cell } of candidates) {
      const row = (cell / W) | 0;
      const col = cell % W;
      const dirty = [row, H + col];
      const losses = [0, 0];
      const contradictions = [false, false];
      for (let value = 0; value < 2; value++) {
        if (exhausted()) return null;
        spendNode();
        const trial = trials[value];
        trial.set(grid);
        trial[cell] = value;
        const status = propagate(ctx, trial, dirty);
        if (status === 'solved') return trial.slice();
        if (status === 'contradiction') {
          contradictions[value] = true;
          continue;
        }
        for (let i = 0; i < grid.length; i++) if (grid[i] < 0 && trial[i] >= 0) losses[value]++;
      }
      if (contradictions[0] && contradictions[1]) return null;
      if (contradictions[0] || contradictions[1]) {
        return dfs(trials[contradictions[0] ? 1 : 0].slice(), undefined, scope, null, depth + 1);
      }
      const impact = 4 * Math.min(...losses) + Math.max(...losses);
      if (impact > bestImpact) {
        const preferred = preferredValue(grid, col, row);
        bestPair = [trials[preferred].slice(), trials[1 - preferred].slice()];
        bestImpact = impact;
      }
    }
    for (const child of bestPair ?? []) {
      const result = dfs(child, undefined, scope, null, depth + 1);
      if (result || exhausted()) return result;
    }
    return null;
  }

  const start = opts.initial?.slice() ?? new Int8Array(W * H).fill(-1);
  const solved = dfs(start, opts.initial ? undefined : null);
  if (solved) return { grid: solved, solved: true, nodes, root: start, failed, bestKnown };
  return { grid: start, solved: false, nodes, root: start, failed, bestKnown };
}

export function gridText(p, grid) {
  const lines = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === 1 ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

// Per-puzzle node budget: a pure function of the puzzle's size. Tuned so the
// whole set's worst case stays inside the 60 s wall on one core: puzzles
// that propagation + probing cannot crack quickly are cut by node count
// (never by the clock), keeping two runs byte-identical.
export function budgetFor(p) {
  const cells = p.width * p.height;
  return Math.max(5000, Math.min(20000, cells * 30));
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const pool = { nodes: 150_000, work: 80_000_000 };
  const puzzles = readdirSync(I).sort().map(id => ({
    id,
    puzzle: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')),
    result: null,
  }));
  for (const branch of ['cell', 'belief', 'impact']) {
    const pending = puzzles.filter(entry => !entry.result?.solved);
    if (branch !== 'cell') pending.sort((a, b) => b.result.bestKnown / (b.puzzle.width * b.puzzle.height) - a.result.bestKnown / (a.puzzle.width * a.puzzle.height));
    for (let index = 0; index < pending.length; index++) {
      const entry = pending[index];
      const { puzzle, result } = entry;
      if (result && (pool.nodes <= 0 || pool.work <= 0)) break;
      const budget = branch === 'cell' ? budgetFor(puzzle) : Math.ceil(pool.nodes / (pending.length - index) / (branch === 'belief' ? 2 : 1));
      entry.result = solvePuzzle(puzzle, budget, { pool, branch, initial: result?.root, failed: result?.failed });
    }
  }
  for (const entry of puzzles) {
    const { id, puzzle, result } = entry;
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, result.grid));
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) main();
