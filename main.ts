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

// Nonogram solver for make.fun nonogram-solver-01.
// Pure Node, no dependencies. Line solving via a state DP (forward/backward
// reachability over (block, run) states) + deterministic DFS with a node
// budget. No clock is ever consulted for search decisions: branch order and
// budgets are pure functions of the puzzle, so two runs agree byte for byte.
//
// Usage like the kit starter:
//   MAKEFUN_INPUT_DIR=<in> MAKEFUN_OUTPUT_DIR=<out> node main.ts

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
  if (S <= 96 && !info.patterns) {
    const masks = [emptyLoops, finalStates, filledAdvances, emptyAdvances, filledAdvances | emptyAdvances];
    info.words = Int32Array.from(masks.flatMap(mask => [0n, 32n, 64n].map(shift => Number((mask >> shift) & 0xffffffffn))));
    info.wordPrefixes = new Int32Array(3 * n);
  }
  return info;
}

// cells: Int8Array of -1 unknown / 0 empty / 1 filled, length info.n.
// Returns -1 on contradiction, else the number of cells newly determined.
function solveLine(info, cells) {
  if (info.patterns) return solvePatterns(info.patterns, cells);
  if (info.words) return solveWordLine(info, cells);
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
function propagate(ctx, grid, seed, trace = null) {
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
      if (changed < 0) {
        if (trace) trace.conflict = line;
        return 'contradiction';
      }
      if (changed > 0) {
        const tick = trace ? ++trace.tick : 0;
        for (let x = 0; x < W; x++) if (row[x] !== before[x]) {
          if (trace) { trace.time[y * W + x] = tick; trace.cause[y * W + x] = line; }
          push(H + x);
        }
      }
    } else {
      const x = line - H;
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
      const changed = solveCached(ctx, line, colInfo[x], colBuf);
      if (changed < 0) {
        if (trace) trace.conflict = line;
        return 'contradiction';
      }
      if (changed > 0) {
        const tick = trace ? ++trace.tick : 0;
        for (let y = 0; y < H; y++) if (colBuf[y] !== before[y]) {
          const cell = y * W + x;
          if (trace) { trace.time[cell] = tick; trace.cause[cell] = line; }
          grid[cell] = colBuf[y];
          push(y);
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) return 'stuck';
  return 'solved';
}

class Nogoods {
  private readonly keys = new Set<string>();
  private readonly byLiteral = new Map<number, Uint16Array[]>();

  add(literals: number[]): void {
    const key = literals.slice().sort((first, second) => first - second).join(',');
    if (this.keys.size >= 128 || this.keys.has(key)) return;
    this.keys.add(key);
    const clause = Uint16Array.from(literals);
    for (const literal of clause) {
      const bucket = this.byLiteral.get(literal);
      if (bucket) bucket.push(clause);
      else this.byLiteral.set(literal, [clause]);
    }
  }

  get size(): number { return this.keys.size; }

  conflicts(grid: Int8Array, literal: number, pool): boolean {
    const clauses = this.byLiteral.get(literal);
    if (!clauses) return false;
    for (const clause of clauses) {
      let matched = true;
      let comparisons = 0;
      for (const member of clause) {
        comparisons++;
        if (grid[member >>> 1] === (member & 1)) continue;
        matched = false;
        break;
      }
      pool.work -= comparisons;
      if (matched) return true;
    }
    return false;
  }
}

// Replay the guess on its parent board. Follow the incompatible line back to
// the known inputs that made it impossible, then validate those inputs alone.
function conflictSubset(ctx, root: Int8Array, parent: Int8Array, guess: number, room: () => boolean, evidence): number[] | null {
  const { width, height } = ctx.p;
  const replay = parent.slice();
  const guessedCell = guess >>> 1;
  replay[guessedCell] = guess & 1;
  const trace = { tick: 1, conflict: -1, time: new Uint16Array(root.length), cause: new Int16Array(root.length).fill(-1) };
  for (let cell = 0; cell < root.length; cell++) if (root[cell] < 0 && replay[cell] >= 0) trace.time[cell] = 1;
  const dirty = [(guessedCell / width) | 0, height + guessedCell % width];
  if (propagate(ctx, replay, dirty, trace) !== 'contradiction' || !room()) return null;
  evidence.contradictions++;
  const pending = [];
  const seen = new Uint8Array(root.length);
  function visitLine(line, priorTo, reduced = null) {
    const row = line < height;
    const first = row ? line * width : line - height;
    const step = row ? 1 : width;
    const length = row ? width : height;
    for (let pos = 0; pos < length; pos++) {
      if (reduced && reduced[pos] < 0) continue;
      const cell = first + pos * step;
      if (seen[cell] || trace.time[cell] === 0 || trace.time[cell] >= priorTo) continue;
      seen[cell] = 1;
      if (trace.cause[cell] >= 0) pending.push(cell);
    }
  }
  const line = trace.conflict;
  const row = line < height;
  const first = row ? line * width : line - height;
  const step = row ? 1 : width;
  const length = row ? width : height;
  const info = row ? ctx.rowInfo[line] : ctx.colInfo[line - height];
  const reduced = Int8Array.from({ length }, (_, pos) => replay[first + pos * step]);
  const candidate = new Int8Array(length);
  for (let pos = 0; pos < length && room(); pos++) {
    const cell = first + pos * step;
    if (root[cell] >= 0 || reduced[pos] < 0) continue;
    const value = reduced[pos];
    reduced[pos] = -1;
    candidate.set(reduced);
    ctx.pool.work -= length;
    if (solveLine(info, candidate) >= 0) reduced[pos] = value;
  }
  visitLine(line, trace.tick + 1, reduced);
  while (pending.length > 0) {
    const cell = pending.pop();
    visitLine(trace.cause[cell], trace.time[cell]);
  }
  const subset = [];
  if (seen[guessedCell]) subset.push(guess);
  for (let cell = 0; cell < root.length; cell++) {
    if (cell !== guessedCell && trace.time[cell] === 1 && seen[cell]) subset.push(cell * 2 + replay[cell]);
  }
  evidence.shortest = Math.min(evidence.shortest, subset.length);
  if (subset.length === 0 || subset.length > 256 || !room()) return null;
  evidence.properSubsets++;

  replay.set(root);
  for (const literal of subset) replay[literal >>> 1] = literal & 1;
  return propagate(ctx, replay, null) === 'contradiction' ? subset : null;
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
// Probe every unknown at the root and at the first shallow belief state.
// Deeper nodes selectively probe the tightest lines before branching.
export function solvePuzzle(p, nodeBudget, opts = {}) {
  const { width: W, height: H } = p;
  const pool = opts.pool ?? { nodes: nodeBudget, work: Infinity };
  const ctx = makeCtx(p, pool);
  const trials = [new Int8Array(W * H), new Int8Array(W * H)];
  const support = new LineSolver(Math.max(W, H));
  const lineCells = new Uint8Array(Math.max(W, H));
  const nogoods = opts.nogoods ?? new Nogoods();
  let nextLearning = 0;
  let learningChecks = 0;
  let nogoodHits = 0;
  const evidence = { contradictions: 0, properSubsets: 0, shortest: W * H };
  const guesser = opts.branch === 'belief' ? new Beliefs(W, H, p.rows, p.cols) : null;
  const [beliefRounds, damping, reverse, refreshDistance, beliefBias] = opts.guide ??
    (Math.max(W, H) >= 60 ? [24, 0.68, false, 420, 20] : [18, 0.58, false, 360, 14]);
  const beliefBands = new Uint8Array(Math.ceil(W * H / 180) + 1);
  let refreshes = 0;
  const refreshCap = Math.ceil(W * H / 240) + 4;
  let bestKnown = 0;
  let deepest = 0;
  let nodes = 0;
  let depthCuts = 0;
  let shallowScanned = false;
  let widestScannedDepth = 0;
  let deepProbes = Math.min(2000, Math.floor(nodeBudget / 12));
  const workFloor = opts.workFloor ?? 0;
  const nodeCost = Math.ceil(W * H / 64);
  const exhausted = () => nodes >= nodeBudget || pool.nodes <= 0 || pool.work <= workFloor;
  function spendNode() {
    nodes++;
    pool.nodes--;
    pool.work -= nodeCost;
  }

  function learn(parent, guess) {
    const room = () => pool.work - workFloor >= 250 * W * H;
    if (!parent || learningChecks >= 96 || nodes < nextLearning || nogoods.size >= 128 || !room()) return;
    nextLearning = nodes + Math.max(24, Math.ceil(nodeBudget / 240));
    learningChecks++;
    const clause = conflictSubset(ctx, start, parent, guess, room, evidence);
    if (clause) nogoods.add(clause);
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

  function tightLines(grid, scope) {
    const lines = [];
    const record = (line, unknown) => {
      if (unknown === 0 || (lines.length === 3 && unknown >= lines[2].unknown)) return;
      const before = lines.findIndex(entry => unknown < entry.unknown);
      lines.splice(before === -1 ? lines.length : before, 0, { line, unknown });
      if (lines.length > 3) lines.pop();
    };
    for (let y = 0; y < H; y++) {
      if (scope && !scope.lines[y]) continue;
      let u = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === -1) u++;
      record(y, u);
    }
    for (let x = 0; x < W; x++) {
      if (scope && !scope.lines[H + x]) continue;
      let u = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === -1) u++;
      record(H + x, u);
    }
    return lines;
  }

  // Propagate, then probe; mutates grid. Returns propagate-style status.
  function propagateProbe(grid, seed, scope, depth) {
    let st = propagate(ctx, grid, seed);
    if (st !== 'stuck') return st;
    const shallow = guesser && depth === 1 && !scope && !shallowScanned;
    const full = seed === null || shallow;
    if (shallow) shallowScanned = true;
    if (!full && deepProbes <= 0) return st;
    let wide = false;
    if (!full && grid.length >= 2500 && !scope) {
      let unknown = 0;
      for (let cell = 0; cell < grid.length && unknown <= 384; cell++) if (grid[cell] < 0) unknown++;
      wide = unknown > 384;
      if (wide) {
        if (depth % 12 !== 0 || depth <= widestScannedDepth) return st;
        widestScannedDepth = depth;
      }
    }
    for (let round = 0; round < (shallow || wide ? 1 : 16); round++) {
      const cellsIdx = [];
      if (full) {
        for (let cell = 0; cell < grid.length; cell++) if (grid[cell] === -1) cellsIdx.push(cell);
      } else {
        const lines = tightLines(grid, scope);
        if (lines.length === 0) return 'solved';
        const distinct = new Set();
        for (const { line } of lines) {
          const first = line < H ? line * W : line - H;
          const step = line < H ? 1 : W;
          const length = line < H ? W : H;
          const unknowns = [];
          for (let pos = 0; pos < length; pos++) {
            const cell = first + pos * step;
            if (grid[cell] === -1) unknowns.push(cell);
          }
          const take = wide ? Math.min(8, unknowns.length) : unknowns.length;
          for (let pos = 0; pos < take; pos++) distinct.add(unknowns[Math.floor(pos * unknowns.length / take)]);
        }
        cellsIdx.push(...distinct);
      }
      let progressed = false;
      for (const idx of cellsIdx) {
        if (grid[idx] !== -1) continue;
        if (!full && --deepProbes < 0) return 'stuck';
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

  function dfs(grid, seed, scope = null, guide = null, depth = 0, parent = null, guess = -1) {
    deepest = Math.max(deepest, depth);
    const st = seed === undefined ? 'stuck' : propagateProbe(grid, seed, scope, depth);
    if (st === 'contradiction') {
      learn(parent, guess);
      return null;
    }
    if (st === 'solved') return grid;
    if (scope && scope.cells.every(cell => grid[cell] !== -1)) return grid;
    // A depth cut leaves this path undecided. Siblings retain their budgets.
    if (depth >= (opts.depthCap ?? 768)) {
      depthCuts++;
      return null;
    }
    if (exhausted()) return null;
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
    const band = Math.floor((grid.length - unknown) / 180);
    const refreshCost = grid.length * Math.ceil(160 * beliefRounds / 18);
    if (guesser && !scope && refreshes < refreshCap && beliefBands[band] < 2 && (!guide || guide.unknown - unknown >= refreshDistance) && pool.work - workFloor > refreshCost) {
      refreshes++;
      beliefBands[band]++;
      pool.work -= refreshCost;
      const beliefs = guesser.estimate(Uint8Array.from(grid, value => value < 0 ? 0 : 2 - value), beliefRounds, damping, reverse);
      if (beliefs) guide = { beliefs, unknown };
    }
    let bc = -1, bs = Infinity;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== -1) continue;
      const row = (i / W) | 0;
      if (scope && !scope.lines[row]) continue;
      const s = rowU[row] + colU[i % W] - beliefBias * Math.abs(guide?.beliefs[i] ?? 0);
      if (s < bs) { bs = s; bc = i; }
    }
    if (bc < 0) return grid;
    const bx = bc % W, by = (bc / W) | 0;
    const odds = guide?.beliefs[bc] ?? 0;
    const preferred = Math.abs(odds) >= 1 ? Number(odds > 0) : preferredValue(grid, bx, by);
    for (const v of [preferred, 1 - preferred]) {
      if (exhausted()) return null;
      spendNode();
      const child = grid.slice();
      child[bc] = v;
      const literal = 2 * bc + v;
      if (nogoods.conflicts(child, literal, pool)) {
        nogoodHits++;
        continue;
      }
      const out = dfs(child, [by, H + bx], scope, guide, depth + 1, grid, literal);
      if (out) return out;
    }
    return null;
  }

  const start = opts.initial?.slice() ?? new Int8Array(W * H).fill(-1);
  const solved = dfs(start, opts.initial ? undefined : null);
  return { grid: solved ?? start, solved: solved !== null, nodes, root: start, nogoods, bestKnown, depthCuts, deepest, refreshes, learningChecks, nogoodHits, evidence };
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
  if (Math.max(p.width, p.height) >= 60) return 90_000;
  return Math.max(10_000, cells * 24);
}

export function solveSet(puzzles, onAttempt = () => {}) {
  const largeCount = puzzles.filter(({ puzzle }) => Math.min(puzzle.width, puzzle.height) >= 60).length;
  const ceiling = largeCount >= 7 ? 210_000_000 : 235_000_000;
  const compactWork = solveCompactPuzzles(puzzles, onAttempt);
  const placementWork = placementPasses(puzzles, ceiling - compactWork - 44_000_000, onAttempt);
  const primaryWork = Math.max(0, ceiling - compactWork - placementWork - 28_000_000);
  const pool = { nodes: 950_000, work: primaryWork };
  for (const branch of ['belief', 'cell']) {
    const pending = puzzles.filter(entry => !entry.result?.solved);
    if (branch === 'cell') pending.sort((a, b) => b.result.bestKnown / (b.puzzle.width * b.puzzle.height) - a.result.bestKnown / (a.puzzle.width * a.puzzle.height));
    for (let index = 0; index < pending.length; index++) {
      const entry = pending[index];
      const { puzzle, result } = entry;
      if (result && (pool.nodes <= 0 || pool.work <= 0)) break;
      const budget = branch === 'belief' ? budgetFor(puzzle) : Math.min(6000, Math.ceil(pool.nodes / (pending.length - index)));
      // Reserve work for each puzzle that has yet to start its belief pass.
      const reserve = branch === 'belief' ? pending.slice(index + 1).reduce((sum, entry) => sum + 3000 * entry.puzzle.width * entry.puzzle.height, 0) : 0;
      const attemptWork = Math.max(9_000_000, 8600 * puzzle.width * puzzle.height);
      const workFloor = Math.max(reserve, pool.work - attemptWork);
      const before = pool.work;
      entry.result = solvePuzzle(puzzle, budget, { pool, branch, initial: result?.root, nogoods: result?.nogoods, workFloor });
      if (branch === 'belief') entry.beliefProgress = entry.result.bestKnown / entry.result.root.length;
      onAttempt({ id: entry.id, branch, solved: entry.result.solved, nodes: entry.result.nodes, work: before - pool.work, workLeft: pool.work, budget, known: entry.result.bestKnown, cuts: entry.result.depthCuts, deepest: entry.result.deepest, refreshes: entry.result.refreshes, clauses: entry.result.nogoods.size, replays: entry.result.learningChecks, hits: entry.result.nogoodHits, evidence: entry.result.evidence });
      if (entry.result.solved) entry.result.nogoods = null;
    }
  }
  const workSpent = primaryWork - pool.work;
  // Dense stress sets retain a shorter retry allowance because the primary
  // searches can spend most of the set's work on full-size puzzles.
  const retryLimit = largeCount >= 7 ? 16_000_000 : 128_000_000;
  const extra = { nodes: 180_000, work: Math.min(retryLimit, ceiling - compactWork - placementWork - workSpent) };
  retryLargePuzzles(puzzles, extra, onAttempt);
}

function retryLargePuzzles(puzzles, pool, onAttempt) {
  // Spend the remaining set allowance on large unsolved puzzles after the
  // original passes have completed. Keep their outputs unless a retry solves.
  const pending = puzzles.filter(({ puzzle, result }) => !result.solved && Math.min(puzzle.width, puzzle.height) >= 60);
  pending.sort((first, second) => second.beliefProgress - first.beliefProgress);
  for (const useConflicts of [true, false]) {
    for (const entry of pending) {
      if (entry.result.solved) continue;
      if (pool.nodes <= 0 || pool.work < 7_000_000) return;
      const before = pool.work;
      const workFloor = Math.max(0, before - (useConflicts ? 32_000_000 : 34_000_000));
      const { puzzle } = entry;
      let result;
      if (useConflicts) {
        const blank = new Int8Array(puzzle.width * puzzle.height).fill(-1);
        result = solveWithConflicts(puzzle, blank, pool, { workFloor, rounds: 45, damping: 0.68, bias: 18 });
      } else {
        result = solvePuzzle(puzzle, Math.min(95_000, pool.nodes), {
          pool, workFloor, branch: 'belief', initial: entry.result.root, depthCap: 1000,
          guide: [42, 0.58, false, 400, 50],
        });
      }
      onAttempt({ id: entry.id, branch: useConflicts ? 'conflict-backjump' : 'refined-belief', solved: result.solved, nodes: result.nodes, conflicts: result.conflicts, work: before - pool.work, known: result.bestKnown });
      if (result.solved) entry.result = { solved: true, grid: result.grid };
    }
  }
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const puzzles = readdirSync(I).sort().map(id => ({
    id,
    puzzle: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')),
    result: null,
  }));
  // Materialize a legal grid for every puzzle before starting any search.
  for (const { id, puzzle } of puzzles) {
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), ('.'.repeat(puzzle.width) + '\n').repeat(puzzle.height));
  }
  solveSet(puzzles);
  for (const { id, puzzle, result } of puzzles) {
    if (result?.solved) writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, result.grid));
  }
}

export function solveWithConflicts(puzzle, startingGrid, pool, options = {}) {
  const { width, height } = puzzle;
  const area = width * height;
  const size = height + width;
  const ctx = makeCtx(puzzle, pool);
  const grid = startingGrid.slice();
  const row = Int16Array.from({ length: area }, (_, cell) => Math.floor(cell / width));
  const col = Int16Array.from({ length: area }, (_, cell) => cell % width);
  const rowUnknown = new Int16Array(height);
  const colUnknown = new Int16Array(width);
  const lines = Array.from({ length: size }, (_, line) => {
    const horizontal = line < height;
    return {
      cells: Uint16Array.from({ length: horizontal ? width : height }, (_, offset) => horizontal ? line * width + offset : offset * width + line - height),
      info: horizontal ? ctx.rowInfo[line] : ctx.colInfo[line - height],
      scratch: new Int8Array(horizontal ? width : height),
    };
  });
  const reasons = new Int32Array(area).fill(-1);
  const prefix = new Uint16Array(area);
  const depth = new Uint16Array(area);
  const assignedAt = new Int16Array(area).fill(-1);
  const choices = [];
  const activity = new Float64Array(area);
  const trail = [];
  const clauses = [];
  const watched = new Array(2 * area);
  const queued = new Uint8Array(size);
  const dirty = [];
  let watchedHead = 0;
  let dirtyHead = 0;
  let nodes = 0;
  let conflicts = 0;
  let unknown = 0;
  let bestKnown = 0;
  let bump = 1;
  let restartDistance = options.restart ?? 96;
  let restartAt = restartDistance;
  let reestimates = 0;
  let guideKnown = -area;
  let rootGuide = null;
  let guide = null;
  const model = new Beliefs(width, height, puzzle.rows, puzzle.cols);
  const maxConflicts = options.maxConflicts ?? 18_000;
  const workFloor = options.workFloor ?? 0;
  const exhausted = () => pool.nodes <= 0 || pool.work <= workFloor || conflicts >= maxConflicts;
  const findList = literal => watched[literal] ?? (watched[literal] = []);

  function queue(line) {
    if (queued[line]) return;
    queued[line] = 1;
    dirty.push(line);
  }

  function assign(cell, value, reason, cutoff) {
    grid[cell] = value;
    depth[cell] = choices.length;
    reasons[cell] = reason;
    prefix[cell] = cutoff;
    assignedAt[cell] = trail.length;
    trail.push(cell);
    unknown--;
    rowUnknown[row[cell]]--;
    colUnknown[col[cell]]--;
    queue(row[cell]);
    queue(height + col[cell]);
  }

  function resetQueues() {
    dirty.length = 0;
    dirtyHead = 0;
    queued.fill(0);
  }

  function undo(level) {
    if (level === choices.length) return;
    const keep = choices[level];
    for (let index = trail.length - 1; index >= keep; index--) {
      const cell = trail[index];
      grid[cell] = -1;
      assignedAt[cell] = -1;
      depth[cell] = 0;
      unknown++;
      rowUnknown[row[cell]]++;
      colUnknown[col[cell]]++;
    }
    trail.length = keep;
    watchedHead = Math.min(watchedHead, keep);
    choices.length = level;
    resetQueues();
  }

  function propagateAll() {
    while (watchedHead < trail.length || dirtyHead < dirty.length) {
      if (exhausted()) return -2;
      if (watchedHead < trail.length) {
        const cell = trail[watchedHead++];
        const literal = 2 * cell + grid[cell];
        const bucket = watched[literal];
        if (!bucket) continue;
        let index = 0;
        while (index < bucket.length) {
          if (exhausted()) return -2;
          const id = bucket[index];
          const clause = clauses[id];
          const side = clause.members[clause.watch[0]] === literal ? 0 : 1;
          const otherIndex = clause.watch[1 - side];
          const other = clause.members[otherIndex];
          const otherCell = other >>> 1;
          pool.work -= 2;
          if (grid[otherCell] === 1 - (other & 1)) { index++; continue; }
          let replace = -1;
          for (let k = 0; k < clause.members.length; k++) {
            if (k === otherIndex) continue;
            const candidate = clause.members[k];
            pool.work--;
            if (grid[candidate >>> 1] !== (candidate & 1)) { replace = k; break; }
          }
          if (replace >= 0) {
            clause.watch[side] = replace;
            bucket[index] = bucket[bucket.length - 1];
            bucket.pop();
            findList(clause.members[replace]).push(id);
          } else {
            if (grid[otherCell] >= 0) return size + id;
            assign(otherCell, 1 - (other & 1), size + id, trail.length);
            index++;
          }
        }
        continue;
      }
      const line = dirty[dirtyHead++];
      queued[line] = 0;
      const { cells, info, scratch } = lines[line];
      for (let pos = 0; pos < cells.length; pos++) scratch[pos] = grid[cells[pos]];
      const changed = solveCached(ctx, line, info, scratch);
      if (changed < 0) return line;
      if (changed === 0) continue;
      const cutoff = trail.length;
      for (let pos = 0; pos < cells.length; pos++) {
        const cell = cells[pos];
        if (grid[cell] < 0 && scratch[pos] >= 0) assign(cell, scratch[pos], line, cutoff);
      }
    }
    resetQueues();
    return -1;
  }

  function antecedents(reason, cutoff, pivot, trim = false) {
    if (reason >= size) {
      const result = [];
      for (const literal of clauses[reason - size].members) {
        const cell = literal >>> 1;
        if (cell !== pivot && depth[cell] !== 0) result.push(cell);
      }
      pool.work -= clauses[reason - size].members.length;
      return result;
    }
    const { cells, info } = lines[reason];
    pool.work -= cells.length;
    const positions = [];
    let known = null;
    if (trim) known = new Int8Array(cells.length).fill(-1);
    for (let pos = 0; pos < cells.length; pos++) {
      const cell = cells[pos];
      if (cell === pivot) { if (known) known[pos] = 1 - grid[cell]; continue; }
      if (grid[cell] < 0 || assignedAt[cell] >= cutoff) continue;
      if (known) known[pos] = grid[cell];
      if (depth[cell] !== 0) positions.push(pos);
    }
    if (!known || positions.length <= 4) return positions.map(pos => cells[pos]);
    const ordered = positions.slice().sort((first, second) => depth[cells[second]] - depth[cells[first]]);
    const trial = new Int8Array(cells.length);
    const trimCap = options.trim ?? 16;
    for (let attempt = 0; attempt < Math.min(trimCap, ordered.length) && !exhausted(); attempt++) {
      const pos = ordered[attempt];
      const previous = known[pos];
      known[pos] = -1;
      trial.set(known);
      pool.work -= cells.length;
      if (solveLine(info, trial) >= 0) known[pos] = previous;
    }
    return positions.filter(pos => known[pos] >= 0).map(pos => cells[pos]);
  }

  function explain(conflict) {
    const cause = antecedents(conflict, trail.length, -1, true);
    let highest = 0;
    for (const cell of cause) highest = Math.max(highest, depth[cell]);
    if (highest === 0) return null;
    const seen = new Uint8Array(area);
    const earlier = [];
    let waiting = 0;
    function add(cell) {
      if (seen[cell]) return;
      seen[cell] = 1;
      activity[cell] += bump;
      if (depth[cell] === highest) waiting++;
      else earlier.push(cell);
    }
    for (const cell of cause) add(cell);
    let cursor = trail.length - 1;
    let expanded = 0;
    // Resolve the newest implications until just one assignment remains at
    // the highest level. The others determine where the clause becomes unit.
    for (; cursor >= 0; cursor--) {
      const cell = trail[cursor];
      if (!seen[cell] || depth[cell] !== highest) continue;
      if (waiting === 1) break;
      const reason = reasons[cell];
      if (reason < 0 || exhausted()) return null;
      seen[cell] = 0;
      waiting--;
      for (const parent of antecedents(reason, prefix[cell], cell, expanded++ < 2)) add(parent);
    }
    if (cursor < 0) return null;
    earlier.sort((first, second) => depth[second] - depth[first] || assignedAt[second] - assignedAt[first]);
    const pivot = trail[cursor];
    const members = Uint16Array.from([pivot, ...earlier], cell => 2 * cell + grid[cell]);
    return { members, target: earlier.length === 0 ? 0 : depth[earlier[0]] };
  }

  for (let cell = 0; cell < area; cell++) {
    if (grid[cell] >= 0) continue;
    unknown++;
    rowUnknown[row[cell]]++;
    colUnknown[col[cell]]++;
  }
  for (let line = 0; line < size; line++) queue(line);
  while (!exhausted()) {
    const result = propagateAll();
    if (result < -1) break;
    if (result >= 0) {
      conflicts++;
      const implication = explain(result);
      if (!implication) break;
      const { members, target } = implication;
      undo(target);
      const id = clauses.length;
      clauses.push({ members, watch: [0, 1] });
      if (members.length > 1) {
        findList(members[0]).push(id);
        findList(members[1]).push(id);
      }
      assign(members[0] >>> 1, 1 - (members[0] & 1), size + id, trail.length);
      bump /= 0.97;
      if (bump > 1e80) {
        for (let cell = 0; cell < area; cell++) activity[cell] *= 1e-80;
        bump *= 1e-80;
      }
      continue;
    }
    if (!unknown) return { solved: true, grid, nodes, conflicts, bestKnown: area };
    const known = area - unknown;
    bestKnown = Math.max(bestKnown, known);
    if (conflicts >= restartAt && choices.length > 0) {
      undo(0);
      restartDistance = Math.ceil(restartDistance * 1.45);
      restartAt = conflicts + restartDistance;
      for (let line = 0; line < size; line++) queue(line);
      continue;
    }
    const rounds = reestimates === 0 ? options.rounds ?? 40 : options.laterRounds ?? 15;
    const refreshCost = area * Math.ceil(160 * rounds / 18);
    if (reestimates < 20 && known - guideKnown >= 330 && pool.work - workFloor > refreshCost) {
      pool.work -= refreshCost;
      const estimate = model.estimate(Uint8Array.from(grid, value => value < 0 ? 0 : 2 - value), rounds, options.damping ?? 0.67, options.reverse ?? true);
      if (estimate) {
        rootGuide ??= estimate;
        guide = estimate;
      }
      reestimates++;
      guideKnown = known;
    }
    const preferences = known + 550 < guideKnown ? rootGuide : guide;
    let chosen = -1;
    let best = -Infinity;
    pool.work -= Math.ceil(area / 8);
    for (let cell = 0; cell < area; cell++) {
      if (grid[cell] >= 0) continue;
      const odds = preferences?.[cell] ?? 0;
      const score = (options.activityWeight ?? 22) * activity[cell] / bump + (options.bias ?? 16) * Math.abs(odds) - rowUnknown[row[cell]] - colUnknown[col[cell]];
      if (score > best) { best = score; chosen = cell; }
    }
    if (chosen < 0) break;
    const odds = preferences?.[chosen] ?? 0;
    const value = Number(odds >= 0);
    pool.nodes--;
    nodes++;
    choices.push(trail.length);
    assign(chosen, value, -1, trail.length);
  }
  return { solved: false, grid: startingGrid, nodes, conflicts, bestKnown };
}

// A line automaton fits in three 32-bit words at the contest dimensions.
// Forward states shift up on a run or separator and stay put on a gap.
// The backward sweep keeps only states with a path to an accepting state.
function solveWordLine(info, cells) {
  const { n, words, wordPrefixes } = info;
  const [loop0, loop1, loop2, end0, end1, end2, fill0, fill1, fill2, gap0, gap1, gap2, all0, all1, all2] = words;
  let low = 1, mid = 0, high = 0;
  for (let pos = 0; pos < n; pos++) {
    const slot = 3 * pos;
    wordPrefixes[slot] = low;
    wordPrefixes[slot + 1] = mid;
    wordPrefixes[slot + 2] = high;
    const value = cells[pos];
    const a = low & (value === 1 ? fill0 : value === 0 ? gap0 : all0);
    const b = mid & (value === 1 ? fill1 : value === 0 ? gap1 : all1);
    const c = high & (value === 1 ? fill2 : value === 0 ? gap2 : all2);
    low = (a << 1) | (value === 1 ? 0 : low & loop0);
    mid = (b << 1) | (a >>> 31) | (value === 1 ? 0 : mid & loop1);
    high = (c << 1) | (b >>> 31) | (value === 1 ? 0 : high & loop2);
    if (!(low | mid | high)) return -1;
  }
  if (!((low & end0) | (mid & end1) | (high & end2))) return -1;
  low = end0;
  mid = end1;
  high = end2;
  let changed = 0;
  for (let pos = n - 1; pos >= 0; pos--) {
    const value = cells[pos];
    const a = (low >>> 1) | (mid << 31);
    const b = (mid >>> 1) | (high << 31);
    const c = high >>> 1;
    const white0 = value === 1 ? 0 : (low & loop0) | (a & gap0);
    const white1 = value === 1 ? 0 : (mid & loop1) | (b & gap1);
    const white2 = value === 1 ? 0 : (high & loop2) | (c & gap2);
    const black0 = value === 0 ? 0 : a & fill0;
    const black1 = value === 0 ? 0 : b & fill1;
    const black2 = value === 0 ? 0 : c & fill2;
    if (value === -1) {
      const slot = 3 * pos;
      const p = wordPrefixes[slot], q = wordPrefixes[slot + 1], r = wordPrefixes[slot + 2];
      const canWhite = Boolean((p & white0) | (q & white1) | (r & white2));
      const canBlack = Boolean((p & black0) | (q & black1) | (r & black2));
      if (canWhite !== canBlack) {
        cells[pos] = Number(canBlack);
        changed++;
      }
    }
    low = white0 | black0;
    mid = white1 | black1;
    high = white2 | black2;
  }
  return changed;
}

// Sum-product messages on a lattice of block placements. An optional space
// moves right and a complete black run advances to the next block. Using
// white as the unit weight makes a run's weight a single prefix difference.
class PlacementBeliefs {
  readonly lines;
  readonly rows;
  readonly cols;
  readonly forward;
  readonly transfer;
  readonly back;
  readonly black;
  readonly white;
  readonly prefix;
  readonly blocked;
  readonly prior;

  constructor(puzzle) {
    const { width, height } = puzzle;
    const n = Math.max(width, height) + 2;
    this.rows = new Float64Array(width * height);
    this.cols = new Float64Array(width * height);
    this.forward = new Float64Array(n * n);
    this.transfer = new Float64Array(n * n);
    this.back = new Float64Array(n);
    this.black = new Float64Array(n);
    this.white = new Float64Array(n);
    this.prefix = new Float64Array(n);
    this.blocked = new Uint8Array(n);
    this.prior = new Float64Array(n);
    this.lines = [...puzzle.rows, ...puzzle.cols].map((clues, index) => {
      const row = index < height;
      const length = row ? width : height;
      const starts = [];
      let packed = 0;
      for (let j = 0; j < clues.length; j++) {
        starts.push(packed);
        packed += clues[j] + Number(j + 1 < clues.length);
      }
      return {
        clues, starts, packed, length, row,
        cells: Uint16Array.from({ length }, (_, j) => row ? index * width + j : j * width + index - height),
      };
    });
  }

  sweep(grid, damping) {
    const { forward, transfer, back, white, black, prefix, blocked, prior } = this;
    for (let l = 0; l < this.lines.length; l++) {
      const { cells, clues, starts, row, packed, length } = this.lines[l];
      const incoming = row ? this.cols : this.rows;
      const outgoing = row ? this.rows : this.cols;
      const slack = length - packed;
      const stride = slack + 1;
      for (let j = 0; j < length; j++) {
        const c = cells[j];
        const field = grid[c] < 0 ? Math.max(-8, Math.min(8, incoming[c])) : 0;
        prior[j] = field;
        prefix[j + 1] = prefix[j] + field;
        blocked[j + 1] = blocked[j] + Number(grid[c] === 0);
      }
      forward[0] = 1;
      for (let s = 1; s <= slack; s++) forward[s] = grid[cells[s - 1]] === 1 ? 0 : forward[s - 1];
      for (let k = 0; k < clues.length; k++) {
        const base = starts[k];
        const size = clues[k];
        const sep = Number(k + 1 < clues.length);
        const offset = k * stride;
        let left = 0;
        for (let s = 0; s <= slack; s++) {
          const begin = base + s, end = begin + size;
          const weight = blocked[end] === blocked[begin] && (!sep || grid[cells[end]] !== 1)
            ? Math.exp(prefix[end] - prefix[begin]) : 0;
          transfer[offset + s] = weight;
          left = weight * forward[offset + s] + (s > 0 && grid[cells[end + sep - 1]] !== 1 ? left : 0);
          forward[offset + stride + s] = left;
        }
      }
      const last = clues.length * stride;
      if (!(forward[last + slack] > 0)) return false;
      white.fill(0, 0, length);
      black.fill(0, 0, length);
      back[slack] = 1;
      for (let s = slack - 1; s >= 0; s--) {
        back[s] = grid[cells[packed + s]] === 1 ? 0 : back[s + 1];
        white[packed + s] = forward[last + s] * back[s];
      }
      for (let k = clues.length - 1; k >= 0; k--) {
        const base = starts[k], size = clues[k], offset = k * stride;
        let right = 0;
        for (let s = slack; s >= 0; s--) {
          const begin = base + s, end = begin + size;
          const count = forward[offset + s];
          const run = transfer[offset + s] * back[s];
          const mass = run * count;
          if (mass > 0) {
            for (let j = begin; j < end; j++) black[j] += mass;
            if (k + 1 < clues.length) white[end] += mass;
          }
          if (grid[cells[begin]] === 1) right = 0;
          white[begin] += right * count;
          back[s] = right = right + run;
        }
      }
      for (let j = 0; j < length; j++) {
        const c = cells[j];
        if (grid[c] >= 0) continue;
        const field = Math.max(-10, Math.min(10, Math.log(black[j] / white[j]) - prior[j]));
        outgoing[c] += damping * (field - outgoing[c]);
      }
    }
    return true;
  }
}

// Merge the best paths arriving from the left (a space) and from the
// preceding block. The two transitions describe disjoint pattern sets.
function bestPatterns(line, grid, fields, count) {
  const { cells, clues, starts, length, packed } = line;
  const slack = length - packed, stride = slack + 1;
  const scores = new Float64Array((clues.length + 1) * stride * count).fill(-Infinity);
  const parent = new Int16Array(scores.length);
  const prefix = new Float64Array(length + 1), whites = new Uint8Array(length + 1);
  for (let i = 0; i < length; i++) {
    prefix[i + 1] = prefix[i] + fields[cells[i]];
    whites[i + 1] = whites[i] + Number(grid[cells[i]] === 0);
  }
  scores[0] = 0;
  for (let s = 1; s <= slack; s++) {
    if (grid[cells[s - 1]] !== 1) scores[s * count] = scores[(s - 1) * count];
  }
  for (let k = 0; k < clues.length; k++) {
    const size = clues[k], separator = Number(k + 1 < clues.length);
    for (let s = 0; s <= slack; s++) {
      const begin = starts[k] + s, end = begin + size;
      const from = (k * stride + s) * count, to = from + stride * count;
      const canRun = whites[begin] === whites[end] && (!separator || grid[cells[end]] !== 1);
      const canSkip = s > 0 && grid[cells[end + separator - 1]] !== 1;
      const weight = prefix[end] - prefix[begin];
      let runRank = 0, skipRank = 0;
      for (let rank = 0; rank < count; rank++) {
        const run = canRun && runRank < count ? scores[from + runRank] + weight : -Infinity;
        const skip = canSkip && skipRank < count ? scores[to - count + skipRank] : -Infinity;
        if (run === -Infinity && skip === -Infinity) break;
        if (run >= skip) {
          scores[to + rank] = run;
          parent[to + rank] = runRank++;
        } else {
          scores[to + rank] = skip;
          parent[to + rank] = ~skipRank++;
        }
      }
    }
  }
  const patterns = [];
  for (let rank = 0; rank < count; rank++) {
    if (scores[(clues.length * stride + slack) * count + rank] === -Infinity) break;
    const pattern = new Int8Array(length);
    let block = clues.length, s = slack, index = rank;
    while (block > 0) {
      const previous = parent[(block * stride + s) * count + index];
      if (previous < 0) {
        s--;
        index = ~previous;
      } else {
        block--;
        index = previous;
        const start = starts[block] + s;
        pattern.fill(1, start, start + clues[block]);
      }
    }
    patterns.push(pattern);
  }
  return patterns;
}

// Alternate messages between the horizontal and vertical placement lattices.
// Keep the messages between batches of decisions, including after backtracking.
// They supply preferences only. Exact propagation checks every assignment.
function placeCells(puzzle, pool, refreshEvery, rounds, damping) {
  const { width, height } = puzzle;
  const area = width * height;
  const model = new PlacementBeliefs(puzzle);
  const ctx = makeCtx(puzzle, pool);
  const blank = new Int8Array(area).fill(-1);
  const scores = new Float64Array(area);
  const stack = [];
  let grid = blank.slice(), seed = null;
  let refresh = true, since = refreshEvery;
  while (pool.nodes > 0 && pool.work > 0) {
    const status = propagate(ctx, grid, seed);
    if (status === 'solved') return grid;
    if (status === 'contradiction') {
      const point = stack.pop();
      if (!point) break;
      grid = point.grid;
      grid[point.cell] = 1 - point.value;
      seed = [Math.floor(point.cell / width), height + point.cell % width];
      pool.nodes--;
      since++;
      continue;
    }
    if (since >= refreshEvery) {
      const limit = refresh ? 36 : rounds;
      refresh = false;
      for (let r = 0; r < limit && pool.work >= 3 * area; r++) {
        pool.work -= 3 * area;
        if (!model.sweep(grid, damping)) break;
      }
      for (let c = 0; c < area; c++) scores[c] = model.rows[c] + model.cols[c];
      since = 0;
    }
    let chosen = -1, best = -1;
    for (let c = 0; c < area; c++) {
      if (grid[c] >= 0) continue;
      const certainty = Math.abs(scores[c]);
      if (certainty > best) { chosen = c; best = certainty; }
    }
    if (chosen < 0) break;
    const value = Number(scores[chosen] >= 0);
    stack.push({ grid, cell: chosen, value });
    grid = grid.slice();
    grid[chosen] = value;
    seed = [Math.floor(chosen / width), height + chosen % width];
    since++;
    pool.nodes--;
    pool.work -= Math.ceil(area / 8);
  }
  return null;
}

// Fix a whole line when most of its remaining bits have high confidence.
// The four highest-weight distinct patterns provide alternative branches.
function placeLines(puzzle, pool) {
  const { width, height } = puzzle;
  const area = width * height;
  const ctx = makeCtx(puzzle, pool);
  const model = new PlacementBeliefs(puzzle);
  const blank = new Int8Array(area).fill(-1);
  const risk = new Float64Array(area);
  const pending = [{ grid: blank, dirty: null }];
  let first = true;
  while (pending.length && pool.nodes > 0 && pool.work > 0) {
    const { grid, dirty } = pending.pop();
    pool.nodes--;
    const status = propagate(ctx, grid, dirty);
    if (status === 'contradiction') continue;
    if (status === 'solved') return grid;
    const rounds = first ? 32 : 4;
    first = false;
    for (let r = 0; r < rounds && pool.work > 0; r++) {
      pool.work -= 3 * area;
      if (!model.sweep(grid, 0.65)) break;
    }
    for (let c = 0; c < area; c++) {
      risk[c] = grid[c] < 0 ? 1 / (1 + Math.exp(Math.abs(model.rows[c] + model.cols[c]))) : 0;
    }
    let picked = null, best = Infinity;
    for (const line of model.lines) {
      let sum = 0, unknown = 0;
      for (const c of line.cells) {
        if (grid[c] >= 0) continue;
        sum += risk[c];
        unknown++;
      }
      if (unknown && sum < best) { best = sum; picked = line; }
    }
    if (!picked) break;
    const incoming = picked.row ? model.cols : model.rows;
    const patterns = bestPatterns(picked, grid, incoming, 4);
    const changed = [];
    for (const c of picked.cells) {
      if (grid[c] < 0) changed.push(picked.row ? height + c % width : Math.floor(c / width));
    }
    for (let i = patterns.length - 1; i >= 0; i--) {
      const child = grid.slice();
      for (let j = 0; j < picked.length; j++) child[picked.cells[j]] = patterns[i][j];
      pending.push({ grid: child, dirty: changed });
    }
  }
  return null;
}

function solveCompactPuzzles(entries, onAttempt) {
  const pool = { nodes: 65_000, work: 32_000_000 };
  for (const entry of entries) {
    const { puzzle } = entry;
    if (Math.min(puzzle.width, puzzle.height) >= 36 || pool.nodes <= 0 || pool.work <= 0) continue;
    const before = pool.work;
    const result = solvePuzzle(puzzle, budgetFor(puzzle), { pool, branch: 'belief', workFloor: Math.max(0, before - 8_000_000) });
    if (result.solved) entry.result = { solved: true, grid: result.grid };
    onAttempt({ id: entry.id, branch: 'compact-belief', solved: result.solved, nodes: result.nodes, work: before - pool.work });
  }
  return 32_000_000 - pool.work;
}

function placementPasses(entries, ceiling, onAttempt) {
  let remainingWork = Math.min(145_000_000, ceiling);
  const initial = remainingWork;
  let remainingNodes = 48_000;
  // Give each puzzle one short pass before revisiting unresolved puzzles.
  for (const strategy of ['cells', 'patterns', 'slower-cells']) {
    for (const entry of entries) {
      const { puzzle } = entry;
      if (entry.result?.solved || Math.min(puzzle.width, puzzle.height) < 36) continue;
      if (remainingWork <= 0 || remainingNodes <= 0) break;
      const nodes = Math.min(4000, remainingNodes), work = Math.min(9_000_000, remainingWork);
      const slice = { nodes, work };
      let grid;
      if (strategy === 'patterns') grid = placeLines(puzzle, slice);
      else if (strategy === 'cells') grid = placeCells(puzzle, slice, 12, 4, 0.65);
      else grid = placeCells(puzzle, slice, 20, 6, 0.55);
      remainingWork -= work - slice.work;
      remainingNodes -= nodes - slice.nodes;
      if (grid) entry.result = { grid, solved: true };
      onAttempt({ id: entry.id, branch: strategy, solved: Boolean(grid), nodes: nodes - slice.nodes, work: work - slice.work });
    }
  }
  return initial - remainingWork;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) main();
