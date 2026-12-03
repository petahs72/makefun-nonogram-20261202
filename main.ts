// Nonogram solver v7: active-state counting DP + mask cache + probing + placement branching.
// Reads /input/i001..i010/puzzle.txt (or MAKEFUN_INPUT_DIR), writes /output/<id>/solution.txt.
// Budget counted in work units, never the clock: two runs agree byte for byte.
import { readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { join } from "node:path";

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR || "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || "/output";
const DEBUG = !!process.env.NONO_DEBUG;
const CAP = 1e12;

// ---- per-line automaton -----------------------------------------------------
function buildAutomaton(blocks, n) {
  const B = blocks.length;
  const offset = [];
  let S = 0;
  for (let b = 0; b < B; b++) { offset.push(S); S += blocks[b] + 1; }
  const FINAL = S; S += 1;
  const idx = (b, r) => offset[b] + r;
  const trans0 = new Int32Array(S).fill(-1);
  const trans1 = new Int32Array(S).fill(-1);
  const accept = new Uint8Array(S);
  for (let b = 0; b < B; b++) {
    for (let r = 0; r <= blocks[b]; r++) {
      const s = idx(b, r);
      if (r === 0) trans0[s] = idx(b, 0);
      else if (r === blocks[b]) trans0[s] = b + 1 < B ? idx(b + 1, 0) : FINAL;
      if (r < blocks[b]) trans1[s] = idx(b, r + 1);
    }
  }
  trans0[FINAL] = FINAL;
  accept[FINAL] = 1;
  if (B > 0) accept[idx(B - 1, blocks[B - 1])] = 1;
  const start = B > 0 ? idx(0, 0) : FINAL;
  const pred0 = Array.from({ length: S }, () => []);
  const pred1 = Array.from({ length: S }, () => []);
  for (let s = 0; s < S; s++) {
    if (trans0[s] >= 0) pred0[trans0[s]].push(s);
    if (trans1[s] >= 0) pred1[trans1[s]].push(s);
  }
  return {
    S, trans0, trans1, pred0, pred1, accept, start,
    F: new Float64Array((n + 1) * S),
    Bk: new Float64Array((n + 1) * S),
    activeF: Array.from({ length: n + 1 }, () => []),
    cache: new Map(),
  };
}

function dpSolve(auto, cells) {
  const n = cells.length, S = auto.S, F = auto.F, Bk = auto.Bk;
  const { trans0, trans1, pred0, pred1, accept, start, activeF } = auto;
  F.fill(0); Bk.fill(0);
  F[start] = 1;
  let active = activeF[0]; active.length = 0; active.push(start);
  for (let pos = 0; pos < n; pos++) {
    const c = cells[pos], base = pos * S, nb = (pos + 1) * S;
    const next = activeF[pos + 1]; next.length = 0;
    for (let ai = 0; ai < active.length; ai++) {
      const s = active[ai], val = F[base + s];
      if (c !== 1) { const t = trans0[s]; if (t >= 0) { if (F[nb + t] === 0) next.push(t); F[nb + t] = Math.min(CAP, F[nb + t] + val); } }
      if (c !== 0) { const t = trans1[s]; if (t >= 0) { if (F[nb + t] === 0) next.push(t); F[nb + t] = Math.min(CAP, F[nb + t] + val); } }
    }
    if (!next.length) return null;
    active = next;
  }
  let total = 0;
  let bActive = [];
  for (let ai = 0; ai < active.length; ai++) {
    const s = active[ai];
    if (accept[s]) { Bk[n * S + s] = 1; total += F[n * S + s]; bActive.push(s); }
  }
  if (!total) return null;
  for (let pos = n - 1; pos >= 0; pos--) {
    const c = cells[pos], base = pos * S, nb = (pos + 1) * S;
    const prev = [];
    for (let ai = 0; ai < bActive.length; ai++) {
      const t = bActive[ai], bv = Bk[nb + t];
      if (c !== 1) for (const s of pred0[t]) { if (Bk[base + s] === 0) prev.push(s); Bk[base + s] = Math.min(CAP, Bk[base + s] + bv); }
      if (c !== 0) for (const s of pred1[t]) { if (Bk[base + s] === 0) prev.push(s); Bk[base + s] = Math.min(CAP, Bk[base + s] + bv); }
    }
    bActive = prev;
  }
  const canFill = new Uint8Array(n), canEmpty = new Uint8Array(n), ratio = new Float64Array(n);
  for (let pos = 0; pos < n; pos++) {
    const c = cells[pos], base = pos * S, nb = (pos + 1) * S;
    let f = 0, e = 0;
    const act = activeF[pos];
    for (let ai = 0; ai < act.length; ai++) {
      const s = act[ai];
      if (!Bk[base + s]) continue;
      const fv = F[base + s];
      if (c !== 1) { const t = trans0[s]; if (t >= 0) e += fv * Bk[nb + t]; }
      if (c !== 0) { const t = trans1[s]; if (t >= 0) f += fv * Bk[nb + t]; }
    }
    if (!f && !e) return null;
    canFill[pos] = f > 0 ? 1 : 0;
    canEmpty[pos] = e > 0 ? 1 : 0;
    ratio[pos] = f / (f + e);
  }
  return { total: Math.min(CAP, total), canFill, canEmpty, ratio };
}

// weighted counting DP for BP messages: fixed cells (-1/0/1), w1[pos]=weight for 1
function dpWeighted(auto, fixed, w1) {
  const n = fixed.length, S = auto.S, F = auto.F, Bk = auto.Bk;
  const { trans0, trans1, pred0, pred1, accept, start, activeF } = auto;
  F.fill(0); Bk.fill(0);
  F[start] = 1;
  let active = activeF[0]; active.length = 0; active.push(start);
  for (let pos = 0; pos < n; pos++) {
    const c = fixed[pos], base = pos * S, nb = (pos + 1) * S;
    const wv1 = c === 0 ? 0 : c === 1 ? 1 : w1[pos];
    const wv0 = c === 1 ? 0 : c === 0 ? 1 : 1 - w1[pos];
    const next = activeF[pos + 1]; next.length = 0;
    for (let ai = 0; ai < active.length; ai++) {
      const s = active[ai], val = F[base + s];
      if (wv0 > 0) { const t = trans0[s]; if (t >= 0) { if (F[nb + t] === 0) next.push(t); F[nb + t] += val * wv0; } }
      if (wv1 > 0) { const t = trans1[s]; if (t >= 0) { if (F[nb + t] === 0) next.push(t); F[nb + t] += val * wv1; } }
    }
    if (!next.length) return null;
    let mx = 0;
    for (const t of next) if (F[nb + t] > mx) mx = F[nb + t];
    if (mx > 0 && (mx < 1e-200 || mx > 1e200)) for (const t of next) F[nb + t] /= mx;
    active = next;
  }
  let total = 0;
  let bActive = [];
  for (let ai = 0; ai < active.length; ai++) {
    const s = active[ai];
    if (accept[s]) { Bk[n * S + s] = 1; total += F[n * S + s]; bActive.push(s); }
  }
  if (!total) return null;
  for (let pos = n - 1; pos >= 0; pos--) {
    const c = fixed[pos], base = pos * S, nb = (pos + 1) * S;
    const wv1 = c === 0 ? 0 : c === 1 ? 1 : w1[pos];
    const wv0 = c === 1 ? 0 : c === 0 ? 1 : 1 - w1[pos];
    const prev = [];
    for (let ai = 0; ai < bActive.length; ai++) {
      const t = bActive[ai], bv = Bk[nb + t];
      if (wv0 > 0) for (const s of pred0[t]) { if (Bk[base + s] === 0) prev.push(s); Bk[base + s] += bv * wv0; }
      if (wv1 > 0) for (const s of pred1[t]) { if (Bk[base + s] === 0) prev.push(s); Bk[base + s] += bv * wv1; }
    }
    let mx = 0;
    for (const s of prev) if (Bk[base + s] > mx) mx = Bk[base + s];
    if (mx > 0 && (mx < 1e-200 || mx > 1e200)) for (const s of prev) Bk[base + s] /= mx;
    bActive = prev;
  }
  const marg = new Float64Array(n);
  for (let pos = 0; pos < n; pos++) {
    const c = fixed[pos], base = pos * S, nb = (pos + 1) * S;
    if (c !== -1) { marg[pos] = c; continue; }
    const wv1 = w1[pos], wv0 = 1 - w1[pos];
    let f = 0, e = 0;
    const act = activeF[pos];
    for (let ai = 0; ai < act.length; ai++) {
      const s = act[ai];
      if (!Bk[base + s]) continue;
      const fv = F[base + s];
      const t0 = trans0[s]; if (t0 >= 0) e += fv * wv0 * Bk[nb + t0];
      const t1 = trans1[s]; if (t1 >= 0) f += fv * wv1 * Bk[nb + t1];
    }
    marg[pos] = (f + e) > 0 ? f / (f + e) : 0.5;
  }
  return { marg, total };
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function enumeratePlacements(cells, blocks, cap) {
  const n = cells.length, out = [];
  const cur = new Int8Array(n);
  const suffixMin = new Array(blocks.length + 1).fill(0);
  for (let i = blocks.length - 1; i >= 0; i--) suffixMin[i] = suffixMin[i + 1] + blocks[i] + 1;
  function rec(pos, bi) {
    if (out.length >= cap) return;
    if (bi === blocks.length) {
      for (let i = pos; i < n; i++) { if (cells[i] === 1) return; cur[i] = 0; }
      out.push(Int8Array.from(cur)); return;
    }
    const len = blocks[bi], restMin = suffixMin[bi + 1];
    for (let start = pos; start + len + restMin <= n; start++) {
      let ok = true;
      for (let i = pos; i < start; i++) { if (cells[i] === 1) { ok = false; break; } cur[i] = 0; }
      if (!ok) break;
      for (let i = start; i < start + len; i++) { if (cells[i] === 0) { ok = false; break; } cur[i] = 1; }
      if (!ok) continue;
      if (start + len < n) {
        if (cells[start + len] === 1) continue;
        cur[start + len] = 0;
        rec(start + len + 1, bi + 1);
      } else rec(start + len, bi + 1);
      if (out.length >= cap) return;
    }
  }
  rec(0, 0);
  return out;
}

// ---- puzzle solver ---------------------------------------------------------
function solvePuzzle(W, H, rowClues, colClues, workBudget) {
  const grid = new Int8Array(W * H).fill(-1);
  const at = (x, y) => y * W + x;
  let work = 0;
  let attemptLimit = workBudget;
  let beliefs = null;
  let noiseArr = null;
  let noiseScale = 0;
  const useFullProbing = W * H <= 2200;
  const rowAuto = rowClues.map(c => buildAutomaton(c, W));
  const colAuto = colClues.map(c => buildAutomaton(c, H));
  const rowTotal = new Float64Array(H).fill(Infinity);
  const colTotal = new Float64Array(W).fill(Infinity);
  // per-line filled/empty bit masks (three uint32 each, up to 96 cells) for cache keys
  const rF = [new Uint32Array(H), new Uint32Array(H), new Uint32Array(H)];
  const rE = [new Uint32Array(H), new Uint32Array(H), new Uint32Array(H)];
  const cF = [new Uint32Array(W), new Uint32Array(W), new Uint32Array(W)];
  const cE = [new Uint32Array(W), new Uint32Array(W), new Uint32Array(W)];
  const lineBuf = new Int8Array(Math.max(W, H));

  function fixCell(x, y, v) {
    grid[at(x, y)] = v;
    const bitX = (1 << (x & 31)) >>> 0, bitY = (1 << (y & 31)) >>> 0;
    if (v === 1) { rF[x >> 5][y] |= bitX; cF[y >> 5][x] |= bitY; }
    else { rE[x >> 5][y] |= bitX; cE[y >> 5][x] |= bitY; }
  }
  function snapshot() {
    return {
      g: Int8Array.from(grid),
      rF: rF.map(a => Uint32Array.from(a)), rE: rE.map(a => Uint32Array.from(a)),
      cF: cF.map(a => Uint32Array.from(a)), cE: cE.map(a => Uint32Array.from(a)),
      rT: Float64Array.from(rowTotal), cT: Float64Array.from(colTotal),
    };
  }
  function restore(s) {
    grid.set(s.g);
    for (let w = 0; w < 3; w++) { rF[w].set(s.rF[w]); rE[w].set(s.rE[w]); cF[w].set(s.cF[w]); cE[w].set(s.cE[w]); }
    rowTotal.set(s.rT); colTotal.set(s.cT);
  }

  function solveLine(isRow, i) {
    const auto = isRow ? rowAuto[i] : colAuto[i];
    const key = isRow ? rF[0][i] + "," + rF[1][i] + "," + rF[2][i] + "," + rE[0][i] + "," + rE[1][i] + "," + rE[2][i]
                      : cF[0][i] + "," + cF[1][i] + "," + cF[2][i] + "," + cE[0][i] + "," + cE[1][i] + "," + cE[2][i];
    let res = auto.cache.get(key);
    if (res === undefined) {
      const len = isRow ? W : H;
      const cells = lineBuf.subarray(0, len);
      if (isRow) { for (let x = 0; x < W; x++) cells[x] = grid[at(x, i)]; }
      else { for (let y = 0; y < H; y++) cells[y] = grid[at(i, y)]; }
      work += len * auto.S / 200;
      res = dpSolve(auto, Int8Array.from(cells));
      auto.cache.set(key, res);
    } else work += 1;
    if (res) { if (isRow) rowTotal[i] = res.total; else colTotal[i] = res.total; }
    return res;
  }

  function lineUnknowns(isRow, i) {
    let c = 0;
    if (isRow) { for (let x = 0; x < W; x++) if (grid[at(x, i)] === -1) c++; }
    else { for (let y = 0; y < H; y++) if (grid[at(i, y)] === -1) c++; }
    return c;
  }

  function propagate(rowQ, colQ) {
    const inR = new Uint8Array(H), inC = new Uint8Array(W);
    const rq = [...rowQ], cq = [...colQ];
    rq.forEach(y => inR[y] = 1); cq.forEach(x => inC[x] = 1);
    while (rq.length || cq.length) {
      while (rq.length) {
        const y = rq.pop(); inR[y] = 0;
        const p = solveLine(true, y);
        if (!p) return false;
        for (let x = 0; x < W; x++) {
          if (grid[at(x, y)] !== -1) continue;
          if (p.canFill[x] && !p.canEmpty[x]) { fixCell(x, y, 1); if (!inC[x]) { cq.push(x); inC[x] = 1; } }
          else if (p.canEmpty[x] && !p.canFill[x]) { fixCell(x, y, 0); if (!inC[x]) { cq.push(x); inC[x] = 1; } }
        }
      }
      while (cq.length) {
        const x = cq.pop(); inC[x] = 0;
        const p = solveLine(false, x);
        if (!p) return false;
        for (let y = 0; y < H; y++) {
          if (grid[at(x, y)] !== -1) continue;
          if (p.canFill[y] && !p.canEmpty[y]) { fixCell(x, y, 1); if (!inR[y]) { rq.push(y); inR[y] = 1; } }
          else if (p.canEmpty[y] && !p.canFill[y]) { fixCell(x, y, 0); if (!inR[y]) { rq.push(y); inR[y] = 1; } }
        }
      }
    }
    return true;
  }

  function unknownCount() { let c = 0; for (let i = 0; i < grid.length; i++) if (grid[i] === -1) c++; return c; }

  function bestLine() {
    let best = null;
    for (let y = 0; y < H; y++) {
      if (!lineUnknowns(true, y)) continue;
      if (!best || rowTotal[y] < best.total) best = { isRow: true, i: y, total: rowTotal[y] };
    }
    for (let x = 0; x < W; x++) {
      if (!lineUnknowns(false, x)) continue;
      if (!best || colTotal[x] < best.total) best = { isRow: false, i: x, total: colTotal[x] };
    }
    return best;
  }

  function lineCellsCopy(isRow, i) {
    const len = isRow ? W : H;
    const a = new Int8Array(len);
    if (isRow) { for (let x = 0; x < W; x++) a[x] = grid[at(x, i)]; }
    else { for (let y = 0; y < H; y++) a[y] = grid[at(i, y)]; }
    return a;
  }

  function setLine(isRow, i, placement) {
    const rows = [], cols = [];
    for (let k = 0; k < placement.length; k++) {
      const x = isRow ? k : i, y = isRow ? i : k;
      if (grid[at(x, y)] === -1) {
        fixCell(x, y, placement[k]);
        if (isRow) cols.push(x); else rows.push(y);
      }
    }
    return propagate(rows, cols);
  }

  function applyIntersection(survivors) {
    if (survivors.length === 1) {
      // rebuild masks from survivor grid
      const g = survivors[0];
      for (let j = 0; j < grid.length; j++) if (grid[j] === -1 && g[j] !== -1) fixCell(j % W, (j / W) | 0, g[j]);
      return true;
    }
    let changed = false;
    const rows = [], cols = [];
    for (let j = 0; j < grid.length; j++) {
      if (grid[j] !== -1) continue;
      const v = survivors[0][j];
      if (v === -1) continue;
      let all = true;
      for (let s = 1; s < survivors.length; s++) if (survivors[s][j] !== v) { all = false; break; }
      if (all) { fixCell(j % W, (j / W) | 0, v); changed = true; rows.push((j / W) | 0); cols.push(j % W); }
    }
    if (changed && !propagate(rows, cols)) return null;
    return changed;
  }

  // placement-intersection probing on a line. Returns null=contradiction, else changed?
  function lineProbe(bl, cap) {
    const cells = lineCellsCopy(bl.isRow, bl.i);
    const clues = bl.isRow ? rowClues[bl.i] : colClues[bl.i];
    const placements = enumeratePlacements(cells, clues, cap);
    if (!placements.length) return null;
    const survivors = [];
    for (const pl of placements) {
      const snap = snapshot();
      if (setLine(bl.isRow, bl.i, pl)) survivors.push(Int8Array.from(grid));
      restore(snap);
      if (work >= attemptLimit) break;
    }
    if (!survivors.length) return null;
    return applyIntersection(survivors);
  }

  // failed-literal probing on cells of a line
  function cellProbeLine(bl) {
    let changed = false;
    const len = bl.isRow ? W : H;
    for (let k = 0; k < len; k++) {
      const x = bl.isRow ? k : bl.i, y = bl.isRow ? bl.i : k;
      if (grid[at(x, y)] !== -1) continue;
      if (work >= attemptLimit) return changed;
      const results = [];
      for (const v of [1, 0]) {
        const snap = snapshot();
        fixCell(x, y, v);
        const ok = propagate([y], [x]);
        results.push(ok ? Int8Array.from(grid) : null);
        restore(snap);
        if (work >= attemptLimit) break;
      }
      const [a, b] = results;
      if (!a && !b) return null;
      const r = applyIntersection([a, b].filter(Boolean));
      if (r === null) return null;
      if (r) changed = true;
    }
    return changed;
  }

  // full probing round over all unknown cells (most constrained first)
  function probeRoundFull() {
    let changed = false;
    const lineU = [], colU = [];
    for (let y = 0; y < H; y++) lineU.push(lineUnknowns(true, y));
    for (let x = 0; x < W; x++) colU.push(lineUnknowns(false, x));
    const cells = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === -1) cells.push(i);
    cells.sort((a, b) => (lineU[(a / W) | 0] + colU[a % W]) - (lineU[(b / W) | 0] + colU[b % W]) || a - b);
    for (const idx of cells) {
      if (grid[idx] !== -1) continue;
      if (work >= attemptLimit) return changed;
      const x = idx % W, y = (idx / W) | 0;
      const results = [];
      for (const v of [1, 0]) {
        const snap = snapshot();
        fixCell(x, y, v);
        const ok = propagate([y], [x]);
        results.push(ok ? Int8Array.from(grid) : null);
        restore(snap);
        if (work >= attemptLimit) break;
      }
      const [a, b] = results;
      if (!a && !b) return null;
      const r = applyIntersection([a, b].filter(Boolean));
      if (r === null) return null;
      if (r) changed = true;
    }
    return changed;
  }

  // BP beliefs at current grid state (used only for ordering heuristics)
  function computeBeliefs() {
    const mR = new Float64Array(W * H).fill(0.5);
    const mC = new Float64Array(W * H).fill(0.5);
    const rowFixed = new Int8Array(W), colFixed = new Int8Array(H);
    const wRow = new Float64Array(W), wCol = new Float64Array(H);
    const damp = 0.35;
    for (let it = 0; it < 120; it++) {
      let maxChange = 0;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) { rowFixed[x] = grid[at(x, y)]; wRow[x] = mC[at(x, y)]; }
        const r = dpWeighted(rowAuto[y], rowFixed, wRow);
        if (!r) return null;
        work += W * rowAuto[y].S / 200;
        for (let x = 0; x < W; x++) {
          const old = mR[at(x, y)];
          const nv = Math.min(1 - 1e-6, Math.max(1e-6, old + damp * (r.marg[x] - old)));
          mR[at(x, y)] = nv;
          maxChange = Math.max(maxChange, Math.abs(nv - old));
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) { colFixed[y] = grid[at(x, y)]; wCol[y] = mR[at(x, y)]; }
        const r = dpWeighted(colAuto[x], colFixed, wCol);
        if (!r) return null;
        work += H * colAuto[x].S / 200;
        for (let y = 0; y < H; y++) {
          const old = mC[at(x, y)];
          const nv = Math.min(1 - 1e-6, Math.max(1e-6, old + damp * (r.marg[y] - old)));
          mC[at(x, y)] = nv;
          maxChange = Math.max(maxChange, Math.abs(nv - old));
        }
      }
      if (maxChange < 1e-4) break;
    }
    const bel = new Float64Array(W * H);
    for (let i = 0; i < W * H; i++) {
      const a = mR[i] * mC[i], b = (1 - mR[i]) * (1 - mC[i]);
      bel[i] = a / (a + b);
    }
    return bel;
  }

  function beliefEff(x, y) {
    let p = beliefs ? beliefs[at(x, y)] : 0.5;
    if (noiseArr && noiseScale > 0) {
      const lo = Math.log(p + 1e-9) - Math.log(1 - p + 1e-9) + noiseArr[at(x, y)] * noiseScale;
      p = 1 / (1 + Math.exp(-lo));
    }
    return Math.min(1 - 1e-6, Math.max(1e-6, p));
  }

  // k-best placements of a line by cross-ratio weights, generated in score order via A*
  function kBestPlacements(isRow, i, cells, cross, K) {
    const auto = isRow ? rowAuto[i] : colAuto[i];
    const n = cells.length, S = auto.S, B = auto.Bk;
    const { trans0, trans1, accept, start } = auto;
    const w0 = new Float64Array(n), w1 = new Float64Array(n);
    for (let k = 0; k < n; k++) {
      w0[k] = cells[k] === 1 ? Infinity : -Math.log(1 - cross[k] + 1e-9);
      w1[k] = cells[k] === 0 ? Infinity : -Math.log(cross[k] + 1e-9);
    }
    B.fill(Infinity);
    for (let s = 0; s < S; s++) if (accept[s]) B[n * S + s] = 0;
    for (let pos = n - 1; pos >= 0; pos--) {
      const base = pos * S, nb = (pos + 1) * S;
      for (let s = 0; s < S; s++) {
        let best = Infinity;
        const t0 = trans0[s]; if (t0 >= 0 && w0[pos] < Infinity) best = Math.min(best, w0[pos] + B[nb + t0]);
        const t1 = trans1[s]; if (t1 >= 0 && w1[pos] < Infinity) best = Math.min(best, w1[pos] + B[nb + t1]);
        B[base + s] = best;
      }
    }
    if (B[start] === Infinity) return [];
    // binary heap of {f, seq, pos, s, cost, prefix}
    const heap = [];
    let seq = 0;
    const push = item => {
      heap.push(item);
      let c = heap.length - 1;
      while (c > 0) { const p = (c - 1) >> 1; if (heap[p].f < heap[c].f || (heap[p].f === heap[c].f && heap[p].seq < heap[c].seq)) break;[heap[p], heap[c]] = [heap[c], heap[p]]; c = p; }
    };
    const pop = () => {
      const top = heap[0], last = heap.pop();
      if (heap.length) {
        heap[0] = last;
        let c = 0;
        for (;;) {
          let l = 2 * c + 1, r = l + 1, m = c;
          if (l < heap.length && (heap[l].f < heap[m].f || (heap[l].f === heap[m].f && heap[l].seq < heap[m].seq))) m = l;
          if (r < heap.length && (heap[r].f < heap[m].f || (heap[r].f === heap[m].f && heap[r].seq < heap[m].seq))) m = r;
          if (m === c) break;[heap[m], heap[c]] = [heap[c], heap[m]]; c = m;
        }
      }
      return top;
    };
    push({ f: B[start], seq: seq++, pos: 0, s: start, cost: 0, prefix: new Int8Array(0) });
    const out = [];
    let expansions = 0;
    while (heap.length && out.length < K && expansions < 200000) {
      const node = pop();
      expansions++;
      if (node.pos === n) { if (accept[node.s]) out.push(node.prefix); continue; }
      const pos = node.pos, s = node.s;
      const t0 = trans0[s];
      if (t0 >= 0 && w0[pos] < Infinity) {
        const cost = node.cost + w0[pos], f = cost + B[(pos + 1) * S + t0];
        if (f < Infinity) { const pre = new Int8Array(pos + 1); pre.set(node.prefix); pre[pos] = 0; push({ f, seq: seq++, pos: pos + 1, s: t0, cost, prefix: pre }); }
      }
      const t1 = trans1[s];
      if (t1 >= 0 && w1[pos] < Infinity) {
        const cost = node.cost + w1[pos], f = cost + B[(pos + 1) * S + t1];
        if (f < Infinity) { const pre = new Int8Array(pos + 1); pre.set(node.prefix); pre[pos] = 1; push({ f, seq: seq++, pos: pos + 1, s: t1, cost, prefix: pre }); }
      }
    }
    work += expansions / 20;
    return out;
  }

  // focused probing: unknown cells in lines with few unknowns
  function probeRoundFocused(maxLineU) {
    let changed = false;
    const lineU = [], colU = [];
    for (let y = 0; y < H; y++) lineU.push(lineUnknowns(true, y));
    for (let x = 0; x < W; x++) colU.push(lineUnknowns(false, x));
    const cells = [];
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== -1) continue;
      const x = i % W, y = (i / W) | 0;
      if (lineU[y] <= maxLineU || colU[x] <= maxLineU) cells.push(i);
    }
    cells.sort((a, b) => Math.min(lineU[(a / W) | 0], colU[a % W]) - Math.min(lineU[(b / W) | 0], colU[b % W]) || a - b);
    for (const idx of cells) {
      if (grid[idx] !== -1) continue;
      if (work >= attemptLimit) return changed;
      const x = idx % W, y = (idx / W) | 0;
      const results = [];
      for (const v of [1, 0]) {
        const snap = snapshot();
        fixCell(x, y, v);
        const ok = propagate([y], [x]);
        results.push(ok ? Int8Array.from(grid) : null);
        restore(snap);
        if (work >= attemptLimit) break;
      }
      const [a, b] = results;
      if (!a && !b) return null;
      const r = applyIntersection([a, b].filter(Boolean));
      if (r === null) return null;
      if (r) changed = true;
    }
    return changed;
  }

  function dfs(depth) {
    if (work >= attemptLimit) return false;
    if (unknownCount() === 0) return true;
    if (useFullProbing) {
      for (let round = 0; round < 4; round++) {
        const pr = probeRoundFull();
        if (pr === null) return false;
        if (unknownCount() === 0) return true;
        if (!pr) break;
        if (work >= attemptLimit) return false;
      }
    } else {
      for (let round = 0; round < 3; round++) {
        const bl = bestLine();
        if (!bl) return true;
        const r = bl.total <= 512 ? lineProbe(bl, 512) : cellProbeLine(bl);
        if (r === null) return false;
        if (unknownCount() === 0) return true;
        if (!r) break;
        if (work >= attemptLimit) return false;
      }
    }
    const bl = bestLine();
    if (!bl) return true;
    if (DEBUG) console.log("depth", depth, "unk", unknownCount(), "bestTotal", bl.total, "work", Math.round(work));
    const cells = lineCellsCopy(bl.isRow, bl.i);
    const clues = bl.isRow ? rowClues[bl.i] : colClues[bl.i];
    const len = bl.isRow ? W : H;
    const cross = new Float64Array(len).fill(0.5);
    for (let k = 0; k < len; k++) {
      const cp = solveLine(!bl.isRow, k);
      const cr = cp ? cp.ratio[bl.isRow ? bl.i : k] : 0.5;
      const x = bl.isRow ? k : bl.i, y = bl.isRow ? bl.i : k;
      const b = beliefEff(x, y);
      const a = b * cr, bb = (1 - b) * (1 - cr);
      cross[k] = Math.min(1 - 1e-6, Math.max(1e-6, a / (a + bb)));
    }
    let ordered;
    if (bl.total <= 2048) {
      const placements = enumeratePlacements(cells, clues, 2048);
      ordered = placements.map(pl => {
        let s = 0;
        for (let k = 0; k < len; k++) s += pl[k] === 1 ? Math.log(cross[k] + 1e-9) : Math.log(1 - cross[k] + 1e-9);
        return { pl, s };
      }).sort((a, b) => b.s - a.s).map(o => o.pl);
    } else {
      ordered = kBestPlacements(bl.isRow, bl.i, cells, cross, 64);
    }
    for (const pl of ordered) {
      const snap = snapshot();
      if (setLine(bl.isRow, bl.i, pl) && dfs(depth + 1)) return true;
      restore(snap);
      if (work >= attemptLimit) return false;
    }
    if (bl.total <= 2048) return false;
    // fall through to single-cell branching for completeness
    const p = solveLine(bl.isRow, bl.i);
    if (!p) return false;
    let bestK = -1, bestScore = -1;
    for (let k = 0; k < cells.length; k++) {
      if (cells[k] !== -1) continue;
      const score = Math.min(p.ratio[k], 1 - p.ratio[k]);
      if (score > bestScore) { bestScore = score; bestK = k; }
    }
    if (bestK < 0) return true;
    const x = bl.isRow ? bestK : bl.i, y = bl.isRow ? bl.i : bestK;
    const order = p.ratio[bestK] >= 0.5 ? [1, 0] : [0, 1];
    for (const v of order) {
      const snap = snapshot();
      fixCell(x, y, v);
      if (propagate([y], [x]) && dfs(depth + 1)) return true;
      restore(snap);
      if (work >= attemptLimit) return false;
    }
    return false;
  }

  const allRows = Array.from({ length: H }, (_, i) => i);
  const allCols = Array.from({ length: W }, (_, i) => i);
  let solved = false;
  if (propagate(allRows, allCols)) {
    if (DEBUG) console.log("after propagate unk", unknownCount(), "work", Math.round(work));
    beliefs = computeBeliefs();
    if (DEBUG) console.log("beliefs done work", Math.round(work));
    const rootSnap = snapshot();
    const slices = useFullProbing ? [workBudget] : [workBudget, 2000000, 4000000];
    for (let attempt = 0; attempt < slices.length && !solved; attempt++) {
      restore(rootSnap);
      const rand = mulberry32(1000 + attempt * 7919);
      noiseArr = new Float64Array(W * H);
      for (let i = 0; i < W * H; i++) noiseArr[i] = rand() * 2 - 1;
      noiseScale = attempt * 0.45;
      attemptLimit = Math.min(workBudget, work + slices[attempt]);
      if (DEBUG) console.log("attempt", attempt, "noiseScale", noiseScale, "limit", Math.round(attemptLimit));
      solved = unknownCount() === 0 || dfs(0);
      if (DEBUG) console.log("attempt", attempt, "solved", solved, "work", Math.round(work));
      if (work >= workBudget) break;
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) grid[i] = 0;
  return { grid, solved, work };
}

function parsePuzzle(text) {
  const lines = text.split(/\r?\n/);
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const clue = s => {
    const t = (s || "").trim();
    if (!t || t === "0") return [];
    return t.split(/\s+/).map(Number);
  };
  const rowClues = [], colClues = [];
  for (let y = 0; y < H; y++) rowClues.push(clue(lines[1 + y]));
  for (let x = 0; x < W; x++) colClues.push(clue(lines[1 + H + x]));
  return { W, H, rowClues, colClues };
}

function main() {
  const only = process.env.NONO_ONLY ? process.env.NONO_ONLY.split(",") : null;
  const ids = only || ["i001", "i002", "i003", "i004", "i005", "i006", "i007", "i008", "i009", "i010"];
  let totalBudget = Number(process.env.NONO_BUDGET || 10000000);
  for (const id of ids) {
    const inPath = join(INPUT_DIR, id, "puzzle.txt");
    if (!existsSync(inPath)) continue;
    const { W, H, rowClues, colClues } = parsePuzzle(readFileSync(inPath, "utf8"));
    const budget = Math.max(20000, Math.min(totalBudget, Math.round(W * H * 600)));
    const { grid, solved, work } = solvePuzzle(W, H, rowClues, colClues, budget);
    totalBudget -= work;
    if (DEBUG) console.log(id, "solved", solved, "work", Math.round(work));
    let out = "";
    for (let y = 0; y < H; y++) {
      let line = "";
      for (let x = 0; x < W; x++) line += grid[y * W + x] === 1 ? "#" : ".";
      out += line + "\n";
    }
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, "solution.txt"), out);
  }
}

main();
