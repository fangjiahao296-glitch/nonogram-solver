// Nonogram solver — written from scratch for make.fun nonogram-solver-01.
// Strategy: exact line solving (forward/backward placement-count DP) to a fixed
// point, probing, depth-first search with a fixed node budget, then a
// deterministic min-conflicts local search for puzzles the exact search leaves
// open. All budgets are counts of work, never the wall clock, so two runs agree
// byte for byte. Every puzzle always gets a well-formed grid written out.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;
const CAP = 1e9;

// Deterministic PRNG (mulberry32). Seeded per puzzle; never Math.random/Date.
function rng(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------- puzzle ----------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const wh = lines[0].split(' ');
  const W = Number(wh[0]), H = Number(wh[1]);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = [], cols = [];
  for (let y = 0; y < H; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < W; x++) cols.push(clue(lines[1 + H + x]));
  return { W, H, rows, cols };
}
function cluesOfLine(cells) {
  const out = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}
function verifyGrid(p, g) {
  const { W, H, rows, cols } = p;
  const line = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) line[x] = g[y * W + x];
    const c = cluesOfLine(line.subarray(0, W));
    if (c.length !== rows[y].length) return false;
    for (let i = 0; i < c.length; i++) if (c[i] !== rows[y][i]) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) line[y] = g[y * W + x];
    const c = cluesOfLine(line.subarray(0, H));
    if (c.length !== cols[x].length) return false;
    for (let i = 0; i < c.length; i++) if (c[i] !== cols[x][i]) return false;
  }
  return true;
}

// ---------- exact line solver (placement-count DP, buffers reused) ----------
// For one line: fwd[j][i] = ways blocks 0..j-1 fit in [0,i); bwd[j][i] = ways
// blocks j..k-1 fit in [i,L). A cell can be empty iff some split (j,c) joins;
// a cell is filled in some placement iff some block covers it with both sides
// joining. Writes deductions into out (same length as line). Returns false on
// contradiction, true otherwise. `cnt` receives the total placement count.
class LineSolver {
  constructor(maxL, maxK) {
    this.maxL = maxL; this.maxK = maxK;
    this.fwd = new Float64Array((maxK + 1) * (maxL + 1));
    this.bwd = new Float64Array((maxK + 1) * (maxL + 2));
    this.canEmpty = new Uint8Array(maxL);
    this.fillMark = new Int32Array(maxL + 1);
    this.noEmptyPref = new Int32Array(maxL + 1);
    this.noFillPref = new Int32Array(maxL + 1);
  }
  // line: Int8Array of 0/1/2, clue: number[], out: Int8Array. Returns {ok, count}
  solve(line, clue, out) {
    const L = line.length, k = clue.length;
    const fwd = this.fwd, bwd = this.bwd;
    const W1 = this.maxL + 1, W2 = this.maxL + 2;
    // prefix counts of EMPTY / FILLED for O(1) range checks
    const ne = this.noEmptyPref, nf = this.noFillPref;
    ne[0] = 0; nf[0] = 0;
    for (let i = 0; i < L; i++) {
      ne[i + 1] = ne[i] + (line[i] === EMPTY ? 1 : 0);
      nf[i + 1] = nf[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a, b) => ne[b] - ne[a] === 0;
    const noFill = (a, b) => nf[b] - nf[a] === 0;
    // forward counts: fwd[j][i] = ways blocks 0..j-1 fit in [0,i)
    for (let i = 0; i <= L; i++) fwd[i] = noFill(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1, prev = (j - 1) * W1;
      fwd[base] = 0;
      for (let i = 1; i <= L; i++) {
        let v = 0;
        if (line[i - 1] !== FILLED) v += fwd[base + i - 1];
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) v += fwd[s];
          else if (s >= 1 && line[s - 1] !== FILLED) v += fwd[prev + s - 1];
        }
        fwd[base + i] = v > CAP ? CAP : v;
      }
    }
    const total = fwd[k * W1 + L];
    if (total === 0) return { ok: false, count: 0 };
    // backward counts: bwd[j][i] = ways blocks j..k-1 fit in [i,L)
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFill(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2, next = (j + 1) * W2;
      bwd[base + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let v = 0;
        if (line[i] !== FILLED) v += bwd[base + i + 1];
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) v += bwd[k * W2 + e];
          else if (e < L && line[e] !== FILLED) v += bwd[next + e + 1];
        }
        bwd[base + i] = v > CAP ? CAP : v;
      }
    }
    // per-cell possibilities
    const canEmpty = this.canEmpty, fillMark = this.fillMark;
    for (let c = 0; c < L; c++) { canEmpty[c] = 0; fillMark[c] = 0; }
    fillMark[L] = 0;
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] > 0 && bwd[j * W2 + c + 1] > 0) { canEmpty[c] = 1; break; }
      }
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const prev = j * W1, next = (j + 1) * W2;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0 ? fwd[s] > 0 : (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] > 0);
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W2 + e] > 0 : (e < L && line[e] !== FILLED && bwd[next + e + 1] > 0);
        if (!right) continue;
        fillMark[s]++; fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const f = run > 0, e = canEmpty[c] === 1;
      if (!f && !e) return { ok: false, count: total };
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return { ok: true, count: total };
  }
}

// ---------- solver ----------
class Solver {
  constructor(p, seed) {
    this.p = p; this.W = p.W; this.H = p.H;
    this.grid = new Int8Array(p.W * p.H);
    let maxK = 0, maxL = Math.max(p.W, p.H);
    for (const c of p.rows) maxK = Math.max(maxK, c.length);
    for (const c of p.cols) maxK = Math.max(maxK, c.length);
    this.maxK = maxK;
    this.ls = new LineSolver(maxL, maxK);
    this.rand = rng(seed);
    this.rowBuf = new Int8Array(p.W); this.rowOut = new Int8Array(p.W);
    this.colBuf = new Int8Array(p.H); this.colOut = new Int8Array(p.H);
    this.rowDirty = new Uint8Array(p.H); this.colDirty = new Uint8Array(p.W);
    this.work = 0; // line solves spent
    this.nodes = 0;
  }
  unknowns() {
    let n = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) n++;
    return n;
  }
  // Propagate to a fixed point. grid mutated in place. Returns status.
  // dirtyRow/dirtyCol (-1 = all) limit which lines start dirty.
  lineSolve(grid, budget, dirtyRow = -1, dirtyCol = -1) {
    const { W, H, rows, cols } = this.p;
    const rd = new Uint8Array(H);
    const cd = new Uint8Array(W);
    if (dirtyRow < 0) rd.fill(1); else rd[dirtyRow] = 1;
    if (dirtyCol < 0) cd.fill(1); else cd[dirtyCol] = 1;
    const rb = this.rowBuf, ro = this.rowOut, cb = this.colBuf, co = this.colOut;
    let work = 0;
    for (let more = true; more;) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rd[y]) continue;
        rd[y] = 0;
        let unk = 0;
        for (let x = 0; x < W; x++) { rb[x] = grid[y * W + x]; if (rb[x] === UNKNOWN) unk++; }
        if (unk === 0) continue;
        if (++work > budget) return { status: 'stuck', work };
        const r = this.ls.solve(rb, rows[y], ro);
        if (!r.ok) return { status: 'contradiction', work };
        for (let x = 0; x < W; x++) if (ro[x] !== rb[x]) { grid[y * W + x] = ro[x]; cd[x] = 1; more = true; }
      }
      for (let x = 0; x < W; x++) {
        if (!cd[x]) continue;
        cd[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) { cb[y] = grid[y * W + x]; if (cb[y] === UNKNOWN) unk++; }
        if (unk === 0) continue;
        if (++work > budget) return { status: 'stuck', work };
        const r = this.ls.solve(cb, cols[x], co);
        if (!r.ok) return { status: 'contradiction', work };
        for (let y = 0; y < H; y++) if (co[y] !== cb[y]) { grid[y * W + x] = co[y]; rd[y] = 1; more = true; }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
    return { status: verifyGrid(this.p, grid) ? 'solved' : 'contradiction', work };
  }
  // One trial: set cell to value on a copy, propagate from its row/col only.
  trial(grid, cell, value, budget) {
    const g = grid.slice();
    g[cell] = value;
    const r = this.lineSolve(g, budget, (cell / this.W) | 0, cell % this.W);
    return { grid: g, status: r.status, work: r.work };
  }
  // Probing: every unknown cell tried both ways; contradictions rule values out.
  probe(grid, budget) {
    let work = 0;
    let r = this.lineSolve(grid, budget);
    work += r.work;
    if (r.status !== 'stuck' || work > budget) return { status: r.status, work };
    for (let moved = true; moved;) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        const a = this.trial(grid, cell, FILLED, budget - work);
        work += a.work;
        if (a.status === 'solved') { grid.set(a.grid); return { status: 'solved', work }; }
        const b = this.trial(grid, cell, EMPTY, budget - work);
        work += b.work;
        if (work > budget) return { status: 'stuck', work };
        if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.grid); return { status: 'solved', work }; }
        if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', work };
        let changed = false;
        if (a.status === 'contradiction') { grid.set(b.grid); changed = true; }
        else if (b.status === 'contradiction') { grid.set(a.grid); changed = true; }
        else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) { grid[i] = a.grid[i]; changed = true; }
          }
          if (changed) {
            const r2 = this.lineSolve(grid, budget - work);
            work += r2.work;
            if (r2.status !== 'stuck') return { status: r2.status, work };
          }
        }
        if (changed) moved = true;
      }
    }
    return { status: 'stuck', work };
  }
  // Branch cell: first unknown cell of the line with the fewest unknowns.
  branchCell(grid) {
    const { W, H } = this;
    let best = -1, bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0, first = -1;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0, first = -1;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    return best;
  }
  // DFS with a fixed node budget. Returns solved grid or null.
  dfs(grid, nodeBudget, depth, dirtyRow = -1, dirtyCol = -1) {
    if (this.nodes >= nodeBudget) return null;
    this.nodes++;
    const r = this.lineSolve(grid, Infinity, dirtyRow, dirtyCol);
    if (r.status === 'contradiction') return null;
    if (r.status === 'solved') return grid;
    if (this.nodes >= nodeBudget) return null;
    const cell = this.branchCell(grid);
    if (cell < 0) return null;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const res = this.dfs(g, nodeBudget, depth + 1, (cell / this.W) | 0, cell % this.W);
      if (res) return res;
      if (this.nodes >= nodeBudget) return null;
    }
    return null;
  }
}

// ---------- min-conflicts local search (bonus stage for big puzzles) ----------
// Cost = sum over columns of the min flips needed to satisfy the column clue.
// A move re-samples one row (keeping line-proven cells) with a chosen cell
// fixed to the value its column's closest pattern wants. Fixed iteration
// budget, seeded PRNG: fully deterministic.
class LocalSearch {
  constructor(p, maxK, maxL) {
    this.p = p; this.W = p.W; this.H = p.H;
    this.f = new Float64Array((maxK + 1) * (maxL + 1));
    this.ch = new Uint8Array((maxK + 1) * (maxL + 1));
    this.df = new Float64Array((maxK + 1) * (maxL + 1));
    this.colD = new Int32Array(p.W);
    this.colPat = new Uint8Array(p.W * p.H); // colPat[x*H + y]
    this.colBuf = new Uint8Array(p.H);
    this.patBuf = new Uint8Array(p.H);
    this.oldD = new Int32Array(p.W);
  }
  // Min flips for column `col` (Uint8Array length H) vs clue; writes argmin pattern into pat (length H). Returns distance.
  colDist(col, clue, pat) {
    const n = col.length, k = clue.length;
    const f = this.f, ch = this.ch;
    const W1 = this.p.H + 1;
    const pref = this.df; // reuse as prefix sums (first n+1 entries)
    pref[0] = 0;
    for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + col[i];
    const INF = 1e9;
    for (let i = 0; i <= n; i++) f[i] = pref[i];
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1, prev = (j - 1) * W1;
      f[base] = INF;
      for (let i = 1; i <= n; i++) {
        let best = f[base + i - 1] + col[i - 1];
        let c = 0;
        const s = i - len;
        if (s >= 0) {
          const fillCost = len - (pref[i] - pref[s]);
          let v;
          if (j === 1) v = f[s] + fillCost;
          else v = f[prev + s - 1] + col[s - 1] + fillCost;
          if (v < best) { best = v; c = 1; }
        }
        f[base + i] = best; ch[base + i] = c;
      }
    }
    let j = k, i = n;
    while (j > 0) {
      if (ch[j * W1 + i] === 1) {
        const len = clue[j - 1], s = i - len;
        for (let t = s; t < i; t++) pat[t] = 1;
        i = s; if (j > 1) i--; j--;
      } else i--;
    }
    return f[k * W1 + n];
  }
  recomputeCol(grid, x) {
    const { W, H } = this;
    const col = this.colBuf;
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    const d = this.colDist(col, this.p.cols[x], this.patBuf);
    this.colD[x] = d;
    for (let y = 0; y < H; y++) this.colPat[x * H + y] = this.patBuf[y];
    return d;
  }
  totalCost(grid) {
    let s = 0;
    for (let x = 0; x < this.W; x++) s += this.recomputeCol(grid, x);
    return s;
  }
  // Sample a random valid placement of a row consistent with `fixed` (Int8Array:
  // 0 free, 1 filled, 2 empty) and with cell `fixPos` set to `fixVal` (or -1).
  // Returns Uint8Array placement or null.
  sampleRow(rowClue, fixed, fixPos, fixVal, rand) {
    const L = fixed.length, k = rowClue.length;
    const f = this.df; // reuse df as the counting table (first (k+1)*(L+1) entries)
    const W1 = L + 1;
    const mustFArr = this.mustFArr || (this.mustFArr = new Uint8Array(128));
    const mustEArr = this.mustEArr || (this.mustEArr = new Uint8Array(128));
    for (let i = 0; i < L; i++) {
      mustFArr[i] = fixed[i] === FILLED || i === fixPos && fixVal === FILLED ? 1 : 0;
      mustEArr[i] = fixed[i] === EMPTY || i === fixPos && fixVal === EMPTY ? 1 : 0;
    }
    // prefix counts of must-empty cells: mustEPref[i] = #mustE in [0,i)
    const mustEPref = this.mustEPref || (this.mustEPref = new Int32Array(128));
    mustEPref[0] = 0;
    for (let i = 0; i < L; i++) mustEPref[i + 1] = mustEPref[i] + mustEArr[i];
    const segFree = (s, e) => mustEPref[e] - mustEPref[s] === 0;
    for (let i = 0; i <= L; i++) {
      let ok = 1;
      for (let j = 0; j < i; j++) if (mustFArr[j]) { ok = 0; break; }
      f[i] = ok;
    }
    for (let j = 1; j <= k; j++) {
      const len = rowClue[j - 1];
      const base = j * W1, prev = (j - 1) * W1;
      f[base] = 0;
      for (let i = 1; i <= L; i++) {
        let v = 0;
        if (!mustFArr[i - 1]) v += f[base + i - 1];
        const s = i - len;
        if (s >= 0 && segFree(s, i)) {
          if (j === 1) v += f[s];
          else if (s >= 1 && !mustFArr[s - 1]) v += f[prev + s - 1];
        }
        f[base + i] = v > CAP ? CAP : v;
      }
    }
    if (f[k * W1 + L] === 0) return null;
    const out = new Uint8Array(L);
    let j = k, i = L;
    while (j > 0) {
      const len = rowClue[j - 1];
      let wEmpty = 0, wBlock = 0;
      if (i > 0 && !mustFArr[i - 1]) wEmpty = f[j * W1 + i - 1];
      const s = i - len;
      if (s >= 0 && segFree(s, i)) {
        if (j === 1) wBlock = f[s];
        else if (s >= 1 && !mustFArr[s - 1]) wBlock = f[(j - 1) * W1 + s - 1];
      }
      const tot = wEmpty + wBlock;
      if (tot === 0) return null;
      if (rand() * tot < wEmpty) i--;
      else { for (let t = s; t < i; t++) out[t] = 1; i = s; if (j > 1) i--; j--; }
    }
    return out;
  }
  // Run the local search on `grid` (partial: UNKNOWN cells are free). `fixedMask`
  // marks line-proven cells (1 = must keep). Returns solved grid or null.
  run(grid, fixedMask, iterations, rand) {
    const { W, H, rows } = this.p;
    const orig = grid.slice(); // partial grid from line solving (fixed cells never change)
    // init: sample each row consistent with its fixed cells
    const rowFixed = new Int8Array(W);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) rowFixed[x] = grid[y * W + x];
      const pl = this.sampleRow(rows[y], rowFixed, -1, -1, rand);
      if (pl) for (let x = 0; x < W; x++) grid[y * W + x] = pl[x] ? FILLED : EMPTY;
      else for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) grid[y * W + x] = EMPTY;
    }
    let cost = this.totalCost(grid);
    let bestCost = cost;
    const best = grid.slice();
    let sinceBest = 0;
    const oldRow = new Int8Array(W);
    for (let it = 0; it < iterations; it++) {
      if (cost === 0) return grid;
      // pick a column: the worst one half the time, else a random bad one
      let cx = -1;
      if (rand() < 0.5) {
        let bd = -1;
        for (let x = 0; x < W; x++) if (this.colD[x] > bd) { bd = this.colD[x]; cx = x; }
        if (bd <= 0) cx = -1;
      } else {
        const bad = [];
        for (let x = 0; x < W; x++) if (this.colD[x] > 0) bad.push(x);
        if (bad.length) cx = bad[(rand() * bad.length) | 0];
      }
      if (cx < 0) return grid;
      // rows where this cell is free and differs from the column's pattern
      let r = -1;
      for (let tries = 0; tries < 12 && r < 0; tries++) {
        const y = (rand() * H) | 0;
        if (fixedMask[y * W + cx] === 0 && grid[y * W + cx] !== (this.colPat[cx * H + y] ? FILLED : EMPTY)) r = y;
      }
      if (r < 0) continue;
      const target = this.colPat[cx * H + r] ? FILLED : EMPTY;
      // fixed = line-proven cells only (from the original partial grid); other cells free
      for (let x = 0; x < W; x++) rowFixed[x] = fixedMask[r * W + x] ? orig[r * W + x] : 0;
      const pl = this.sampleRow(rows[r], rowFixed, cx, target, rand);
      if (!pl) continue;
      for (let x = 0; x < W; x++) oldRow[x] = grid[r * W + x];
      for (let x = 0; x < W; x++) grid[r * W + x] = pl[x] ? FILLED : EMPTY;
      const changed = [];
      for (let x = 0; x < W; x++) if (grid[r * W + x] !== oldRow[x]) changed.push(x);
      for (let i = 0; i < changed.length; i++) this.oldD[i] = this.colD[changed[i]];
      let nc = cost;
      for (let i = 0; i < changed.length; i++) nc += this.recomputeCol(grid, changed[i]) - this.oldD[i];
      const d = nc - cost;
      if (d < 0 || (d === 0 && rand() < 0.7) || rand() < 0.02) {
        cost = nc;
        if (cost < bestCost) { bestCost = cost; best.set(grid); sinceBest = 0; } else sinceBest++;
      } else {
        for (let x = 0; x < W; x++) grid[r * W + x] = oldRow[x];
        for (let i = 0; i < changed.length; i++) this.recomputeCol(grid, changed[i]);
        sinceBest++;
      }
      if (sinceBest > 4000) {
        // restart from best
        grid.set(best);
        cost = bestCost;
        sinceBest = 0;
        for (let x = 0; x < W; x++) this.recomputeCol(grid, x);
      }
    }
    if (bestCost === 0) return best;
    grid.set(best);
    return null;
  }
}

// ---------- orchestration ----------
function solvePuzzle(p, seed) {
  const maxDim = Math.max(p.W, p.H);
  const solver = new Solver(p, seed);
  const grid = solver.grid;
  let stage = 'line';
  let r = solver.lineSolve(grid, 500000);
  if (r.status === 'solved') return { grid, stage, work: r.work };
  if (r.status === 'contradiction') return { grid, stage: 'contradiction', work: r.work };
  // tier budgets by size
  let probeBudget, dfsNodes, lsIters;
  if (maxDim <= 30) { probeBudget = 40000; dfsNodes = 30000; lsIters = 0; }
  else if (maxDim <= 50) { probeBudget = 80000; dfsNodes = 20000; lsIters = 0; }
  else { probeBudget = 20000; dfsNodes = 1000; lsIters = 1500; }
  stage = 'probe';
  r = solver.probe(grid, probeBudget);
  if (r.status === 'solved') return { grid, stage, work: r.work };
  if (r.status === 'contradiction') return { grid, stage: 'contradiction', work: r.work };
  stage = 'dfs';
  solver.nodes = 0;
  const solved = solver.dfs(grid, dfsNodes);
  if (solved) return { grid: solved, stage, work: solver.nodes };
  if (lsIters > 0) {
    stage = 'local';
    const ls = new LocalSearch(p, solver.maxK, maxDim);
    const fixedMask = new Uint8Array(grid.length);
    for (let i = 0; i < grid.length; i++) fixedMask[i] = grid[i] !== UNKNOWN ? 1 : 0;
    const g2 = grid.slice();
    const res = ls.run(g2, fixedMask, lsIters, solver.rand);
    if (res) return { grid: res, stage, work: lsIters };
  }
  return { grid, stage: 'unsolved', work: 0 };
}

function gridToText(p, grid) {
  const lines = [];
  for (let y = 0; y < p.H; y++) {
    let s = '';
    for (let x = 0; x < p.W; x++) s += grid[y * p.W + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

// ---------- main ----------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
let seedBase = 0x9e3779b9;
for (const id of ids) {
  try {
    const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
    const p = parsePuzzle(text);
    // per-puzzle seed derived from the puzzle content (deterministic)
    let seed = seedBase;
    for (let i = 0; i < text.length; i++) seed = (Math.imul(seed, 31) + text.charCodeAt(i)) | 0;
    const res = solvePuzzle(p, seed >>> 0);
    const out = gridToText(p, res.grid);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), out);
    if (process.env.MAKEFUN_VERBOSE) console.error(`${id} ${p.W}x${p.H} ${res.stage} work=${res.work} unknowns=${res.grid.filter(v => v === UNKNOWN).length}`);
  } catch (e) {
    // never leave a puzzle unanswered: write an all-empty grid of the right size
    try {
      const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
      const [w, h] = text.split('\n')[0].split(' ').map(Number);
      const rows = Array.from({ length: h }, () => '.'.repeat(w));
      mkdirSync(join(O, id), { recursive: true });
      writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
    } catch { /* give up on this id */ }
    if (process.env.MAKEFUN_VERBOSE) console.error(`${id} ERROR ${e}`);
  }
}
