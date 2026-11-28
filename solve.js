// A faster drop-in for makefun-diff 1.0.0's diffPatch: the same patch for every input, byte for byte.
//
// How it is fast while giving the very same edit script:
//   - lines become small integers (one Map lookup each), so every comparison is an integer compare;
//   - Myers's greedy forward search runs on typed arrays with the reference's exact rules (deletion and insertion
//     candidates, "further into the old text, deletion on a tie", no edge pruning, snake as far as it goes), storing
//     each round's furthest points in one flat trace instead of a linked object per step;
//   - the path is recovered by walking the trace back, re-deciding each step with the same rule;
//   - the patch is written straight from the kept stretches.

// "No path" on a diagonal: a large positive old position, so `x + 1 < N` and `x - k < M` both fail on it.
const UNDEF = 0x3fffffff;
// "No path" on a diagonal in the main search's trace: far below any position, so a max never picks it.
const NEG = -0x40000000;

let trace = new Int32Array(1 << 22);

/** Round d's slots start at R(d) = d(d+5)/2: a pad (k = -d-1), k = -d, -d+2, ..., d, a pad (k = d+1). */
const R = (d) => (d * (d + 5)) >> 1;

let vbuf = new Int32Array(1 << 16);
let cnt = new Int32Array(1 << 16);
let posA = new Int32Array(1 << 16);
let posB = new Int32Array(1 << 16);

/** The shortest edit distance of A[a0..a1) to B[b0..b1) (greedy Myers, D only). */
function editDistance(A, a0, a1, B, b0, b1) {
  const N = a1 - a0;
  const M = b1 - b0;
  if (N === 0) return M;
  if (M === 0) return N;
  const off = N + M + 1;
  if (vbuf.length < 2 * off + 2) vbuf = new Int32Array(2 * off + 2);
  const V = vbuf;
  let x = -1;
  while (x + 1 < N && x + 1 < M && A[a0 + x + 1] === B[b0 + x + 1]) x++;
  if (x + 1 >= N && x + 1 >= M) return 0;
  V[off] = x;
  for (let d = 1; ; d++) {
    V[off - d - 1] = UNDEF;
    V[off + d + 1] = UNDEF;
    // write diagonals of parity d into V in place: k-1 is read before k overwrites... use the standard in-place order.
    for (let k = -d; k <= d; k += 2) {
      const rem = k > -d ? V[off + k - 1] : UNDEF;
      const add = k < d ? V[off + k + 1] : UNDEF;
      let px;
      if (rem + 1 < N) px = add - k < M && add > rem + 1 ? add : rem + 1;
      else if (add - k < M) px = add;
      else {
        V[off + k] = UNDEF;
        continue;
      }
      let py = px - k;
      while (px + 1 < N && py + 1 < M && A[a0 + px + 1] === B[b0 + py + 1]) {
        px++;
        py++;
      }
      V[off + k] = px;
      if (px + 1 >= N && py + 1 >= M) return d;
    }
  }
}

/**
 * An upper bound on the edit distance of A to B: anchor on the lines that occur exactly once in each (their longest
 * increasing run, as patience diff does), and add up the exact distances of the gaps between anchors.
 */
function upperBound(A, B, nIds) {
  const N = A.length;
  const M = B.length;
  const S = nIds + 2;
  if (cnt.length < S) {
    cnt = new Int32Array(S);
    posA = new Int32Array(S);
    posB = new Int32Array(S);
  } else cnt.fill(0, 0, S);
  // cnt: occurrences in A in the low 16 bits... keep it simple: A counts * 1, B counts * 65536 (both capped).
  for (let i = 0; i < N; i++) {
    const v = A[i] + 2;
    if ((cnt[v] & 0xffff) < 2) cnt[v]++;
    posA[v] = i;
  }
  for (let j = 0; j < M; j++) {
    const v = B[j] + 2;
    if (cnt[v] >>> 16 < 2) cnt[v] += 0x10000;
    posB[v] = j;
  }
  // Anchors in A's order, their B positions; longest strictly increasing subsequence of those.
  const ai = [];
  const bj = [];
  for (let i = 0; i < N; i++) {
    const v = A[i] + 2;
    if (cnt[v] === 0x10001) {
      ai.push(i);
      bj.push(posB[v]);
    }
  }
  const L = ai.length;
  const tails = new Int32Array(L + 1);
  const link = new Int32Array(L);
  let len = 0;
  for (let t = 0; t < L; t++) {
    const v = bj[t];
    let lo = 0;
    let hi = len;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (bj[tails[mid]] < v) lo = mid + 1;
      else hi = mid;
    }
    link[t] = lo > 0 ? tails[lo - 1] : -1;
    tails[lo] = t;
    if (lo === len) len++;
  }
  const chain = new Int32Array(len);
  for (let t = len > 0 ? tails[len - 1] : -1, q = len - 1; t >= 0; t = link[t], q--) chain[q] = t;
  let total = 0;
  let pi = 0;
  let pj = 0;
  for (let q = 0; q < len; q++) {
    const i = ai[chain[q]];
    const j = bj[chain[q]];
    total += editDistance(A, pi, i, B, pj, j);
    pi = i + 1;
    pj = j + 1;
  }
  total += editDistance(A, pi, N, B, pj, M);
  return total;
}

/**
 * Kept stretches of the greedy Myers path from A[a0..a1) to B[b0..b1) (line ids), appended to `keep` as triples
 * (old index, new index, length) in order.
 */
function myers(Af, a0, a1, Bf, b0, b1, keep, nIds) {
  const N = a1 - a0;
  const M = b1 - b0;
  // Copies with a sentinel past each end (two ids no line has, and unequal), so a snake stops there by itself.
  const A = new Int32Array(N + 1);
  const B = new Int32Array(M + 1);
  A.set(Af.subarray(a0, a1));
  B.set(Bf.subarray(b0, b1));
  A[N] = -3;
  B[M] = -4;
  // d = 0: the snake from the start.
  let x = -1;
  while (A[x + 1] === B[x + 1]) x++;
  if (x + 1 >= N && x + 1 >= M) {
    if (x >= 0) keep.push(a0, b0, x + 1);
    return;
  }
  let T = trace;
  T[0] = NEG;
  T[1] = x;
  T[2] = NEG;
  let D = -1;
  let K = 0;
  // Only cells with |k - (N - M)| <= Dub - d can reach the end by round Dub, and the end is reached by then: the rest
  // never touch the result, so they are skipped (Dub is any edit script's length, an upper bound on D).
  const KE = N - M;
  let Dub = upperBound(A.subarray(0, N), B.subarray(0, M), nIds);
  for (let d = 1; D < 0; d++) {
    if (d > Dub) Dub = N + M; // a guard only: a valid bound is never passed
    const base = R(d);
    const prev = R(d - 1);
    if (base + d + 3 > T.length) {
      let cap = T.length;
      while (cap < base + d + 3) cap *= 2;
      const t = new Int32Array(cap);
      t.set(T);
      trace = T = t;
    }
    T[base] = NEG;
    T[base + d + 2] = NEG;
    let kLo = KE - (Dub - d);
    let kHi = KE + (Dub - d);
    if (kLo < -d) kLo = -d;
    if (kHi > d) kHi = d;
    if (((kLo + d) & 1) !== 0) kLo++;
    if (((kHi + d) & 1) !== 0) kHi--;
    const jLo = (kLo + d) >> 1;
    const jHi = (kHi + d) >> 1;
    let rem = T[prev + jLo]; // round d-1 at kLo-1 (a pad when jLo is 0)
    for (let j = jLo, k = kLo; j <= jHi; j++, k += 2) {
      const add = T[prev + j + 1]; // round d-1 at k+1
      // Candidates: one old line past k-1's point (if any old line is left), or k+1's point one new line on (if any
      // new line is left). The one further into the old text wins, the deletion on a tie.
      const rc = rem + 1 < N ? rem + 1 : NEG;
      const ac = add - k < M ? add : NEG;
      rem = add;
      let px = rc >= ac ? rc : ac;
      if (px < -1) {
        T[base + j + 1] = NEG;
        continue;
      }
      let py = px - k;
      while (A[px + 1] === B[py + 1]) {
        px++;
        py++;
      }
      T[base + j + 1] = px;
      if (px + 1 >= N && py + 1 >= M) {
        D = d;
        K = k;
        break;
      }
    }
  }
  // Walk back from (D, K), re-deciding each step with the same rule.
  const rev = [];
  let d = D;
  let k = K;
  let xEnd = N - 1;
  while (d > 0) {
    const prev = R(d - 1);
    const j = (k + d) >> 1;
    const rem = T[prev + j];
    const add = T[prev + j + 1];
    const rc = rem + 1 < N ? rem + 1 : NEG;
    const ac = add - k < M ? add : NEG;
    let start;
    let pk;
    if (rc >= ac) {
      start = rc;
      pk = k - 1;
    } else {
      start = ac;
      pk = k + 1;
    }
    // Snake on diagonal k from start to xEnd: old lines start+1 .. xEnd kept.
    if (xEnd > start) rev.push(a0 + start + 1, b0 + start + 1 - k, xEnd - start);
    d--;
    k = pk;
    xEnd = T[R(d) + ((k + d) >> 1) + 1];
  }
  if (xEnd >= 0) rev.push(a0, b0, xEnd + 1);
  for (let i = rev.length - 3; i >= 0; i -= 3) keep.push(rev[i], rev[i + 1], rev[i + 2]);
}

/** make.fun's own patch of input.old into input.new. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const pa = input.old.split('\n');
  const pb = input.new.split('\n');
  // Lines: every part but the last carries a "\n"; the last is a line (with no "\n") when not empty.
  const aNoNL = pa[pa.length - 1] !== '';
  const bNoNL = pb[pb.length - 1] !== '';
  const n = aNoNL ? pa.length : pa.length - 1;
  const m = bNoNL ? pb.length : pb.length - 1;
  const A = new Int32Array(n);
  const B = new Int32Array(m);
  const ids = new Map();
  let next = 0;
  const nl = aNoNL ? n - 1 : n;
  for (let i = 0; i < nl; i++) {
    const s = pa[i];
    let v = ids.get(s);
    if (v === undefined) {
      v = next++;
      ids.set(s, v);
    }
    A[i] = v;
  }
  const ml = bNoNL ? m - 1 : m;
  for (let i = 0; i < ml; i++) {
    const s = pb[i];
    let v = ids.get(s);
    if (v === undefined) {
      v = next++;
      ids.set(s, v);
    }
    B[i] = v;
  }
  // A last line with no newline equals only the other text's last line with no newline and the same text.
  if (aNoNL) A[n - 1] = -1;
  if (bNoNL) B[m - 1] = aNoNL && pa[n - 1] === pb[m - 1] ? -1 : -2;

  let prefix = 0;
  while (prefix < n && prefix < m && A[prefix] === B[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && A[n - 1 - suffix] === B[m - 1 - suffix]) suffix++;

  const keep = [];
  if (prefix > 0) keep.push(0, 0, prefix);
  myers(A, prefix, n - suffix, B, prefix, m - suffix, keep, next);
  if (suffix > 0) keep.push(n - suffix, m - suffix, suffix);

  // Change runs: the gaps between kept stretches.
  const co = [];
  const cp = [];
  const cd = [];
  const ci = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (let t = 0; t <= keep.length; t += 3) {
    const ko = t < keep.length ? keep[t] : n;
    const kp = t < keep.length ? keep[t + 1] : m;
    if (ko > o || kp > p) {
      co.push(o);
      cp.push(p);
      cd.push(ko - o);
      ci.push(kp - p);
      deleted += ko - o;
      inserted += kp - p;
    }
    if (t < keep.length) {
      o = ko + keep[t + 2];
      p = kp + keep[t + 2];
    }
  }
  const nc = co.length;
  // Hunks: runs at most 6 kept lines apart share one.
  const hs = []; // first change index of each hunk
  for (let c = 0; c < nc; c++) {
    if (c === 0 || co[c] - (co[c - 1] + cd[c - 1]) > 6) hs.push(c);
  }
  const H = hs.length;
  let out = 'makefun-diff/1 old=' + n + ' new=' + m + ' hunks=' + H + ' deleted=' + deleted + ' inserted=' + inserted + '\n';
  const aLastNoNL = aNoNL ? n - 1 : -1;
  const bLastNoNL = bNoNL ? m - 1 : -1;
  for (let h = 0; h < H; h++) {
    const f = hs[h];
    const l = (h + 1 < H ? hs[h + 1] : nc) - 1;
    const oldStart = co[f] > 3 ? co[f] - 3 : 0;
    const newStart = cp[f] - (co[f] - oldStart);
    const tail = n - (co[l] + cd[l]);
    const after = tail < 3 ? tail : 3;
    const oldEnd = co[l] + cd[l] + after;
    const newEnd = cp[l] + ci[l] + after;
    out += '@ ' + (oldStart + 1) + ' ' + (oldEnd - oldStart) + ' ' + (newStart + 1) + ' ' + (newEnd - newStart) + '\n';
    let at = oldStart;
    for (let c = f; c <= l; c++) {
      const cO = co[c];
      for (; at < cO; at++) out += at === aLastNoNL ? '=' + pa[at] + '\n%\n' : '=' + pa[at] + '\n';
      const de = cO + cd[c];
      for (let i = cO; i < de; i++) out += i === aLastNoNL ? '-' + pa[i] + '\n%\n' : '-' + pa[i] + '\n';
      const ie = cp[c] + ci[c];
      for (let i = cp[c]; i < ie; i++) out += i === bLastNoNL ? '+' + pb[i] + '\n%\n' : '+' + pb[i] + '\n';
      at = de;
    }
    for (; at < oldEnd; at++) out += at === aLastNoNL ? '=' + pa[at] + '\n%\n' : '=' + pa[at] + '\n';
  }
  return out;
}
