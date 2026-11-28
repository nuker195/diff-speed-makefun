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
  // 16-bit copies when the ids fit (half the cache footprint for the snake checks): id + 4, the sentinels 0 and 1.
  const small = nIds + 4 <= 65535;
  const A = small ? new Uint16Array(N + 1) : new Int32Array(N + 1);
  const B = small ? new Uint16Array(M + 1) : new Int32Array(M + 1);
  for (let i = 0; i < N; i++) A[i] = Af[a0 + i] + 4;
  for (let i = 0; i < M; i++) B[i] = Bf[b0 + i] + 4;
  A[N] = 0;
  B[M] = 1;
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
  let Dub = upperBound(A.subarray(0, N), B.subarray(0, M), nIds + 4);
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
      const rc = rem + 1 < N ? rem + 1 : -0x40000000;
      const ac = add - k < M ? add : -0x40000000;
      rem = add;
      let px = rc >= ac ? rc : ac;
      if (px < -1) {
        T[base + j + 1] = -0x40000000;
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

/**
 * The patch's change runs for line ids A (n lines) and B (m lines): the common prefix and suffix kept, Myers between,
 * then the gaps between kept stretches. Returns {co, cp, cd, ci, nc, hs, deleted, inserted}: change c starts at old
 * line co[c] and new line cp[c] and deletes cd[c], inserts ci[c] lines; hs lists each hunk's first change.
 */
function changesOf(A, n, B, m, nIds) {
  let prefix = 0;
  while (prefix < n && prefix < m && A[prefix] === B[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && A[n - 1 - suffix] === B[m - 1 - suffix]) suffix++;
  const keep = [];
  if (prefix > 0) keep.push(0, 0, prefix);
  myers(A, prefix, n - suffix, B, prefix, m - suffix, keep, nIds);
  if (suffix > 0) keep.push(n - suffix, m - suffix, suffix);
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
  const hs = [];
  for (let c = 0; c < nc; c++) if (c === 0 || co[c] - (co[c - 1] + cd[c - 1]) > 6) hs.push(c);
  return { co, cp, cd, ci, nc, hs, deleted, inserted };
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

  const { co, cp, cd, ci, nc, hs, deleted, inserted } = changesOf(A, n, B, m, next);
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

// ---------------------------------------------------------------- the raw fast path
//
// /input/cases.json is written by JSON.stringify, whose escaping is canonical: two strings are equal exactly when
// their escaped bytes are. So lines are cut, compared and copied as escaped bytes of the file itself, and the answers
// file is written by copying those bytes, with no JSON.parse, no strings and no JSON.stringify. Any byte sequence
// JSON.stringify would not have written makes answerFile return null, and the caller takes the ordinary path.

const BS = 0x5c; // \
const QU = 0x22; // "

let hTable = new Int32Array(1 << 17); // id + 1 per slot, 0 empty
let idStart = new Int32Array(1 << 16);
let idLen = new Int32Array(1 << 16);
let idHash = new Int32Array(1 << 16);

/** Valid canonical escape at buf[i] (a backslash)? Returns its length, or 0 when JSON.stringify would not write it. */
function escapeLen(buf, i) {
  const c = buf[i + 1];
  if (c === 0x6e || c === 0x22 || c === 0x5c || c === 0x72 || c === 0x74 || c === 0x62 || c === 0x66) return 2;
  if (c !== 0x75) return 0;
  // \u: only for control characters with no short form (lowercase hex), or lone surrogates (\ud800-\udfff).
  let v = 0;
  for (let k = 2; k < 6; k++) {
    const h = buf[i + k];
    let d;
    if (h >= 0x30 && h <= 0x39) d = h - 0x30;
    else if (h >= 0x61 && h <= 0x66) d = h - 0x57;
    else return 0;
    v = (v << 4) | d;
  }
  if (v < 0x20) return v === 8 || v === 9 || v === 10 || v === 12 || v === 13 ? 0 : 6;
  return v >= 0xd800 && v <= 0xdfff ? 6 : 0;
}

/**
 * Cut the escaped string starting at buf[pos] (just past its opening quote) into lines, giving each its id (shared
 * across both texts of a case through the hash table). Returns the position of the closing quote, or -1 when the
 * bytes are not what JSON.stringify writes. Lines go to ids/ls/le (ids, start, end of the line's bytes before its
 * newline escape); the count and whether the last line has no newline are returned through `st`.
 */
function cutLines(buf, pos, st, ids, ls, le) {
  let n = 0;
  let i = pos;
  let start = i;
  let h = 0x811c9dc5 | 0;
  let table = hTable;
  let mask = table.length - 1;
  let iS = idStart;
  let iL = idLen;
  let iH = idHash;
  let next = st.next;
  for (;;) {
    const b = buf[i];
    if (b === BS) {
      if (buf[i + 1] === 0x6e) {
        // a line ends: its bytes are [start, i)
        const len = i - start;
        h = Math.imul(h ^ len, 0x01000193);
        let slot = (h ^ (h >>> 15)) & mask;
        let id = -1;
        for (;;) {
          const e = table[slot];
          if (e === 0) break;
          const cand = e - 1;
          if (iH[cand] === h && iL[cand] === len) {
            const s = iS[cand];
            let k = 0;
            while (k < len && buf[s + k] === buf[start + k]) k++;
            if (k === len) {
              id = cand;
              break;
            }
          }
          slot = (slot + 1) & mask;
        }
        if (id < 0) {
          id = next++;
          if (id >= iS.length) {
            growIds();
            iS = idStart;
            iL = idLen;
            iH = idHash;
          }
          iS[id] = start;
          iL[id] = len;
          iH[id] = h;
          table[slot] = id + 1;
          if (next * 2 > table.length) {
            rehash(next);
            table = hTable;
            mask = table.length - 1;
          }
        }
        ids[n] = id;
        ls[n] = start;
        le[n] = i;
        n++;
        i += 2;
        start = i;
        h = 0x811c9dc5 | 0;
        continue;
      }
      const el = escapeLen(buf, i);
      if (el === 0) return -1;
      for (let k = 0; k < el; k++) h = Math.imul(h ^ buf[i + k], 0x01000193);
      i += el;
      continue;
    }
    if (b === QU) break;
    if (b < 0x20) return -1;
    h = Math.imul(h ^ b, 0x01000193);
    i++;
  }
  st.next = next;
  st.n = n;
  st.noNL = i > start;
  if (i > start) {
    ls[n] = start;
    le[n] = i;
    st.n = n + 1;
  }
  return i;
}

function growIds() {
  const cap = idStart.length * 2;
  const a = new Int32Array(cap);
  a.set(idStart);
  idStart = a;
  const b = new Int32Array(cap);
  b.set(idLen);
  idLen = b;
  const c = new Int32Array(cap);
  c.set(idHash);
  idHash = c;
}

function rehash(count) {
  hTable = new Int32Array(hTable.length * 2);
  const mask = hTable.length - 1;
  for (let id = 0; id < count; id++) {
    let slot = (idHash[id] ^ (idHash[id] >>> 15)) & mask;
    while (hTable[slot] !== 0) slot = (slot + 1) & mask;
    hTable[slot] = id + 1;
  }
}

/** Expect `lit` (ASCII) at buf[pos]; the position after it, or -1. */
function expect(buf, pos, lit) {
  for (let k = 0; k < lit.length; k++) if (buf[pos + k] !== lit.charCodeAt(k)) return -1;
  return pos + lit.length;
}

/** Skip an escaped JSON string's body from pos (past its opening quote); the closing quote's position, or -1. */
function skipString(buf, pos) {
  // The next quote not escaped: one after an even run of backslashes. (Escapes are checked when the lines are cut.)
  let i = pos;
  for (;;) {
    const q = buf.indexOf(QU, i);
    if (q < 0) return -1;
    let k = q - 1;
    while (k >= pos && buf[k] === BS) k--;
    if (((q - 1 - k) & 1) === 0) return q;
    i = q + 1;
  }
}

class Out {
  constructor(cap) {
    this.b = new Uint8Array(cap);
    this.p = 0;
  }
  need(k) {
    if (this.p + k <= this.b.length) return;
    let cap = this.b.length * 2;
    while (cap < this.p + k) cap *= 2;
    const nb = new Uint8Array(cap);
    nb.set(this.b.subarray(0, this.p));
    this.b = nb;
  }
  ascii(s) {
    this.need(s.length);
    const b = this.b;
    let p = this.p;
    for (let k = 0; k < s.length; k++) b[p++] = s.charCodeAt(k);
    this.p = p;
  }
}

/** One patch line: op, the line's escaped bytes, an escaped newline (and "%" line when the line had none). */
function line(out, op, buf, s, e, noNL) {
  const len = e - s;
  out.need(len + 8);
  const b = out.b;
  let p = out.p;
  b[p++] = op;
  for (let k = s; k < e; k++) b[p++] = buf[k];
  b[p++] = BS;
  b[p++] = 0x6e;
  if (noNL) {
    b[p++] = 0x25;
    b[p++] = BS;
    b[p++] = 0x6e;
  }
  out.p = p;
}

/** The whole answers file for a cases file's bytes, or null when the bytes are not JSON.stringify's. */
export function answerFile(file) {
  const buf = new Uint8Array(file.buffer, file.byteOffset, file.length);
  let pos = expect(buf, 0, '[');
  if (pos < 0) return null;
  const out = new Out(buf.length + 4096);
  out.ascii('[');
  let cap = 1 << 16;
  let A = new Int32Array(cap);
  let B = new Int32Array(cap);
  let als = new Int32Array(cap);
  let ale = new Int32Array(cap);
  let bls = new Int32Array(cap);
  let ble = new Int32Array(cap);
  let first = true;
  if (buf[pos] === 0x5d) {
    out.ascii(']');
    return out.b.subarray(0, out.p);
  }
  for (;;) {
    pos = expect(buf, pos, '{"id":"');
    if (pos < 0) return null;
    pos = skipString(buf, pos);
    if (pos < 0) return null;
    pos = expect(buf, pos, '","input":{"old":"');
    if (pos < 0) return null;
    // Room for every line (each newline escape takes 2 bytes), then a fresh table: each case is answered alone.
    const oldPos = pos;
    const oEnd = skipString(buf, oldPos);
    if (oEnd < 0) return null;
    const newPos = expect(buf, oEnd, '","new":"');
    if (newPos < 0) return null;
    const newEnd = skipString(buf, newPos);
    if (newEnd < 0) return null;
    const room = Math.max(oEnd - oldPos, newEnd - newPos) / 2 + 2;
    if (room > cap) {
      while (cap < room) cap *= 2;
      A = new Int32Array(cap);
      B = new Int32Array(cap);
      als = new Int32Array(cap);
      ale = new Int32Array(cap);
      bls = new Int32Array(cap);
      ble = new Int32Array(cap);
    }
    hTable.fill(0);
    const st = { next: 0, n: 0, noNL: false };
    if (cutLines(buf, oldPos, st, A, als, ale) !== oEnd) return null;
    const n = st.n;
    const aNoNL = st.noNL;
    if (cutLines(buf, newPos, st, B, bls, ble) !== newEnd) return null;
    const endB = newEnd;
    const m = st.n;
    const bNoNL = st.noNL;
    pos = expect(buf, endB, '"}}');
    if (pos < 0) return null;
    // A last line with no newline equals only the other's last line with no newline and the same bytes.
    if (aNoNL) A[n - 1] = -1;
    if (bNoNL) {
      let same = aNoNL && ale[n - 1] - als[n - 1] === ble[m - 1] - bls[m - 1];
      if (same) {
        const s1 = als[n - 1];
        const s2 = bls[m - 1];
        const L = ale[n - 1] - s1;
        for (let k = 0; k < L; k++)
          if (buf[s1 + k] !== buf[s2 + k]) {
            same = false;
            break;
          }
      }
      B[m - 1] = same ? -1 : -2;
    }
    const { co, cp, cd, ci, nc, hs, deleted, inserted } = changesOf(A.subarray(0, n), n, B.subarray(0, m), m, st.next);
    const H = hs.length;
    if (!first) out.ascii(',');
    first = false;
    out.ascii('"makefun-diff/1 old=' + n + ' new=' + m + ' hunks=' + H + ' deleted=' + deleted + ' inserted=' + inserted + '\\n');
    const aLast = aNoNL ? n - 1 : -1;
    const bLast = bNoNL ? m - 1 : -1;
    for (let h = 0; h < H; h++) {
      const f = hs[h];
      const l = (h + 1 < H ? hs[h + 1] : nc) - 1;
      const oldStart = co[f] > 3 ? co[f] - 3 : 0;
      const newStart = cp[f] - (co[f] - oldStart);
      const tail = n - (co[l] + cd[l]);
      const after = tail < 3 ? tail : 3;
      const oldEnd = co[l] + cd[l] + after;
      const newEnd = cp[l] + ci[l] + after;
      out.ascii('@ ' + (oldStart + 1) + ' ' + (oldEnd - oldStart) + ' ' + (newStart + 1) + ' ' + (newEnd - newStart) + '\\n');
      let at = oldStart;
      for (let c = f; c <= l; c++) {
        const cO = co[c];
        for (; at < cO; at++) line(out, 0x3d, buf, als[at], ale[at], at === aLast);
        const de = cO + cd[c];
        for (let i = cO; i < de; i++) line(out, 0x2d, buf, als[i], ale[i], i === aLast);
        const ie = cp[c] + ci[c];
        for (let i = cp[c]; i < ie; i++) line(out, 0x2b, buf, bls[i], ble[i], i === bLast);
        at = de;
      }
      for (; at < oldEnd; at++) line(out, 0x3d, buf, als[at], ale[at], at === aLast);
    }
    out.ascii('"');
    if (buf[pos] === 0x2c) {
      pos++;
      continue;
    }
    if (buf[pos] === 0x5d && pos + 1 === buf.length) break;
    return null;
  }
  out.ascii(']');
  return out.b.subarray(0, out.p);
}
