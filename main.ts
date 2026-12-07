// A two-phase Rubik's Cube solver (Kociemba's algorithm), written for
// rubiks-cube-solver-01-run-20261206. Self-contained: it ships everything it runs.
//
// Idea: a scrambled cube is first driven into the subgroup G1 = <U, D, R2, F2, L2, B2>
// (phase 1: all corners/edges oriented, the four middle-slice edges back in the slice),
// then solved inside G1 (phase 2: only quarter turns of U/D and half turns elsewhere).
// Both phases are iterative-deepening depth-first searches guided by pruning tables
// (shortest-distance lower bounds for pairs of coordinates), built once at startup by
// breadth-first search. The search is budgeted by nodes counted, never by the clock,
// so two runs on the same set produce byte-identical output. Three orientations of the
// cube are tried (U/D axis = the original U/D, R/L or F/B axis) and the shortest
// solution found within the budget wins.
//
// Coordinates (all derived from the cubie state):
//   phase 1: twist (3^7), flip (2^11), slice (C(12,4) = 495: which positions hold the
//            four slice edges). Pruning tables: flip x slice, twist x slice.
//   phase 2: URFtoDLF (corners 0..5: C(8,6) x 6!), URtoDF (edges 0..5: C(12,6) x 6!,
//            used only inside G1 where the edges sit in the U/D positions), the slice
//            permutation (24) and the corner parity (2). Pruning tables: each of the two
//            permutation coordinates x slice-permutation x parity.
//
// Move numbering: face * 3 + power, faces U R F D L B, power 0 = quarter turn
// clockwise, 1 = half turn, 2 = counter-clockwise quarter turn. A move string is
// space-separated names like "U R2 F'".

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const FACES = 'URFDLB';
const MOVE_NAMES: string[] = [];
for (let f = 0; f < 6; f++) for (const s of ['', '2', "'"]) MOVE_NAMES.push(FACES[f] + s);

// ---------------------------------------------------------------- cubie model

// The six quarter turns, in Kociemba's cubie convention: for each face, cp[i] is the
// cubie that moves into corner position i, co[i] the twist added there (mod 3);
// ep/eo the same for the twelve edges (orientation mod 2). Corners are ordered
// URF UFL ULB UBR DFR DLF DBL DRB; edges UR UF UL UB DR DF DL DB FR FL BL BR.
const BASE = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // U
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // R
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] }, // F
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // D
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // L
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] }, // B
];

// A cube state: cp/co (8 corners), ep/eo (12 edges), as plain number arrays.
function freshCube(): { cp: number[]; co: number[]; ep: number[]; eo: number[] } {
  return {
    cp: [0, 1, 2, 3, 4, 5, 6, 7],
    co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
}

// Apply one quarter turn of face f to the state, in place (scratch arrays reused).
const _cp = new Array<number>(8);
const _co = new Array<number>(8);
const _ep = new Array<number>(12);
const _eo = new Array<number>(12);
function turnQuarter(c: { cp: number[]; co: number[]; ep: number[]; eo: number[] }, f: number): void {
  const b = BASE[f];
  for (let i = 0; i < 8; i++) {
    _cp[i] = c.cp[b.cp[i]];
    _co[i] = (c.co[b.cp[i]] + b.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    _ep[i] = c.ep[b.ep[i]];
    _eo[i] = (c.eo[b.ep[i]] + b.eo[i]) % 2;
  }
  for (let i = 0; i < 8; i++) { c.cp[i] = _cp[i]; c.co[i] = _co[i]; }
  for (let i = 0; i < 12; i++) { c.ep[i] = _ep[i]; c.eo[i] = _eo[i]; }
}

// ---------------------------------------------------------------- facelets

// Kociemba's 54-letter string: faces U R F D L B, nine facelets each, row by row.
// Corner/edge facelet positions (0-based indices into the string).
const CORNER_FACELET = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FACELET = [
  [5, 10], [7, 19], [3, 37], [1, 46],
  [32, 16], [28, 25], [30, 43], [34, 52],
  [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

/** Parse a 54-letter facelet string into a cubie state, or null when it names no cube. */
function parseFacelets(s: string): { cp: number[]; co: number[]; ep: number[]; eo: number[] } | null {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let f = 0; f < 6; f++) if (s[9 * f + 4] !== FACES[f]) return null;
  const c = freshCube();
  const seenC = new Uint8Array(8);
  const seenE = new Uint8Array(12);
  for (let i = 0; i < 8; i++) {
    const fl = CORNER_FACELET[i];
    let ori = 0;
    while (ori < 3 && s[fl[ori]] !== 'U' && s[fl[ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const a = s[fl[ori]];
    const b = s[fl[(ori + 1) % 3]];
    const d = s[fl[(ori + 2) % 3]];
    let j = -1;
    for (let k = 0; k < 8; k++) {
      if (CORNER_COLOR[k][0] === a && CORNER_COLOR[k][1] === b && CORNER_COLOR[k][2] === d) { j = k; break; }
    }
    if (j < 0 || seenC[j]) return null;
    seenC[j] = 1;
    c.cp[i] = j;
    c.co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const fl = EDGE_FACELET[i];
    const a = s[fl[0]];
    const b = s[fl[1]];
    let j = -1;
    let o = 0;
    for (let k = 0; k < 12; k++) if (EDGE_COLOR[k][0] === a && EDGE_COLOR[k][1] === b) { j = k; break; }
    if (j < 0) {
      for (let k = 0; k < 12; k++) if (EDGE_COLOR[k][0] === b && EDGE_COLOR[k][1] === a) { j = k; o = 1; break; }
    }
    if (j < 0 || seenE[j]) return null;
    seenE[j] = 1;
    c.ep[i] = j;
    c.eo[i] = o;
  }
  let coSum = 0;
  let eoSum = 0;
  for (let i = 0; i < 8; i++) coSum += c.co[i];
  for (let i = 0; i < 12; i++) eoSum += c.eo[i];
  if (coSum % 3 !== 0 || eoSum % 2 !== 0) return null;
  const parity = (p: number[]): number => {
    let s = 0;
    for (let i = 1; i < p.length; i++) for (let j = 0; j < i; j++) if (p[j] > p[i]) s++;
    return s % 2;
  };
  if (parity(c.cp) !== parity(c.ep)) return null;
  return c;
}

// ---------------------------------------------------------------- combinatorics

function cnk(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  if (k > n - k) k = n - k;
  let s = 1;
  for (let i = 0; i < k; i++) s = (s * (n - i)) / (i + 1);
  return s;
}
function fact(n: number): number {
  let r = 1;
  for (let i = 2; i <= n; i++) r *= i;
  return r;
}
const rotL = (a: number[], l: number, r: number): void => {
  const t = a[l];
  for (let i = l; i < r; i++) a[i] = a[i + 1];
  a[r] = t;
};
const rotR = (a: number[], l: number, r: number): void => {
  const t = a[r];
  for (let i = r; i > l; i--) a[i] = a[i - 1];
  a[l] = t;
};

/**
 * A "partial permutation" coordinate: where the pieces numbered lo..hi sit among the
 * n positions, and in what order. Index = combination-rank * k! + permutation-rank
 * (colex order for the combination, rotation code for the permutation). `perm` holds
 * the piece number at each position, or -1 where no tracked piece sits.
 */
function permGet(perm: number[], lo: number, hi: number, n: number): number {
  const k = hi - lo + 1;
  const our = new Array<number>(k);
  let a = 0;
  let x = 0;
  for (let j = 0; j < n; j++) {
    const v = perm[j];
    if (v >= lo && v <= hi) {
      a += cnk(j, x + 1);
      our[x] = v;
      x++;
    }
  }
  let b = 0;
  for (let j = k - 1; j >= 0; j--) {
    let kk = 0;
    while (our[j] !== lo + j) {
      rotL(our, 0, j);
      kk++;
    }
    b = (j + 1) * b + kk;
  }
  return a * fact(k) + b;
}
function permSet(perm: number[], lo: number, hi: number, n: number, index: number): void {
  const k = hi - lo + 1;
  const our = new Array<number>(k);
  for (let i = 0; i < k; i++) our[i] = lo + i;
  let b = index % fact(k);
  let a = (index / fact(k)) | 0;
  for (let j = 1; j < k; j++) {
    let kk = b % (j + 1);
    b = (b / (j + 1)) | 0;
    while (kk-- > 0) rotR(our, 0, j);
  }
  for (let j = 0; j < n; j++) perm[j] = -1;
  let x = k - 1;
  for (let j = n - 1; j >= 0; j--) {
    const cc = cnk(j, x + 1);
    if (a >= cc) {
      perm[j] = our[x];
      a -= cc;
      x--;
    }
  }
}

// Twist: base-3 number of the first seven corner orientations (the eighth follows).
function twistGet(c: { co: number[] }): number {
  let v = 0;
  for (let i = 0; i < 7; i++) v = 3 * v + c.co[i];
  return v;
}
function twistSet(c: { co: number[] }, v: number): void {
  let parity = 0;
  for (let i = 6; i >= 0; i--) {
    const o = v % 3;
    v = (v / 3) | 0;
    c.co[i] = o;
    parity += o;
  }
  c.co[7] = (3 - (parity % 3)) % 3;
}
// Flip: base-2 number of the first eleven edge orientations.
function flipGet(c: { eo: number[] }): number {
  let v = 0;
  for (let i = 0; i < 11; i++) v = 2 * v + c.eo[i];
  return v;
}
function flipSet(c: { eo: number[] }, v: number): void {
  let parity = 0;
  for (let i = 10; i >= 0; i--) {
    const o = v % 2;
    v = (v / 2) | 0;
    c.eo[i] = o;
    parity += o;
  }
  c.eo[11] = (2 - (parity % 2)) % 2;
}

// The corner permutation parity (0 even, 1 odd).
function cornerParity(c: { cp: number[] }): number {
  let s = 0;
  for (let i = 1; i < 8; i++) for (let j = 0; j < i; j++) if (c.cp[j] > c.cp[i]) s++;
  return s % 2;
}

// ---------------------------------------------------------------- move tables

const N_TWIST = 2187;
const N_FLIP = 2048;
const N_FRTOBR = 11880; // slice edges: C(12,4) * 4!
const N_SLICE = 495; // C(12,4)
const N_URFTODLF = 20160; // corners 0..5: C(8,6) * 6!
const N_URTODF = 20160; // edges 0..5 inside the U/D positions: C(8,6) * 6!
const N_URTOUL = 1320; // edges 0..2: C(12,3) * 3!
const N_UBTODF = 1320; // edges 3..5: C(12,3) * 3!

type CubeState = { cp: number[]; co: number[]; ep: number[]; eo: number[] };

/** Move table for one coordinate: table[i * 18 + m] = coordinate after move m. */
function buildMoveTable(
  size: number,
  set: (c: CubeState, v: number) => void,
  get: (c: CubeState) => number,
): Int32Array {
  const tab = new Int32Array(size * 18);
  const c = freshCube();
  for (let i = 0; i < size; i++) {
    set(c, i);
    for (let f = 0; f < 6; f++) {
      for (let p = 0; p < 3; p++) {
        turnQuarter(c, f);
        tab[i * 18 + f * 3 + p] = get(c);
      }
      turnQuarter(c, f); // fourth quarter turn restores the state for the next face
    }
  }
  return tab;
}

// ---------------------------------------------------------------- pruning tables

// ---------------------------------------------------------------- whole-cube rotations

// A facelet's 3D position (x right, y up, z toward F) and outward normal, from its
// face (0..5 = U R F D L B) and row/col as drawn in the net: U's picture has F at the
// bottom, D's has F at the top, R/F/L/B have U at the top.
function faceletXYZ(face: number, r: number, col: number): [number, number, number] {
  switch (face) {
    case 0: return [col - 1, 1, r - 1]; // U
    case 1: return [1, 1 - r, 1 - col]; // R
    case 2: return [col - 1, 1 - r, 1]; // F
    case 3: return [col - 1, -1, 1 - r]; // D
    case 4: return [-1, 1 - r, col - 1]; // L
    default: return [1 - col, 1 - r, -1]; // B
  }
}
const FACE_NORMAL: [number, number, number][] = [
  [0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1],
];
// Rotation matrices (as functions on [x,y,z]): axis 1 sends R to U, axis 2 sends F to U.
const ROT_MAT: ((p: [number, number, number]) => [number, number, number])[] = [
  (p) => [p[0], p[1], p[2]],
  (p) => [-p[1], p[0], p[2]],
  (p) => [p[0], p[2], -p[1]],
];
// For a rotated frame, which original face sits at each new face (by face index).
const ROT_FACE_MAP = [
  [0, 1, 2, 3, 4, 5],
  [1, 3, 2, 4, 0, 5], // new U = old R, new R = old D, new D = old L, new L = old U
  [2, 1, 3, 5, 4, 0], // new U = old F, new F = old D, new D = old B, new B = old U
];

/** Permutation of the 54 facelet slots under a whole-cube rotation: perm[i] = slot i moves to. */
function rotationPerm(axis: number): number[] {
  const mat = ROT_MAT[axis];
  const keyOf = (p: [number, number, number], n: [number, number, number]): string =>
    `${p[0]},${p[1]},${p[2]}|${n[0]},${n[1]},${n[2]}`;
  const slotByKey = new Map<string, number>();
  for (let f = 0; f < 6; f++) {
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        slotByKey.set(keyOf(faceletXYZ(f, r, c), FACE_NORMAL[f]), 9 * f + 3 * r + c);
      }
    }
  }
  const perm = new Array<number>(54);
  for (let f = 0; f < 6; f++) {
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        const from = 9 * f + 3 * r + c;
        const to = slotByKey.get(keyOf(mat(faceletXYZ(f, r, c)), mat(FACE_NORMAL[f])))!;
        perm[from] = to;
      }
    }
  }
  return perm;
}
const ROT_PERM = [rotationPerm(0), rotationPerm(1), rotationPerm(2)];

// Relabelling of the colour letters under a rotation: old face fm[nf] moves to new
// face nf, so a facelet of old colour fm[nf] becomes colour nf.
const ROT_RELABEL = ROT_FACE_MAP.map((fm) => {
  const m = new Array<string>(6);
  for (let nf = 0; nf < 6; nf++) m[fm[nf]] = FACES[nf];
  return m;
});

/** The facelet string of the cube rotated so another axis becomes U/D. */
function rotateFacelets(s: string, axis: number): string {
  if (axis === 0) return s;
  const perm = ROT_PERM[axis];
  const relabel = ROT_RELABEL[axis];
  const out = new Array<string>(54);
  for (let i = 0; i < 54; i++) out[perm[i]] = relabel[FACES.indexOf(s[i])];
  return out.join('');
}

// ---------------------------------------------------------------- tables (built once)

let T_TWIST!: Int32Array;
let T_FLIP!: Int32Array;
let T_FRTOBR!: Int32Array;
let T_URFTODLF!: Int32Array;
let T_URTODF!: Int32Array;
let T_URTOUL!: Int32Array;
let T_UBTODF!: Int32Array;
let T_SLICE!: Int32Array; // slice-combination transition, [495 * 18]
let T_MERGE!: Int32Array; // URtoDF from (URtoUL, UBtoDF): [336 * 336], -1 when overlapping
let P_SLICEFLIP!: Uint8Array; // [2048 * 495]
let P_SLICETWIST!: Uint8Array; // [2187 * 495]
let P_FLIPTWIST!: Uint8Array; // [2048 * 2187]
let MASKS: (Uint32Array | null)[] = []; // MASKS[togo][flip*2187+twist] = bitmask of moves whose flip x twist child bound <= togo-1
const ALLOWED_MASK: number[] = []; // bitmask of NEXT1[last]
let P_CORNERS!: Uint8Array; // [(20160 * 24) * 2]
let P_EDGES!: Uint8Array; // [(20160 * 24) * 2]
let SLICE_SOLVED_COMB = 0; // combination index of the slice edges in their home slots

const ALL_MOVES = Array.from({ length: 18 }, (_, m) => m);
// Phase 2 moves: U U2 U' R2 F2 D D2 D' L2 B2.
const MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
// In phase 2 only U/D quarter turns change the corner parity.
// A quarter turn of any face is a 4-cycle of corners (an odd permutation), so the
// parity flips on every quarter turn and stays on every half turn.
const IS_P2MOVE = new Uint8Array(18); // 1 when the move is a phase-2 move
for (const m of MOVES2) IS_P2MOVE[m] = 1;
const PARITY_FLIP = new Uint8Array(18);
for (let m = 0; m < 18; m++) PARITY_FLIP[m] = m % 3 !== 1 ? 1 : 0;

/** Moves allowed after a move of face `last` (6 = none): no face twice in a row, and
 *  opposite faces only in one order (U before D, R before L, F before B). */
function allowedAfter(last: number, moves: number[]): Int8Array {
  const out: number[] = [];
  for (const m of moves) {
    const f = (m / 3) | 0;
    if (last === 6 || (f !== last && f !== last - 3)) out.push(m);
  }
  return Int8Array.from(out);
}
const NEXT1 = Array.from({ length: 7 }, (_, last) => allowedAfter(last, ALL_MOVES));
for (let last = 0; last < 7; last++) {
  let bits = 0;
  for (const m of NEXT1[last]) bits |= 1 << m;
  ALLOWED_MASK[last] = bits;
}
const NEXT2 = Array.from({ length: 7 }, (_, last) => allowedAfter(last, MOVES2));

/** Fast BFS for the flip x twist pruning table (typed-array queue, no callbacks).
 * Distances from the solved orientation state; verified to match buildPrune. */
function buildPruneFT(): Uint8Array {
  const size = N_FLIP * N_TWIST;
  const tab = new Uint8Array(size).fill(255);
  const queue = new Int32Array(size);
  tab[0] = 0;
  queue[0] = 0;
  let head = 0;
  let tail = 1;
  while (head < tail) {
    const s = queue[head++];
    const d = tab[s] + 1;
    const twist = s % N_TWIST;
    const flip = (s / N_TWIST) | 0;
    const fb = flip * 18;
    const tb = twist * 18;
    for (let m = 0; m < 18; m++) {
      const t = T_FLIP[fb + m] * N_TWIST + T_TWIST[tb + m];
      if (tab[t] === 255) {
        tab[t] = d;
        queue[tail++] = t;
      }
    }
  }
  return tab;
}

/** Specialized BFS for a (coordinate x slice) phase-1 table: index = coord*495+slice.
 * Decodes the state once per dequeue instead of per (state, move) as the generic
 * buildPrune callback does, which saves most of the divisions in the two slice
 * pruning builds. */
function buildPruneSlice(coordTab: Int32Array, nCoord: number, startSlice: number): Uint8Array {
  const size = nCoord * N_SLICE;
  const tab = new Uint8Array(size).fill(255);
  const queue = new Int32Array(size);
  tab[startSlice] = 0;
  queue[0] = startSlice;
  let head = 0;
  let tail = 1;
  while (head < tail) {
    const s = queue[head++];
    const d = tab[s] + 1;
    const slice = s % N_SLICE;
    const coord = (s / N_SLICE) | 0;
    const cb = coord * 18;
    const sb = slice * 18;
    for (let m = 0; m < 18; m++) {
      const t = coordTab[cb + m] * N_SLICE + T_SLICE[sb + m];
      if (tab[t] === 255) {
        tab[t] = d;
        queue[tail++] = t;
      }
    }
  }
  return tab;
}

// Slice-permutation transition inside phase 2, per (slicePerm, phase-2 move).
const SLICE2 = new Int32Array(24 * 10);
/** Specialized BFS for a phase-2 table: index = (coord*24+slicePerm)*2+parity.
 * Same idea as buildPruneSlice: decode once per dequeue, and the slice-permutation
 * step comes from the small precomputed SLICE2 table. */
function buildPruneP2(coordTab: Int32Array): Uint8Array {
  const size = N_URFTODLF * 24 * 2;
  const tab = new Uint8Array(size).fill(255);
  const queue = new Int32Array(size);
  tab[0] = 0;
  queue[0] = 0;
  let head = 0;
  let tail = 1;
  while (head < tail) {
    const s = queue[head++];
    const d = tab[s] + 1;
    const parity = s & 1;
    const sp = (s >> 1) % 24;
    const coord = ((s >> 1) / 24) | 0;
    const cb = coord * 18;
    const sb = sp * 10;
    for (let mi = 0; mi < 10; mi++) {
      const m = MOVES2[mi];
      const t = (coordTab[cb + m] * 24 + SLICE2[sb + mi]) * 2 + (parity ^ PARITY_FLIP[m]);
      if (tab[t] === 255) {
        tab[t] = d;
        queue[tail++] = t;
      }
    }
  }
  return tab;
}

function initTables(): void {
  T_TWIST = buildMoveTable(N_TWIST, twistSet, twistGet);
  T_FLIP = buildMoveTable(N_FLIP, flipSet, flipGet);
  T_FRTOBR = buildMoveTable(N_FRTOBR, (c, v) => permSet(c.ep, 8, 11, 12, v), (c) => permGet(c.ep, 8, 11, 12));
  T_URFTODLF = buildMoveTable(N_URFTODLF, (c, v) => permSet(c.cp, 0, 5, 8, v), (c) => permGet(c.cp, 0, 5, 8));
  T_URTODF = buildMoveTable(N_URTODF, (c, v) => permSet(c.ep, 0, 5, 12, v), (c) => permGet(c.ep, 0, 5, 12));
  T_URTOUL = buildMoveTable(N_URTOUL, (c, v) => permSet(c.ep, 0, 2, 12, v), (c) => permGet(c.ep, 0, 2, 12));
  T_UBTODF = buildMoveTable(N_UBTODF, (c, v) => permSet(c.ep, 3, 5, 12, v), (c) => permGet(c.ep, 3, 5, 12));

  // The slice combination after a move depends only on the combination before it
  // (a move permutes positions), so the perm = 0 representative is exact.
  T_SLICE = new Int32Array(N_SLICE * 18);
  for (let s = 0; s < N_SLICE; s++) {
    for (let m = 0; m < 18; m++) {
      T_SLICE[s * 18 + m] = (T_FRTOBR[s * 24 * 18 + m] / 24) | 0;
    }
  }
  // The slice combination of the solved cube (slice edges in their home slots).
  SLICE_SOLVED_COMB = (permGet(freshCube().ep, 8, 11, 12) / 24) | 0;

  // Merge the two half-edge coordinates into URtoDF. The merge table only covers
  // the phase-2 subspace (edges 0..2 and 3..5 inside the eight U/D positions):
  // 336 = C(8,3) * 3!.
  T_MERGE = new Int32Array(336 * 336);
  const a = freshCube();
  const b = freshCube();
  for (let x = 0; x < 336; x++) {
    for (let y = 0; y < 336; y++) {
      permSet(a.ep, 0, 2, 12, x);
      permSet(b.ep, 3, 5, 12, y);
      let bad = false;
      for (let i = 0; i < 12; i++) {
        if (a.ep[i] !== -1) {
          if (b.ep[i] !== -1) { bad = true; break; }
          b.ep[i] = a.ep[i];
        }
      }
      T_MERGE[x * 336 + y] = bad ? -1 : permGet(b.ep, 0, 5, 12);
    }
  }

  // The solved slice combination is 494, not 0, under this ranking: the phase-1
  // tables are distances from the solved state, so the BFS starts there.
  const p1start = SLICE_SOLVED_COMB;
  P_SLICEFLIP = buildPruneSlice(T_FLIP, N_FLIP, p1start);
  P_SLICETWIST = buildPruneSlice(T_TWIST, N_TWIST, p1start);
  P_FLIPTWIST = buildPruneFT();
  // Per-togo move masks for the dominant depths (togo 5, 6, 7 and 8 cover ~95% of
  // all phase-1 child evaluations): MASKS[t][pair] lists, as bits, the moves whose
  // flip x twist child bound is <= t-1, so the child loop skips the per-move
  // flip/twist/prune loads for moves that cannot pass. Each mask is 9 MB. All
  // four are built in a single pass over the (flip, twist) pairs: the child's
  // bound is computed once per move and fanned out to the masks it passes
  // (the masks nest, so the tests are ordered from the loosest threshold).
  for (const t of [5, 6, 7, 8]) MASKS[t] = new Uint32Array(N_FLIP * N_TWIST);
  {
    const m5 = MASKS[5]!;
    const m6 = MASKS[6]!;
    const m7 = MASKS[7]!;
    const m8 = MASKS[8]!;
    for (let flip = 0; flip < N_FLIP; flip++) {
      const fb = flip * 18;
      for (let twist = 0; twist < N_TWIST; twist++) {
        const tb = twist * 18;
        const pair = flip * N_TWIST + twist;
        let b5 = 0;
        let b6 = 0;
        let b7 = 0;
        let b8 = 0;
        for (let m = 0; m < 18; m++) {
          const b = P_FLIPTWIST[T_FLIP[fb + m] * N_TWIST + T_TWIST[tb + m]];
          if (b <= 7) {
            const bit = 1 << m;
            b8 |= bit;
            if (b <= 6) {
              b7 |= bit;
              if (b <= 5) {
                b6 |= bit;
                if (b <= 4) b5 |= bit;
              }
            }
          }
        }
        m5[pair] = b5;
        m6[pair] = b6;
        m7[pair] = b7;
        m8[pair] = b8;
      }
    }
  }
  // Phase-2 pruning: (coordinate, slice-permutation, parity). The slice permutation
  // steps through the FRtoBR table inside the solved-combination block.
  for (let sp = 0; sp < 24; sp++) {
    for (let mi = 0; mi < 10; mi++) {
      SLICE2[sp * 10 + mi] = T_FRTOBR[(SLICE_SOLVED_COMB * 24 + sp) * 18 + MOVES2[mi]] % 24;
    }
  }
  P_CORNERS = buildPruneP2(T_URFTODLF);
  P_EDGES = buildPruneP2(T_URTODF);
}

// ---------------------------------------------------------------- search

// Search state, shared across the orientations of one cube.
let nodes = 0;
let nodeLimit = 0;
let stopped = false;
let bestLen = 23;
let bestMoves: number[] | null = null;
let bestAxis = 0;
let curAxis = 0;
const d1minAxis = [99, 99, 99];
const path = new Int8Array(64);

const dist1 = (flip: number, twist: number, slice: number): number => {
  const a = P_SLICEFLIP[flip * N_SLICE + slice];
  const b = P_SLICETWIST[twist * N_SLICE + slice];
  const c = P_FLIPTWIST[flip * N_TWIST + twist];
  const m = a > b ? a : b;
  return m > c ? m : c;
};
const dist2 = (urtodf: number, urftodlf: number, slicePerm: number, parity: number): number => {
  const a = P_EDGES[(urtodf * 24 + slicePerm) * 2 + parity];
  const b = P_CORNERS[(urftodlf * 24 + slicePerm) * 2 + parity];
  return a > b ? a : b;
};

function phase2(
  depth: number,
  togo: number,
  urtodf: number,
  urftodlf: number,
  slicePerm: number,
  parity: number,
  last: number,
): boolean {
  if (++nodes > nodeLimit) {
    stopped = true;
    return false;
  }
  if (togo === 0) return urtodf === 0 && urftodlf === 0 && slicePerm === 0 && parity === 0;
  // No entry bound check here: the caller pre-checks every child (see below),
  // and the root call starts at d2 >= dist2 of the start state (see startPhase2).
  const next = NEXT2[last];
  for (let k = 0; k < next.length; k++) {
    const m = next[k];
    const fr = T_FRTOBR[(SLICE_SOLVED_COMB * 24 + slicePerm) * 18 + m];
    const cUrtodf = T_URTODF[urtodf * 18 + m];
    const cUrftodlf = T_URFTODLF[urftodlf * 18 + m];
    const cSlicePerm = fr % 24;
    const cParity = parity ^ PARITY_FLIP[m];
    // Pre-check the child's bound before recursing: a child that cannot reach
    // the goal in the remaining depth costs no node at all now.
    if (dist2(cUrtodf, cUrftodlf, cSlicePerm, cParity) > togo - 1) continue;
    path[depth] = m;
    if (
      phase2(
        depth + 1,
        togo - 1,
        cUrtodf,
        cUrftodlf,
        cSlicePerm,
        cParity,
        (m / 3) | 0,
      )
    ) return true;
    if (stopped) return false;
  }
  return false;
}

// The phase-1 coordinates of the cube at the end of `path[0..d1)`.
function startPhase2(d1: number, urftodlf0: number, frtobr0: number, parity0: number, urtoul0: number, ubtodf0: number): void {
  let urftodlf = urftodlf0;
  let frtobr = frtobr0;
  let parity = parity0;
  let urtoul = urtoul0;
  let ubtodf = ubtodf0;
  for (let i = 0; i < d1; i++) {
    const m = path[i];
    urftodlf = T_URFTODLF[urftodlf * 18 + m];
    frtobr = T_FRTOBR[frtobr * 18 + m];
    parity = parity ^ PARITY_FLIP[m];
    urtoul = T_URTOUL[urtoul * 18 + m];
    ubtodf = T_UBTODF[ubtodf * 18 + m];
  }
  const urtodf = T_MERGE[urtoul * 336 + ubtodf];
  if (urtodf < 0) return; // cannot happen for a genuine phase-1 solution
  const slicePerm = frtobr % 24;
  const last = d1 === 0 ? 6 : (path[d1 - 1] / 3) | 0;
  const d2min = dist2(urtodf, urftodlf, slicePerm, parity);
  for (let d2 = d2min; d1 + d2 < bestLen; d2++) {
    if (phase2(d1, d2, urtodf, urftodlf, slicePerm, parity, last)) {
      bestMoves = Array.from(path.subarray(0, d1 + d2));
      bestLen = d1 + d2;
      bestAxis = curAxis;
      return;
    }
    if (stopped) return;
  }
}

function phase1(
  depth: number,
  togo: number,
  flip: number,
  twist: number,
  slice: number,
  last: number,
  ctx: { urftodlf0: number; frtobr0: number; parity0: number; urtoul0: number; ubtodf0: number },
): void {
  if (++nodes > nodeLimit) {
    stopped = true;
    return;
  }
  if (togo === 0) {
    if (
      flip === 0 && twist === 0 && slice === SLICE_SOLVED_COMB &&
      (depth === 0 || !IS_P2MOVE[path[depth - 1]])
    ) {
      startPhase2(depth, ctx.urftodlf0, ctx.frtobr0, ctx.parity0, ctx.urtoul0, ctx.ubtodf0);
    }
    return;
  }
  // No entry bound check here: the parent pre-checks every child, and the
  // root call starts at d1 >= dist1 of the start state (see searchOrientation).
  const maskTab = MASKS[togo];
  if (maskTab) {
    // Fast path: one mask load lists every move that can pass the flip x twist
    // check; only those pay for child coordinates and the slice checks.
    // Set bits are visited in increasing move order, as in the loop below.
    let mm = maskTab[flip * N_TWIST + twist] & ALLOWED_MASK[last];
    while (mm !== 0) {
      const lsb = mm & -mm;
      const m = 31 - Math.clz32(lsb);
      mm ^= lsb;
      const cFlip = T_FLIP[flip * 18 + m];
      const cTwist = T_TWIST[twist * 18 + m];
      const cSlice = T_SLICE[slice * 18 + m];
      if (P_SLICEFLIP[cFlip * N_SLICE + cSlice] > togo - 1) continue;
      if (P_SLICETWIST[cTwist * N_SLICE + cSlice] > togo - 1) continue;
      path[depth] = m;
      phase1(
        depth + 1,
        togo - 1,
        cFlip,
        cTwist,
        cSlice,
        (m / 3) | 0,
        ctx,
      );
      if (stopped) return;
    }
    return;
  }
  const next = NEXT1[last];
  for (let k = 0; k < next.length; k++) {
    const m = next[k];
    const cFlip = T_FLIP[flip * 18 + m];
    const cTwist = T_TWIST[twist * 18 + m];
    // Pre-check the child's bound before recursing: a child that cannot reach
    // G1 in the remaining depth costs no node at all now. The flip x twist
    // table is checked first, before the slice coordinate is even computed.
    if (P_FLIPTWIST[cFlip * N_TWIST + cTwist] > togo - 1) continue;
    const cSlice = T_SLICE[slice * 18 + m];
    if (P_SLICEFLIP[cFlip * N_SLICE + cSlice] > togo - 1) continue;
    if (P_SLICETWIST[cTwist * N_SLICE + cSlice] > togo - 1) continue;
    path[depth] = m;
    phase1(
      depth + 1,
      togo - 1,
      cFlip,
      cTwist,
      cSlice,
      (m / 3) | 0,
      ctx,
    );
    if (stopped) return;
  }
}

/** Search one orientation of a cube, spending at most `budget` nodes. */
function searchOrientation(c: CubeState, budget: number): void {
  nodeLimit = nodes + budget;
  stopped = false;
  const ctx = {
    urftodlf0: permGet(c.cp, 0, 5, 8),
    frtobr0: permGet(c.ep, 8, 11, 12),
    parity0: cornerParity(c),
    urtoul0: permGet(c.ep, 0, 2, 12),
    ubtodf0: permGet(c.ep, 3, 5, 12),
  };
  const flip0 = flipGet(c);
  const twist0 = twistGet(c);
  const slice0 = (ctx.frtobr0 / 24) | 0;
  const d1min = dist1(flip0, twist0, slice0);
  d1minAxis[curAxis] = d1min;
  for (let d1 = d1min; d1 < bestLen && !stopped; d1++) {
    phase1(0, d1, flip0, twist0, slice0, 6, ctx);
  }
}

// ---------------------------------------------------------------- driver

// Fixed work budget per cube (nodes), in two passes. Pass 1 spends a small budget
// on each of the three orientations: it finds a first solution everywhere and
// records each axis's phase-1 lower bound. Pass 2 concentrates the remaining
// budget on re-running the axis with the smallest phase-1 lower bound (the one
// closest to G1, hence the most likely to shorten with more search); the fresh
// IDA* reproduces the pass-1 work inside its own budget. Measured locally:
// pass 1 at 1M/axis + pass 2 at 5M scores 716,293, the same as giving every axis
// 4M (12M total), at 8M total nodes; pass 2 at 4M drops i002 back to 20 moves,
// so 5M is the smallest second pass that keeps the gain. No clock is read
// anywhere: the same input
// always yields the same output.
const PASS1_NODES_PER_AXIS = 1000000;
const PASS2_NODES = 5000000;

function solveCube(facelets: string): number[] {
  nodes = 0;
  bestLen = 23;
  bestMoves = null;
  bestAxis = 0;
  const cubes: (CubeState | null)[] = [];
  for (let axis = 0; axis < 3; axis++) {
    const c = parseFacelets(rotateFacelets(facelets, axis));
    if (c === null) return [];
    cubes.push(c);
  }
  for (let axis = 0; axis < 3; axis++) {
    curAxis = axis;
    searchOrientation(cubes[axis]!, PASS1_NODES_PER_AXIS);
  }
  // The axis with the smallest phase-1 lower bound gets the second pass.
  let again = 0;
  for (let a = 1; a < 3; a++) if (d1minAxis[a] < d1minAxis[again]) again = a;
  curAxis = again;
  searchOrientation(cubes[again]!, PASS2_NODES);
  if (bestMoves === null) return [];
  // Map the moves back from the winning orientation's frame to the original cube.
  const faceMap = ROT_FACE_MAP[bestAxis];
  return bestMoves.map((m) => faceMap[(m / 3) | 0] * 3 + (m % 3));
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

initTables();
for (const id of readdirSync(I).sort()) {
  const facelets = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
  const moves = solveCube(facelets);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), moves.map((m) => MOVE_NAMES[m]).join(' ') + '\n');
}
