/**
 * Self-contained special functions and dense linear algebra for the regression
 * skill.  JavaScript has neither scipy nor numpy, so the distribution CDFs and the
 * matrix routines the fit needs are implemented here.
 *
 * All of it is validated against scipy / numpy in tests/test_regression.ts.
 *
 * Accuracy notes:
 *   lgamma   Lanczos (g=7, n=9), ~1e-15 relative.
 *   gammainc regularized lower P(a,x): series for x < a+1, continued fraction
 *            otherwise -- the standard split, ~1e-15.
 *   erf      via P(1/2, x^2), which is exact for the normal CDF's purposes.
 *   betainc  regularized I_x(a,b) by continued fraction (Lentz), ~1e-15.
 *
 * The p-value formulas deliberately mirror the Python module's
 * (2*(1-Phi(|z|)), 2*(1-F_t(|x|))) rather than using a more accurate upper-tail
 * form, so that both languages agree to machine precision -- parity with the
 * reference implementation matters more here than absolute tail accuracy.
 */

// ------------------------------------------------------------------
// Gamma / beta special functions
// ------------------------------------------------------------------

const LANCZOS_G = 7;
const LANCZOS_C = [
  0.99999999999980993, 676.5203681218851, -1259.1392167224028,
  771.32342877765313, -176.61502916214059, 12.507343278686905,
  -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
];

/** Natural log of the gamma function (Lanczos approximation). */
export function lgamma(x: number): number {
  if (x < 0.5) {
    return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lgamma(1 - x);
  }
  const z = x - 1;
  let a = LANCZOS_C[0];
  const t = z + LANCZOS_G + 0.5;
  for (let i = 1; i < LANCZOS_G + 2; i++) a += LANCZOS_C[i] / (z + i);
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(a);
}

/** Regularized lower incomplete gamma P(a, x), by series expansion (x < a+1). */
function gammaincSeries(a: number, x: number): number {
  let ap = a;
  let sum = 1 / a;
  let del = sum;
  for (let i = 0; i < 500; i++) {
    ap += 1;
    del *= x / ap;
    sum += del;
    if (Math.abs(del) < Math.abs(sum) * 1e-17) break;
  }
  return sum * Math.exp(-x + a * Math.log(x) - lgamma(a));
}

/** Regularized upper incomplete gamma Q(a, x), by continued fraction (x >= a+1). */
function gammaincContinued(a: number, x: number): number {
  const tiny = 1e-300;
  let b = x + 1 - a;
  let c = 1 / tiny;
  let d = 1 / b;
  let h = d;
  for (let i = 1; i <= 500; i++) {
    const an = -i * (i - a);
    b += 2;
    d = an * d + b;
    if (Math.abs(d) < tiny) d = tiny;
    c = b + an / c;
    if (Math.abs(c) < tiny) c = tiny;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < 1e-17) break;
  }
  return Math.exp(-x + a * Math.log(x) - lgamma(a)) * h;
}

/** Regularized lower incomplete gamma P(a, x). */
export function gammainc(a: number, x: number): number {
  if (x <= 0) return 0;
  return x < a + 1 ? gammaincSeries(a, x) : 1 - gammaincContinued(a, x);
}

/** Error function, via the regularized incomplete gamma: erf(x) = sign(x) P(1/2, x^2). */
export function erf(x: number): number {
  if (x === 0) return 0;
  const v = gammainc(0.5, x * x);
  return x > 0 ? v : -v;
}

/** Continued fraction for the incomplete beta function (Lentz's method). */
function betacf(a: number, b: number, x: number, itmax = 300, eps = 3e-16): number {
  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < 1e-300) d = 1e-300;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= itmax; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < 1e-300) d = 1e-300;
    c = 1 + aa / c;
    if (Math.abs(c) < 1e-300) c = 1e-300;
    d = 1 / d;
    h *= d * c;
    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < 1e-300) d = 1e-300;
    c = 1 + aa / c;
    if (Math.abs(c) < 1e-300) c = 1e-300;
    d = 1 / d;
    const de = d * c;
    h *= de;
    if (Math.abs(de - 1) < eps) break;
  }
  return h;
}

/** Regularized incomplete beta function I_x(a, b). */
export function betainc(a: number, b: number, x: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const lbeta = lgamma(a) + lgamma(b) - lgamma(a + b);
  const front = Math.exp(Math.log(x) * a + Math.log1p(-x) * b - lbeta);
  if (x < (a + 1) / (a + b + 2)) return (front * betacf(a, b, x)) / a;
  return 1 - (front * betacf(b, a, 1 - x)) / b;
}

// ------------------------------------------------------------------
// Distribution CDFs (mirroring the Python module's formulas)
// ------------------------------------------------------------------

/** Standard normal CDF. */
export function normCdf(x: number): number {
  return 0.5 * (1 + erf(x / Math.SQRT2));
}

/** Student-t CDF: P(T_df <= x). */
export function tCdf(x: number, df: number): number {
  const xb = df / (df + x * x);
  const ib = betainc(df / 2, 0.5, xb);
  return x > 0 ? 1 - 0.5 * ib : 0.5 * ib;
}

/** Two-sided Student-t tail: P(|T_df| > |x|). */
export function tSfAbs(x: number, df: number): number {
  return 2 * (1 - tCdf(Math.abs(x), df));
}

/** Upper tail of the F distribution: P(F_{d1,d2} > x). */
export function fSf(x: number, d1: number, d2: number): number {
  if (x <= 0) return 1;
  return 1 - betainc(d1 / 2, d2 / 2, (d1 * x) / (d1 * x + d2));
}

// ------------------------------------------------------------------
// Dense linear algebra
// ------------------------------------------------------------------

export type Matrix = number[][];

/** Matrix transpose. */
export function transpose(A: Matrix): Matrix {
  const n = A.length;
  const m = A[0].length;
  const T: Matrix = Array.from({ length: m }, () => new Array<number>(n).fill(0));
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) T[j][i] = A[i][j];
  return T;
}

/** Matrix product A B. */
export function matmul(A: Matrix, B: Matrix): Matrix {
  const n = A.length;
  const k = B.length;
  const m = B[0].length;
  const C: Matrix = Array.from({ length: n }, () => new Array<number>(m).fill(0));
  for (let i = 0; i < n; i++) {
    for (let t = 0; t < k; t++) {
      const a = A[i][t];
      if (a === 0) continue;
      for (let j = 0; j < m; j++) C[i][j] += a * B[t][j];
    }
  }
  return C;
}

/** Matrix-vector product A v. */
export function matvec(A: Matrix, v: number[]): number[] {
  return A.map((row) => row.reduce((s, a, j) => s + a * v[j], 0));
}

/**
 * Solve A x = b by Gauss-Jordan elimination with partial pivoting.
 * Throws if the matrix is singular to working precision.
 */
export function solve(A: Matrix, b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
    }
    if (Math.abs(M[piv][col]) < 1e-300) throw new Error(`singular matrix at column ${col}`);
    if (piv !== col) {
      const t = M[piv];
      M[piv] = M[col];
      M[col] = t;
    }
    const d = M[col][col];
    for (let r = col + 1; r < n; r++) {
      const f = M[r][col] / d;
      if (f === 0) continue;
      for (let c = col; c <= n; c++) M[r][c] -= f * M[col][c];
    }
  }
  const x = new Array<number>(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let s = M[i][n];
    for (let j = i + 1; j < n; j++) s -= M[i][j] * x[j];
    x[i] = s / M[i][i];
  }
  return x;
}

/** Matrix inverse by Gauss-Jordan with partial pivoting. */
export function inverse(A: Matrix): Matrix {
  const n = A.length;
  const M = A.map((row, i) => {
    const aug = new Array<number>(2 * n).fill(0);
    for (let j = 0; j < n; j++) aug[j] = row[j];
    aug[n + i] = 1;
    return aug;
  });
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
    }
    if (Math.abs(M[piv][col]) < 1e-300) throw new Error(`singular matrix at column ${col}`);
    if (piv !== col) {
      const t = M[piv];
      M[piv] = M[col];
      M[col] = t;
    }
    const d = M[col][col];
    for (let c = 0; c < 2 * n; c++) M[col][c] /= d;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = M[r][col];
      if (f === 0) continue;
      for (let c = 0; c < 2 * n; c++) M[r][c] -= f * M[col][c];
    }
  }
  return M.map((row) => row.slice(n));
}

/**
 * Least squares argmin_b ||A b - y||, solved through the normal equations
 * (A'A) b = A'y.
 *
 * numpy's lstsq uses an SVD, which also handles rank-deficient designs; this
 * normal-equations route is adequate for the well-posed designs the add-in
 * fits, and agrees with numpy to ~1e-10 on the golden fixtures (checked in the
 * tests).  A rank-deficient design raises rather than returning a minimum-norm
 * solution -- a deliberate difference, surfaced instead of hidden.
 */
export function lstsq(A: Matrix, y: number[]): number[] {
  const At = transpose(A);
  const AtA = matmul(At, A);
  const Aty = matvec(At, y);
  return solve(AtA, Aty);
}
