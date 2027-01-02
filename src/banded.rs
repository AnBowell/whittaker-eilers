use crate::errors::WhittakerError;
use nalgebra::DMatrix;
use sprs::errors::{LinalgError, SingularMatrixInfo};

/// Lower-triangle storage of an `n x n` symmetric banded matrix with half-bandwidth `band`.
///
/// Entry `(j + off, j)` for `0 <= off <= band` and `j + off < n` is stored at
/// `data[j * (band + 1) + off]`.
#[derive(Clone, Debug)]
pub(crate) struct BandedSym {
    n: usize,
    band: usize,
    data: Vec<f64>,
}

impl BandedSym {
    /// Build the symmetric banded penalty matrix `D^T D` directly without constructing
    /// intermediate sparse matrices.
    ///
    /// For order `d`:
    /// - `d == 0`: `D = I`, so `D^T D = I` (half-bandwidth `0`).
    /// - `d >= n`: `D` has 0 rows, so `D^T D = 0` (half-bandwidth `0`).
    /// - `1 <= d < n`: every row `r` of `D` has nonzeros only in columns `r..=r+d`,
    ///   so `D^T D` is symmetric banded with half-bandwidth `d`.
    pub(crate) fn from_difference_matrix(n: usize, order: usize, x_input: Option<&[f64]>) -> Self {
        if n == 0 || order >= n {
            return Self {
                n,
                band: 0,
                data: vec![0.0; n],
            };
        }
        if order == 0 {
            return Self {
                n,
                band: 0,
                data: vec![1.0; n],
            };
        }

        let stride = order + 1;
        let mut data = vec![0.0; n * stride];
        let rows = n - order;

        match x_input {
            None => {
                // Equally spaced: every row of D has the same binomial difference coefficients
                // coeffs[k] = (-1)^(order - k) * C(order, k).
                let mut coeffs = vec![0.0; stride];
                coeffs[0] = 1.0;
                for k in 1..=order {
                    coeffs[k] = coeffs[k - 1];
                    for c in (1..k).rev() {
                        coeffs[c] = coeffs[c - 1] - coeffs[c];
                    }
                    coeffs[0] = -coeffs[0];
                }

                for r in 0..rows {
                    for c1 in 0..stride {
                        let j = r + c1;
                        let v1 = coeffs[c1];
                        let base = j * stride;
                        for c2 in c1..stride {
                            data[base + (c2 - c1)] += v1 * coeffs[c2];
                        }
                    }
                }
            }
            Some(x) => {
                // Unequally spaced: compact divided-difference rows matching `ddmat(x, n, order)`.
                let mut cur = vec![1.0; n];
                for k in 1..=order {
                    let prev_w = k;
                    let next_w = k + 1;
                    let next_rows = n - k;
                    let mut next = vec![0.0; next_rows * next_w];
                    for r in 0..next_rows {
                        let inv_dx = 1.0 / (x[r + k] - x[r]);
                        let row0 = &cur[r * prev_w..(r + 1) * prev_w];
                        let row1 = &cur[(r + 1) * prev_w..(r + 2) * prev_w];
                        let dst = &mut next[r * next_w..(r + 1) * next_w];
                        dst[0] = -row0[0] * inv_dx;
                        for c in 1..k {
                            dst[c] = (row1[c - 1] - row0[c]) * inv_dx;
                        }
                        dst[k] = row1[k - 1] * inv_dx;
                    }
                    cur = next;
                }

                for r in 0..rows {
                    let row = &cur[r * stride..(r + 1) * stride];
                    for c1 in 0..stride {
                        let j = r + c1;
                        let v1 = row[c1];
                        let base = j * stride;
                        for c2 in c1..stride {
                            data[base + (c2 - c1)] += v1 * row[c2];
                        }
                    }
                }
            }
        }

        Self {
            n,
            band: order,
            data,
        }
    }

    /// Convert `W + lambda * D^T D` to a dense `n x n` matrix (used only as a fallback
    /// for cross-validation if unpivoted banded `LDL^T` encounters a zero pivot).
    pub(crate) fn to_dense_system(&self, lambda: f64, weights: Option<&[f64]>) -> DMatrix<f64> {
        let n = self.n;
        let band = self.band;
        let stride = band + 1;
        let mut mat = DMatrix::zeros(n, n);
        for j in 0..n {
            let w_j = weights.map_or(1.0, |w| w[j]);
            let base = j * stride;
            mat[(j, j)] = w_j + lambda * self.data[base];
            let max_off = band.min(n - 1 - j);
            for off in 1..=max_off {
                let val = lambda * self.data[base + off];
                mat[(j + off, j)] = val;
                mat[(j, j + off)] = val;
            }
        }
        mat
    }
}

/// Unpivoted symmetric banded `L D L^T` factorization of `A = W + lambda * D^T D`.
///
/// `L` is unit lower-triangular with the same half-bandwidth `band` (zero fill-in).
/// Subdiagonal entries `L[j + off, j]` (`1 <= off <= band`) are stored column-contiguously at
/// `l_sub[j * band + (off - 1)]`, and `inv_diag[j] = 1.0 / D[j, j]`.
#[derive(Clone, Debug)]
pub(crate) struct BandedLdl {
    n: usize,
    band: usize,
    inv_diag: Vec<f64>,
    l_sub: Vec<f64>,
}

fn singular_pivot_err(index: usize) -> WhittakerError {
    WhittakerError::SolverError(LinalgError::SingularMatrix(SingularMatrixInfo {
        index,
        reason: "zero pivot",
    }))
}

impl BandedLdl {
    /// Factor `A = W + lambda * dtd` using unpivoted banded `L D L^T`.
    pub(crate) fn factor(
        dtd: &BandedSym,
        lambda: f64,
        weights: Option<&[f64]>,
    ) -> Result<Self, WhittakerError> {
        let n = dtd.n;
        let band = dtd.band;
        if n == 0 {
            return Ok(Self {
                n: 0,
                band,
                inv_diag: Vec::new(),
                l_sub: Vec::new(),
            });
        }

        match band {
            0 => Self::factor_d0(dtd, lambda, weights),
            1 => Self::factor_d1(dtd, lambda, weights),
            2 => Self::factor_d2(dtd, lambda, weights),
            3 => Self::factor_d3(dtd, lambda, weights),
            _ => Self::factor_general(dtd, lambda, weights),
        }
    }

    fn factor_d0(
        dtd: &BandedSym,
        lambda: f64,
        weights: Option<&[f64]>,
    ) -> Result<Self, WhittakerError> {
        let n = dtd.n;
        let mut inv_diag = vec![0.0; n];
        for j in 0..n {
            let w_j = weights.map_or(1.0, |w| w[j]);
            let dj = w_j + lambda * dtd.data[j];
            if dj == 0.0 || !dj.is_finite() {
                return Err(singular_pivot_err(j));
            }
            inv_diag[j] = 1.0 / dj;
        }
        Ok(Self {
            n,
            band: 0,
            inv_diag,
            l_sub: Vec::new(),
        })
    }

    fn factor_d1(
        dtd: &BandedSym,
        lambda: f64,
        weights: Option<&[f64]>,
    ) -> Result<Self, WhittakerError> {
        let n = dtd.n;
        let mut inv_diag = vec![0.0; n];
        let mut l_sub = vec![0.0; n];
        let mut d_m1 = 0.0;
        let mut l1_m1 = 0.0;
        for j in 0..n {
            let w_j = weights.map_or(1.0, |w| w[j]);
            let base = j * 2;
            let a0 = w_j + lambda * dtd.data[base];
            let dj = a0 - l1_m1 * (l1_m1 * d_m1);
            if dj == 0.0 || !dj.is_finite() {
                return Err(singular_pivot_err(j));
            }
            let inv_dj = 1.0 / dj;
            inv_diag[j] = inv_dj;
            let l1_j = if j + 1 < n {
                (lambda * dtd.data[base + 1]) * inv_dj
            } else {
                0.0
            };
            l_sub[j] = l1_j;
            d_m1 = dj;
            l1_m1 = l1_j;
        }
        Ok(Self {
            n,
            band: 1,
            inv_diag,
            l_sub,
        })
    }

    fn factor_d2(
        dtd: &BandedSym,
        lambda: f64,
        weights: Option<&[f64]>,
    ) -> Result<Self, WhittakerError> {
        let n = dtd.n;
        let mut inv_diag = vec![0.0; n];
        let mut l_sub = vec![0.0; n * 2];
        let mut d_m2 = 0.0;
        let mut d_m1 = 0.0;
        let mut l1_m1 = 0.0;
        let mut l2_m1 = 0.0;
        let mut l2_m2 = 0.0;

        for j in 0..n {
            let w_j = weights.map_or(1.0, |w| w[j]);
            let base = j * 3;
            let a0 = w_j + lambda * dtd.data[base];
            let dl1 = l1_m1 * d_m1;
            let dj = a0 - l1_m1 * dl1 - l2_m2 * (l2_m2 * d_m2);
            if dj == 0.0 || !dj.is_finite() {
                return Err(singular_pivot_err(j));
            }
            let inv_dj = 1.0 / dj;
            inv_diag[j] = inv_dj;

            let l1_j = if j + 1 < n {
                let a1 = lambda * dtd.data[base + 1];
                (a1 - l2_m1 * dl1) * inv_dj
            } else {
                0.0
            };
            let l2_j = if j + 2 < n {
                (lambda * dtd.data[base + 2]) * inv_dj
            } else {
                0.0
            };

            let l_base = j * 2;
            l_sub[l_base] = l1_j;
            l_sub[l_base + 1] = l2_j;

            d_m2 = d_m1;
            d_m1 = dj;
            l2_m2 = l2_m1;
            l1_m1 = l1_j;
            l2_m1 = l2_j;
        }
        Ok(Self {
            n,
            band: 2,
            inv_diag,
            l_sub,
        })
    }

    fn factor_d3(
        dtd: &BandedSym,
        lambda: f64,
        weights: Option<&[f64]>,
    ) -> Result<Self, WhittakerError> {
        let n = dtd.n;
        let mut inv_diag = vec![0.0; n];
        let mut l_sub = vec![0.0; n * 3];

        let mut d_m3 = 0.0;
        let mut d_m2 = 0.0;
        let mut d_m1 = 0.0;
        let mut l1_m1 = 0.0;
        let mut l2_m1 = 0.0;
        let mut l3_m1 = 0.0;
        let mut l2_m2 = 0.0;
        let mut l3_m2 = 0.0;
        let mut l3_m3 = 0.0;

        for j in 0..n {
            let w_j = weights.map_or(1.0, |w| w[j]);
            let base = j * 4;
            let a0 = w_j + lambda * dtd.data[base];
            let dl1_m1 = l1_m1 * d_m1;
            let dl2_m2 = l2_m2 * d_m2;
            let dj = a0 - l1_m1 * dl1_m1 - l2_m2 * dl2_m2 - l3_m3 * (l3_m3 * d_m3);
            if dj == 0.0 || !dj.is_finite() {
                return Err(singular_pivot_err(j));
            }
            let inv_dj = 1.0 / dj;
            inv_diag[j] = inv_dj;

            let l1_j = if j + 1 < n {
                let a1 = lambda * dtd.data[base + 1];
                (a1 - l2_m1 * dl1_m1 - l3_m2 * dl2_m2) * inv_dj
            } else {
                0.0
            };
            let l2_j = if j + 2 < n {
                let a2 = lambda * dtd.data[base + 2];
                (a2 - l3_m1 * dl1_m1) * inv_dj
            } else {
                0.0
            };
            let l3_j = if j + 3 < n {
                (lambda * dtd.data[base + 3]) * inv_dj
            } else {
                0.0
            };

            let l_base = j * 3;
            l_sub[l_base] = l1_j;
            l_sub[l_base + 1] = l2_j;
            l_sub[l_base + 2] = l3_j;

            d_m3 = d_m2;
            d_m2 = d_m1;
            d_m1 = dj;
            l3_m3 = l3_m2;
            l2_m2 = l2_m1;
            l3_m2 = l3_m1;
            l1_m1 = l1_j;
            l2_m1 = l2_j;
            l3_m1 = l3_j;
        }
        Ok(Self {
            n,
            band: 3,
            inv_diag,
            l_sub,
        })
    }

    fn factor_general(
        dtd: &BandedSym,
        lambda: f64,
        weights: Option<&[f64]>,
    ) -> Result<Self, WhittakerError> {
        let n = dtd.n;
        let band = dtd.band;
        let stride = band + 1;
        let mut diag = vec![0.0; n];
        let mut inv_diag = vec![0.0; n];
        let mut l_sub = vec![0.0; n * band];

        for j in 0..n {
            let w_j = weights.map_or(1.0, |w| w[j]);
            let a_base = j * stride;
            let mut dj = w_j + lambda * dtd.data[a_base];
            let k_start = j.saturating_sub(band);
            for k in k_start..j {
                let lv = l_sub[k * band + (j - k - 1)];
                dj -= lv * lv * diag[k];
            }
            if dj == 0.0 || !dj.is_finite() {
                return Err(singular_pivot_err(j));
            }
            diag[j] = dj;
            let inv_dj = 1.0 / dj;
            inv_diag[j] = inv_dj;

            let max_i = n.min(j + band + 1);
            for i in (j + 1)..max_i {
                let mut sum = lambda * dtd.data[a_base + (i - j)];
                let k_s = i.saturating_sub(band);
                for k in k_s..j {
                    let l_ik = l_sub[k * band + (i - k - 1)];
                    let l_jk = l_sub[k * band + (j - k - 1)];
                    sum -= l_ik * l_jk * diag[k];
                }
                l_sub[j * band + (i - j - 1)] = sum * inv_dj;
            }
        }

        Ok(Self {
            n,
            band,
            inv_diag,
            l_sub,
        })
    }

    /// Solve `A z = W y` (or `A z = y` when `weights` is `None`) with a single output allocation.
    pub(crate) fn solve(&self, y: &[f64], weights: Option<&[f64]>) -> Vec<f64> {
        let n = self.n;
        if n == 0 {
            return Vec::new();
        }
        let mut out = vec![0.0; n];
        match self.band {
            0 => {
                match weights {
                    Some(w) => {
                        for i in 0..n {
                            out[i] = (w[i] * y[i]) * self.inv_diag[i];
                        }
                    }
                    None => {
                        for i in 0..n {
                            out[i] = y[i] * self.inv_diag[i];
                        }
                    }
                }
                out
            }
            1 => {
                self.solve_d1(y, weights, &mut out);
                out
            }
            2 => {
                self.solve_d2(y, weights, &mut out);
                out
            }
            3 => {
                self.solve_d3(y, weights, &mut out);
                out
            }
            _ => {
                self.solve_general(y, weights, &mut out);
                out
            }
        }
    }

    fn solve_d1(&self, y: &[f64], weights: Option<&[f64]>, out: &mut [f64]) {
        let n = self.n;
        let l = &self.l_sub;
        let inv_d = &self.inv_diag;

        // Forward sweep L v = b
        let mut y_m1 = match weights {
            Some(w) => w[0] * y[0],
            None => y[0],
        };
        out[0] = y_m1;
        match weights {
            Some(w) => {
                for i in 1..n {
                    let yi = w[i] * y[i] - l[i - 1] * y_m1;
                    out[i] = yi;
                    y_m1 = yi;
                }
            }
            None => {
                for i in 1..n {
                    let yi = y[i] - l[i - 1] * y_m1;
                    out[i] = yi;
                    y_m1 = yi;
                }
            }
        }

        // Diagonal scaling and backward sweep L^T z = D^-1 v
        let mut x_p1 = out[n - 1] * inv_d[n - 1];
        out[n - 1] = x_p1;
        for i in (0..n - 1).rev() {
            let xi = out[i] * inv_d[i] - l[i] * x_p1;
            out[i] = xi;
            x_p1 = xi;
        }
    }

    fn solve_d2(&self, y: &[f64], weights: Option<&[f64]>, out: &mut [f64]) {
        let n = self.n;
        let l = &self.l_sub;
        let inv_d = &self.inv_diag;

        // Forward sweep fused with weighted RHS load
        let y0 = match weights {
            Some(w) => w[0] * y[0],
            None => y[0],
        };
        out[0] = y0;
        if n == 1 {
            out[0] = y0 * inv_d[0];
            return;
        }
        let b1 = match weights {
            Some(w) => w[1] * y[1],
            None => y[1],
        };
        let y1 = b1 - l[0] * y0;
        out[1] = y1;

        let mut y_m2 = y0;
        let mut y_m1 = y1;
        match weights {
            Some(w) => {
                for i in 2..n {
                    let bi = w[i] * y[i];
                    let yi = (bi - l[2 * (i - 1)] * y_m1) - l[2 * (i - 2) + 1] * y_m2;
                    out[i] = yi;
                    y_m2 = y_m1;
                    y_m1 = yi;
                }
            }
            None => {
                for i in 2..n {
                    let yi = (y[i] - l[2 * (i - 1)] * y_m1) - l[2 * (i - 2) + 1] * y_m2;
                    out[i] = yi;
                    y_m2 = y_m1;
                    y_m1 = yi;
                }
            }
        }

        // Diagonal scaling and backward sweep L^T z = D^-1 v
        let x_last = out[n - 1] * inv_d[n - 1];
        out[n - 1] = x_last;
        let x_prev = out[n - 2] * inv_d[n - 2] - l[2 * (n - 2)] * x_last;
        out[n - 2] = x_prev;

        let mut x_p2 = x_last;
        let mut x_p1 = x_prev;
        for i in (0..n - 2).rev() {
            let l_base = 2 * i;
            let xi = (out[i] * inv_d[i] - l[l_base] * x_p1) - l[l_base + 1] * x_p2;
            out[i] = xi;
            x_p2 = x_p1;
            x_p1 = xi;
        }
    }

    fn solve_d3(&self, y: &[f64], weights: Option<&[f64]>, out: &mut [f64]) {
        let n = self.n;
        let l = &self.l_sub;
        let inv_d = &self.inv_diag;

        let mut y_m3 = 0.0;
        let mut y_m2 = 0.0;
        let mut y_m1 = 0.0;
        for i in 0..n {
            let mut yi = match weights {
                Some(w) => w[i] * y[i],
                None => y[i],
            };
            if i >= 1 {
                yi -= l[3 * (i - 1)] * y_m1;
            }
            if i >= 2 {
                yi -= l[3 * (i - 2) + 1] * y_m2;
            }
            if i >= 3 {
                yi -= l[3 * (i - 3) + 2] * y_m3;
            }
            out[i] = yi;
            y_m3 = y_m2;
            y_m2 = y_m1;
            y_m1 = yi;
        }

        let mut x_p3 = 0.0;
        let mut x_p2 = 0.0;
        let mut x_p1 = 0.0;
        for i in (0..n).rev() {
            let l_base = 3 * i;
            let mut xi = out[i] * inv_d[i];
            if i + 1 < n {
                xi -= l[l_base] * x_p1;
            }
            if i + 2 < n {
                xi -= l[l_base + 1] * x_p2;
            }
            if i + 3 < n {
                xi -= l[l_base + 2] * x_p3;
            }
            out[i] = xi;
            x_p3 = x_p2;
            x_p2 = x_p1;
            x_p1 = xi;
        }
    }

    fn solve_general(&self, y: &[f64], weights: Option<&[f64]>, out: &mut [f64]) {
        let n = self.n;
        let band = self.band;
        let l = &self.l_sub;
        let inv_d = &self.inv_diag;

        match weights {
            Some(w) => {
                for i in 0..n {
                    out[i] = w[i] * y[i];
                }
            }
            None => out.copy_from_slice(y),
        }

        for i in 0..n {
            let mut sum = out[i];
            let k_start = i.saturating_sub(band);
            for k in k_start..i {
                sum -= l[k * band + (i - k - 1)] * out[k];
            }
            out[i] = sum;
        }

        for i in 0..n {
            out[i] *= inv_d[i];
        }

        for i in (0..n).rev() {
            let mut sum = out[i];
            let max_m = n.min(i + band + 1);
            let l_base = i * band;
            for m in (i + 1)..max_m {
                sum -= l[l_base + (m - i - 1)] * out[m];
            }
            out[i] = sum;
        }
    }

    /// Compute the exact diagonal of `A^-1` in `O(n * band^2)` time via Takahashi's recursion.
    pub(crate) fn inverse_diagonal(&self) -> Vec<f64> {
        let n = self.n;
        if n == 0 {
            return Vec::new();
        }
        match self.band {
            0 => self.inv_diag.clone(),
            1 => {
                let mut diag = vec![0.0; n];
                let mut z0_p1 = self.inv_diag[n - 1];
                diag[n - 1] = z0_p1;
                for j in (0..n - 1).rev() {
                    let l1 = self.l_sub[j];
                    let z1 = -l1 * z0_p1;
                    let z0 = self.inv_diag[j] - l1 * z1;
                    diag[j] = z0;
                    z0_p1 = z0;
                }
                diag
            }
            2 => {
                let mut diag = vec![0.0; n];
                let inv_d = &self.inv_diag;
                let l = &self.l_sub;
                let mut z0_p2 = inv_d[n - 1];
                diag[n - 1] = z0_p2;
                if n == 1 {
                    return diag;
                }
                let l1_last = l[2 * (n - 2)];
                let mut z1_p1 = -l1_last * z0_p2;
                let mut z0_p1 = inv_d[n - 2] - l1_last * z1_p1;
                diag[n - 2] = z0_p1;

                for j in (0..n - 2).rev() {
                    let l1 = l[2 * j];
                    let l2 = l[2 * j + 1];
                    let z2 = -l1 * z1_p1 - l2 * z0_p2;
                    let z1 = -l1 * z0_p1 - l2 * z1_p1;
                    let z0 = (inv_d[j] - l1 * z1) - l2 * z2;
                    diag[j] = z0;
                    z0_p2 = z0_p1;
                    z0_p1 = z0;
                    z1_p1 = z1;
                }
                diag
            }
            band => {
                let stride = band + 1;
                let mut z = vec![0.0; n * stride];
                let mut diag = vec![0.0; n];
                for j in (0..n).rev() {
                    let max_m = n.min(j + band + 1);
                    let l_base = j * band;
                    for k in (j + 1..max_m).rev() {
                        let mut sum = 0.0;
                        for m in (j + 1)..max_m {
                            let (lo, hi) = if m <= k { (m, k) } else { (k, m) };
                            sum -= self.l_sub[l_base + (m - j - 1)] * z[lo * stride + (hi - lo)];
                        }
                        z[j * stride + (k - j)] = sum;
                    }
                    let mut d_val = self.inv_diag[j];
                    for m in (j + 1)..max_m {
                        d_val -= self.l_sub[l_base + (m - j - 1)] * z[j * stride + (m - j)];
                    }
                    z[j * stride] = d_val;
                    diag[j] = d_val;
                }
                diag
            }
        }
    }
}
