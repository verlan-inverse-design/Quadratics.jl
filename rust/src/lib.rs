//! C-ABI wrappers around faer, called from `src/linalg/faer.jl`.
//!
//! Every matrix is passed as a pointer plus its shape and its row and column
//! strides in elements, which describes any strided Julia array (column-major
//! arrays and their views). Transposition is done by the caller by swapping
//! shape and strides; conjugation is a flag. Each function returns a status
//! code, and a Rust panic is caught and reported instead of unwinding into
//! Julia.
//!
//! Names follow the repository's camelCase convention rather than Rust's.
#![allow(non_snake_case)]

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::lu::partial_pivoting::{factor as luFactor, solve as luSolve};
use faer::linalg::matmul::matmul;
use faer::linalg::solvers::Solve;
use faer::linalg::triangular_inverse::invert_unit_lower_triangular;
use faer::linalg::triangular_solve as triangular;
use faer::perm::PermRef;
use faer::{c32, c64, Accum, Conj, MatMut, MatRef, Par, Side};
use std::panic::{catch_unwind, AssertUnwindSafe};

/// Status codes, mirrored in `src/linalg/faer.jl`.
const OK: i32 = 0;
const NOT_POSITIVE_DEFINITE: i32 = 1;
const NO_CONVERGENCE: i32 = 2;
const PANICKED: i32 = -1;

fn guard(f: impl FnOnce() -> i32) -> i32 {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(PANICKED)
}

macro_rules! bridge {
    ($T:ty, $R:ty, $fromReal:expr, $realPart:expr,
     $matmulName:ident, $luFactorName:ident, $luSolveName:ident, $llt:ident,
     $eigName:ident, $eigvalsName:ident, $lbltName:ident,
     $lbltFactorsName:ident, $triangularName:ident,
     $unitLowerInverseName:ident, $singularName:ident,
     $singularValuesName:ident, $choleskyFactorName:ident,
     $qrName:ident) => {
        /// dst = alpha * op(lhs) * op(rhs), or dst += … when `accumulate`;
        /// op conjugates when the matching flag is set. lhs is m × k, rhs is
        /// k × n and dst is m × n.
        #[no_mangle]
        pub unsafe extern "C" fn $matmulName(
            dst: *mut $T, m: usize, n: usize,
            dstRowStride: isize, dstColStride: isize,
            lhs: *const $T, k: usize,
            lhsRowStride: isize, lhsColStride: isize, conjLhs: bool,
            rhs: *const $T, rhsRowStride: isize, rhsColStride: isize,
            conjRhs: bool,
            alpha: $R, accumulate: bool,
        ) -> i32 {
            guard(|| {
                let dst = MatMut::<$T>::from_raw_parts_mut(
                    dst, m, n, dstRowStride, dstColStride);
                let lhs = MatRef::<$T>::from_raw_parts(
                    lhs, m, k, lhsRowStride, lhsColStride);
                let rhs = MatRef::<$T>::from_raw_parts(
                    rhs, k, n, rhsRowStride, rhsColStride);
                let beta = if accumulate { Accum::Add } else { Accum::Replace };
                let alpha: $T = ($fromReal)(alpha);
                let seq = Par::Seq;
                match (conjLhs, conjRhs) {
                    (false, false) => matmul(dst, beta, lhs, rhs, alpha, seq),
                    (true, false) =>
                        matmul(dst, beta, lhs.conjugate(), rhs, alpha, seq),
                    (false, true) =>
                        matmul(dst, beta, lhs, rhs.conjugate(), alpha, seq),
                    (true, true) => matmul(dst, beta, lhs.conjugate(),
                                           rhs.conjugate(), alpha, seq),
                }
                OK
            })
        }

        /// LU with partial pivoting of a (n × n) in place, P a = L U: U on
        /// and above the diagonal and L's multipliers below it (L's diagonal
        /// is one), with the row permutation and its inverse, counted from
        /// zero, into `perm` and `permInv` (length n each). The steps are
        /// those of faer's `partial_piv_lu`, on the caller's storage.
        #[no_mangle]
        pub unsafe extern "C" fn $luFactorName(
            a: *mut $T, n: usize, aRowStride: isize, aColStride: isize,
            perm: *mut usize, permInv: *mut usize,
        ) -> i32 {
            guard(|| {
                let a = MatMut::<$T>::from_raw_parts_mut(
                    a, n, n, aRowStride, aColStride);
                let perm = std::slice::from_raw_parts_mut(perm, n);
                let permInv = std::slice::from_raw_parts_mut(permInv, n);
                let mut memory = MemBuffer::new(
                    luFactor::lu_in_place_scratch::<usize, $T>(
                        n, n, Par::Seq, Default::default()));
                luFactor::lu_in_place(a, perm, permInv, Par::Seq,
                                      MemStack::new(&mut memory),
                                      Default::default());
                OK
            })
        }

        /// rhs = a⁻¹ rhs from the factors `lu` (n × n) and the permutation
        /// that `$luFactorName` wrote, neither of which is modified.
        #[no_mangle]
        pub unsafe extern "C" fn $luSolveName(
            lu: *const $T, n: usize, luRowStride: isize, luColStride: isize,
            perm: *const usize, permInv: *const usize,
            rhs: *mut $T, nrhs: usize, rhsRowStride: isize, rhsColStride: isize,
        ) -> i32 {
            guard(|| {
                let lu = MatRef::<$T>::from_raw_parts(
                    lu, n, n, luRowStride, luColStride);
                let perm = PermRef::<usize>::new_checked(
                    std::slice::from_raw_parts(perm, n),
                    std::slice::from_raw_parts(permInv, n), n);
                let rhs = MatMut::<$T>::from_raw_parts_mut(
                    rhs, n, nrhs, rhsRowStride, rhsColStride);
                let mut memory = MemBuffer::new(
                    luSolve::solve_in_place_scratch::<usize, $T>(
                        n, nrhs, Par::Seq));
                // Each triangular solve reads its own triangle of `lu`.
                luSolve::solve_in_place_with_conj(
                    lu, lu, perm, Conj::No, rhs, Par::Seq,
                    MemStack::new(&mut memory));
                OK
            })
        }

        /// rhs = t⁻¹ rhs for the triangular t that the lower (`lower`) or
        /// the upper triangle of a (n × n) describes, its diagonal taken
        /// for ones when `unit`, its entries conjugated when `conjugate`.
        /// The other triangle of a is not read, and a is not modified. An
        /// adjoint is the caller's: the transposed view, the other
        /// triangle and the conjugation. A zero on the diagonal is not
        /// looked for (the caller does).
        #[no_mangle]
        pub unsafe extern "C" fn $triangularName(
            a: *const $T, n: usize, aRowStride: isize, aColStride: isize,
            lower: bool, unit: bool, conjugate: bool,
            rhs: *mut $T, nrhs: usize, rhsRowStride: isize, rhsColStride: isize,
        ) -> i32 {
            guard(|| {
                let a = MatRef::<$T>::from_raw_parts(
                    a, n, n, aRowStride, aColStride);
                let rhs = MatMut::<$T>::from_raw_parts_mut(
                    rhs, n, nrhs, rhsRowStride, rhsColStride);
                let conj = if conjugate { Conj::Yes } else { Conj::No };
                let seq = Par::Seq;
                match (lower, unit) {
                    (true, false) =>
                        triangular::solve_lower_triangular_in_place_with_conj(
                            a, conj, rhs, seq),
                    (true, true) => triangular::
                        solve_unit_lower_triangular_in_place_with_conj(
                            a, conj, rhs, seq),
                    (false, false) =>
                        triangular::solve_upper_triangular_in_place_with_conj(
                            a, conj, rhs, seq),
                    (false, true) => triangular::
                        solve_unit_upper_triangular_in_place_with_conj(
                            a, conj, rhs, seq),
                }
                OK
            })
        }

        /// The inverse of the unit lower triangular matrix that a (n × n)
        /// holds below its diagonal, into dst below its diagonal: the
        /// diagonals and what stands above them are neither read nor
        /// written.
        #[no_mangle]
        pub unsafe extern "C" fn $unitLowerInverseName(
            a: *const $T, n: usize, aRowStride: isize, aColStride: isize,
            dst: *mut $T, dstRowStride: isize, dstColStride: isize,
        ) -> i32 {
            guard(|| {
                let a = MatRef::<$T>::from_raw_parts(
                    a, n, n, aRowStride, aColStride);
                let dst = MatMut::<$T>::from_raw_parts_mut(
                    dst, n, n, dstRowStride, dstColStride);
                invert_unit_lower_triangular(dst, a, Par::Seq);
                OK
            })
        }

        /// rhs = a⁻¹ rhs by Cholesky, reading the lower triangle of a.
        #[no_mangle]
        pub unsafe extern "C" fn $llt(
            a: *const $T, n: usize, aRowStride: isize, aColStride: isize,
            rhs: *mut $T, nrhs: usize, rhsRowStride: isize, rhsColStride: isize,
        ) -> i32 {
            guard(|| {
                let a = MatRef::<$T>::from_raw_parts(
                    a, n, n, aRowStride, aColStride);
                let rhs = MatMut::<$T>::from_raw_parts_mut(
                    rhs, n, nrhs, rhsRowStride, rhsColStride);
                match a.llt(Side::Lower) {
                    Ok(factor) => {
                        factor.solve_in_place(rhs);
                        OK
                    }
                    Err(_) => NOT_POSITIVE_DEFINITE,
                }
            })
        }

        /// Eigendecomposition of a self-adjoint a (lower triangle read):
        /// eigenvalues in nondecreasing order into `values` (length n),
        /// eigenvectors as the columns of `vectors` (n × n).
        #[no_mangle]
        pub unsafe extern "C" fn $eigName(
            a: *const $T, n: usize, aRowStride: isize, aColStride: isize,
            values: *mut $R,
            vectors: *mut $T, vectorsRowStride: isize, vectorsColStride: isize,
        ) -> i32 {
            guard(|| {
                let a = MatRef::<$T>::from_raw_parts(
                    a, n, n, aRowStride, aColStride);
                match a.self_adjoint_eigen(Side::Lower) {
                    Ok(evd) => {
                        let s = evd.S().column_vector();
                        for i in 0..n {
                            *values.add(i) = ($realPart)(s[i]);
                        }
                        let mut v = MatMut::<$T>::from_raw_parts_mut(
                            vectors, n, n, vectorsRowStride, vectorsColStride);
                        v.copy_from(evd.U());
                        OK
                    }
                    Err(_) => NO_CONVERGENCE,
                }
            })
        }

        /// Eigenvalues of a self-adjoint a (lower triangle read), without
        /// eigenvectors, in nondecreasing order into `values` (length n).
        #[no_mangle]
        pub unsafe extern "C" fn $eigvalsName(
            a: *const $T, n: usize, aRowStride: isize, aColStride: isize,
            values: *mut $R,
        ) -> i32 {
            guard(|| {
                let a = MatRef::<$T>::from_raw_parts(
                    a, n, n, aRowStride, aColStride);
                match a.self_adjoint_eigenvalues(Side::Lower) {
                    Ok(s) => {
                        for i in 0..n {
                            *values.add(i) = s[i];
                        }
                        OK
                    }
                    Err(_) => NO_CONVERGENCE,
                }
            })
        }

        /// The thin singular value decomposition a = u s vᴴ of a (m × n),
        /// k = min(m, n): the singular values in nonincreasing order into
        /// `values` (length k), the left vectors as the columns of u
        /// (m × k) and the right ones as those of v (n × k).
        #[no_mangle]
        pub unsafe extern "C" fn $singularName(
            a: *const $T, m: usize, n: usize,
            aRowStride: isize, aColStride: isize,
            values: *mut $R,
            u: *mut $T, uRowStride: isize, uColStride: isize,
            v: *mut $T, vRowStride: isize, vColStride: isize,
        ) -> i32 {
            guard(|| {
                let a = MatRef::<$T>::from_raw_parts(
                    a, m, n, aRowStride, aColStride);
                let k = m.min(n);
                match a.thin_svd() {
                    Ok(svd) => {
                        let s = svd.S().column_vector();
                        for i in 0..k {
                            *values.add(i) = ($realPart)(s[i]);
                        }
                        let mut left = MatMut::<$T>::from_raw_parts_mut(
                            u, m, k, uRowStride, uColStride);
                        left.copy_from(svd.U());
                        let mut right = MatMut::<$T>::from_raw_parts_mut(
                            v, n, k, vRowStride, vColStride);
                        right.copy_from(svd.V());
                        OK
                    }
                    Err(_) => NO_CONVERGENCE,
                }
            })
        }

        /// The singular values of a (m × n) alone, in nonincreasing order
        /// into `values` (length min(m, n)).
        #[no_mangle]
        pub unsafe extern "C" fn $singularValuesName(
            a: *const $T, m: usize, n: usize,
            aRowStride: isize, aColStride: isize,
            values: *mut $R,
        ) -> i32 {
            guard(|| {
                let a = MatRef::<$T>::from_raw_parts(
                    a, m, n, aRowStride, aColStride);
                match a.singular_values() {
                    Ok(s) => {
                        for i in 0..m.min(n) {
                            *values.add(i) = s[i];
                        }
                        OK
                    }
                    Err(_) => NO_CONVERGENCE,
                }
            })
        }

        /// Bunch–Kaufman factorization P a Pᵀ = L B Lᴴ of a self-adjoint a
        /// (lower triangle read), returning only the block diagonal B, which
        /// is all its inertia needs: its (real) diagonal into `diag` and its
        /// subdiagonal into `subdiag` (both length n), where a nonzero
        /// subdiag[i] marks the 2 × 2 block at (i, i + 1).
        #[no_mangle]
        pub unsafe extern "C" fn $lbltName(
            a: *const $T, n: usize, aRowStride: isize, aColStride: isize,
            diag: *mut $R, subdiag: *mut $T,
        ) -> i32 {
            guard(|| {
                let a = MatRef::<$T>::from_raw_parts(
                    a, n, n, aRowStride, aColStride);
                let factor = a.lblt(Side::Lower);
                let d = factor.B_diag().column_vector();
                let s = factor.B_subdiag().column_vector();
                for i in 0..n {
                    *diag.add(i) = ($realPart)(d[i]);
                    *subdiag.add(i) = s[i];
                }
                OK
            })
        }

        /// The same factorization as `$lbltName`, by the same steps, with its
        /// factors for a certificate of its inertia: B's diagonal and
        /// subdiagonal as there, L (unit lower triangular, zero above the
        /// diagonal) into `l` (n × n), and the permutation, counted from
        /// zero, into `perm` (length n), so that (P a Pᵀ)ᵢⱼ is
        /// a[perm[i], perm[j]].
        #[no_mangle]
        pub unsafe extern "C" fn $lbltFactorsName(
            a: *const $T, n: usize, aRowStride: isize, aColStride: isize,
            diag: *mut $R, subdiag: *mut $T,
            l: *mut $T, lRowStride: isize, lColStride: isize,
            perm: *mut usize,
        ) -> i32 {
            guard(|| {
                let a = MatRef::<$T>::from_raw_parts(
                    a, n, n, aRowStride, aColStride);
                let factor = a.lblt(Side::Lower);
                let d = factor.B_diag().column_vector();
                let s = factor.B_subdiag().column_vector();
                for i in 0..n {
                    *diag.add(i) = ($realPart)(d[i]);
                    *subdiag.add(i) = s[i];
                }
                let mut lOut = MatMut::<$T>::from_raw_parts_mut(
                    l, n, n, lRowStride, lColStride);
                lOut.copy_from(factor.L());
                let (forward, _) = factor.P().arrays();
                for i in 0..n {
                    *perm.add(i) = forward[i];
                }
                OK
            })
        }

        /// dst = the lower triangular factor of the Cholesky factorization
        /// a = L Lᴴ (lower triangle of a read), with zeros above its
        /// diagonal; NOT_POSITIVE_DEFINITE, with dst as it was, where a
        /// pivot is not positive.
        #[no_mangle]
        pub unsafe extern "C" fn $choleskyFactorName(
            a: *const $T, n: usize, aRowStride: isize, aColStride: isize,
            dst: *mut $T, dstRowStride: isize, dstColStride: isize,
        ) -> i32 {
            guard(|| {
                let a = MatRef::<$T>::from_raw_parts(
                    a, n, n, aRowStride, aColStride);
                let mut dst = MatMut::<$T>::from_raw_parts_mut(
                    dst, n, n, dstRowStride, dstColStride);
                match a.llt(Side::Lower) {
                    Ok(factor) => {
                        dst.copy_from(factor.L());
                        OK
                    }
                    Err(_) => NOT_POSITIVE_DEFINITE,
                }
            })
        }

        /// The Householder QR factorization a = q r of an m × n matrix:
        /// r is min(m, n) × n, upper trapezoidal, and q has `qCols`
        /// columns, min(m, n) for the thin factor and m for the whole
        /// unitary one.
        #[no_mangle]
        pub unsafe extern "C" fn $qrName(
            a: *const $T, m: usize, n: usize,
            aRowStride: isize, aColStride: isize,
            q: *mut $T, qCols: usize, qRowStride: isize, qColStride: isize,
            r: *mut $T, rRowStride: isize, rColStride: isize,
        ) -> i32 {
            guard(|| {
                let a = MatRef::<$T>::from_raw_parts(
                    a, m, n, aRowStride, aColStride);
                let k = m.min(n);
                let factor = a.qr();
                let mut qOut = MatMut::<$T>::from_raw_parts_mut(
                    q, m, qCols, qRowStride, qColStride);
                if qCols == k {
                    qOut.copy_from(factor.compute_thin_Q());
                } else {
                    qOut.copy_from(factor.compute_Q());
                }
                let mut rOut = MatMut::<$T>::from_raw_parts_mut(
                    r, k, n, rRowStride, rColStride);
                rOut.copy_from(factor.thin_R());
                OK
            })
        }
    };
}

bridge!(f32, f32, |a: f32| a, |x: f32| x,
        faerMatmulF32, faerLuFactorF32, faerLuFactoredSolveF32,
        faerCholeskySolveF32, faerHermitianEigenF32,
        faerHermitianEigenvaluesF32, faerLbltF32,
        faerLbltFactorsF32, faerTriangularSolveF32,
        faerUnitLowerInverseF32, faerSingularF32,
        faerSingularValuesF32, faerCholeskyFactorF32,
        faerQrF32);
bridge!(f64, f64, |a: f64| a, |x: f64| x,
        faerMatmulF64, faerLuFactorF64, faerLuFactoredSolveF64,
        faerCholeskySolveF64, faerHermitianEigenF64,
        faerHermitianEigenvaluesF64, faerLbltF64,
        faerLbltFactorsF64, faerTriangularSolveF64,
        faerUnitLowerInverseF64, faerSingularF64,
        faerSingularValuesF64, faerCholeskyFactorF64,
        faerQrF64);
bridge!(c32, f32, |a: f32| c32::new(a, 0.0), |x: c32| x.re,
        faerMatmulC32, faerLuFactorC32, faerLuFactoredSolveC32,
        faerCholeskySolveC32, faerHermitianEigenC32,
        faerHermitianEigenvaluesC32, faerLbltC32,
        faerLbltFactorsC32, faerTriangularSolveC32,
        faerUnitLowerInverseC32, faerSingularC32,
        faerSingularValuesC32, faerCholeskyFactorC32,
        faerQrC32);
bridge!(c64, f64, |a: f64| c64::new(a, 0.0), |x: c64| x.re,
        faerMatmulC64, faerLuFactorC64, faerLuFactoredSolveC64,
        faerCholeskySolveC64, faerHermitianEigenC64,
        faerHermitianEigenvaluesC64, faerLbltC64,
        faerLbltFactorsC64, faerTriangularSolveC64,
        faerUnitLowerInverseC64, faerSingularC64,
        faerSingularValuesC64, faerCholeskyFactorC64,
        faerQrC64);

/// Approximate minimum degree ordering for the pattern of A + Aᵀ, where A is
/// n × n in compressed sparse column form: 0-based column pointers (n + 1) and
/// row indices, sorted within each column. Writes the elimination order to
/// `perm` (perm[k] is the variable eliminated k-th) and its inverse to
/// `permInv`. Only the pattern is read, so it serves every element type.
#[no_mangle]
pub unsafe extern "C" fn faerAmdOrder(
    n: usize, colPtr: *const usize, rowIdx: *const usize,
    perm: *mut usize, permInv: *mut usize,
) -> i32 {
    use faer::sparse::linalg::amd;
    use faer::sparse::SymbolicSparseColMatRef;
    guard(|| {
        let colPtr = std::slice::from_raw_parts(colPtr, n + 1);
        let nnz = colPtr[n];
        let rowIdx = std::slice::from_raw_parts(rowIdx, nnz);
        let pattern =
            SymbolicSparseColMatRef::new_checked(n, n, colPtr, None, rowIdx);
        let perm = std::slice::from_raw_parts_mut(perm, n);
        let permInv = std::slice::from_raw_parts_mut(permInv, n);
        let mut memory = MemBuffer::new(amd::order_scratch::<usize>(n, nnz));
        match amd::order(perm, permInv, pattern, amd::Control::default(),
                         MemStack::new(&mut memory)) {
            Ok(_) => OK,
            Err(_) => NO_CONVERGENCE,
        }
    })
}
