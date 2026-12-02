/*
 * matmul.c -- hand-written C matmul kernel for the from-scratch
 * neural network project.
 *
 * Plain C99, no third-party code, no BLAS, no OpenMP, no SIMD
 * intrinsics: just a cache-friendly loop order that a normal C
 * compiler can auto-vectorise. It is compiled as a plain shared
 * library and called from Python through ctypes (stdlib only), so
 * no CPython headers are needed and the pure-Python implementation
 * stays the default reference -- this kernel is strictly OPTIONAL.
 *
 * Contract
 * --------
 *   void matmul_flat(const double *A, const double *B, double *C,
 *                    int m, int k, int n);
 *
 *   Computes C = A . B where A is m x k, B is k x n and C is m x n,
 *   all stored as flat row-major double arrays. The caller must
 *   allocate C with at least m*n doubles. All dimensions must be
 *   >= 0; a zero dimension is a no-op (C is left untouched when
 *   m*n == 0, and zeroed otherwise is unnecessary).
 *
 * Loop order is i-k-j (row of A, then one scalar a = A[i][p],
 * then a whole row of B scaled into C[i][:]). This keeps the
 * inner loop streaming over contiguous memory in both B and C,
 * which is what makes it fast compared with the naive i-j-k
 * triple loop, and it matches the accumulation order of the
 * pure-Python reference in src/neuralnet.py, so results agree
 * to within floating-point round-off.
 */

#include <stddef.h>

/* Exported symbol. Plain C ABI so ctypes can call it directly. */
void matmul_flat(const double *A, const double *B, double *C,
                 int m, int k, int n)
{
    long i, p, j;
    long mn = (long)m * (long)n;

    if (m <= 0 || k <= 0 || n <= 0) {
        /* Degenerate shape: nothing to compute. Zero C so the
         * caller never sees stale data when m*n > 0 but k == 0. */
        for (i = 0; i < mn; i++) {
            C[i] = 0.0;
        }
        return;
    }

    for (i = 0; i < mn; i++) {
        C[i] = 0.0;
    }

    for (i = 0; i < m; i++) {
        const double *a_row = A + i * (long)k;
        double *c_row = C + i * (long)n;
        for (p = 0; p < k; p++) {
            double a = a_row[p];
            if (a == 0.0) {
                continue; /* same skip as the Python reference */
            }
            {
                const double *b_row = B + p * (long)n;
                for (j = 0; j < n; j++) {
                    c_row[j] += a * b_row[j];
                }
            }
        }
    }
}
