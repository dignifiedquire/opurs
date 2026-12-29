//! DRED quantizer levels.
// Upstream C: `dnn/dred_coding.c`, `dnn/dred_coding.h`

/// Returns the quantizer level of the chunk `i`, counted from the newest one.
// Upstream C: dnn/dred_coding.c:compute_quantizer
#[must_use]
pub(crate) fn compute_quantizer(q0: usize, dq: usize, qmax: usize, i: usize) -> usize {
    const DQ_TABLE: [usize; 8] = [0, 2, 3, 4, 6, 8, 12, 16];
    let quant = q0 + (DQ_TABLE[dq] * i + 8) / 16;
    quant.min(qmax)
}
