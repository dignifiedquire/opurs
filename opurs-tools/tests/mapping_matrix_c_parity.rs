#![allow(unsafe_code, reason = "calls the C reference library")]

use libopus_sys as _;
use opurs::internals::MappingMatrix;

unsafe extern "C" {
    fn mapping_matrix_get_size(rows: i32, cols: i32) -> i32;
    fn mapping_matrix_init(
        matrix: *mut i64,
        rows: i32,
        cols: i32,
        gain: i32,
        data: *const i16,
        data_size: i32,
    );
    fn mapping_matrix_init_transposed(
        matrix: *mut i64,
        rows: i32,
        cols: i32,
        gain: i32,
        data: *const i16,
        data_size: i32,
    );
    fn mapping_matrix_get_data(matrix: *const i64) -> *const i16;
    fn mapping_matrix_multiply_channel_out_int24(
        matrix: *const i64,
        input: *const f32,
        input_row: i32,
        input_rows: i32,
        output: *mut i32,
        output_rows: i32,
        frame_size: i32,
    );
}

/// Compares the 24-bit output of a matrix with one coefficient close to 1 with C.
fn assert_matches_c(input: &[f32]) {
    let coefficient = [i16::MAX];
    let len = i32::try_from(input.len()).expect("few samples");

    // SAFETY: the function only computes a size from its arguments.
    let size = unsafe { mapping_matrix_get_size(1, 1) };
    let mut c_matrix = vec![0i64; usize::try_from(size).expect("valid size").div_ceil(8)];
    let mut expected = vec![0; input.len()];
    // SAFETY: `c_matrix` has the size and the alignment of a C matrix of one row and one column,
    // and `coefficient` holds its two bytes. `input` and `expected` hold `len` samples each.
    unsafe {
        mapping_matrix_init(c_matrix.as_mut_ptr(), 1, 1, 0, coefficient.as_ptr(), 2);
        mapping_matrix_multiply_channel_out_int24(
            c_matrix.as_ptr(),
            input.as_ptr(),
            0,
            1,
            expected.as_mut_ptr(),
            1,
            len,
        );
    }

    let matrix = MappingMatrix::new(1, 1, 0, &coefficient).expect("valid matrix");
    let mut actual = vec![0; input.len()];
    matrix
        .multiply_channel_out_int24(input, 0, 1, &mut actual, 1, input.len())
        .expect("valid dimensions");
    for ((x, expected), actual) in input.iter().zip(&expected).zip(&actual) {
        assert_eq!(actual, expected, "{x:?}");
    }
}

#[test]
fn int24_output_matches_c_over_all_exponents() {
    let input: Vec<_> = (0..=u32::MAX).step_by(4099).map(f32::from_bits).collect();
    assert_matches_c(&input);
    let limit = 2.0f32;
    let special = [
        f32::NAN,
        -f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        limit.next_down(),
        limit,
        limit.next_up(),
        -limit.next_down(),
        -limit,
        -limit.next_up(),
    ];
    assert_matches_c(&special);
}

#[test]
fn transposed_matrix_matches_c() {
    let coefficients = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

    // SAFETY: the function only computes a size from its arguments.
    let size = unsafe { mapping_matrix_get_size(5, 3) };
    let mut c_matrix = vec![0i64; usize::try_from(size).expect("valid size").div_ceil(8)];
    let mut expected = [0; 15];
    // SAFETY: `c_matrix` has the size and the alignment of a C matrix of five rows and three
    // columns, and `coefficients` holds the 30 bytes of its 15 values. The returned pointer is to
    // the 15 values inside `c_matrix`, and `expected` has space for them.
    unsafe {
        mapping_matrix_init_transposed(c_matrix.as_mut_ptr(), 5, 3, 256, coefficients.as_ptr(), 30);
        let data = mapping_matrix_get_data(c_matrix.as_ptr());
        data.copy_to_nonoverlapping(expected.as_mut_ptr(), 15);
    }

    let matrix = MappingMatrix::new(3, 5, 256, &coefficients)
        .expect("valid matrix")
        .transpose();
    assert_eq!((matrix.rows(), matrix.cols(), matrix.gain()), (5, 3, 256));
    assert_eq!(matrix.data(), expected);
}
