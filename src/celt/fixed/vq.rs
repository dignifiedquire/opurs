pub type opus_uint32 = uint32_t;
pub type celt_norm = opus_val32;
pub type opus_val32 = opus_int32;
pub type opus_val64 = opus_int64;
pub type opus_val16 = opus_int16;
pub type opus_int32 = int32_t;
pub type ec_dec = ec_ctx;
pub type uint32_t = __uint32_t;
pub type opus_int64 = int64_t;
pub type opus_int16 = int16_t;
pub type int32_t = __int32_t;
pub type __uint32_t = u32;
pub type int64_t = __int64_t;
pub type int16_t = __int16_t;
pub type __int32_t = i32;
pub type ec_window = opus_uint32;
pub type __int64_t = i64;
pub type __int16_t = i16;
#[derive(Copy, Clone)]
#[repr(C)]
pub struct ec_ctx {
    pub buf: *mut ::core::ffi::c_uchar,
    pub storage: opus_uint32,
    pub end_offs: opus_uint32,
    pub end_window: ec_window,
    pub nend_bits: ::core::ffi::c_int,
    pub nbits_total: ::core::ffi::c_int,
    pub offs: opus_uint32,
    pub rng: opus_uint32,
    pub val: opus_uint32,
    pub ext: opus_uint32,
    pub rem: ::core::ffi::c_int,
    pub error: ::core::ffi::c_int,
}
pub const NORM_SHIFT: ::core::ffi::c_int = 24 as ::core::ffi::c_int;
pub const SPREAD_NONE: ::core::ffi::c_int = 0 as ::core::ffi::c_int;
pub const Q15ONE: ::core::ffi::c_int = 32767 as ::core::ffi::c_int;
pub const EPSILON: ::core::ffi::c_int = 1 as ::core::ffi::c_int;
#[inline]
unsafe extern "C" fn celt_udiv(mut n: opus_uint32, mut d: opus_uint32) -> opus_uint32 {
    return n.wrapping_div(d);
}
#[no_mangle]
pub unsafe extern "C" fn norm_scaleup(
    mut X: *mut celt_norm,
    mut N: ::core::ffi::c_int,
    mut shift: ::core::ffi::c_int,
) {
    let mut i: ::core::ffi::c_int = 0;
    if shift <= 0 as ::core::ffi::c_int {
        return;
    }
    i = 0 as ::core::ffi::c_int;
    while i < N {
        *X.offset(i as isize) = SHL32(*X.offset(i as isize) as opus_val32, shift)
            as celt_norm;
        i += 1;
    }
}
#[no_mangle]
pub unsafe extern "C" fn norm_scaledown(
    mut X: *mut celt_norm,
    mut N: ::core::ffi::c_int,
    mut shift: ::core::ffi::c_int,
) {
    let mut i: ::core::ffi::c_int = 0;
    if shift <= 0 as ::core::ffi::c_int {
        return;
    }
    i = 0 as ::core::ffi::c_int;
    while i < N {
        *X.offset(i as isize) = PSHR32(*X.offset(i as isize) as opus_val32, shift)
            as celt_norm;
        i += 1;
    }
}
#[no_mangle]
pub unsafe extern "C" fn celt_inner_prod_norm(
    mut x: *const celt_norm,
    mut y: *const celt_norm,
    mut len: ::core::ffi::c_int,
    mut arch: ::core::ffi::c_int,
) -> opus_val32 {
    let mut i: ::core::ffi::c_int = 0;
    let mut sum: opus_val32 = 0 as opus_val32;
    i = 0 as ::core::ffi::c_int;
    while i < len {
        sum += (*x.offset(i as isize) * *y.offset(i as isize)) as opus_val32;
        i += 1;
    }
    return sum;
}
#[no_mangle]
pub unsafe extern "C" fn celt_inner_prod_norm_shift(
    mut x: *const celt_norm,
    mut y: *const celt_norm,
    mut len: ::core::ffi::c_int,
    mut arch: ::core::ffi::c_int,
) -> opus_val32 {
    let mut i: ::core::ffi::c_int = 0;
    let mut sum: opus_val64 = 0 as opus_val64;
    i = 0 as ::core::ffi::c_int;
    while i < len {
        sum += *x.offset(i as isize) as opus_val64 * *y.offset(i as isize) as opus_val64;
        i += 1;
    }
    return (sum >> 2 as ::core::ffi::c_int * (NORM_SHIFT - 14 as ::core::ffi::c_int))
        as opus_val32;
}
unsafe extern "C" fn exp_rotation1(
    mut X: *mut celt_norm,
    mut len: ::core::ffi::c_int,
    mut stride: ::core::ffi::c_int,
    mut c: opus_val16,
    mut s: opus_val16,
) {
    let mut i: ::core::ffi::c_int = 0;
    let mut ms: opus_val16 = 0;
    let mut Xptr: *mut celt_norm = ::core::ptr::null_mut::<celt_norm>();
    Xptr = X;
    ms = NEG16(s as opus_val32) as opus_val16;
    norm_scaledown(X, len, NORM_SHIFT - 14 as ::core::ffi::c_int);
    i = 0 as ::core::ffi::c_int;
    while i < len - stride {
        let mut x1: celt_norm = 0;
        let mut x2: celt_norm = 0;
        x1 = *Xptr.offset(0 as ::core::ffi::c_int as isize);
        x2 = *Xptr.offset(stride as isize);
        *Xptr.offset(stride as isize) = EXTRACT16(
            PSHR32(
                MAC16_16(MULT16_16(c, x2 as opus_val16), s, x1 as opus_val16),
                15 as ::core::ffi::c_int,
            ),
        ) as celt_norm;
        let fresh0 = Xptr;
        Xptr = Xptr.offset(1);
        *fresh0 = EXTRACT16(
            PSHR32(
                MAC16_16(MULT16_16(c, x1 as opus_val16), ms, x2 as opus_val16),
                15 as ::core::ffi::c_int,
            ),
        ) as celt_norm;
        i += 1;
    }
    Xptr = X
        .offset(
            (len - 2 as ::core::ffi::c_int * stride - 1 as ::core::ffi::c_int) as isize,
        ) as *mut celt_norm;
    i = len - 2 as ::core::ffi::c_int * stride - 1 as ::core::ffi::c_int;
    while i >= 0 as ::core::ffi::c_int {
        let mut x1_0: celt_norm = 0;
        let mut x2_0: celt_norm = 0;
        x1_0 = *Xptr.offset(0 as ::core::ffi::c_int as isize);
        x2_0 = *Xptr.offset(stride as isize);
        *Xptr.offset(stride as isize) = EXTRACT16(
            PSHR32(
                MAC16_16(MULT16_16(c, x2_0 as opus_val16), s, x1_0 as opus_val16),
                15 as ::core::ffi::c_int,
            ),
        ) as celt_norm;
        let fresh1 = Xptr;
        Xptr = Xptr.offset(-1);
        *fresh1 = EXTRACT16(
            PSHR32(
                MAC16_16(MULT16_16(c, x1_0 as opus_val16), ms, x2_0 as opus_val16),
                15 as ::core::ffi::c_int,
            ),
        ) as celt_norm;
        i -= 1;
    }
    norm_scaleup(X, len, NORM_SHIFT - 14 as ::core::ffi::c_int);
}
#[no_mangle]
pub unsafe extern "C" fn exp_rotation(
    mut X: *mut celt_norm,
    mut len: ::core::ffi::c_int,
    mut dir: ::core::ffi::c_int,
    mut stride: ::core::ffi::c_int,
    mut K: ::core::ffi::c_int,
    mut spread: ::core::ffi::c_int,
) {
    static mut SPREAD_FACTOR: [::core::ffi::c_int; 3] = [
        15 as ::core::ffi::c_int,
        10 as ::core::ffi::c_int,
        5 as ::core::ffi::c_int,
    ];
    let mut i: ::core::ffi::c_int = 0;
    let mut c: opus_val16 = 0;
    let mut s: opus_val16 = 0;
    let mut gain: opus_val16 = 0;
    let mut theta: opus_val16 = 0;
    let mut stride2: ::core::ffi::c_int = 0 as ::core::ffi::c_int;
    let mut factor: ::core::ffi::c_int = 0;
    if 2 as ::core::ffi::c_int * K >= len || spread == SPREAD_NONE {
        return;
    }
    factor = SPREAD_FACTOR[(spread - 1 as ::core::ffi::c_int) as usize];
    gain = MULT32_32_Q31(
        MULT16_16(32767 as ::core::ffi::c_int as opus_val16, len as opus_val16),
        celt_rcp((len + factor * K) as opus_val32),
    ) as opus_val16;
    theta = (MULT16_16_Q15(gain, gain) >> 1 as ::core::ffi::c_int) as opus_val16;
    c = celt_cos_norm(EXTEND32(theta as opus_val32));
    s = celt_cos_norm(EXTEND32(SUB16(Q15ONE as opus_val16, theta)));
    if len >= 8 as ::core::ffi::c_int * stride {
        stride2 = 1 as ::core::ffi::c_int;
        while (stride2 * stride2 + stride2) * stride
            + (stride >> 2 as ::core::ffi::c_int) < len
        {
            stride2 += 1;
        }
    }
    len = celt_udiv(len as opus_uint32, stride as opus_uint32) as ::core::ffi::c_int;
    i = 0 as ::core::ffi::c_int;
    while i < stride {
        if dir < 0 as ::core::ffi::c_int {
            if stride2 != 0 {
                exp_rotation1(X.offset((i * len) as isize), len, stride2, s, c);
            }
            exp_rotation1(
                X.offset((i * len) as isize),
                len,
                1 as ::core::ffi::c_int,
                c,
                s,
            );
        } else {
            exp_rotation1(
                X.offset((i * len) as isize),
                len,
                1 as ::core::ffi::c_int,
                c,
                -(s as ::core::ffi::c_int) as opus_val16,
            );
            if stride2 != 0 {
                exp_rotation1(
                    X.offset((i * len) as isize),
                    len,
                    stride2,
                    s,
                    -(c as ::core::ffi::c_int) as opus_val16,
                );
            }
        }
        i += 1;
    }
}
unsafe extern "C" fn normalise_residual(
    mut iy: *mut ::core::ffi::c_int,
    mut X: *mut celt_norm,
    mut N: ::core::ffi::c_int,
    mut Ryy: opus_val32,
    mut gain: opus_val32,
    mut shift: ::core::ffi::c_int,
) {
    let mut i: ::core::ffi::c_int = 0;
    let mut k: ::core::ffi::c_int = 0;
    let mut t: opus_val32 = 0;
    let mut g: opus_val32 = 0;
    k = celt_ilog2(Ryy as opus_int32) as ::core::ffi::c_int >> 1 as ::core::ffi::c_int;
    t = VSHR32(
        Ryy,
        2 as ::core::ffi::c_int * (k - 7 as ::core::ffi::c_int)
            - 15 as ::core::ffi::c_int,
    );
    g = MULT32_32_Q31(celt_rsqrt_norm32(t), gain);
    i = 0 as ::core::ffi::c_int;
    loop {
        *X.offset(i as isize) = VSHR32(
            MULT16_32_Q15(*iy.offset(i as isize) as opus_val16, g),
            k + 15 as ::core::ffi::c_int - NORM_SHIFT,
        ) as celt_norm;
        i += 1;
        if !(i < N) {
            break;
        }
    };
}
#[no_mangle]
pub unsafe extern "C" fn alg_unquant(
    mut X: *mut celt_norm,
    mut N: ::core::ffi::c_int,
    mut K: ::core::ffi::c_int,
    mut spread: ::core::ffi::c_int,
    mut B: ::core::ffi::c_int,
    mut dec: *mut ec_dec,
    mut gain: opus_val32,
) -> ::core::ffi::c_uint {
    let mut Ryy: opus_val32 = 0;
    let mut collapse_mask: ::core::ffi::c_uint = 0;
    let mut yy_shift: ::core::ffi::c_int = 0 as ::core::ffi::c_int;
    let vla = N as usize;
    let mut iy: Vec<::core::ffi::c_int> = ::std::vec::from_elem(0, vla);
    Ryy = decode_pulses(iy.as_mut_ptr(), N, K, dec);
    normalise_residual(iy.as_mut_ptr(), X, N, Ryy, gain, yy_shift);
    exp_rotation(X, N, -(1 as ::core::ffi::c_int), B, K, spread);
    collapse_mask = extract_collapse_mask(iy.as_mut_ptr(), N, B);
    return collapse_mask;
}
#[no_mangle]
pub unsafe extern "C" fn renormalise_vector(
    mut X: *mut celt_norm,
    mut N: ::core::ffi::c_int,
    mut gain: opus_val32,
    mut arch: ::core::ffi::c_int,
) {
    let mut i: ::core::ffi::c_int = 0;
    let mut k: ::core::ffi::c_int = 0;
    let mut E: opus_val32 = 0;
    let mut g: opus_val16 = 0;
    let mut t: opus_val32 = 0;
    let mut xptr: *mut celt_norm = ::core::ptr::null_mut::<celt_norm>();
    norm_scaledown(X, N, NORM_SHIFT - 14 as ::core::ffi::c_int);
    E = EPSILON as opus_val32 + celt_inner_prod_norm(X, X, N, arch);
    k = celt_ilog2(E as opus_int32) as ::core::ffi::c_int >> 1 as ::core::ffi::c_int;
    t = VSHR32(E, 2 as ::core::ffi::c_int * (k - 7 as ::core::ffi::c_int));
    g = MULT32_32_Q31(celt_rsqrt_norm(t) as opus_val32, gain) as opus_val16;
    xptr = X;
    i = 0 as ::core::ffi::c_int;
    while i < N {
        *xptr = EXTRACT16(
            PSHR32(
                MULT16_16(g, *xptr as opus_val16),
                k + 15 as ::core::ffi::c_int - 14 as ::core::ffi::c_int,
            ),
        ) as celt_norm;
        xptr = xptr.offset(1);
        i += 1;
    }
    norm_scaleup(X, N, NORM_SHIFT - 14 as ::core::ffi::c_int);
}
