pub type opus_val32 = opus_int32;
pub type celt_coef = opus_val16;
pub type opus_val16 = opus_int16;
pub type size_t = usize;
pub type opus_int32 = int32_t;
pub type opus_int16 = int16_t;
pub type int32_t = __int32_t;
pub type int16_t = __int16_t;
pub type __int32_t = i32;
pub type __int16_t = i16;
unsafe extern "C" fn comb_filter_const_c(
    mut y: *mut opus_val32,
    mut x: *mut opus_val32,
    mut T: ::core::ffi::c_int,
    mut N: ::core::ffi::c_int,
    mut g10: celt_coef,
    mut g11: celt_coef,
    mut g12: celt_coef,
) {
    let mut x0: opus_val32 = 0;
    let mut x1: opus_val32 = 0;
    let mut x2: opus_val32 = 0;
    let mut x3: opus_val32 = 0;
    let mut x4: opus_val32 = 0;
    let mut i: ::core::ffi::c_int = 0;
    x4 = *x.offset((-T - 2 as ::core::ffi::c_int) as isize);
    x3 = *x.offset((-T - 1 as ::core::ffi::c_int) as isize);
    x2 = *x.offset(-T as isize);
    x1 = *x.offset((-T + 1 as ::core::ffi::c_int) as isize);
    i = 0 as ::core::ffi::c_int;
    while i < N {
        x0 = *x.offset((i - T + 2 as ::core::ffi::c_int) as isize);
        *y.offset(i as isize) = *x.offset(i as isize)
            + MULT16_32_Q15(g10 as opus_val16, x2)
            + MULT16_32_Q15(g11 as opus_val16, ADD32(x1, x3))
            + MULT16_32_Q15(g12 as opus_val16, ADD32(x0, x4));
        *y.offset(i as isize) = SUB32(*y.offset(i as isize), 1 as opus_val32);
        *y.offset(i as isize) = if *y.offset(i as isize) > 536870911 as opus_val32 {
            536870911 as opus_val32
        } else if *y.offset(i as isize) < -(536870911 as opus_val32) {
            -(536870911 as opus_val32)
        } else {
            *y.offset(i as isize)
        };
        x4 = x3;
        x3 = x2;
        x2 = x1;
        x1 = x0;
        i += 1;
    }
}
#[no_mangle]
pub unsafe extern "C" fn comb_filter(
    mut y: *mut opus_val32,
    mut x: *mut opus_val32,
    mut T0: ::core::ffi::c_int,
    mut T1: ::core::ffi::c_int,
    mut N: ::core::ffi::c_int,
    mut g0: opus_val16,
    mut g1: opus_val16,
    mut tapset0: ::core::ffi::c_int,
    mut tapset1: ::core::ffi::c_int,
    mut window: *const celt_coef,
    mut overlap: ::core::ffi::c_int,
    mut arch: ::core::ffi::c_int,
) {
    let mut i: ::core::ffi::c_int = 0;
    let mut g00: celt_coef = 0;
    let mut g01: celt_coef = 0;
    let mut g02: celt_coef = 0;
    let mut g10: celt_coef = 0;
    let mut g11: celt_coef = 0;
    let mut g12: celt_coef = 0;
    let mut x0: opus_val32 = 0;
    let mut x1: opus_val32 = 0;
    let mut x2: opus_val32 = 0;
    let mut x3: opus_val32 = 0;
    let mut x4: opus_val32 = 0;
    static mut gains: [[opus_val16; 3]; 3] = [
        [
            (0.5f64
                + (0.3066406250f32
                    * ((1 as ::core::ffi::c_int as opus_val32)
                        << 15 as ::core::ffi::c_int) as ::core::ffi::c_float)
                    as ::core::ffi::c_double) as opus_val16,
            (0.5f64
                + (0.2170410156f32
                    * ((1 as ::core::ffi::c_int as opus_val32)
                        << 15 as ::core::ffi::c_int) as ::core::ffi::c_float)
                    as ::core::ffi::c_double) as opus_val16,
            (0.5f64
                + (0.1296386719f32
                    * ((1 as ::core::ffi::c_int as opus_val32)
                        << 15 as ::core::ffi::c_int) as ::core::ffi::c_float)
                    as ::core::ffi::c_double) as opus_val16,
        ],
        [
            (0.5f64
                + (0.4638671875f32
                    * ((1 as ::core::ffi::c_int as opus_val32)
                        << 15 as ::core::ffi::c_int) as ::core::ffi::c_float)
                    as ::core::ffi::c_double) as opus_val16,
            (0.5f64
                + (0.2680664062f32
                    * ((1 as ::core::ffi::c_int as opus_val32)
                        << 15 as ::core::ffi::c_int) as ::core::ffi::c_float)
                    as ::core::ffi::c_double) as opus_val16,
            (0.5f64
                + (0.0f32
                    * ((1 as ::core::ffi::c_int as opus_val32)
                        << 15 as ::core::ffi::c_int) as ::core::ffi::c_float)
                    as ::core::ffi::c_double) as opus_val16,
        ],
        [
            (0.5f64
                + (0.7998046875f32
                    * ((1 as ::core::ffi::c_int as opus_val32)
                        << 15 as ::core::ffi::c_int) as ::core::ffi::c_float)
                    as ::core::ffi::c_double) as opus_val16,
            (0.5f64
                + (0.1000976562f32
                    * ((1 as ::core::ffi::c_int as opus_val32)
                        << 15 as ::core::ffi::c_int) as ::core::ffi::c_float)
                    as ::core::ffi::c_double) as opus_val16,
            (0.5f64
                + (0.0f32
                    * ((1 as ::core::ffi::c_int as opus_val32)
                        << 15 as ::core::ffi::c_int) as ::core::ffi::c_float)
                    as ::core::ffi::c_double) as opus_val16,
        ],
    ];
    if g0 as ::core::ffi::c_int == 0 as ::core::ffi::c_int
        && g1 as ::core::ffi::c_int == 0 as ::core::ffi::c_int
    {
        if x != y {
            memmove(
                y as *mut ::core::ffi::c_void,
                x as *const ::core::ffi::c_void,
                (N as size_t)
                    .wrapping_mul(::core::mem::size_of::<opus_val32>() as size_t)
                    .wrapping_add(
                        (0 as ::core::ffi::c_long
                            * y.offset_from(x) as ::core::ffi::c_long) as size_t,
                    ),
            );
        }
        return;
    }
    T0 = if T0 > 15 as ::core::ffi::c_int { T0 } else { 15 as ::core::ffi::c_int };
    T1 = if T1 > 15 as ::core::ffi::c_int { T1 } else { 15 as ::core::ffi::c_int };
    g00 = MULT16_16_P15(g0, gains[tapset0 as usize][0 as ::core::ffi::c_int as usize])
        as celt_coef;
    g01 = MULT16_16_P15(g0, gains[tapset0 as usize][1 as ::core::ffi::c_int as usize])
        as celt_coef;
    g02 = MULT16_16_P15(g0, gains[tapset0 as usize][2 as ::core::ffi::c_int as usize])
        as celt_coef;
    g10 = MULT16_16_P15(g1, gains[tapset1 as usize][0 as ::core::ffi::c_int as usize])
        as celt_coef;
    g11 = MULT16_16_P15(g1, gains[tapset1 as usize][1 as ::core::ffi::c_int as usize])
        as celt_coef;
    g12 = MULT16_16_P15(g1, gains[tapset1 as usize][2 as ::core::ffi::c_int as usize])
        as celt_coef;
    x1 = *x.offset((-T1 + 1 as ::core::ffi::c_int) as isize);
    x2 = *x.offset(-T1 as isize);
    x3 = *x.offset((-T1 - 1 as ::core::ffi::c_int) as isize);
    x4 = *x.offset((-T1 - 2 as ::core::ffi::c_int) as isize);
    if g0 as ::core::ffi::c_int == g1 as ::core::ffi::c_int && T0 == T1
        && tapset0 == tapset1
    {
        overlap = 0 as ::core::ffi::c_int;
    }
    i = 0 as ::core::ffi::c_int;
    while i < overlap {
        let mut f: celt_coef = 0;
        x0 = *x.offset((i - T1 + 2 as ::core::ffi::c_int) as isize);
        f = MULT16_16_Q15(
            *window.offset(i as isize) as opus_val16,
            *window.offset(i as isize) as opus_val16,
        ) as celt_coef;
        *y.offset(i as isize) = *x.offset(i as isize)
            + MULT16_32_Q15(
                MULT16_16_Q15(
                    (32767 as ::core::ffi::c_int - f as ::core::ffi::c_int)
                        as opus_val16,
                    g00 as opus_val16,
                ) as opus_val16,
                *x.offset((i - T0) as isize),
            )
            + MULT16_32_Q15(
                MULT16_16_Q15(
                    (32767 as ::core::ffi::c_int - f as ::core::ffi::c_int)
                        as opus_val16,
                    g01 as opus_val16,
                ) as opus_val16,
                ADD32(
                    *x.offset((i - T0 + 1 as ::core::ffi::c_int) as isize),
                    *x.offset((i - T0 - 1 as ::core::ffi::c_int) as isize),
                ),
            )
            + MULT16_32_Q15(
                MULT16_16_Q15(
                    (32767 as ::core::ffi::c_int - f as ::core::ffi::c_int)
                        as opus_val16,
                    g02 as opus_val16,
                ) as opus_val16,
                ADD32(
                    *x.offset((i - T0 + 2 as ::core::ffi::c_int) as isize),
                    *x.offset((i - T0 - 2 as ::core::ffi::c_int) as isize),
                ),
            )
            + MULT16_32_Q15(
                MULT16_16_Q15(f as opus_val16, g10 as opus_val16) as opus_val16,
                x2,
            )
            + MULT16_32_Q15(
                MULT16_16_Q15(f as opus_val16, g11 as opus_val16) as opus_val16,
                ADD32(x1, x3),
            )
            + MULT16_32_Q15(
                MULT16_16_Q15(f as opus_val16, g12 as opus_val16) as opus_val16,
                ADD32(x0, x4),
            );
        *y.offset(i as isize) = SUB32(*y.offset(i as isize), 3 as opus_val32);
        *y.offset(i as isize) = if *y.offset(i as isize) > 536870911 as opus_val32 {
            536870911 as opus_val32
        } else if *y.offset(i as isize) < -(536870911 as opus_val32) {
            -(536870911 as opus_val32)
        } else {
            *y.offset(i as isize)
        };
        x4 = x3;
        x3 = x2;
        x2 = x1;
        x1 = x0;
        i += 1;
    }
    if g1 as ::core::ffi::c_int == 0 as ::core::ffi::c_int {
        if x != y {
            memmove(
                y.offset(overlap as isize) as *mut ::core::ffi::c_void,
                x.offset(overlap as isize) as *const ::core::ffi::c_void,
                ((N - overlap) as size_t)
                    .wrapping_mul(::core::mem::size_of::<opus_val32>() as size_t)
                    .wrapping_add(
                        (0 as ::core::ffi::c_long
                            * y
                                .offset(overlap as isize)
                                .offset_from(x.offset(overlap as isize))
                                as ::core::ffi::c_long) as size_t,
                    ),
            );
        }
        return;
    }
    comb_filter_const_c(
        y.offset(i as isize),
        x.offset(i as isize),
        T1,
        N - i,
        g10,
        g11,
        g12,
    );
}
