pub type opus_val32 = opus_int32;
pub type opus_val16 = opus_int16;
pub type opus_uint32 = uint32_t;
pub type opus_int64 = int64_t;
pub type opus_int32 = int32_t;
pub type opus_uint16 = uint16_t;
pub type opus_int16 = int16_t;
// 24 bits
pub type opus_res = opus_val32;
// 16 bits
pub type opus_res = opus_val16;
pub type uint32_t = __uint32_t;
pub type int64_t = __int64_t;
pub type int32_t = __int32_t;
pub type uint16_t = __uint16_t;
pub type int16_t = __int16_t;
pub type __uint32_t = u32;
pub type __int64_t = i64;
pub type __int32_t = i32;
pub type __uint16_t = u16;
pub type __int16_t = i16;
pub const EC_CLZ0: ::core::ffi::c_int = ::core::mem::size_of::<::core::ffi::c_uint>()
    as ::core::ffi::c_int * CHAR_BIT;
pub const D0: ::core::ffi::c_int = 16383 as ::core::ffi::c_int;
pub const D1: ::core::ffi::c_int = 22804 as ::core::ffi::c_int;
pub const D2: ::core::ffi::c_int = 14819 as ::core::ffi::c_int;
pub const D3: ::core::ffi::c_int = 10204 as ::core::ffi::c_int;
pub const CHAR_BIT: ::core::ffi::c_int = __CHAR_BIT__;
pub const __CHAR_BIT__: ::core::ffi::c_int = 8 as ::core::ffi::c_int;
#[inline]
unsafe extern "C" fn EXTRACT16(mut a: opus_val32) -> opus_val16 {
    return a as opus_val16;
}
#[inline]
unsafe extern "C" fn EXTEND32(mut a: opus_val32) -> opus_val32 {
    return a;
}
#[inline]
unsafe extern "C" fn NEG16(mut a: opus_val32) -> opus_val32 {
    return -a;
}
#[inline]
unsafe extern "C" fn ADD16(mut a: opus_val16, mut b: opus_val16) -> opus_val16 {
    return (a as ::core::ffi::c_int + b as ::core::ffi::c_int) as opus_val16;
}
#[inline]
unsafe extern "C" fn SUB16(mut a: opus_val16, mut b: opus_val16) -> opus_val32 {
    return a as opus_val32 - b as opus_val32;
}
#[inline]
unsafe extern "C" fn ADD32(mut a: opus_val32, mut b: opus_val32) -> opus_val32 {
    return a + b;
}
#[inline]
unsafe extern "C" fn SUB32(mut a: opus_val32, mut b: opus_val32) -> opus_val32 {
    return a - b;
}
#[inline]
unsafe extern "C" fn ADD32_ovflw(mut a: opus_val32, mut b: opus_val32) -> opus_val32 {
    return (a as opus_uint32).wrapping_add(b as opus_uint32) as opus_val32;
}
#[inline]
unsafe extern "C" fn SUB32_ovflw(mut a: opus_val32, mut b: opus_val32) -> opus_val32 {
    return (a as opus_uint32).wrapping_sub(b as opus_uint32) as opus_val32;
}
#[inline]
unsafe extern "C" fn NEG32_ovflw(mut a: opus_val32) -> opus_val32 {
    return (0 as opus_uint32).wrapping_sub(a as opus_uint32) as opus_val32;
}
#[inline]
unsafe extern "C" fn SHL32(mut a: opus_val32, mut b: ::core::ffi::c_int) -> opus_val32 {
    return ((a as opus_uint32) << b) as opus_val32;
}
#[inline]
unsafe extern "C" fn SHR32(mut a: opus_val32, mut b: ::core::ffi::c_int) -> opus_val32 {
    return a >> b;
}
#[inline]
unsafe extern "C" fn SHL32_ovflw(
    mut a: opus_val32,
    mut b: ::core::ffi::c_int,
) -> opus_val32 {
    return SHL32(a, b);
}
#[inline]
unsafe extern "C" fn PSHR32(mut a: opus_val32, mut b: ::core::ffi::c_int) -> opus_val32 {
    return SHR32(a + (EXTEND32(1 as opus_val32) << b >> 1 as ::core::ffi::c_int), b);
}
#[inline]
unsafe extern "C" fn PSHR32_ovflw(
    mut a: opus_val32,
    mut b: ::core::ffi::c_int,
) -> opus_val32 {
    return SHR32(
        ADD32_ovflw(a, EXTEND32(1 as opus_val32) << b >> 1 as ::core::ffi::c_int),
        b,
    );
}
#[inline]
unsafe extern "C" fn VSHR32(mut a: opus_val32, mut b: ::core::ffi::c_int) -> opus_val32 {
    return if b > 0 as ::core::ffi::c_int { SHR32(a, b) } else { SHL32(a, -b) };
}
#[inline]
unsafe extern "C" fn HALF32(mut a: opus_val32) -> opus_val32 {
    return a >> 1 as ::core::ffi::c_int;
}
#[inline]
unsafe extern "C" fn MULT16_16(mut a: opus_val16, mut b: opus_val16) -> opus_val32 {
    return a as opus_val32 * b as opus_val32;
}
#[inline]
unsafe extern "C" fn MAC16_16(
    mut a: opus_val32,
    mut b: opus_val16,
    mut c: opus_val16,
) -> opus_val32 {
    return a + MULT16_16(b, c);
}
#[inline]
unsafe extern "C" fn MULT16_16_Q14(mut a: opus_val16, mut b: opus_val16) -> opus_val32 {
    return MULT16_16(a, b) >> 14 as ::core::ffi::c_int;
}
#[inline]
unsafe extern "C" fn MULT16_16_Q15(mut a: opus_val16, mut b: opus_val16) -> opus_val32 {
    return MULT16_16(a, b) >> 15 as ::core::ffi::c_int;
}
#[inline]
unsafe extern "C" fn MULT16_16_P15(mut a: opus_val16, mut b: opus_val16) -> opus_val32 {
    return 16384 as ::core::ffi::c_int as opus_val32 + MULT16_16(a, b)
        >> 15 as ::core::ffi::c_int;
}
// 64-bit CPU
#[inline]
unsafe extern "C" fn MULT16_32_Q15(mut a: opus_val16, mut b: opus_val32) -> opus_val32 {
    return (a as opus_int64 * b as opus_int64 >> 15 as ::core::ffi::c_int) as opus_val32;
}
// 32-bit CPU
#[inline]
unsafe extern "C" fn MULT16_32_Q15(mut a: opus_val16, mut b: opus_val32) -> opus_val32 {
    return ((MULT16_16(a, (b >> 16 as ::core::ffi::c_int) as opus_val16) as opus_uint32)
        << 1 as ::core::ffi::c_int) as opus_int32
        + (a as opus_val32 * (b & 0xffff as opus_val32) as opus_uint16 as opus_val32
            >> 15 as ::core::ffi::c_int);
}
#[inline]
unsafe extern "C" fn MAC16_32_Q15(
    mut a: opus_val32,
    mut b: opus_val16,
    mut c: opus_val32,
) -> opus_val32 {
    return a
        + (MULT16_16(b, (c >> 15 as ::core::ffi::c_int) as opus_val16)
            + (MULT16_16(b, (c & 0x7fff as opus_val32) as opus_val16)
                >> 15 as ::core::ffi::c_int));
}
// 64-bit CPU
#[inline]
unsafe extern "C" fn MULT16_32_Q16(mut a: opus_val16, mut b: opus_val32) -> opus_val32 {
    return (a as opus_int64 * b as opus_int64 >> 16 as ::core::ffi::c_int) as opus_val32;
}
// 32-bit CPU
#[inline]
unsafe extern "C" fn MULT16_32_Q16(mut a: opus_val16, mut b: opus_val32) -> opus_val32 {
    return MULT16_16(a, (b >> 16 as ::core::ffi::c_int) as opus_val16)
        + (a as opus_val32 * (b & 0xffff as opus_val32) as opus_uint16 as opus_val32
            >> 16 as ::core::ffi::c_int);
}
// 16 bits, 64-bit CPU
#[inline]
unsafe extern "C" fn MULT16_32_P16(mut a: opus_val16, mut b: opus_val32) -> opus_val32 {
    return (a as opus_int64 * b as opus_int64
        + (EXTEND32(1 as opus_val32) << 16 as ::core::ffi::c_int
            >> 1 as ::core::ffi::c_int) as opus_int64 >> 16 as ::core::ffi::c_int)
        as opus_val32;
}
// 16 bits, 32-bit CPU
#[inline]
unsafe extern "C" fn MULT16_32_P16(mut a: opus_val16, mut b: opus_val32) -> opus_val32 {
    return MULT16_16(a, (b >> 16 as ::core::ffi::c_int) as opus_val16)
        + (a as opus_val32 * (b & 0xffff as opus_val32) as opus_uint16 as opus_val32
            + (EXTEND32(1 as opus_val32) << 16 as ::core::ffi::c_int
                >> 1 as ::core::ffi::c_int) >> 16 as ::core::ffi::c_int);
}
// 64-bit CPU
#[inline]
unsafe extern "C" fn MULT32_32_Q16(mut a: opus_val32, mut b: opus_val32) -> opus_val32 {
    return (a as opus_int64 * b as opus_int64 >> 16 as ::core::ffi::c_int) as opus_val32;
}
// 32-bit CPU
#[inline]
unsafe extern "C" fn MULT32_32_Q16(mut a: opus_val32, mut b: opus_val32) -> opus_val32 {
    return (((a & 0xffff as opus_val32) as opus_uint32)
        .wrapping_mul((b & 0xffff as opus_val32) as opus_uint32)
        >> 16 as ::core::ffi::c_int) as opus_val32
        + (a >> 16 as ::core::ffi::c_int) as opus_val16 as opus_val32
            * (b & 0xffff as opus_val32) as opus_uint16 as opus_val32
        + (b >> 16 as ::core::ffi::c_int) as opus_val16 as opus_val32
            * (a & 0xffff as opus_val32) as opus_uint16 as opus_val32
        + ((MULT16_16(
            (a >> 16 as ::core::ffi::c_int) as opus_val16,
            (b >> 16 as ::core::ffi::c_int) as opus_val16,
        ) as opus_uint32) << 16 as ::core::ffi::c_int) as opus_int32;
}
// 64-bit CPU
#[inline]
unsafe extern "C" fn MULT32_32_Q31(mut a: opus_val32, mut b: opus_val32) -> opus_val32 {
    return (a as opus_int64 * b as opus_int64 >> 31 as ::core::ffi::c_int) as opus_val32;
}
// 32-bit CPU
#[inline]
unsafe extern "C" fn MULT32_32_Q31(mut a: opus_val32, mut b: opus_val32) -> opus_val32 {
    return ((MULT16_16(
        (a >> 16 as ::core::ffi::c_int) as opus_val16,
        (b >> 16 as ::core::ffi::c_int) as opus_val16,
    ) as opus_uint32) << 1 as ::core::ffi::c_int) as opus_int32
        + ((a >> 16 as ::core::ffi::c_int) as opus_val16 as opus_val32
            * (b & 0xffff as opus_val32) as opus_uint16 as opus_val32
            >> 15 as ::core::ffi::c_int)
        + ((b >> 16 as ::core::ffi::c_int) as opus_val16 as opus_val32
            * (a & 0xffff as opus_val32) as opus_uint16 as opus_val32
            >> 15 as ::core::ffi::c_int);
}
#[inline]
unsafe extern "C" fn celt_ilog2(mut x: opus_int32) -> opus_int16 {
    return (EC_CLZ0 - (x as ::core::ffi::c_uint).leading_zeros() as i32
        - 1 as ::core::ffi::c_int) as opus_int16;
}
#[inline]
unsafe extern "C" fn celt_zlog2(mut x: opus_val32) -> opus_int16 {
    return (if x <= 0 as opus_val32 {
        0 as ::core::ffi::c_int
    } else {
        celt_ilog2(x as opus_int32) as ::core::ffi::c_int
    }) as opus_int16;
}
#[inline]
unsafe extern "C" fn celt_maxabs16(
    mut x: *const opus_val16,
    mut len: ::core::ffi::c_int,
) -> opus_val32 {
    let mut i: ::core::ffi::c_int = 0;
    let mut maxval: opus_val16 = 0 as opus_val16;
    let mut minval: opus_val16 = 0 as opus_val16;
    i = 0 as ::core::ffi::c_int;
    while i < len {
        maxval = (if maxval as ::core::ffi::c_int
            > *x.offset(i as isize) as ::core::ffi::c_int
        {
            maxval as ::core::ffi::c_int
        } else {
            *x.offset(i as isize) as ::core::ffi::c_int
        }) as opus_val16;
        minval = (if (minval as ::core::ffi::c_int)
            < *x.offset(i as isize) as ::core::ffi::c_int
        {
            minval as ::core::ffi::c_int
        } else {
            *x.offset(i as isize) as ::core::ffi::c_int
        }) as opus_val16;
        i += 1;
    }
    return if EXTEND32(maxval as opus_val32) > -EXTEND32(minval as opus_val32) {
        EXTEND32(maxval as opus_val32)
    } else {
        -EXTEND32(minval as opus_val32)
    };
}
#[inline]
unsafe extern "C" fn celt_maxabs32(
    mut x: *const opus_val32,
    mut len: ::core::ffi::c_int,
) -> opus_val32 {
    let mut i: ::core::ffi::c_int = 0;
    let mut maxval: opus_val32 = 0 as opus_val32;
    let mut minval: opus_val32 = 0 as opus_val32;
    i = 0 as ::core::ffi::c_int;
    while i < len {
        maxval = if maxval > *x.offset(i as isize) {
            maxval
        } else {
            *x.offset(i as isize)
        };
        minval = if minval < *x.offset(i as isize) {
            minval
        } else {
            *x.offset(i as isize)
        };
        i += 1;
    }
    return if maxval > -minval { maxval } else { -minval };
}
// 24 bits
#[inline]
unsafe extern "C" fn celt_maxabs_res(
    mut x: *const opus_res,
    mut len: ::core::ffi::c_int,
) -> opus_res {
    let mut i: ::core::ffi::c_int = 0;
    let mut maxval: opus_res = 0 as opus_res;
    let mut minval: opus_res = 0 as opus_res;
    i = 0 as ::core::ffi::c_int;
    while i < len {
        maxval = if maxval > *x.offset(i as isize) {
            maxval
        } else {
            *x.offset(i as isize)
        };
        minval = if minval < *x.offset(i as isize) {
            minval
        } else {
            *x.offset(i as isize)
        };
        i += 1;
    }
    -(2147483648 as ::core::ffi::c_long);
    return if maxval > -minval { maxval } else { -minval };
}
#[no_mangle]
pub unsafe extern "C" fn frac_div32_q29(
    mut a: opus_val32,
    mut b: opus_val32,
) -> opus_val32 {
    let mut rcp: opus_val16 = 0;
    let mut result: opus_val32 = 0;
    let mut rem: opus_val32 = 0;
    let mut shift: ::core::ffi::c_int = celt_ilog2(b as opus_int32) as ::core::ffi::c_int
        - 29 as ::core::ffi::c_int;
    a = VSHR32(a, shift);
    b = VSHR32(b, shift);
    rcp = EXTRACT16(
        PSHR32(
            celt_rcp(EXTRACT16(PSHR32(b, 16 as ::core::ffi::c_int)) as opus_val32),
            3 as ::core::ffi::c_int,
        ),
    );
    result = MULT16_32_Q15(rcp, a);
    rem = PSHR32(a, 2 as ::core::ffi::c_int) - MULT32_32_Q31(result, b);
    result = ADD32(result, SHL32(MULT16_32_Q15(rcp, rem), 2 as ::core::ffi::c_int));
    return result;
}
#[no_mangle]
pub unsafe extern "C" fn frac_div32(mut a: opus_val32, mut b: opus_val32) -> opus_val32 {
    let mut result: opus_val32 = frac_div32_q29(a, b);
    if result >= 536870912 as opus_val32 {
        return 2147483647 as opus_val32
    } else if result <= -(536870912 as opus_val32) {
        return -(2147483647 as opus_val32)
    } else {
        return SHL32(result, 2 as ::core::ffi::c_int)
    };
}
#[no_mangle]
pub unsafe extern "C" fn celt_rsqrt_norm(mut x: opus_val32) -> opus_val16 {
    let mut n: opus_val16 = 0;
    let mut r: opus_val16 = 0;
    let mut r2: opus_val16 = 0;
    let mut y: opus_val16 = 0;
    n = (x - 32768 as opus_val32) as opus_val16;
    r = ADD16(
        23557 as opus_val16,
        MULT16_16_Q15(
            n,
            ADD16(
                -(13490 as ::core::ffi::c_int) as opus_val16,
                MULT16_16_Q15(n, 6713 as opus_val16) as opus_val16,
            ),
        ) as opus_val16,
    );
    r2 = MULT16_16_Q15(r, r) as opus_val16;
    y = ((SUB16(ADD16(MULT16_16_Q15(r2, n) as opus_val16, r2), 16384 as opus_val16)
        as opus_uint16 as ::core::ffi::c_int) << 1 as ::core::ffi::c_int) as opus_int16
        as opus_val16;
    return ADD16(
        r,
        MULT16_16_Q15(
            r,
            MULT16_16_Q15(
                y,
                SUB16(
                    MULT16_16_Q15(y, 12288 as opus_val16) as opus_val16,
                    16384 as opus_val16,
                ) as opus_val16,
            ) as opus_val16,
        ) as opus_val16,
    );
}
#[no_mangle]
pub unsafe extern "C" fn celt_rsqrt_norm32(mut x: opus_val32) -> opus_val32 {
    let mut tmp: opus_int32 = 0;
    let mut r_q29: opus_int32 = SHL32(
        celt_rsqrt_norm(SHR32(x, 31 as ::core::ffi::c_int - 16 as ::core::ffi::c_int))
            as opus_val32,
        15 as ::core::ffi::c_int,
    ) as opus_int32;
    tmp = MULT32_32_Q31(r_q29 as opus_val32, r_q29 as opus_val32) as opus_int32;
    tmp = MULT32_32_Q31(1073741824 as opus_val32, tmp as opus_val32) as opus_int32;
    tmp = MULT32_32_Q31(x, tmp as opus_val32) as opus_int32;
    return SHL32(
        MULT32_32_Q31(
            r_q29 as opus_val32,
            SUB32(201326592 as opus_val32, tmp as opus_val32),
        ),
        4 as ::core::ffi::c_int,
    );
}
#[no_mangle]
pub unsafe extern "C" fn celt_sqrt(mut x: opus_val32) -> opus_val32 {
    let mut k: ::core::ffi::c_int = 0;
    let mut n: opus_val16 = 0;
    let mut rt: opus_val32 = 0;
    static mut C: [opus_val16; 6] = [
        23171 as ::core::ffi::c_int as opus_val16,
        11574 as ::core::ffi::c_int as opus_val16,
        -(2901 as ::core::ffi::c_int) as opus_val16,
        1592 as ::core::ffi::c_int as opus_val16,
        -(1002 as ::core::ffi::c_int) as opus_val16,
        336 as ::core::ffi::c_int as opus_val16,
    ];
    if x == 0 as opus_val32 {
        return 0 as opus_val32
    } else if x >= 1073741824 as opus_val32 {
        return 32767 as opus_val32
    }
    k = (celt_ilog2(x as opus_int32) as ::core::ffi::c_int >> 1 as ::core::ffi::c_int)
        - 7 as ::core::ffi::c_int;
    x = VSHR32(x, 2 as ::core::ffi::c_int * k);
    n = (x - 32768 as opus_val32) as opus_val16;
    rt = ADD32(
        C[0 as ::core::ffi::c_int as usize] as opus_val32,
        MULT16_16_Q15(
            n,
            ADD16(
                C[1 as ::core::ffi::c_int as usize],
                MULT16_16_Q15(
                    n,
                    ADD16(
                        C[2 as ::core::ffi::c_int as usize],
                        MULT16_16_Q15(
                            n,
                            ADD16(
                                C[3 as ::core::ffi::c_int as usize],
                                MULT16_16_Q15(
                                    n,
                                    ADD16(
                                        C[4 as ::core::ffi::c_int as usize],
                                        MULT16_16_Q15(n, C[5 as ::core::ffi::c_int as usize])
                                            as opus_val16,
                                    ),
                                ) as opus_val16,
                            ),
                        ) as opus_val16,
                    ),
                ) as opus_val16,
            ),
        ),
    );
    rt = VSHR32(rt, 7 as ::core::ffi::c_int - k);
    return rt;
}
#[no_mangle]
pub unsafe extern "C" fn celt_sqrt32(mut x: opus_val32) -> opus_val32 {
    let mut k: ::core::ffi::c_int = 0;
    let mut x_frac: opus_int32 = 0;
    if x == 0 as opus_val32 {
        return 0 as opus_val32
    } else if x >= 1073741824 as opus_val32 {
        return 2147483647 as opus_val32
    }
    k = celt_ilog2(x as opus_int32) as ::core::ffi::c_int >> 1 as ::core::ffi::c_int;
    x_frac = VSHR32(
        x,
        2 as ::core::ffi::c_int * (k - 14 as ::core::ffi::c_int)
            - 1 as ::core::ffi::c_int,
    ) as opus_int32;
    x_frac = MULT32_32_Q31(celt_rsqrt_norm32(x_frac as opus_val32), x_frac as opus_val32)
        as opus_int32;
    if k < 12 as ::core::ffi::c_int {
        return PSHR32(x_frac as opus_val32, 12 as ::core::ffi::c_int - k)
    } else {
        return SHL32(x_frac as opus_val32, k - 12 as ::core::ffi::c_int)
    };
}
#[inline]
unsafe extern "C" fn _celt_cos_pi_2(mut x: opus_val16) -> opus_val16 {
    let mut x2: opus_val16 = 0;
    x2 = MULT16_16_P15(x, x) as opus_val16;
    return ADD16(
        1 as opus_val16,
        (if (32766 as opus_val32)
            < ADD32(
                SUB16(32767 as opus_val16, x2),
                MULT16_16_P15(
                    x2,
                    ADD32(
                        -(7651 as opus_val32),
                        MULT16_16_P15(
                            x2,
                            ADD32(
                                8277 as opus_val32,
                                MULT16_16_P15(
                                    -(626 as ::core::ffi::c_int) as opus_val16,
                                    x2,
                                ),
                            ) as opus_val16,
                        ),
                    ) as opus_val16,
                ),
            )
        {
            32766 as opus_val32
        } else {
            ADD32(
                SUB16(32767 as opus_val16, x2),
                MULT16_16_P15(
                    x2,
                    ADD32(
                        -(7651 as opus_val32),
                        MULT16_16_P15(
                            x2,
                            ADD32(
                                8277 as opus_val32,
                                MULT16_16_P15(
                                    -(626 as ::core::ffi::c_int) as opus_val16,
                                    x2,
                                ),
                            ) as opus_val16,
                        ),
                    ) as opus_val16,
                ),
            )
        }) as opus_val16,
    );
}
#[no_mangle]
pub unsafe extern "C" fn celt_cos_norm(mut x: opus_val32) -> opus_val16 {
    x = x & 0x1ffff as opus_val32;
    if x > SHL32(EXTEND32(1 as opus_val32), 16 as ::core::ffi::c_int) {
        x = SUB32(SHL32(EXTEND32(1 as opus_val32), 17 as ::core::ffi::c_int), x);
    }
    if x & 0x7fff as opus_val32 != 0 {
        if x < SHL32(EXTEND32(1 as opus_val32), 15 as ::core::ffi::c_int) {
            return _celt_cos_pi_2(EXTRACT16(x))
        } else {
            return NEG16(
                _celt_cos_pi_2(EXTRACT16(65536 as opus_val32 - x)) as opus_val32,
            ) as opus_val16
        }
    } else if x & 0xffff as opus_val32 != 0 {
        return 0 as opus_val16
    } else if x & 0x1ffff as opus_val32 != 0 {
        return -(32767 as ::core::ffi::c_int) as opus_val16
    } else {
        return 32767 as opus_val16
    };
}
#[inline]
unsafe extern "C" fn celt_log2(mut x: opus_val32) -> opus_val16 {
    let mut i: ::core::ffi::c_int = 0;
    let mut n: opus_val16 = 0;
    let mut frac: opus_val16 = 0;
    static mut C: [opus_val16; 5] = [
        (-(6801 as ::core::ffi::c_int)
            + ((1 as ::core::ffi::c_int)
                << 13 as ::core::ffi::c_int - 10 as ::core::ffi::c_int)) as opus_val16,
        15746 as ::core::ffi::c_int as opus_val16,
        -(5217 as ::core::ffi::c_int) as opus_val16,
        2545 as ::core::ffi::c_int as opus_val16,
        -(1401 as ::core::ffi::c_int) as opus_val16,
    ];
    if x == 0 as opus_val32 {
        return -(32767 as ::core::ffi::c_int) as opus_val16;
    }
    i = celt_ilog2(x as opus_int32) as ::core::ffi::c_int;
    n = (VSHR32(x, i - 15 as ::core::ffi::c_int) - 32768 as opus_val32
        - 16384 as opus_val32) as opus_val16;
    frac = ADD16(
        C[0 as ::core::ffi::c_int as usize],
        MULT16_16_Q15(
            n,
            ADD16(
                C[1 as ::core::ffi::c_int as usize],
                MULT16_16_Q15(
                    n,
                    ADD16(
                        C[2 as ::core::ffi::c_int as usize],
                        MULT16_16_Q15(
                            n,
                            ADD16(
                                C[3 as ::core::ffi::c_int as usize],
                                MULT16_16_Q15(n, C[4 as ::core::ffi::c_int as usize])
                                    as opus_val16,
                            ),
                        ) as opus_val16,
                    ),
                ) as opus_val16,
            ),
        ) as opus_val16,
    );
    return (SHL32(i as opus_val32 - 13 as opus_val32, 10 as ::core::ffi::c_int)
        + SHR32(frac as opus_val32, 14 as ::core::ffi::c_int - 10 as ::core::ffi::c_int))
        as opus_val16;
}
#[inline]
unsafe extern "C" fn celt_exp2_frac(mut x: opus_val16) -> opus_val32 {
    let mut frac: opus_val16 = 0;
    frac = ((x as opus_uint16 as ::core::ffi::c_int) << 4 as ::core::ffi::c_int)
        as opus_int16 as opus_val16;
    return ADD16(
        D0 as opus_val16,
        MULT16_16_Q15(
            frac,
            ADD16(
                D1 as opus_val16,
                MULT16_16_Q15(
                    frac,
                    ADD16(
                        D2 as opus_val16,
                        MULT16_16_Q15(D3 as opus_val16, frac) as opus_val16,
                    ),
                ) as opus_val16,
            ),
        ) as opus_val16,
    ) as opus_val32;
}
#[inline]
unsafe extern "C" fn celt_exp2(mut x: opus_val16) -> opus_val32 {
    let mut integer: ::core::ffi::c_int = 0;
    let mut frac: opus_val16 = 0;
    integer = x as ::core::ffi::c_int >> 10 as ::core::ffi::c_int;
    if integer > 14 as ::core::ffi::c_int {
        return 0x7f000000 as opus_val32
    } else if integer < -(15 as ::core::ffi::c_int) {
        return 0 as opus_val32
    }
    frac = celt_exp2_frac(
        (x as ::core::ffi::c_int
            - ((integer as opus_uint16 as ::core::ffi::c_int)
                << 10 as ::core::ffi::c_int) as opus_int16 as ::core::ffi::c_int)
            as opus_val16,
    ) as opus_val16;
    return VSHR32(EXTEND32(frac as opus_val32), -integer - 2 as ::core::ffi::c_int);
}
#[no_mangle]
pub unsafe extern "C" fn celt_rcp_norm16(mut x: opus_val16) -> opus_val16 {
    let mut r: opus_val16 = 0;
    r = ADD16(
        30840 as opus_val16,
        MULT16_16_Q15(-(15420 as ::core::ffi::c_int) as opus_val16, x) as opus_val16,
    );
    r = SUB16(
        r,
        MULT16_16_Q15(
            r,
            ADD16(
                MULT16_16_Q15(r, x) as opus_val16,
                ADD16(r, -(32768 as ::core::ffi::c_int) as opus_val16),
            ),
        ) as opus_val16,
    ) as opus_val16;
    return SUB16(
        r,
        ADD16(
            1 as opus_val16,
            MULT16_16_Q15(
                r,
                ADD16(
                    MULT16_16_Q15(r, x) as opus_val16,
                    ADD16(r, -(32768 as ::core::ffi::c_int) as opus_val16),
                ),
            ) as opus_val16,
        ),
    ) as opus_val16;
}
#[no_mangle]
pub unsafe extern "C" fn celt_rcp_norm32(mut x: opus_val32) -> opus_val32 {
    let mut r_q30: opus_val32 = 0;
    r_q30 = SHL32(
        EXTEND32(
            celt_rcp_norm16(
                (SHR32(x, 15 as ::core::ffi::c_int) - 32768 as opus_val32) as opus_val16,
            ) as opus_val32,
        ),
        16 as ::core::ffi::c_int,
    );
    return SUB32(
        r_q30,
        ADD32(
            SHL32(
                MULT32_32_Q31(
                    ADD32(MULT32_32_Q31(r_q30, x), -(1073741824 as opus_val32)),
                    r_q30,
                ),
                1 as ::core::ffi::c_int,
            ),
            1 as opus_val32,
        ),
    );
}
#[no_mangle]
pub unsafe extern "C" fn celt_rcp(mut x: opus_val32) -> opus_val32 {
    let mut i: ::core::ffi::c_int = 0;
    let mut r: opus_val16 = 0;
    i = celt_ilog2(x as opus_int32) as ::core::ffi::c_int;
    r = celt_rcp_norm16(
        (VSHR32(x, i - 15 as ::core::ffi::c_int) - 32768 as opus_val32) as opus_val16,
    );
    return VSHR32(EXTEND32(r as opus_val32), i - 16 as ::core::ffi::c_int);
}
#[inline]
unsafe extern "C" fn celt_atan_norm(mut x: opus_val32) -> opus_val32 {
    static mut ATAN_2_OVER_PI: opus_int32 = 1367130551 as opus_int32;
    static mut ATAN_COEFF_A03: opus_int32 = -(715791936 as opus_int32);
    static mut ATAN_COEFF_A05: opus_int32 = 857391616 as opus_int32;
    static mut ATAN_COEFF_A07: opus_int32 = -(1200579328 as opus_int32);
    static mut ATAN_COEFF_A09: opus_int32 = 1682636672 as opus_int32;
    static mut ATAN_COEFF_A11: opus_int32 = -(1985085440 as opus_int32);
    static mut ATAN_COEFF_A13: opus_int32 = 1583306112 as opus_int32;
    static mut ATAN_COEFF_A15: opus_int32 = -(598602432 as opus_int32);
    let mut x_sq_q30: opus_int32 = 0;
    let mut x_q31: opus_int32 = 0;
    let mut tmp: opus_int32 = 0;
    (x <= 1073741824 as opus_val32 && x >= -(1073741824 as opus_val32))
        as ::core::ffi::c_int;
    if x == 1073741824 as opus_val32 {
        return 536870912 as opus_val32;
    }
    if x == -(1073741824 as opus_val32) {
        return -(536870912 as opus_val32);
    }
    x_q31 = SHL32(x, 1 as ::core::ffi::c_int) as opus_int32;
    x_sq_q30 = MULT32_32_Q31(x_q31 as opus_val32, x) as opus_int32;
    tmp = MULT32_32_Q31(x_sq_q30 as opus_val32, ATAN_COEFF_A15 as opus_val32)
        as opus_int32;
    tmp = MULT32_32_Q31(
        x_sq_q30 as opus_val32,
        ADD32(ATAN_COEFF_A13 as opus_val32, tmp as opus_val32),
    ) as opus_int32;
    tmp = MULT32_32_Q31(
        x_sq_q30 as opus_val32,
        ADD32(ATAN_COEFF_A11 as opus_val32, tmp as opus_val32),
    ) as opus_int32;
    tmp = MULT32_32_Q31(
        x_sq_q30 as opus_val32,
        ADD32(ATAN_COEFF_A09 as opus_val32, tmp as opus_val32),
    ) as opus_int32;
    tmp = MULT32_32_Q31(
        x_sq_q30 as opus_val32,
        ADD32(ATAN_COEFF_A07 as opus_val32, tmp as opus_val32),
    ) as opus_int32;
    tmp = MULT32_32_Q31(
        x_sq_q30 as opus_val32,
        ADD32(ATAN_COEFF_A05 as opus_val32, tmp as opus_val32),
    ) as opus_int32;
    tmp = MULT32_32_Q31(
        x_sq_q30 as opus_val32,
        ADD32(ATAN_COEFF_A03 as opus_val32, tmp as opus_val32),
    ) as opus_int32;
    tmp = ADD32(x, MULT32_32_Q31(x_q31 as opus_val32, tmp as opus_val32)) as opus_int32;
    return MULT32_32_Q31(ATAN_2_OVER_PI as opus_val32, tmp as opus_val32);
}
#[inline]
unsafe extern "C" fn celt_atan2p_norm(
    mut y: opus_val32,
    mut x: opus_val32,
) -> opus_val32 {
    (x >= 0 as opus_val32 && y >= 0 as opus_val32) as ::core::ffi::c_int;
    if y == 0 as opus_val32 && x == 0 as opus_val32 {
        return 0 as opus_val32
    } else if y < x {
        return celt_atan_norm(SHR32(frac_div32(y, x), 1 as ::core::ffi::c_int))
    } else {
        return 1073741824 as opus_val32
            - celt_atan_norm(SHR32(frac_div32(x, y), 1 as ::core::ffi::c_int))
    };
}
