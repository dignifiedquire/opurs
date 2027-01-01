pub type opus_val16 = opus_int16;
pub type opus_val32 = opus_int32;
pub type size_t = usize;
pub type opus_int64 = int64_t;
pub type celt_coef = opus_val16;
pub type opus_int32 = int32_t;
pub type opus_int16 = int16_t;
pub type int64_t = __int64_t;
pub type int32_t = __int32_t;
pub type int16_t = __int16_t;
pub type __int64_t = i64;
pub type __int32_t = i32;
pub type __int16_t = i16;
pub const SIG_SHIFT: ::core::ffi::c_int = 12 as ::core::ffi::c_int;
pub const EC_CLZ0: ::core::ffi::c_int = ::core::mem::size_of::<::core::ffi::c_uint>()
    as ::core::ffi::c_int * CHAR_BIT;
pub const CHAR_BIT: ::core::ffi::c_int = __CHAR_BIT__;
pub const __CHAR_BIT__: ::core::ffi::c_int = 8 as ::core::ffi::c_int;
// 64-bit CPU
#[no_mangle]
pub unsafe extern "C" fn _celt_lpc(
    mut _lpc: *mut opus_val16,
    mut ac: *const opus_val32,
    mut p: ::core::ffi::c_int,
    mut min_error: opus_val32,
) {
    let mut i: ::core::ffi::c_int = 0;
    let mut j: ::core::ffi::c_int = 0;
    let mut r: opus_val32 = 0;
    let mut error: opus_val32 = *ac.offset(0 as ::core::ffi::c_int as isize);
    let mut lpc: [opus_val32; 24] = [0; 24];
    memset(
        &raw mut lpc as *mut opus_val32 as *mut ::core::ffi::c_void,
        0 as ::core::ffi::c_int,
        (p as size_t).wrapping_mul(::core::mem::size_of::<opus_val32>() as size_t),
    );
    if *ac.offset(0 as ::core::ffi::c_int as isize) != 0 as opus_val32 {
        let mut error_thresh: opus_val32 = MULT32_32_Q31(
            min_error,
            *ac.offset(0 as ::core::ffi::c_int as isize),
        );
        i = 0 as ::core::ffi::c_int;
        while i < p {
            let mut rr: opus_val32 = 0 as opus_val32;
            let mut acc: opus_int64 = 0 as opus_int64;
            j = 0 as ::core::ffi::c_int;
            while j < i {
                acc
                    += lpc[j as usize] as opus_int64
                        * *ac.offset((i - j) as isize) as opus_int64;
                j += 1;
            }
            rr = (acc >> 31 as ::core::ffi::c_int) as opus_val32;
            rr
                += SHR32(
                    *ac.offset((i + 1 as ::core::ffi::c_int) as isize),
                    6 as ::core::ffi::c_int,
                );
            r = -frac_div32(SHL32(rr, 6 as ::core::ffi::c_int), error);
            lpc[i as usize] = SHR32(r, 6 as ::core::ffi::c_int);
            j = 0 as ::core::ffi::c_int;
            while j < i + 1 as ::core::ffi::c_int >> 1 as ::core::ffi::c_int {
                let mut tmp1: opus_val32 = 0;
                let mut tmp2: opus_val32 = 0;
                tmp1 = lpc[j as usize];
                tmp2 = lpc[(i - 1 as ::core::ffi::c_int - j) as usize];
                lpc[j as usize] = tmp1 + MULT32_32_Q31(r, tmp2);
                lpc[(i - 1 as ::core::ffi::c_int - j) as usize] = tmp2
                    + MULT32_32_Q31(r, tmp1);
                j += 1;
            }
            error = error - MULT32_32_Q31(MULT32_32_Q31(r, r), error);
            if error <= error_thresh {
                break;
            }
            i += 1;
        }
    }
    let mut iter: ::core::ffi::c_int = 0;
    let mut idx: ::core::ffi::c_int = 0 as ::core::ffi::c_int;
    let mut maxabs: opus_val32 = 0;
    let mut absval: opus_val32 = 0;
    let mut chirp_Q16: opus_val32 = 0;
    let mut chirp_minus_one_Q16: opus_val32 = 0;
    iter = 0 as ::core::ffi::c_int;
    while iter < 10 as ::core::ffi::c_int {
        maxabs = 0 as ::core::ffi::c_int as opus_val32;
        i = 0 as ::core::ffi::c_int;
        while i < p {
            absval = if lpc[i as usize] < 0 as opus_val32 {
                -lpc[i as usize]
            } else {
                lpc[i as usize]
            };
            if absval > maxabs {
                maxabs = absval;
                idx = i;
            }
            i += 1;
        }
        maxabs = PSHR32(maxabs, 13 as ::core::ffi::c_int);
        if !(maxabs > 32767 as opus_val32) {
            break;
        }
        maxabs = if maxabs < 163838 as opus_val32 {
            maxabs
        } else {
            163838 as opus_val32
        };
        chirp_Q16 = (0.5f64
            + 0.999f64
                * ((1 as ::core::ffi::c_int as opus_int64) << 16 as ::core::ffi::c_int)
                    as ::core::ffi::c_double) as opus_val32
            - SHL32(maxabs - 32767 as opus_val32, 14 as ::core::ffi::c_int)
                / SHR32(
                    maxabs * (idx + 1 as ::core::ffi::c_int) as opus_val32,
                    2 as ::core::ffi::c_int,
                );
        chirp_minus_one_Q16 = chirp_Q16 - 65536 as opus_val32;
        i = 0 as ::core::ffi::c_int;
        while i < p - 1 as ::core::ffi::c_int {
            lpc[i as usize] = MULT32_32_Q16(chirp_Q16, lpc[i as usize]);
            chirp_Q16
                += PSHR32(chirp_Q16 * chirp_minus_one_Q16, 16 as ::core::ffi::c_int);
            i += 1;
        }
        lpc[(p - 1 as ::core::ffi::c_int) as usize] = MULT32_32_Q16(
            chirp_Q16,
            lpc[(p - 1 as ::core::ffi::c_int) as usize],
        );
        iter += 1;
    }
    if iter == 10 as ::core::ffi::c_int {
        memset(
            _lpc as *mut ::core::ffi::c_void,
            0 as ::core::ffi::c_int,
            (p as size_t).wrapping_mul(::core::mem::size_of::<opus_val16>() as size_t),
        );
    } else {
        i = 0 as ::core::ffi::c_int;
        while i < p {
            *_lpc.offset(i as isize) = EXTRACT16(
                PSHR32(lpc[i as usize], 13 as ::core::ffi::c_int),
            );
            i += 1;
        }
    };
}
// 32-bit CPU
#[no_mangle]
pub unsafe extern "C" fn _celt_lpc(
    mut _lpc: *mut opus_val16,
    mut ac: *const opus_val32,
    mut p: ::core::ffi::c_int,
    mut min_error: opus_val32,
) {
    let mut i: ::core::ffi::c_int = 0;
    let mut j: ::core::ffi::c_int = 0;
    let mut r: opus_val32 = 0;
    let mut error: opus_val32 = *ac.offset(0 as ::core::ffi::c_int as isize);
    let mut lpc: [opus_val32; 24] = [0; 24];
    memset(
        &raw mut lpc as *mut opus_val32 as *mut ::core::ffi::c_void,
        0 as ::core::ffi::c_int,
        (p as size_t).wrapping_mul(::core::mem::size_of::<opus_val32>() as size_t),
    );
    if *ac.offset(0 as ::core::ffi::c_int as isize) != 0 as opus_val32 {
        let mut error_thresh: opus_val32 = MULT32_32_Q31(
            min_error,
            *ac.offset(0 as ::core::ffi::c_int as isize),
        );
        i = 0 as ::core::ffi::c_int;
        while i < p {
            let mut rr: opus_val32 = 0 as opus_val32;
            j = 0 as ::core::ffi::c_int;
            while j < i {
                rr += MULT32_32_Q31(lpc[j as usize], *ac.offset((i - j) as isize));
                j += 1;
            }
            rr
                += SHR32(
                    *ac.offset((i + 1 as ::core::ffi::c_int) as isize),
                    6 as ::core::ffi::c_int,
                );
            r = -frac_div32(SHL32(rr, 6 as ::core::ffi::c_int), error);
            lpc[i as usize] = SHR32(r, 6 as ::core::ffi::c_int);
            j = 0 as ::core::ffi::c_int;
            while j < i + 1 as ::core::ffi::c_int >> 1 as ::core::ffi::c_int {
                let mut tmp1: opus_val32 = 0;
                let mut tmp2: opus_val32 = 0;
                tmp1 = lpc[j as usize];
                tmp2 = lpc[(i - 1 as ::core::ffi::c_int - j) as usize];
                lpc[j as usize] = tmp1 + MULT32_32_Q31(r, tmp2);
                lpc[(i - 1 as ::core::ffi::c_int - j) as usize] = tmp2
                    + MULT32_32_Q31(r, tmp1);
                j += 1;
            }
            error = error - MULT32_32_Q31(MULT32_32_Q31(r, r), error);
            if error <= error_thresh {
                break;
            }
            i += 1;
        }
    }
    let mut iter: ::core::ffi::c_int = 0;
    let mut idx: ::core::ffi::c_int = 0 as ::core::ffi::c_int;
    let mut maxabs: opus_val32 = 0;
    let mut absval: opus_val32 = 0;
    let mut chirp_Q16: opus_val32 = 0;
    let mut chirp_minus_one_Q16: opus_val32 = 0;
    iter = 0 as ::core::ffi::c_int;
    while iter < 10 as ::core::ffi::c_int {
        maxabs = 0 as ::core::ffi::c_int as opus_val32;
        i = 0 as ::core::ffi::c_int;
        while i < p {
            absval = if lpc[i as usize] < 0 as opus_val32 {
                -lpc[i as usize]
            } else {
                lpc[i as usize]
            };
            if absval > maxabs {
                maxabs = absval;
                idx = i;
            }
            i += 1;
        }
        maxabs = PSHR32(maxabs, 13 as ::core::ffi::c_int);
        if !(maxabs > 32767 as opus_val32) {
            break;
        }
        maxabs = if maxabs < 163838 as opus_val32 {
            maxabs
        } else {
            163838 as opus_val32
        };
        chirp_Q16 = (0.5f64
            + 0.999f64
                * ((1 as ::core::ffi::c_int as opus_int64) << 16 as ::core::ffi::c_int)
                    as ::core::ffi::c_double) as opus_val32
            - SHL32(maxabs - 32767 as opus_val32, 14 as ::core::ffi::c_int)
                / SHR32(
                    maxabs * (idx + 1 as ::core::ffi::c_int) as opus_val32,
                    2 as ::core::ffi::c_int,
                );
        chirp_minus_one_Q16 = chirp_Q16 - 65536 as opus_val32;
        i = 0 as ::core::ffi::c_int;
        while i < p - 1 as ::core::ffi::c_int {
            lpc[i as usize] = MULT32_32_Q16(chirp_Q16, lpc[i as usize]);
            chirp_Q16
                += PSHR32(chirp_Q16 * chirp_minus_one_Q16, 16 as ::core::ffi::c_int);
            i += 1;
        }
        lpc[(p - 1 as ::core::ffi::c_int) as usize] = MULT32_32_Q16(
            chirp_Q16,
            lpc[(p - 1 as ::core::ffi::c_int) as usize],
        );
        iter += 1;
    }
    if iter == 10 as ::core::ffi::c_int {
        memset(
            _lpc as *mut ::core::ffi::c_void,
            0 as ::core::ffi::c_int,
            (p as size_t).wrapping_mul(::core::mem::size_of::<opus_val16>() as size_t),
        );
    } else {
        i = 0 as ::core::ffi::c_int;
        while i < p {
            *_lpc.offset(i as isize) = EXTRACT16(
                PSHR32(lpc[i as usize], 13 as ::core::ffi::c_int),
            );
            i += 1;
        }
    };
}
#[no_mangle]
pub unsafe extern "C" fn celt_fir_c(
    mut x: *const opus_val16,
    mut num: *const opus_val16,
    mut y: *mut opus_val16,
    mut N: ::core::ffi::c_int,
    mut ord: ::core::ffi::c_int,
    mut arch: ::core::ffi::c_int,
) {
    let mut i: ::core::ffi::c_int = 0;
    let mut j: ::core::ffi::c_int = 0;
    let vla = ord as usize;
    let mut rnum: Vec<opus_val16> = ::std::vec::from_elem(0, vla);
    i = 0 as ::core::ffi::c_int;
    while i < ord {
        *rnum.as_mut_ptr().offset(i as isize) = *num
            .offset((ord - i - 1 as ::core::ffi::c_int) as isize);
        i += 1;
    }
    i = 0 as ::core::ffi::c_int;
    while i < N - 3 as ::core::ffi::c_int {
        let mut sum: [opus_val32; 4] = [0; 4];
        sum[0 as ::core::ffi::c_int as usize] = SHL32(
            EXTEND32(*x.offset(i as isize) as opus_val32),
            SIG_SHIFT,
        );
        sum[1 as ::core::ffi::c_int as usize] = SHL32(
            EXTEND32(*x.offset((i + 1 as ::core::ffi::c_int) as isize) as opus_val32),
            SIG_SHIFT,
        );
        sum[2 as ::core::ffi::c_int as usize] = SHL32(
            EXTEND32(*x.offset((i + 2 as ::core::ffi::c_int) as isize) as opus_val32),
            SIG_SHIFT,
        );
        sum[3 as ::core::ffi::c_int as usize] = SHL32(
            EXTEND32(*x.offset((i + 3 as ::core::ffi::c_int) as isize) as opus_val32),
            SIG_SHIFT,
        );
        xcorr_kernel_c(
            rnum.as_mut_ptr(),
            x.offset(i as isize).offset(-(ord as isize)),
            &raw mut sum as *mut opus_val32,
            ord,
        );
        *y.offset(i as isize) = EXTRACT16(
            if PSHR32(sum[0 as ::core::ffi::c_int as usize], 12 as ::core::ffi::c_int)
                > 32767 as opus_val32
            {
                32767 as opus_val32
            } else if PSHR32(
                sum[0 as ::core::ffi::c_int as usize],
                12 as ::core::ffi::c_int,
            ) < -(32767 as opus_val32)
            {
                -(32767 as opus_val32)
            } else {
                PSHR32(sum[0 as ::core::ffi::c_int as usize], 12 as ::core::ffi::c_int)
            },
        );
        *y.offset((i + 1 as ::core::ffi::c_int) as isize) = EXTRACT16(
            if PSHR32(sum[1 as ::core::ffi::c_int as usize], 12 as ::core::ffi::c_int)
                > 32767 as opus_val32
            {
                32767 as opus_val32
            } else if PSHR32(
                sum[1 as ::core::ffi::c_int as usize],
                12 as ::core::ffi::c_int,
            ) < -(32767 as opus_val32)
            {
                -(32767 as opus_val32)
            } else {
                PSHR32(sum[1 as ::core::ffi::c_int as usize], 12 as ::core::ffi::c_int)
            },
        );
        *y.offset((i + 2 as ::core::ffi::c_int) as isize) = EXTRACT16(
            if PSHR32(sum[2 as ::core::ffi::c_int as usize], 12 as ::core::ffi::c_int)
                > 32767 as opus_val32
            {
                32767 as opus_val32
            } else if PSHR32(
                sum[2 as ::core::ffi::c_int as usize],
                12 as ::core::ffi::c_int,
            ) < -(32767 as opus_val32)
            {
                -(32767 as opus_val32)
            } else {
                PSHR32(sum[2 as ::core::ffi::c_int as usize], 12 as ::core::ffi::c_int)
            },
        );
        *y.offset((i + 3 as ::core::ffi::c_int) as isize) = EXTRACT16(
            if PSHR32(sum[3 as ::core::ffi::c_int as usize], 12 as ::core::ffi::c_int)
                > 32767 as opus_val32
            {
                32767 as opus_val32
            } else if PSHR32(
                sum[3 as ::core::ffi::c_int as usize],
                12 as ::core::ffi::c_int,
            ) < -(32767 as opus_val32)
            {
                -(32767 as opus_val32)
            } else {
                PSHR32(sum[3 as ::core::ffi::c_int as usize], 12 as ::core::ffi::c_int)
            },
        );
        i += 4 as ::core::ffi::c_int;
    }
    while i < N {
        let mut sum_0: opus_val32 = SHL32(
            EXTEND32(*x.offset(i as isize) as opus_val32),
            SIG_SHIFT,
        );
        j = 0 as ::core::ffi::c_int;
        while j < ord {
            sum_0 = MAC16_16(
                sum_0,
                *rnum.as_mut_ptr().offset(j as isize),
                *x.offset((i + j - ord) as isize),
            );
            j += 1;
        }
        *y.offset(i as isize) = EXTRACT16(
            if PSHR32(sum_0, 12 as ::core::ffi::c_int) > 32767 as opus_val32 {
                32767 as opus_val32
            } else if PSHR32(sum_0, 12 as ::core::ffi::c_int) < -(32767 as opus_val32) {
                -(32767 as opus_val32)
            } else {
                PSHR32(sum_0, 12 as ::core::ffi::c_int)
            },
        );
        i += 1;
    }
}
#[no_mangle]
pub unsafe extern "C" fn celt_iir(
    mut _x: *const opus_val32,
    mut den: *const opus_val16,
    mut _y: *mut opus_val32,
    mut N: ::core::ffi::c_int,
    mut ord: ::core::ffi::c_int,
    mut mem: *mut opus_val16,
    mut arch: ::core::ffi::c_int,
) {
    let mut i: ::core::ffi::c_int = 0;
    let mut j: ::core::ffi::c_int = 0;
    let vla = ord as usize;
    let mut rden: Vec<opus_val16> = ::std::vec::from_elem(0, vla);
    let vla_0 = (N + ord) as usize;
    let mut y: Vec<opus_val16> = ::std::vec::from_elem(0, vla_0);
    i = 0 as ::core::ffi::c_int;
    while i < ord {
        *rden.as_mut_ptr().offset(i as isize) = *den
            .offset((ord - i - 1 as ::core::ffi::c_int) as isize);
        i += 1;
    }
    i = 0 as ::core::ffi::c_int;
    while i < ord {
        *y.as_mut_ptr().offset(i as isize) = -(*mem
            .offset((ord - i - 1 as ::core::ffi::c_int) as isize) as ::core::ffi::c_int)
            as opus_val16;
        i += 1;
    }
    while i < N + ord {
        *y.as_mut_ptr().offset(i as isize) = 0 as opus_val16;
        i += 1;
    }
    i = 0 as ::core::ffi::c_int;
    while i < N - 3 as ::core::ffi::c_int {
        let mut sum: [opus_val32; 4] = [0; 4];
        sum[0 as ::core::ffi::c_int as usize] = *_x.offset(i as isize);
        sum[1 as ::core::ffi::c_int as usize] = *_x
            .offset((i + 1 as ::core::ffi::c_int) as isize);
        sum[2 as ::core::ffi::c_int as usize] = *_x
            .offset((i + 2 as ::core::ffi::c_int) as isize);
        sum[3 as ::core::ffi::c_int as usize] = *_x
            .offset((i + 3 as ::core::ffi::c_int) as isize);
        xcorr_kernel_c(
            rden.as_mut_ptr(),
            y.as_mut_ptr().offset(i as isize),
            &raw mut sum as *mut opus_val32,
            ord,
        );
        *y.as_mut_ptr().offset((i + ord) as isize) = -(EXTRACT16(
            if PSHR32(sum[0 as ::core::ffi::c_int as usize], 12 as ::core::ffi::c_int)
                > 32767 as opus_val32
            {
                32767 as opus_val32
            } else if PSHR32(
                sum[0 as ::core::ffi::c_int as usize],
                12 as ::core::ffi::c_int,
            ) < -(32767 as opus_val32)
            {
                -(32767 as opus_val32)
            } else {
                PSHR32(sum[0 as ::core::ffi::c_int as usize], 12 as ::core::ffi::c_int)
            },
        ) as ::core::ffi::c_int) as opus_val16;
        *_y.offset(i as isize) = sum[0 as ::core::ffi::c_int as usize];
        sum[1 as ::core::ffi::c_int as usize] = MAC16_16(
            sum[1 as ::core::ffi::c_int as usize],
            *y.as_mut_ptr().offset((i + ord) as isize),
            *den.offset(0 as ::core::ffi::c_int as isize),
        );
        *y.as_mut_ptr().offset((i + ord + 1 as ::core::ffi::c_int) as isize) = -(EXTRACT16(
            if PSHR32(sum[1 as ::core::ffi::c_int as usize], 12 as ::core::ffi::c_int)
                > 32767 as opus_val32
            {
                32767 as opus_val32
            } else if PSHR32(
                sum[1 as ::core::ffi::c_int as usize],
                12 as ::core::ffi::c_int,
            ) < -(32767 as opus_val32)
            {
                -(32767 as opus_val32)
            } else {
                PSHR32(sum[1 as ::core::ffi::c_int as usize], 12 as ::core::ffi::c_int)
            },
        ) as ::core::ffi::c_int) as opus_val16;
        *_y.offset((i + 1 as ::core::ffi::c_int) as isize) = sum[1 as ::core::ffi::c_int
            as usize];
        sum[2 as ::core::ffi::c_int as usize] = MAC16_16(
            sum[2 as ::core::ffi::c_int as usize],
            *y.as_mut_ptr().offset((i + ord + 1 as ::core::ffi::c_int) as isize),
            *den.offset(0 as ::core::ffi::c_int as isize),
        );
        sum[2 as ::core::ffi::c_int as usize] = MAC16_16(
            sum[2 as ::core::ffi::c_int as usize],
            *y.as_mut_ptr().offset((i + ord) as isize),
            *den.offset(1 as ::core::ffi::c_int as isize),
        );
        *y.as_mut_ptr().offset((i + ord + 2 as ::core::ffi::c_int) as isize) = -(EXTRACT16(
            if PSHR32(sum[2 as ::core::ffi::c_int as usize], 12 as ::core::ffi::c_int)
                > 32767 as opus_val32
            {
                32767 as opus_val32
            } else if PSHR32(
                sum[2 as ::core::ffi::c_int as usize],
                12 as ::core::ffi::c_int,
            ) < -(32767 as opus_val32)
            {
                -(32767 as opus_val32)
            } else {
                PSHR32(sum[2 as ::core::ffi::c_int as usize], 12 as ::core::ffi::c_int)
            },
        ) as ::core::ffi::c_int) as opus_val16;
        *_y.offset((i + 2 as ::core::ffi::c_int) as isize) = sum[2 as ::core::ffi::c_int
            as usize];
        sum[3 as ::core::ffi::c_int as usize] = MAC16_16(
            sum[3 as ::core::ffi::c_int as usize],
            *y.as_mut_ptr().offset((i + ord + 2 as ::core::ffi::c_int) as isize),
            *den.offset(0 as ::core::ffi::c_int as isize),
        );
        sum[3 as ::core::ffi::c_int as usize] = MAC16_16(
            sum[3 as ::core::ffi::c_int as usize],
            *y.as_mut_ptr().offset((i + ord + 1 as ::core::ffi::c_int) as isize),
            *den.offset(1 as ::core::ffi::c_int as isize),
        );
        sum[3 as ::core::ffi::c_int as usize] = MAC16_16(
            sum[3 as ::core::ffi::c_int as usize],
            *y.as_mut_ptr().offset((i + ord) as isize),
            *den.offset(2 as ::core::ffi::c_int as isize),
        );
        *y.as_mut_ptr().offset((i + ord + 3 as ::core::ffi::c_int) as isize) = -(EXTRACT16(
            if PSHR32(sum[3 as ::core::ffi::c_int as usize], 12 as ::core::ffi::c_int)
                > 32767 as opus_val32
            {
                32767 as opus_val32
            } else if PSHR32(
                sum[3 as ::core::ffi::c_int as usize],
                12 as ::core::ffi::c_int,
            ) < -(32767 as opus_val32)
            {
                -(32767 as opus_val32)
            } else {
                PSHR32(sum[3 as ::core::ffi::c_int as usize], 12 as ::core::ffi::c_int)
            },
        ) as ::core::ffi::c_int) as opus_val16;
        *_y.offset((i + 3 as ::core::ffi::c_int) as isize) = sum[3 as ::core::ffi::c_int
            as usize];
        i += 4 as ::core::ffi::c_int;
    }
    while i < N {
        let mut sum_0: opus_val32 = *_x.offset(i as isize);
        j = 0 as ::core::ffi::c_int;
        while j < ord {
            sum_0
                -= MULT16_16(
                    *rden.as_mut_ptr().offset(j as isize),
                    *y.as_mut_ptr().offset((i + j) as isize),
                );
            j += 1;
        }
        *y.as_mut_ptr().offset((i + ord) as isize) = EXTRACT16(
            if PSHR32(sum_0, 12 as ::core::ffi::c_int) > 32767 as opus_val32 {
                32767 as opus_val32
            } else if PSHR32(sum_0, 12 as ::core::ffi::c_int) < -(32767 as opus_val32) {
                -(32767 as opus_val32)
            } else {
                PSHR32(sum_0, 12 as ::core::ffi::c_int)
            },
        );
        *_y.offset(i as isize) = sum_0;
        i += 1;
    }
    i = 0 as ::core::ffi::c_int;
    while i < ord {
        *mem.offset(i as isize) = *_y.offset((N - i - 1 as ::core::ffi::c_int) as isize)
            as opus_val16;
        i += 1;
    }
}
#[no_mangle]
pub unsafe extern "C" fn _celt_autocorr(
    mut x: *const opus_val16,
    mut ac: *mut opus_val32,
    mut window: *const celt_coef,
    mut overlap: ::core::ffi::c_int,
    mut lag: ::core::ffi::c_int,
    mut n: ::core::ffi::c_int,
    mut arch: ::core::ffi::c_int,
) -> ::core::ffi::c_int {
    let mut d: opus_val32 = 0;
    let mut i: ::core::ffi::c_int = 0;
    let mut k: ::core::ffi::c_int = 0;
    let mut fastN: ::core::ffi::c_int = n - lag;
    let mut shift: ::core::ffi::c_int = 0;
    let mut xptr: *const opus_val16 = ::core::ptr::null::<opus_val16>();
    let vla = n as usize;
    let mut xx: Vec<opus_val16> = ::std::vec::from_elem(0, vla);
    if overlap == 0 as ::core::ffi::c_int {
        xptr = x;
    } else {
        i = 0 as ::core::ffi::c_int;
        while i < n {
            *xx.as_mut_ptr().offset(i as isize) = *x.offset(i as isize);
            i += 1;
        }
        i = 0 as ::core::ffi::c_int;
        while i < overlap {
            let mut w: opus_val16 = *window.offset(i as isize) as opus_val16;
            *xx.as_mut_ptr().offset(i as isize) = MULT16_16_Q15(*x.offset(i as isize), w)
                as opus_val16;
            *xx.as_mut_ptr().offset((n - i - 1 as ::core::ffi::c_int) as isize) = MULT16_16_Q15(
                *x.offset((n - i - 1 as ::core::ffi::c_int) as isize),
                w,
            ) as opus_val16;
            i += 1;
        }
        xptr = xx.as_mut_ptr();
    }
    shift = 0 as ::core::ffi::c_int;
    let mut ac0: opus_val32 = 0;
    let mut ac0_shift: ::core::ffi::c_int = celt_ilog2(
        n as opus_int32 + (n as opus_int32 >> 4 as ::core::ffi::c_int),
    ) as ::core::ffi::c_int;
    ac0 = (1 as ::core::ffi::c_int + (n << 7 as ::core::ffi::c_int)) as opus_val32;
    if n & 1 as ::core::ffi::c_int != 0 {
        ac0
            += SHR32(
                MULT16_16(
                    *xptr.offset(0 as ::core::ffi::c_int as isize),
                    *xptr.offset(0 as ::core::ffi::c_int as isize),
                ),
                ac0_shift,
            );
    }
    i = n & 1 as ::core::ffi::c_int;
    while i < n {
        ac0
            += SHR32(
                MULT16_16(*xptr.offset(i as isize), *xptr.offset(i as isize)),
                ac0_shift,
            );
        ac0
            += SHR32(
                MULT16_16(
                    *xptr.offset((i + 1 as ::core::ffi::c_int) as isize),
                    *xptr.offset((i + 1 as ::core::ffi::c_int) as isize),
                ),
                ac0_shift,
            );
        i += 2 as ::core::ffi::c_int;
    }
    ac0 += SHR32(ac0, 7 as ::core::ffi::c_int);
    shift = celt_ilog2(ac0 as opus_int32) as ::core::ffi::c_int
        - 30 as ::core::ffi::c_int + ac0_shift + 1 as ::core::ffi::c_int;
    shift = shift / 2 as ::core::ffi::c_int;
    if shift > 0 as ::core::ffi::c_int {
        i = 0 as ::core::ffi::c_int;
        while i < n {
            *xx.as_mut_ptr().offset(i as isize) = PSHR32(
                *xptr.offset(i as isize) as opus_val32,
                shift,
            ) as opus_val16;
            i += 1;
        }
        xptr = xx.as_mut_ptr();
    } else {
        shift = 0 as ::core::ffi::c_int;
    }
    celt_pitch_xcorr_c(xptr, xptr, ac, fastN, lag + 1 as ::core::ffi::c_int, arch);
    k = 0 as ::core::ffi::c_int;
    while k <= lag {
        i = k + fastN;
        d = 0 as ::core::ffi::c_int as opus_val32;
        while i < n {
            d = MAC16_16(d, *xptr.offset(i as isize), *xptr.offset((i - k) as isize));
            i += 1;
        }
        *ac.offset(k as isize) += d;
        k += 1;
    }
    shift = 2 as ::core::ffi::c_int * shift;
    if shift <= 0 as ::core::ffi::c_int {
        *ac.offset(0 as ::core::ffi::c_int as isize)
            += SHL32(1 as ::core::ffi::c_int as opus_val32, -shift);
    }
    if *ac.offset(0 as ::core::ffi::c_int as isize) < 268435456 as opus_val32 {
        let mut shift2: ::core::ffi::c_int = 29 as ::core::ffi::c_int
            - (EC_CLZ0
                - (*ac.offset(0 as ::core::ffi::c_int as isize) as ::core::ffi::c_uint)
                    .leading_zeros() as i32);
        i = 0 as ::core::ffi::c_int;
        while i <= lag {
            *ac.offset(i as isize) = SHL32(*ac.offset(i as isize), shift2);
            i += 1;
        }
        shift -= shift2;
    } else if *ac.offset(0 as ::core::ffi::c_int as isize) >= 536870912 as opus_val32 {
        let mut shift2_0: ::core::ffi::c_int = 1 as ::core::ffi::c_int;
        if *ac.offset(0 as ::core::ffi::c_int as isize) >= 1073741824 as opus_val32 {
            shift2_0 += 1;
        }
        i = 0 as ::core::ffi::c_int;
        while i <= lag {
            *ac.offset(i as isize) = SHR32(*ac.offset(i as isize), shift2_0);
            i += 1;
        }
        shift += shift2_0;
    }
    return shift;
}
