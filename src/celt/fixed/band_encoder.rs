pub type celt_norm = opus_val32;
pub type opus_val16 = opus_int16;
pub type opus_val32 = opus_int32;
pub type opus_int32 = int32_t;
pub type celt_ener = opus_val32;
pub type opus_int64 = int64_t;
pub type opus_int16 = int16_t;
pub type int32_t = __int32_t;
pub type celt_coef = opus_val16;
pub type int64_t = __int64_t;
pub type int16_t = __int16_t;
pub type __int32_t = i32;
pub type __int64_t = i64;
pub type __int16_t = i16;
#[derive(Copy, Clone)]
#[repr(C)]
pub struct OpusCustomMode {
    pub Fs: opus_int32,
    pub overlap: ::core::ffi::c_int,
    pub nbEBands: ::core::ffi::c_int,
    pub effEBands: ::core::ffi::c_int,
    pub preemph: [opus_val16; 4],
    pub eBands: *const opus_int16,
    pub maxLM: ::core::ffi::c_int,
    pub nbShortMdcts: ::core::ffi::c_int,
    pub shortMdctSize: ::core::ffi::c_int,
    pub nbAllocVectors: ::core::ffi::c_int,
    pub allocVectors: *const ::core::ffi::c_uchar,
    pub logN: *const opus_int16,
    pub window: *const celt_coef,
    pub mdct: mdct_lookup,
    pub cache: PulseCache,
}
#[derive(Copy, Clone)]
#[repr(C)]
pub struct mdct_lookup {
    pub n: ::core::ffi::c_int,
    pub maxshift: ::core::ffi::c_int,
    pub kfft: [*const kiss_fft_state; 4],
    pub trig: *const celt_coef,
}
#[derive(Copy, Clone)]
#[repr(C)]
pub struct PulseCache {
    pub size: ::core::ffi::c_int,
    pub index: *const opus_int16,
    pub bits: *const ::core::ffi::c_uchar,
    pub caps: *const ::core::ffi::c_uchar,
}
#[derive(Copy, Clone)]
#[repr(C)]
pub struct kiss_fft_state {
    pub nfft: ::core::ffi::c_int,
    pub scale: celt_coef,
    pub scale_shift: ::core::ffi::c_int,
    pub shift: ::core::ffi::c_int,
    pub factors: [opus_int16; 16],
    pub bitrev: *const opus_int16,
    pub twiddles: *const kiss_twiddle_cpx,
    pub arch_fft: *mut arch_fft_state,
}
#[derive(Copy, Clone)]
#[repr(C, align(4))]
pub struct kiss_twiddle_cpx(pub kiss_twiddle_cpx_Inner);
#[derive(Copy, Clone)]
#[repr(C)]
pub struct arch_fft_state {
    pub is_supported: ::core::ffi::c_int,
    pub priv_0: *mut ::core::ffi::c_void,
}
#[derive(Copy, Clone)]
#[repr(C)]
pub struct kiss_twiddle_cpx_Inner {
    pub r: celt_coef,
    pub i: celt_coef,
}
pub const NORM_SHIFT: ::core::ffi::c_int = 24 as ::core::ffi::c_int;
pub const EPSILON: ::core::ffi::c_int = 1 as ::core::ffi::c_int;
#[no_mangle]
pub unsafe extern "C" fn op_pvq_search_c(
    mut X: *mut celt_norm,
    mut iy: *mut ::core::ffi::c_int,
    mut K: ::core::ffi::c_int,
    mut N: ::core::ffi::c_int,
    mut arch: ::core::ffi::c_int,
) -> opus_val16 {
    let mut i: ::core::ffi::c_int = 0;
    let mut j: ::core::ffi::c_int = 0;
    let mut pulsesLeft: ::core::ffi::c_int = 0;
    let mut sum: opus_val32 = 0;
    let mut xy: opus_val32 = 0;
    let mut yy: opus_val16 = 0;
    let vla = N as usize;
    let mut y: Vec<celt_norm> = ::std::vec::from_elem(0, vla);
    let vla_0 = N as usize;
    let mut signx: Vec<::core::ffi::c_int> = ::std::vec::from_elem(0, vla_0);
    let mut shift: ::core::ffi::c_int = (celt_ilog2(
        1 as opus_int32 + celt_inner_prod_norm_shift(X, X, N, arch) as opus_int32,
    ) as ::core::ffi::c_int + 1 as ::core::ffi::c_int) / 2 as ::core::ffi::c_int;
    shift = if 0 as ::core::ffi::c_int
        > shift + (24 as ::core::ffi::c_int - 14 as ::core::ffi::c_int)
            - 14 as ::core::ffi::c_int
    {
        0 as ::core::ffi::c_int
    } else {
        shift + (24 as ::core::ffi::c_int - 14 as ::core::ffi::c_int)
            - 14 as ::core::ffi::c_int
    };
    norm_scaledown(X, N, shift);
    sum = 0 as ::core::ffi::c_int as opus_val32;
    j = 0 as ::core::ffi::c_int;
    loop {
        *signx.as_mut_ptr().offset(j as isize) = (*X.offset(j as isize) < 0 as celt_norm)
            as ::core::ffi::c_int;
        *X.offset(j as isize) = if *X.offset(j as isize) < 0 as celt_norm {
            -*X.offset(j as isize)
        } else {
            *X.offset(j as isize)
        };
        *iy.offset(j as isize) = 0 as ::core::ffi::c_int;
        *y.as_mut_ptr().offset(j as isize) = 0 as ::core::ffi::c_int as celt_norm;
        j += 1;
        if !(j < N) {
            break;
        }
    }
    yy = 0 as opus_val16;
    xy = yy as opus_val32;
    pulsesLeft = K;
    if K > N >> 1 as ::core::ffi::c_int {
        let mut rcp: opus_val16 = 0;
        j = 0 as ::core::ffi::c_int;
        loop {
            sum += *X.offset(j as isize) as opus_val32;
            j += 1;
            if !(j < N) {
                break;
            }
        }
        if sum <= K as opus_val32 {
            *X.offset(0 as ::core::ffi::c_int as isize) = (0.5f64
                + (1.0f32
                    * ((1 as ::core::ffi::c_int as opus_val32)
                        << 14 as ::core::ffi::c_int) as ::core::ffi::c_float)
                    as ::core::ffi::c_double) as opus_val16 as celt_norm;
            j = 1 as ::core::ffi::c_int;
            loop {
                *X.offset(j as isize) = 0 as ::core::ffi::c_int as celt_norm;
                j += 1;
                if !(j < N) {
                    break;
                }
            }
            sum = (0.5f64
                + (1.0f32
                    * ((1 as ::core::ffi::c_int as opus_val32)
                        << 14 as ::core::ffi::c_int) as ::core::ffi::c_float)
                    as ::core::ffi::c_double) as opus_val16 as opus_val32;
        }
        rcp = EXTRACT16(MULT16_32_Q16(K as opus_val16, celt_rcp(sum)));
        j = 0 as ::core::ffi::c_int;
        loop {
            *iy.offset(j as isize) = MULT16_16_Q15(
                *X.offset(j as isize) as opus_val16,
                rcp,
            ) as ::core::ffi::c_int;
            *y.as_mut_ptr().offset(j as isize) = *iy.offset(j as isize) as celt_norm;
            yy = MAC16_16(
                yy as opus_val32,
                *y.as_mut_ptr().offset(j as isize) as opus_val16,
                *y.as_mut_ptr().offset(j as isize) as opus_val16,
            ) as opus_val16;
            xy = MAC16_16(
                xy,
                *X.offset(j as isize) as opus_val16,
                *y.as_mut_ptr().offset(j as isize) as opus_val16,
            );
            let ref mut fresh2 = *y.as_mut_ptr().offset(j as isize);
            *fresh2 = (*fresh2 as ::core::ffi::c_int * 2 as ::core::ffi::c_int)
                as celt_norm;
            pulsesLeft -= *iy.offset(j as isize);
            j += 1;
            if !(j < N) {
                break;
            }
        }
    }
    if pulsesLeft > N + 3 as ::core::ffi::c_int {
        let mut tmp: opus_val16 = pulsesLeft as opus_val16;
        yy = MAC16_16(yy as opus_val32, tmp, tmp) as opus_val16;
        yy = MAC16_16(
            yy as opus_val32,
            tmp,
            *y.as_mut_ptr().offset(0 as ::core::ffi::c_int as isize) as opus_val16,
        ) as opus_val16;
        *iy.offset(0 as ::core::ffi::c_int as isize) += pulsesLeft;
        pulsesLeft = 0 as ::core::ffi::c_int;
    }
    i = 0 as ::core::ffi::c_int;
    while i < pulsesLeft {
        let mut Rxy: opus_val16 = 0;
        let mut Ryy: opus_val16 = 0;
        let mut best_id: ::core::ffi::c_int = 0;
        let mut best_num: opus_val32 = 0;
        let mut best_den: opus_val16 = 0;
        let mut rshift: ::core::ffi::c_int = 0;
        rshift = 1 as ::core::ffi::c_int
            + celt_ilog2(
                K as opus_int32 - pulsesLeft as opus_int32 + i as opus_int32
                    + 1 as opus_int32,
            ) as ::core::ffi::c_int;
        best_id = 0 as ::core::ffi::c_int;
        yy = ADD16(yy, 1 as opus_val16);
        Rxy = EXTRACT16(
            SHR32(
                ADD32(
                    xy,
                    EXTEND32(*X.offset(0 as ::core::ffi::c_int as isize) as opus_val32),
                ),
                rshift,
            ),
        );
        Ryy = ADD16(
            yy,
            *y.as_mut_ptr().offset(0 as ::core::ffi::c_int as isize) as opus_val16,
        );
        Rxy = MULT16_16_Q15(Rxy, Rxy) as opus_val16;
        best_den = Ryy;
        best_num = Rxy as opus_val32;
        j = 1 as ::core::ffi::c_int;
        loop {
            Rxy = EXTRACT16(
                SHR32(ADD32(xy, EXTEND32(*X.offset(j as isize) as opus_val32)), rshift),
            );
            Ryy = ADD16(yy, *y.as_mut_ptr().offset(j as isize) as opus_val16);
            Rxy = MULT16_16_Q15(Rxy, Rxy) as opus_val16;
            if (MULT16_16(best_den, Rxy) > MULT16_16(Ryy, best_num as opus_val16))
                as ::core::ffi::c_int as ::core::ffi::c_long != 0
            {
                best_den = Ryy;
                best_num = Rxy as opus_val32;
                best_id = j;
            }
            j += 1;
            if !(j < N) {
                break;
            }
        }
        xy = ADD32(xy, EXTEND32(*X.offset(best_id as isize) as opus_val32));
        yy = ADD16(yy, *y.as_mut_ptr().offset(best_id as isize) as opus_val16);
        let ref mut fresh3 = *y.as_mut_ptr().offset(best_id as isize);
        *fresh3 = (*fresh3 as ::core::ffi::c_int + 2 as ::core::ffi::c_int) as celt_norm;
        let ref mut fresh4 = *iy.offset(best_id as isize);
        *fresh4 += 1;
        i += 1;
    }
    j = 0 as ::core::ffi::c_int;
    loop {
        *iy.offset(j as isize) = (*iy.offset(j as isize)
            ^ -*signx.as_mut_ptr().offset(j as isize))
            + *signx.as_mut_ptr().offset(j as isize);
        j += 1;
        if !(j < N) {
            break;
        }
    }
    return yy;
}
#[no_mangle]
pub unsafe extern "C" fn stereo_itheta(
    mut X: *const celt_norm,
    mut Y: *const celt_norm,
    mut stereo: ::core::ffi::c_int,
    mut N: ::core::ffi::c_int,
    mut arch: ::core::ffi::c_int,
) -> opus_int32 {
    let mut i: ::core::ffi::c_int = 0;
    let mut itheta: ::core::ffi::c_int = 0;
    let mut mid: opus_val32 = 0;
    let mut side: opus_val32 = 0;
    let mut Emid: opus_val32 = 0;
    let mut Eside: opus_val32 = 0;
    Eside = 0 as ::core::ffi::c_int as opus_val32;
    Emid = Eside;
    if stereo != 0 {
        i = 0 as ::core::ffi::c_int;
        while i < N {
            let mut m: celt_norm = 0;
            let mut s: celt_norm = 0;
            m = PSHR32(
                ADD32(
                    *X.offset(i as isize) as opus_val32,
                    *Y.offset(i as isize) as opus_val32,
                ),
                NORM_SHIFT - 13 as ::core::ffi::c_int,
            ) as celt_norm;
            s = PSHR32(
                SUB32(
                    *X.offset(i as isize) as opus_val32,
                    *Y.offset(i as isize) as opus_val32,
                ),
                NORM_SHIFT - 13 as ::core::ffi::c_int,
            ) as celt_norm;
            Emid = MAC16_16(Emid, m as opus_val16, m as opus_val16);
            Eside = MAC16_16(Eside, s as opus_val16, s as opus_val16);
            i += 1;
        }
    } else {
        Emid += celt_inner_prod_norm_shift(X, X, N, arch);
        Eside += celt_inner_prod_norm_shift(Y, Y, N, arch);
    }
    mid = celt_sqrt32(Emid);
    side = celt_sqrt32(Eside);
    itheta = celt_atan2p_norm(side, mid) as ::core::ffi::c_int;
    return itheta as opus_int32;
}
unsafe extern "C" fn compute_channel_weights(
    mut Ex: celt_ener,
    mut Ey: celt_ener,
    mut w: *mut opus_val16,
) {
    let mut minE: celt_ener = 0;
    let mut shift: ::core::ffi::c_int = 0;
    minE = if Ex < Ey { Ex } else { Ey };
    Ex = ADD32(Ex as opus_val32, minE as opus_val32 / 3 as opus_val32) as celt_ener;
    Ey = ADD32(Ey as opus_val32, minE as opus_val32 / 3 as opus_val32) as celt_ener;
    shift = celt_ilog2(
        EPSILON as opus_int32
            + (if Ex > Ey { Ex as opus_int32 } else { Ey as opus_int32 }),
    ) as ::core::ffi::c_int - 14 as ::core::ffi::c_int;
    *w.offset(0 as ::core::ffi::c_int as isize) = VSHR32(Ex as opus_val32, shift)
        as opus_val16;
    *w.offset(1 as ::core::ffi::c_int as isize) = VSHR32(Ey as opus_val32, shift)
        as opus_val16;
}
unsafe extern "C" fn intensity_stereo(
    mut m: *const OpusCustomMode,
    mut X: *mut celt_norm,
    mut Y: *const celt_norm,
    mut bandE: *const celt_ener,
    mut bandID: ::core::ffi::c_int,
    mut N: ::core::ffi::c_int,
) {
    let mut i: ::core::ffi::c_int = bandID;
    let mut j: ::core::ffi::c_int = 0;
    let mut a1: opus_val16 = 0;
    let mut a2: opus_val16 = 0;
    let mut left: opus_val16 = 0;
    let mut right: opus_val16 = 0;
    let mut norm: opus_val16 = 0;
    let mut shift: ::core::ffi::c_int = celt_zlog2(
        (if *bandE.offset(i as isize) > *bandE.offset((i + (*m).nbEBands) as isize) {
            *bandE.offset(i as isize) as opus_val32
        } else {
            *bandE.offset((i + (*m).nbEBands) as isize) as opus_val32
        }),
    ) as ::core::ffi::c_int - 13 as ::core::ffi::c_int;
    left = VSHR32(*bandE.offset(i as isize) as opus_val32, shift) as opus_val16;
    right = VSHR32(*bandE.offset((i + (*m).nbEBands) as isize) as opus_val32, shift)
        as opus_val16;
    norm = (EPSILON as opus_val32
        + celt_sqrt(
            EPSILON as opus_val32 + MULT16_16(left, left) + MULT16_16(right, right),
        )) as opus_val16;
    left = (if (left as ::core::ffi::c_int)
        < norm as ::core::ffi::c_int - 1 as ::core::ffi::c_int
    {
        left as ::core::ffi::c_int
    } else {
        norm as ::core::ffi::c_int - 1 as ::core::ffi::c_int
    }) as opus_val16;
    right = (if (right as ::core::ffi::c_int)
        < norm as ::core::ffi::c_int - 1 as ::core::ffi::c_int
    {
        right as ::core::ffi::c_int
    } else {
        norm as ::core::ffi::c_int - 1 as ::core::ffi::c_int
    }) as opus_val16;
    a1 = (SHL32(EXTEND32(left as opus_val32), 15 as ::core::ffi::c_int)
        / norm as opus_val32) as opus_val16;
    a2 = (SHL32(EXTEND32(right as opus_val32), 15 as ::core::ffi::c_int)
        / norm as opus_val32) as opus_val16;
    j = 0 as ::core::ffi::c_int;
    while j < N {
        *X.offset(j as isize) = ADD32(
            MULT16_32_Q15(a1, *X.offset(j as isize) as opus_val32),
            MULT16_32_Q15(a2, *Y.offset(j as isize) as opus_val32),
        ) as celt_norm;
        j += 1;
    }
}
unsafe extern "C" fn stereo_split(
    mut X: *mut celt_norm,
    mut Y: *mut celt_norm,
    mut N: ::core::ffi::c_int,
) {
    let mut j: ::core::ffi::c_int = 0;
    j = 0 as ::core::ffi::c_int;
    while j < N {
        let mut r: opus_val32 = 0;
        let mut l: opus_val32 = 0;
        l = MULT32_32_Q31(
            (0.5f64
                + (0.70710678f32
                    * ((1 as ::core::ffi::c_int as opus_int64)
                        << 31 as ::core::ffi::c_int) as ::core::ffi::c_float)
                    as ::core::ffi::c_double) as opus_val32,
            *X.offset(j as isize) as opus_val32,
        );
        r = MULT32_32_Q31(
            (0.5f64
                + (0.70710678f32
                    * ((1 as ::core::ffi::c_int as opus_int64)
                        << 31 as ::core::ffi::c_int) as ::core::ffi::c_float)
                    as ::core::ffi::c_double) as opus_val32,
            *Y.offset(j as isize) as opus_val32,
        );
        *X.offset(j as isize) = ADD32(l, r) as celt_norm;
        *Y.offset(j as isize) = SUB32(r, l) as celt_norm;
        j += 1;
    }
}
