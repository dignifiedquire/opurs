pub type celt_norm = opus_val32;
pub type celt_sig = opus_val32;
pub type celt_glog = opus_val32;
pub type opus_int16 = int16_t;
pub type opus_val32 = opus_int32;
pub type opus_val16 = opus_int16;
pub type size_t = usize;
pub type opus_uint32 = uint32_t;
pub type opus_uint16 = uint16_t;
pub type opus_int32 = int32_t;
pub type opus_int64 = int64_t;
pub type ec_enc = ec_ctx;
pub type ec_dec = ec_ctx;
pub type celt_ener = opus_val32;
pub type celt_coef = opus_val16;
pub type int16_t = __int16_t;
pub type uint32_t = __uint32_t;
pub type uint16_t = __uint16_t;
pub type int32_t = __int32_t;
pub type int64_t = __int64_t;
pub type ec_window = opus_uint32;
pub type __int16_t = i16;
pub type __uint32_t = u32;
pub type __uint16_t = u16;
pub type __int32_t = i32;
pub type __int64_t = i64;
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
pub struct band_ctx {
    pub encode: ::core::ffi::c_int,
    pub resynth: ::core::ffi::c_int,
    pub m: *const OpusCustomMode,
    pub i: ::core::ffi::c_int,
    pub intensity: ::core::ffi::c_int,
    pub spread: ::core::ffi::c_int,
    pub tf_change: ::core::ffi::c_int,
    pub ec: *mut ec_ctx,
    pub remaining_bits: opus_int32,
    pub bandE: *const celt_ener,
    pub seed: opus_uint32,
    pub arch: ::core::ffi::c_int,
    pub theta_round: ::core::ffi::c_int,
    pub disable_inv: ::core::ffi::c_int,
    pub avoid_split_noise: ::core::ffi::c_int,
}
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
#[derive(Copy, Clone)]
#[repr(C)]
pub struct split_ctx {
    pub inv: ::core::ffi::c_int,
    pub imid: ::core::ffi::c_int,
    pub iside: ::core::ffi::c_int,
    pub delta: ::core::ffi::c_int,
    pub itheta: ::core::ffi::c_int,
    pub qalloc: ::core::ffi::c_int,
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
pub const DB_SHIFT: ::core::ffi::c_int = 24 as ::core::ffi::c_int;
pub const NORM_SHIFT: ::core::ffi::c_int = 24 as ::core::ffi::c_int;
pub const Q31ONE: ::core::ffi::c_int = 2147483647 as ::core::ffi::c_int;
pub const NULL: *mut ::core::ffi::c_void = ::core::ptr::null_mut::<
    ::core::ffi::c_void,
>();
pub const BITRES: ::core::ffi::c_int = 3 as ::core::ffi::c_int;
pub const NORM_SCALING: ::core::ffi::c_int = (1 as ::core::ffi::c_int) << NORM_SHIFT;
pub const MIN_STEREO_ENERGY: ::core::ffi::c_int = 2 as ::core::ffi::c_int;
pub const ALLOC_NONE: ::core::ffi::c_int = 1 as ::core::ffi::c_int;
pub const SPREAD_AGGRESSIVE: ::core::ffi::c_int = 3 as ::core::ffi::c_int;
#[no_mangle]
pub unsafe extern "C" fn denormalise_bands(
    mut m: *const OpusCustomMode,
    mut X: *const celt_norm,
    mut freq: *mut celt_sig,
    mut bandLogE: *const celt_glog,
    mut start: ::core::ffi::c_int,
    mut end: ::core::ffi::c_int,
    mut M: ::core::ffi::c_int,
    mut downsample: ::core::ffi::c_int,
    mut silence: ::core::ffi::c_int,
) {
    let mut i: ::core::ffi::c_int = 0;
    let mut N: ::core::ffi::c_int = 0;
    let mut bound: ::core::ffi::c_int = 0;
    let mut f: *mut celt_sig = ::core::ptr::null_mut::<celt_sig>();
    let mut x: *const celt_norm = ::core::ptr::null::<celt_norm>();
    let mut eBands: *const opus_int16 = (*m).eBands;
    N = M * (*m).shortMdctSize;
    bound = M * *eBands.offset(end as isize) as ::core::ffi::c_int;
    if downsample != 1 as ::core::ffi::c_int {
        bound = if bound < N / downsample { bound } else { N / downsample };
    }
    if silence != 0 {
        bound = 0 as ::core::ffi::c_int;
        end = 0 as ::core::ffi::c_int;
        start = end;
    }
    f = freq;
    x = X.offset((M * *eBands.offset(start as isize) as ::core::ffi::c_int) as isize);
    if start != 0 as ::core::ffi::c_int {
        i = 0 as ::core::ffi::c_int;
        while i < M * *eBands.offset(start as isize) as ::core::ffi::c_int {
            let fresh0 = f;
            f = f.offset(1);
            *fresh0 = 0 as ::core::ffi::c_int as celt_sig;
            i += 1;
        }
    } else {
        f = f
            .offset((M * *eBands.offset(start as isize) as ::core::ffi::c_int) as isize);
    }
    i = start;
    while i < end {
        let mut j: ::core::ffi::c_int = 0;
        let mut band_end: ::core::ffi::c_int = 0;
        let mut g: opus_val32 = 0;
        let mut lg: celt_glog = 0;
        let mut shift: ::core::ffi::c_int = 0;
        j = M * *eBands.offset(i as isize) as ::core::ffi::c_int;
        band_end = M
            * *eBands.offset((i + 1 as ::core::ffi::c_int) as isize)
                as ::core::ffi::c_int;
        lg = ADD32(
            *bandLogE.offset(i as isize) as opus_val32,
            SHL32(eMeans[i as usize] as opus_val32, DB_SHIFT - 4 as ::core::ffi::c_int),
        ) as celt_glog;
        shift = (17 as celt_glog - (lg >> DB_SHIFT)) as ::core::ffi::c_int;
        if shift >= 31 as ::core::ffi::c_int {
            shift = 0 as ::core::ffi::c_int;
            g = 0 as ::core::ffi::c_int as opus_val32;
        } else {
            g = SHL32(
                SHL32(
                    celt_exp2_frac(
                        PSHR32(
                            lg as opus_val32
                                & ((1 as opus_val32) << 24 as ::core::ffi::c_int)
                                    - 1 as opus_val32,
                            DB_SHIFT - 10 as ::core::ffi::c_int,
                        ) as opus_val16,
                    ),
                    14 as ::core::ffi::c_int,
                ),
                2 as ::core::ffi::c_int,
            );
        }
        if shift < 0 as ::core::ffi::c_int {
            g = 2147483647 as ::core::ffi::c_int as opus_val32;
            shift = 0 as ::core::ffi::c_int;
        }
        loop {
            let fresh1 = f;
            f = f.offset(1);
            *fresh1 = PSHR32(
                MULT32_32_Q31(SHL32(*x, 30 as ::core::ffi::c_int - NORM_SHIFT), g),
                shift,
            ) as celt_sig;
            x = x.offset(1);
            j += 1;
            if !(j < band_end) {
                break;
            }
        }
        i += 1;
    }
    memset(
        freq.offset(bound as isize) as *mut celt_sig as *mut ::core::ffi::c_void,
        0 as ::core::ffi::c_int,
        ((N - bound) as size_t)
            .wrapping_mul(::core::mem::size_of::<celt_sig>() as size_t),
    );
}
#[no_mangle]
pub unsafe extern "C" fn anti_collapse(
    mut m: *const OpusCustomMode,
    mut X_: *mut celt_norm,
    mut collapse_masks: *mut ::core::ffi::c_uchar,
    mut LM: ::core::ffi::c_int,
    mut C: ::core::ffi::c_int,
    mut size: ::core::ffi::c_int,
    mut start: ::core::ffi::c_int,
    mut end: ::core::ffi::c_int,
    mut logE: *const celt_glog,
    mut prev1logE: *const celt_glog,
    mut prev2logE: *const celt_glog,
    mut pulses: *const ::core::ffi::c_int,
    mut seed: opus_uint32,
    mut encode: ::core::ffi::c_int,
    mut arch: ::core::ffi::c_int,
) {
    let mut c: ::core::ffi::c_int = 0;
    let mut i: ::core::ffi::c_int = 0;
    let mut j: ::core::ffi::c_int = 0;
    let mut k: ::core::ffi::c_int = 0;
    i = start;
    while i < end {
        let mut N0: ::core::ffi::c_int = 0;
        let mut thresh: opus_val16 = 0;
        let mut sqrt_1: opus_val16 = 0;
        let mut depth: ::core::ffi::c_int = 0;
        let mut shift: ::core::ffi::c_int = 0;
        let mut thresh32: opus_val32 = 0;
        N0 = *(*m).eBands.offset((i + 1 as ::core::ffi::c_int) as isize)
            as ::core::ffi::c_int
            - *(*m).eBands.offset(i as isize) as ::core::ffi::c_int;
        depth = (celt_udiv(
            (1 as ::core::ffi::c_int + *pulses.offset(i as isize)) as opus_uint32,
            (*(*m).eBands.offset((i + 1 as ::core::ffi::c_int) as isize)
                as ::core::ffi::c_int
                - *(*m).eBands.offset(i as isize) as ::core::ffi::c_int) as opus_uint32,
        ) >> LM) as ::core::ffi::c_int;
        thresh32 = SHR32(
            celt_exp2(
                -(((depth as opus_uint16 as ::core::ffi::c_int)
                    << 10 as ::core::ffi::c_int - 3 as ::core::ffi::c_int) as opus_int16
                    as ::core::ffi::c_int) as opus_val16,
            ),
            1 as ::core::ffi::c_int,
        );
        thresh = MULT16_32_Q15(
            (0.5f64
                + (0.5f32
                    * ((1 as ::core::ffi::c_int as opus_val32)
                        << 15 as ::core::ffi::c_int) as ::core::ffi::c_float)
                    as ::core::ffi::c_double) as opus_val16,
            if (32767 as opus_val32) < thresh32 { 32767 as opus_val32 } else { thresh32 },
        ) as opus_val16;
        let mut t: opus_val32 = 0;
        t = (N0 << LM) as opus_val32;
        shift = celt_ilog2(t as opus_int32) as ::core::ffi::c_int
            >> 1 as ::core::ffi::c_int;
        t = SHL32(t, 7 as ::core::ffi::c_int - shift << 1 as ::core::ffi::c_int);
        sqrt_1 = celt_rsqrt_norm(t);
        c = 0 as ::core::ffi::c_int;
        loop {
            let mut X: *mut celt_norm = ::core::ptr::null_mut::<celt_norm>();
            let mut prev1: celt_glog = 0;
            let mut prev2: celt_glog = 0;
            let mut Ediff: opus_val32 = 0;
            let mut r: celt_norm = 0;
            let mut renormalize: ::core::ffi::c_int = 0 as ::core::ffi::c_int;
            prev1 = *prev1logE.offset((c * (*m).nbEBands + i) as isize);
            prev2 = *prev2logE.offset((c * (*m).nbEBands + i) as isize);
            if encode == 0 && C == 1 as ::core::ffi::c_int {
                prev1 = if prev1 > *prev1logE.offset(((*m).nbEBands + i) as isize) {
                    prev1
                } else {
                    *prev1logE.offset(((*m).nbEBands + i) as isize)
                };
                prev2 = if prev2 > *prev2logE.offset(((*m).nbEBands + i) as isize) {
                    prev2
                } else {
                    *prev2logE.offset(((*m).nbEBands + i) as isize)
                };
            }
            Ediff = (*logE.offset((c * (*m).nbEBands + i) as isize)
                - (if prev1 < prev2 { prev1 } else { prev2 })) as opus_val32;
            Ediff = if 0 as opus_val32 > Ediff { 0 as opus_val32 } else { Ediff };
            if Ediff
                < (0.5f64
                    + (16.0f32
                        * ((1 as ::core::ffi::c_int as celt_glog)
                            << 24 as ::core::ffi::c_int) as ::core::ffi::c_float)
                        as ::core::ffi::c_double) as celt_glog
            {
                let mut r32: opus_val32 = SHR32(
                    celt_exp2(
                        PSHR32(-Ediff, DB_SHIFT - 10 as ::core::ffi::c_int) as opus_val16,
                    ),
                    1 as ::core::ffi::c_int,
                );
                r = (2 as opus_val32
                    * (if (16383 as opus_val32) < r32 {
                        16383 as opus_val32
                    } else {
                        r32
                    })) as celt_norm;
            } else {
                r = 0 as ::core::ffi::c_int as celt_norm;
            }
            if LM == 3 as ::core::ffi::c_int {
                r = MULT16_16_Q14(
                    23170 as opus_val16,
                    (if (23169 as celt_norm) < r { 23169 as celt_norm } else { r })
                        as opus_val16,
                ) as celt_norm;
            }
            r = (if (thresh as celt_norm) < r { thresh as celt_norm } else { r })
                >> 1 as ::core::ffi::c_int;
            r = VSHR32(
                MULT16_16_Q15(sqrt_1, r as opus_val16),
                shift + 14 as ::core::ffi::c_int - NORM_SHIFT,
            ) as celt_norm;
            X = X_
                .offset((c * size) as isize)
                .offset(
                    ((*(*m).eBands.offset(i as isize) as ::core::ffi::c_int) << LM)
                        as isize,
                );
            k = 0 as ::core::ffi::c_int;
            while k < (1 as ::core::ffi::c_int) << LM {
                if *collapse_masks.offset((i * C + c) as isize) as ::core::ffi::c_int
                    & (1 as ::core::ffi::c_int) << k == 0
                {
                    j = 0 as ::core::ffi::c_int;
                    while j < N0 {
                        seed = celt_lcg_rand(seed);
                        *X.offset(((j << LM) + k) as isize) = if seed
                            & 0x8000 as opus_uint32 != 0
                        {
                            r
                        } else {
                            -r
                        };
                        j += 1;
                    }
                    renormalize = 1 as ::core::ffi::c_int;
                }
                k += 1;
            }
            if renormalize != 0 {
                renormalise_vector(X, N0 << LM, Q31ONE as opus_val32, arch);
            }
            c += 1;
            if !(c < C) {
                break;
            }
        }
        i += 1;
    }
}
unsafe extern "C" fn stereo_merge(
    mut X: *mut celt_norm,
    mut Y: *mut celt_norm,
    mut mid: opus_val32,
    mut N: ::core::ffi::c_int,
    mut arch: ::core::ffi::c_int,
) {
    let mut j: ::core::ffi::c_int = 0;
    let mut xp: opus_val32 = 0 as opus_val32;
    let mut side: opus_val32 = 0 as opus_val32;
    let mut El: opus_val32 = 0;
    let mut Er: opus_val32 = 0;
    let mut kl: ::core::ffi::c_int = 0;
    let mut kr: ::core::ffi::c_int = 0;
    let mut t: opus_val32 = 0;
    let mut lgain: opus_val32 = 0;
    let mut rgain: opus_val32 = 0;
    xp = celt_inner_prod_norm_shift(Y, X, N, arch);
    side = celt_inner_prod_norm_shift(Y, Y, N, arch);
    xp = MULT32_32_Q31(mid, xp);
    El = SHR32(MULT32_32_Q31(mid, mid), 3 as ::core::ffi::c_int) + side
        - 2 as opus_val32 * xp;
    Er = SHR32(MULT32_32_Q31(mid, mid), 3 as ::core::ffi::c_int) + side
        + 2 as opus_val32 * xp;
    if Er
        < (0.5f64
            + (6e-4f32
                * ((1 as ::core::ffi::c_int as opus_int64) << 28 as ::core::ffi::c_int)
                    as ::core::ffi::c_float) as ::core::ffi::c_double) as opus_val32
        || El
            < (0.5f64
                + (6e-4f32
                    * ((1 as ::core::ffi::c_int as opus_int64)
                        << 28 as ::core::ffi::c_int) as ::core::ffi::c_float)
                    as ::core::ffi::c_double) as opus_val32
    {
        memcpy(
            Y as *mut ::core::ffi::c_void,
            X as *const ::core::ffi::c_void,
            (N as size_t)
                .wrapping_mul(::core::mem::size_of::<celt_norm>() as size_t)
                .wrapping_add(
                    (0 as ::core::ffi::c_long * Y.offset_from(X) as ::core::ffi::c_long)
                        as size_t,
                ),
        );
        return;
    }
    kl = celt_ilog2(El as opus_int32) as ::core::ffi::c_int >> 1 as ::core::ffi::c_int;
    kr = celt_ilog2(Er as opus_int32) as ::core::ffi::c_int >> 1 as ::core::ffi::c_int;
    t = VSHR32(El, (kl << 1 as ::core::ffi::c_int) - 29 as ::core::ffi::c_int);
    lgain = celt_rsqrt_norm32(t);
    t = VSHR32(Er, (kr << 1 as ::core::ffi::c_int) - 29 as ::core::ffi::c_int);
    rgain = celt_rsqrt_norm32(t);
    if kl < 7 as ::core::ffi::c_int {
        kl = 7 as ::core::ffi::c_int;
    }
    if kr < 7 as ::core::ffi::c_int {
        kr = 7 as ::core::ffi::c_int;
    }
    j = 0 as ::core::ffi::c_int;
    while j < N {
        let mut r: celt_norm = 0;
        let mut l: celt_norm = 0;
        l = MULT32_32_Q31(mid, *X.offset(j as isize) as opus_val32) as celt_norm;
        r = *Y.offset(j as isize);
        *X.offset(j as isize) = VSHR32(
            MULT32_32_Q31(lgain, SUB32(l as opus_val32, r as opus_val32)),
            kl - 15 as ::core::ffi::c_int,
        ) as celt_norm;
        *Y.offset(j as isize) = VSHR32(
            MULT32_32_Q31(rgain, ADD32(l as opus_val32, r as opus_val32)),
            kr - 15 as ::core::ffi::c_int,
        ) as celt_norm;
        j += 1;
    }
}
#[no_mangle]
pub unsafe extern "C" fn haar1(
    mut X: *mut celt_norm,
    mut N0: ::core::ffi::c_int,
    mut stride: ::core::ffi::c_int,
) {
    let mut i: ::core::ffi::c_int = 0;
    let mut j: ::core::ffi::c_int = 0;
    N0 >>= 1 as ::core::ffi::c_int;
    i = 0 as ::core::ffi::c_int;
    while i < stride {
        j = 0 as ::core::ffi::c_int;
        while j < N0 {
            let mut tmp1: opus_val32 = 0;
            let mut tmp2: opus_val32 = 0;
            tmp1 = MULT32_32_Q31(
                (0.5f64
                    + (0.70710678f32
                        * ((1 as ::core::ffi::c_int as opus_int64)
                            << 31 as ::core::ffi::c_int) as ::core::ffi::c_float)
                        as ::core::ffi::c_double) as opus_val32,
                *X.offset((stride * 2 as ::core::ffi::c_int * j + i) as isize)
                    as opus_val32,
            );
            tmp2 = MULT32_32_Q31(
                (0.5f64
                    + (0.70710678f32
                        * ((1 as ::core::ffi::c_int as opus_int64)
                            << 31 as ::core::ffi::c_int) as ::core::ffi::c_float)
                        as ::core::ffi::c_double) as opus_val32,
                *X
                    .offset(
                        (stride * (2 as ::core::ffi::c_int * j + 1 as ::core::ffi::c_int)
                            + i) as isize,
                    ) as opus_val32,
            );
            *X.offset((stride * 2 as ::core::ffi::c_int * j + i) as isize) = ADD32(
                tmp1,
                tmp2,
            ) as celt_norm;
            *X
                .offset(
                    (stride * (2 as ::core::ffi::c_int * j + 1 as ::core::ffi::c_int)
                        + i) as isize,
                ) = SUB32(tmp1, tmp2) as celt_norm;
            j += 1;
        }
        i += 1;
    }
}
unsafe extern "C" fn quant_band_n1(
    mut ctx: *mut band_ctx,
    mut X: *mut celt_norm,
    mut Y: *mut celt_norm,
    mut lowband_out: *mut celt_norm,
) -> ::core::ffi::c_uint {
    let mut c: ::core::ffi::c_int = 0;
    let mut stereo: ::core::ffi::c_int = 0;
    let mut x: *mut celt_norm = X;
    let mut encode: ::core::ffi::c_int = 0;
    let mut ec: *mut ec_ctx = ::core::ptr::null_mut::<ec_ctx>();
    encode = (*ctx).encode;
    ec = (*ctx).ec;
    stereo = (Y != NULL as *mut celt_norm) as ::core::ffi::c_int;
    c = 0 as ::core::ffi::c_int;
    loop {
        let mut sign: ::core::ffi::c_int = 0 as ::core::ffi::c_int;
        if (*ctx).remaining_bits >= (1 as opus_int32) << BITRES {
            if encode != 0 {
                sign = (*x.offset(0 as ::core::ffi::c_int as isize) < 0 as celt_norm)
                    as ::core::ffi::c_int;
                ec_enc_bits(
                    ec as *mut ec_enc,
                    sign as opus_uint32,
                    1 as ::core::ffi::c_uint,
                );
            } else {
                sign = ec_dec_bits(ec as *mut ec_dec, 1 as ::core::ffi::c_uint)
                    as ::core::ffi::c_int;
            }
            (*ctx).remaining_bits = ((*ctx).remaining_bits as ::core::ffi::c_int
                - ((1 as ::core::ffi::c_int) << BITRES)) as opus_int32;
        }
        if (*ctx).resynth != 0 {
            *x.offset(0 as ::core::ffi::c_int as isize) = (if sign != 0 {
                -NORM_SCALING
            } else {
                NORM_SCALING
            }) as celt_norm;
        }
        x = Y;
        c += 1;
        if !(c < 1 as ::core::ffi::c_int + stereo) {
            break;
        }
    }
    if !lowband_out.is_null() {
        *lowband_out.offset(0 as ::core::ffi::c_int as isize) = SHR32(
            *X.offset(0 as ::core::ffi::c_int as isize) as opus_val32,
            4 as ::core::ffi::c_int,
        ) as celt_norm;
    }
    return 1 as ::core::ffi::c_uint;
}
unsafe extern "C" fn quant_partition(
    mut ctx: *mut band_ctx,
    mut X: *mut celt_norm,
    mut N: ::core::ffi::c_int,
    mut b: ::core::ffi::c_int,
    mut B: ::core::ffi::c_int,
    mut lowband: *mut celt_norm,
    mut LM: ::core::ffi::c_int,
    mut gain: opus_val32,
    mut fill: ::core::ffi::c_int,
) -> ::core::ffi::c_uint {
    let mut cache: *const ::core::ffi::c_uchar = ::core::ptr::null::<
        ::core::ffi::c_uchar,
    >();
    let mut q: ::core::ffi::c_int = 0;
    let mut curr_bits: ::core::ffi::c_int = 0;
    let mut imid: ::core::ffi::c_int = 0 as ::core::ffi::c_int;
    let mut iside: ::core::ffi::c_int = 0 as ::core::ffi::c_int;
    let mut B0: ::core::ffi::c_int = B;
    let mut mid: opus_val32 = 0 as opus_val32;
    let mut side: opus_val32 = 0 as opus_val32;
    let mut cm: ::core::ffi::c_uint = 0 as ::core::ffi::c_uint;
    let mut Y: *mut celt_norm = ::core::ptr::null_mut::<celt_norm>();
    let mut encode: ::core::ffi::c_int = 0;
    let mut m: *const OpusCustomMode = ::core::ptr::null::<OpusCustomMode>();
    let mut i: ::core::ffi::c_int = 0;
    let mut spread: ::core::ffi::c_int = 0;
    let mut ec: *mut ec_ctx = ::core::ptr::null_mut::<ec_ctx>();
    encode = (*ctx).encode;
    m = (*ctx).m;
    i = (*ctx).i;
    spread = (*ctx).spread;
    ec = (*ctx).ec;
    cache = (*m)
        .cache
        .bits
        .offset(
            *(*m)
                .cache
                .index
                .offset(((LM + 1 as ::core::ffi::c_int) * (*m).nbEBands + i) as isize)
                as ::core::ffi::c_int as isize,
        );
    if LM != -(1 as ::core::ffi::c_int)
        && b
            > *cache.offset(*cache.offset(0 as ::core::ffi::c_int as isize) as isize)
                as ::core::ffi::c_int + 12 as ::core::ffi::c_int
        && N > 2 as ::core::ffi::c_int
    {
        let mut mbits: ::core::ffi::c_int = 0;
        let mut sbits: ::core::ffi::c_int = 0;
        let mut delta: ::core::ffi::c_int = 0;
        let mut itheta: ::core::ffi::c_int = 0;
        let mut qalloc: ::core::ffi::c_int = 0;
        let mut sctx: split_ctx = split_ctx {
            inv: 0,
            imid: 0,
            iside: 0,
            delta: 0,
            itheta: 0,
            qalloc: 0,
        };
        let mut next_lowband2: *mut celt_norm = ::core::ptr::null_mut::<celt_norm>();
        let mut rebalance: opus_int32 = 0;
        N >>= 1 as ::core::ffi::c_int;
        Y = X.offset(N as isize);
        LM -= 1 as ::core::ffi::c_int;
        if B == 1 as ::core::ffi::c_int {
            fill = fill & 1 as ::core::ffi::c_int | fill << 1 as ::core::ffi::c_int;
        }
        B = B + 1 as ::core::ffi::c_int >> 1 as ::core::ffi::c_int;
        compute_theta(
            ctx,
            &raw mut sctx,
            X,
            Y,
            N,
            &raw mut b,
            B,
            B0,
            LM,
            0 as ::core::ffi::c_int,
            &raw mut fill,
        );
        imid = sctx.imid;
        iside = sctx.iside;
        delta = sctx.delta;
        itheta = sctx.itheta;
        qalloc = sctx.qalloc;
        mid = SHL32(EXTEND32(imid as opus_val32), 16 as ::core::ffi::c_int);
        side = SHL32(EXTEND32(iside as opus_val32), 16 as ::core::ffi::c_int);
        if B0 > 1 as ::core::ffi::c_int && itheta & 0x3fff as ::core::ffi::c_int != 0 {
            if itheta > 8192 as ::core::ffi::c_int {
                delta -= delta >> 4 as ::core::ffi::c_int - LM;
            } else {
                delta = if (0 as ::core::ffi::c_int)
                    < delta
                        + (N << 3 as ::core::ffi::c_int >> 5 as ::core::ffi::c_int - LM)
                {
                    0 as ::core::ffi::c_int
                } else {
                    delta
                        + (N << 3 as ::core::ffi::c_int >> 5 as ::core::ffi::c_int - LM)
                };
            }
        }
        mbits = if 0 as ::core::ffi::c_int
            > (if b < (b - delta) / 2 as ::core::ffi::c_int {
                b
            } else {
                (b - delta) / 2 as ::core::ffi::c_int
            })
        {
            0 as ::core::ffi::c_int
        } else if b < (b - delta) / 2 as ::core::ffi::c_int {
            b
        } else {
            (b - delta) / 2 as ::core::ffi::c_int
        };
        sbits = b - mbits;
        (*ctx).remaining_bits = ((*ctx).remaining_bits as ::core::ffi::c_int - qalloc)
            as opus_int32;
        if !lowband.is_null() {
            next_lowband2 = lowband.offset(N as isize);
        }
        rebalance = (*ctx).remaining_bits;
        if mbits >= sbits {
            cm = quant_partition(
                ctx,
                X,
                N,
                mbits,
                B,
                lowband,
                LM,
                MULT32_32_Q31(gain, mid),
                fill,
            );
            rebalance = mbits as opus_int32 - (rebalance - (*ctx).remaining_bits);
            if rebalance > (3 as opus_int32) << BITRES
                && itheta != 0 as ::core::ffi::c_int
            {
                sbits
                    += (rebalance - ((3 as opus_int32) << BITRES)) as ::core::ffi::c_int;
            }
            cm
                |= quant_partition(
                    ctx,
                    Y,
                    N,
                    sbits,
                    B,
                    next_lowband2,
                    LM,
                    MULT32_32_Q31(gain, side),
                    fill >> B,
                ) << (B0 >> 1 as ::core::ffi::c_int);
        } else {
            cm = quant_partition(
                ctx,
                Y,
                N,
                sbits,
                B,
                next_lowband2,
                LM,
                MULT32_32_Q31(gain, side),
                fill >> B,
            ) << (B0 >> 1 as ::core::ffi::c_int);
            rebalance = sbits as opus_int32 - (rebalance - (*ctx).remaining_bits);
            if rebalance > (3 as opus_int32) << BITRES
                && itheta != 16384 as ::core::ffi::c_int
            {
                mbits
                    += (rebalance - ((3 as opus_int32) << BITRES)) as ::core::ffi::c_int;
            }
            cm
                |= quant_partition(
                    ctx,
                    X,
                    N,
                    mbits,
                    B,
                    lowband,
                    LM,
                    MULT32_32_Q31(gain, mid),
                    fill,
                );
        }
    } else {
        q = bits2pulses(m, i, LM, b);
        curr_bits = pulses2bits(m, i, LM, q);
        (*ctx).remaining_bits = ((*ctx).remaining_bits as ::core::ffi::c_int - curr_bits)
            as opus_int32;
        while (*ctx).remaining_bits < 0 as opus_int32 && q > 0 as ::core::ffi::c_int {
            (*ctx).remaining_bits = ((*ctx).remaining_bits as ::core::ffi::c_int
                + curr_bits) as opus_int32;
            q -= 1;
            curr_bits = pulses2bits(m, i, LM, q);
            (*ctx).remaining_bits = ((*ctx).remaining_bits as ::core::ffi::c_int
                - curr_bits) as opus_int32;
        }
        if q != 0 as ::core::ffi::c_int {
            let mut K: ::core::ffi::c_int = get_pulses(q);
            if encode != 0 {
                cm = alg_quant(
                    X,
                    N,
                    K,
                    spread,
                    B,
                    ec as *mut ec_enc,
                    gain,
                    (*ctx).resynth,
                    (*ctx).arch,
                );
            } else {
                cm = alg_unquant(X, N, K, spread, B, ec as *mut ec_dec, gain);
            }
        } else {
            let mut j: ::core::ffi::c_int = 0;
            if (*ctx).resynth != 0 {
                let mut cm_mask: ::core::ffi::c_uint = 0;
                cm_mask = (((1 as ::core::ffi::c_ulong) << B) as ::core::ffi::c_uint)
                    .wrapping_sub(1 as ::core::ffi::c_uint);
                fill = (fill as ::core::ffi::c_uint & cm_mask) as ::core::ffi::c_int;
                if fill == 0 {
                    memset(
                        X as *mut ::core::ffi::c_void,
                        0 as ::core::ffi::c_int,
                        (N as size_t)
                            .wrapping_mul(::core::mem::size_of::<celt_norm>() as size_t),
                    );
                } else {
                    if lowband.is_null() {
                        j = 0 as ::core::ffi::c_int;
                        while j < N {
                            (*ctx).seed = celt_lcg_rand((*ctx).seed);
                            *X.offset(j as isize) = SHL32(
                                (*ctx).seed as opus_int32 >> 20 as ::core::ffi::c_int,
                                NORM_SHIFT - 14 as ::core::ffi::c_int,
                            ) as celt_norm;
                            j += 1;
                        }
                        cm = cm_mask;
                    } else {
                        j = 0 as ::core::ffi::c_int;
                        while j < N {
                            let mut tmp: opus_val16 = 0;
                            (*ctx).seed = celt_lcg_rand((*ctx).seed);
                            tmp = (0.5f64
                                + (1.0f32
                                    / 256 as ::core::ffi::c_int as ::core::ffi::c_float
                                    * ((1 as ::core::ffi::c_int as opus_val32)
                                        << 24 as ::core::ffi::c_int - 4 as ::core::ffi::c_int)
                                        as ::core::ffi::c_float) as ::core::ffi::c_double)
                                as opus_val16;
                            tmp = (if (*ctx).seed & 0x8000 as opus_uint32 != 0 {
                                tmp as ::core::ffi::c_int
                            } else {
                                -(tmp as ::core::ffi::c_int)
                            }) as opus_val16;
                            *X.offset(j as isize) = *lowband.offset(j as isize)
                                + tmp as celt_norm;
                            j += 1;
                        }
                        cm = fill as ::core::ffi::c_uint;
                    }
                    renormalise_vector(X, N, gain, (*ctx).arch);
                }
            }
        }
    }
    return cm;
}
unsafe extern "C" fn quant_band(
    mut ctx: *mut band_ctx,
    mut X: *mut celt_norm,
    mut N: ::core::ffi::c_int,
    mut b: ::core::ffi::c_int,
    mut B: ::core::ffi::c_int,
    mut lowband: *mut celt_norm,
    mut LM: ::core::ffi::c_int,
    mut lowband_out: *mut celt_norm,
    mut gain: opus_val32,
    mut lowband_scratch: *mut celt_norm,
    mut fill: ::core::ffi::c_int,
) -> ::core::ffi::c_uint {
    let mut N0: ::core::ffi::c_int = N;
    let mut N_B: ::core::ffi::c_int = N;
    let mut N_B0: ::core::ffi::c_int = 0;
    let mut B0: ::core::ffi::c_int = B;
    let mut time_divide: ::core::ffi::c_int = 0 as ::core::ffi::c_int;
    let mut recombine: ::core::ffi::c_int = 0 as ::core::ffi::c_int;
    let mut longBlocks: ::core::ffi::c_int = 0;
    let mut cm: ::core::ffi::c_uint = 0 as ::core::ffi::c_uint;
    let mut k: ::core::ffi::c_int = 0;
    let mut encode: ::core::ffi::c_int = 0;
    let mut tf_change: ::core::ffi::c_int = 0;
    encode = (*ctx).encode;
    tf_change = (*ctx).tf_change;
    longBlocks = (B0 == 1 as ::core::ffi::c_int) as ::core::ffi::c_int;
    N_B = celt_udiv(N_B as opus_uint32, B as opus_uint32) as ::core::ffi::c_int;
    if N == 1 as ::core::ffi::c_int {
        return quant_band_n1(ctx, X, ::core::ptr::null_mut::<celt_norm>(), lowband_out);
    }
    if tf_change > 0 as ::core::ffi::c_int {
        recombine = tf_change;
    }
    if !lowband_scratch.is_null() && !lowband.is_null()
        && (recombine != 0
            || N_B & 1 as ::core::ffi::c_int == 0 as ::core::ffi::c_int
                && tf_change < 0 as ::core::ffi::c_int || B0 > 1 as ::core::ffi::c_int)
    {
        memcpy(
            lowband_scratch as *mut ::core::ffi::c_void,
            lowband as *const ::core::ffi::c_void,
            (N as size_t)
                .wrapping_mul(::core::mem::size_of::<celt_norm>() as size_t)
                .wrapping_add(
                    (0 as ::core::ffi::c_long
                        * lowband_scratch.offset_from(lowband) as ::core::ffi::c_long)
                        as size_t,
                ),
        );
        lowband = lowband_scratch;
    }
    k = 0 as ::core::ffi::c_int;
    while k < recombine {
        static mut bit_interleave_table: [::core::ffi::c_uchar; 16] = [
            0 as ::core::ffi::c_int as ::core::ffi::c_uchar,
            1 as ::core::ffi::c_int as ::core::ffi::c_uchar,
            1 as ::core::ffi::c_int as ::core::ffi::c_uchar,
            1 as ::core::ffi::c_int as ::core::ffi::c_uchar,
            2 as ::core::ffi::c_int as ::core::ffi::c_uchar,
            3 as ::core::ffi::c_int as ::core::ffi::c_uchar,
            3 as ::core::ffi::c_int as ::core::ffi::c_uchar,
            3 as ::core::ffi::c_int as ::core::ffi::c_uchar,
            2 as ::core::ffi::c_int as ::core::ffi::c_uchar,
            3 as ::core::ffi::c_int as ::core::ffi::c_uchar,
            3 as ::core::ffi::c_int as ::core::ffi::c_uchar,
            3 as ::core::ffi::c_int as ::core::ffi::c_uchar,
            2 as ::core::ffi::c_int as ::core::ffi::c_uchar,
            3 as ::core::ffi::c_int as ::core::ffi::c_uchar,
            3 as ::core::ffi::c_int as ::core::ffi::c_uchar,
            3 as ::core::ffi::c_int as ::core::ffi::c_uchar,
        ];
        if encode != 0 {
            haar1(X, N >> k, (1 as ::core::ffi::c_int) << k);
        }
        if !lowband.is_null() {
            haar1(lowband, N >> k, (1 as ::core::ffi::c_int) << k);
        }
        fill = bit_interleave_table[(fill & 0xf as ::core::ffi::c_int) as usize]
            as ::core::ffi::c_int
            | (bit_interleave_table[(fill >> 4 as ::core::ffi::c_int) as usize]
                as ::core::ffi::c_int) << 2 as ::core::ffi::c_int;
        k += 1;
    }
    B >>= recombine;
    N_B <<= recombine;
    while N_B & 1 as ::core::ffi::c_int == 0 as ::core::ffi::c_int
        && tf_change < 0 as ::core::ffi::c_int
    {
        if encode != 0 {
            haar1(X, N_B, B);
        }
        if !lowband.is_null() {
            haar1(lowband, N_B, B);
        }
        fill |= fill << B;
        B <<= 1 as ::core::ffi::c_int;
        N_B >>= 1 as ::core::ffi::c_int;
        time_divide += 1;
        tf_change += 1;
    }
    B0 = B;
    N_B0 = N_B;
    if B0 > 1 as ::core::ffi::c_int {
        if encode != 0 {
            deinterleave_hadamard(X, N_B >> recombine, B0 << recombine, longBlocks);
        }
        if !lowband.is_null() {
            deinterleave_hadamard(
                lowband,
                N_B >> recombine,
                B0 << recombine,
                longBlocks,
            );
        }
    }
    cm = quant_partition(ctx, X, N, b, B, lowband, LM, gain, fill);
    if (*ctx).resynth != 0 {
        if B0 > 1 as ::core::ffi::c_int {
            interleave_hadamard(X, N_B >> recombine, B0 << recombine, longBlocks);
        }
        N_B = N_B0;
        B = B0;
        k = 0 as ::core::ffi::c_int;
        while k < time_divide {
            B >>= 1 as ::core::ffi::c_int;
            N_B <<= 1 as ::core::ffi::c_int;
            cm |= cm >> B;
            haar1(X, N_B, B);
            k += 1;
        }
        k = 0 as ::core::ffi::c_int;
        while k < recombine {
            static mut bit_deinterleave_table: [::core::ffi::c_uchar; 16] = [
                0 as ::core::ffi::c_int as ::core::ffi::c_uchar,
                0x3 as ::core::ffi::c_int as ::core::ffi::c_uchar,
                0xc as ::core::ffi::c_int as ::core::ffi::c_uchar,
                0xf as ::core::ffi::c_int as ::core::ffi::c_uchar,
                0x30 as ::core::ffi::c_int as ::core::ffi::c_uchar,
                0x33 as ::core::ffi::c_int as ::core::ffi::c_uchar,
                0x3c as ::core::ffi::c_int as ::core::ffi::c_uchar,
                0x3f as ::core::ffi::c_int as ::core::ffi::c_uchar,
                0xc0 as ::core::ffi::c_int as ::core::ffi::c_uchar,
                0xc3 as ::core::ffi::c_int as ::core::ffi::c_uchar,
                0xcc as ::core::ffi::c_int as ::core::ffi::c_uchar,
                0xcf as ::core::ffi::c_int as ::core::ffi::c_uchar,
                0xf0 as ::core::ffi::c_int as ::core::ffi::c_uchar,
                0xf3 as ::core::ffi::c_int as ::core::ffi::c_uchar,
                0xfc as ::core::ffi::c_int as ::core::ffi::c_uchar,
                0xff as ::core::ffi::c_int as ::core::ffi::c_uchar,
            ];
            cm = bit_deinterleave_table[cm as usize] as ::core::ffi::c_uint;
            haar1(X, N0 >> k, (1 as ::core::ffi::c_int) << k);
            k += 1;
        }
        B <<= recombine;
        if !lowband_out.is_null() {
            let mut j: ::core::ffi::c_int = 0;
            let mut n: opus_val16 = 0;
            n = celt_sqrt(SHL32(EXTEND32(N0 as opus_val32), 22 as ::core::ffi::c_int))
                as opus_val16;
            j = 0 as ::core::ffi::c_int;
            while j < N0 {
                *lowband_out.offset(j as isize) = MULT16_32_Q15(
                    n,
                    *X.offset(j as isize) as opus_val32,
                ) as celt_norm;
                j += 1;
            }
        }
        cm
            &= (((1 as ::core::ffi::c_int) << B) - 1 as ::core::ffi::c_int)
                as ::core::ffi::c_uint;
    }
    return cm;
}
unsafe extern "C" fn quant_band_stereo(
    mut ctx: *mut band_ctx,
    mut X: *mut celt_norm,
    mut Y: *mut celt_norm,
    mut N: ::core::ffi::c_int,
    mut b: ::core::ffi::c_int,
    mut B: ::core::ffi::c_int,
    mut lowband: *mut celt_norm,
    mut LM: ::core::ffi::c_int,
    mut lowband_out: *mut celt_norm,
    mut lowband_scratch: *mut celt_norm,
    mut fill: ::core::ffi::c_int,
) -> ::core::ffi::c_uint {
    let mut imid: ::core::ffi::c_int = 0 as ::core::ffi::c_int;
    let mut iside: ::core::ffi::c_int = 0 as ::core::ffi::c_int;
    let mut inv: ::core::ffi::c_int = 0 as ::core::ffi::c_int;
    let mut mid: opus_val32 = 0 as opus_val32;
    let mut side: opus_val32 = 0 as opus_val32;
    let mut cm: ::core::ffi::c_uint = 0 as ::core::ffi::c_uint;
    let mut mbits: ::core::ffi::c_int = 0;
    let mut sbits: ::core::ffi::c_int = 0;
    let mut delta: ::core::ffi::c_int = 0;
    let mut itheta: ::core::ffi::c_int = 0;
    let mut qalloc: ::core::ffi::c_int = 0;
    let mut sctx: split_ctx = split_ctx {
        inv: 0,
        imid: 0,
        iside: 0,
        delta: 0,
        itheta: 0,
        qalloc: 0,
    };
    let mut orig_fill: ::core::ffi::c_int = 0;
    let mut encode: ::core::ffi::c_int = 0;
    let mut ec: *mut ec_ctx = ::core::ptr::null_mut::<ec_ctx>();
    encode = (*ctx).encode;
    ec = (*ctx).ec;
    if N == 1 as ::core::ffi::c_int {
        return quant_band_n1(ctx, X, Y, lowband_out);
    }
    orig_fill = fill;
    if encode != 0 {
        if *(*ctx).bandE.offset((*ctx).i as isize) < MIN_STEREO_ENERGY as celt_ener
            || *(*ctx).bandE.offset(((*(*ctx).m).nbEBands + (*ctx).i) as isize)
                < MIN_STEREO_ENERGY as celt_ener
        {
            if *(*ctx).bandE.offset((*ctx).i as isize)
                > *(*ctx).bandE.offset(((*(*ctx).m).nbEBands + (*ctx).i) as isize)
            {
                memcpy(
                    Y as *mut ::core::ffi::c_void,
                    X as *const ::core::ffi::c_void,
                    (N as size_t)
                        .wrapping_mul(::core::mem::size_of::<celt_norm>() as size_t)
                        .wrapping_add(
                            (0 as ::core::ffi::c_long
                                * Y.offset_from(X) as ::core::ffi::c_long) as size_t,
                        ),
                );
            } else {
                memcpy(
                    X as *mut ::core::ffi::c_void,
                    Y as *const ::core::ffi::c_void,
                    (N as size_t)
                        .wrapping_mul(::core::mem::size_of::<celt_norm>() as size_t)
                        .wrapping_add(
                            (0 as ::core::ffi::c_long
                                * X.offset_from(Y) as ::core::ffi::c_long) as size_t,
                        ),
                );
            }
        }
    }
    compute_theta(
        ctx,
        &raw mut sctx,
        X,
        Y,
        N,
        &raw mut b,
        B,
        B,
        LM,
        1 as ::core::ffi::c_int,
        &raw mut fill,
    );
    inv = sctx.inv;
    imid = sctx.imid;
    iside = sctx.iside;
    delta = sctx.delta;
    itheta = sctx.itheta;
    qalloc = sctx.qalloc;
    mid = SHL32(EXTEND32(imid as opus_val32), 16 as ::core::ffi::c_int);
    side = SHL32(EXTEND32(iside as opus_val32), 16 as ::core::ffi::c_int);
    if N == 2 as ::core::ffi::c_int {
        let mut c: ::core::ffi::c_int = 0;
        let mut sign: ::core::ffi::c_int = 0 as ::core::ffi::c_int;
        let mut x2: *mut celt_norm = ::core::ptr::null_mut::<celt_norm>();
        let mut y2: *mut celt_norm = ::core::ptr::null_mut::<celt_norm>();
        mbits = b;
        sbits = 0 as ::core::ffi::c_int;
        if itheta != 0 as ::core::ffi::c_int && itheta != 16384 as ::core::ffi::c_int {
            sbits = (1 as ::core::ffi::c_int) << BITRES;
        }
        mbits -= sbits;
        c = (itheta > 8192 as ::core::ffi::c_int) as ::core::ffi::c_int;
        (*ctx).remaining_bits = ((*ctx).remaining_bits as ::core::ffi::c_int
            - (qalloc + sbits)) as opus_int32;
        x2 = if c != 0 { Y } else { X };
        y2 = if c != 0 { X } else { Y };
        if sbits != 0 {
            if encode != 0 {
                sign = (MULT32_32_Q31(
                    *x2.offset(0 as ::core::ffi::c_int as isize) as opus_val32,
                    *y2.offset(1 as ::core::ffi::c_int as isize) as opus_val32,
                )
                    - MULT32_32_Q31(
                        *x2.offset(1 as ::core::ffi::c_int as isize) as opus_val32,
                        *y2.offset(0 as ::core::ffi::c_int as isize) as opus_val32,
                    ) < 0 as opus_val32) as ::core::ffi::c_int;
                ec_enc_bits(
                    ec as *mut ec_enc,
                    sign as opus_uint32,
                    1 as ::core::ffi::c_uint,
                );
            } else {
                sign = ec_dec_bits(ec as *mut ec_dec, 1 as ::core::ffi::c_uint)
                    as ::core::ffi::c_int;
            }
        }
        sign = 1 as ::core::ffi::c_int - 2 as ::core::ffi::c_int * sign;
        cm = quant_band(
            ctx,
            x2,
            N,
            mbits,
            B,
            lowband,
            LM,
            lowband_out,
            Q31ONE as opus_val32,
            lowband_scratch,
            orig_fill,
        );
        *y2.offset(0 as ::core::ffi::c_int as isize) = -(sign as celt_norm)
            * *x2.offset(1 as ::core::ffi::c_int as isize);
        *y2.offset(1 as ::core::ffi::c_int as isize) = sign as celt_norm
            * *x2.offset(0 as ::core::ffi::c_int as isize);
        if (*ctx).resynth != 0 {
            let mut tmp: celt_norm = 0;
            *X.offset(0 as ::core::ffi::c_int as isize) = MULT32_32_Q31(
                mid,
                *X.offset(0 as ::core::ffi::c_int as isize) as opus_val32,
            ) as celt_norm;
            *X.offset(1 as ::core::ffi::c_int as isize) = MULT32_32_Q31(
                mid,
                *X.offset(1 as ::core::ffi::c_int as isize) as opus_val32,
            ) as celt_norm;
            *Y.offset(0 as ::core::ffi::c_int as isize) = MULT32_32_Q31(
                side,
                *Y.offset(0 as ::core::ffi::c_int as isize) as opus_val32,
            ) as celt_norm;
            *Y.offset(1 as ::core::ffi::c_int as isize) = MULT32_32_Q31(
                side,
                *Y.offset(1 as ::core::ffi::c_int as isize) as opus_val32,
            ) as celt_norm;
            tmp = *X.offset(0 as ::core::ffi::c_int as isize);
            *X.offset(0 as ::core::ffi::c_int as isize) = SUB32(
                tmp as opus_val32,
                *Y.offset(0 as ::core::ffi::c_int as isize) as opus_val32,
            ) as celt_norm;
            *Y.offset(0 as ::core::ffi::c_int as isize) = ADD32(
                tmp as opus_val32,
                *Y.offset(0 as ::core::ffi::c_int as isize) as opus_val32,
            ) as celt_norm;
            tmp = *X.offset(1 as ::core::ffi::c_int as isize);
            *X.offset(1 as ::core::ffi::c_int as isize) = SUB32(
                tmp as opus_val32,
                *Y.offset(1 as ::core::ffi::c_int as isize) as opus_val32,
            ) as celt_norm;
            *Y.offset(1 as ::core::ffi::c_int as isize) = ADD32(
                tmp as opus_val32,
                *Y.offset(1 as ::core::ffi::c_int as isize) as opus_val32,
            ) as celt_norm;
        }
    } else {
        let mut rebalance: opus_int32 = 0;
        mbits = if 0 as ::core::ffi::c_int
            > (if b < (b - delta) / 2 as ::core::ffi::c_int {
                b
            } else {
                (b - delta) / 2 as ::core::ffi::c_int
            })
        {
            0 as ::core::ffi::c_int
        } else if b < (b - delta) / 2 as ::core::ffi::c_int {
            b
        } else {
            (b - delta) / 2 as ::core::ffi::c_int
        };
        sbits = b - mbits;
        (*ctx).remaining_bits = ((*ctx).remaining_bits as ::core::ffi::c_int - qalloc)
            as opus_int32;
        rebalance = (*ctx).remaining_bits;
        if mbits >= sbits {
            cm = quant_band(
                ctx,
                X,
                N,
                mbits,
                B,
                lowband,
                LM,
                lowband_out,
                Q31ONE as opus_val32,
                lowband_scratch,
                fill,
            );
            rebalance = mbits as opus_int32 - (rebalance - (*ctx).remaining_bits);
            if rebalance > (3 as opus_int32) << BITRES
                && itheta != 0 as ::core::ffi::c_int
            {
                sbits
                    += (rebalance - ((3 as opus_int32) << BITRES)) as ::core::ffi::c_int;
            }
            cm
                |= quant_band(
                    ctx,
                    Y,
                    N,
                    sbits,
                    B,
                    ::core::ptr::null_mut::<celt_norm>(),
                    LM,
                    ::core::ptr::null_mut::<celt_norm>(),
                    side,
                    ::core::ptr::null_mut::<celt_norm>(),
                    fill >> B,
                );
        } else {
            cm = quant_band(
                ctx,
                Y,
                N,
                sbits,
                B,
                ::core::ptr::null_mut::<celt_norm>(),
                LM,
                ::core::ptr::null_mut::<celt_norm>(),
                side,
                ::core::ptr::null_mut::<celt_norm>(),
                fill >> B,
            );
            rebalance = sbits as opus_int32 - (rebalance - (*ctx).remaining_bits);
            if rebalance > (3 as opus_int32) << BITRES
                && itheta != 16384 as ::core::ffi::c_int
            {
                mbits
                    += (rebalance - ((3 as opus_int32) << BITRES)) as ::core::ffi::c_int;
            }
            cm
                |= quant_band(
                    ctx,
                    X,
                    N,
                    mbits,
                    B,
                    lowband,
                    LM,
                    lowband_out,
                    Q31ONE as opus_val32,
                    lowband_scratch,
                    fill,
                );
        }
    }
    if (*ctx).resynth != 0 {
        if N != 2 as ::core::ffi::c_int {
            stereo_merge(X, Y, mid, N, (*ctx).arch);
        }
        if inv != 0 {
            let mut j: ::core::ffi::c_int = 0;
            j = 0 as ::core::ffi::c_int;
            while j < N {
                *Y.offset(j as isize) = -*Y.offset(j as isize);
                j += 1;
            }
        }
    }
    return cm;
}
#[no_mangle]
pub unsafe extern "C" fn quant_all_bands(
    mut encode: ::core::ffi::c_int,
    mut m: *const OpusCustomMode,
    mut start: ::core::ffi::c_int,
    mut end: ::core::ffi::c_int,
    mut X_: *mut celt_norm,
    mut Y_: *mut celt_norm,
    mut collapse_masks: *mut ::core::ffi::c_uchar,
    mut bandE: *const celt_ener,
    mut pulses: *mut ::core::ffi::c_int,
    mut shortBlocks: ::core::ffi::c_int,
    mut spread: ::core::ffi::c_int,
    mut dual_stereo: ::core::ffi::c_int,
    mut intensity: ::core::ffi::c_int,
    mut tf_res: *mut ::core::ffi::c_int,
    mut total_bits: opus_int32,
    mut balance: opus_int32,
    mut ec: *mut ec_ctx,
    mut LM: ::core::ffi::c_int,
    mut codedBands: ::core::ffi::c_int,
    mut seed: *mut opus_uint32,
    mut complexity: ::core::ffi::c_int,
    mut arch: ::core::ffi::c_int,
    mut disable_inv: ::core::ffi::c_int,
) {
    let mut i: ::core::ffi::c_int = 0;
    let mut remaining_bits: opus_int32 = 0;
    let mut eBands: *const opus_int16 = (*m).eBands;
    let mut norm: *mut celt_norm = ::core::ptr::null_mut::<celt_norm>();
    let mut norm2: *mut celt_norm = ::core::ptr::null_mut::<celt_norm>();
    let mut resynth_alloc: ::core::ffi::c_int = 0;
    let mut lowband_scratch: *mut celt_norm = ::core::ptr::null_mut::<celt_norm>();
    let mut B: ::core::ffi::c_int = 0;
    let mut M: ::core::ffi::c_int = 0;
    let mut lowband_offset: ::core::ffi::c_int = 0;
    let mut update_lowband: ::core::ffi::c_int = 1 as ::core::ffi::c_int;
    let mut C: ::core::ffi::c_int = if !Y_.is_null() {
        2 as ::core::ffi::c_int
    } else {
        1 as ::core::ffi::c_int
    };
    let mut norm_offset: ::core::ffi::c_int = 0;
    let mut theta_rdo: ::core::ffi::c_int = (encode != 0 && !Y_.is_null()
        && dual_stereo == 0 && complexity >= 8 as ::core::ffi::c_int)
        as ::core::ffi::c_int;
    let mut resynth: ::core::ffi::c_int = (encode == 0 || theta_rdo != 0)
        as ::core::ffi::c_int;
    let mut ctx: band_ctx = band_ctx {
        encode: 0,
        resynth: 0,
        m: ::core::ptr::null::<OpusCustomMode>(),
        i: 0,
        intensity: 0,
        spread: 0,
        tf_change: 0,
        ec: ::core::ptr::null_mut::<ec_ctx>(),
        remaining_bits: 0,
        bandE: ::core::ptr::null::<celt_ener>(),
        seed: 0,
        arch: 0,
        theta_round: 0,
        disable_inv: 0,
        avoid_split_noise: 0,
    };
    M = (1 as ::core::ffi::c_int) << LM;
    B = if shortBlocks != 0 { M } else { 1 as ::core::ffi::c_int };
    norm_offset = M * *eBands.offset(start as isize) as ::core::ffi::c_int;
    let vla = (C
        * (M
            * *eBands.offset(((*m).nbEBands - 1 as ::core::ffi::c_int) as isize)
                as ::core::ffi::c_int - norm_offset)) as usize;
    let mut _norm: Vec<celt_norm> = ::std::vec::from_elem(0, vla);
    norm = _norm.as_mut_ptr();
    norm2 = norm
        .offset(
            (M
                * *eBands.offset(((*m).nbEBands - 1 as ::core::ffi::c_int) as isize)
                    as ::core::ffi::c_int) as isize,
        )
        .offset(-(norm_offset as isize));
    if encode != 0 && resynth != 0 {
        resynth_alloc = M
            * (*eBands.offset((*m).nbEBands as isize) as ::core::ffi::c_int
                - *eBands.offset(((*m).nbEBands - 1 as ::core::ffi::c_int) as isize)
                    as ::core::ffi::c_int);
    } else {
        resynth_alloc = ALLOC_NONE;
    }
    let vla_0 = resynth_alloc as usize;
    let mut _lowband_scratch: Vec<celt_norm> = ::std::vec::from_elem(0, vla_0);
    if encode != 0 && resynth != 0 {
        lowband_scratch = _lowband_scratch.as_mut_ptr();
    } else {
        lowband_scratch = X_
            .offset(
                (M
                    * *eBands.offset(((*m).effEBands - 1 as ::core::ffi::c_int) as isize)
                        as ::core::ffi::c_int) as isize,
            );
    }
    let vla_1 = resynth_alloc as usize;
    let mut X_save: Vec<celt_norm> = ::std::vec::from_elem(0, vla_1);
    let vla_2 = resynth_alloc as usize;
    let mut Y_save: Vec<celt_norm> = ::std::vec::from_elem(0, vla_2);
    let vla_3 = resynth_alloc as usize;
    let mut X_save2: Vec<celt_norm> = ::std::vec::from_elem(0, vla_3);
    let vla_4 = resynth_alloc as usize;
    let mut Y_save2: Vec<celt_norm> = ::std::vec::from_elem(0, vla_4);
    let vla_5 = resynth_alloc as usize;
    let mut norm_save2: Vec<celt_norm> = ::std::vec::from_elem(0, vla_5);
    lowband_offset = 0 as ::core::ffi::c_int;
    ctx.bandE = bandE;
    ctx.ec = ec;
    ctx.encode = encode;
    ctx.intensity = intensity;
    ctx.m = m;
    ctx.seed = *seed;
    ctx.spread = spread;
    ctx.arch = arch;
    ctx.disable_inv = disable_inv;
    ctx.resynth = resynth;
    ctx.theta_round = 0 as ::core::ffi::c_int;
    let vla_6 = (if theta_rdo != 0 {
        1275 as ::core::ffi::c_int
    } else {
        1 as ::core::ffi::c_int
    }) as usize;
    let mut bytes_save: Vec<::core::ffi::c_uchar> = ::std::vec::from_elem(0, vla_6);
    ctx.avoid_split_noise = (B > 1 as ::core::ffi::c_int) as ::core::ffi::c_int;
    i = start;
    while i < end {
        let mut tell: opus_int32 = 0;
        let mut b: ::core::ffi::c_int = 0;
        let mut N: ::core::ffi::c_int = 0;
        let mut curr_balance: opus_int32 = 0;
        let mut effective_lowband: ::core::ffi::c_int = -(1 as ::core::ffi::c_int);
        let mut X: *mut celt_norm = ::core::ptr::null_mut::<celt_norm>();
        let mut Y: *mut celt_norm = ::core::ptr::null_mut::<celt_norm>();
        let mut tf_change: ::core::ffi::c_int = 0 as ::core::ffi::c_int;
        let mut x_cm: ::core::ffi::c_uint = 0;
        let mut y_cm: ::core::ffi::c_uint = 0;
        let mut last: ::core::ffi::c_int = 0;
        ctx.i = i;
        last = (i == end - 1 as ::core::ffi::c_int) as ::core::ffi::c_int;
        X = X_.offset((M * *eBands.offset(i as isize) as ::core::ffi::c_int) as isize);
        if !Y_.is_null() {
            Y = Y_
                .offset((M * *eBands.offset(i as isize) as ::core::ffi::c_int) as isize);
        } else {
            Y = ::core::ptr::null_mut::<celt_norm>();
        }
        N = M
            * *eBands.offset((i + 1 as ::core::ffi::c_int) as isize)
                as ::core::ffi::c_int
            - M * *eBands.offset(i as isize) as ::core::ffi::c_int;
        tell = ec_tell_frac(ec) as opus_int32;
        if i != start {
            balance -= tell;
        }
        remaining_bits = total_bits - tell - 1 as opus_int32;
        ctx.remaining_bits = remaining_bits;
        if i <= codedBands - 1 as ::core::ffi::c_int {
            curr_balance = celt_sudiv(
                balance,
                if (3 as ::core::ffi::c_int) < codedBands - i {
                    3 as opus_int32
                } else {
                    codedBands as opus_int32 - i as opus_int32
                },
            );
            b = (if 0 as opus_int32
                > (if (16383 as opus_int32)
                    < (if (remaining_bits + 1 as opus_int32)
                        < *pulses.offset(i as isize) as opus_int32 + curr_balance
                    {
                        remaining_bits + 1 as opus_int32
                    } else {
                        *pulses.offset(i as isize) as opus_int32 + curr_balance
                    })
                {
                    16383 as opus_int32
                } else {
                    (if (remaining_bits + 1 as opus_int32)
                        < *pulses.offset(i as isize) as opus_int32 + curr_balance
                    {
                        remaining_bits + 1 as opus_int32
                    } else {
                        *pulses.offset(i as isize) as opus_int32 + curr_balance
                    })
                })
            {
                0 as opus_int32
            } else if (16383 as opus_int32)
                < (if (remaining_bits + 1 as opus_int32)
                    < *pulses.offset(i as isize) as opus_int32 + curr_balance
                {
                    remaining_bits + 1 as opus_int32
                } else {
                    *pulses.offset(i as isize) as opus_int32 + curr_balance
                })
            {
                16383 as opus_int32
            } else if (remaining_bits + 1 as opus_int32)
                < *pulses.offset(i as isize) as opus_int32 + curr_balance
            {
                remaining_bits + 1 as opus_int32
            } else {
                *pulses.offset(i as isize) as opus_int32 + curr_balance
            }) as ::core::ffi::c_int;
        } else {
            b = 0 as ::core::ffi::c_int;
        }
        if resynth != 0
            && (M * *eBands.offset(i as isize) as ::core::ffi::c_int - N
                >= M * *eBands.offset(start as isize) as ::core::ffi::c_int
                || i == start + 1 as ::core::ffi::c_int)
            && (update_lowband != 0 || lowband_offset == 0 as ::core::ffi::c_int)
        {
            lowband_offset = i;
        }
        if i == start + 1 as ::core::ffi::c_int {
            special_hybrid_folding(m, norm, norm2, start, M, dual_stereo);
        }
        tf_change = *tf_res.offset(i as isize);
        ctx.tf_change = tf_change;
        if i >= (*m).effEBands {
            X = norm;
            if !Y_.is_null() {
                Y = norm2;
            }
            lowband_scratch = ::core::ptr::null_mut::<celt_norm>();
        }
        if last != 0 && theta_rdo == 0 {
            lowband_scratch = ::core::ptr::null_mut::<celt_norm>();
        }
        if lowband_offset != 0 as ::core::ffi::c_int
            && (spread != SPREAD_AGGRESSIVE || B > 1 as ::core::ffi::c_int
                || tf_change < 0 as ::core::ffi::c_int)
        {
            let mut fold_start: ::core::ffi::c_int = 0;
            let mut fold_end: ::core::ffi::c_int = 0;
            let mut fold_i: ::core::ffi::c_int = 0;
            effective_lowband = if 0 as ::core::ffi::c_int
                > M * *eBands.offset(lowband_offset as isize) as ::core::ffi::c_int
                    - norm_offset - N
            {
                0 as ::core::ffi::c_int
            } else {
                M * *eBands.offset(lowband_offset as isize) as ::core::ffi::c_int
                    - norm_offset - N
            };
            fold_start = lowband_offset;
            loop {
                fold_start -= 1;
                if !(M * *eBands.offset(fold_start as isize) as ::core::ffi::c_int
                    > effective_lowband + norm_offset)
                {
                    break;
                }
            }
            fold_end = lowband_offset - 1 as ::core::ffi::c_int;
            loop {
                fold_end += 1;
                if !(fold_end < i
                    && (M * *eBands.offset(fold_end as isize) as ::core::ffi::c_int)
                        < effective_lowband + norm_offset + N)
                {
                    break;
                }
            }
            y_cm = 0 as ::core::ffi::c_uint;
            x_cm = y_cm;
            fold_i = fold_start;
            loop {
                x_cm
                    |= *collapse_masks
                        .offset((fold_i * C + 0 as ::core::ffi::c_int) as isize)
                        as ::core::ffi::c_uint;
                y_cm
                    |= *collapse_masks
                        .offset((fold_i * C + C - 1 as ::core::ffi::c_int) as isize)
                        as ::core::ffi::c_uint;
                fold_i += 1;
                if !(fold_i < fold_end) {
                    break;
                }
            }
        } else {
            y_cm = (((1 as ::core::ffi::c_int) << B) - 1 as ::core::ffi::c_int)
                as ::core::ffi::c_uint;
            x_cm = y_cm;
        }
        if dual_stereo != 0 && i == intensity {
            let mut j: ::core::ffi::c_int = 0;
            dual_stereo = 0 as ::core::ffi::c_int;
            if resynth != 0 {
                j = 0 as ::core::ffi::c_int;
                while j
                    < M * *eBands.offset(i as isize) as ::core::ffi::c_int - norm_offset
                {
                    *norm.offset(j as isize) = HALF32(
                        *norm.offset(j as isize) as opus_val32
                            + *norm2.offset(j as isize) as opus_val32,
                    ) as celt_norm;
                    j += 1;
                }
            }
        }
        if dual_stereo != 0 {
            x_cm = quant_band(
                &raw mut ctx,
                X,
                N,
                b / 2 as ::core::ffi::c_int,
                B,
                if effective_lowband != -(1 as ::core::ffi::c_int) {
                    norm.offset(effective_lowband as isize)
                } else {
                    ::core::ptr::null_mut::<celt_norm>()
                },
                LM,
                if last != 0 {
                    ::core::ptr::null_mut::<celt_norm>()
                } else {
                    norm.offset(
                            (M * *eBands.offset(i as isize) as ::core::ffi::c_int)
                                as isize,
                        )
                        .offset(-(norm_offset as isize))
                },
                Q31ONE as opus_val32,
                lowband_scratch,
                x_cm as ::core::ffi::c_int,
            );
            y_cm = quant_band(
                &raw mut ctx,
                Y,
                N,
                b / 2 as ::core::ffi::c_int,
                B,
                if effective_lowband != -(1 as ::core::ffi::c_int) {
                    norm2.offset(effective_lowband as isize)
                } else {
                    ::core::ptr::null_mut::<celt_norm>()
                },
                LM,
                if last != 0 {
                    ::core::ptr::null_mut::<celt_norm>()
                } else {
                    norm2
                        .offset(
                            (M * *eBands.offset(i as isize) as ::core::ffi::c_int)
                                as isize,
                        )
                        .offset(-(norm_offset as isize))
                },
                Q31ONE as opus_val32,
                lowband_scratch,
                y_cm as ::core::ffi::c_int,
            );
        } else {
            if !Y.is_null() {
                if theta_rdo != 0 && i < intensity {
                    let mut ec_save: ec_ctx = ec_ctx {
                        buf: ::core::ptr::null_mut::<::core::ffi::c_uchar>(),
                        storage: 0,
                        end_offs: 0,
                        end_window: 0,
                        nend_bits: 0,
                        nbits_total: 0,
                        offs: 0,
                        rng: 0,
                        val: 0,
                        ext: 0,
                        rem: 0,
                        error: 0,
                    };
                    let mut ec_save2: ec_ctx = ec_ctx {
                        buf: ::core::ptr::null_mut::<::core::ffi::c_uchar>(),
                        storage: 0,
                        end_offs: 0,
                        end_window: 0,
                        nend_bits: 0,
                        nbits_total: 0,
                        offs: 0,
                        rng: 0,
                        val: 0,
                        ext: 0,
                        rem: 0,
                        error: 0,
                    };
                    let mut ctx_save: band_ctx = band_ctx {
                        encode: 0,
                        resynth: 0,
                        m: ::core::ptr::null::<OpusCustomMode>(),
                        i: 0,
                        intensity: 0,
                        spread: 0,
                        tf_change: 0,
                        ec: ::core::ptr::null_mut::<ec_ctx>(),
                        remaining_bits: 0,
                        bandE: ::core::ptr::null::<celt_ener>(),
                        seed: 0,
                        arch: 0,
                        theta_round: 0,
                        disable_inv: 0,
                        avoid_split_noise: 0,
                    };
                    let mut ctx_save2: band_ctx = band_ctx {
                        encode: 0,
                        resynth: 0,
                        m: ::core::ptr::null::<OpusCustomMode>(),
                        i: 0,
                        intensity: 0,
                        spread: 0,
                        tf_change: 0,
                        ec: ::core::ptr::null_mut::<ec_ctx>(),
                        remaining_bits: 0,
                        bandE: ::core::ptr::null::<celt_ener>(),
                        seed: 0,
                        arch: 0,
                        theta_round: 0,
                        disable_inv: 0,
                        avoid_split_noise: 0,
                    };
                    let mut dist0: opus_val32 = 0;
                    let mut dist1: opus_val32 = 0;
                    let mut cm: ::core::ffi::c_uint = 0;
                    let mut cm2: ::core::ffi::c_uint = 0;
                    let mut nstart_bytes: ::core::ffi::c_int = 0;
                    let mut nend_bytes: ::core::ffi::c_int = 0;
                    let mut save_bytes: ::core::ffi::c_int = 0;
                    let mut bytes_buf: *mut ::core::ffi::c_uchar = ::core::ptr::null_mut::<
                        ::core::ffi::c_uchar,
                    >();
                    let mut w: [opus_val16; 2] = [0; 2];
                    compute_channel_weights(
                        *bandE.offset(i as isize),
                        *bandE.offset((i + (*m).nbEBands) as isize),
                        &raw mut w as *mut opus_val16,
                    );
                    cm = x_cm | y_cm;
                    ec_save = *ec;
                    ctx_save = ctx;
                    memcpy(
                        X_save.as_mut_ptr() as *mut ::core::ffi::c_void,
                        X as *const ::core::ffi::c_void,
                        (N as size_t)
                            .wrapping_mul(::core::mem::size_of::<celt_norm>() as size_t)
                            .wrapping_add(
                                (0 as ::core::ffi::c_long
                                    * X_save.as_mut_ptr().offset_from(X) as ::core::ffi::c_long)
                                    as size_t,
                            ),
                    );
                    memcpy(
                        Y_save.as_mut_ptr() as *mut ::core::ffi::c_void,
                        Y as *const ::core::ffi::c_void,
                        (N as size_t)
                            .wrapping_mul(::core::mem::size_of::<celt_norm>() as size_t)
                            .wrapping_add(
                                (0 as ::core::ffi::c_long
                                    * Y_save.as_mut_ptr().offset_from(Y) as ::core::ffi::c_long)
                                    as size_t,
                            ),
                    );
                    ctx.theta_round = -(1 as ::core::ffi::c_int);
                    x_cm = quant_band_stereo(
                        &raw mut ctx,
                        X,
                        Y,
                        N,
                        b,
                        B,
                        if effective_lowband != -(1 as ::core::ffi::c_int) {
                            norm.offset(effective_lowband as isize)
                        } else {
                            ::core::ptr::null_mut::<celt_norm>()
                        },
                        LM,
                        if last != 0 {
                            ::core::ptr::null_mut::<celt_norm>()
                        } else {
                            norm.offset(
                                    (M * *eBands.offset(i as isize) as ::core::ffi::c_int)
                                        as isize,
                                )
                                .offset(-(norm_offset as isize))
                        },
                        lowband_scratch,
                        cm as ::core::ffi::c_int,
                    );
                    dist0 = MULT16_32_Q15(
                        w[0 as ::core::ffi::c_int as usize],
                        celt_inner_prod_norm_shift(X_save.as_mut_ptr(), X, N, arch),
                    )
                        + MULT16_32_Q15(
                            w[1 as ::core::ffi::c_int as usize],
                            celt_inner_prod_norm_shift(Y_save.as_mut_ptr(), Y, N, arch),
                        );
                    cm2 = x_cm;
                    ec_save2 = *ec;
                    ctx_save2 = ctx;
                    memcpy(
                        X_save2.as_mut_ptr() as *mut ::core::ffi::c_void,
                        X as *const ::core::ffi::c_void,
                        (N as size_t)
                            .wrapping_mul(::core::mem::size_of::<celt_norm>() as size_t)
                            .wrapping_add(
                                (0 as ::core::ffi::c_long
                                    * X_save2.as_mut_ptr().offset_from(X)
                                        as ::core::ffi::c_long) as size_t,
                            ),
                    );
                    memcpy(
                        Y_save2.as_mut_ptr() as *mut ::core::ffi::c_void,
                        Y as *const ::core::ffi::c_void,
                        (N as size_t)
                            .wrapping_mul(::core::mem::size_of::<celt_norm>() as size_t)
                            .wrapping_add(
                                (0 as ::core::ffi::c_long
                                    * Y_save2.as_mut_ptr().offset_from(Y)
                                        as ::core::ffi::c_long) as size_t,
                            ),
                    );
                    if last == 0 {
                        memcpy(
                            norm_save2.as_mut_ptr() as *mut ::core::ffi::c_void,
                            norm
                                .offset(
                                    (M * *eBands.offset(i as isize) as ::core::ffi::c_int)
                                        as isize,
                                )
                                .offset(-(norm_offset as isize))
                                as *const ::core::ffi::c_void,
                            (N as size_t)
                                .wrapping_mul(::core::mem::size_of::<celt_norm>() as size_t)
                                .wrapping_add(
                                    (0 as ::core::ffi::c_long
                                        * norm_save2
                                            .as_mut_ptr()
                                            .offset_from(
                                                norm
                                                    .offset(
                                                        (M * *eBands.offset(i as isize) as ::core::ffi::c_int)
                                                            as isize,
                                                    )
                                                    .offset(-(norm_offset as isize)),
                                            ) as ::core::ffi::c_long) as size_t,
                                ),
                        );
                    }
                    nstart_bytes = ec_save.offs as ::core::ffi::c_int;
                    nend_bytes = ec_save.storage as ::core::ffi::c_int;
                    bytes_buf = ec_save.buf.offset(nstart_bytes as isize);
                    save_bytes = nend_bytes - nstart_bytes;
                    memcpy(
                        bytes_save.as_mut_ptr() as *mut ::core::ffi::c_void,
                        bytes_buf as *const ::core::ffi::c_void,
                        (save_bytes as size_t)
                            .wrapping_mul(
                                ::core::mem::size_of::<::core::ffi::c_uchar>() as size_t,
                            )
                            .wrapping_add(
                                (0 as ::core::ffi::c_long
                                    * bytes_save.as_mut_ptr().offset_from(bytes_buf)
                                        as ::core::ffi::c_long) as size_t,
                            ),
                    );
                    *ec = ec_save;
                    ctx = ctx_save;
                    memcpy(
                        X as *mut ::core::ffi::c_void,
                        X_save.as_mut_ptr() as *const ::core::ffi::c_void,
                        (N as size_t)
                            .wrapping_mul(::core::mem::size_of::<celt_norm>() as size_t)
                            .wrapping_add(
                                (0 as ::core::ffi::c_long
                                    * X.offset_from(X_save.as_mut_ptr()) as ::core::ffi::c_long)
                                    as size_t,
                            ),
                    );
                    memcpy(
                        Y as *mut ::core::ffi::c_void,
                        Y_save.as_mut_ptr() as *const ::core::ffi::c_void,
                        (N as size_t)
                            .wrapping_mul(::core::mem::size_of::<celt_norm>() as size_t)
                            .wrapping_add(
                                (0 as ::core::ffi::c_long
                                    * Y.offset_from(Y_save.as_mut_ptr()) as ::core::ffi::c_long)
                                    as size_t,
                            ),
                    );
                    if i == start + 1 as ::core::ffi::c_int {
                        special_hybrid_folding(m, norm, norm2, start, M, dual_stereo);
                    }
                    ctx.theta_round = 1 as ::core::ffi::c_int;
                    x_cm = quant_band_stereo(
                        &raw mut ctx,
                        X,
                        Y,
                        N,
                        b,
                        B,
                        if effective_lowband != -(1 as ::core::ffi::c_int) {
                            norm.offset(effective_lowband as isize)
                        } else {
                            ::core::ptr::null_mut::<celt_norm>()
                        },
                        LM,
                        if last != 0 {
                            ::core::ptr::null_mut::<celt_norm>()
                        } else {
                            norm.offset(
                                    (M * *eBands.offset(i as isize) as ::core::ffi::c_int)
                                        as isize,
                                )
                                .offset(-(norm_offset as isize))
                        },
                        lowband_scratch,
                        cm as ::core::ffi::c_int,
                    );
                    dist1 = MULT16_32_Q15(
                        w[0 as ::core::ffi::c_int as usize],
                        celt_inner_prod_norm_shift(X_save.as_mut_ptr(), X, N, arch),
                    )
                        + MULT16_32_Q15(
                            w[1 as ::core::ffi::c_int as usize],
                            celt_inner_prod_norm_shift(Y_save.as_mut_ptr(), Y, N, arch),
                        );
                    if dist0 >= dist1 {
                        x_cm = cm2;
                        *ec = ec_save2;
                        ctx = ctx_save2;
                        memcpy(
                            X as *mut ::core::ffi::c_void,
                            X_save2.as_mut_ptr() as *const ::core::ffi::c_void,
                            (N as size_t)
                                .wrapping_mul(::core::mem::size_of::<celt_norm>() as size_t)
                                .wrapping_add(
                                    (0 as ::core::ffi::c_long
                                        * X.offset_from(X_save2.as_mut_ptr())
                                            as ::core::ffi::c_long) as size_t,
                                ),
                        );
                        memcpy(
                            Y as *mut ::core::ffi::c_void,
                            Y_save2.as_mut_ptr() as *const ::core::ffi::c_void,
                            (N as size_t)
                                .wrapping_mul(::core::mem::size_of::<celt_norm>() as size_t)
                                .wrapping_add(
                                    (0 as ::core::ffi::c_long
                                        * Y.offset_from(Y_save2.as_mut_ptr())
                                            as ::core::ffi::c_long) as size_t,
                                ),
                        );
                        if last == 0 {
                            memcpy(
                                norm
                                    .offset(
                                        (M * *eBands.offset(i as isize) as ::core::ffi::c_int)
                                            as isize,
                                    )
                                    .offset(-(norm_offset as isize))
                                    as *mut ::core::ffi::c_void,
                                norm_save2.as_mut_ptr() as *const ::core::ffi::c_void,
                                (N as size_t)
                                    .wrapping_mul(::core::mem::size_of::<celt_norm>() as size_t)
                                    .wrapping_add(
                                        (0 as ::core::ffi::c_long
                                            * norm
                                                .offset(
                                                    (M * *eBands.offset(i as isize) as ::core::ffi::c_int)
                                                        as isize,
                                                )
                                                .offset(-(norm_offset as isize))
                                                .offset_from(norm_save2.as_mut_ptr())
                                                as ::core::ffi::c_long) as size_t,
                                    ),
                            );
                        }
                        memcpy(
                            bytes_buf as *mut ::core::ffi::c_void,
                            bytes_save.as_mut_ptr() as *const ::core::ffi::c_void,
                            (save_bytes as size_t)
                                .wrapping_mul(
                                    ::core::mem::size_of::<::core::ffi::c_uchar>() as size_t,
                                )
                                .wrapping_add(
                                    (0 as ::core::ffi::c_long
                                        * bytes_buf.offset_from(bytes_save.as_mut_ptr())
                                            as ::core::ffi::c_long) as size_t,
                                ),
                        );
                    }
                } else {
                    ctx.theta_round = 0 as ::core::ffi::c_int;
                    x_cm = quant_band_stereo(
                        &raw mut ctx,
                        X,
                        Y,
                        N,
                        b,
                        B,
                        if effective_lowband != -(1 as ::core::ffi::c_int) {
                            norm.offset(effective_lowband as isize)
                        } else {
                            ::core::ptr::null_mut::<celt_norm>()
                        },
                        LM,
                        if last != 0 {
                            ::core::ptr::null_mut::<celt_norm>()
                        } else {
                            norm.offset(
                                    (M * *eBands.offset(i as isize) as ::core::ffi::c_int)
                                        as isize,
                                )
                                .offset(-(norm_offset as isize))
                        },
                        lowband_scratch,
                        (x_cm | y_cm) as ::core::ffi::c_int,
                    );
                }
            } else {
                x_cm = quant_band(
                    &raw mut ctx,
                    X,
                    N,
                    b,
                    B,
                    if effective_lowband != -(1 as ::core::ffi::c_int) {
                        norm.offset(effective_lowband as isize)
                    } else {
                        ::core::ptr::null_mut::<celt_norm>()
                    },
                    LM,
                    if last != 0 {
                        ::core::ptr::null_mut::<celt_norm>()
                    } else {
                        norm.offset(
                                (M * *eBands.offset(i as isize) as ::core::ffi::c_int)
                                    as isize,
                            )
                            .offset(-(norm_offset as isize))
                    },
                    Q31ONE as opus_val32,
                    lowband_scratch,
                    (x_cm | y_cm) as ::core::ffi::c_int,
                );
            }
            y_cm = x_cm;
        }
        *collapse_masks.offset((i * C + 0 as ::core::ffi::c_int) as isize) = x_cm
            as ::core::ffi::c_uchar;
        *collapse_masks.offset((i * C + C - 1 as ::core::ffi::c_int) as isize) = y_cm
            as ::core::ffi::c_uchar;
        balance = (balance as ::core::ffi::c_int
            + (*pulses.offset(i as isize) as opus_int32 + tell) as ::core::ffi::c_int)
            as opus_int32;
        update_lowband = (b > N << BITRES) as ::core::ffi::c_int;
        ctx.avoid_split_noise = 0 as ::core::ffi::c_int;
        i += 1;
    }
    *seed = ctx.seed;
}
