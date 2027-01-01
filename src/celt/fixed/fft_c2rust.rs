pub type celt_coef = opus_val16;
pub type opus_int64 = int64_t;
pub type opus_val32 = opus_int32;
pub type opus_int32 = int32_t;
pub type opus_val16 = opus_int16;
pub type size_t = usize;
pub type int64_t = __int64_t;
pub type int32_t = __int32_t;
pub type opus_int16 = int16_t;
pub type __int64_t = i64;
pub type __int32_t = i32;
pub type int16_t = __int16_t;
pub type __int16_t = i16;
#[derive(Copy, Clone)]
#[repr(C)]
pub struct kiss_fft_cpx {
    pub r: opus_int32,
    pub i: opus_int32,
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
pub struct kiss_twiddle_cpx_Inner {
    pub r: celt_coef,
    pub i: celt_coef,
}
#[derive(Copy, Clone)]
#[repr(C)]
pub struct arch_fft_state {
    pub is_supported: ::core::ffi::c_int,
    pub priv_0: *mut ::core::ffi::c_void,
}
unsafe extern "C" fn kf_bfly2(
    mut Fout: *mut kiss_fft_cpx,
    mut m: ::core::ffi::c_int,
    mut N: ::core::ffi::c_int,
) {
    let mut Fout2: *mut kiss_fft_cpx = ::core::ptr::null_mut::<kiss_fft_cpx>();
    let mut i: ::core::ffi::c_int = 0;
    let mut tw: celt_coef = 0;
    tw = (0.5f64
        + (0.7071067812f32
            * ((1 as ::core::ffi::c_int as opus_int64)
                << 16 as ::core::ffi::c_int - 1 as ::core::ffi::c_int)
                as ::core::ffi::c_float) as ::core::ffi::c_double) as opus_val32
        as celt_coef;
    i = 0 as ::core::ffi::c_int;
    while i < N {
        let mut t: kiss_fft_cpx = kiss_fft_cpx { r: 0, i: 0 };
        Fout2 = Fout.offset(4 as ::core::ffi::c_int as isize);
        t = *Fout2.offset(0 as ::core::ffi::c_int as isize);
        (*Fout2.offset(0 as ::core::ffi::c_int as isize)).r = SUB32_ovflw(
            (*Fout.offset(0 as ::core::ffi::c_int as isize)).r as opus_val32,
            t.r as opus_val32,
        ) as opus_int32;
        (*Fout2.offset(0 as ::core::ffi::c_int as isize)).i = SUB32_ovflw(
            (*Fout.offset(0 as ::core::ffi::c_int as isize)).i as opus_val32,
            t.i as opus_val32,
        ) as opus_int32;
        (*Fout.offset(0 as ::core::ffi::c_int as isize)).r = ADD32_ovflw(
            (*Fout.offset(0 as ::core::ffi::c_int as isize)).r as opus_val32,
            t.r as opus_val32,
        ) as opus_int32;
        (*Fout.offset(0 as ::core::ffi::c_int as isize)).i = ADD32_ovflw(
            (*Fout.offset(0 as ::core::ffi::c_int as isize)).i as opus_val32,
            t.i as opus_val32,
        ) as opus_int32;
        t.r = MULT16_32_Q15(
            tw as opus_val16,
            ADD32_ovflw(
                (*Fout2.offset(1 as ::core::ffi::c_int as isize)).r as opus_val32,
                (*Fout2.offset(1 as ::core::ffi::c_int as isize)).i as opus_val32,
            ),
        ) as opus_int32;
        t.i = MULT16_32_Q15(
            tw as opus_val16,
            SUB32_ovflw(
                (*Fout2.offset(1 as ::core::ffi::c_int as isize)).i as opus_val32,
                (*Fout2.offset(1 as ::core::ffi::c_int as isize)).r as opus_val32,
            ),
        ) as opus_int32;
        (*Fout2.offset(1 as ::core::ffi::c_int as isize)).r = SUB32_ovflw(
            (*Fout.offset(1 as ::core::ffi::c_int as isize)).r as opus_val32,
            t.r as opus_val32,
        ) as opus_int32;
        (*Fout2.offset(1 as ::core::ffi::c_int as isize)).i = SUB32_ovflw(
            (*Fout.offset(1 as ::core::ffi::c_int as isize)).i as opus_val32,
            t.i as opus_val32,
        ) as opus_int32;
        (*Fout.offset(1 as ::core::ffi::c_int as isize)).r = ADD32_ovflw(
            (*Fout.offset(1 as ::core::ffi::c_int as isize)).r as opus_val32,
            t.r as opus_val32,
        ) as opus_int32;
        (*Fout.offset(1 as ::core::ffi::c_int as isize)).i = ADD32_ovflw(
            (*Fout.offset(1 as ::core::ffi::c_int as isize)).i as opus_val32,
            t.i as opus_val32,
        ) as opus_int32;
        t.r = (*Fout2.offset(2 as ::core::ffi::c_int as isize)).i;
        t.i = NEG32_ovflw(
            (*Fout2.offset(2 as ::core::ffi::c_int as isize)).r as opus_val32,
        ) as opus_int32;
        (*Fout2.offset(2 as ::core::ffi::c_int as isize)).r = SUB32_ovflw(
            (*Fout.offset(2 as ::core::ffi::c_int as isize)).r as opus_val32,
            t.r as opus_val32,
        ) as opus_int32;
        (*Fout2.offset(2 as ::core::ffi::c_int as isize)).i = SUB32_ovflw(
            (*Fout.offset(2 as ::core::ffi::c_int as isize)).i as opus_val32,
            t.i as opus_val32,
        ) as opus_int32;
        (*Fout.offset(2 as ::core::ffi::c_int as isize)).r = ADD32_ovflw(
            (*Fout.offset(2 as ::core::ffi::c_int as isize)).r as opus_val32,
            t.r as opus_val32,
        ) as opus_int32;
        (*Fout.offset(2 as ::core::ffi::c_int as isize)).i = ADD32_ovflw(
            (*Fout.offset(2 as ::core::ffi::c_int as isize)).i as opus_val32,
            t.i as opus_val32,
        ) as opus_int32;
        t.r = MULT16_32_Q15(
            tw as opus_val16,
            SUB32_ovflw(
                (*Fout2.offset(3 as ::core::ffi::c_int as isize)).i as opus_val32,
                (*Fout2.offset(3 as ::core::ffi::c_int as isize)).r as opus_val32,
            ),
        ) as opus_int32;
        t.i = MULT16_32_Q15(
            tw as opus_val16,
            NEG32_ovflw(
                ADD32_ovflw(
                    (*Fout2.offset(3 as ::core::ffi::c_int as isize)).i as opus_val32,
                    (*Fout2.offset(3 as ::core::ffi::c_int as isize)).r as opus_val32,
                ),
            ),
        ) as opus_int32;
        (*Fout2.offset(3 as ::core::ffi::c_int as isize)).r = SUB32_ovflw(
            (*Fout.offset(3 as ::core::ffi::c_int as isize)).r as opus_val32,
            t.r as opus_val32,
        ) as opus_int32;
        (*Fout2.offset(3 as ::core::ffi::c_int as isize)).i = SUB32_ovflw(
            (*Fout.offset(3 as ::core::ffi::c_int as isize)).i as opus_val32,
            t.i as opus_val32,
        ) as opus_int32;
        (*Fout.offset(3 as ::core::ffi::c_int as isize)).r = ADD32_ovflw(
            (*Fout.offset(3 as ::core::ffi::c_int as isize)).r as opus_val32,
            t.r as opus_val32,
        ) as opus_int32;
        (*Fout.offset(3 as ::core::ffi::c_int as isize)).i = ADD32_ovflw(
            (*Fout.offset(3 as ::core::ffi::c_int as isize)).i as opus_val32,
            t.i as opus_val32,
        ) as opus_int32;
        Fout = Fout.offset(8 as ::core::ffi::c_int as isize);
        i += 1;
    }
}
unsafe extern "C" fn kf_bfly4(
    mut Fout: *mut kiss_fft_cpx,
    fstride: size_t,
    mut st: *const kiss_fft_state,
    mut m: ::core::ffi::c_int,
    mut N: ::core::ffi::c_int,
    mut mm: ::core::ffi::c_int,
) {
    let mut i: ::core::ffi::c_int = 0;
    if m == 1 as ::core::ffi::c_int {
        i = 0 as ::core::ffi::c_int;
        while i < N {
            let mut scratch0: kiss_fft_cpx = kiss_fft_cpx { r: 0, i: 0 };
            let mut scratch1: kiss_fft_cpx = kiss_fft_cpx { r: 0, i: 0 };
            scratch0.r = SUB32_ovflw(
                (*Fout).r as opus_val32,
                (*Fout.offset(2 as ::core::ffi::c_int as isize)).r as opus_val32,
            ) as opus_int32;
            scratch0.i = SUB32_ovflw(
                (*Fout).i as opus_val32,
                (*Fout.offset(2 as ::core::ffi::c_int as isize)).i as opus_val32,
            ) as opus_int32;
            (*Fout).r = ADD32_ovflw(
                (*Fout).r as opus_val32,
                (*Fout.offset(2 as ::core::ffi::c_int as isize)).r as opus_val32,
            ) as opus_int32;
            (*Fout).i = ADD32_ovflw(
                (*Fout).i as opus_val32,
                (*Fout.offset(2 as ::core::ffi::c_int as isize)).i as opus_val32,
            ) as opus_int32;
            scratch1.r = ADD32_ovflw(
                (*Fout.offset(1 as ::core::ffi::c_int as isize)).r as opus_val32,
                (*Fout.offset(3 as ::core::ffi::c_int as isize)).r as opus_val32,
            ) as opus_int32;
            scratch1.i = ADD32_ovflw(
                (*Fout.offset(1 as ::core::ffi::c_int as isize)).i as opus_val32,
                (*Fout.offset(3 as ::core::ffi::c_int as isize)).i as opus_val32,
            ) as opus_int32;
            (*Fout.offset(2 as ::core::ffi::c_int as isize)).r = SUB32_ovflw(
                (*Fout).r as opus_val32,
                scratch1.r as opus_val32,
            ) as opus_int32;
            (*Fout.offset(2 as ::core::ffi::c_int as isize)).i = SUB32_ovflw(
                (*Fout).i as opus_val32,
                scratch1.i as opus_val32,
            ) as opus_int32;
            (*Fout).r = ADD32_ovflw((*Fout).r as opus_val32, scratch1.r as opus_val32)
                as opus_int32;
            (*Fout).i = ADD32_ovflw((*Fout).i as opus_val32, scratch1.i as opus_val32)
                as opus_int32;
            scratch1.r = SUB32_ovflw(
                (*Fout.offset(1 as ::core::ffi::c_int as isize)).r as opus_val32,
                (*Fout.offset(3 as ::core::ffi::c_int as isize)).r as opus_val32,
            ) as opus_int32;
            scratch1.i = SUB32_ovflw(
                (*Fout.offset(1 as ::core::ffi::c_int as isize)).i as opus_val32,
                (*Fout.offset(3 as ::core::ffi::c_int as isize)).i as opus_val32,
            ) as opus_int32;
            (*Fout.offset(1 as ::core::ffi::c_int as isize)).r = ADD32_ovflw(
                scratch0.r as opus_val32,
                scratch1.i as opus_val32,
            ) as opus_int32;
            (*Fout.offset(1 as ::core::ffi::c_int as isize)).i = SUB32_ovflw(
                scratch0.i as opus_val32,
                scratch1.r as opus_val32,
            ) as opus_int32;
            (*Fout.offset(3 as ::core::ffi::c_int as isize)).r = SUB32_ovflw(
                scratch0.r as opus_val32,
                scratch1.i as opus_val32,
            ) as opus_int32;
            (*Fout.offset(3 as ::core::ffi::c_int as isize)).i = ADD32_ovflw(
                scratch0.i as opus_val32,
                scratch1.r as opus_val32,
            ) as opus_int32;
            Fout = Fout.offset(4 as ::core::ffi::c_int as isize);
            i += 1;
        }
    } else {
        let mut j: ::core::ffi::c_int = 0;
        let mut scratch: [kiss_fft_cpx; 6] = [kiss_fft_cpx { r: 0, i: 0 }; 6];
        let mut tw1: *const kiss_twiddle_cpx = ::core::ptr::null::<kiss_twiddle_cpx>();
        let mut tw2: *const kiss_twiddle_cpx = ::core::ptr::null::<kiss_twiddle_cpx>();
        let mut tw3: *const kiss_twiddle_cpx = ::core::ptr::null::<kiss_twiddle_cpx>();
        let m2: ::core::ffi::c_int = 2 as ::core::ffi::c_int * m;
        let m3: ::core::ffi::c_int = 3 as ::core::ffi::c_int * m;
        let mut Fout_beg: *mut kiss_fft_cpx = Fout;
        i = 0 as ::core::ffi::c_int;
        while i < N {
            Fout = Fout_beg.offset((i * mm) as isize);
            tw1 = (*st).twiddles;
            tw2 = tw1;
            tw3 = tw2;
            j = 0 as ::core::ffi::c_int;
            while j < m {
                scratch[0 as ::core::ffi::c_int as usize].r = SUB32_ovflw(
                    MULT16_32_Q15(
                        (*tw1).0.r as opus_val16,
                        (*Fout.offset(m as isize)).r as opus_val32,
                    ),
                    MULT16_32_Q15(
                        (*tw1).0.i as opus_val16,
                        (*Fout.offset(m as isize)).i as opus_val32,
                    ),
                ) as opus_int32;
                scratch[0 as ::core::ffi::c_int as usize].i = ADD32_ovflw(
                    MULT16_32_Q15(
                        (*tw1).0.i as opus_val16,
                        (*Fout.offset(m as isize)).r as opus_val32,
                    ),
                    MULT16_32_Q15(
                        (*tw1).0.r as opus_val16,
                        (*Fout.offset(m as isize)).i as opus_val32,
                    ),
                ) as opus_int32;
                scratch[1 as ::core::ffi::c_int as usize].r = SUB32_ovflw(
                    MULT16_32_Q15(
                        (*tw2).0.r as opus_val16,
                        (*Fout.offset(m2 as isize)).r as opus_val32,
                    ),
                    MULT16_32_Q15(
                        (*tw2).0.i as opus_val16,
                        (*Fout.offset(m2 as isize)).i as opus_val32,
                    ),
                ) as opus_int32;
                scratch[1 as ::core::ffi::c_int as usize].i = ADD32_ovflw(
                    MULT16_32_Q15(
                        (*tw2).0.i as opus_val16,
                        (*Fout.offset(m2 as isize)).r as opus_val32,
                    ),
                    MULT16_32_Q15(
                        (*tw2).0.r as opus_val16,
                        (*Fout.offset(m2 as isize)).i as opus_val32,
                    ),
                ) as opus_int32;
                scratch[2 as ::core::ffi::c_int as usize].r = SUB32_ovflw(
                    MULT16_32_Q15(
                        (*tw3).0.r as opus_val16,
                        (*Fout.offset(m3 as isize)).r as opus_val32,
                    ),
                    MULT16_32_Q15(
                        (*tw3).0.i as opus_val16,
                        (*Fout.offset(m3 as isize)).i as opus_val32,
                    ),
                ) as opus_int32;
                scratch[2 as ::core::ffi::c_int as usize].i = ADD32_ovflw(
                    MULT16_32_Q15(
                        (*tw3).0.i as opus_val16,
                        (*Fout.offset(m3 as isize)).r as opus_val32,
                    ),
                    MULT16_32_Q15(
                        (*tw3).0.r as opus_val16,
                        (*Fout.offset(m3 as isize)).i as opus_val32,
                    ),
                ) as opus_int32;
                scratch[5 as ::core::ffi::c_int as usize].r = SUB32_ovflw(
                    (*Fout).r as opus_val32,
                    scratch[1 as ::core::ffi::c_int as usize].r as opus_val32,
                ) as opus_int32;
                scratch[5 as ::core::ffi::c_int as usize].i = SUB32_ovflw(
                    (*Fout).i as opus_val32,
                    scratch[1 as ::core::ffi::c_int as usize].i as opus_val32,
                ) as opus_int32;
                (*Fout).r = ADD32_ovflw(
                    (*Fout).r as opus_val32,
                    scratch[1 as ::core::ffi::c_int as usize].r as opus_val32,
                ) as opus_int32;
                (*Fout).i = ADD32_ovflw(
                    (*Fout).i as opus_val32,
                    scratch[1 as ::core::ffi::c_int as usize].i as opus_val32,
                ) as opus_int32;
                scratch[3 as ::core::ffi::c_int as usize].r = ADD32_ovflw(
                    scratch[0 as ::core::ffi::c_int as usize].r as opus_val32,
                    scratch[2 as ::core::ffi::c_int as usize].r as opus_val32,
                ) as opus_int32;
                scratch[3 as ::core::ffi::c_int as usize].i = ADD32_ovflw(
                    scratch[0 as ::core::ffi::c_int as usize].i as opus_val32,
                    scratch[2 as ::core::ffi::c_int as usize].i as opus_val32,
                ) as opus_int32;
                scratch[4 as ::core::ffi::c_int as usize].r = SUB32_ovflw(
                    scratch[0 as ::core::ffi::c_int as usize].r as opus_val32,
                    scratch[2 as ::core::ffi::c_int as usize].r as opus_val32,
                ) as opus_int32;
                scratch[4 as ::core::ffi::c_int as usize].i = SUB32_ovflw(
                    scratch[0 as ::core::ffi::c_int as usize].i as opus_val32,
                    scratch[2 as ::core::ffi::c_int as usize].i as opus_val32,
                ) as opus_int32;
                (*Fout.offset(m2 as isize)).r = SUB32_ovflw(
                    (*Fout).r as opus_val32,
                    scratch[3 as ::core::ffi::c_int as usize].r as opus_val32,
                ) as opus_int32;
                (*Fout.offset(m2 as isize)).i = SUB32_ovflw(
                    (*Fout).i as opus_val32,
                    scratch[3 as ::core::ffi::c_int as usize].i as opus_val32,
                ) as opus_int32;
                tw1 = tw1.offset(fstride as isize);
                tw2 = tw2.offset(fstride.wrapping_mul(2 as size_t) as isize);
                tw3 = tw3.offset(fstride.wrapping_mul(3 as size_t) as isize);
                (*Fout).r = ADD32_ovflw(
                    (*Fout).r as opus_val32,
                    scratch[3 as ::core::ffi::c_int as usize].r as opus_val32,
                ) as opus_int32;
                (*Fout).i = ADD32_ovflw(
                    (*Fout).i as opus_val32,
                    scratch[3 as ::core::ffi::c_int as usize].i as opus_val32,
                ) as opus_int32;
                (*Fout.offset(m as isize)).r = ADD32_ovflw(
                    scratch[5 as ::core::ffi::c_int as usize].r as opus_val32,
                    scratch[4 as ::core::ffi::c_int as usize].i as opus_val32,
                ) as opus_int32;
                (*Fout.offset(m as isize)).i = SUB32_ovflw(
                    scratch[5 as ::core::ffi::c_int as usize].i as opus_val32,
                    scratch[4 as ::core::ffi::c_int as usize].r as opus_val32,
                ) as opus_int32;
                (*Fout.offset(m3 as isize)).r = SUB32_ovflw(
                    scratch[5 as ::core::ffi::c_int as usize].r as opus_val32,
                    scratch[4 as ::core::ffi::c_int as usize].i as opus_val32,
                ) as opus_int32;
                (*Fout.offset(m3 as isize)).i = ADD32_ovflw(
                    scratch[5 as ::core::ffi::c_int as usize].i as opus_val32,
                    scratch[4 as ::core::ffi::c_int as usize].r as opus_val32,
                ) as opus_int32;
                Fout = Fout.offset(1);
                j += 1;
            }
            i += 1;
        }
    };
}
unsafe extern "C" fn kf_bfly3(
    mut Fout: *mut kiss_fft_cpx,
    fstride: size_t,
    mut st: *const kiss_fft_state,
    mut m: ::core::ffi::c_int,
    mut N: ::core::ffi::c_int,
    mut mm: ::core::ffi::c_int,
) {
    let mut i: ::core::ffi::c_int = 0;
    let mut k: size_t = 0;
    let m2: size_t = (2 as ::core::ffi::c_int * m) as size_t;
    let mut tw1: *const kiss_twiddle_cpx = ::core::ptr::null::<kiss_twiddle_cpx>();
    let mut tw2: *const kiss_twiddle_cpx = ::core::ptr::null::<kiss_twiddle_cpx>();
    let mut scratch: [kiss_fft_cpx; 5] = [kiss_fft_cpx { r: 0, i: 0 }; 5];
    let mut epi3: kiss_twiddle_cpx = kiss_twiddle_cpx(kiss_twiddle_cpx_Inner {
        r: 0,
        i: 0,
    });
    let mut Fout_beg: *mut kiss_fft_cpx = Fout;
    epi3.0.i = -((0.5f64
        + (0.86602540f32
            * ((1 as ::core::ffi::c_int as opus_int64)
                << 16 as ::core::ffi::c_int - 1 as ::core::ffi::c_int)
                as ::core::ffi::c_float) as ::core::ffi::c_double) as opus_val32)
        as celt_coef;
    i = 0 as ::core::ffi::c_int;
    while i < N {
        Fout = Fout_beg.offset((i * mm) as isize);
        tw2 = (*st).twiddles;
        tw1 = tw2;
        k = m as size_t;
        loop {
            scratch[1 as ::core::ffi::c_int as usize].r = SUB32_ovflw(
                MULT16_32_Q15(
                    (*tw1).0.r as opus_val16,
                    (*Fout.offset(m as isize)).r as opus_val32,
                ),
                MULT16_32_Q15(
                    (*tw1).0.i as opus_val16,
                    (*Fout.offset(m as isize)).i as opus_val32,
                ),
            ) as opus_int32;
            scratch[1 as ::core::ffi::c_int as usize].i = ADD32_ovflw(
                MULT16_32_Q15(
                    (*tw1).0.i as opus_val16,
                    (*Fout.offset(m as isize)).r as opus_val32,
                ),
                MULT16_32_Q15(
                    (*tw1).0.r as opus_val16,
                    (*Fout.offset(m as isize)).i as opus_val32,
                ),
            ) as opus_int32;
            scratch[2 as ::core::ffi::c_int as usize].r = SUB32_ovflw(
                MULT16_32_Q15(
                    (*tw2).0.r as opus_val16,
                    (*Fout.offset(m2 as isize)).r as opus_val32,
                ),
                MULT16_32_Q15(
                    (*tw2).0.i as opus_val16,
                    (*Fout.offset(m2 as isize)).i as opus_val32,
                ),
            ) as opus_int32;
            scratch[2 as ::core::ffi::c_int as usize].i = ADD32_ovflw(
                MULT16_32_Q15(
                    (*tw2).0.i as opus_val16,
                    (*Fout.offset(m2 as isize)).r as opus_val32,
                ),
                MULT16_32_Q15(
                    (*tw2).0.r as opus_val16,
                    (*Fout.offset(m2 as isize)).i as opus_val32,
                ),
            ) as opus_int32;
            scratch[3 as ::core::ffi::c_int as usize].r = ADD32_ovflw(
                scratch[1 as ::core::ffi::c_int as usize].r as opus_val32,
                scratch[2 as ::core::ffi::c_int as usize].r as opus_val32,
            ) as opus_int32;
            scratch[3 as ::core::ffi::c_int as usize].i = ADD32_ovflw(
                scratch[1 as ::core::ffi::c_int as usize].i as opus_val32,
                scratch[2 as ::core::ffi::c_int as usize].i as opus_val32,
            ) as opus_int32;
            scratch[0 as ::core::ffi::c_int as usize].r = SUB32_ovflw(
                scratch[1 as ::core::ffi::c_int as usize].r as opus_val32,
                scratch[2 as ::core::ffi::c_int as usize].r as opus_val32,
            ) as opus_int32;
            scratch[0 as ::core::ffi::c_int as usize].i = SUB32_ovflw(
                scratch[1 as ::core::ffi::c_int as usize].i as opus_val32,
                scratch[2 as ::core::ffi::c_int as usize].i as opus_val32,
            ) as opus_int32;
            tw1 = tw1.offset(fstride as isize);
            tw2 = tw2.offset(fstride.wrapping_mul(2 as size_t) as isize);
            (*Fout.offset(m as isize)).r = SUB32_ovflw(
                (*Fout).r as opus_val32,
                scratch[3 as ::core::ffi::c_int as usize].r as opus_val32
                    >> 1 as ::core::ffi::c_int,
            ) as opus_int32;
            (*Fout.offset(m as isize)).i = SUB32_ovflw(
                (*Fout).i as opus_val32,
                scratch[3 as ::core::ffi::c_int as usize].i as opus_val32
                    >> 1 as ::core::ffi::c_int,
            ) as opus_int32;
            scratch[0 as ::core::ffi::c_int as usize].r = MULT16_32_Q15(
                epi3.0.i as opus_val16,
                scratch[0 as ::core::ffi::c_int as usize].r as opus_val32,
            ) as opus_int32;
            scratch[0 as ::core::ffi::c_int as usize].i = MULT16_32_Q15(
                epi3.0.i as opus_val16,
                scratch[0 as ::core::ffi::c_int as usize].i as opus_val32,
            ) as opus_int32;
            (*Fout).r = ADD32_ovflw(
                (*Fout).r as opus_val32,
                scratch[3 as ::core::ffi::c_int as usize].r as opus_val32,
            ) as opus_int32;
            (*Fout).i = ADD32_ovflw(
                (*Fout).i as opus_val32,
                scratch[3 as ::core::ffi::c_int as usize].i as opus_val32,
            ) as opus_int32;
            (*Fout.offset(m2 as isize)).r = ADD32_ovflw(
                (*Fout.offset(m as isize)).r as opus_val32,
                scratch[0 as ::core::ffi::c_int as usize].i as opus_val32,
            ) as opus_int32;
            (*Fout.offset(m2 as isize)).i = SUB32_ovflw(
                (*Fout.offset(m as isize)).i as opus_val32,
                scratch[0 as ::core::ffi::c_int as usize].r as opus_val32,
            ) as opus_int32;
            (*Fout.offset(m as isize)).r = SUB32_ovflw(
                (*Fout.offset(m as isize)).r as opus_val32,
                scratch[0 as ::core::ffi::c_int as usize].i as opus_val32,
            ) as opus_int32;
            (*Fout.offset(m as isize)).i = ADD32_ovflw(
                (*Fout.offset(m as isize)).i as opus_val32,
                scratch[0 as ::core::ffi::c_int as usize].r as opus_val32,
            ) as opus_int32;
            Fout = Fout.offset(1);
            k = k.wrapping_sub(1);
            if !(k != 0) {
                break;
            }
        }
        i += 1;
    }
}
unsafe extern "C" fn kf_bfly5(
    mut Fout: *mut kiss_fft_cpx,
    fstride: size_t,
    mut st: *const kiss_fft_state,
    mut m: ::core::ffi::c_int,
    mut N: ::core::ffi::c_int,
    mut mm: ::core::ffi::c_int,
) {
    let mut Fout0: *mut kiss_fft_cpx = ::core::ptr::null_mut::<kiss_fft_cpx>();
    let mut Fout1: *mut kiss_fft_cpx = ::core::ptr::null_mut::<kiss_fft_cpx>();
    let mut Fout2: *mut kiss_fft_cpx = ::core::ptr::null_mut::<kiss_fft_cpx>();
    let mut Fout3: *mut kiss_fft_cpx = ::core::ptr::null_mut::<kiss_fft_cpx>();
    let mut Fout4: *mut kiss_fft_cpx = ::core::ptr::null_mut::<kiss_fft_cpx>();
    let mut i: ::core::ffi::c_int = 0;
    let mut u: ::core::ffi::c_int = 0;
    let mut scratch: [kiss_fft_cpx; 13] = [kiss_fft_cpx { r: 0, i: 0 }; 13];
    let mut tw: *const kiss_twiddle_cpx = ::core::ptr::null::<kiss_twiddle_cpx>();
    let mut ya: kiss_twiddle_cpx = kiss_twiddle_cpx(kiss_twiddle_cpx_Inner {
        r: 0,
        i: 0,
    });
    let mut yb: kiss_twiddle_cpx = kiss_twiddle_cpx(kiss_twiddle_cpx_Inner {
        r: 0,
        i: 0,
    });
    let mut Fout_beg: *mut kiss_fft_cpx = Fout;
    ya.0.r = (0.5f64
        + (0.30901699f32
            * ((1 as ::core::ffi::c_int as opus_int64)
                << 16 as ::core::ffi::c_int - 1 as ::core::ffi::c_int)
                as ::core::ffi::c_float) as ::core::ffi::c_double) as opus_val32
        as celt_coef;
    ya.0.i = -((0.5f64
        + (0.95105652f32
            * ((1 as ::core::ffi::c_int as opus_int64)
                << 16 as ::core::ffi::c_int - 1 as ::core::ffi::c_int)
                as ::core::ffi::c_float) as ::core::ffi::c_double) as opus_val32)
        as celt_coef;
    yb.0.r = -((0.5f64
        + (0.80901699f32
            * ((1 as ::core::ffi::c_int as opus_int64)
                << 16 as ::core::ffi::c_int - 1 as ::core::ffi::c_int)
                as ::core::ffi::c_float) as ::core::ffi::c_double) as opus_val32)
        as celt_coef;
    yb.0.i = -((0.5f64
        + (0.58778525f32
            * ((1 as ::core::ffi::c_int as opus_int64)
                << 16 as ::core::ffi::c_int - 1 as ::core::ffi::c_int)
                as ::core::ffi::c_float) as ::core::ffi::c_double) as opus_val32)
        as celt_coef;
    tw = (*st).twiddles;
    i = 0 as ::core::ffi::c_int;
    while i < N {
        Fout = Fout_beg.offset((i * mm) as isize);
        Fout0 = Fout;
        Fout1 = Fout0.offset(m as isize);
        Fout2 = Fout0.offset((2 as ::core::ffi::c_int * m) as isize);
        Fout3 = Fout0.offset((3 as ::core::ffi::c_int * m) as isize);
        Fout4 = Fout0.offset((4 as ::core::ffi::c_int * m) as isize);
        u = 0 as ::core::ffi::c_int;
        while u < m {
            scratch[0 as ::core::ffi::c_int as usize] = *Fout0;
            scratch[1 as ::core::ffi::c_int as usize].r = SUB32_ovflw(
                MULT16_32_Q15(
                    (*tw.offset((u as size_t).wrapping_mul(fstride) as isize)).0.r
                        as opus_val16,
                    (*Fout1).r as opus_val32,
                ),
                MULT16_32_Q15(
                    (*tw.offset((u as size_t).wrapping_mul(fstride) as isize)).0.i
                        as opus_val16,
                    (*Fout1).i as opus_val32,
                ),
            ) as opus_int32;
            scratch[1 as ::core::ffi::c_int as usize].i = ADD32_ovflw(
                MULT16_32_Q15(
                    (*tw.offset((u as size_t).wrapping_mul(fstride) as isize)).0.i
                        as opus_val16,
                    (*Fout1).r as opus_val32,
                ),
                MULT16_32_Q15(
                    (*tw.offset((u as size_t).wrapping_mul(fstride) as isize)).0.r
                        as opus_val16,
                    (*Fout1).i as opus_val32,
                ),
            ) as opus_int32;
            scratch[2 as ::core::ffi::c_int as usize].r = SUB32_ovflw(
                MULT16_32_Q15(
                    (*tw
                        .offset(
                            ((2 as ::core::ffi::c_int * u) as size_t)
                                .wrapping_mul(fstride) as isize,
                        ))
                        .0
                        .r as opus_val16,
                    (*Fout2).r as opus_val32,
                ),
                MULT16_32_Q15(
                    (*tw
                        .offset(
                            ((2 as ::core::ffi::c_int * u) as size_t)
                                .wrapping_mul(fstride) as isize,
                        ))
                        .0
                        .i as opus_val16,
                    (*Fout2).i as opus_val32,
                ),
            ) as opus_int32;
            scratch[2 as ::core::ffi::c_int as usize].i = ADD32_ovflw(
                MULT16_32_Q15(
                    (*tw
                        .offset(
                            ((2 as ::core::ffi::c_int * u) as size_t)
                                .wrapping_mul(fstride) as isize,
                        ))
                        .0
                        .i as opus_val16,
                    (*Fout2).r as opus_val32,
                ),
                MULT16_32_Q15(
                    (*tw
                        .offset(
                            ((2 as ::core::ffi::c_int * u) as size_t)
                                .wrapping_mul(fstride) as isize,
                        ))
                        .0
                        .r as opus_val16,
                    (*Fout2).i as opus_val32,
                ),
            ) as opus_int32;
            scratch[3 as ::core::ffi::c_int as usize].r = SUB32_ovflw(
                MULT16_32_Q15(
                    (*tw
                        .offset(
                            ((3 as ::core::ffi::c_int * u) as size_t)
                                .wrapping_mul(fstride) as isize,
                        ))
                        .0
                        .r as opus_val16,
                    (*Fout3).r as opus_val32,
                ),
                MULT16_32_Q15(
                    (*tw
                        .offset(
                            ((3 as ::core::ffi::c_int * u) as size_t)
                                .wrapping_mul(fstride) as isize,
                        ))
                        .0
                        .i as opus_val16,
                    (*Fout3).i as opus_val32,
                ),
            ) as opus_int32;
            scratch[3 as ::core::ffi::c_int as usize].i = ADD32_ovflw(
                MULT16_32_Q15(
                    (*tw
                        .offset(
                            ((3 as ::core::ffi::c_int * u) as size_t)
                                .wrapping_mul(fstride) as isize,
                        ))
                        .0
                        .i as opus_val16,
                    (*Fout3).r as opus_val32,
                ),
                MULT16_32_Q15(
                    (*tw
                        .offset(
                            ((3 as ::core::ffi::c_int * u) as size_t)
                                .wrapping_mul(fstride) as isize,
                        ))
                        .0
                        .r as opus_val16,
                    (*Fout3).i as opus_val32,
                ),
            ) as opus_int32;
            scratch[4 as ::core::ffi::c_int as usize].r = SUB32_ovflw(
                MULT16_32_Q15(
                    (*tw
                        .offset(
                            ((4 as ::core::ffi::c_int * u) as size_t)
                                .wrapping_mul(fstride) as isize,
                        ))
                        .0
                        .r as opus_val16,
                    (*Fout4).r as opus_val32,
                ),
                MULT16_32_Q15(
                    (*tw
                        .offset(
                            ((4 as ::core::ffi::c_int * u) as size_t)
                                .wrapping_mul(fstride) as isize,
                        ))
                        .0
                        .i as opus_val16,
                    (*Fout4).i as opus_val32,
                ),
            ) as opus_int32;
            scratch[4 as ::core::ffi::c_int as usize].i = ADD32_ovflw(
                MULT16_32_Q15(
                    (*tw
                        .offset(
                            ((4 as ::core::ffi::c_int * u) as size_t)
                                .wrapping_mul(fstride) as isize,
                        ))
                        .0
                        .i as opus_val16,
                    (*Fout4).r as opus_val32,
                ),
                MULT16_32_Q15(
                    (*tw
                        .offset(
                            ((4 as ::core::ffi::c_int * u) as size_t)
                                .wrapping_mul(fstride) as isize,
                        ))
                        .0
                        .r as opus_val16,
                    (*Fout4).i as opus_val32,
                ),
            ) as opus_int32;
            scratch[7 as ::core::ffi::c_int as usize].r = ADD32_ovflw(
                scratch[1 as ::core::ffi::c_int as usize].r as opus_val32,
                scratch[4 as ::core::ffi::c_int as usize].r as opus_val32,
            ) as opus_int32;
            scratch[7 as ::core::ffi::c_int as usize].i = ADD32_ovflw(
                scratch[1 as ::core::ffi::c_int as usize].i as opus_val32,
                scratch[4 as ::core::ffi::c_int as usize].i as opus_val32,
            ) as opus_int32;
            scratch[10 as ::core::ffi::c_int as usize].r = SUB32_ovflw(
                scratch[1 as ::core::ffi::c_int as usize].r as opus_val32,
                scratch[4 as ::core::ffi::c_int as usize].r as opus_val32,
            ) as opus_int32;
            scratch[10 as ::core::ffi::c_int as usize].i = SUB32_ovflw(
                scratch[1 as ::core::ffi::c_int as usize].i as opus_val32,
                scratch[4 as ::core::ffi::c_int as usize].i as opus_val32,
            ) as opus_int32;
            scratch[8 as ::core::ffi::c_int as usize].r = ADD32_ovflw(
                scratch[2 as ::core::ffi::c_int as usize].r as opus_val32,
                scratch[3 as ::core::ffi::c_int as usize].r as opus_val32,
            ) as opus_int32;
            scratch[8 as ::core::ffi::c_int as usize].i = ADD32_ovflw(
                scratch[2 as ::core::ffi::c_int as usize].i as opus_val32,
                scratch[3 as ::core::ffi::c_int as usize].i as opus_val32,
            ) as opus_int32;
            scratch[9 as ::core::ffi::c_int as usize].r = SUB32_ovflw(
                scratch[2 as ::core::ffi::c_int as usize].r as opus_val32,
                scratch[3 as ::core::ffi::c_int as usize].r as opus_val32,
            ) as opus_int32;
            scratch[9 as ::core::ffi::c_int as usize].i = SUB32_ovflw(
                scratch[2 as ::core::ffi::c_int as usize].i as opus_val32,
                scratch[3 as ::core::ffi::c_int as usize].i as opus_val32,
            ) as opus_int32;
            (*Fout0).r = ADD32_ovflw(
                (*Fout0).r as opus_val32,
                ADD32_ovflw(
                    scratch[7 as ::core::ffi::c_int as usize].r as opus_val32,
                    scratch[8 as ::core::ffi::c_int as usize].r as opus_val32,
                ),
            ) as opus_int32;
            (*Fout0).i = ADD32_ovflw(
                (*Fout0).i as opus_val32,
                ADD32_ovflw(
                    scratch[7 as ::core::ffi::c_int as usize].i as opus_val32,
                    scratch[8 as ::core::ffi::c_int as usize].i as opus_val32,
                ),
            ) as opus_int32;
            scratch[5 as ::core::ffi::c_int as usize].r = ADD32_ovflw(
                scratch[0 as ::core::ffi::c_int as usize].r as opus_val32,
                ADD32_ovflw(
                    MULT16_32_Q15(
                        ya.0.r as opus_val16,
                        scratch[7 as ::core::ffi::c_int as usize].r as opus_val32,
                    ),
                    MULT16_32_Q15(
                        yb.0.r as opus_val16,
                        scratch[8 as ::core::ffi::c_int as usize].r as opus_val32,
                    ),
                ),
            ) as opus_int32;
            scratch[5 as ::core::ffi::c_int as usize].i = ADD32_ovflw(
                scratch[0 as ::core::ffi::c_int as usize].i as opus_val32,
                ADD32_ovflw(
                    MULT16_32_Q15(
                        ya.0.r as opus_val16,
                        scratch[7 as ::core::ffi::c_int as usize].i as opus_val32,
                    ),
                    MULT16_32_Q15(
                        yb.0.r as opus_val16,
                        scratch[8 as ::core::ffi::c_int as usize].i as opus_val32,
                    ),
                ),
            ) as opus_int32;
            scratch[6 as ::core::ffi::c_int as usize].r = ADD32_ovflw(
                MULT16_32_Q15(
                    ya.0.i as opus_val16,
                    scratch[10 as ::core::ffi::c_int as usize].i as opus_val32,
                ),
                MULT16_32_Q15(
                    yb.0.i as opus_val16,
                    scratch[9 as ::core::ffi::c_int as usize].i as opus_val32,
                ),
            ) as opus_int32;
            scratch[6 as ::core::ffi::c_int as usize].i = NEG32_ovflw(
                ADD32_ovflw(
                    MULT16_32_Q15(
                        ya.0.i as opus_val16,
                        scratch[10 as ::core::ffi::c_int as usize].r as opus_val32,
                    ),
                    MULT16_32_Q15(
                        yb.0.i as opus_val16,
                        scratch[9 as ::core::ffi::c_int as usize].r as opus_val32,
                    ),
                ),
            ) as opus_int32;
            (*Fout1).r = SUB32_ovflw(
                scratch[5 as ::core::ffi::c_int as usize].r as opus_val32,
                scratch[6 as ::core::ffi::c_int as usize].r as opus_val32,
            ) as opus_int32;
            (*Fout1).i = SUB32_ovflw(
                scratch[5 as ::core::ffi::c_int as usize].i as opus_val32,
                scratch[6 as ::core::ffi::c_int as usize].i as opus_val32,
            ) as opus_int32;
            (*Fout4).r = ADD32_ovflw(
                scratch[5 as ::core::ffi::c_int as usize].r as opus_val32,
                scratch[6 as ::core::ffi::c_int as usize].r as opus_val32,
            ) as opus_int32;
            (*Fout4).i = ADD32_ovflw(
                scratch[5 as ::core::ffi::c_int as usize].i as opus_val32,
                scratch[6 as ::core::ffi::c_int as usize].i as opus_val32,
            ) as opus_int32;
            scratch[11 as ::core::ffi::c_int as usize].r = ADD32_ovflw(
                scratch[0 as ::core::ffi::c_int as usize].r as opus_val32,
                ADD32_ovflw(
                    MULT16_32_Q15(
                        yb.0.r as opus_val16,
                        scratch[7 as ::core::ffi::c_int as usize].r as opus_val32,
                    ),
                    MULT16_32_Q15(
                        ya.0.r as opus_val16,
                        scratch[8 as ::core::ffi::c_int as usize].r as opus_val32,
                    ),
                ),
            ) as opus_int32;
            scratch[11 as ::core::ffi::c_int as usize].i = ADD32_ovflw(
                scratch[0 as ::core::ffi::c_int as usize].i as opus_val32,
                ADD32_ovflw(
                    MULT16_32_Q15(
                        yb.0.r as opus_val16,
                        scratch[7 as ::core::ffi::c_int as usize].i as opus_val32,
                    ),
                    MULT16_32_Q15(
                        ya.0.r as opus_val16,
                        scratch[8 as ::core::ffi::c_int as usize].i as opus_val32,
                    ),
                ),
            ) as opus_int32;
            scratch[12 as ::core::ffi::c_int as usize].r = SUB32_ovflw(
                MULT16_32_Q15(
                    ya.0.i as opus_val16,
                    scratch[9 as ::core::ffi::c_int as usize].i as opus_val32,
                ),
                MULT16_32_Q15(
                    yb.0.i as opus_val16,
                    scratch[10 as ::core::ffi::c_int as usize].i as opus_val32,
                ),
            ) as opus_int32;
            scratch[12 as ::core::ffi::c_int as usize].i = SUB32_ovflw(
                MULT16_32_Q15(
                    yb.0.i as opus_val16,
                    scratch[10 as ::core::ffi::c_int as usize].r as opus_val32,
                ),
                MULT16_32_Q15(
                    ya.0.i as opus_val16,
                    scratch[9 as ::core::ffi::c_int as usize].r as opus_val32,
                ),
            ) as opus_int32;
            (*Fout2).r = ADD32_ovflw(
                scratch[11 as ::core::ffi::c_int as usize].r as opus_val32,
                scratch[12 as ::core::ffi::c_int as usize].r as opus_val32,
            ) as opus_int32;
            (*Fout2).i = ADD32_ovflw(
                scratch[11 as ::core::ffi::c_int as usize].i as opus_val32,
                scratch[12 as ::core::ffi::c_int as usize].i as opus_val32,
            ) as opus_int32;
            (*Fout3).r = SUB32_ovflw(
                scratch[11 as ::core::ffi::c_int as usize].r as opus_val32,
                scratch[12 as ::core::ffi::c_int as usize].r as opus_val32,
            ) as opus_int32;
            (*Fout3).i = SUB32_ovflw(
                scratch[11 as ::core::ffi::c_int as usize].i as opus_val32,
                scratch[12 as ::core::ffi::c_int as usize].i as opus_val32,
            ) as opus_int32;
            Fout0 = Fout0.offset(1);
            Fout1 = Fout1.offset(1);
            Fout2 = Fout2.offset(1);
            Fout3 = Fout3.offset(1);
            Fout4 = Fout4.offset(1);
            u += 1;
        }
        i += 1;
    }
}
unsafe extern "C" fn fft_downshift(
    mut x: *mut kiss_fft_cpx,
    mut N: ::core::ffi::c_int,
    mut total: *mut ::core::ffi::c_int,
    mut step: ::core::ffi::c_int,
) {
    let mut shift: ::core::ffi::c_int = 0;
    shift = if step < *total { step } else { *total };
    *total -= shift;
    if shift == 1 as ::core::ffi::c_int {
        let mut i: ::core::ffi::c_int = 0;
        i = 0 as ::core::ffi::c_int;
        while i < N {
            (*x.offset(i as isize)).r = SHR32(
                (*x.offset(i as isize)).r as opus_val32,
                1 as ::core::ffi::c_int,
            ) as opus_int32;
            (*x.offset(i as isize)).i = SHR32(
                (*x.offset(i as isize)).i as opus_val32,
                1 as ::core::ffi::c_int,
            ) as opus_int32;
            i += 1;
        }
    } else if shift > 0 as ::core::ffi::c_int {
        let mut i_0: ::core::ffi::c_int = 0;
        i_0 = 0 as ::core::ffi::c_int;
        while i_0 < N {
            (*x.offset(i_0 as isize)).r = PSHR32(
                (*x.offset(i_0 as isize)).r as opus_val32,
                shift,
            ) as opus_int32;
            (*x.offset(i_0 as isize)).i = PSHR32(
                (*x.offset(i_0 as isize)).i as opus_val32,
                shift,
            ) as opus_int32;
            i_0 += 1;
        }
    }
}
#[no_mangle]
pub unsafe extern "C" fn opus_fft_impl(
    mut st: *const kiss_fft_state,
    mut fout: *mut kiss_fft_cpx,
    mut downshift: ::core::ffi::c_int,
) {
    let mut m2: ::core::ffi::c_int = 0;
    let mut m: ::core::ffi::c_int = 0;
    let mut p: ::core::ffi::c_int = 0;
    let mut L: ::core::ffi::c_int = 0;
    let mut fstride: [::core::ffi::c_int; 8] = [0; 8];
    let mut i: ::core::ffi::c_int = 0;
    let mut shift: ::core::ffi::c_int = 0;
    shift = if (*st).shift > 0 as ::core::ffi::c_int {
        (*st).shift
    } else {
        0 as ::core::ffi::c_int
    };
    fstride[0 as ::core::ffi::c_int as usize] = 1 as ::core::ffi::c_int;
    L = 0 as ::core::ffi::c_int;
    loop {
        p = (*st).factors[(2 as ::core::ffi::c_int * L) as usize] as ::core::ffi::c_int;
        m = (*st)
            .factors[(2 as ::core::ffi::c_int * L + 1 as ::core::ffi::c_int) as usize]
            as ::core::ffi::c_int;
        fstride[(L + 1 as ::core::ffi::c_int) as usize] = fstride[L as usize] * p;
        L += 1;
        if !(m != 1 as ::core::ffi::c_int) {
            break;
        }
    }
    m = (*st).factors[(2 as ::core::ffi::c_int * L - 1 as ::core::ffi::c_int) as usize]
        as ::core::ffi::c_int;
    i = L - 1 as ::core::ffi::c_int;
    while i >= 0 as ::core::ffi::c_int {
        if i != 0 as ::core::ffi::c_int {
            m2 = (*st)
                .factors[(2 as ::core::ffi::c_int * i - 1 as ::core::ffi::c_int)
                as usize] as ::core::ffi::c_int;
        } else {
            m2 = 1 as ::core::ffi::c_int;
        }
        match (*st).factors[(2 as ::core::ffi::c_int * i) as usize] as ::core::ffi::c_int
        {
            2 => {
                fft_downshift(
                    fout,
                    (*st).nfft,
                    &raw mut downshift,
                    1 as ::core::ffi::c_int,
                );
                kf_bfly2(fout, m, fstride[i as usize]);
            }
            4 => {
                fft_downshift(
                    fout,
                    (*st).nfft,
                    &raw mut downshift,
                    2 as ::core::ffi::c_int,
                );
                kf_bfly4(
                    fout,
                    (fstride[i as usize] << shift) as size_t,
                    st,
                    m,
                    fstride[i as usize],
                    m2,
                );
            }
            3 => {
                fft_downshift(
                    fout,
                    (*st).nfft,
                    &raw mut downshift,
                    2 as ::core::ffi::c_int,
                );
                kf_bfly3(
                    fout,
                    (fstride[i as usize] << shift) as size_t,
                    st,
                    m,
                    fstride[i as usize],
                    m2,
                );
            }
            5 => {
                fft_downshift(
                    fout,
                    (*st).nfft,
                    &raw mut downshift,
                    3 as ::core::ffi::c_int,
                );
                kf_bfly5(
                    fout,
                    (fstride[i as usize] << shift) as size_t,
                    st,
                    m,
                    fstride[i as usize],
                    m2,
                );
            }
            _ => {}
        }
        m = m2;
        i -= 1;
    }
    fft_downshift(fout, (*st).nfft, &raw mut downshift, downshift);
}
#[no_mangle]
pub unsafe extern "C" fn opus_fft_c(
    mut st: *const kiss_fft_state,
    mut fin: *const kiss_fft_cpx,
    mut fout: *mut kiss_fft_cpx,
) {
    let mut i: ::core::ffi::c_int = 0;
    let mut scale: celt_coef = 0;
    let mut scale_shift: ::core::ffi::c_int = (*st).scale_shift
        - 1 as ::core::ffi::c_int;
    scale = (*st).scale;
    i = 0 as ::core::ffi::c_int;
    while i < (*st).nfft {
        let mut x: kiss_fft_cpx = *fin.offset(i as isize);
        (*fout.offset(*(*st).bitrev.offset(i as isize) as isize)).r = MULT16_32_Q16(
            scale as opus_val16,
            x.r as opus_val32,
        ) as opus_int32;
        (*fout.offset(*(*st).bitrev.offset(i as isize) as isize)).i = MULT16_32_Q16(
            scale as opus_val16,
            x.i as opus_val32,
        ) as opus_int32;
        i += 1;
    }
    opus_fft_impl(st, fout, scale_shift);
}
