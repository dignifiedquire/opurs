pub type opus_int32 = int32_t;
pub type celt_coef = opus_val16;
pub type opus_val32 = opus_int32;
pub type opus_val16 = opus_int16;
pub type opus_int16 = int16_t;
pub type int32_t = __int32_t;
pub type int16_t = __int16_t;
pub type __int32_t = i32;
pub type __int16_t = i16;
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
#[repr(C)]
pub struct kiss_fft_cpx {
    pub r: opus_int32,
    pub i: opus_int32,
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
#[no_mangle]
pub unsafe extern "C" fn clt_mdct_forward_c(
    mut l: *const mdct_lookup,
    mut in_0: *mut opus_int32,
    mut out: *mut opus_int32,
    mut window: *const celt_coef,
    mut overlap: ::core::ffi::c_int,
    mut shift: ::core::ffi::c_int,
    mut stride: ::core::ffi::c_int,
    mut arch: ::core::ffi::c_int,
) {
    let mut i: ::core::ffi::c_int = 0;
    let mut N: ::core::ffi::c_int = 0;
    let mut N2: ::core::ffi::c_int = 0;
    let mut N4: ::core::ffi::c_int = 0;
    let mut st: *const kiss_fft_state = (*l).kfft[shift as usize];
    let mut trig: *const celt_coef = ::core::ptr::null::<celt_coef>();
    let mut scale: celt_coef = 0;
    let mut scale_shift: ::core::ffi::c_int = (*st).scale_shift
        - 1 as ::core::ffi::c_int;
    let mut headroom: ::core::ffi::c_int = 0 as ::core::ffi::c_int;
    scale = (*st).scale;
    N = (*l).n;
    trig = (*l).trig;
    i = 0 as ::core::ffi::c_int;
    while i < shift {
        N >>= 1 as ::core::ffi::c_int;
        trig = trig.offset(N as isize);
        i += 1;
    }
    N2 = N >> 1 as ::core::ffi::c_int;
    N4 = N >> 2 as ::core::ffi::c_int;
    let vla = N2 as usize;
    let mut f: Vec<opus_int32> = ::std::vec::from_elem(0, vla);
    let vla_0 = N4 as usize;
    let mut f2: Vec<kiss_fft_cpx> = ::std::vec::from_elem(
        kiss_fft_cpx { r: 0, i: 0 },
        vla_0,
    );
    let mut xp1: *const opus_int32 = in_0
        .offset((overlap >> 1 as ::core::ffi::c_int) as isize);
    let mut xp2: *const opus_int32 = in_0
        .offset(N2 as isize)
        .offset(-(1 as ::core::ffi::c_int as isize))
        .offset((overlap >> 1 as ::core::ffi::c_int) as isize);
    let mut yp: *mut opus_int32 = f.as_mut_ptr();
    let mut wp1: *const celt_coef = window
        .offset((overlap >> 1 as ::core::ffi::c_int) as isize);
    let mut wp2: *const celt_coef = window
        .offset((overlap >> 1 as ::core::ffi::c_int) as isize)
        .offset(-(1 as ::core::ffi::c_int as isize));
    i = 0 as ::core::ffi::c_int;
    while i < overlap + 3 as ::core::ffi::c_int >> 2 as ::core::ffi::c_int {
        let fresh0 = yp;
        yp = yp.offset(1);
        *fresh0 = (MULT16_32_Q15(*wp2, *xp1.offset(N2 as isize) as opus_val32)
            + MULT16_32_Q15(*wp1, *xp2)) as opus_int32;
        let fresh1 = yp;
        yp = yp.offset(1);
        *fresh1 = (MULT16_32_Q15(*wp1, *xp1)
            - MULT16_32_Q15(*wp2, *xp2.offset(-N2 as isize) as opus_val32))
            as opus_int32;
        xp1 = xp1.offset(2 as ::core::ffi::c_int as isize);
        xp2 = xp2.offset(-(2 as ::core::ffi::c_int as isize));
        wp1 = wp1.offset(2 as ::core::ffi::c_int as isize);
        wp2 = wp2.offset(-(2 as ::core::ffi::c_int as isize));
        i += 1;
    }
    wp1 = window;
    wp2 = window.offset(overlap as isize).offset(-(1 as ::core::ffi::c_int as isize));
    while i < N4 - (overlap + 3 as ::core::ffi::c_int >> 2 as ::core::ffi::c_int) {
        let fresh2 = yp;
        yp = yp.offset(1);
        *fresh2 = *xp2;
        let fresh3 = yp;
        yp = yp.offset(1);
        *fresh3 = *xp1;
        xp1 = xp1.offset(2 as ::core::ffi::c_int as isize);
        xp2 = xp2.offset(-(2 as ::core::ffi::c_int as isize));
        i += 1;
    }
    while i < N4 {
        let fresh4 = yp;
        yp = yp.offset(1);
        *fresh4 = (-MULT16_32_Q15(*wp1, *xp1.offset(-N2 as isize) as opus_val32)
            + MULT16_32_Q15(*wp2, *xp2)) as opus_int32;
        let fresh5 = yp;
        yp = yp.offset(1);
        *fresh5 = (MULT16_32_Q15(*wp2, *xp1)
            + MULT16_32_Q15(*wp1, *xp2.offset(N2 as isize) as opus_val32)) as opus_int32;
        xp1 = xp1.offset(2 as ::core::ffi::c_int as isize);
        xp2 = xp2.offset(-(2 as ::core::ffi::c_int as isize));
        wp1 = wp1.offset(2 as ::core::ffi::c_int as isize);
        wp2 = wp2.offset(-(2 as ::core::ffi::c_int as isize));
        i += 1;
    }
    let mut yp_0: *mut opus_int32 = f.as_mut_ptr();
    let mut t: *const celt_coef = trig.offset(0 as ::core::ffi::c_int as isize)
        as *const celt_coef;
    let mut maxval: opus_val32 = 1 as opus_val32;
    i = 0 as ::core::ffi::c_int;
    while i < N4 {
        let mut yc: kiss_fft_cpx = kiss_fft_cpx { r: 0, i: 0 };
        let mut t0: celt_coef = 0;
        let mut t1: celt_coef = 0;
        let mut re: opus_int32 = 0;
        let mut im: opus_int32 = 0;
        let mut yr: opus_int32 = 0;
        let mut yi: opus_int32 = 0;
        t0 = *t.offset((2 as ::core::ffi::c_int * i) as isize);
        t1 = *t.offset((2 as ::core::ffi::c_int * i + 1 as ::core::ffi::c_int) as isize);
        let fresh6 = yp_0;
        yp_0 = yp_0.offset(1);
        re = *fresh6;
        let fresh7 = yp_0;
        yp_0 = yp_0.offset(1);
        im = *fresh7;
        yr = (MULT16_32_Q15(t1 as opus_val16, re as opus_val32)
            - MULT16_32_Q15(t0 as opus_val16, im as opus_val32)) as opus_int32;
        yi = (MULT16_32_Q15(t1 as opus_val16, im as opus_val32)
            + MULT16_32_Q15(t0 as opus_val16, re as opus_val32)) as opus_int32;
        yc.r = MULT16_32_Q16(scale as opus_val16, yr as opus_val32) as opus_int32;
        yc.i = MULT16_32_Q16(scale as opus_val16, yi as opus_val32) as opus_int32;
        maxval = if maxval
            > (if (if yc.r < 0 as opus_int32 { -yc.r } else { yc.r })
                > (if yc.i < 0 as opus_int32 { -yc.i } else { yc.i })
            {
                (if yc.r < 0 as opus_int32 { -yc.r } else { yc.r })
            } else {
                (if yc.i < 0 as opus_int32 { -yc.i } else { yc.i })
            })
        {
            maxval
        } else if (if yc.r < 0 as opus_int32 { -yc.r } else { yc.r })
            > (if yc.i < 0 as opus_int32 { -yc.i } else { yc.i })
        {
            if yc.r < 0 as opus_int32 {
                -(yc.r as opus_val32)
            } else {
                yc.r as opus_val32
            }
        } else if yc.i < 0 as opus_int32 {
            -(yc.i as opus_val32)
        } else {
            yc.i as opus_val32
        };
        *f2.as_mut_ptr().offset(*(*st).bitrev.offset(i as isize) as isize) = yc;
        i += 1;
    }
    headroom = if 0 as ::core::ffi::c_int
        > (if scale_shift
            < 28 as ::core::ffi::c_int
                - celt_ilog2(maxval as opus_int32) as ::core::ffi::c_int
        {
            scale_shift
        } else {
            28 as ::core::ffi::c_int
                - celt_ilog2(maxval as opus_int32) as ::core::ffi::c_int
        })
    {
        0 as ::core::ffi::c_int
    } else if scale_shift
        < 28 as ::core::ffi::c_int
            - celt_ilog2(maxval as opus_int32) as ::core::ffi::c_int
    {
        scale_shift
    } else {
        28 as ::core::ffi::c_int - celt_ilog2(maxval as opus_int32) as ::core::ffi::c_int
    };
    opus_fft_impl(st, f2.as_mut_ptr(), scale_shift - headroom);
    let mut fp: *const kiss_fft_cpx = f2.as_mut_ptr();
    let mut yp1: *mut opus_int32 = out;
    let mut yp2: *mut opus_int32 = out
        .offset((stride * (N2 - 1 as ::core::ffi::c_int)) as isize);
    let mut t_0: *const celt_coef = trig.offset(0 as ::core::ffi::c_int as isize)
        as *const celt_coef;
    i = 0 as ::core::ffi::c_int;
    while i < N4 {
        let mut yr_0: opus_int32 = 0;
        let mut yi_0: opus_int32 = 0;
        let mut t0_0: opus_int32 = 0;
        let mut t1_0: opus_int32 = 0;
        t0_0 = *t_0.offset((2 as ::core::ffi::c_int * i) as isize) as opus_int32;
        t1_0 = *t_0
            .offset((2 as ::core::ffi::c_int * i + 1 as ::core::ffi::c_int) as isize)
            as opus_int32;
        yr_0 = PSHR32(
            MULT16_32_Q15(t0_0 as opus_val16, (*fp).i as opus_val32)
                - MULT16_32_Q15(t1_0 as opus_val16, (*fp).r as opus_val32),
            headroom,
        ) as opus_int32;
        yi_0 = PSHR32(
            MULT16_32_Q15(t0_0 as opus_val16, (*fp).r as opus_val32)
                + MULT16_32_Q15(t1_0 as opus_val16, (*fp).i as opus_val32),
            headroom,
        ) as opus_int32;
        *yp1 = yr_0;
        *yp2 = yi_0;
        fp = fp.offset(1);
        yp1 = yp1.offset((2 as ::core::ffi::c_int * stride) as isize);
        yp2 = yp2.offset(-((2 as ::core::ffi::c_int * stride) as isize));
        i += 1;
    }
}
#[no_mangle]
pub unsafe extern "C" fn clt_mdct_backward_c(
    mut l: *const mdct_lookup,
    mut in_0: *mut opus_int32,
    mut out: *mut opus_int32,
    mut window: *const celt_coef,
    mut overlap: ::core::ffi::c_int,
    mut shift: ::core::ffi::c_int,
    mut stride: ::core::ffi::c_int,
    mut arch: ::core::ffi::c_int,
) {
    let mut i: ::core::ffi::c_int = 0;
    let mut N: ::core::ffi::c_int = 0;
    let mut N2: ::core::ffi::c_int = 0;
    let mut N4: ::core::ffi::c_int = 0;
    let mut trig: *const celt_coef = ::core::ptr::null::<celt_coef>();
    let mut pre_shift: ::core::ffi::c_int = 0;
    let mut post_shift: ::core::ffi::c_int = 0;
    let mut fft_shift: ::core::ffi::c_int = 0;
    N = (*l).n;
    trig = (*l).trig;
    i = 0 as ::core::ffi::c_int;
    while i < shift {
        N >>= 1 as ::core::ffi::c_int;
        trig = trig.offset(N as isize);
        i += 1;
    }
    N2 = N >> 1 as ::core::ffi::c_int;
    N4 = N >> 2 as ::core::ffi::c_int;
    let mut sumval: opus_val32 = N2 as opus_val32;
    let mut maxval: opus_val32 = 0 as opus_val32;
    i = 0 as ::core::ffi::c_int;
    while i < N2 {
        maxval = if maxval
            > (if *in_0.offset((i * stride) as isize) < 0 as opus_int32 {
                -*in_0.offset((i * stride) as isize)
            } else {
                *in_0.offset((i * stride) as isize)
            })
        {
            maxval
        } else if *in_0.offset((i * stride) as isize) < 0 as opus_int32 {
            -(*in_0.offset((i * stride) as isize) as opus_val32)
        } else {
            *in_0.offset((i * stride) as isize) as opus_val32
        };
        sumval = ADD32_ovflw(
            sumval,
            if SHR32(
                *in_0.offset((i * stride) as isize) as opus_val32,
                11 as ::core::ffi::c_int,
            ) < 0 as opus_val32
            {
                -SHR32(
                    *in_0.offset((i * stride) as isize) as opus_val32,
                    11 as ::core::ffi::c_int,
                )
            } else {
                SHR32(
                    *in_0.offset((i * stride) as isize) as opus_val32,
                    11 as ::core::ffi::c_int,
                )
            },
        );
        i += 1;
    }
    pre_shift = if 0 as ::core::ffi::c_int
        > 29 as ::core::ffi::c_int
            - celt_zlog2(1 as opus_val32 + maxval) as ::core::ffi::c_int
    {
        0 as ::core::ffi::c_int
    } else {
        29 as ::core::ffi::c_int
            - celt_zlog2(1 as opus_val32 + maxval) as ::core::ffi::c_int
    };
    post_shift = if 0 as ::core::ffi::c_int
        > 19 as ::core::ffi::c_int
            - celt_ilog2(
                (if sumval < 0 as opus_val32 {
                    -(sumval as opus_int32)
                } else {
                    sumval as opus_int32
                }),
            ) as ::core::ffi::c_int
    {
        0 as ::core::ffi::c_int
    } else {
        19 as ::core::ffi::c_int
            - celt_ilog2(
                (if sumval < 0 as opus_val32 {
                    -(sumval as opus_int32)
                } else {
                    sumval as opus_int32
                }),
            ) as ::core::ffi::c_int
    };
    post_shift = if post_shift < pre_shift { post_shift } else { pre_shift };
    fft_shift = pre_shift - post_shift;
    let mut xp1: *const opus_int32 = in_0;
    let mut xp2: *const opus_int32 = in_0
        .offset((stride * (N2 - 1 as ::core::ffi::c_int)) as isize);
    let mut yp: *mut opus_int32 = out
        .offset((overlap >> 1 as ::core::ffi::c_int) as isize);
    let mut t: *const celt_coef = trig.offset(0 as ::core::ffi::c_int as isize)
        as *const celt_coef;
    let mut bitrev: *const opus_int16 = (*(*l).kfft[shift as usize]).bitrev;
    i = 0 as ::core::ffi::c_int;
    while i < N4 {
        let fresh8 = bitrev;
        bitrev = bitrev.offset(1);
        let mut rev: ::core::ffi::c_int = *fresh8 as ::core::ffi::c_int;
        let mut yr: opus_int32 = 0;
        let mut yi: opus_int32 = 0;
        let mut x1: opus_val32 = 0;
        let mut x2: opus_val32 = 0;
        x1 = SHL32_ovflw(*xp1, pre_shift);
        x2 = SHL32_ovflw(*xp2, pre_shift);
        yr = ADD32_ovflw(
            MULT16_32_Q15(
                *t
                    .offset(
                        (2 as ::core::ffi::c_int * i + 1 as ::core::ffi::c_int) as isize,
                    ) as opus_val16,
                x2,
            ),
            MULT16_32_Q15(
                *t.offset((2 as ::core::ffi::c_int * i) as isize) as opus_val16,
                x1,
            ),
        ) as opus_int32;
        yi = SUB32_ovflw(
            MULT16_32_Q15(
                *t
                    .offset(
                        (2 as ::core::ffi::c_int * i + 1 as ::core::ffi::c_int) as isize,
                    ) as opus_val16,
                x1,
            ),
            MULT16_32_Q15(
                *t.offset((2 as ::core::ffi::c_int * i) as isize) as opus_val16,
                x2,
            ),
        ) as opus_int32;
        *yp.offset((2 as ::core::ffi::c_int * rev + 1 as ::core::ffi::c_int) as isize) = yr;
        *yp.offset((2 as ::core::ffi::c_int * rev) as isize) = yi;
        xp1 = xp1.offset((2 as ::core::ffi::c_int * stride) as isize);
        xp2 = xp2.offset(-((2 as ::core::ffi::c_int * stride) as isize));
        i += 1;
    }
    opus_fft_impl(
        (*l).kfft[shift as usize],
        out.offset((overlap >> 1 as ::core::ffi::c_int) as isize) as *mut kiss_fft_cpx,
        fft_shift,
    );
    let mut yp0: *mut opus_int32 = out
        .offset((overlap >> 1 as ::core::ffi::c_int) as isize);
    let mut yp1: *mut opus_int32 = out
        .offset((overlap >> 1 as ::core::ffi::c_int) as isize)
        .offset(N2 as isize)
        .offset(-(2 as ::core::ffi::c_int as isize));
    let mut t_0: *const celt_coef = trig.offset(0 as ::core::ffi::c_int as isize)
        as *const celt_coef;
    i = 0 as ::core::ffi::c_int;
    while i < N4 + 1 as ::core::ffi::c_int >> 1 as ::core::ffi::c_int {
        let mut re: opus_int32 = 0;
        let mut im: opus_int32 = 0;
        let mut yr_0: opus_int32 = 0;
        let mut yi_0: opus_int32 = 0;
        let mut t0: celt_coef = 0;
        let mut t1: celt_coef = 0;
        re = *yp0.offset(1 as ::core::ffi::c_int as isize);
        im = *yp0.offset(0 as ::core::ffi::c_int as isize);
        t0 = *t_0.offset((2 as ::core::ffi::c_int * i) as isize);
        t1 = *t_0
            .offset((2 as ::core::ffi::c_int * i + 1 as ::core::ffi::c_int) as isize);
        yr_0 = PSHR32_ovflw(
            ADD32_ovflw(
                MULT16_32_Q15(t1 as opus_val16, re as opus_val32),
                MULT16_32_Q15(t0 as opus_val16, im as opus_val32),
            ),
            post_shift,
        ) as opus_int32;
        yi_0 = PSHR32_ovflw(
            SUB32_ovflw(
                MULT16_32_Q15(t0 as opus_val16, re as opus_val32),
                MULT16_32_Q15(t1 as opus_val16, im as opus_val32),
            ),
            post_shift,
        ) as opus_int32;
        re = *yp1.offset(1 as ::core::ffi::c_int as isize);
        im = *yp1.offset(0 as ::core::ffi::c_int as isize);
        *yp0.offset(0 as ::core::ffi::c_int as isize) = yr_0;
        *yp1.offset(1 as ::core::ffi::c_int as isize) = yi_0;
        t0 = *t_0
            .offset(
                (2 as ::core::ffi::c_int * (N4 - i - 1 as ::core::ffi::c_int)) as isize,
            );
        t1 = *t_0
            .offset(
                (2 as ::core::ffi::c_int * (N4 - i - 1 as ::core::ffi::c_int)
                    + 1 as ::core::ffi::c_int) as isize,
            );
        yr_0 = PSHR32_ovflw(
            ADD32_ovflw(
                MULT16_32_Q15(t1 as opus_val16, re as opus_val32),
                MULT16_32_Q15(t0 as opus_val16, im as opus_val32),
            ),
            post_shift,
        ) as opus_int32;
        yi_0 = PSHR32_ovflw(
            SUB32_ovflw(
                MULT16_32_Q15(t0 as opus_val16, re as opus_val32),
                MULT16_32_Q15(t1 as opus_val16, im as opus_val32),
            ),
            post_shift,
        ) as opus_int32;
        *yp1.offset(0 as ::core::ffi::c_int as isize) = yr_0;
        *yp0.offset(1 as ::core::ffi::c_int as isize) = yi_0;
        yp0 = yp0.offset(2 as ::core::ffi::c_int as isize);
        yp1 = yp1.offset(-(2 as ::core::ffi::c_int as isize));
        i += 1;
    }
    let mut xp1_0: *mut opus_int32 = out
        .offset(overlap as isize)
        .offset(-(1 as ::core::ffi::c_int as isize));
    let mut yp1_0: *mut opus_int32 = out;
    let mut wp1: *const celt_coef = window;
    let mut wp2: *const celt_coef = window
        .offset(overlap as isize)
        .offset(-(1 as ::core::ffi::c_int as isize));
    i = 0 as ::core::ffi::c_int;
    while i < overlap / 2 as ::core::ffi::c_int {
        let mut x1_0: opus_int32 = 0;
        let mut x2_0: opus_int32 = 0;
        x1_0 = *xp1_0;
        x2_0 = *yp1_0;
        let fresh9 = yp1_0;
        yp1_0 = yp1_0.offset(1);
        *fresh9 = SUB32_ovflw(
            MULT16_32_Q15(*wp2, x2_0 as opus_val32),
            MULT16_32_Q15(*wp1, x1_0 as opus_val32),
        ) as opus_int32;
        let fresh10 = xp1_0;
        xp1_0 = xp1_0.offset(-1);
        *fresh10 = ADD32_ovflw(
            MULT16_32_Q15(*wp1, x2_0 as opus_val32),
            MULT16_32_Q15(*wp2, x1_0 as opus_val32),
        ) as opus_int32;
        wp1 = wp1.offset(1);
        wp2 = wp2.offset(-1);
        i += 1;
    }
}
