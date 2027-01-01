pub type opus_val16 = opus_int16;
pub type opus_val32 = opus_int32;
pub type opus_int32 = int32_t;
pub type celt_sig = opus_val32;
pub type celt_coef = opus_val16;
pub type opus_int64 = int64_t;
pub type opus_uint32 = uint32_t;
pub type opus_int16 = int16_t;
pub type int32_t = __int32_t;
pub type int64_t = __int64_t;
pub type uint32_t = __uint32_t;
pub type int16_t = __int16_t;
pub type __int32_t = i32;
pub type __int64_t = i64;
pub type __uint32_t = u32;
pub type __int16_t = i16;
pub const SIG_SHIFT: ::core::ffi::c_int = 12 as ::core::ffi::c_int;
pub const Q15ONE: ::core::ffi::c_int = 32767 as ::core::ffi::c_int;
#[inline]
unsafe extern "C" fn xcorr_kernel_c(
    mut x: *const opus_val16,
    mut y: *const opus_val16,
    mut sum: *mut opus_val32,
    mut len: ::core::ffi::c_int,
) {
    let mut j: ::core::ffi::c_int = 0;
    let mut y_0: opus_val16 = 0;
    let mut y_1: opus_val16 = 0;
    let mut y_2: opus_val16 = 0;
    let mut y_3: opus_val16 = 0;
    y_3 = 0 as opus_val16;
    let fresh2 = y;
    y = y.offset(1);
    y_0 = *fresh2;
    let fresh3 = y;
    y = y.offset(1);
    y_1 = *fresh3;
    let fresh4 = y;
    y = y.offset(1);
    y_2 = *fresh4;
    j = 0 as ::core::ffi::c_int;
    while j < len - 3 as ::core::ffi::c_int {
        let mut tmp: opus_val16 = 0;
        let fresh5 = x;
        x = x.offset(1);
        tmp = *fresh5;
        let fresh6 = y;
        y = y.offset(1);
        y_3 = *fresh6;
        *sum.offset(0 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(0 as ::core::ffi::c_int as isize),
            tmp,
            y_0,
        );
        *sum.offset(1 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(1 as ::core::ffi::c_int as isize),
            tmp,
            y_1,
        );
        *sum.offset(2 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(2 as ::core::ffi::c_int as isize),
            tmp,
            y_2,
        );
        *sum.offset(3 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(3 as ::core::ffi::c_int as isize),
            tmp,
            y_3,
        );
        let fresh7 = x;
        x = x.offset(1);
        tmp = *fresh7;
        let fresh8 = y;
        y = y.offset(1);
        y_0 = *fresh8;
        *sum.offset(0 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(0 as ::core::ffi::c_int as isize),
            tmp,
            y_1,
        );
        *sum.offset(1 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(1 as ::core::ffi::c_int as isize),
            tmp,
            y_2,
        );
        *sum.offset(2 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(2 as ::core::ffi::c_int as isize),
            tmp,
            y_3,
        );
        *sum.offset(3 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(3 as ::core::ffi::c_int as isize),
            tmp,
            y_0,
        );
        let fresh9 = x;
        x = x.offset(1);
        tmp = *fresh9;
        let fresh10 = y;
        y = y.offset(1);
        y_1 = *fresh10;
        *sum.offset(0 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(0 as ::core::ffi::c_int as isize),
            tmp,
            y_2,
        );
        *sum.offset(1 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(1 as ::core::ffi::c_int as isize),
            tmp,
            y_3,
        );
        *sum.offset(2 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(2 as ::core::ffi::c_int as isize),
            tmp,
            y_0,
        );
        *sum.offset(3 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(3 as ::core::ffi::c_int as isize),
            tmp,
            y_1,
        );
        let fresh11 = x;
        x = x.offset(1);
        tmp = *fresh11;
        let fresh12 = y;
        y = y.offset(1);
        y_2 = *fresh12;
        *sum.offset(0 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(0 as ::core::ffi::c_int as isize),
            tmp,
            y_3,
        );
        *sum.offset(1 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(1 as ::core::ffi::c_int as isize),
            tmp,
            y_0,
        );
        *sum.offset(2 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(2 as ::core::ffi::c_int as isize),
            tmp,
            y_1,
        );
        *sum.offset(3 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(3 as ::core::ffi::c_int as isize),
            tmp,
            y_2,
        );
        j += 4 as ::core::ffi::c_int;
    }
    let fresh13 = j;
    j = j + 1;
    if fresh13 < len {
        let fresh14 = x;
        x = x.offset(1);
        let mut tmp_0: opus_val16 = *fresh14;
        let fresh15 = y;
        y = y.offset(1);
        y_3 = *fresh15;
        *sum.offset(0 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(0 as ::core::ffi::c_int as isize),
            tmp_0,
            y_0,
        );
        *sum.offset(1 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(1 as ::core::ffi::c_int as isize),
            tmp_0,
            y_1,
        );
        *sum.offset(2 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(2 as ::core::ffi::c_int as isize),
            tmp_0,
            y_2,
        );
        *sum.offset(3 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(3 as ::core::ffi::c_int as isize),
            tmp_0,
            y_3,
        );
    }
    let fresh16 = j;
    j = j + 1;
    if fresh16 < len {
        let fresh17 = x;
        x = x.offset(1);
        let mut tmp_1: opus_val16 = *fresh17;
        let fresh18 = y;
        y = y.offset(1);
        y_0 = *fresh18;
        *sum.offset(0 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(0 as ::core::ffi::c_int as isize),
            tmp_1,
            y_1,
        );
        *sum.offset(1 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(1 as ::core::ffi::c_int as isize),
            tmp_1,
            y_2,
        );
        *sum.offset(2 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(2 as ::core::ffi::c_int as isize),
            tmp_1,
            y_3,
        );
        *sum.offset(3 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(3 as ::core::ffi::c_int as isize),
            tmp_1,
            y_0,
        );
    }
    if j < len {
        let fresh19 = x;
        x = x.offset(1);
        let mut tmp_2: opus_val16 = *fresh19;
        let fresh20 = y;
        y = y.offset(1);
        y_1 = *fresh20;
        *sum.offset(0 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(0 as ::core::ffi::c_int as isize),
            tmp_2,
            y_2,
        );
        *sum.offset(1 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(1 as ::core::ffi::c_int as isize),
            tmp_2,
            y_3,
        );
        *sum.offset(2 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(2 as ::core::ffi::c_int as isize),
            tmp_2,
            y_0,
        );
        *sum.offset(3 as ::core::ffi::c_int as isize) = MAC16_16(
            *sum.offset(3 as ::core::ffi::c_int as isize),
            tmp_2,
            y_1,
        );
    }
}
#[inline]
unsafe extern "C" fn celt_inner_prod_c(
    mut x: *const opus_val16,
    mut y: *const opus_val16,
    mut N: ::core::ffi::c_int,
) -> opus_val32 {
    let mut i: ::core::ffi::c_int = 0;
    let mut xy: opus_val32 = 0 as opus_val32;
    i = 0 as ::core::ffi::c_int;
    while i < N {
        xy = MAC16_16(xy, *x.offset(i as isize), *y.offset(i as isize));
        i += 1;
    }
    return xy;
}
#[inline]
unsafe extern "C" fn dual_inner_prod_c(
    mut x: *const opus_val16,
    mut y01: *const opus_val16,
    mut y02: *const opus_val16,
    mut N: ::core::ffi::c_int,
    mut xy1: *mut opus_val32,
    mut xy2: *mut opus_val32,
) {
    let mut i: ::core::ffi::c_int = 0;
    let mut xy01: opus_val32 = 0 as opus_val32;
    let mut xy02: opus_val32 = 0 as opus_val32;
    i = 0 as ::core::ffi::c_int;
    while i < N {
        xy01 = MAC16_16(xy01, *x.offset(i as isize), *y01.offset(i as isize));
        xy02 = MAC16_16(xy02, *x.offset(i as isize), *y02.offset(i as isize));
        i += 1;
    }
    *xy1 = xy01;
    *xy2 = xy02;
}
unsafe extern "C" fn find_best_pitch(
    mut xcorr: *mut opus_val32,
    mut y: *mut opus_val16,
    mut len: ::core::ffi::c_int,
    mut max_pitch: ::core::ffi::c_int,
    mut best_pitch: *mut ::core::ffi::c_int,
    mut yshift: ::core::ffi::c_int,
    mut maxcorr: opus_val32,
) {
    let mut i: ::core::ffi::c_int = 0;
    let mut j: ::core::ffi::c_int = 0;
    let mut Syy: opus_val32 = 1 as opus_val32;
    let mut best_num: [opus_val16; 2] = [0; 2];
    let mut best_den: [opus_val32; 2] = [0; 2];
    let mut xshift: ::core::ffi::c_int = 0;
    xshift = celt_ilog2(maxcorr as opus_int32) as ::core::ffi::c_int
        - 14 as ::core::ffi::c_int;
    best_num[0 as ::core::ffi::c_int as usize] = -(1 as ::core::ffi::c_int)
        as opus_val16;
    best_num[1 as ::core::ffi::c_int as usize] = -(1 as ::core::ffi::c_int)
        as opus_val16;
    best_den[0 as ::core::ffi::c_int as usize] = 0 as ::core::ffi::c_int as opus_val32;
    best_den[1 as ::core::ffi::c_int as usize] = 0 as ::core::ffi::c_int as opus_val32;
    *best_pitch.offset(0 as ::core::ffi::c_int as isize) = 0 as ::core::ffi::c_int;
    *best_pitch.offset(1 as ::core::ffi::c_int as isize) = 1 as ::core::ffi::c_int;
    j = 0 as ::core::ffi::c_int;
    while j < len {
        Syy = ADD32(
            Syy,
            SHR32(MULT16_16(*y.offset(j as isize), *y.offset(j as isize)), yshift),
        );
        j += 1;
    }
    i = 0 as ::core::ffi::c_int;
    while i < max_pitch {
        if *xcorr.offset(i as isize) > 0 as opus_val32 {
            let mut num: opus_val16 = 0;
            let mut xcorr16: opus_val32 = 0;
            xcorr16 = EXTRACT16(VSHR32(*xcorr.offset(i as isize), xshift)) as opus_val32;
            num = MULT16_16_Q15(xcorr16 as opus_val16, xcorr16 as opus_val16)
                as opus_val16;
            if MULT16_32_Q15(num, best_den[1 as ::core::ffi::c_int as usize])
                > MULT16_32_Q15(best_num[1 as ::core::ffi::c_int as usize], Syy)
            {
                if MULT16_32_Q15(num, best_den[0 as ::core::ffi::c_int as usize])
                    > MULT16_32_Q15(best_num[0 as ::core::ffi::c_int as usize], Syy)
                {
                    best_num[1 as ::core::ffi::c_int as usize] = best_num[0
                        as ::core::ffi::c_int as usize];
                    best_den[1 as ::core::ffi::c_int as usize] = best_den[0
                        as ::core::ffi::c_int as usize];
                    *best_pitch.offset(1 as ::core::ffi::c_int as isize) = *best_pitch
                        .offset(0 as ::core::ffi::c_int as isize);
                    best_num[0 as ::core::ffi::c_int as usize] = num;
                    best_den[0 as ::core::ffi::c_int as usize] = Syy;
                    *best_pitch.offset(0 as ::core::ffi::c_int as isize) = i;
                } else {
                    best_num[1 as ::core::ffi::c_int as usize] = num;
                    best_den[1 as ::core::ffi::c_int as usize] = Syy;
                    *best_pitch.offset(1 as ::core::ffi::c_int as isize) = i;
                }
            }
        }
        Syy
            += SHR32(
                MULT16_16(*y.offset((i + len) as isize), *y.offset((i + len) as isize)),
                yshift,
            ) - SHR32(MULT16_16(*y.offset(i as isize), *y.offset(i as isize)), yshift);
        Syy = if 1 as opus_val32 > Syy { 1 as opus_val32 } else { Syy };
        i += 1;
    }
}
unsafe extern "C" fn celt_fir5(
    mut x: *mut opus_val16,
    mut num: *const opus_val16,
    mut N: ::core::ffi::c_int,
) {
    let mut i: ::core::ffi::c_int = 0;
    let mut num0: opus_val16 = 0;
    let mut num1: opus_val16 = 0;
    let mut num2: opus_val16 = 0;
    let mut num3: opus_val16 = 0;
    let mut num4: opus_val16 = 0;
    let mut mem0: opus_val32 = 0;
    let mut mem1: opus_val32 = 0;
    let mut mem2: opus_val32 = 0;
    let mut mem3: opus_val32 = 0;
    let mut mem4: opus_val32 = 0;
    num0 = *num.offset(0 as ::core::ffi::c_int as isize);
    num1 = *num.offset(1 as ::core::ffi::c_int as isize);
    num2 = *num.offset(2 as ::core::ffi::c_int as isize);
    num3 = *num.offset(3 as ::core::ffi::c_int as isize);
    num4 = *num.offset(4 as ::core::ffi::c_int as isize);
    mem0 = 0 as ::core::ffi::c_int as opus_val32;
    mem1 = 0 as ::core::ffi::c_int as opus_val32;
    mem2 = 0 as ::core::ffi::c_int as opus_val32;
    mem3 = 0 as ::core::ffi::c_int as opus_val32;
    mem4 = 0 as ::core::ffi::c_int as opus_val32;
    i = 0 as ::core::ffi::c_int;
    while i < N {
        let mut sum: opus_val32 = SHL32(
            EXTEND32(*x.offset(i as isize) as opus_val32),
            SIG_SHIFT,
        );
        sum = MAC16_16(sum, num0, mem0 as opus_val16);
        sum = MAC16_16(sum, num1, mem1 as opus_val16);
        sum = MAC16_16(sum, num2, mem2 as opus_val16);
        sum = MAC16_16(sum, num3, mem3 as opus_val16);
        sum = MAC16_16(sum, num4, mem4 as opus_val16);
        mem4 = mem3;
        mem3 = mem2;
        mem2 = mem1;
        mem1 = mem0;
        mem0 = *x.offset(i as isize) as opus_val32;
        *x.offset(i as isize) = EXTRACT16(PSHR32(sum, 12 as ::core::ffi::c_int));
        i += 1;
    }
}
#[no_mangle]
pub unsafe extern "C" fn pitch_downsample(
    mut x: *mut *mut celt_sig,
    mut x_lp: *mut opus_val16,
    mut len: ::core::ffi::c_int,
    mut C: ::core::ffi::c_int,
    mut factor: ::core::ffi::c_int,
    mut arch: ::core::ffi::c_int,
) {
    let mut i: ::core::ffi::c_int = 0;
    let mut ac: [opus_val32; 5] = [0; 5];
    let mut tmp: opus_val16 = Q15ONE as opus_val16;
    let mut lpc: [opus_val16; 4] = [0; 4];
    let mut lpc2: [opus_val16; 5] = [0; 5];
    let mut c1: opus_val16 = (0.5f64
        + (0.8f32
            * ((1 as ::core::ffi::c_int as opus_val32) << 15 as ::core::ffi::c_int)
                as ::core::ffi::c_float) as ::core::ffi::c_double) as opus_val16;
    let mut offset: ::core::ffi::c_int = 0;
    let mut shift: ::core::ffi::c_int = 0;
    let mut maxabs: opus_val32 = 0;
    offset = factor / 2 as ::core::ffi::c_int;
    maxabs = celt_maxabs32(*x.offset(0 as ::core::ffi::c_int as isize), len * factor);
    if C == 2 as ::core::ffi::c_int {
        let mut maxabs_1: opus_val32 = celt_maxabs32(
            *x.offset(1 as ::core::ffi::c_int as isize),
            len * factor,
        );
        maxabs = if maxabs > maxabs_1 { maxabs } else { maxabs_1 };
    }
    if maxabs < 1 as opus_val32 {
        maxabs = 1 as ::core::ffi::c_int as opus_val32;
    }
    shift = celt_ilog2(maxabs as opus_int32) as ::core::ffi::c_int
        - 10 as ::core::ffi::c_int;
    if shift < 0 as ::core::ffi::c_int {
        shift = 0 as ::core::ffi::c_int;
    }
    if C == 2 as ::core::ffi::c_int {
        shift += 1;
    }
    i = 1 as ::core::ffi::c_int;
    while i < len {
        *x_lp.offset(i as isize) = (SHR32(
            *(*x.offset(0 as ::core::ffi::c_int as isize))
                .offset((factor * i - offset) as isize) as opus_val32,
            shift + 2 as ::core::ffi::c_int,
        )
            + SHR32(
                *(*x.offset(0 as ::core::ffi::c_int as isize))
                    .offset((factor * i + offset) as isize) as opus_val32,
                shift + 2 as ::core::ffi::c_int,
            )
            + SHR32(
                *(*x.offset(0 as ::core::ffi::c_int as isize))
                    .offset((factor * i) as isize) as opus_val32,
                shift + 1 as ::core::ffi::c_int,
            )) as opus_val16;
        i += 1;
    }
    *x_lp.offset(0 as ::core::ffi::c_int as isize) = (SHR32(
        *(*x.offset(0 as ::core::ffi::c_int as isize)).offset(offset as isize)
            as opus_val32,
        shift + 2 as ::core::ffi::c_int,
    )
        + SHR32(
            *(*x.offset(0 as ::core::ffi::c_int as isize))
                .offset(0 as ::core::ffi::c_int as isize) as opus_val32,
            shift + 1 as ::core::ffi::c_int,
        )) as opus_val16;
    if C == 2 as ::core::ffi::c_int {
        i = 1 as ::core::ffi::c_int;
        while i < len {
            let ref mut fresh0 = *x_lp.offset(i as isize);
            *fresh0 = (*fresh0 as ::core::ffi::c_int
                + (SHR32(
                    *(*x.offset(1 as ::core::ffi::c_int as isize))
                        .offset((factor * i - offset) as isize) as opus_val32,
                    shift + 2 as ::core::ffi::c_int,
                )
                    + SHR32(
                        *(*x.offset(1 as ::core::ffi::c_int as isize))
                            .offset((factor * i + offset) as isize) as opus_val32,
                        shift + 2 as ::core::ffi::c_int,
                    )
                    + SHR32(
                        *(*x.offset(1 as ::core::ffi::c_int as isize))
                            .offset((factor * i) as isize) as opus_val32,
                        shift + 1 as ::core::ffi::c_int,
                    )) as ::core::ffi::c_int) as opus_val16;
            i += 1;
        }
        let ref mut fresh1 = *x_lp.offset(0 as ::core::ffi::c_int as isize);
        *fresh1 = (*fresh1 as ::core::ffi::c_int
            + (SHR32(
                *(*x.offset(1 as ::core::ffi::c_int as isize)).offset(offset as isize)
                    as opus_val32,
                shift + 2 as ::core::ffi::c_int,
            )
                + SHR32(
                    *(*x.offset(1 as ::core::ffi::c_int as isize))
                        .offset(0 as ::core::ffi::c_int as isize) as opus_val32,
                    shift + 1 as ::core::ffi::c_int,
                )) as ::core::ffi::c_int) as opus_val16;
    }
    _celt_autocorr(
        x_lp,
        &raw mut ac as *mut opus_val32,
        ::core::ptr::null::<celt_coef>(),
        0 as ::core::ffi::c_int,
        4 as ::core::ffi::c_int,
        len,
        arch,
    );
    ac[0 as ::core::ffi::c_int as usize]
        += SHR32(ac[0 as ::core::ffi::c_int as usize], 13 as ::core::ffi::c_int);
    i = 1 as ::core::ffi::c_int;
    while i <= 4 as ::core::ffi::c_int {
        ac[i as usize]
            -= MULT16_32_Q15(
                (2 as ::core::ffi::c_int * i * i) as opus_val16,
                ac[i as usize],
            );
        i += 1;
    }
    _celt_lpc(
        &raw mut lpc as *mut opus_val16,
        &raw mut ac as *mut opus_val32,
        4 as ::core::ffi::c_int,
        (0.5f64
            + (0.001f32
                * ((1 as ::core::ffi::c_int as opus_int64) << 31 as ::core::ffi::c_int)
                    as ::core::ffi::c_float) as ::core::ffi::c_double) as opus_val32,
    );
    i = 0 as ::core::ffi::c_int;
    while i < 4 as ::core::ffi::c_int {
        tmp = MULT16_16_Q15(
            (0.5f64
                + (0.9f32
                    * ((1 as ::core::ffi::c_int as opus_val32)
                        << 15 as ::core::ffi::c_int) as ::core::ffi::c_float)
                    as ::core::ffi::c_double) as opus_val16,
            tmp,
        ) as opus_val16;
        lpc[i as usize] = MULT16_16_Q15(lpc[i as usize], tmp) as opus_val16;
        i += 1;
    }
    lpc2[0 as ::core::ffi::c_int as usize] = (lpc[0 as ::core::ffi::c_int as usize]
        as ::core::ffi::c_int
        + (0.5f64
            + (0.8f32
                * ((1 as ::core::ffi::c_int as opus_val32) << 12 as ::core::ffi::c_int)
                    as ::core::ffi::c_float) as ::core::ffi::c_double) as opus_val16
            as ::core::ffi::c_int) as opus_val16;
    lpc2[1 as ::core::ffi::c_int as usize] = (lpc[1 as ::core::ffi::c_int as usize]
        as opus_val32 + MULT16_16_Q15(c1, lpc[0 as ::core::ffi::c_int as usize]))
        as opus_val16;
    lpc2[2 as ::core::ffi::c_int as usize] = (lpc[2 as ::core::ffi::c_int as usize]
        as opus_val32 + MULT16_16_Q15(c1, lpc[1 as ::core::ffi::c_int as usize]))
        as opus_val16;
    lpc2[3 as ::core::ffi::c_int as usize] = (lpc[3 as ::core::ffi::c_int as usize]
        as opus_val32 + MULT16_16_Q15(c1, lpc[2 as ::core::ffi::c_int as usize]))
        as opus_val16;
    lpc2[4 as ::core::ffi::c_int as usize] = MULT16_16_Q15(
        c1,
        lpc[3 as ::core::ffi::c_int as usize],
    ) as opus_val16;
    celt_fir5(x_lp, &raw mut lpc2 as *mut opus_val16, len);
}
#[no_mangle]
pub unsafe extern "C" fn celt_pitch_xcorr_c(
    mut _x: *const opus_val16,
    mut _y: *const opus_val16,
    mut xcorr: *mut opus_val32,
    mut len: ::core::ffi::c_int,
    mut max_pitch: ::core::ffi::c_int,
    mut arch: ::core::ffi::c_int,
) -> opus_val32 {
    let mut i: ::core::ffi::c_int = 0;
    let mut maxcorr: opus_val32 = 1 as opus_val32;
    i = 0 as ::core::ffi::c_int;
    while i < max_pitch - 3 as ::core::ffi::c_int {
        let mut sum: [opus_val32; 4] = [
            0 as ::core::ffi::c_int,
            0 as ::core::ffi::c_int,
            0 as ::core::ffi::c_int,
            0 as ::core::ffi::c_int,
        ];
        xcorr_kernel_c(_x, _y.offset(i as isize), &raw mut sum as *mut opus_val32, len);
        *xcorr.offset(i as isize) = sum[0 as ::core::ffi::c_int as usize];
        *xcorr.offset((i + 1 as ::core::ffi::c_int) as isize) = sum[1
            as ::core::ffi::c_int as usize];
        *xcorr.offset((i + 2 as ::core::ffi::c_int) as isize) = sum[2
            as ::core::ffi::c_int as usize];
        *xcorr.offset((i + 3 as ::core::ffi::c_int) as isize) = sum[3
            as ::core::ffi::c_int as usize];
        sum[0 as ::core::ffi::c_int as usize] = if sum[0 as ::core::ffi::c_int as usize]
            > sum[1 as ::core::ffi::c_int as usize]
        {
            sum[0 as ::core::ffi::c_int as usize]
        } else {
            sum[1 as ::core::ffi::c_int as usize]
        };
        sum[2 as ::core::ffi::c_int as usize] = if sum[2 as ::core::ffi::c_int as usize]
            > sum[3 as ::core::ffi::c_int as usize]
        {
            sum[2 as ::core::ffi::c_int as usize]
        } else {
            sum[3 as ::core::ffi::c_int as usize]
        };
        sum[0 as ::core::ffi::c_int as usize] = if sum[0 as ::core::ffi::c_int as usize]
            > sum[2 as ::core::ffi::c_int as usize]
        {
            sum[0 as ::core::ffi::c_int as usize]
        } else {
            sum[2 as ::core::ffi::c_int as usize]
        };
        maxcorr = if maxcorr > sum[0 as ::core::ffi::c_int as usize] {
            maxcorr
        } else {
            sum[0 as ::core::ffi::c_int as usize]
        };
        i += 4 as ::core::ffi::c_int;
    }
    while i < max_pitch {
        let mut sum_0: opus_val32 = 0;
        sum_0 = celt_inner_prod_c(_x, _y.offset(i as isize), len);
        *xcorr.offset(i as isize) = sum_0;
        maxcorr = if maxcorr > sum_0 { maxcorr } else { sum_0 };
        i += 1;
    }
    return maxcorr;
}
#[no_mangle]
pub unsafe extern "C" fn pitch_search(
    mut x_lp: *const opus_val16,
    mut y: *mut opus_val16,
    mut len: ::core::ffi::c_int,
    mut max_pitch: ::core::ffi::c_int,
    mut pitch: *mut ::core::ffi::c_int,
    mut arch: ::core::ffi::c_int,
) {
    let mut i: ::core::ffi::c_int = 0;
    let mut j: ::core::ffi::c_int = 0;
    let mut lag: ::core::ffi::c_int = 0;
    let mut best_pitch: [::core::ffi::c_int; 2] = [
        0 as ::core::ffi::c_int,
        0 as ::core::ffi::c_int,
    ];
    let mut maxcorr: opus_val32 = 0;
    let mut xmax: opus_val32 = 0;
    let mut ymax: opus_val32 = 0;
    let mut shift: ::core::ffi::c_int = 0 as ::core::ffi::c_int;
    let mut offset: ::core::ffi::c_int = 0;
    lag = len + max_pitch;
    let vla = (len >> 2 as ::core::ffi::c_int) as usize;
    let mut x_lp4: Vec<opus_val16> = ::std::vec::from_elem(0, vla);
    let vla_0 = (lag >> 2 as ::core::ffi::c_int) as usize;
    let mut y_lp4: Vec<opus_val16> = ::std::vec::from_elem(0, vla_0);
    let vla_1 = (max_pitch >> 1 as ::core::ffi::c_int) as usize;
    let mut xcorr: Vec<opus_val32> = ::std::vec::from_elem(0, vla_1);
    j = 0 as ::core::ffi::c_int;
    while j < len >> 2 as ::core::ffi::c_int {
        *x_lp4.as_mut_ptr().offset(j as isize) = *x_lp
            .offset((2 as ::core::ffi::c_int * j) as isize);
        j += 1;
    }
    j = 0 as ::core::ffi::c_int;
    while j < lag >> 2 as ::core::ffi::c_int {
        *y_lp4.as_mut_ptr().offset(j as isize) = *y
            .offset((2 as ::core::ffi::c_int * j) as isize);
        j += 1;
    }
    xmax = celt_maxabs16(x_lp4.as_mut_ptr(), len >> 2 as ::core::ffi::c_int);
    ymax = celt_maxabs16(y_lp4.as_mut_ptr(), lag >> 2 as ::core::ffi::c_int);
    shift = celt_ilog2(
        (if 1 as opus_val32 > (if xmax > ymax { xmax } else { ymax }) {
            1 as opus_int32
        } else {
            (if xmax > ymax { xmax as opus_int32 } else { ymax as opus_int32 })
        }),
    ) as ::core::ffi::c_int - 14 as ::core::ffi::c_int
        + celt_ilog2(len as opus_int32) as ::core::ffi::c_int / 2 as ::core::ffi::c_int;
    if shift > 0 as ::core::ffi::c_int {
        j = 0 as ::core::ffi::c_int;
        while j < len >> 2 as ::core::ffi::c_int {
            *x_lp4.as_mut_ptr().offset(j as isize) = (*x_lp4
                .as_mut_ptr()
                .offset(j as isize) as ::core::ffi::c_int >> shift) as opus_val16;
            j += 1;
        }
        j = 0 as ::core::ffi::c_int;
        while j < lag >> 2 as ::core::ffi::c_int {
            *y_lp4.as_mut_ptr().offset(j as isize) = (*y_lp4
                .as_mut_ptr()
                .offset(j as isize) as ::core::ffi::c_int >> shift) as opus_val16;
            j += 1;
        }
        shift *= 2 as ::core::ffi::c_int;
    } else {
        shift = 0 as ::core::ffi::c_int;
    }
    maxcorr = celt_pitch_xcorr_c(
        x_lp4.as_mut_ptr(),
        y_lp4.as_mut_ptr(),
        xcorr.as_mut_ptr(),
        len >> 2 as ::core::ffi::c_int,
        max_pitch >> 2 as ::core::ffi::c_int,
        arch,
    );
    find_best_pitch(
        xcorr.as_mut_ptr(),
        y_lp4.as_mut_ptr(),
        len >> 2 as ::core::ffi::c_int,
        max_pitch >> 2 as ::core::ffi::c_int,
        &raw mut best_pitch as *mut ::core::ffi::c_int,
        0 as ::core::ffi::c_int,
        maxcorr,
    );
    maxcorr = 1 as ::core::ffi::c_int as opus_val32;
    i = 0 as ::core::ffi::c_int;
    while i < max_pitch >> 1 as ::core::ffi::c_int {
        let mut sum: opus_val32 = 0;
        *xcorr.as_mut_ptr().offset(i as isize) = 0 as ::core::ffi::c_int as opus_val32;
        if !(abs(
            i - 2 as ::core::ffi::c_int * best_pitch[0 as ::core::ffi::c_int as usize],
        ) > 2 as ::core::ffi::c_int
            && abs(
                i
                    - 2 as ::core::ffi::c_int
                        * best_pitch[1 as ::core::ffi::c_int as usize],
            ) > 2 as ::core::ffi::c_int)
        {
            sum = 0 as ::core::ffi::c_int as opus_val32;
            j = 0 as ::core::ffi::c_int;
            while j < len >> 1 as ::core::ffi::c_int {
                sum
                    += SHR32(
                        MULT16_16(*x_lp.offset(j as isize), *y.offset((i + j) as isize)),
                        shift,
                    );
                j += 1;
            }
            *xcorr.as_mut_ptr().offset(i as isize) = if -(1 as opus_val32) > sum {
                -(1 as opus_val32)
            } else {
                sum
            };
            maxcorr = if maxcorr > sum { maxcorr } else { sum };
        }
        i += 1;
    }
    find_best_pitch(
        xcorr.as_mut_ptr(),
        y,
        len >> 1 as ::core::ffi::c_int,
        max_pitch >> 1 as ::core::ffi::c_int,
        &raw mut best_pitch as *mut ::core::ffi::c_int,
        shift + 1 as ::core::ffi::c_int,
        maxcorr,
    );
    if best_pitch[0 as ::core::ffi::c_int as usize] > 0 as ::core::ffi::c_int
        && best_pitch[0 as ::core::ffi::c_int as usize]
            < (max_pitch >> 1 as ::core::ffi::c_int) - 1 as ::core::ffi::c_int
    {
        let mut a: opus_val32 = 0;
        let mut b: opus_val32 = 0;
        let mut c: opus_val32 = 0;
        a = *xcorr
            .as_mut_ptr()
            .offset(
                (best_pitch[0 as ::core::ffi::c_int as usize] - 1 as ::core::ffi::c_int)
                    as isize,
            );
        b = *xcorr
            .as_mut_ptr()
            .offset(best_pitch[0 as ::core::ffi::c_int as usize] as isize);
        c = *xcorr
            .as_mut_ptr()
            .offset(
                (best_pitch[0 as ::core::ffi::c_int as usize] + 1 as ::core::ffi::c_int)
                    as isize,
            );
        if c - a
            > MULT16_32_Q15(
                (0.5f64
                    + (0.7f32
                        * ((1 as ::core::ffi::c_int as opus_val32)
                            << 15 as ::core::ffi::c_int) as ::core::ffi::c_float)
                        as ::core::ffi::c_double) as opus_val16,
                b - a,
            )
        {
            offset = 1 as ::core::ffi::c_int;
        } else if a - c
            > MULT16_32_Q15(
                (0.5f64
                    + (0.7f32
                        * ((1 as ::core::ffi::c_int as opus_val32)
                            << 15 as ::core::ffi::c_int) as ::core::ffi::c_float)
                        as ::core::ffi::c_double) as opus_val16,
                b - c,
            )
        {
            offset = -(1 as ::core::ffi::c_int);
        } else {
            offset = 0 as ::core::ffi::c_int;
        }
    } else {
        offset = 0 as ::core::ffi::c_int;
    }
    *pitch = 2 as ::core::ffi::c_int * best_pitch[0 as ::core::ffi::c_int as usize]
        - offset;
}
unsafe extern "C" fn compute_pitch_gain(
    mut xy: opus_val32,
    mut xx: opus_val32,
    mut yy: opus_val32,
) -> opus_val16 {
    let mut x2y2: opus_val32 = 0;
    let mut sx: ::core::ffi::c_int = 0;
    let mut sy: ::core::ffi::c_int = 0;
    let mut shift: ::core::ffi::c_int = 0;
    let mut g: opus_val32 = 0;
    let mut den: opus_val16 = 0;
    if xy == 0 as opus_val32 || xx == 0 as opus_val32 || yy == 0 as opus_val32 {
        return 0 as opus_val16;
    }
    sx = celt_ilog2(xx as opus_int32) as ::core::ffi::c_int - 14 as ::core::ffi::c_int;
    sy = celt_ilog2(yy as opus_int32) as ::core::ffi::c_int - 14 as ::core::ffi::c_int;
    shift = sx + sy;
    x2y2 = SHR32(
        MULT16_16(VSHR32(xx, sx) as opus_val16, VSHR32(yy, sy) as opus_val16),
        14 as ::core::ffi::c_int,
    );
    if shift & 1 as ::core::ffi::c_int != 0 {
        if x2y2 < 32768 as opus_val32 {
            x2y2 <<= 1 as ::core::ffi::c_int;
            shift -= 1;
        } else {
            x2y2 >>= 1 as ::core::ffi::c_int;
            shift += 1;
        }
    }
    den = celt_rsqrt_norm(x2y2);
    g = MULT16_32_Q15(den, xy);
    g = VSHR32(g, (shift >> 1 as ::core::ffi::c_int) - 1 as ::core::ffi::c_int);
    return EXTRACT16(
        if -(32767 as opus_val32)
            > (if g < 32767 as opus_val32 { g } else { 32767 as opus_val32 })
        {
            -(32767 as opus_val32)
        } else if g < 32767 as opus_val32 {
            g
        } else {
            32767 as opus_val32
        },
    );
}
static mut second_check: [::core::ffi::c_int; 16] = [
    0 as ::core::ffi::c_int,
    0 as ::core::ffi::c_int,
    3 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    3 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    5 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    3 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    3 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    5 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    3 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
];
#[no_mangle]
pub unsafe extern "C" fn remove_doubling(
    mut x: *mut opus_val16,
    mut maxperiod: ::core::ffi::c_int,
    mut minperiod: ::core::ffi::c_int,
    mut N: ::core::ffi::c_int,
    mut T0_: *mut ::core::ffi::c_int,
    mut prev_period: ::core::ffi::c_int,
    mut prev_gain: opus_val16,
    mut arch: ::core::ffi::c_int,
) -> opus_val16 {
    let mut k: ::core::ffi::c_int = 0;
    let mut i: ::core::ffi::c_int = 0;
    let mut T: ::core::ffi::c_int = 0;
    let mut T0: ::core::ffi::c_int = 0;
    let mut g: opus_val16 = 0;
    let mut g0: opus_val16 = 0;
    let mut pg: opus_val16 = 0;
    let mut xy: opus_val32 = 0;
    let mut xx: opus_val32 = 0;
    let mut yy: opus_val32 = 0;
    let mut xy2: opus_val32 = 0;
    let mut xcorr: [opus_val32; 3] = [0; 3];
    let mut best_xy: opus_val32 = 0;
    let mut best_yy: opus_val32 = 0;
    let mut offset: ::core::ffi::c_int = 0;
    let mut minperiod0: ::core::ffi::c_int = 0;
    minperiod0 = minperiod;
    maxperiod /= 2 as ::core::ffi::c_int;
    minperiod /= 2 as ::core::ffi::c_int;
    *T0_ /= 2 as ::core::ffi::c_int;
    prev_period /= 2 as ::core::ffi::c_int;
    N /= 2 as ::core::ffi::c_int;
    x = x.offset(maxperiod as isize);
    if *T0_ >= maxperiod {
        *T0_ = maxperiod - 1 as ::core::ffi::c_int;
    }
    T0 = *T0_;
    T = T0;
    let vla = (maxperiod + 1 as ::core::ffi::c_int) as usize;
    let mut yy_lookup: Vec<opus_val32> = ::std::vec::from_elem(0, vla);
    dual_inner_prod_c(x, x, x.offset(-(T0 as isize)), N, &raw mut xx, &raw mut xy);
    *yy_lookup.as_mut_ptr().offset(0 as ::core::ffi::c_int as isize) = xx;
    yy = xx;
    i = 1 as ::core::ffi::c_int;
    while i <= maxperiod {
        yy = yy + MULT16_16(*x.offset(-i as isize), *x.offset(-i as isize))
            - MULT16_16(*x.offset((N - i) as isize), *x.offset((N - i) as isize));
        *yy_lookup.as_mut_ptr().offset(i as isize) = if 0 as opus_val32 > yy {
            0 as opus_val32
        } else {
            yy
        };
        i += 1;
    }
    yy = *yy_lookup.as_mut_ptr().offset(T0 as isize);
    best_xy = xy;
    best_yy = yy;
    g0 = compute_pitch_gain(xy, xx, yy);
    g = g0;
    k = 2 as ::core::ffi::c_int;
    while k <= 15 as ::core::ffi::c_int {
        let mut T1: ::core::ffi::c_int = 0;
        let mut T1b: ::core::ffi::c_int = 0;
        let mut g1: opus_val16 = 0;
        let mut cont: opus_val16 = 0 as opus_val16;
        let mut thresh: opus_val16 = 0;
        T1 = celt_udiv(
            (2 as ::core::ffi::c_int * T0 + k) as opus_uint32,
            (2 as ::core::ffi::c_int * k) as opus_uint32,
        ) as ::core::ffi::c_int;
        if T1 < minperiod {
            break;
        }
        if k == 2 as ::core::ffi::c_int {
            if T1 + T0 > maxperiod {
                T1b = T0;
            } else {
                T1b = T0 + T1;
            }
        } else {
            T1b = celt_udiv(
                (2 as ::core::ffi::c_int * second_check[k as usize] * T0 + k)
                    as opus_uint32,
                (2 as ::core::ffi::c_int * k) as opus_uint32,
            ) as ::core::ffi::c_int;
        }
        dual_inner_prod_c(
            x,
            x.offset(-T1 as isize) as *mut opus_val16,
            x.offset(-T1b as isize) as *mut opus_val16,
            N,
            &raw mut xy,
            &raw mut xy2,
        );
        xy = HALF32(xy + xy2);
        yy = HALF32(
            *yy_lookup.as_mut_ptr().offset(T1 as isize)
                + *yy_lookup.as_mut_ptr().offset(T1b as isize),
        );
        g1 = compute_pitch_gain(xy, xx, yy);
        if abs(T1 - prev_period) <= 1 as ::core::ffi::c_int {
            cont = prev_gain;
        } else if abs(T1 - prev_period) <= 2 as ::core::ffi::c_int
            && 5 as ::core::ffi::c_int * k * k < T0
        {
            cont = (prev_gain as ::core::ffi::c_int >> 1 as ::core::ffi::c_int)
                as opus_val16;
        } else {
            cont = 0 as opus_val16;
        }
        thresh = (if (0.5f64
            + (0.3f32
                * ((1 as ::core::ffi::c_int as opus_val32) << 15 as ::core::ffi::c_int)
                    as ::core::ffi::c_float) as ::core::ffi::c_double) as opus_val16
            as opus_val32
            > MULT16_16_Q15(
                (0.5f64
                    + (0.7f32
                        * ((1 as ::core::ffi::c_int as opus_val32)
                            << 15 as ::core::ffi::c_int) as ::core::ffi::c_float)
                        as ::core::ffi::c_double) as opus_val16,
                g0,
            ) - cont as opus_val32
        {
            (0.5f64
                + (0.3f32
                    * ((1 as ::core::ffi::c_int as opus_val32)
                        << 15 as ::core::ffi::c_int) as ::core::ffi::c_float)
                    as ::core::ffi::c_double) as opus_val16 as opus_val32
        } else {
            MULT16_16_Q15(
                (0.5f64
                    + (0.7f32
                        * ((1 as ::core::ffi::c_int as opus_val32)
                            << 15 as ::core::ffi::c_int) as ::core::ffi::c_float)
                        as ::core::ffi::c_double) as opus_val16,
                g0,
            ) - cont as opus_val32
        }) as opus_val16;
        if T1 < 3 as ::core::ffi::c_int * minperiod {
            thresh = (if (0.5f64
                + (0.4f32
                    * ((1 as ::core::ffi::c_int as opus_val32)
                        << 15 as ::core::ffi::c_int) as ::core::ffi::c_float)
                    as ::core::ffi::c_double) as opus_val16 as opus_val32
                > MULT16_16_Q15(
                    (0.5f64
                        + (0.85f32
                            * ((1 as ::core::ffi::c_int as opus_val32)
                                << 15 as ::core::ffi::c_int) as ::core::ffi::c_float)
                            as ::core::ffi::c_double) as opus_val16,
                    g0,
                ) - cont as opus_val32
            {
                (0.5f64
                    + (0.4f32
                        * ((1 as ::core::ffi::c_int as opus_val32)
                            << 15 as ::core::ffi::c_int) as ::core::ffi::c_float)
                        as ::core::ffi::c_double) as opus_val16 as opus_val32
            } else {
                MULT16_16_Q15(
                    (0.5f64
                        + (0.85f32
                            * ((1 as ::core::ffi::c_int as opus_val32)
                                << 15 as ::core::ffi::c_int) as ::core::ffi::c_float)
                            as ::core::ffi::c_double) as opus_val16,
                    g0,
                ) - cont as opus_val32
            }) as opus_val16;
        } else if T1 < 2 as ::core::ffi::c_int * minperiod {
            thresh = (if (0.5f64
                + (0.5f32
                    * ((1 as ::core::ffi::c_int as opus_val32)
                        << 15 as ::core::ffi::c_int) as ::core::ffi::c_float)
                    as ::core::ffi::c_double) as opus_val16 as opus_val32
                > MULT16_16_Q15(
                    (0.5f64
                        + (0.9f32
                            * ((1 as ::core::ffi::c_int as opus_val32)
                                << 15 as ::core::ffi::c_int) as ::core::ffi::c_float)
                            as ::core::ffi::c_double) as opus_val16,
                    g0,
                ) - cont as opus_val32
            {
                (0.5f64
                    + (0.5f32
                        * ((1 as ::core::ffi::c_int as opus_val32)
                            << 15 as ::core::ffi::c_int) as ::core::ffi::c_float)
                        as ::core::ffi::c_double) as opus_val16 as opus_val32
            } else {
                MULT16_16_Q15(
                    (0.5f64
                        + (0.9f32
                            * ((1 as ::core::ffi::c_int as opus_val32)
                                << 15 as ::core::ffi::c_int) as ::core::ffi::c_float)
                            as ::core::ffi::c_double) as opus_val16,
                    g0,
                ) - cont as opus_val32
            }) as opus_val16;
        }
        if g1 as ::core::ffi::c_int > thresh as ::core::ffi::c_int {
            best_xy = xy;
            best_yy = yy;
            T = T1;
            g = g1;
        }
        k += 1;
    }
    if T < minperiod * 2 as ::core::ffi::c_int {
        let mut g1_0: opus_val16 = 0;
        let mut g2: opus_val16 = 0;
        let mut T1_0: ::core::ffi::c_int = 0;
        let mut T2: ::core::ffi::c_int = 0;
        T1_0 = T * 5 as ::core::ffi::c_int / 8 as ::core::ffi::c_int;
        T2 = T * 6 as ::core::ffi::c_int / 8 as ::core::ffi::c_int;
        dual_inner_prod_c(
            x,
            x.offset(-T1_0 as isize) as *mut opus_val16,
            x.offset(-T2 as isize) as *mut opus_val16,
            N,
            &raw mut xy,
            &raw mut xy2,
        );
        g1_0 = compute_pitch_gain(xy, xx, *yy_lookup.as_mut_ptr().offset(T1_0 as isize));
        g2 = compute_pitch_gain(xy2, xx, *yy_lookup.as_mut_ptr().offset(T2 as isize));
        if g1_0 as ::core::ffi::c_int >= g as ::core::ffi::c_int
            || g2 as ::core::ffi::c_int >= g as ::core::ffi::c_int
        {
            g = 0 as opus_val16;
        }
    }
    best_xy = if 0 as opus_val32 > best_xy { 0 as opus_val32 } else { best_xy };
    if best_yy <= best_xy {
        pg = Q15ONE as opus_val16;
    } else {
        pg = SHR32(
            frac_div32(best_xy, best_yy + 1 as opus_val32),
            16 as ::core::ffi::c_int,
        ) as opus_val16;
    }
    k = 0 as ::core::ffi::c_int;
    while k < 3 as ::core::ffi::c_int {
        xcorr[k as usize] = celt_inner_prod_c(
            x,
            x.offset(-((T + k - 1 as ::core::ffi::c_int) as isize)),
            N,
        );
        k += 1;
    }
    if xcorr[2 as ::core::ffi::c_int as usize] - xcorr[0 as ::core::ffi::c_int as usize]
        > MULT16_32_Q15(
            (0.5f64
                + (0.7f32
                    * ((1 as ::core::ffi::c_int as opus_val32)
                        << 15 as ::core::ffi::c_int) as ::core::ffi::c_float)
                    as ::core::ffi::c_double) as opus_val16,
            xcorr[1 as ::core::ffi::c_int as usize]
                - xcorr[0 as ::core::ffi::c_int as usize],
        )
    {
        offset = 1 as ::core::ffi::c_int;
    } else if xcorr[0 as ::core::ffi::c_int as usize]
        - xcorr[2 as ::core::ffi::c_int as usize]
        > MULT16_32_Q15(
            (0.5f64
                + (0.7f32
                    * ((1 as ::core::ffi::c_int as opus_val32)
                        << 15 as ::core::ffi::c_int) as ::core::ffi::c_float)
                    as ::core::ffi::c_double) as opus_val16,
            xcorr[1 as ::core::ffi::c_int as usize]
                - xcorr[2 as ::core::ffi::c_int as usize],
        )
    {
        offset = -(1 as ::core::ffi::c_int);
    } else {
        offset = 0 as ::core::ffi::c_int;
    }
    if pg as ::core::ffi::c_int > g as ::core::ffi::c_int {
        pg = g;
    }
    *T0_ = 2 as ::core::ffi::c_int * T + offset;
    if *T0_ < minperiod0 {
        *T0_ = minperiod0;
    }
    return pg;
}
