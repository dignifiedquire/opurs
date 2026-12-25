//! inner VARIANT LEN PASSES: sums products of f32 values in f64, for `perf stat`.
use std::{array, env, hint::black_box};

#[inline(never)]
pub fn eight(data1: &[f32], data2: &[f32]) -> f64 {
    let len = data1.len().min(data2.len());
    let (blocks1, tail1) = data1[..len].as_chunks::<8>();
    let (blocks2, tail2) = data2[..len].as_chunks::<8>();
    let mut result = 0.0;
    for (x, y) in blocks1.iter().zip(blocks2) {
        let p: [f64; 8] = array::from_fn(|i| f64::from(x[i]) * f64::from(y[i]));
        result += p[0] + p[1] + p[2] + p[3];
        result += p[4] + p[5] + p[6] + p[7];
    }
    result + four(tail1, tail2)
}

#[inline(never)]
pub fn four(data1: &[f32], data2: &[f32]) -> f64 {
    let len = data1.len().min(data2.len());
    let (blocks1, tail1) = data1[..len].as_chunks::<4>();
    let (blocks2, tail2) = data2[..len].as_chunks::<4>();
    let mut result = 0.0;
    for (x, y) in blocks1.iter().zip(blocks2) {
        result += f64::from(x[0]) * f64::from(y[0])
            + f64::from(x[1]) * f64::from(y[1])
            + f64::from(x[2]) * f64::from(y[2])
            + f64::from(x[3]) * f64::from(y[3]);
    }
    for (&x, &y) in tail1.iter().zip(tail2) {
        result += f64::from(x) * f64::from(y);
    }
    result
}

#[inline(never)]
fn widen(x: &[f32; 32], y: &[f32; 32], out: &mut [[f64; 32]; 2]) {
    for (out, x) in out[0].iter_mut().zip(x) {
        *out = f64::from(*x);
    }
    for (out, y) in out[1].iter_mut().zip(y) {
        *out = f64::from(*y);
    }
}

/// Converts 32 pairs in a function of its own, then sums products of f64 values.
#[inline(never)]
pub fn two_passes(data1: &[f32], data2: &[f32]) -> f64 {
    let len = data1.len().min(data2.len());
    let (blocks1, tail1) = data1[..len].as_chunks::<32>();
    let (blocks2, tail2) = data2[..len].as_chunks::<32>();
    let mut result = 0.0;
    let mut wide = [[0.0f64; 32]; 2];
    for (x, y) in blocks1.iter().zip(blocks2) {
        widen(x, y, &mut wide);
        let [x, y] = &wide;
        for (x, y) in x.as_chunks::<4>().0.iter().zip(y.as_chunks::<4>().0) {
            result += x[0] * y[0] + x[1] * y[1] + x[2] * y[2] + x[3] * y[3];
        }
    }
    result + four(tail1, tail2)
}

#[inline(never)]
fn products(x: &[f32; 32], y: &[f32; 32], out: &mut [f64; 32]) {
    for ((out, x), y) in out.iter_mut().zip(x).zip(y) {
        *out = f64::from(*x) * f64::from(*y);
    }
}

/// Writes 32 products in a function of its own, then sums them.
#[inline(never)]
pub fn stored(data1: &[f32], data2: &[f32]) -> f64 {
    let len = data1.len().min(data2.len());
    let (blocks1, tail1) = data1[..len].as_chunks::<32>();
    let (blocks2, tail2) = data2[..len].as_chunks::<32>();
    let mut result = 0.0;
    let mut p = [0.0f64; 32];
    for (x, y) in blocks1.iter().zip(blocks2) {
        products(x, y, &mut p);
        for p in p.as_chunks::<4>().0 {
            result += p[0] + p[1] + p[2] + p[3];
        }
    }
    result + four(tail1, tail2)
}

/// Loads two values with one 64-bit load.
#[inline(always)]
fn pair(x: &[f32; 2]) -> [f64; 2] {
    let bits = u64::from(x[0].to_bits()) | u64::from(x[1].to_bits()) << 32;
    [f64::from(f32::from_bits(bits as u32)), f64::from(f32::from_bits((bits >> 32) as u32))]
}

#[inline(never)]
pub fn pairs(data1: &[f32], data2: &[f32]) -> f64 {
    let len = data1.len().min(data2.len());
    let (blocks1, tail1) = data1[..len].as_chunks::<4>();
    let (blocks2, tail2) = data2[..len].as_chunks::<4>();
    let mut result = 0.0;
    for (x, y) in blocks1.iter().zip(blocks2) {
        let [[x0, x1], [x2, x3]] = [pair(&[x[0], x[1]]), pair(&[x[2], x[3]])];
        let [[y0, y1], [y2, y3]] = [pair(&[y[0], y[1]]), pair(&[y[2], y[3]])];
        result += x0 * y0 + x1 * y1 + x2 * y2 + x3 * y3;
    }
    result + four(tail1, tail2)
}

/// Moves the values through core registers.
#[inline(never)]
pub fn core_registers(data1: &[u32], data2: &[u32]) -> f64 {
    let len = data1.len().min(data2.len());
    let mut result = 0.0;
    for (x, y) in data1[..len].as_chunks::<4>().0.iter().zip(data2[..len].as_chunks::<4>().0) {
        let p: [f64; 4] = array::from_fn(|i| f64::from(f32::from_bits(black_box(x[i]))) * f64::from(f32::from_bits(black_box(y[i]))));
        result += p[0] + p[1] + p[2] + p[3];
    }
    result
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let (len, passes): (usize, usize) = (args[2].parse().unwrap(), args[3].parse().unwrap());
    let x: Vec<f32> = (0..len).map(|i| (i * 7 % 31) as f32 - 15.3).collect();
    let y: Vec<f32> = (0..len).map(|i| (i * 5 % 29) as f32 - 13.1).collect();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let (xb, yb) = (bits(&x), bits(&y));
    let mut total = 0.0;
    for _ in 0..passes {
        let (x, y) = (black_box(&x[..]), black_box(&y[..]));
        total += match args[1].as_str() {
            "eight" => eight(x, y),
            "four" => four(x, y),
            "two" => two_passes(x, y),
            "stored" => stored(x, y),
            "pairs" => pairs(x, y),
            "core" => core_registers(black_box(&xb), black_box(&yb)),
            _ => panic!(),
        };
    }
    println!("{:x}", f64::to_bits(total));
}
