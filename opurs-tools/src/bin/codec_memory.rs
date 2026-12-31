//! Measures the memory each codec uses, in Rust and in C: state size, and stack and heap per call.

#![allow(
    unsafe_code,
    reason = "counts allocations, switches stacks and calls the C reference library"
)]
#![deny(
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented,
    clippy::unreachable,
    clippy::unwrap_used
)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    f64::consts::TAU,
    hint::black_box,
    iter,
    process::ExitCode,
    ptr,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};

use clap::Parser;
use libopus_sys as c;
use opurs_shipped::{
    Application, Bitrate, Channels, Complexity, Decoder, Encoder, Error, Input, SampleRate,
};

const SAMPLE_RATE: i32 = 48000;
const FRAME_SIZE: usize = 960;
const FRAMES: usize = 50;
const MAX_PACKET: usize = 1500;

#[derive(Parser)]
#[command(about = "Measures the memory each codec uses, in Rust and in C")]
struct Cli {}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

/// The system allocator, counting live bytes, their peak, and allocations.
struct CountingAllocator;

impl CountingAllocator {
    fn record(size: usize) {
        ALLOCATIONS.fetch_add(1, Relaxed);
        let live = LIVE.fetch_add(size, Relaxed) + size;
        PEAK.fetch_max(live, Relaxed);
    }
}

// SAFETY: every method forwards its arguments unchanged to `System`, which upholds the
// `GlobalAlloc` contract, and the counters never affect the memory handed out.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller upholds `alloc`'s contract for `layout`, as `System` requires.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            Self::record(layout.size());
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller upholds `alloc_zeroed`'s contract for `layout`, as `System` requires.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            Self::record(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller passes a block this allocator returned for `layout`, and every such
        // block comes from `System`.
        unsafe { System.dealloc(ptr, layout) };
        LIVE.fetch_sub(layout.size(), Relaxed);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: the caller passes a block this allocator returned for `layout` and a valid
        // `new_size`, and every such block comes from `System`.
        let new = unsafe { System.realloc(ptr, layout, new_size) };
        if !new.is_null() {
            LIVE.fetch_sub(layout.size(), Relaxed);
            Self::record(new_size);
        }
        new
    }
}

psm::psm_stack_manipulation! {
    yes {
        use std::panic::{self, AssertUnwindSafe};

        const PAGE_SIZE: usize = 4096;
        const STACK_SIZE: usize = 8 << 20;
        const PAINT: u8 = 0xA5;

        /// A single page of a measurement stack, aligned for every target.
        #[derive(Clone)]
        #[repr(align(4096))]
        struct Page([u8; PAGE_SIZE]);

        /// A stack filled with a pattern, to find how much of it a call overwrites.
        struct PaintedStack(Vec<Page>);

        impl PaintedStack {
            fn new() -> Self {
                assert_eq!(
                    psm::StackDirection::new(),
                    psm::StackDirection::Descending,
                    "the stack scan assumes a descending stack"
                );
                Self(vec![Page([PAINT; PAGE_SIZE]); STACK_SIZE / PAGE_SIZE])
            }

            /// Runs `f` on this stack, and returns the bytes it used.
            fn run(&mut self, f: impl FnOnce()) -> Option<usize> {
                let base = self.0.as_mut_ptr().cast::<u8>();
                // SAFETY: `base` points to STACK_SIZE writable bytes aligned to 4096, a multiple of
                // every target's stack alignment, nothing reads or writes the pages until
                // `on_stack` returns, and the callback catches every panic, so it never unwinds.
                let result = unsafe {
                    psm::on_stack(base, STACK_SIZE, || {
                        panic::catch_unwind(AssertUnwindSafe(f))
                    })
                };
                if let Err(payload) = result {
                    panic::resume_unwind(payload);
                }
                let untouched = self
                    .0
                    .iter()
                    .flat_map(|page| page.0)
                    .take_while(|&byte| byte == PAINT)
                    .count();
                assert!(untouched > 0, "the measurement stack overflowed");
                Some(STACK_SIZE - untouched)
            }
        }
    }
    no {
        /// The current stack, because this target cannot switch stacks.
        struct PaintedStack;

        impl PaintedStack {
            fn new() -> Self {
                Self
            }

            /// Runs `f` without measuring its stack.
            fn run(&mut self, f: impl FnOnce()) -> Option<usize> {
                f();
                None
            }
        }
    }
}

/// Peak memory use of a single measured run.
struct Usage {
    stack: Option<usize>,
    heap_peak: usize,
    /// The heap the run left allocated, such as scratch a codec grew.
    heap_kept: usize,
    allocations: usize,
}

/// Runs `f` on a painted stack where the target allows it, and returns the stack and heap it used.
fn measure(f: impl FnOnce()) -> Usage {
    let mut stack = PaintedStack::new();
    let live = LIVE.load(Relaxed);
    PEAK.store(live, Relaxed);
    ALLOCATIONS.store(0, Relaxed);
    let used = stack.run(f);
    Usage {
        stack: used,
        heap_peak: PEAK.load(Relaxed) - live,
        heap_kept: LIVE.load(Relaxed).saturating_sub(live),
        allocations: ALLOCATIONS.load(Relaxed),
    }
}

/// An encoder configuration to measure.
struct Config {
    label: &'static str,
    channels: Channels,
    application: Application,
    bitrate: i32,
}

const CONFIGS: [Config; 4] = [
    Config {
        label: "64 kbps stereo",
        channels: Channels::Stereo,
        application: Application::Audio,
        bitrate: 64000,
    },
    Config {
        label: "128 kbps stereo",
        channels: Channels::Stereo,
        application: Application::Audio,
        bitrate: 128000,
    },
    Config {
        label: "16 kbps mono VoIP",
        channels: Channels::Mono,
        application: Application::Voip,
        bitrate: 16000,
    },
    Config {
        label: "64 kbps mono VoIP",
        channels: Channels::Mono,
        application: Application::Voip,
        bitrate: 64000,
    },
];

fn count_channels(channels: Channels) -> usize {
    match channels {
        Channels::Mono => 1,
        Channels::Stereo => 2,
    }
}

/// Returns `frames` frames of a 440 Hz and a 1 kHz tone, the same in every channel.
fn generate_pcm(frames: usize, channels: usize) -> Vec<i16> {
    let mut pcm = Vec::with_capacity(frames * FRAME_SIZE * channels);
    let mut phase1: f64 = 0.0;
    let mut phase2: f64 = 0.0;
    let freq1 = 440.0 / f64::from(SAMPLE_RATE);
    let freq2 = 1000.0 / f64::from(SAMPLE_RATE);
    for i in 0..frames * FRAME_SIZE {
        let sample = ((phase1 * TAU).sin() * 16000.0 + (phase2 * TAU).sin() * 8000.0) as i16;
        pcm.extend(iter::repeat_n(sample, channels));
        phase1 += freq1;
        phase2 += freq2;
        if i % 4800 == 0 {
            phase1 += 0.001;
        }
    }
    pcm
}

fn create_rust_encoder(config: &Config) -> Result<Encoder, Error> {
    let mut encoder = Encoder::new(SampleRate::Hz48000, config.channels, config.application)?;
    encoder.set_bitrate(Bitrate::try_from(config.bitrate)?);
    encoder.set_complexity(Complexity::try_from(10)?);
    Ok(encoder)
}

fn create_c_encoder(config: &Config) -> *mut c::OpusEncoder {
    let mut error = 0;
    // SAFETY: the arguments are valid creation parameters and `error` is a writable int.
    let encoder = unsafe {
        c::opus_encoder_create(
            SAMPLE_RATE,
            i32::from(config.channels),
            i32::from(config.application),
            &raw mut error,
        )
    };
    assert!(
        !encoder.is_null() && error == 0,
        "C encoder creation failed"
    );
    // SAFETY: `encoder` is a live C encoder, and both requests take one int argument.
    unsafe {
        c::opus_encoder_ctl(encoder, c::OPUS_SET_BITRATE_REQUEST, config.bitrate);
        c::opus_encoder_ctl(encoder, c::OPUS_SET_COMPLEXITY_REQUEST, 10);
    }
    encoder
}

fn create_c_decoder(channels: Channels) -> *mut c::OpusDecoder {
    let mut error = 0;
    // SAFETY: the arguments are valid creation parameters and `error` is a writable int.
    let decoder =
        unsafe { c::opus_decoder_create(SAMPLE_RATE, i32::from(channels), &raw mut error) };
    assert!(
        !decoder.is_null() && error == 0,
        "C decoder creation failed"
    );
    decoder
}

/// Returns the packets the Rust encoder makes from `pcm` with `config`.
fn encode_packets(config: &Config, pcm: &[i16]) -> Result<Vec<Vec<u8>>, Error> {
    let mut encoder = create_rust_encoder(config)?;
    let mut packet = [0u8; MAX_PACKET];
    pcm.chunks_exact(FRAME_SIZE * count_channels(config.channels))
        .map(|frame| {
            let len = encoder.encode(frame, &mut packet)?;
            Ok(packet[..len].to_vec())
        })
        .collect()
}

/// Returns the bytes of a value of type `T` plus the heap its constructor keeps.
fn measure_rust_state<T>(
    make: impl FnOnce() -> Result<T, Error>,
) -> Result<(usize, usize, T), Error> {
    let before = LIVE.load(Relaxed);
    let value = make()?;
    let heap = LIVE.load(Relaxed) - before;
    Ok((size_of::<T>(), heap, value))
}

fn print_state_sizes() -> Result<(), Error> {
    println!("| Codec | Rust struct | Rust heap | Rust total | C |");
    println!("|---|---|---|---|---|");
    for channels in [Channels::Mono, Channels::Stereo] {
        let name = match channels {
            Channels::Mono => "mono",
            Channels::Stereo => "stereo",
        };
        let (size, heap, _encoder) =
            measure_rust_state(|| Encoder::new(SampleRate::Hz48000, channels, Application::Audio))?;
        // SAFETY: the size query takes a plain channel count and reads no memory.
        let c_size = unsafe { c::opus_encoder_get_size(i32::from(channels)) };
        println!(
            "| Encoder, {name} | {} | {} | {} | {} |",
            format_bytes(size),
            format_bytes(heap),
            format_bytes(size + heap),
            format_bytes(c_size as usize)
        );
        let (size, heap, _decoder) =
            measure_rust_state(|| Decoder::new(SampleRate::Hz48000, channels))?;
        // SAFETY: the size query takes a plain channel count and reads no memory.
        let c_size = unsafe { c::opus_decoder_get_size(i32::from(channels)) };
        println!(
            "| Decoder, {name} | {} | {} | {} | {} |",
            format_bytes(size),
            format_bytes(heap),
            format_bytes(size + heap),
            format_bytes(c_size as usize)
        );
    }
    Ok(())
}

fn print_state_operations() -> Result<(), Error> {
    let empty = measure(|| ()).stack;
    println!("| Operation | Rust stack | C stack |");
    println!("|---|---|---|");
    let config = &CONFIGS[0];
    let new_encoder = || Encoder::new(SampleRate::Hz48000, config.channels, config.application);
    let mut created = Ok(());
    let rust = measure(|| created = new_encoder().map(|encoder| drop(black_box(encoder))));
    created?;
    let mut c_encoder = ptr::null_mut();
    let c = measure(|| c_encoder = create_c_encoder(config));
    print_state_operation("Create an encoder", &rust, Some(&c), empty);
    let mut encoder = new_encoder()?;
    let rust = measure(|| drop(black_box(encoder.clone())));
    print_state_operation("Clone an encoder", &rust, None, empty);
    let rust = measure(|| encoder.reset());
    // SAFETY: `c_encoder` is a live C encoder, and the request takes no argument.
    let c = measure(|| unsafe {
        c::opus_encoder_ctl(c_encoder, c::OPUS_RESET_STATE);
    });
    print_state_operation("Reset an encoder", &rust, Some(&c), empty);
    // SAFETY: `c_encoder` came from `opus_encoder_create` and is not used again.
    unsafe { c::opus_encoder_destroy(c_encoder) };

    let new_decoder = || Decoder::new(SampleRate::Hz48000, config.channels);
    let mut created = Ok(());
    let rust = measure(|| created = new_decoder().map(|decoder| drop(black_box(decoder))));
    created?;
    let mut c_decoder = ptr::null_mut();
    let c = measure(|| c_decoder = create_c_decoder(config.channels));
    print_state_operation("Create a decoder", &rust, Some(&c), empty);
    let mut decoder = new_decoder()?;
    let rust = measure(|| drop(black_box(decoder.clone())));
    print_state_operation("Clone a decoder", &rust, None, empty);
    let rust = measure(|| decoder.reset());
    // SAFETY: `c_decoder` is a live C decoder, and the request takes no argument.
    let c = measure(|| unsafe {
        c::opus_decoder_ctl(c_decoder, c::OPUS_RESET_STATE);
    });
    print_state_operation("Reset a decoder", &rust, Some(&c), empty);
    // SAFETY: `c_decoder` came from `opus_decoder_create` and is not used again.
    unsafe { c::opus_decoder_destroy(c_decoder) };
    Ok(())
}

/// Prints a table row. C has no function to clone a codec.
fn print_state_operation(operation: &str, rust: &Usage, c: Option<&Usage>, empty: Option<usize>) {
    println!(
        "| {operation} | {} | {} |",
        format_stack(rust.stack, empty),
        c.map_or_else(|| "none".to_string(), |c| format_stack(c.stack, empty))
    );
}

fn print_per_call() -> Result<(), Error> {
    let empty = measure(|| ()).stack;
    println!(
        "| Operation | Configuration | Rust stack | C stack | Rust heap peak | Rust heap kept | Rust allocations |"
    );
    println!("|---|---|---|---|---|---|---|");
    for config in &CONFIGS {
        let channels = count_channels(config.channels);
        let pcm = generate_pcm(FRAMES, channels);
        let mut packet = [0u8; MAX_PACKET];

        let mut encoder = create_rust_encoder(config)?;
        let mut encoded = Ok(());
        let rust = measure(|| {
            encoded = pcm
                .chunks_exact(FRAME_SIZE * channels)
                .try_for_each(|frame| encoder.encode(frame, &mut packet).map(drop));
        });
        encoded?;
        let c_encoder = create_c_encoder(config);
        let c = measure(|| {
            for frame in pcm.chunks_exact(FRAME_SIZE * channels) {
                // SAFETY: `c_encoder` is a live C encoder, `frame` holds FRAME_SIZE samples per
                // channel, and `packet` has MAX_PACKET writable bytes.
                let len = unsafe {
                    c::opus_encode(
                        c_encoder,
                        frame.as_ptr(),
                        FRAME_SIZE as i32,
                        packet.as_mut_ptr(),
                        MAX_PACKET as i32,
                    )
                };
                assert!(len > 0, "C encode failed");
            }
        });
        // SAFETY: `c_encoder` came from `opus_encoder_create` and is not used again.
        unsafe { c::opus_encoder_destroy(c_encoder) };
        print_row("Encode", config.label, &rust, &c, empty);

        let packets = encode_packets(config, &pcm)?;
        let mut out = vec![0i16; FRAME_SIZE * channels];
        let mut decoder = Decoder::new(SampleRate::Hz48000, config.channels)?;
        let mut decoded = Ok(());
        let rust = measure(|| {
            decoded = packets
                .iter()
                .try_for_each(|packet| decoder.decode(Input::Packet(packet), &mut out).map(drop));
        });
        decoded?;
        let c_decoder = create_c_decoder(config.channels);
        let c = measure(|| {
            for packet in &packets {
                // SAFETY: `c_decoder` is a live C decoder, `packet` is readable for its length,
                // and `out` has room for FRAME_SIZE samples per channel.
                let samples = unsafe {
                    c::opus_decode(
                        c_decoder,
                        packet.as_ptr(),
                        packet.len() as i32,
                        out.as_mut_ptr(),
                        FRAME_SIZE as i32,
                        0,
                    )
                };
                assert!(samples > 0, "C decode failed");
            }
        });
        // SAFETY: `c_decoder` came from `opus_decoder_create` and is not used again.
        unsafe { c::opus_decoder_destroy(c_decoder) };
        print_row("Decode", config.label, &rust, &c, empty);
    }
    Ok(())
}

fn print_row(operation: &str, label: &str, rust: &Usage, c: &Usage, empty: Option<usize>) {
    println!(
        "| {operation} | {label} | {} | {} | {} | {} | {} |",
        format_stack(rust.stack, empty),
        format_stack(c.stack, empty),
        format_bytes(rust.heap_peak),
        format_bytes(rust.heap_kept),
        rust.allocations
    );
}

/// Formats the stack a call used beyond an empty call, or says the target cannot measure it.
fn format_stack(used: Option<usize>, empty: Option<usize>) -> String {
    match (used, empty) {
        (Some(used), Some(empty)) => format_bytes(used - empty),
        _ => "not measured".to_string(),
    }
}

/// Formats a byte count with thousands separators.
fn format_bytes(count: usize) -> String {
    let digits = count.to_string();
    let mut out = String::new();
    for (i, digit) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    format!("{out} B")
}

fn main() -> ExitCode {
    Cli::parse();
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), Error> {
    print_state_sizes()?;
    println!();
    print_state_operations()?;
    println!();
    println!("Per call, over {FRAMES} frames of 20 ms:");
    println!();
    print_per_call()
}
