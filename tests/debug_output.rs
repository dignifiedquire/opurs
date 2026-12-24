use std::fmt::Debug;

#[cfg(feature = "dred")]
use opurs::dred::{Dred, DredDecoder};
use opurs::{Application, Channels, Decoder, Encoder, Input, SampleRate};

const FRAME: usize = 960;

fn assert_short_without_buffers(codec: &impl Debug) {
    let output = format!("{codec:?}");
    let longest_list = output
        .split('[')
        .map(|rest| {
            rest.split([',', ']'])
                .take_while(|item| item.trim().parse::<f64>().is_ok())
                .count()
        })
        .max();

    assert!(output.len() <= 2000, "{} characters", output.len());
    assert!(longest_list <= Some(20), "{output}");
}

#[test]
fn encoder_debug_output_is_short_and_holds_no_buffers() {
    let mut encoder =
        Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Audio).unwrap();
    encoder.encode(&[12_345; FRAME], &mut [0; 1500]).unwrap();

    assert_short_without_buffers(&encoder);
}

#[test]
fn decoder_debug_output_is_short_and_holds_no_buffers() {
    let mut encoder =
        Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Audio).unwrap();
    let mut packet = [0; 1500];
    let len = encoder.encode(&[12_345; FRAME], &mut packet).unwrap();
    let mut decoder = Decoder::new(SampleRate::Hz48000, Channels::Mono).unwrap();
    decoder
        .decode(Input::Packet(&packet[..len]), &mut [0i16; FRAME])
        .unwrap();

    assert_short_without_buffers(&decoder);
}

#[cfg(feature = "dred")]
#[test]
fn dred_debug_output_is_short_and_holds_no_buffers() {
    assert_short_without_buffers(&Dred::new());
}

#[cfg(feature = "dred")]
#[test]
fn dred_decoder_debug_output_is_short_and_holds_no_buffers() {
    assert_short_without_buffers(&DredDecoder::new().unwrap());
}
