//! Input parsing and checks that the fuzz targets share.

mod check;
mod controls;
mod packets;
mod setup;
mod signal;

pub use check::{check, describe};
#[cfg(feature = "dnn")]
pub use controls::draw_dred_op;
pub use controls::{draw_decoder_control, draw_encoder_control, draw_flag};
pub use packets::{
    damage, draw_bytes, draw_config, draw_multistream_packet, draw_packet, draw_raw_packet,
    draw_sample_format,
};
pub use setup::{
    APPLICATIONS, FRAME_UNITS, SAMPLE_RATES, draw_arch_cap, draw_buffer_size, draw_channels,
};
pub use signal::Signal;
