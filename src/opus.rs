//! Opus integration layer — combines CELT and SILK, handles mode switching and packet framing.
//!
//! Upstream C: `src/`

pub(crate) mod analysis;
pub(crate) mod extensions;
pub(crate) mod mapping_matrix;
pub(crate) mod mlp;
pub(crate) mod opus_decoder;
pub(crate) mod opus_encoder;
pub(crate) mod opus_multistream;
pub(crate) mod opus_multistream_decoder;
pub(crate) mod opus_multistream_encoder;
pub(crate) mod opus_projection_decoder;
pub(crate) mod opus_projection_encoder;
pub(crate) mod packet;
pub(crate) mod projection_matrices;
pub(crate) mod repacketizer;
// stuff for structs that do not have a clear home, named after the header files
pub(crate) mod opus_defines;
pub(crate) mod opus_private;
