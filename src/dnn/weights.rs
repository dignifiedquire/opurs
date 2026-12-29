//! DNN weights: arrays, the blob format and the built-in models.
// Upstream C: `dnn/nnet.h`, `dnn/parse_lpcnet_weights.c`

#[cfg(feature = "builtin-weights")]
use alloc::sync::Arc;
use alloc::{
    string::{String, ToString},
    vec::Vec,
};
use core::ops::Deref;
#[cfg(feature = "builtin-weights")]
use std::sync::OnceLock;

use crate::dnn::kernels::SparseIndex;

// --- Weight array types ---

#[cfg(any(feature = "builtin-weights", feature = "__internals", test))]
pub const WEIGHT_TYPE_FLOAT: i32 = 0;
#[cfg(any(
    all(feature = "builtin-weights", feature = "dred"),
    feature = "__internals",
    test
))]
pub const WEIGHT_TYPE_INT: i32 = 1;
#[cfg(feature = "__internals")]
pub const WEIGHT_TYPE_QWEIGHT: i32 = 2;
#[cfg(any(feature = "builtin-weights", feature = "__internals", test))]
pub const WEIGHT_TYPE_INT8: i32 = 3;

#[cfg(any(feature = "__internals", test))]
pub(crate) const WEIGHT_BLOB_VERSION: i32 = 0;
pub(crate) const WEIGHT_BLOCK_SIZE: usize = 64;

/// Alignment of an [`AlignedVec`] in bytes.
const VEC_ALIGN: usize = 32;

// --- Weight data ---

/// A named array of weight data from a model file.
// Upstream C: dnn/nnet.h:WeightArray
#[derive(Clone, derive_more::Debug)]
pub struct WeightArray {
    pub name: String,
    #[cfg_attr(
        not(feature = "__internals"),
        allow(dead_code, reason = "only the blob writer and the generator read it")
    )]
    pub type_id: i32,
    pub size: usize,
    #[debug(skip)]
    pub data: Vec<u8>,
}

/// Heap array with its first element on a 32-byte boundary.
///
/// The AVX2 kernels load 32 bytes at a time, and a load across two cache lines is slower.
#[derive(Default, derive_more::Debug)]
pub struct AlignedVec<T> {
    /// Holds the padding before the boundary, and then the array.
    #[debug(skip)]
    padded: Vec<T>,
    start: usize,
}

impl<T: Copy + Default> From<&[T]> for AlignedVec<T> {
    fn from(data: &[T]) -> Self {
        let max_start = VEC_ALIGN / size_of::<T>() - 1;
        // The capacity includes the padding, so the buffer does not move while it is filled.
        let mut padded: Vec<T> = Vec::with_capacity(max_start + data.len());
        let start = padded.as_ptr().align_offset(VEC_ALIGN);
        padded.resize(start, T::default());
        padded.extend_from_slice(data);
        Self { padded, start }
    }
}

// A copy of the buffer can start at another offset, so it needs its own padding.
impl<T: Copy + Default> Clone for AlignedVec<T> {
    fn clone(&self) -> Self {
        Self::from(&**self)
    }
}

impl<T> Deref for AlignedVec<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        &self.padded[self.start..]
    }
}

/// Finds a named array in the weight list.
fn find_array<'a>(arrays: &'a [WeightArray], name: &str) -> Option<&'a WeightArray> {
    arrays.iter().find(|a| a.name == name)
}

/// Finds a named array, and returns its data if the size matches.
#[must_use]
pub(super) fn find_array_check<'a>(
    arrays: &'a [WeightArray],
    name: &str,
    size: usize,
) -> Option<&'a [u8]> {
    let a = find_array(arrays, name)?;
    if a.size == size { Some(&a.data) } else { None }
}

/// Finds an optional named array, and checks its size if it is present.
// Upstream C: dnn/parse_lpcnet_weights.c:opt_array_check
#[must_use]
pub(super) fn opt_array_check<'a>(
    arrays: &'a [WeightArray],
    name: &str,
    size: usize,
) -> Option<Option<&'a [u8]>> {
    match find_array(arrays, name) {
        None => Some(None),
        Some(a) if a.size == size => Some(Some(&a.data)),
        Some(_) => None,
    }
}

/// Converts little-endian bytes to `f32` values.
#[must_use]
pub(super) fn bytes_as_f32(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Converts little-endian bytes to `i32` values.
fn bytes_as_i32(data: &[u8]) -> Vec<i32> {
    data.chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Finds a named sparse index, and checks its shape and bounds.
// Upstream C: dnn/parse_lpcnet_weights.c:find_idx_check
#[must_use]
pub(super) fn find_idx_check(
    arrays: &[WeightArray],
    name: &str,
    nb_inputs: usize,
    nb_outputs: usize,
) -> Option<SparseIndex> {
    let idx_array = find_array(arrays, name)?;
    SparseIndex::new(bytes_as_i32(&idx_array.data), nb_outputs, nb_inputs)
}

/// Converts bytes to `i8` values.
#[must_use]
pub(super) fn bytes_as_i8(data: &[u8]) -> Vec<i8> {
    data.iter().map(|&b| b as i8).collect()
}

/// Parses a binary weight blob into named arrays.
// Upstream C: dnn/parse_lpcnet_weights.c:parse_weights
#[must_use]
pub fn parse_weights(data: &[u8]) -> Option<Vec<WeightArray>> {
    let mut arrays = Vec::new();
    let mut pos = 0;
    while pos < data.len() {
        if data.len() - pos < WEIGHT_BLOCK_SIZE {
            return None;
        }
        // Parse header (64 bytes)
        // signature at offset 0, which upstream does not check
        // version at offset 4
        // type at offset 8
        let type_id =
            i32::from_le_bytes([data[pos + 8], data[pos + 9], data[pos + 10], data[pos + 11]]);
        let size_i32 = i32::from_le_bytes([
            data[pos + 12],
            data[pos + 13],
            data[pos + 14],
            data[pos + 15],
        ]);
        let block_size_i32 = i32::from_le_bytes([
            data[pos + 16],
            data[pos + 17],
            data[pos + 18],
            data[pos + 19],
        ]);

        if size_i32 <= 0 || block_size_i32 < 0 {
            return None;
        }
        let size = size_i32 as usize;
        let block_size = block_size_i32 as usize;

        // Name at offset 20, 44 bytes, null-terminated
        let name_bytes = &data[pos + 20..pos + 64];
        if name_bytes[43] != 0 {
            return None;
        }
        let name_end = name_bytes.iter().position(|&b| b == 0).unwrap_or(43);
        let name = String::from_utf8_lossy(&name_bytes[..name_end]).to_string();

        if block_size < size || block_size > data.len() - pos - WEIGHT_BLOCK_SIZE {
            return None;
        }

        let array_data = data[pos + WEIGHT_BLOCK_SIZE..pos + WEIGHT_BLOCK_SIZE + size].to_vec();
        arrays.push(WeightArray {
            name,
            type_id,
            size,
            data: array_data,
        });

        pos += WEIGHT_BLOCK_SIZE + block_size;
    }
    Some(arrays)
}

/// Serializes weight arrays to the binary "DNNw" blob format.
///
/// This is the inverse of [`parse_weights`]. Each array is written as a 64-byte
/// header followed by the data padded to a 64-byte boundary.
// Upstream C: dnn/write_lpcnet_weights.c:write_weights
#[cfg(any(feature = "__internals", test))]
#[must_use]
pub fn write_weights(arrays: &[WeightArray]) -> Vec<u8> {
    let mut out = Vec::new();
    for array in arrays {
        // 64-byte header
        let mut header = [0u8; WEIGHT_BLOCK_SIZE];
        header[0..4].copy_from_slice(b"DNNw");
        header[4..8].copy_from_slice(&WEIGHT_BLOB_VERSION.to_le_bytes());
        header[8..12].copy_from_slice(&array.type_id.to_le_bytes());
        header[12..16].copy_from_slice(&(array.size as i32).to_le_bytes());
        let block_size = array.size.div_ceil(WEIGHT_BLOCK_SIZE) * WEIGHT_BLOCK_SIZE;
        header[16..20].copy_from_slice(&(block_size as i32).to_le_bytes());
        let name_bytes = array.name.as_bytes();
        let copy_len = name_bytes.len().min(43);
        header[20..20 + copy_len].copy_from_slice(&name_bytes[..copy_len]);
        out.extend_from_slice(&header);
        // Data + zero-padding to block boundary
        out.extend_from_slice(&array.data[..array.size]);
        out.resize(out.len() + block_size - array.size, 0);
    }
    out
}

/// Returns all compiled-in weight arrays.
///
/// This collects weights from all enabled DNN feature modules.
/// The returned arrays can be passed to `load_model()` on any DNN model struct.
///
/// Requires the features `builtin-weights` and `__internals`.
#[cfg(all(feature = "builtin-weights", feature = "__internals"))]
#[must_use]
pub fn builtin_weights() -> Vec<WeightArray> {
    let mut arrays = Vec::new();
    #[cfg(feature = "deep-plc")]
    {
        arrays.extend(super::pitchdnn_data::pitchdnn_arrays());
        arrays.extend(super::fargan_data::fargan_arrays());
        arrays.extend(super::plc_data::plcmodel_arrays());
    }
    #[cfg(feature = "dred")]
    {
        arrays.extend(super::dred::rdovae_enc_data::rdovaeenc_arrays());
        arrays.extend(super::dred::rdovae_dec_data::rdovaedec_arrays());
    }
    #[cfg(feature = "osce")]
    {
        arrays.extend(super::osce_lace_data::lacelayers_arrays());
        arrays.extend(super::osce_nolace_data::nolacelayers_arrays());
        arrays.extend(super::bbwenet_data::bbwenetlayers_arrays());
    }
    arrays
}

/// Builds a built-in model on first use and returns the shared instance.
///
/// Upstream points its models at static weight arrays, so every codec shares them.
#[cfg(feature = "builtin-weights")]
pub(super) fn shared_builtin<M>(
    cell: &'static OnceLock<Option<Arc<M>>>,
    arrays: fn() -> Vec<WeightArray>,
    init: fn(&[WeightArray]) -> Option<M>,
) -> Option<Arc<M>> {
    cell.get_or_init(|| init(&arrays()).map(Arc::new)).clone()
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    #[cfg(all(feature = "builtin-weights", feature = "__internals"))]
    use core::slice;

    use super::*;
    #[cfg(all(feature = "builtin-weights", feature = "__internals"))]
    use crate::dnn::layers::LinearLayer;

    fn is_aligned<T>(values: &[T]) -> bool {
        values.as_ptr().addr().is_multiple_of(VEC_ALIGN)
    }

    #[test]
    fn aligned_vecs_of_all_lengths_and_their_clones_start_on_a_boundary() {
        let data: Vec<f32> = (0..300u16).map(f32::from).collect();
        let vecs: Vec<AlignedVec<f32>> = (0..=data.len()).map(|n| data[..n].into()).collect();
        for vecs in [&vecs, &vecs.clone()] {
            for (n, vec) in vecs.iter().enumerate() {
                assert_eq!(vec[..], data[..n]);
                assert!(is_aligned(vec), "{n} values");
            }
        }
    }

    #[cfg(all(feature = "builtin-weights", feature = "__internals"))]
    #[test]
    fn layers_of_builtin_and_loaded_weights_start_on_a_boundary() {
        let builtin = builtin_weights();
        let loaded = parse_weights(&write_weights(&builtin)).expect("a valid blob");
        let mut layers = Vec::new();
        for array in builtin.iter().chain(&loaded) {
            let (weights, float_weights, len) = match array.type_id {
                WEIGHT_TYPE_INT8 => (array.name.as_str(), "", array.size),
                WEIGHT_TYPE_FLOAT => ("", array.name.as_str(), array.size / 4),
                _ => continue,
            };
            let arrays = slice::from_ref(array);
            let layer = LinearLayer::from_weights(
                arrays,
                "",
                "",
                weights,
                float_weights,
                "",
                "",
                "",
                1,
                len,
            )
            .expect("a dense layer");
            assert_eq!(layer.weights.len() + layer.float_weights.len(), len);
            layers.push((&array.name, layer));
        }
        for (name, layer) in layers.iter().chain(&layers.clone()) {
            assert!(
                layer.weights.is_empty() || is_aligned(&layer.weights),
                "{name}"
            );
            assert!(
                layer.float_weights.is_empty() || is_aligned(&layer.float_weights),
                "{name}"
            );
        }
    }

    #[test]
    fn test_write_weights_roundtrip() {
        let original = vec![
            WeightArray {
                name: "test_bias".into(),
                type_id: WEIGHT_TYPE_FLOAT,
                size: 12,
                data: vec![0u8; 12],
            },
            WeightArray {
                name: "test_weights_int8".into(),
                type_id: WEIGHT_TYPE_INT8,
                size: 100,
                data: (0..100u8).collect(),
            },
        ];
        let blob = write_weights(&original);
        let parsed = parse_weights(&blob).unwrap();
        assert_eq!(original.len(), parsed.len());
        for (orig, p) in original.iter().zip(parsed.iter()) {
            assert_eq!(orig.name, p.name);
            assert_eq!(orig.type_id, p.type_id);
            assert_eq!(orig.size, p.size);
            assert_eq!(orig.data, p.data);
        }
    }

    #[test]
    fn test_write_weights_empty() {
        let blob = write_weights(&[]);
        assert!(blob.is_empty());
        let parsed = parse_weights(&blob).unwrap();
        assert!(parsed.is_empty());
    }

    #[test]
    fn test_write_weights_block_alignment() {
        // Data size not a multiple of 64 — verify padding
        let arrays = vec![WeightArray {
            name: "odd_size".into(),
            type_id: WEIGHT_TYPE_INT8,
            size: 7,
            data: vec![1, 2, 3, 4, 5, 6, 7],
        }];
        let blob = write_weights(&arrays);
        // Header (64) + data padded to 64 = 128 bytes total
        assert_eq!(blob.len(), 128);
        let parsed = parse_weights(&blob).unwrap();
        assert_eq!(parsed[0].data, vec![1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn parse_weights_rejects_a_truncated_header() {
        assert!(parse_weights(&[0, 1, 2, 3]).is_none());
    }

    #[test]
    fn parse_weights_rejects_zero_size_record() {
        let arrays = vec![WeightArray {
            name: "r".into(),
            type_id: WEIGHT_TYPE_INT8,
            size: 1,
            data: vec![1],
        }];
        let mut blob = write_weights(&arrays);
        blob[12..16].copy_from_slice(&0i32.to_le_bytes());
        assert!(parse_weights(&blob).is_none());
    }

    #[test]
    fn parse_weights_rejects_non_terminated_name_field() {
        let arrays = vec![WeightArray {
            name: "r".into(),
            type_id: WEIGHT_TYPE_INT8,
            size: 1,
            data: vec![1],
        }];
        let mut blob = write_weights(&arrays);
        blob[63] = b'X';
        assert!(parse_weights(&blob).is_none());
    }
}
