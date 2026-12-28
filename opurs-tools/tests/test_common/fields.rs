//! Comparison of the fields of two states.

/// The values of a state by field, as bits.
#[derive(Default)]
pub(crate) struct Fields(Vec<(&'static str, Vec<u32>)>);

impl Fields {
    pub(crate) fn push_floats(&mut self, field: &'static str, values: &[f32]) {
        // The bits of a NaN depend on the instructions the compiler chose.
        let to_bits = |x: &f32| if x.is_nan() { f32::NAN } else { *x }.to_bits();
        self.0.push((field, values.iter().map(to_bits).collect()));
    }

    pub(crate) fn push_ints(&mut self, field: &'static str, values: &[i32]) {
        let to_bits = |&x: &i32| x.cast_unsigned();
        self.0.push((field, values.iter().map(to_bits).collect()));
    }

    /// Returns a description of the first field that differs from the one of `c`.
    pub(crate) fn find_difference(&self, c: &Self) -> Option<String> {
        assert_eq!(self.0.len(), c.0.len());
        for ((field, rust), (c_field, c)) in self.0.iter().zip(&c.0) {
            assert_eq!((field, rust.len()), (c_field, c.len()));
            if let Some(i) = rust.iter().zip(c).position(|(rust, c)| rust != c) {
                let (rust, c) = (rust[i], c[i]);
                return Some(format!(
                    "{field}[{i}]: {rust:#010x} ({:e}), C {c:#010x} ({:e})",
                    f32::from_bits(rust),
                    f32::from_bits(c)
                ));
            }
        }
        None
    }
}
