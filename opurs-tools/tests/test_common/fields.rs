//! Comparison of the fields of two states.

use opurs::internals::Arch;

/// The values of a state by field, as bits.
#[derive(Default)]
pub(crate) struct Fields(Vec<(&'static str, Vec<u32>)>);

impl Fields {
    /// Returns the values of a state.
    pub(crate) fn new(state: &impl Values) -> Self {
        let mut fields = Self::default();
        state.push("state", &mut fields);
        fields
    }

    pub(crate) fn push_floats(&mut self, field: &'static str, values: &[f32]) {
        // The bits of a NaN depend on the instructions the compiler chose.
        let to_bits = |x: &f32| if x.is_nan() { f32::NAN } else { *x }.to_bits();
        self.push_bits(field, values.iter().map(to_bits));
    }

    pub(crate) fn push_ints(&mut self, field: &'static str, values: &[i32]) {
        self.push_bits(field, values.iter().map(|x| x.cast_unsigned()));
    }

    /// Adds values to `field`, which is a new one unless it is the last.
    fn push_bits(&mut self, field: &'static str, bits: impl Iterator<Item = u32>) {
        match self.0.last_mut() {
            Some((last, values)) if *last == field => values.extend(bits),
            _ => self.0.push((field, bits.collect())),
        }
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

/// A field with one or more numbers.
pub(crate) trait Values {
    fn push(&self, field: &'static str, fields: &mut Fields);
}

macro_rules! impl_values {
    ($($integer:ty)*) => {$(
        impl Values for $integer {
            fn push(&self, field: &'static str, fields: &mut Fields) {
                fields.push_ints(field, &[i32::try_from(*self).expect("a small number")]);
            }
        }
    )*};
}

impl_values! { bool i8 i16 i32 u8 u32 usize }

impl Values for Arch {
    fn push(&self, field: &'static str, fields: &mut Fields) {
        self.level().push(field, fields);
    }
}

impl Values for f32 {
    fn push(&self, field: &'static str, fields: &mut Fields) {
        fields.push_floats(field, &[*self]);
    }
}

impl<T: Values, const N: usize> Values for [T; N] {
    fn push(&self, field: &'static str, fields: &mut Fields) {
        for value in self {
            value.push(field, fields);
        }
    }
}

/// Implements [`Values`] for a struct of opurs and its counterpart in C.
///
/// The patterns have every field of both structs, so a new one does not compile until it is here.
/// `private in opurs ..` skips the fields that tests cannot see, and then a new public field too.
macro_rules! compare_structs {
    ($rust:ty, $c:ty {
        $($field:ident),*
        $(; enums $($enumeration:ident),*)?
        $(; only in C $($c_only:ident),*)?
        $(; private in opurs $rest:tt)?
    }) => {
        impl Values for $rust {
            fn push(&self, _: &'static str, fields: &mut Fields) {
                let Self { $($field,)* $($($enumeration,)*)? $($rest)? } = self;
                $($field.push(stringify!($field), fields);)*
                $($((*$enumeration as i32).push(stringify!($enumeration), fields);)*)?
            }
        }

        impl Values for $c {
            fn push(&self, _: &'static str, fields: &mut Fields) {
                let Self { $($field,)* $($($enumeration,)*)? $($($c_only: _),*)? } = self;
                $($field.push(stringify!($field), fields);)*
                $($(i32::from(*$enumeration).push(stringify!($enumeration), fields);)*)?
            }
        }
    };
}

pub(crate) use compare_structs;
