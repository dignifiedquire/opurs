//! Checks the traits that callers of the codecs rely on.

use std::{
    fmt::Debug,
    panic::{RefUnwindSafe, UnwindSafe},
};

#[cfg(feature = "dred")]
use opurs::dred::{Dred, DredDecoder};
use opurs::{Decoder, Encoder, custom, multistream, packet::Repacketizer, projection};

#[test]
fn codecs_can_be_printed_and_shared_between_threads() {
    fn assert_traits<T: Debug + Send + Sync + Unpin + UnwindSafe + RefUnwindSafe>() {}
    assert_traits::<Encoder>();
    assert_traits::<Decoder>();
    assert_traits::<multistream::Encoder>();
    assert_traits::<multistream::Decoder>();
    assert_traits::<projection::Encoder>();
    assert_traits::<projection::Decoder>();
    assert_traits::<custom::Encoder>();
    assert_traits::<custom::Decoder>();
    assert_traits::<Repacketizer>();
    #[cfg(feature = "dred")]
    assert_traits::<Dred>();
    #[cfg(feature = "dred")]
    assert_traits::<DredDecoder>();
}

#[test]
fn codecs_can_be_cloned() {
    fn assert_clone<T: Clone>() {}
    assert_clone::<Encoder>();
    assert_clone::<Decoder>();
    assert_clone::<multistream::Encoder>();
    assert_clone::<multistream::Decoder>();
    assert_clone::<projection::Encoder>();
    assert_clone::<projection::Decoder>();
    assert_clone::<custom::Encoder>();
    assert_clone::<custom::Decoder>();
    assert_clone::<Repacketizer>();
    #[cfg(feature = "dred")]
    assert_clone::<Dred>();
}
