#![deny(unreachable_patterns)]

use opurs::{Application, Error, InbandFec, Input, SampleRate, multistream::MappingFamily};

#[test]
fn a_match_on_sample_rates_needs_a_wildcard_arm() {
    for value in [8000, 12000, 16000, 24000, 48000] {
        let matched = match SampleRate::try_from(value).unwrap() {
            SampleRate::Hz8000 => 8000,
            SampleRate::Hz12000 => 12000,
            SampleRate::Hz16000 => 16000,
            SampleRate::Hz24000 => 24000,
            SampleRate::Hz48000 => 48000,
            _ => 0,
        };
        assert_eq!(matched, value);
    }
}

#[test]
fn a_match_on_applications_needs_a_wildcard_arm() {
    for value in [2048, 2049, 2051, 2052, 2053] {
        let matched = match Application::try_from(value).unwrap() {
            Application::Voip => 2048,
            Application::Audio => 2049,
            Application::RestrictedLowDelay => 2051,
            Application::RestrictedSilk => 2052,
            Application::RestrictedCelt => 2053,
            _ => 0,
        };
        assert_eq!(matched, value);
    }
}

#[test]
fn a_match_on_fec_settings_needs_a_wildcard_arm() {
    for value in [0, 1, 2] {
        let matched = match InbandFec::try_from(value).unwrap() {
            InbandFec::Disabled => 0,
            InbandFec::Enabled => 1,
            InbandFec::EnabledWithoutSilkSwitch => 2,
            _ => -1,
        };
        assert_eq!(matched, value);
    }
}

#[test]
fn a_match_on_mapping_families_needs_a_wildcard_arm() {
    for value in [0, 1, 2, 3, 255] {
        let matched = match MappingFamily::try_from(value).unwrap() {
            MappingFamily::Rtp => 0,
            MappingFamily::Vorbis => 1,
            MappingFamily::Ambisonics => 2,
            MappingFamily::AmbisonicsProjection => 3,
            MappingFamily::Discrete => 255,
            _ => -1,
        };
        assert_eq!(matched, value);
    }
}

#[test]
fn a_match_on_errors_needs_a_wildcard_arm() {
    let errors = [
        Error::BadArg,
        Error::BufferTooSmall,
        Error::InternalError,
        Error::InvalidPacket,
        Error::Unimplemented,
        Error::InvalidState,
        Error::AllocFail,
    ];
    for error in errors {
        let matched = match error {
            Error::BadArg => -1,
            Error::BufferTooSmall => -2,
            Error::InternalError => -3,
            Error::InvalidPacket => -4,
            Error::Unimplemented => -5,
            Error::InvalidState => -6,
            Error::AllocFail => -7,
            _ => 0,
        };
        assert_eq!(matched, i32::from(error));
    }
}

#[test]
fn a_match_on_inputs_needs_a_wildcard_arm() {
    let inputs = [Input::Packet(&[1]), Input::Lost, Input::Fec(&[2])];
    let bytes = inputs.map(|input| match input {
        Input::Packet(packet) | Input::Fec(packet) => packet.first(),
        Input::Lost => None,
        _ => Some(&0),
    });
    assert_eq!(bytes, [Some(&1), None, Some(&2)]);
}
