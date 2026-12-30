# Changelog

All notable changes to opurs will be documented in this file.

<!-- git-cliff: end of header -->
## 0.1.0 - 2026-12-29

The first release on crates.io. opurs encodes and decodes audio in the Opus format. It is
written in Rust and needs no C compiler.

opurs is a port of libopus, the reference implementation of Opus. For the same input, settings
and CPU, it returns the same packets and samples as a float build of the upstream commit
`02ba31e1` of 2026-12-12, which is newer than libopus 1.6.1. [PARITY.md](PARITY.md) lists the
changes since 1.6.1, how the two are compared, and the few exceptions.
