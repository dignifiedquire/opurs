# Changelog

All notable changes to opurs will be documented in this file.

<!-- git-cliff: end of header -->
## [0.1.1](https://github.com/dignifiedquire/opurs/compare/v0.1.0..v0.1.1) - 2027-01-02

### Features

- Add `encode_vec`, buffer sizes, constant settings and search by C function - ([4863de7](https://github.com/dignifiedquire/opurs/commit/4863de7a721bcd1162c7c631dead773a8210d274))
- Read and write packet extensions - ([85fb193](https://github.com/dignifiedquire/opurs/commit/85fb1931fcd1a5a0fa011fa8351cebda02e4600f))
- Split multistream packets into single streams - ([2e2cd9f](https://github.com/dignifiedquire/opurs/commit/2e2cd9fd65fd3f8ca5c66d91cb692932db564528))

### Refactor

- Load and store vectors without `unsafe` on x86 - ([d09972e](https://github.com/dignifiedquire/opurs/commit/d09972e2873622d89ca24da1e1792e73aee7c375))

### Documentation

- Add a docs.rs badge to the README - ([c20f01e](https://github.com/dignifiedquire/opurs/commit/c20f01e339ff0a0083418e74f4fa42af8b24ccc0))
- List SIMD on WebAssembly and drop `encode_vec` from the migration table - ([2c1d3c1](https://github.com/dignifiedquire/opurs/commit/2c1d3c14528e63084968a4250cee114dfe5bac8c))
- Measure the speed, memory and binary size again - ([826d919](https://github.com/dignifiedquire/opurs/commit/826d919d7c8860b9a53ba73fbe3b772e0a95c7a3))
- List all copyright holders of the ported code - ([75e1971](https://github.com/dignifiedquire/opurs/commit/75e1971a987162a2fbbcb8205163cc64e8ed37c4))
- State that `qext` can change streams with CELT - ([adff57f](https://github.com/dignifiedquire/opurs/commit/adff57f138a7bd54605c460401f03d4f46e9e011))

### Performance

- Create an encoder on the heap, without a copy on the stack - ([2f782b5](https://github.com/dignifiedquire/opurs/commit/2f782b592ba96a89ba00dd73474fbe1d1852ed7a))
- Add SIMD kernels for WebAssembly - ([f2dcb2c](https://github.com/dignifiedquire/opurs/commit/f2dcb2cfc74242504b3f618fed8d8fb301a19b70))
- Create an encoder with 6 kB of stack instead of 26 kB - ([7e1acd7](https://github.com/dignifiedquire/opurs/commit/7e1acd79bccf58366d4fe36186f97ad682c4491e))
- Create a decoder with 5 kB of stack instead of 42 kB - ([5231d23](https://github.com/dignifiedquire/opurs/commit/5231d238b3f03cf2c450b0441226de501127885b))
- Use 24 kB less memory for a mono encoder and 11 kB less for stereo - ([eb6058c](https://github.com/dignifiedquire/opurs/commit/eb6058c49d4920d3f172ae6cada543c1f63efabe))
- Make programs with an encoder and a decoder about 60 kB smaller - ([4fc2174](https://github.com/dignifiedquire/opurs/commit/4fc21740b76ca140c0b9347fd55d6091163fffbd))
- Encode up to 3 percent faster from complexity 7 on - ([2972dcb](https://github.com/dignifiedquire/opurs/commit/2972dcb867de7ed6b4f62ff05c0688c1c84463e0))
- Encode voice up to 6 percent faster with AVX2 - ([4845013](https://github.com/dignifiedquire/opurs/commit/4845013069ddda1ec3f08a3b1b2b051faccacc3c))
- Encode voice from 48 kHz 2 to 5 percent faster with AVX2 - ([7d6e240](https://github.com/dignifiedquire/opurs/commit/7d6e2404085831f0884ed828380170c71ce18ef0))
- Make programs up to 18 kB smaller - ([668c4f4](https://github.com/dignifiedquire/opurs/commit/668c4f415b3ca9400e0553c78ceef0e89b30487b))
- Encode music with low delay 2 percent faster on x86-64 - ([7d42680](https://github.com/dignifiedquire/opurs/commit/7d42680123f8caabb2b5cdf5a91ac18925a5aba6))
- Decode voice to 48 kHz 2 to 6 percent faster - ([dfcca22](https://github.com/dignifiedquire/opurs/commit/dfcca22208511d449d2858dc4e85decc8a2a962b))
- Decode voice 3 to 10 percent faster with AVX2 - ([9062c49](https://github.com/dignifiedquire/opurs/commit/9062c4915f7776d8790120536a743ba729a514d8))

### Testing

- Run the tests on WebAssembly and compare the output with C - ([2a976bb](https://github.com/dignifiedquire/opurs/commit/2a976bb295675a9040d6b803e9d337f6e0a0c032))
- Compare the bandwidth extension with C on real speech - ([9028236](https://github.com/dignifiedquire/opurs/commit/902823696ed64e24117e2e78bc7143a5bfa3f807))
- Fuzz multistream, projection, repacketizer and custom codec against C - ([4ce7001](https://github.com/dignifiedquire/opurs/commit/4ce7001f63d0b7a7d8ff7ac4ba0c00e0535d6c5c))
- Fuzz the codecs of single streams against C - ([e622d92](https://github.com/dignifiedquire/opurs/commit/e622d9290e203b8d6585dc5aec4508a64ab56078))
- Compare the library that users get with C - ([5706de1](https://github.com/dignifiedquire/opurs/commit/5706de142b7987bdb0b95ebeb8e3bba054428463))
- Measure the build of users in `codec_time` - ([815aeb4](https://github.com/dignifiedquire/opurs/commit/815aeb474b73751b6eb084663e38192c7947c35e))
- Compare QEXT and the neural features as users get them with C - ([fcbf6c1](https://github.com/dignifiedquire/opurs/commit/fcbf6c12fbb69563e78e97d912cd0036b8450df8))
- Compare the synthesis of the SILK decoder with C at the limits - ([f2bcdcc](https://github.com/dignifiedquire/opurs/commit/f2bcdcc9d3a11ff37d92a4555f013a7d52bd1daf))
- Compare deep PLC and DRED without OSCE with C - ([8988b00](https://github.com/dignifiedquire/opurs/commit/8988b00d2e803a1e16251663c263584670afdbf8))
- Compare wider ranges of input with C - ([7c76032](https://github.com/dignifiedquire/opurs/commit/7c76032a10b758e402a7bc2a04f9f146872b9104))
- Compare SILK and the neural networks with C at their limits - ([334bc6e](https://github.com/dignifiedquire/opurs/commit/334bc6e7ccdf826d9bec0436c10d0e4b0298c07c))

### Miscellaneous Tasks

- Extend the nightly run and keep the caches of main - ([c634697](https://github.com/dignifiedquire/opurs/commit/c6346977fbb819a219789c7b9e68ffa468cd0c7d))
- Split the two slowest jobs and retry the download of the test files - ([51dd4da](https://github.com/dignifiedquire/opurs/commit/51dd4da0c9b1639a8951772234285a547580c340))
- Link the reference tools on Linux - ([ef6c479](https://github.com/dignifiedquire/opurs/commit/ef6c479838a0fdb609870493495342464c0acd5e))


## 0.1.0 - 2026-12-29

The first release on crates.io. opurs encodes and decodes audio in the Opus format. It is
written in Rust and needs no C compiler.

opurs is a port of libopus, the reference implementation of Opus. For the same input, settings
and CPU, it returns the same packets and samples as a float build of the upstream commit
`02ba31e1` of 2026-12-12, which is newer than libopus 1.6.1. [PARITY.md](PARITY.md) lists the
changes since 1.6.1, how the two are compared, and the few exceptions.
