# Benchmarks

The runs behind [BENCHMARKS.md](../../BENCHMARKS.md), with a folder for each machine and a file for opurs and each build of libopus. [ranges.md](ranges.md) has the 95 percent ranges of all numbers.

## Update the numbers of opurs

A change to opurs does not need new runs of libopus. Commit the change, then:

```bash
cargo build --release -p opurs-tools --bin benchmark
benchmark=target/release/benchmark
$benchmark fetch                # Test vectors, DNN models and shipped libraries
$benchmark build opurs          # Programs from the last commit
$benchmark measure opurs --new  # 16 rounds
$benchmark report --write       # Tables of BENCHMARKS.md, and ranges.md
```

**Leave the machine alone while `measure` runs.** If something disturbed a round, `--replace 5 --reason "a backup ran"` measures it again.

On Linux, `--core 2` runs everything on one CPU. It has to be the one in the line `# core` of the files of libopus.

## Measure on another machine

This includes libopus, and prints the tables without changing the documents:

```bash
$benchmark build
$benchmark measure --output runs
$benchmark report runs
```

It runs on x86_64 Linux and on Macs with Apple silicon, and needs a clone with the full history. `--target i686-unknown-linux-gnu --dir target/benchmark-i686` builds for 32-bit x86, and `measure --dir target/benchmark-i686` runs that build.

## Measure libopus again

`measure c --new` does this. It is necessary if:

- opurs encodes other packets, because they are the input for decoding
- the cases or builds in `plan.rs`, a shipped library, a compiler or its flags have changed
- the CPU is another one, or a control differs by more than 1 percent
- `codec_time` calls libopus in another way

`measure` and `report` stop in all cases except the last one, which no check notices.

## Method

- **Run:** a process of `codec_time` codes the same 5 seconds of audio several times. The first pass is not timed, and its output is checked. All decoders get the packets that opurs encodes at complexity 10.
- **Time:** the wall-clock time of the other passes. The files also have CPU cycles and instructions, which only give the clock rate above the summary tables.
- **Round:** one run of each build in each case. The builds take turns, and another one starts in each round.
- **Function order:** it changes the speed of a program. Each program therefore exists in eight orders, and the rounds take them in turn. The shipped libraries keep their order.
- **Memory pages:** a program can be slower for as long as its file stays in memory. Each round therefore uses fresh copies.
- **DNN features:** the libraries of Debian and Arch have them. Where they matter, "times as fast" compares these two with an opurs that has the same features. The column for opurs is the build without the features, or in their table the build with those of Debian, and for DRED with those of Arch.
- **Efficiency cores:** on macOS, a run with more than 1 percent of its instructions on them is refused.
- **Ranges:** a bootstrap over the rounds. It draws as many rounds as there are, with replacement, and computes the result again, 2000 times.
- **Controls:** a few cases of libopus run in every round of every file. They show how much the speed of the machine differs between two sessions, and that makes the ranges of "times as fast" wider.
- **Not in the ranges:** other machines, other audio, the position of the codec's state on the heap, and differences between sessions that no control shows. The ranges of the times cover only the rounds of a single session.

## Memory and binary size

```bash
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
./scripts/shipped_flags.sh chromium cargo run --release -p opurs-tools --bin codec_memory
./scripts/binary_size.sh
```

After a change of opurs, `./scripts/binary_size.sh opurs` measures only the programs of opurs.
