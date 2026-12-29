# Benchmarks

This document compares opurs with the builds of libopus that people ship, in speed, memory
and binary size.

- **Speed:** the program [`benchmark`](DEVELOPMENT.md#benchmark) measures all ratios and
  writes the tables with them. [`opurs-tools/benchmarks`](opurs-tools/benchmarks) has a row
  for each run, and a test fails if the tables do not follow from these rows.
- **Build of opurs:** all ratios are for Cargo's default release profile. An application that
  depends on opurs gets this profile unless it sets its own.
- **Memory and binary size:** `codec_memory` and `scripts/binary_size.sh` measure them. The
  numbers are for commit `54f1a811`.

## Summary

A ratio is the number of CPU cycles that opurs takes, divided by the number that C takes.
Below 1, opurs is faster. The brackets have the 95 percent range of a ratio, and
[Method](#method) describes what this range covers.

The table shows the lowest and the highest ratio of each build of C, over all cases below
without an active DNN feature.

<!-- table summary -->

| C build | x86_64 | aarch64 | i686 |
| --- | --- | --- | --- |
| Chromium | 0.650 [0.649, 0.651] to 0.872 [0.869, 0.874] | 0.554 [0.531, 0.570] to 0.870 [0.868, 0.872] | 0.677 [0.676, 0.679] to 0.923 [0.920, 0.925] |
| Firefox | 0.465 [0.464, 0.465] to 0.859 [0.858, 0.861] | 0.568 [0.541, 0.582] to 0.796 [0.795, 0.798] | - |
| Debian, decoding of voice or with loss | 0.335 [0.335, 0.335] to 0.703 [0.702, 0.704] | - | - |
| Debian, other cases | 0.574 [0.573, 0.575] to 0.763 [0.760, 0.765] | - | - |
| Arch, decoding of voice or with loss | 0.338 [0.336, 0.338] to 0.712 [0.711, 0.713] | - | - |
| Arch, other cases | 0.578 [0.577, 0.579] to 0.774 [0.771, 0.776] | - | - |
| Homebrew | 0.579 [0.578, 0.581] to 0.802 [0.801, 0.803] | 0.549 [0.549, 0.550] to 0.801 [0.800, 0.803] | - |
| Upstream | 0.588 [0.587, 0.589] to 0.862 [0.861, 0.864] | 0.693 [0.659, 0.713] to 0.959 [0.957, 0.961] | - |
| Fixed-point | - | 0.527 [0.523, 0.531] to 0.934 [0.932, 0.938] | - |

<!-- end of table -->

- opurs takes fewer cycles than every build of C in every case below, also with the DNN
  features.
- The closest case on x86_64 is NoLACE, and without an active DNN feature it is the decoding of
  5.1 against Chromium. On aarch64 it is the decoding of projection against Upstream, and on i686
  the encoding of voice at 12 kbps with complexity 2.
- Voice decoding against Debian and Arch is far ahead, because their libraries compute the
  features for the speech enhancement even while the enhancement is off. opurs skips them. The
  builds without speech enhancement show the codec itself. These are Chromium, Firefox, Homebrew
  and Upstream.

<!-- table machines -->

| Machine | x86_64 | aarch64 | i686 |
| --- | --- | --- | --- |
| cpu | AMD EPYC 7302P 16-Core Processor | Apple M4 Max | AMD EPYC 7302P 16-Core Processor |
| system | Linux 6.12.121+deb13-amd64 | Darwin 27.3.0 | Linux 6.12.121+deb13-amd64 |

<!-- end of table -->

## Speed

- **Voice** is mono from the IETF test vector 6. At 12 and 16 kbps the packets use SILK, and
  at 32 kbps SILK and CELT together, the hybrid mode of Opus.
- **Music** is stereo from the IETF test vector 1, and the packets use CELT. The 5.1 and
  projection audio is mixed from the same music. Projection is first-order ambisonics with
  four channels.
- **Settings:** a frame has 20 ms and the bitrate varies, unless a case says otherwise. "5 ms"
  is the low-delay application, "CBR" a constant bitrate, and "FEC" the forward error
  correction for 20 percent loss. "Loss" means that every fifth packet is lost. With FEC, the
  decoder recovers it from the next packet, and without FEC it conceals it.
- **16 kHz:** the resampler of opurs converts the clip once, before the measurement. opurs and
  C code the same samples.
- **Complexity:** for encoding, the first table of each machine has 5 and 10, and the second
  adds 2 and 9. The default of libopus is 9 for encoding and 0 for decoding, and all decoding
  cases without a DNN feature have 0.
- **Not measured:** DTX, frames of 40 and 60 ms, and 96 kHz audio with QEXT.

For voice decoding and for lost packets, opurs has the DNN features of Debian's and Arch's
libraries when it is compared with them, and none of the features is active. In all other
cases it is built without them. Firefox has no projection API.

### x86_64

<!-- table x86_64 -->

| Case | Complexity | Chromium | Firefox | Debian | Arch | Homebrew | Upstream |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Encode voice, 12 kbps | 5 | 0.761 [0.760, 0.762] | 0.679 [0.678, 0.680] | 0.688 [0.687, 0.688] | 0.682 [0.681, 0.683] | 0.666 [0.665, 0.667] | 0.722 [0.721, 0.723] |
| Encode voice, 12 kbps | 10 | 0.656 [0.654, 0.658] | 0.465 [0.464, 0.465] | 0.599 [0.599, 0.600] | 0.581 [0.580, 0.582] | 0.579 [0.578, 0.581] | 0.618 [0.617, 0.618] |
| Encode voice, 32 kbps | 5 | 0.769 [0.768, 0.771] | 0.690 [0.690, 0.692] | 0.697 [0.696, 0.699] | 0.693 [0.692, 0.695] | 0.678 [0.678, 0.680] | 0.729 [0.728, 0.731] |
| Encode voice, 32 kbps | 10 | 0.673 [0.671, 0.674] | 0.491 [0.491, 0.492] | 0.616 [0.615, 0.617] | 0.600 [0.599, 0.601] | 0.601 [0.600, 0.602] | 0.634 [0.634, 0.635] |
| Encode music, 64 kbps | 5 | 0.697 [0.696, 0.699] | 0.610 [0.610, 0.612] | 0.574 [0.573, 0.575] | 0.578 [0.577, 0.579] | 0.636 [0.635, 0.637] | 0.588 [0.587, 0.589] |
| Encode music, 64 kbps | 10 | 0.740 [0.739, 0.741] | 0.668 [0.667, 0.669] | 0.633 [0.632, 0.634] | 0.638 [0.637, 0.639] | 0.662 [0.660, 0.662] | 0.654 [0.653, 0.655] |
| Encode music, 128 kbps | 5 | 0.719 [0.717, 0.722] | 0.647 [0.646, 0.649] | 0.610 [0.609, 0.613] | 0.619 [0.618, 0.621] | 0.666 [0.665, 0.669] | 0.629 [0.628, 0.632] |
| Encode music, 128 kbps | 10 | 0.764 [0.762, 0.766] | 0.701 [0.699, 0.703] | 0.665 [0.663, 0.667] | 0.675 [0.673, 0.676] | 0.691 [0.689, 0.692] | 0.693 [0.691, 0.694] |
| Decode voice, 12 kbps | 0 | 0.650 [0.649, 0.651] | 0.688 [0.687, 0.689] | 0.361 [0.361, 0.362] | 0.357 [0.356, 0.358] | 0.635 [0.634, 0.636] | 0.670 [0.669, 0.671] |
| Decode voice, 32 kbps | 0 | 0.723 [0.722, 0.726] | 0.716 [0.715, 0.719] | 0.463 [0.463, 0.465] | 0.463 [0.462, 0.465] | 0.674 [0.674, 0.678] | 0.730 [0.729, 0.734] |
| Decode music, 64 kbps | 0 | 0.807 [0.804, 0.809] | 0.725 [0.722, 0.726] | 0.634 [0.632, 0.635] | 0.638 [0.636, 0.639] | 0.661 [0.658, 0.661] | 0.674 [0.670, 0.676] |
| Decode music, 128 kbps | 0 | 0.829 [0.826, 0.832] | 0.760 [0.757, 0.763] | 0.696 [0.693, 0.698] | 0.699 [0.696, 0.702] | 0.699 [0.697, 0.702] | 0.717 [0.714, 0.721] |
| Encode 5.1, 256 kbps | 5 | 0.743 [0.742, 0.745] | 0.653 [0.652, 0.654] | 0.627 [0.626, 0.628] | 0.631 [0.630, 0.632] | 0.692 [0.692, 0.693] | 0.651 [0.649, 0.652] |
| Encode 5.1, 256 kbps | 10 | 0.769 [0.768, 0.770] | 0.697 [0.696, 0.697] | 0.663 [0.662, 0.663] | 0.668 [0.667, 0.668] | 0.700 [0.699, 0.700] | 0.690 [0.689, 0.691] |
| Decode 5.1, 256 kbps | 0 | 0.872 [0.869, 0.874] | 0.798 [0.796, 0.800] | 0.712 [0.710, 0.714] | 0.716 [0.714, 0.717] | 0.725 [0.722, 0.726] | 0.734 [0.732, 0.738] |
| Encode projection, 192 kbps | 5 | 0.718 [0.717, 0.719] | - | 0.615 [0.614, 0.616] | 0.618 [0.617, 0.619] | 0.673 [0.672, 0.674] | 0.628 [0.628, 0.630] |
| Encode projection, 192 kbps | 10 | 0.743 [0.741, 0.744] | - | 0.644 [0.643, 0.645] | 0.649 [0.648, 0.650] | 0.668 [0.667, 0.669] | 0.686 [0.685, 0.688] |
| Decode projection, 192 kbps | 0 | 0.836 [0.835, 0.839] | - | 0.746 [0.745, 0.748] | 0.750 [0.749, 0.752] | 0.758 [0.757, 0.760] | 0.733 [0.731, 0.736] |

<!-- end of table -->

More settings:

<!-- table x86_64 more -->

| Case | Complexity | Chromium | Firefox | Debian | Arch | Homebrew | Upstream |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Encode voice, 12 kbps | 2 | 0.844 [0.842, 0.847] | 0.717 [0.715, 0.720] | 0.760 [0.758, 0.762] | 0.771 [0.769, 0.773] | 0.755 [0.753, 0.758] | 0.786 [0.784, 0.789] |
| Encode voice, 32 kbps | 9 | 0.673 [0.671, 0.674] | 0.491 [0.491, 0.492] | 0.616 [0.615, 0.617] | 0.600 [0.599, 0.600] | 0.601 [0.600, 0.602] | 0.635 [0.634, 0.636] |
| Encode music, 64 kbps | 2 | 0.688 [0.687, 0.689] | 0.646 [0.645, 0.647] | 0.643 [0.642, 0.644] | 0.646 [0.645, 0.647] | 0.648 [0.647, 0.649] | 0.662 [0.661, 0.663] |
| Encode music, 64 kbps | 9 | 0.740 [0.739, 0.743] | 0.668 [0.667, 0.670] | 0.633 [0.632, 0.635] | 0.638 [0.637, 0.640] | 0.662 [0.660, 0.664] | 0.655 [0.653, 0.657] |
| Encode voice, 16 kbps, 16 kHz | 5 | 0.752 [0.751, 0.753] | 0.676 [0.675, 0.676] | 0.670 [0.669, 0.671] | 0.664 [0.663, 0.665] | 0.649 [0.648, 0.650] | 0.705 [0.704, 0.706] |
| Decode voice, 16 kbps, 16 kHz | 0 | 0.769 [0.768, 0.772] | 0.859 [0.858, 0.861] | 0.335 [0.335, 0.335] | 0.338 [0.336, 0.338] | 0.802 [0.801, 0.803] | 0.862 [0.861, 0.864] |
| Encode voice, 32 kbps, 10 ms | 5 | 0.787 [0.785, 0.789] | 0.722 [0.721, 0.724] | 0.721 [0.720, 0.723] | 0.711 [0.709, 0.712] | 0.704 [0.703, 0.706] | 0.746 [0.744, 0.747] |
| Decode voice, 32 kbps, 10 ms | 0 | 0.733 [0.732, 0.735] | 0.725 [0.725, 0.726] | 0.696 [0.695, 0.698] | 0.698 [0.697, 0.700] | 0.690 [0.689, 0.691] | 0.741 [0.740, 0.743] |
| Encode voice, 32 kbps, FEC | 5 | 0.767 [0.764, 0.768] | 0.697 [0.694, 0.698] | 0.690 [0.688, 0.692] | 0.691 [0.688, 0.692] | 0.678 [0.676, 0.679] | 0.719 [0.717, 0.721] |
| Decode voice, 32 kbps, FEC, loss | 0 | 0.716 [0.714, 0.717] | 0.712 [0.711, 0.713] | 0.469 [0.468, 0.471] | 0.470 [0.469, 0.471] | 0.674 [0.672, 0.674] | 0.730 [0.729, 0.732] |
| Decode voice, 32 kbps, loss | 0 | 0.711 [0.709, 0.712] | 0.710 [0.709, 0.710] | 0.492 [0.491, 0.494] | 0.493 [0.493, 0.494] | 0.672 [0.671, 0.673] | 0.727 [0.725, 0.728] |
| Decode music, 64 kbps, loss | 0 | 0.857 [0.855, 0.860] | 0.730 [0.728, 0.731] | 0.703 [0.702, 0.704] | 0.712 [0.711, 0.713] | 0.728 [0.727, 0.730] | 0.735 [0.732, 0.737] |
| Encode music, 128 kbps, 5 ms | 5 | 0.778 [0.776, 0.780] | 0.733 [0.732, 0.736] | 0.716 [0.715, 0.719] | 0.723 [0.722, 0.725] | 0.731 [0.729, 0.733] | 0.729 [0.727, 0.732] |
| Encode music, 128 kbps, 5 ms | 10 | 0.803 [0.801, 0.804] | 0.761 [0.760, 0.762] | 0.744 [0.742, 0.745] | 0.752 [0.751, 0.753] | 0.743 [0.742, 0.744] | 0.765 [0.763, 0.766] |
| Decode music, 128 kbps, 5 ms | 0 | 0.869 [0.865, 0.873] | 0.839 [0.836, 0.842] | 0.763 [0.760, 0.765] | 0.774 [0.771, 0.776] | 0.762 [0.759, 0.764] | 0.796 [0.793, 0.800] |
| Encode music, 128 kbps, CBR | 5 | 0.719 [0.717, 0.721] | 0.647 [0.645, 0.648] | 0.610 [0.609, 0.611] | 0.618 [0.617, 0.620] | 0.667 [0.665, 0.668] | 0.629 [0.627, 0.631] |

<!-- end of table -->

### aarch64

The libraries of Debian and Arch do not run on macOS. Android ships libopus with fixed-point
arithmetic, and the column "Fixed-point" has such a build.

<!-- table aarch64 -->

| Case | Complexity | Chromium | Firefox | Homebrew | Upstream | Fixed-point |
| --- | --- | --- | --- | --- | --- | --- |
| Encode voice, 12 kbps | 5 | 0.774 [0.772, 0.776] | 0.711 [0.710, 0.712] | 0.736 [0.735, 0.737] | 0.819 [0.818, 0.821] | 0.849 [0.848, 0.851] |
| Encode voice, 12 kbps | 10 | 0.745 [0.743, 0.748] | 0.692 [0.691, 0.693] | 0.549 [0.549, 0.550] | 0.769 [0.764, 0.773] | 0.830 [0.828, 0.831] |
| Encode voice, 32 kbps | 5 | 0.764 [0.762, 0.765] | 0.703 [0.702, 0.704] | 0.723 [0.723, 0.725] | 0.812 [0.812, 0.814] | 0.847 [0.846, 0.849] |
| Encode voice, 32 kbps | 10 | 0.742 [0.739, 0.743] | 0.686 [0.685, 0.686] | 0.560 [0.559, 0.560] | 0.767 [0.765, 0.768] | 0.822 [0.821, 0.823] |
| Encode music, 64 kbps | 5 | 0.722 [0.721, 0.724] | 0.642 [0.641, 0.643] | 0.636 [0.635, 0.638] | 0.782 [0.781, 0.784] | 0.823 [0.822, 0.825] |
| Encode music, 64 kbps | 10 | 0.759 [0.755, 0.764] | 0.670 [0.668, 0.671] | 0.661 [0.659, 0.662] | 0.830 [0.823, 0.835] | 0.808 [0.806, 0.810] |
| Encode music, 128 kbps | 5 | 0.746 [0.745, 0.747] | 0.678 [0.677, 0.680] | 0.672 [0.671, 0.673] | 0.817 [0.816, 0.818] | 0.816 [0.815, 0.818] |
| Encode music, 128 kbps | 10 | 0.794 [0.791, 0.795] | 0.703 [0.702, 0.703] | 0.696 [0.695, 0.696] | 0.866 [0.862, 0.869] | 0.795 [0.794, 0.796] |
| Decode voice, 12 kbps | 0 | 0.578 [0.571, 0.585] | 0.572 [0.567, 0.580] | 0.718 [0.711, 0.728] | 0.765 [0.753, 0.777] | 0.763 [0.755, 0.778] |
| Decode voice, 32 kbps | 0 | 0.643 [0.637, 0.651] | 0.632 [0.626, 0.640] | 0.692 [0.686, 0.701] | 0.852 [0.845, 0.864] | 0.671 [0.665, 0.680] |
| Decode music, 64 kbps | 0 | 0.684 [0.679, 0.689] | 0.664 [0.659, 0.668] | 0.562 [0.558, 0.567] | 0.880 [0.872, 0.889] | 0.527 [0.523, 0.531] |
| Decode music, 128 kbps | 0 | 0.742 [0.741, 0.745] | 0.708 [0.706, 0.709] | 0.633 [0.633, 0.635] | 0.890 [0.889, 0.893] | 0.609 [0.607, 0.611] |
| Encode 5.1, 256 kbps | 5 | 0.772 [0.771, 0.773] | 0.704 [0.704, 0.705] | 0.702 [0.701, 0.702] | 0.837 [0.836, 0.839] | 0.867 [0.866, 0.868] |
| Encode 5.1, 256 kbps | 10 | 0.791 [0.790, 0.800] | 0.714 [0.713, 0.714] | 0.709 [0.708, 0.709] | 0.862 [0.858, 0.871] | 0.838 [0.837, 0.839] |
| Decode 5.1, 256 kbps | 0 | 0.732 [0.729, 0.733] | 0.706 [0.704, 0.707] | 0.619 [0.617, 0.619] | 0.909 [0.908, 0.910] | 0.585 [0.582, 0.586] |
| Encode projection, 192 kbps | 5 | 0.751 [0.749, 0.752] | - | 0.674 [0.671, 0.674] | 0.822 [0.812, 0.823] | 0.815 [0.813, 0.817] |
| Encode projection, 192 kbps | 10 | 0.756 [0.755, 0.757] | - | 0.658 [0.657, 0.659] | 0.858 [0.852, 0.863] | 0.755 [0.754, 0.757] |
| Decode projection, 192 kbps | 0 | 0.737 [0.735, 0.739] | - | 0.636 [0.634, 0.637] | 0.959 [0.957, 0.961] | 0.638 [0.632, 0.639] |

<!-- end of table -->

More settings:

<!-- table aarch64 more -->

| Case | Complexity | Chromium | Firefox | Homebrew | Upstream | Fixed-point |
| --- | --- | --- | --- | --- | --- | --- |
| Encode voice, 12 kbps | 2 | 0.870 [0.868, 0.872] | 0.796 [0.795, 0.798] | 0.801 [0.800, 0.803] | 0.910 [0.908, 0.912] | 0.934 [0.932, 0.938] |
| Encode voice, 32 kbps | 9 | 0.738 [0.735, 0.741] | 0.686 [0.685, 0.686] | 0.560 [0.559, 0.560] | 0.767 [0.763, 0.770] | 0.902 [0.900, 0.903] |
| Encode music, 64 kbps | 2 | 0.669 [0.667, 0.671] | 0.592 [0.590, 0.594] | 0.590 [0.588, 0.592] | 0.742 [0.739, 0.744] | 0.756 [0.753, 0.758] |
| Encode music, 64 kbps | 9 | 0.763 [0.755, 0.768] | 0.671 [0.670, 0.672] | 0.662 [0.660, 0.662] | 0.832 [0.825, 0.837] | 0.914 [0.912, 0.916] |
| Encode voice, 16 kbps, 16 kHz | 5 | 0.759 [0.757, 0.760] | 0.716 [0.715, 0.717] | 0.744 [0.743, 0.745] | 0.800 [0.799, 0.802] | 0.837 [0.836, 0.839] |
| Decode voice, 16 kbps, 16 kHz | 0 | 0.554 [0.531, 0.570] | 0.568 [0.541, 0.582] | 0.652 [0.621, 0.668] | 0.693 [0.659, 0.713] | 0.686 [0.656, 0.705] |
| Encode voice, 32 kbps, 10 ms | 5 | 0.769 [0.768, 0.770] | 0.714 [0.712, 0.714] | 0.738 [0.737, 0.739] | 0.831 [0.829, 0.832] | 0.867 [0.865, 0.868] |
| Decode voice, 32 kbps, 10 ms | 0 | 0.653 [0.647, 0.658] | 0.634 [0.629, 0.640] | 0.685 [0.680, 0.690] | 0.858 [0.851, 0.865] | 0.678 [0.674, 0.684] |
| Encode voice, 32 kbps, FEC | 5 | 0.775 [0.774, 0.776] | 0.724 [0.724, 0.725] | 0.735 [0.735, 0.736] | 0.810 [0.810, 0.812] | 0.846 [0.844, 0.847] |
| Decode voice, 32 kbps, FEC, loss | 0 | 0.643 [0.640, 0.647] | 0.641 [0.638, 0.646] | 0.701 [0.698, 0.705] | 0.857 [0.852, 0.864] | 0.684 [0.680, 0.689] |
| Decode voice, 32 kbps, loss | 0 | 0.654 [0.652, 0.659] | 0.657 [0.654, 0.662] | 0.717 [0.716, 0.724] | 0.877 [0.872, 0.887] | 0.701 [0.697, 0.707] |
| Decode music, 64 kbps, loss | 0 | 0.769 [0.767, 0.771] | 0.719 [0.715, 0.721] | 0.707 [0.706, 0.710] | 0.939 [0.935, 0.941] | 0.710 [0.707, 0.713] |
| Encode music, 128 kbps, 5 ms | 5 | 0.750 [0.749, 0.751] | 0.672 [0.671, 0.673] | 0.656 [0.655, 0.656] | 0.805 [0.802, 0.806] | 0.775 [0.774, 0.776] |
| Encode music, 128 kbps, 5 ms | 10 | 0.800 [0.799, 0.804] | 0.713 [0.713, 0.714] | 0.700 [0.700, 0.701] | 0.867 [0.864, 0.868] | 0.771 [0.770, 0.772] |
| Decode music, 128 kbps, 5 ms | 0 | 0.764 [0.763, 0.767] | 0.733 [0.732, 0.736] | 0.671 [0.670, 0.674] | 0.882 [0.879, 0.885] | 0.640 [0.639, 0.642] |
| Encode music, 128 kbps, CBR | 5 | 0.746 [0.745, 0.747] | 0.678 [0.677, 0.679] | 0.671 [0.670, 0.672] | 0.816 [0.815, 0.818] | 0.815 [0.814, 0.817] |

<!-- end of table -->

- **Fixed-point at complexity 9:** against this build, the ratio is 0.90 for voice at 32 kbps and
  0.91 for music at 64 kbps. At complexity 10 it is 0.82 and 0.81. The fixed-point build analyzes
  the signal only at 10. opurs and the float builds do it from 7 up, so for them 9 and 10 cost
  the same.
- **Instructions:** in some cases, opurs runs more instructions than Upstream and still takes
  fewer cycles. For the decoding of projection it is 17 percent more.
- **Voice at 16 kHz:** the cycles of opurs differ by up to 11 percent between the runs of this
  decoding case, with the same instructions. Its ranges are therefore wider than all others.

### i686

The 32-bit programs run on the same EPYC as those for x86_64. The cases with 5.1 and projection
are left out.

<!-- table i686 -->

| Case | Complexity | Chromium |
| --- | --- | --- |
| Encode voice, 12 kbps | 5 | 0.860 [0.857, 0.861] |
| Encode voice, 12 kbps | 10 | 0.697 [0.696, 0.698] |
| Encode voice, 32 kbps | 5 | 0.841 [0.839, 0.844] |
| Encode voice, 32 kbps | 10 | 0.702 [0.701, 0.703] |
| Encode music, 64 kbps | 5 | 0.709 [0.706, 0.711] |
| Encode music, 64 kbps | 10 | 0.733 [0.732, 0.735] |
| Encode music, 128 kbps | 5 | 0.718 [0.717, 0.720] |
| Encode music, 128 kbps | 10 | 0.746 [0.744, 0.748] |
| Decode voice, 12 kbps | 0 | 0.726 [0.726, 0.731] |
| Decode voice, 32 kbps | 0 | 0.746 [0.744, 0.747] |
| Decode music, 64 kbps | 0 | 0.767 [0.764, 0.769] |
| Decode music, 128 kbps | 0 | 0.789 [0.786, 0.791] |

<!-- end of table -->

More settings:

<!-- table i686 more -->

| Case | Complexity | Chromium |
| --- | --- | --- |
| Encode voice, 12 kbps | 2 | 0.923 [0.920, 0.925] |
| Encode voice, 32 kbps | 9 | 0.702 [0.701, 0.703] |
| Encode music, 64 kbps | 2 | 0.677 [0.676, 0.679] |
| Encode music, 64 kbps | 9 | 0.734 [0.732, 0.735] |
| Encode voice, 16 kbps, 16 kHz | 5 | 0.850 [0.849, 0.854] |
| Decode voice, 16 kbps, 16 kHz | 0 | 0.842 [0.840, 0.845] |
| Encode voice, 32 kbps, 10 ms | 5 | 0.869 [0.867, 0.872] |
| Decode voice, 32 kbps, 10 ms | 0 | 0.761 [0.758, 0.762] |
| Encode voice, 32 kbps, FEC | 5 | 0.859 [0.858, 0.863] |
| Decode voice, 32 kbps, FEC, loss | 0 | 0.750 [0.749, 0.750] |
| Decode voice, 32 kbps, loss | 0 | 0.758 [0.757, 0.759] |
| Decode music, 64 kbps, loss | 0 | 0.841 [0.837, 0.842] |
| Encode music, 128 kbps, 5 ms | 5 | 0.766 [0.764, 0.767] |
| Encode music, 128 kbps, 5 ms | 10 | 0.780 [0.778, 0.781] |
| Decode music, 128 kbps, 5 ms | 0 | 0.813 [0.810, 0.817] |
| Encode music, 128 kbps, CBR | 5 | 0.719 [0.717, 0.721] |

<!-- end of table -->

### DNN features

These ratios compare opurs with the libraries of Debian and Arch on the x86_64 machine, and
both sides have the same features on. All cases use voice at 12 kbps, except DRED. DRED
encodes voice at 32 kbps with 10 percent expected packet loss and 480 ms of redundancy. "-"
means that a library does not have the feature.

<!-- table x86_64 DNN -->

| Case | Complexity | Debian | Arch |
| --- | --- | --- | --- |
| Speech enhancement off | 0 | 0.361 [0.361, 0.362] | 0.357 [0.356, 0.358] |
| LACE | 6 | 0.826 [0.823, 0.828] | 0.808 [0.805, 0.813] |
| NoLACE | 7 | 0.915 [0.912, 0.918] | 0.919 [0.917, 0.924] |
| Bandwidth extension | 4 | 0.790 [0.788, 0.793] | - |
| Deep PLC, every fifth packet lost | 5 | 0.809 [0.806, 0.811] | 0.796 [0.794, 0.799] |
| DRED encoding | 10 | - | 0.647 [0.646, 0.648] |

<!-- end of table -->

- LACE makes the decoding of voice in opurs about 4 times as expensive as with the enhancement
  off, and NoLACE about 10 times. In the libraries it is about 2 and 4 times, because they compute
  the features in every case.
- Chromium, Firefox and Homebrew do not ship this code, so they have no column.

## Output

Against a C build of the same libopus version with the same rounding, every packet and every
sample of opurs is equal. The row Upstream shows this on x86_64. The parity tests check it on
x86_64, i686, aarch64 and 32-bit ARM, against a float build without `FLOAT_APPROX` and with
`-ffp-contract=off`. [PARITY.md](PARITY.md#where-the-comparisons-run) describes them.

All other numbers compare opurs with another version of libopus, or with a build that rounds in
other places. A low number says only that the two builds differ:

- **What counts:** each case has 5 seconds of audio, and it counts only if every packet or every
  sample is equal. A single different bit is enough to leave it out.
- **Quality and compatibility:** the numbers say nothing about them. Every Opus decoder plays the
  packets of all these builds.
- **Number of cases:** Firefox has no projection API, and i686 leaves out 5.1 and projection. Only
  Debian and Arch have cases with DNN features, and opurs has the same features there.

Encoding, cases with equal packets:

<!-- table output encode -->

| C build | x86_64 | aarch64 | i686 |
| --- | --- | --- | --- |
| Chromium | 0 of 22 | 0 of 22 | 0 of 18 |
| Firefox | 5 of 20 | 5 of 20 | - |
| Debian | 0 of 22 | - | - |
| Arch | 0 of 23 | - | - |
| Homebrew | 0 of 22 | 0 of 22 | - |
| Upstream | 22 of 22 | 6 of 22 | - |
| Fixed-point | - | 0 of 22 | - |

<!-- end of table -->

- **libopus 1.6.1** has no equal case. All builds except Firefox and Upstream are of this version.
  opurs follows a newer commit, which codes almost every SILK packet and the first CELT frame
  differently. [PARITY.md](PARITY.md#reference) lists all changes.
- **Firefox** has a version between the two. It has the change to SILK, and five cases with voice
  are equal.

Decoding, cases with equal samples. opurs and C decode the same packets:

<!-- table output decode -->

| C build | x86_64 | aarch64 | i686 |
| --- | --- | --- | --- |
| Chromium | 11 of 12 | 5 of 12 | 9 of 10 |
| Firefox | 10 of 11 | 11 of 11 | - |
| Debian | 6 of 16 | - | - |
| Arch | 13 of 15 | - | - |
| Homebrew | 5 of 12 | 6 of 12 | - |
| Upstream | 12 of 12 | 5 of 12 | - |
| Fixed-point | - | 2 of 12 | - |

<!-- end of table -->

- **On x86_64 and i686,** Chromium and Arch decode almost every case like opurs. Music with lost
  packets differs, and for Arch also deep PLC, because the concealment changed after 1.6.1. Firefox
  differs in the same case with music, but the reason is not known.
- **On aarch64,** the newer commit has NEON kernels that fuse multiply-adds, so they round once
  instead of twice. 1.6.1 does not have them. Firefox does, and all its cases are equal.
- **Debian and Homebrew** use `FLOAT_APPROX`, which replaces `celt_log2` and `celt_exp2` with
  polynomial approximations. No case with music is equal.
- **Fixed-point** rounds in other places. Its two equal cases are voice with SILK alone, which
  every build decodes with integers.

**Upstream on aarch64** has the same libopus as opurs, but differs in both tables. The flags of
CMake let Apple clang fuse multiply-adds in all of the C code. The parity tests build C without
this, and find no difference.

## C builds people ship

| Build | Arithmetic | Compiler and flags | `FLOAT_APPROX` | DNN features | C in the tables above |
|---|---|---|---|---|---|
| Chromium (also WebRTC and Electron) | float | clang `-O3`, `-ffp-contract=off` | no | none | built with these flags |
| Firefox | float on every platform | clang, `-O3` on macOS and in Linux PGO builds, `-O2` otherwise, `-ffp-contract=off` | no | none | the libraries of Firefox 162.0.2 for Linux and macOS |
| Debian, Ubuntu | float, fixed-point on arm, armel, mips and mipsel | autotools, gcc `-O2` | yes (the autotools default on x86, ARM, aarch64, POWER and ia64) | deep PLC, speech enhancement, bandwidth extension | Debian's library |
| Fedora | float, fixed-point on arm, aarch64 and ppc64 | autotools, gcc `-O2` | yes | none | not measured |
| Arch | float | Meson, gcc `-O2`, assembly disabled | no (the Meson default) | deep PLC, speech enhancement, DRED | Arch's library |
| Homebrew | float | autotools, clang `-Os` on macOS, gcc `-O2 -march=core2` on x86_64 Linux | yes | none | Homebrew's libraries for Linux and macOS |
| Android platform | fixed-point, 16-bit internal resolution | clang `-O2`, NEON on ARM | not applicable | none | "Fixed-point", libopus's autotools build with these settings, on aarch64 |
| CMake `Release` builds | float | `-O3` | no (the CMake default) | off by default | "Upstream", the commit that opurs follows, built with these flags |

`scripts/shipped_flags.sh` holds the complete flags of each build and links to the build
files they come from.

Ratios against C include more than the speed of the same code:

- **Versions:** the libraries of Debian, Arch and Homebrew are libopus 1.6.1, and the columns
  Chromium and Fixed-point have a build of 1.6.1. Firefox's library is an upstream commit after
  1.6.1, and it reports its version as "unknown". opurs follows a newer commit, which the column
  Upstream has too. Ratios against the other columns therefore include what upstream gained since
  then.
- **Chromium and Android:** Chromium adds two small patches to 1.6.1, which the tables leave out.
  Android ships libopus 1.5.
- **Different packets:** in most encoding cases, the packets of C differ from those of opurs, as
  [Output](#output) explains. The two then make other decisions, and do not do exactly the same
  work. Decoding always has the same packets as input.
- **Projection:** opurs and Upstream mix projection audio with newer matrices than 1.6.1, so
  only the column Upstream does the same work when encoding it.
- **Fixed-point:** this build does other arithmetic than opurs, and it analyzes the signal only
  at complexity 10.
- **Custom modes:** Debian, Fedora and Arch enable them. They switch off a faster
  de-emphasis in C's stereo decoder. On aarch64, that de-emphasis also uses NEON after
  libopus 1.6.1, and opurs does the same without `qext`.
- **Instruction sets:** Firefox has no AVX2 code. opurs with AVX2 meets C with SSE4.1
  there.
- **Link-time optimization and profiles:** Arch and Fedora use the former, Firefox and
  official Chromium builds use both. The build with Chromium's flags has neither.

## Method

- **A run** is a process of `codec_cycles` that codes 5 seconds of audio several times. It first
  codes the audio once without counting, hashes the output, and checks the number of frames,
  the mode of the packets and the FEC data. Then it counts the cycles of the other passes. Both
  sides decode the same packets, which opurs encoded at complexity 10.
- **Cycles:** on Linux, the counters of the CPU count the cycles in user mode. On macOS, the
  cycles are an estimate and include the kernel. The system tells the cycles and instructions on
  the performance cores, and their quotient times all instructions gives the cycles.
- **A round** has one run of each build in each case. The builds take turns, and another build
  starts in each round. The last table of this section has the number of rounds.
- **Function order:** the order of the functions in a program changes its speed. Each program
  therefore exists in eight orders, for opurs and for C built with flags, and the rounds use them
  in turn. The shipped libraries keep their order.
- **Memory pages:** a program can run slower for as long as its file stays in memory, depending
  on the pages it lands in. Each round therefore uses fresh copies of the programs and
  libraries.
- **A ratio** divides the median of opurs by the median of C.
- **The 95 percent range** is a bootstrap over the rounds. It draws as many rounds of opurs and of
  C as there are, with replacement, and computes the ratio again, 2000 times.
- **Two sessions:** after a change to opurs, only opurs is measured again. Each file therefore has
  the runs of a few cases of C as controls. The largest difference of a control between two files
  makes both ends of the range wider, and more than 1 percent is refused.
- **What the range does not cover:** other machines, other audio, the position of the codec's state
  on the heap, and a difference between two sessions that no control shows.
- **SIMD:** both sides use their default runtime dispatch, and neither is built with `target-cpu`.
  On the x86_64 machine opurs uses AVX2, and so does C, except for Firefox.

The runs are separate processes, because the speed changes from one process to the next. Criterion
measures in a single process, so its error range leaves this difference out. The Criterion
benchmarks are for work on single functions and for a quick look at the codec.

The table has the origin of each file with runs. `opurs.csv` and each file of C also have the
runs of the controls.

<!-- table builds -->

| Machine | Build | Version | Compiler | Measured with commit | Rounds | Rounds measured again |
| --- | --- | --- | --- | --- | --- | --- |
| x86_64 | opurs | - | rustc 1.100.0 (0ef1bc386 2026-11-09) | 54f1a811fea3 | 16 | none |
| x86_64 | Chromium | libopus 1.6.1 | Debian clang version 19.1.7 (3+b1) | 54f1a811fea3 | 16 | none |
| x86_64 | Firefox | libopus unknown | shipped library | 54f1a811fea3 | 16 | none |
| x86_64 | Debian | libopus 1.6.1 | shipped library | 54f1a811fea3 | 16 | none |
| x86_64 | Arch | libopus 1.6.1 | shipped library | 54f1a811fea3 | 16 | none |
| x86_64 | Homebrew | libopus 1.6.1 | shipped library | 54f1a811fea3 | 16 | none |
| x86_64 | Upstream | libopus 1.6.1-139-g02ba31e1 | cc (Debian 14.2.0-19) 14.2.0 | 54f1a811fea3 | 16 | none |
| aarch64 | opurs | - | rustc 1.100.0 (0ef1bc386 2026-11-09) | 54f1a811fea3 | 16 | none |
| aarch64 | Chromium | libopus 1.6.1 | Homebrew clang version 23.1.8 | 54f1a811fea3 | 16 | none |
| aarch64 | Firefox | libopus unknown | shipped library | 54f1a811fea3 | 16 | none |
| aarch64 | Homebrew | libopus 1.6.1 | shipped library | 54f1a811fea3 | 16 | none |
| aarch64 | Upstream | libopus 1.6.1-139-g02ba31e1 | Apple clang version 21.0.0 (clang-2100.5.3.3) | 54f1a811fea3 | 16 | none |
| aarch64 | Fixed-point | libopus 1.6.1-fixed | Apple clang version 21.0.0 (clang-2100.5.3.3) | 54f1a811fea3 | 16 | none |
| i686 | opurs | - | rustc 1.100.0 (0ef1bc386 2026-11-09) | 54f1a811fea3 | 16 | none |
| i686 | Chromium | libopus 1.6.1 | Ubuntu clang version 21.1.8 (6ubuntu1) | 54f1a811fea3 | 16 | none |

<!-- end of table -->

## Memory

### State size

The same on aarch64 and x86_64, for the encoder and decoder of the Opus API:

| Codec | opurs struct | opurs heap | opurs total | C float | C fixed-point |
|---|---|---|---|---|---|
| Encoder, mono | 49,000 B | 35,720 B | 84,720 B | 31,676 B | 29,284 B |
| Encoder, stereo | 49,000 B | 52,296 B | 101,296 B | 48,692 B | 43,908 B |
| Decoder, mono | 10,016 B | 22,792 B | 32,808 B | 18,476 B | 18,412 B |
| Decoder, stereo | 10,016 B | 31,464 B | 41,480 B | 27,244 B | 27,132 B |

The heap holds the codec's history and its scratch buffers. C keeps its scratch on
the stack. An opurs encoder also has room for a second SILK channel and for a 96 kHz
stereo delay buffer in every configuration, where C allocates them for the channel
count and the build.

### Per call

Measured with `codec_memory` over 50 frames of 20 ms, with Chromium's flags for C. The
stack is the most either side used in one call. C allocates no heap memory after
creating a codec. The opurs Opus encoder and decoder allocate only on the first call at
a larger frame size, where they grow their scratch to that size and keep it.

opurs has Cargo's default release profile here. Another profile changes its stack.

opurs uses less stack than C, except to encode voice at 16 kbps and, on x86_64, to
decode mono audio.

| Operation | Configuration | opurs stack (aarch64) | C stack (aarch64) | opurs stack (x86_64) | C stack (x86_64) | opurs heap |
|---|---|---|---|---|---|---|
| Encode | 64 kbps stereo | 20,144 B | 58,576 B | 18,864 B | 59,088 B | 2 allocations on the first frame, 16,896 B kept |
| Encode | 128 kbps stereo | 20,144 B | 58,576 B | 18,864 B | 59,088 B | 2 allocations on the first frame, 16,896 B kept |
| Encode | 16 kbps mono VoIP | 68,880 B | 39,680 B | 58,336 B | 39,336 B | 2 allocations on the first frame, 8,448 B kept |
| Encode | 64 kbps mono VoIP | 20,144 B | 32,352 B | 18,864 B | 32,456 B | 2 allocations on the first frame, 8,448 B kept |
| Decode | 64 kbps stereo | 14,496 B | 25,760 B | 16,656 B | 24,736 B | 1 allocation on the first frame, 7,680 B kept |
| Decode | 128 kbps stereo | 14,496 B | 25,760 B | 16,656 B | 24,896 B | 1 allocation on the first frame, 7,680 B kept |
| Decode | 16 kbps mono VoIP | 16,784 B | 18,064 B | 18,128 B | 14,040 B | 1 allocation on the first frame, 3,840 B kept |
| Decode | 64 kbps mono VoIP | 14,496 B | 18,064 B | 16,656 B | 14,304 B | 1 allocation on the first frame, 3,840 B kept |

## Binary size

`scripts/binary_size.sh` builds minimal programs that encode and decode one
frame, strips them, and subtracts an empty program. libopus has the flags of its
autotools build. "Release defaults" is Cargo's `release` profile with C at `-O2`.
"Size-optimized" is `opt-level = "s"`, fat LTO, one codegen unit and
`panic = "abort"`, with C at `-Os`. rustc 1.100.0 builds all programs. macOS
pads each segment of a program to 16 KB, so the aarch64 sizes change in steps of about that
size.

| Program | aarch64, release defaults | aarch64, size-optimized | x86_64, release defaults | x86_64, size-optimized |
|---|---|---|---|---|
| opurs, encode and decode | 713,424 B | 380,704 B | 844,000 B | 486,888 B |
| libopus, encode and decode | 381,472 B | 282,512 B | 370,320 B | 285,000 B |
| opurs, decode only | 266,352 B | 182,128 B | 324,312 B | 212,040 B |
| libopus, decode only | 166,080 B | 133,168 B | 153,968 B | 122,008 B |

## SIMD Implementations

### x86/x86_64
- **SSE**: xcorr_kernel, celt_inner_prod, dual_inner_prod, celt_pitch_xcorr, comb_filter_const
- **SSE2**: silk_vad_energy, op_pvq_search, celt_float2int16
- **SSE4.1**: silk_noise_shape_quantizer_short_prediction (also used by silk_NSQ), silk_NSQ (scale_states), silk_NSQ_del_dec (quantizer + scale_states), silk_VQ_WMat_EC
- **AVX2**: celt_pitch_xcorr (8 correlations/iter), silk_NSQ_del_dec (full quantizer, 4-state parallel, for 3 or 4 states)
- **AVX2+FMA**: silk_inner_product_FLP (4-wide f64 with fused multiply-add)

The kernels of the DNN features:

- **SSE2**: sgemv, sparse_sgemv8x4, cgemv8x4, sparse_cgemv8x4, vec_tanh, vec_sigmoid, softmax
- **SSE4.1**: cgemv8x4 and sparse_cgemv8x4, with the byte products of SSSE3
- **AVX2+FMA**: all of the above, add_assign, conv2d_3x3

### aarch64
- **NEON**: celt_inner_prod, dual_inner_prod, celt_pitch_xcorr, comb_filter_const, celt_deemphasis (mono, and stereo without `qext`), clt_mdct_backward, celt_float2int16, silk_noise_shape_quantizer_short_prediction, silk_NSQ_noise_shape_feedback_loop, silk_LPC_inverse_pred_gain, silk_NSQ_del_dec (full quantizer, 4-state parallel, for 3 or 4 states)

The kernels of the DNN features:

- **NEON**: sgemv, sparse_sgemv8x4, cgemv8x4, sparse_cgemv8x4, vec_tanh, vec_sigmoid, softmax
- **DOTPROD**: cgemv8x4, sparse_cgemv8x4

### 32-bit ARM
All of them need the `nightly` feature and a nightly compiler.

- **NEON**: celt_inner_prod, dual_inner_prod, celt_pitch_xcorr, celt_float2int16, opus_limit2_checkwithin1, silk_noise_shape_quantizer_short_prediction, silk_NSQ_noise_shape_feedback_loop, silk_NSQ_del_dec (full quantizer, 4-state parallel, for 3 or 4 states)

The kernels of the DNN features:

- **NEON**: sgemv, sparse_sgemv8x4, cgemv8x4, sparse_cgemv8x4, vec_tanh, vec_sigmoid, softmax

### Dispatch Hierarchy (x86/x86_64)

```
celt_pitch_xcorr:  AVX2 > SSE > scalar
xcorr_kernel:      SSE > scalar
celt_inner_prod:   SSE > scalar
dual_inner_prod:   SSE > scalar
comb_filter_const: SSE > scalar
celt_float2int16:  SSE2 > scalar
silk_inner_FLP:    AVX2+FMA > scalar
silk_short_pred:   SSE4.1 > scalar
silk_scale_states: SSE4.1 > scalar
silk_NSQ_del_dec:  AVX2 > SSE4.1 > scalar
silk_VQ_WMat_EC:   SSE4.1 > scalar
silk_vad_energy:   SSE2 > scalar
op_pvq_search:     SSE2 > scalar
cgemv8x4:          AVX2+FMA > SSE4.1 > SSE2 > scalar
sparse_cgemv8x4:   AVX2+FMA > SSE4.1 > SSE2 > scalar
sgemv:             AVX2+FMA > SSE2 > scalar
sparse_sgemv8x4:   AVX2+FMA > SSE2 > scalar
vec_tanh:          AVX2+FMA > SSE2 > scalar
vec_sigmoid:       AVX2+FMA > SSE2 > scalar
softmax:           AVX2+FMA > SSE2 > scalar
add_assign:        AVX2+FMA > scalar
conv2d_3x3:        AVX2+FMA > scalar
```

### Dispatch Hierarchy (aarch64)

```
celt_pitch_xcorr:          NEON > scalar
celt_inner_prod:           NEON > scalar
dual_inner_prod:           NEON > scalar
comb_filter_const:         NEON > scalar
celt_deemphasis (mono):    NEON > scalar
celt_deemphasis (stereo):  NEON (without qext) > scalar
clt_mdct_backward:         NEON > scalar
celt_float2int16:          NEON > scalar
silk_short_pred:           NEON > scalar
silk_feedback_loop:        NEON > scalar
silk_LPC_inv_pred_gain:    NEON > scalar
silk_NSQ_del_dec:          NEON > scalar
cgemv8x4:                  DOTPROD > NEON > scalar
sparse_cgemv8x4:           DOTPROD > NEON > scalar
sgemv:                     NEON > scalar
sparse_sgemv8x4:           NEON > scalar
vec_tanh:                  NEON > scalar
vec_sigmoid:               NEON > scalar
softmax:                   NEON > scalar
```

## Running Benchmarks

`benchmark` measures the ratios. On a machine of the tables, these commands measure a change to
opurs and use the stored runs of C:

```bash
cargo build --release -p opurs-tools --bin benchmark
benchmark=target/release/benchmark
$benchmark fetch
$benchmark build opurs
$benchmark measure opurs --new
$benchmark report --write
```

[DEVELOPMENT.md](DEVELOPMENT.md#benchmark) lists the tools that this needs, the commands for
another machine and for i686, and the cases in which C has to be measured again.

The other benchmarks of `opurs-tools` time opurs against C with Criterion.
`scripts/shipped_flags.sh` builds the libopus in this repository with the flags of a shipped
build, in a target directory of its own. This libopus is newer than 1.6.1. Without the script, C
has the strict floating-point flags of the parity tests. `comparison` needs that build on
aarch64, because it reads a dispatch table that the shipped builds there leave out.
`cargo make download-vectors` downloads the test vectors.

```bash
# The workspace sets its own profile. These two lines restore Cargo's defaults.
export CARGO_PROFILE_BENCH_LTO=false CARGO_PROFILE_BENCH_CODEGEN_UNITS=16
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16

# Voice and music against each shipped build, timed with Criterion
for build in chromium firefox debian fedora arch homebrew cmake fixed; do
  ./scripts/shipped_flags.sh "$build" cargo bench -p opurs-tools --bench codec_comparison
done

# Multistream and projection
./scripts/shipped_flags.sh chromium cargo bench -p opurs-tools --bench multistream
./scripts/shipped_flags.sh chromium cargo bench -p opurs-tools --bench projection

# Summaries of the multistream and projection Criterion output
./scripts/criterion_multistream_summary.sh target/bench-chromium/criterion multistream-summary.md
./scripts/criterion_projection_summary.sh target/bench-chromium/criterion projection-summary.md

# DNN features, after downloading the models
cargo make download-dnn-data
./scripts/shipped_flags.sh debian cargo bench -p opurs-tools --features dnn --bench dnn_comparison

# Single functions against the parity build
cargo bench -p opurs-tools --bench comparison

# Memory and binary size
./scripts/shipped_flags.sh chromium cargo run --release -p opurs-tools --bin codec_memory
./scripts/binary_size.sh

# Rust only: functions (scalar against SIMD dispatch) and the end-to-end codec
cargo bench --bench pitch
cargo bench --bench silk
cargo bench --bench vq
cargo bench --features deep-plc --bench dnn
cargo bench --bench codec
cargo bench --features "dnn,builtin-weights" --bench dnn_codec
```

On Linux the default `cc` is gcc. On macOS it is Apple clang. The script sets
`CC=clang` for Chromium and Firefox.

## Notes

- SIMD paths can differ from scalar in accumulation order, as libopus's do. opurs
  matches the C reference at each SIMD level. See [PARITY.md](PARITY.md).
- aarch64 NEON is always available. DOTPROD and the x86 features are detected at
  runtime with the `cpufeatures` crate.
- `--no-default-features` disables all SIMD, falling through to scalar.
- C SIMD is compiled when the `simd` feature of `opurs-tools` is active, as it is
  by default. The feature switches `opurs/simd` and `libopus-sys/simd` together.
- The workspace's release and bench profiles use `lto = "thin"` and
  `codegen-units = 1`.
