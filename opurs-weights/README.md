# opurs-weights

The neural network models of libopus for [opurs](https://crates.io/crates/opurs).

opurs loads them with its feature `builtin-weights`. There is no need to add this crate yourself. Without `builtin-weights`, `set_dnn_blob` takes the files in `data`, joined into one file.

| Feature | Models |
|---|---|
| `deep-plc` | `PITCHDNN`, `FARGAN`, `PLC` |
| `dred` | `RDOVAE_ENC`, `RDOVAE_DEC`. Enables `deep-plc` |
| `osce` | `LACE`, `NOLACE`, `BBWENET` |

The models are those of libopus 1.6.1, from
[its archive of model data](https://media.xiph.org/opus/models/opus_data-a5177ec6fb7d15058e99e57029746100121f68e4890b1467d4094aa336b6013e.tar.gz).
Each file has the format that libopus loads with `OPUS_SET_DNN_BLOB`.

## License

BSD-3-Clause, the license of libopus.
