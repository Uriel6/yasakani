# Host KV for Qwen4 (RotG4)

Set `YSKN_Q4_KV_HOST=all` before loading the model to place the RotG4 K/V
codes for every QSA layer and loop slot in pinned mapped host RAM. This
saves VRAM at the cost of host RAM and potentially throughput. Unset the
variable or set it to `off` to leave allocations and reads unchanged.

`window` also keeps the last 65536 positions in a tagged VRAM window,
which attention reads first. Use `window:W` to choose a different size;
W must be a power of two at least 1024. A reset empties the window and
`state_restore` refills it. With `YSKN_Q4_MTP`, the draft
layer's K/V codes and window are handled the same way. If it covers the entire context, host KV is
disabled; otherwise HIP rejects `window`.

The engine and planner accept the same raw, case-sensitive grammar:
empty, `0` or `off`; `1` or `all`; `window` or `window:W`. W is ASCII
digits, optionally followed by `k` or `K` (multiply by 1024); the numeric
part is at most 2^30. Whitespace and signs are not accepted.

With `YSKN_Q4_DYNAMIC_KV=1`, host KV codes bypass the VMM pages; the
other dynamic KV allocations remain. The planner subtracts saved VRAM
and counts pinned host RAM (with `YSKN_Q4_MTP`, one
layer more: the draft layer's codes). It accepts a context that fits only because
of the saving: one asked for with `--max-ctx`, or the minimum (8192) when
not even that fits with the KV in VRAM. Otherwise the saving does not
raise the context it chooses. `--host-expert-layers auto` may re-spend the
freed VRAM on experts: pin the host expert layer count (for example,
`--host-expert-layers 12`) if the goal is to keep that VRAM free.

## Example measurements

Linux, RTX 3080 Ti 12 GB, max context 196608; median tokens/s over two
repetitions. Host expert layers 12 and expert cache 512 unless noted.
Parity means the same greedy output as A.

| Variant | VRAM used/free MiB | Prefill 32K | Prefill 128K | Decode 32K | Decode 128K | Parity |
|---|---:|---:|---:|---:|---:|---|
| A off | 11576/353 | 2539.38 | 2143.79 | 121.92 | 104.64 | baseline |
| B window:32K | 10710/1219 | 2521.81 | 1800.89 | 121.20 | 86.09 | yes |
| C all | 10538/1391 | 1749.85 | 1285.91 | 114.63 | 93.38 | yes |
| D all + host layers auto, cache auto | 11653/276 | 1933.18 | 1371.30 | 118.69 | 97.21 | yes |

The 128K decode of B did not reproduce. A second run on the same card
(v0.7.8 port, two repetitions, same output as `off` in every variant):

| Variant | Engine VRAM MiB | Prefill 128K | Decode 128K |
|---|---:|---:|---:|
| off | 10756 | 2151 | 101.5 |
| window:64K | 10060 | 2027 | 103.0 |
| window:32K | 9888 | 1863 | 102.4 |

Both runs predate the split CUDA prefill of #136, which changed the same
attention code; they have not been repeated on top of it.

## Acknowledgements

Thanks to [@Albrod](https://github.com/Albrod), who wrote the original q4-kv-host branch (on v0.7.6) that this port is based on.
