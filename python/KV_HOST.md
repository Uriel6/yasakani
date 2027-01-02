# Host KV for Qwen4 (RotG4)

Set `YSKN_Q4_KV_HOST=all` before loading the model to place the RotG4 K/V
codes for every QSA layer and loop slot in pinned mapped host RAM. This
saves VRAM at the cost of host RAM and potentially throughput. Unset the
variable or set it to `off` to leave allocations and reads unchanged.

`window` also keeps the last 65536 positions in a tagged VRAM window,
which attention reads first. Use `window:W` to choose a different size;
W must be a power of two at least 1024. A reset empties the window and
`state_restore` refills it. If it covers the entire context, host KV is
disabled; otherwise HIP rejects `window`.

The engine and planner accept the same raw, case-sensitive grammar:
empty, `0` or `off`; `1` or `all`; `window` or `window:W`. W is ASCII
digits, optionally followed by `k` or `K` (multiply by 1024); the numeric
part is at most 2^30. Whitespace and signs are not accepted.

With `YSKN_Q4_DYNAMIC_KV=1`, host KV codes bypass the VMM pages; the
other dynamic KV allocations remain. The planner subtracts saved VRAM
and counts pinned host RAM. It accepts a context that fits only because
of the saving: one asked for with `--max-ctx`, or the minimum (8192) when
not even that fits with the KV in VRAM. Otherwise the saving does not
raise the context it chooses. `--host-expert-layers auto` may re-spend the
freed VRAM on experts: pin the host expert layer count (for example,
`--host-expert-layers 12`) if the goal is to keep that VRAM free.

## Example measurements

Linux, RTX 3080 Ti 12 GB. Median tok/s over three repetitions, max context 196608, 12 host expert layers, expert cache 512. Parity means the same greedy output as `off`.

| variant | VRAM used/free MiB | prefill 32K | prefill 128K | decode 32K | decode 128K | parity |
|---|---:|---:|---:|---:|---:|---|
| off | 11193/736 | 2490 | 2125 | 119.2 | 103.8 | baseline |
| window:64K | 10497/1432 | 2474 | 2012 (-5.3 %) | 118.8 | 101.4 (-2.3 %) | yes |
| window:32K | 10327/1602 | 2472 | 1851 (-12.9 %) | 118.5 | 101.2 (-2.5 %) | yes |
| all | 10155/1774 | 1766 | 1320 (-37.9 %) | 116.3 | 101.2 (-2.5 %) | yes |

## Acknowledgements

Thanks to [@Albrod](https://github.com/Albrod), who wrote the original q4-kv-host branch (on v0.7.6) that this port is based on.
