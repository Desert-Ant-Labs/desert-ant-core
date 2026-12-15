# Voz memory across load and drop

## Open: macOS cpuOnly keeps memory after each drop

On macOS, Voz with `cpuOnly` compute units runs on Core ML, not the Ant Kernels, which aren't built on Apple. Loading Voz, transcribing and dropping it, cycle after cycle, leaves more memory behind than before the first load. The same happens with and without the Ant Kernels' memory work (dfd1d57eb against 8e4ca48ea), so it isn't a regression from that work.

vmmap on a MacBook, dirty MB after each drop, cycle 0 being after the first load and drop:

| Cycle | Malloc Large (empty) | Malloc Small (empty) | Physical footprint |
|---|---|---|---|
| 0 | 139.1 / 139.1 | 118.8 / 117.3 | 280.6 / 279.1 |
| 1 | 139.1 / 139.1 | 132.2 / 123.0 | 294.5 / 285.0 |
| 5 | 139.1 / 139.1 | 163.5 / 138.5 | 327.1 / 301.3 |
| 10 | 139.1 / 139.1 | 170.0 / 152.8 | 334.3 / 316.3 |
| 15 | 139.1 / 139.1 | 170.8 / 159.6 | 335.6 / 324.0 |

Each cell is dfd1d57eb / 8e4ca48ea; the difference between the two is run-to-run noise, since neither changes the Core ML path.

Malloc Large (empty) holds at 139MB from the first drop: freed blocks from Core ML's model load, kept by libmalloc's large cache. All the growth is in Malloc Small (empty), small freed blocks left fragmented, and it levels off around cycle 10-12. `malloc_zone_pressure_relief` returns neither. Which Core ML calls allocate them needs malloc stack logging on macOS; that waits until the release stack lands.

The default compute units stay flat at about 93MB on both trees.
