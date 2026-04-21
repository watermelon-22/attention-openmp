# Tile Sensitivity At The Main Working Point

This table packages the authoritative tile-size sensitivity rerun for the optimized handwritten path at the main working point.

Operating point:

- `N=1024`
- `D=DK=DV=128`
- `threads=4`
- optimized handwritten path

## Authoritative Tile Check

| tile_size | total median (s) | min (s) | max (s) | stddev (s) | trust |
| --- | ---: | ---: | ---: | ---: | --- |
| `16` | 0.0976 | 0.0946 | 0.1119 | 0.0044 | trusted supporting |
| `32` | 0.0660 | 0.0612 | 0.0781 | 0.0038 | selected default |
| `64` | 0.0740 | 0.0728 | 0.0766 | 0.0008 | trusted supporting |

## Selection Rationale

`tile_size=32` is the selected default because, in the authoritative raw rerun, it was:

- the fastest median total time
- clearly faster than `16`
- slightly faster than `64` while remaining stable

## Caveat

This tile-sensitivity packaging is narrower than the main ablation package, but it now comes from authoritative raw reruns.

Use it to justify the default tile-size choice, not as a broad optimization conclusion on its own.
