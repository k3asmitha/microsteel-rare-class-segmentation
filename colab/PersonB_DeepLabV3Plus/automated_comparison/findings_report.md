# Person B — DeepLabV3+ automated experiment comparison

This report summarizes the eight completed runs in this batch. Values are test-set aggregate metrics.
The number of test images is small; treat differences as descriptive, not as evidence of statistical significance.

## TiN results
- Type I: highest TiN IoU is **0.2360** with **both** configuration (I-DL-BOTH).
  Configuration values: baseline=0.0000, patch=0.0000, loss=0.1492, both=0.2360
- Type III: highest TiN IoU is **0.4251** with **loss** configuration (III-DL-L).
  Configuration values: baseline=0.1940, patch=0.2812, loss=0.4251, both=0.4215

## Majority-class trade-off (Alpha, TiB2, FeTiB, Fe2B)
- Type I mean IoU across available non-TiN classes: baseline=0.6763, patch=0.6473, loss=0.6286, both=0.6270.
- Type III mean IoU across available non-TiN classes: baseline=0.7114, patch=0.7425, loss=0.7563, both=0.7380.

## Interpretation cautions
- Missing classes are retained as NaN and are not treated as zero.
- HD95 is the mean of computed distances; missed and false-positive-only counts are provided separately in the summary CSV.
- These are single runs with the fixed split/seed, not multi-seed statistical estimates.
