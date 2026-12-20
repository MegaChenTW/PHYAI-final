# Reading the result tables

Run `bash report/make.sh evidence` from the project root after completing the timed trials and paired comparisons. With an existing evidence export, `.venv/bin/python -m report.tables report/facts.json report/tables` rebuilds only the CSVs. The files use UTF-8 with a byte-order mark for Windows spreadsheet readers. They contain aggregate scores only. Rates, rate changes and interval bounds are fractions. Multiply a change by 100 for percentage points. Empty denominators are marked N/A.

- [Datasets](datasets.csv) lists one row per trained model. Each cup has 16 position cells and lighting has nine cells. The data hash identifies the archived file manifest. The model hash identifies the evaluated weight file.
- [Groups](groups.csv) gives trial counts and Wilson 95% intervals by split and policy. The `pose` family includes overall outcomes and official in/out counts for both cups together and separately. `light` uses the V-AUG grid. `distance` describes recorded versus reset positions, joint cell pairs and the distance to the closest demonstration. `first_close` groups task success by observed hand offset at the first narrowing motion.
- [Regions](regions.csv) gives demonstrations, coverage, successes, trials, rates and Wilson 95% intervals for every position and lighting cell. Each configuration and split has 16 blue, 16 pink and nine lighting rows. All three projections describe the same trials. Sum only within one projection. Two recorded demonstrations meet the minimum for a cell.
- [Failures](failures.csv) gives mutually exclusive failure labels from the trajectory alongside the official success rate. The final three columns are separate diagnostics that can overlap successful or failed trials.
- [Observations](observations.csv) retains the evidence behind each failure label. A small finger gap means the fingers came within 10 mm of one another at some point in the trial. It cannot establish contact with the cup. The shift column gives the median over trials of the largest horizontal displacement of blue from its settled start. We report how many trials have each measurement and keep ambiguous cases in the unknown stage.
- [Pairs](pairs.csv) compares policies on identical initial positions, lights and instructions. The baseline groups use the earlier policy’s training coverage. Changes are after minus before. The bootstrap range resamples matched trials. The gain share and its Wilson interval use changed outcomes alone. See [the protocol](../../docs/PROTOCOL.md).

## Grid coordinates

Both indices start at zero. For each cup, `i` increases with x and `j` increases with y in 0.05 m steps. Blue starts at (8.80, 6.38) and pink at (9.00, 6.38) in environment-local metres. For the rectangular light, `i` increases with intensity from 2,500 to 8,000 and `j` increases with temperature from 3,000 to 6,500 K. Each light axis has three equal-width bins. The exact bounds are in the [pose](../../my_specs/object_pose.ttl) and [light](../../my_specs/image_augmentation.ttl) specifications.

## Which result to use

`dev` uses seed 4107 for feedback and policy selection. `final` uses seed 95173 after the selection was recorded. Model IDs refer to training runs. Policy IDs distinguish action horizons. E4 queries E3 weights every 25 actions and E6 queries E5 weights every 25 actions. The other policies use 100 actions. Each paired comparison conditions on one fit per model. Treat results in small groups and differences across many groups as descriptive.
