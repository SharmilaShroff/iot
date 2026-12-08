# data/ - put your REAL data here

Supported: `.csv` and `.xlsx` (one or many files). Every file is merged; a `source`
column (the file name, plus `::sheet` for multi-sheet workbooks) is added automatically.
`template.csv` (header only) is ignored by the loader. **Never put invented rows here.**

## Expected columns (use what you have; missing ones are reported, not fatal)

| Group | Columns |
|---|---|
| Required | `label` (fault type) |
| Recommended | `section` (e.g. AB, BC, CD), `timestamp` |
| Operating | `pressure_in, pressure_out, flow_in, flow_out, temperature, vibration, acoustic` |
| Atmosphere / corrosion | `humidity, ambient_temperature, rainfall, salinity_or_chloride, wall_thickness_loss, coating_condition` |
| Pipe info | `pipe_age, pipe_material, diameter, wall_thickness` |

Label values: `normal, atmospheric_corrosion, blockage, leakage, damage`
(spelling variants can be mapped in `config.yaml -> labels.aliases`).
Section names are read from the data (AB, BC, ...); nothing is hardcoded.

## If your column names differ
Edit `config.yaml -> columns.mapping` (applies to all files) or
`columns.per_file` (one file only), as `canonical_name: "Your Column Name"`.

## Units
Standard units used internally: pressure **bar**, flow **m3/h**, temperature **C**,
lengths **mm**. If a file uses other units declare them in `config.yaml -> units`
(`per_column` or `per_file`). Undeclared suspected mismatches are WARNED about, never guessed.

## Timestamps
With a `timestamp` column each (source, section) is treated as a time series and windowed.
Without it, rows are treated as static tabular samples (no windowing).
