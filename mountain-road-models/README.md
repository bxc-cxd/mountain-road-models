# Road segment panel analysis

Run from this folder with Python 3.12.

```bash
python -m pip install -r requirements.txt
python run.py --input "data/input.xlsx" --output results --workers 4
```

Supply an Excel workbook with one row per segment in `路段基础数据` and one row
per segment and month in `月度面板数据`. See `data dictionary.csv` for column
names and units. Use the same calendar months for treated and control segments.
Leave intervention dates blank for controls.

The economic analysis uses the first 12 months after the intervention takes
effect. Speed comparisons also use the 12 months before construction for
segments with speed management. Valuation inputs are in `parameters/valuation.json`.

The default run uses 2,000 bootstrap replications. Select stages with
`--steps` followed by one or more of `models`, `"event study"`, `comparisons`,
`bootstrap`, `staggered`, `economics` and `monetary`. Required stages run
automatically. Outputs are saved as CSV, JSON and NumPy files.

For a quick test with simulated data, run

```bash
python run.py --input "examples/simulated panel.xlsx" --output "results example" --bootstrap-reps 20
```
