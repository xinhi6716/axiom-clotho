# Plot a measured I–V CSV in the Clotho workbench

Export a single trace as a simple UTF-8 or BOM-marked UTF-16 CSV with one
header row. Records containing NUL characters are rejected even in unselected
columns. Keep the original file unchanged. If an instrument export contains sections or multiple
traces, isolate the intended table using independently known run boundaries;
this converter does **not** parse a vendor's raw file format.

Explicitly select the correct columns and their original units. For example, if
the instrument's export specifies millivolts and microamperes:

```sh
python tools/normalize_iv_csv.py measured.csv plot.csv --voltage "V read" --voltage-unit mV --current "I read" --current-unit uA --status "Status"
```

Omit `--status` if the source did not export flags. For tab- or
semicolon-delimited input, add `--delimiter tab` or `--delimiter semicolon`.
The output path must be new. The converter writes a complete sibling temporary
file before atomically publishing the final name without overwriting a competing
file. The destination filesystem must support hard links; otherwise choose a
local supported directory. Open the local [CSV workbench](../apps/clotho-desktop/index.html),
then drag in `plot.csv` and choose `voltage_V`, `current_A`, and `index` as
the axes. The zero-based `index` is file-record order, not elapsed time,
pulse count, or device identity. The converter never sorts by voltage, so
return sweeps and repeated setpoints retain their original order.

A blank value remains blank; a measured zero stays a numeric value. Rows with
blank fields are retained. A wholly blank physical line is not a measurement
record. An optional `status_raw` column is copied without translating codes
or interpreting which readings are usable; use the instrument-specific
documentation and acquisition logs to determine that. This output is for
plotting, not an automatically labeled training set or evidence of a completed
sweep, a device identity, or a calibration epoch.

Add `--source-line-end` to append the one-based physical line where each
original source record ends. This is distinct from the zero-based record
index, especially when the source contains blank lines or quoted multiline
fields. Use it to locate the record in the original, preferably with
`--source-sha256` pinning those original bytes; the line position is not time.

If malformed quoting prevents parsing, the error reports the original
physical line or span the reader consumed for that record. An unclosed
quote can consume subsequent lines; inspect the first line of the span
before assuming those later lines are separate corrupt records. Rejection
does not create a partial output file.

Select a regular input file (a symlink to a regular file is allowed).
Named pipes, directories and device nodes are not supported: the converter
needs stable, seekable input for encoding detection and optional raw-byte
verification. Save streaming instrument output to a file first.
