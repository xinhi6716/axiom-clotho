# Read a tagged EasyEXPERT export without touching the instrument

For a **previously saved** result, use EasyEXPERT's Text File Export settings:
select **By Row**, enable **Tag information**, retain **Data names**, and enable
**Data units** and **Size** so the file declares its units and dimensionality.
Set **Quotation** to **Double quotes** (not Single quotes). This reader is specifically for the
tagged layout in [Keysight EasyEXPERT User’s Guide Vol. 1, Table 1-14][ee],
not the ordinary “As CSV” command or an arbitrary instrument CSV. Keep the
original export and any separate setup/identification file unchanged.

```sh
python tools/read_easyexpert_tagged.py my-export.txt --delimiter tab > tagged-review.json
```

Use comma or tab explicitly. Both the tagged reader and the I–V converter
accept UTF-8 (with or without BOM) or UTF-16 with a byte-order mark. Records
containing NUL characters are rejected, including in unused channels and
setup metadata. The reader accepts one
linear tagged result, lists declared dimensions and units, and retains source
line positions, sample order, blank cells, and the exact parsed text. A sparse
calculated scalar must not remove an otherwise usable sweep row. Populated
cells beyond a column’s declared Dimension1 are rejected; blank padding,
missing points, and undeclared sizes are still permitted. Blank units
are unknown. Multiple result blocks, unlabeled/By Column data and declared
multidimensional sweeps are rejected. This intentionally does not infer file
format from the extension, choose the measured vs commanded channel, decode
point-level status, or infer physical device/calibration identity. Verify the
channel setup and these identities separately, and save the non-public raw
record with its metadata.

[ee]: https://www.keysight.com/bw/en/assets/9018-05908/user-manuals/9018-05908.pdf#page=165
