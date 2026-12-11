# Whole-curve calibration over one unresolved common fixture mode

Fit with fit-iv-finite-mode-curve --input FIT.json --out MODEL.json.
Then issue with issue-iv-finite-mode-curve --artifact MODEL.json --input QUERY.json
--out ISSUED.json and score with score-iv-finite-mode-curve --artifact MODEL.json
--issue ISSUED.json --input HELD.json --out NEW.json. Replace the marker in the
example held template by the SHA256 of the original issued bytes.

For each catalogue mode calculate the maximum absolute error over all explicit
knots and repeats of a physical owner, then minimize over modes. This is
membership in a union of whole-curve boxes, not a product of mode-wise unions
across coordinates. Devices train, calibrate and score in disjoint declared
rosters. Use split calibration order rank ceil((n+1)*coverage); no available
rank means HOLD. The model carries the predeclared specification and cutoffs,
not the calibration trajectories. Independently qualify the frozen catalogue,
as-of forecasts and comparable acquisition; the program cannot verify physical
provenance or make gained-shift data exchangeable.

Synthetic modes [0,10] and [10,0] on both repeats have a calibration cutoff
of zero. Two held repeats can each be explained perfectly by a different
mode, but there is no single surviving mode. This is reported apart from
the broken marginal comparator at the same radius and at its own calibration
cutoff. Same-issue raw bytes, signed knot and repeat roster and chronology
are checked at scoring; no in-the-loop device operation or new fit.
