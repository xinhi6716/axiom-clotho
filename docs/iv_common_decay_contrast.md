# Common-pole asynchronous contrast

`predict-iv-common-decay-contrast --input examples/iv_common_decay_contrast/query.json --out NEW.json`
forecasts an offset-corrected DUT minus fixture contrast at one target tick.
The DUT point is one achieved tick before the target, the fixture point two.
Both must be received no later than the strictly pre-target issue. The clock
uses a common ordered tick; signatures, provenance, a common physical load
and the same qualifying pure decay mode require independent validation.
Calibration must predate both attained events. No interpolation, stimulus,
inference of the pole from the points, or baseline-offset recovery occurs.

For common `r∈[r_lo,r_hi]⊂(0,1)` and independently bounded signed values
`x,y`, the contrast is `x*r-y*r²`. At fixed r the endpoints use extrema
of x and opposing extrema of y. Each resulting quadratic must be evaluated
at the rate endpoints and its interior stationary point if any. The closed
box is connected and continuous image is the whole issued interval. Endpoint
witnesses give `[r,x,y,contrast]`. The independent-rate comparator removes
only the equality of rates; it preserves the same two value/rate marginals.
All bounds are exact [negative, binary continued-fraction terms].

In the synthetic example, x=y=1, r from 1/4 to 3/4. Common-rate support
[3/16,1/4] is strictly positive and has an attained interior extremum at 1/2.
Independent rates allow [-5/16,11/16]. The narrow interval is invalid if the
channels have different poles: x=y=1, r_DUT=1/4, r_fixture=3/4 gives -5/16.
An unknown offset or unequal loading is not absorbed into this guarantee.
