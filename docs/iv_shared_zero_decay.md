# Matched raw zero in a two-age exponential contrast

`clotho predict-iv-shared-zero-decay --input examples/iv_shared_zero_decay/query.json --out NEW.json`

The future corrected contrast is `(x-z)r - (y-z)r²`, where x is the last
registered raw DUT current or voltage one tick before target, y the matching
fixture observable two ticks before target, and z their *single physically
shared constant zero*. An independent qualification must freeze r in (0,1)
and the raw zero's hard interval before either observation. Raw values, zero
and rate bands are Cartesian hard support, not statistical intervals or fit
parameters. A receive-at-issue tick means its receipt is in the issue snapshot.
No new trigger, read, interpolation or tuning occurs. Unqualified common
offset, loading or chronology yields HOLD; merely sharing a declared name
does not establish these physical properties.

With r fixed, coefficients of x,y,z have signs +,-,- (because r²-r<0).
Choose their opposing extrema per lower/upper endpoint, then take the
resulting quadratic's endpoints and stationary point over the rate band.
Exact witnesses `[r,x,y,z,target]` establish attainability. The closed
Cartesian domain is connected, so the full closed interval is sharp.
The control preserves one rate and both zero marginals but incorrectly
allows separate zero values. In the synthetic example shared [0,1/4] is
nonnegative, while separate zeros give [-1/4,1/2]. An actual fixture shift
between events can yield -1/4, so do not apply the shared certificate if the
zero is not demonstrably stable. No new device evidence is implied.
