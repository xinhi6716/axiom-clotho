# Compact bounded-state maps from commanded increments

Run `python tools/rram_saturating_prefix.py sequence.json`:

```json
{"schema":"rram-saturating-prefix-v1","rails":[0,8],"increments":[6,-6]}
```

Choose an independently declared integer state tick scale. Rails are fixed,
with the lower rail strictly below the upper rail. Inputs are signed increments
in acquisition order, at most 20,000 per episode. Each increment must be
known without consulting held responses or future commands. An empty sequence
is valid. Each output row represents the prefix through its stated number of
applied steps, including the identity before the first command. A raw-file
SHA-256 in CLI output binds the sequence actually read.

For any (possibly non-integer) initial state inside the rails, repeatedly
apply `state = clip(state + increment, lower_rail, upper_rail)`.
The resulting prefix map is exactly
`clip(initial_state + shift, lower_image, upper_image)`. Initially the shift
is zero and the images are the rails. For each step, add the increment to the
shift; add it to each image and clip each image to the fixed rails. This follows
because composing translated clipping with another clipping maps the previous
lower and upper image endpoints monotonically. Equal images mark a constant
map: the initial state no longer affects this recurrence's current result.
The shift is serialized as an exact decimal integer string because its sum can
exceed the safe integer range of common JSON consumers.

With rails 0 and 8, increments +6, −6 and −6, +6 both have zero total shift,
but the final image intervals are [0,2] and [6,8], respectively. At initial
state 4 they predict 2 and 6. A model using only cumulative net increment
cannot tell these cases apart. A fair baseline can receive the same three
features at the same prediction instant; any fitted command-to-increment
mapping or rail selection should use training-only data. Do not feed a
post-command map to a prediction made before that increment applies.

This is an exact representation of the declared recurrence, not a measured
or inferred RRAM state, an estimate of physical rail reach, or evidence of
improved prediction. It does not represent state-dependent increments,
relaxation, stochastic transitions, or an initialization outside the rails.
