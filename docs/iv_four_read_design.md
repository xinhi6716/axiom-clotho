# Selecting a fourth terminal read before acquisition

Use this workflow after three **paired, attained** voltage/current reads and
three independently qualified source sweeps. It tests whether another
terminal setting could separate a common-source prediction from three
simpler predictions that each condition on only two of the attained reads.
It does not schedule an instrument or estimate test accuracy.

1. Freeze a design query with schema `clotho.iv-four-read-terminal-plan-query.v1`.
   Its fields beyond `schema` are:
   - `template`: the ordinary four-read terminal query, with the same
     measurement identity, sources and first three reads, and with
     `config.terminal_v` set to the neutral placeholder `0.0`.
   - `candidate_terminal_v`: 1–16 distinct ascending candidate voltages.
   - `probe_current_a`: 1–128 distinct ascending **hypothetical** currents
     within the qualified current aperture. Use one bank for all candidate
     voltages. Do not enter postponed acquisitions or held labels here.
2. Run `clotho plan-iv-four-read-terminal --input DESIGN.json --out PLAN.json`.

Each witness is the **same exact current** accepted by all three pair-conditioned
static supports and excluded by the common three-prefix forecast at that voltage.
The planner chooses the eligible voltage with the largest witness count, using
lower voltage only to break a tie. An eligible voltage has nonempty common
support. This is a finite design criterion, not an optimal voltage under a
physical or statistical arrival distribution. Different spacing or density of
that predefined bank can change the ranking. Null selection means the planner
did not certify a selectable witness. In particular, a coarse probe bank can
miss a proper subset of the full support. The continuum field refers to the
complete current sets at the **candidate voltage**, not to all voltages;
unavailable or budget-limited comparisons are not equality.

Keep the source plane, branch, state, fixture, qualified aperture and
exhaustive local-window conditions fixed. Those are independently established
preconditions. There is no guarantee that acquisition order will preserve
state or that a static alternative will actually occur on a device.
