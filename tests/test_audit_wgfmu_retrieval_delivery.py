from base64 import b64encode
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_wgfmu_retrieval_delivery import audit, _uncovered


def plan(required=((0, 8),)):
    return {"axes":[{"axis_id":"ch1:RAW","available_length":8,"required_ranges":required}],
            "requests":[{"call_id":"first","axis_id":"ch1:RAW","first_index":0,"requested_rows":4},
                        {"call_id":"tail","axis_id":"ch1:RAW","first_index":4,"requested_rows":8}]}


def receipt(actual_tail=4, first_tail=4):
    return {"responses":[{"call_id":"tail","axis_id":"ch1:RAW","first_returned_index":first_tail,
                          "returned_rows":actual_tail,"status":"RETRIEVED"},
                         {"call_id":"first","axis_id":"ch1:RAW","first_returned_index":0,
                          "returned_rows":4,"status":"RETRIEVED"}]}


def points():
    return {"rows":[{"call_id":"first" if i<4 else "tail","axis_id":"ch1:RAW",
                     "native_index":i} for i in range(8)]}


def native():
    return {"results":[{"call_id":"tail","axis_id":"ch1:RAW","outcome":"RANGE_CLIPPED"},
                       {"call_id":"first","axis_id":"ch1:RAW","outcome":"OK"}]}


def run(p, r, q=None, statuses=None, sizes=None, manifest=None):
    a,b = json.dumps(p).encode(),json.dumps(r).encode()
    c = json.dumps(q).encode() if q is not None else None
    d = json.dumps(statuses).encode() if statuses is not None else None
    e = json.dumps(sizes).encode() if sizes is not None else None
    return audit(a,sha256(a).hexdigest(),b,sha256(b).hexdigest(),
                 point_ledger=c,point_ledger_sha256=sha256(c).hexdigest() if c else None,
                 native_status_ledger=d,native_status_ledger_sha256=sha256(d).hexdigest() if d else None,
                 axis_availability_ledger=e,axis_availability_ledger_sha256=sha256(e).hexdigest() if e else None,
                 point_manifest=json.dumps(manifest).encode() if manifest is not None else None)


class TestRetrievalDelivery(unittest.TestCase):
    def test_point_ordinal_policy_detects_swaps_that_preserve_index_multiset(self):
        p, r, q, n = plan(), receipt(), points(), native()
        p.update(require_call_evidence=True, require_point_ordinals=True)
        for row in q["rows"]:
            row["call_row_ordinal"] = row["native_index"] % 4
        # Serializing rows in a different order is fine; the explicitly captured
        # ordinal, not JSON order, must match the frozen placement contract.
        q["rows"].reverse()
        for head, tail in product(permutations(range(4)), repeat=2):
            ledger = {"rows":[{**row, "call_row_ordinal": (
                       head if row["call_id"] == "first" else tail)[row["call_row_ordinal"]]}
                      for row in q["rows"]]}
            out = run(p, r, ledger, n)
            head_ok, tail_ok = (head == tuple(range(4)), tail == tuple(range(4)))
            self.assertEqual(out["status"], "PASS" if head_ok and tail_ok else "HOLD")
            self.assertEqual(out["verified_clipping"], [["tail",8,4]] if tail_ok else [])
            self.assertFalse(out["missing_point_ranges_by_call"])
            self.assertEqual(len(out["point_ordinal_mismatches"]),
                             sum(i != value for perm in (head,tail) for i,value in enumerate(perm)))
            self.assertEqual(bool(out["uncovered_required_ranges"]), not (head_ok and tail_ok))
        q["rows"][0]["call_row_ordinal"] = 17
        self.assertEqual(run(p,r,q,n)["point_ordinal_mismatches"], [["tail","ch1:RAW",17,7]])
        q["rows"][0]["call_row_ordinal"] = True
        with self.assertRaisesRegex(ValueError, "index or length"):
            run(p,r,q,n)
        with self.assertRaisesRegex(ValueError, "invalid returned point"):
            run(p,r,points(),n)
        del p["require_call_evidence"]
        with self.assertRaisesRegex(ValueError, "need frozen call evidence"):
            run(p,r,q,n)

    def test_strict_frozen_axis_availability_keeps_independent_axes_separate(self):
        p, r, q, n = plan(), receipt(), points(), native()
        p["require_axis_availability"] = True
        axis1, axis2 = "ch1:RAW", "ch2:RAW"
        for payload, field in ((p, "axes"), (p, "requests"), (r, "responses"),
                               (q, "rows"), (n, "results")):
            payload[field] += [{**x, "axis_id": axis2, **(
                {"call_id": "second:" + x["call_id"]} if "call_id" in x else {})}
                for x in payload[field]]
        for observed1, observed2, extra in product((None, 0, 7, 8, 9), (None, 0, 7, 8, 9), (False, True)):
            with self.subTest(observed1=observed1, observed2=observed2, extra=extra):
                seen = {axis1: observed1, axis2: observed2}
                observed = [{"axis_id": a, "available_length": m} for a, m in seen.items()
                            if m is not None]
                if extra:
                    observed.append({"axis_id":"other", "available_length":8})
                out = run(p, r, q, n, {"axes":list(reversed(observed))})
                self.assertEqual(out["status"], "PASS" if observed1 == observed2 == 8 and not extra else "HOLD")
                self.assertEqual(out["uncovered_required_ranges"], {a:[[0,8]] for a,m in seen.items() if m != 8})
                self.assertEqual(out["verified_clipping"],
                                 [[c,8,4] for c,m in [("second:tail",observed2), ("tail",observed1)] if m == 8])
                self.assertEqual(out["missing_axis_availability"], [a for a,m in seen.items() if m is None])
                self.assertEqual(out["unexpected_axis_availability"], ["other"] if extra else [])
                self.assertEqual(out["axis_availability_mismatches"],
                                 [[a,8,m] for a,m in seen.items() if m not in (None,8)])
                self.assertFalse(out["native_status_mismatches"])
                self.assertFalse(out["missing_point_ranges_by_call"])
        out = run(p, r, q, n)
        self.assertEqual(out["missing_axis_availability"], [axis1, axis2])
        self.assertEqual(out["verified_clipping"], [])

    def test_frozen_call_evidence_prevents_missing_ledger_downgrade(self):
        p, r, q, n = plan(), receipt(), points(), native()
        size = {"axes":[{"axis_id":"ch1:RAW", "available_length":8}]}
        for strict, require_axis, have_point, have_native, have_axis in product((False, True), repeat=5):
            if have_axis and not require_axis:
                continue
            current_plan = {**p}
            if strict:
                current_plan["require_call_evidence"] = True
            if require_axis:
                current_plan["require_axis_availability"] = True
            with self.subTest(strict=strict, require_axis=require_axis, point=have_point, native=have_native, axis=have_axis):
                out = run(current_plan, r, q if have_point else None,
                          n if have_native else None, size if have_axis else None)
                expected = [name for name, have in (("point", have_point), ("native_status", have_native))
                            if not have] if strict else []
                allowed = not expected and (not require_axis or have_axis)
                self.assertEqual(out["status"], "PASS" if allowed else "HOLD")
                self.assertEqual(out["verified_clipping"], [["tail", 8, 4]] if allowed else [])
                self.assertEqual(out["uncovered_required_ranges"], {} if allowed else {"ch1:RAW":[[0,8]]})
                if strict:
                    self.assertEqual(out["missing_required_call_ledgers"], expected)
                else:
                    self.assertNotIn("missing_required_call_ledgers", out)

        for invalid in (False, 1, None, "true"):
            with self.assertRaisesRegex(ValueError, "require_call_evidence must be true"):
                run({**p, "require_call_evidence":invalid}, r, q, n)

        q["rows"].pop()
        out = run({**p, "require_call_evidence":True}, r, q, n)
        self.assertEqual(out["status"], "HOLD")
        self.assertEqual(out["missing_required_call_ledgers"], [])
        self.assertEqual(out["uncovered_required_ranges"], {"ch1:RAW":[[4,8]]})

    def test_reused_call_ids_cannot_mix_acquisitions_or_frozen_plans(self):
        p = {**plan(), "require_call_evidence": True, "require_axis_availability": True,
             "acquisition_context_sha256": "a"*64}
        plan_pin = sha256(json.dumps(p).encode()).hexdigest()
        roles = ("responses", "point", "native_status", "axis_availability")
        sources = (receipt(), points(), native(), {"axes":[{"axis_id":"ch1:RAW", "available_length":8}]})
        for states in product(("matching", "wrong_context", "wrong_plan", "unbound"), repeat=4):
            payloads, errors = [], {}
            for role, source, state in zip(roles, sources, states):
                bound = {**source, "acquisition_context_sha256":"a"*64, "frozen_plan_sha256":plan_pin}
                if state == "wrong_context":
                    bound["acquisition_context_sha256"] = "b"*64
                    errors[role] = ["acquisition_context_sha256"]
                elif state == "wrong_plan":
                    bound["frozen_plan_sha256"] = "c"*64
                    errors[role] = ["frozen_plan_sha256"]
                elif state == "unbound":
                    bound = source
                    errors[role] = ["missing_acquisition_context_sha256", "missing_frozen_plan_sha256"]
                payloads.append(bound)
            with self.subTest(states=states):
                out = run(p, *payloads)
                self.assertEqual(out["evidence_context_mismatches"], errors)
                self.assertEqual(out["status"], "HOLD" if errors else "PASS")
                self.assertEqual(out["uncovered_required_ranges"], {"ch1:RAW":[[0,8]]} if errors else {})
                self.assertEqual(out["verified_clipping"], [] if errors else [["tail",8,4]])
        with self.assertRaisesRegex(ValueError, "invalid responses frozen_plan_sha256"):
            run(p, {**receipt(), "frozen_plan_sha256":"not-a-digest"})
        with self.assertRaisesRegex(ValueError, "needs a SHA-256 and frozen call evidence"):
            run({**plan(), "acquisition_context_sha256":"a"*64}, receipt())
        with self.assertRaisesRegex(ValueError, "invalid response payload fields"):
            run(plan(), {**receipt(), "acquisition_context_sha256":"a"*64})

    def test_attempt_identity_keeps_distinct_overlapping_invocations(self):
        p, r, q, n = plan(), receipt(), points(), native()
        p.update(require_call_evidence=True, require_attempt_identity=True,
                 acquisition_context_sha256="a"*64)
        p["requests"][0]["requested_rows"] += 1
        r["responses"][1]["returned_rows"] += 1
        q["rows"].append({"call_id":"first", "axis_id":"ch1:RAW", "native_index":4})
        for obj, roster in ((r,"responses"),(q,"rows"),(n,"results")):
            obj.update(acquisition_context_sha256="a"*64,
                       frozen_plan_sha256=sha256(json.dumps(p).encode()).hexdigest())
            for row in obj[roster]:
                row["attempt_id"] = "capture:" + row["call_id"]
        self.assertEqual(run(p,r,q,n)["status"],"PASS")

        # Every ledger agrees on the span; only the per-attempt join finds
        # that one captured token is being presented under two call labels.
        for obj, roster in ((r,"responses"),(q,"rows"),(n,"results")):
            for row in obj[roster]:
                row["attempt_id"] = "same-captured-attempt"
        out = run(p,r,q,n)
        self.assertEqual(out["status"],"HOLD")
        self.assertEqual(out["reused_attempt_identities"],
                         [["same-captured-attempt", ["first","tail"]]])
        self.assertEqual(out["uncovered_required_ranges"],{"ch1:RAW":[[0,8]]})
        self.assertFalse(out["response_mismatches"])
        self.assertFalse(out["missing_point_ranges_by_call"])
        self.assertFalse(out["native_status_mismatches"])
        self.assertFalse(out["verified_clipping"])

    def test_duplicated_identical_retry_keeps_unrelated_coverage(self):
        p = {**plan(), "require_call_evidence":True, "require_attempt_identity":True,
             "acquisition_context_sha256":"a"*64}
        p["requests"].append({**p["requests"][0], "call_id":"retry"})
        r,q,n = receipt(),points(),native()
        for obj, roster in ((r,"responses"),(q,"rows"),(n,"results")):
            obj.update(acquisition_context_sha256="a"*64,
                       frozen_plan_sha256=sha256(json.dumps(p).encode()).hexdigest())
            for row in obj[roster]:
                row["attempt_id"] = "invocation:" + row["call_id"]
            obj[roster] += [{**row,"call_id":"retry"} for row in obj[roster]
                            if row["call_id"] == "first"]
        out = run(p,r,q,n)
        self.assertEqual(out["status"],"HOLD")
        self.assertEqual(out["reused_attempt_identities"],[["invocation:first",["first","retry"]]])
        self.assertEqual(out["uncovered_required_ranges"],{"ch1:RAW":[[0,4]]})
        self.assertEqual(out["verified_clipping"],[["tail",8,4]])
        for obj, roster in ((r,"responses"),(q,"rows"),(n,"results")):
            for row in obj[roster]:
                if row["call_id"] == "retry":
                    row["attempt_id"] = "invocation:retry"
        self.assertEqual(run(p,r,q,n)["status"],"PASS")

    def test_attempt_tokens_fail_closed_per_call_and_ledger(self):
        p = {**plan(), "require_call_evidence":True, "require_attempt_identity":True,
             "acquisition_context_sha256":"a"*64}
        pin = sha256(json.dumps(p).encode()).hexdigest()
        families = ((receipt,"responses","responses"),(points,"rows","point"),
                    (native,"results","native_status"))
        choices = ("head","tail","foreign",None)
        for response, point, status in product(choices, repeat=3):
            payloads = []
            for (factory, roster, role), injected in zip(families,(response,point,status)):
                payload = factory()
                payload.update(acquisition_context_sha256="a"*64,frozen_plan_sha256=pin)
                for row in payload[roster]:
                    token = "head" if row["call_id"]=="first" else injected
                    if token is not None:
                        row["attempt_id"] = token
                payloads.append(payload)
            out = run(p,*payloads)
            tail_valid = response == point == status and response in ("tail","foreign")
            head_valid = "head" not in (response,point,status)
            self.assertEqual(out["status"],"PASS" if tail_valid else "HOLD")
            self.assertEqual(out["verified_clipping"],[["tail",8,4]] if tail_valid else [])
            self.assertEqual(out["uncovered_required_ranges"], (
                {} if tail_valid else {"ch1:RAW":[[4,8]] if head_valid else [[0,8]]}))
            self.assertEqual(out["missing_attempt_identity"],
                             [["tail",role] for role in sorted(role for (_,_,role), value
                               in zip(families,(response,point,status)) if value is None)])
        del p["acquisition_context_sha256"]
        with self.assertRaisesRegex(ValueError,"attempt identity needs"):
            run(p,receipt())

    def test_attempt_token_disagreement_on_single_point_quarantines_the_call(self):
        p = {**plan(), "require_call_evidence":True, "require_attempt_identity":True,
             "acquisition_context_sha256":"a"*64}
        r,q,n = receipt(),points(),native()
        for obj, roster in ((r,"responses"),(q,"rows"),(n,"results")):
            obj.update(acquisition_context_sha256="a"*64,
                       frozen_plan_sha256=sha256(json.dumps(p).encode()).hexdigest())
            for row in obj[roster]:
                row["attempt_id"] = "transfer:" + row["call_id"]
        q["rows"][-1]["attempt_id"] = "wrong"
        out = run(p,r,q,n)
        self.assertEqual(out["status"],"HOLD")
        self.assertEqual(out["conflicting_attempt_identities"],[["tail",["transfer:tail","wrong"]]])
        self.assertEqual(out["uncovered_required_ranges"],{"ch1:RAW":[[4,8]]})
        q["rows"][-1]["attempt_id"] = None
        with self.assertRaisesRegex(ValueError,"invalid identity"):
            run(p,r,q,n)

    def test_frozen_axis_source_rejects_coherently_relabeled_stream(self):
        p, r, q, n = plan(), receipt(), points(), native()
        axis1, axis2 = "ch1:RAW", "ch2:RAW"
        for payload, field in ((p, "axes"), (p, "requests"), (r, "responses"),
                               (q, "rows"), (n, "results")):
            payload[field] += [{**row, "axis_id":axis2, **(
                {"call_id":"b:" + row["call_id"]} if "call_id" in row else {})}
                for row in payload[field]]
        z = {"axes":[{"axis_id":axis,"available_length":8} for axis in (axis1,axis2)]}
        p.update(require_axis_availability=True, require_call_evidence=True,
                 require_attempt_identity=True, acquisition_context_sha256="a"*64)
        ledgers = ((r,"responses","responses"), (q,"rows","point"),
                   (n,"results","native_status"), (z,"axes","axis_availability"))

        def bind():
            pin = sha256(json.dumps(p).encode()).hexdigest()
            for obj, field, _ in ledgers:
                obj.update(acquisition_context_sha256="a"*64, frozen_plan_sha256=pin)
                for row in obj[field]:
                    if "call_id" in row:
                        row["attempt_id"] = "capture:" + row["call_id"]

        bind()
        self.assertEqual(run(p,r,q,n,z)["status"],"PASS")
        # Even exact matching point ranges and unique invocation IDs above
        # cannot distinguish a replay from another physical acquisition stream.
        p["require_axis_source_binding"] = True
        expected = {axis1:"b"*64,axis2:"c"*64}
        for axis in p["axes"]:
            axis["axis_source_sha256"] = expected[axis["axis_id"]]
        for states in product(("correct","missing","foreign"), repeat=4):
            for (obj,field,_), state in zip(ledgers,states):
                for row in obj[field]:
                    axis = row["axis_id"]
                    if axis == axis1 and state == "missing":
                        row.pop("axis_source_sha256",None)
                    else:
                        row["axis_source_sha256"] = expected[axis2 if axis == axis1 and
                                                            state == "foreign" else axis]
            bind()
            out = run(p,r,q,n,z)
            good = all(state == "correct" for state in states)
            self.assertEqual(out["status"],"PASS" if good else "HOLD")
            self.assertEqual(out["uncovered_required_ranges"],{} if good else {axis1:[[0,8]]})
            self.assertEqual(out["verified_clipping"],[["b:tail",8,4]] +
                             ([["tail",8,4]] if good else []))
            found = out["axis_source_binding_mismatches"]
            self.assertEqual({x[0] for x in found},
                             {role for (_,_,role),state in zip(ledgers,states) if state != "correct"})
            self.assertEqual({x[2] for x in found},set() if good else {expected[axis1]})
            self.assertFalse(out["conflicting_attempt_identities"])
            self.assertFalse(out["evidence_context_mismatches"])

        for obj,field,_ in ledgers:
            for row in obj[field]:
                row["axis_source_sha256"] = expected[row["axis_id"]]
        row = q["rows"][3]
        row["axis_source_sha256"] = expected[axis2]
        out = run(p,r,q,n,z)
        self.assertEqual(out["uncovered_required_ranges"],{axis1:[[0,4]]})
        self.assertEqual(out["axis_source_binding_mismatches"],
                         [["point","first",expected[axis1],[expected[axis2]]]])
        row["axis_source_sha256"] = None
        with self.assertRaisesRegex(ValueError,"invalid axis source"):
            run(p,r,q,n,z)
        p["axes"][1]["axis_source_sha256"] = expected[axis1]
        with self.assertRaisesRegex(ValueError,"distinct from one another"):
            run(p,r,q,n,z)
        del p["require_attempt_identity"]
        with self.assertRaisesRegex(ValueError,"needs strict attempt identity"):
            run(p,r,q,n,z)

    def test_pinned_snapshot_detects_retained_record_substitution(self):
        p, r, q, n = plan(), receipt(), points(), native()
        axis, context, source = "ch1:RAW", "a"*64, "b"*64
        p.update(require_axis_source_binding=True, require_attempt_identity=True,
                 require_call_evidence=True, acquisition_context_sha256=context)
        p["axes"][0]["axis_source_sha256"] = source

        def bind():
            pin = sha256(json.dumps(p).encode()).hexdigest()
            for obj, field in ((r, "responses"), (q, "rows"), (n, "results")):
                obj.update(acquisition_context_sha256=context, frozen_plan_sha256=pin)
                for row in obj[field]:
                    row.update(axis_source_sha256=source,
                               attempt_id="invocation:" + row["call_id"])

        bind()
        self.assertEqual(run(p,r,q,n)["status"], "PASS")
        # Compatible source/call/index labels alone do not compare the
        # immutable acquisition record represented by each returned point.
        manifest = {"acquisition_context_sha256":context, "rows":[
            {"axis_id":axis,"native_index":i,"axis_source_sha256":source,
             "record_sha256":sha256(f"native immutable sample={i}".encode()).hexdigest()}
            for i in range(8)]}
        p["point_manifest_sha256"] = sha256(json.dumps(manifest).encode()).hexdigest()
        bind()
        for captured, frozen in zip(q["rows"],manifest["rows"]):
            captured["record_sha256"] = frozen["record_sha256"]
        self.assertEqual(run(p,r,q,n,manifest=manifest)["status"], "PASS")
        absent = run(p,r,q,n)
        self.assertEqual(absent["status"], "HOLD")
        self.assertTrue(absent["missing_required_point_manifest"])
        self.assertEqual(absent["uncovered_required_ranges"], {axis:[[0,8]]})
        self.assertFalse(absent["verified_clipping"])
        for i in range(8):
            row = q["rows"][i]
            good = row.pop("record_sha256")
            for defect in ("missing", "substituted"):
                if defect == "substituted":
                    row["record_sha256"] = manifest["rows"][(i+1) % 8]["record_sha256"]
                audited = run(p,r,q,n,manifest=manifest)
                call, lo, hi = ("first",0,4) if i < 4 else ("tail",4,8)
                self.assertEqual(audited["status"], "HOLD")
                self.assertEqual(audited["point_record_mismatches"], [[call,axis,i]])
                self.assertEqual(audited["uncovered_required_ranges"], {axis:[[lo,hi]]})
                self.assertEqual(audited["verified_clipping"], [["tail",8,4]] if i < 4 else [])
            row["record_sha256"] = good
        incomplete = {**manifest,"rows":manifest["rows"][:-1]}
        with self.assertRaisesRegex(ValueError,"SHA-256 mismatch"):
            run(p,r,q,n,manifest=incomplete)
        p["point_manifest_sha256"] = sha256(json.dumps(incomplete).encode()).hexdigest()
        bind()
        out = run(p,r,q,n,manifest=incomplete)
        self.assertEqual(out["point_record_mismatches"], [["tail",axis,7]])
        for mutated, reason in (
            ({**manifest,"acquisition_context_sha256":"c"*64}, "context mismatch"),
            ({**manifest,"rows":manifest["rows"] + [manifest["rows"][0]]},
             "duplicate manifest point"),
            ({**manifest,"rows":[{**manifest["rows"][0],"axis_source_sha256":"c"*64}]},
             "axis source mismatch"),
        ):
            p["point_manifest_sha256"] = sha256(json.dumps(mutated).encode()).hexdigest()
            bind()
            with self.assertRaisesRegex(ValueError, reason):
                run(p,r,q,n,manifest=mutated)

    def test_strict_point_bytes_reject_stale_digest_echo_without_losing_other_calls(self):
        p, r, q, n = plan(), receipt(), points(), native()
        context, source, axis = "a"*64, "b"*64, "ch1:RAW"
        p.update(require_axis_source_binding=True, require_attempt_identity=True,
                 require_call_evidence=True, acquisition_context_sha256=context)
        p["axes"][0]["axis_source_sha256"] = source
        records = [b"f"] + [bytes((i, 250, 0)) for i in range(1, 8)]
        manifest = {"acquisition_context_sha256":context, "rows": [
            {"axis_id":axis, "native_index":i, "axis_source_sha256":source,
             "record_sha256":sha256(body).hexdigest()} for i,body in enumerate(records)]}
        p["point_manifest_sha256"] = sha256(json.dumps(manifest).encode()).hexdigest()

        def bind():
            pin = sha256(json.dumps(p).encode()).hexdigest()
            for obj, field in ((r,"responses"), (q,"rows"), (n,"results")):
                obj.update(acquisition_context_sha256=context, frozen_plan_sha256=pin)
                for row in obj[field]:
                    row.update(axis_source_sha256=source, attempt_id="call:" + row["call_id"])

        # Earlier mode would accept an on-paper fingerprint even when the
        # actual record is changed outside of the label ledger.
        bind()
        for row, frozen in zip(q["rows"], manifest["rows"]):
            row["record_sha256"] = frozen["record_sha256"]
        self.assertEqual(run(p, r, q, n, manifest=manifest)["status"], "PASS")
        p["require_point_record_bytes"] = True
        bind()
        out = run(p, r, q, n, manifest=manifest)
        self.assertEqual(out["status"], "HOLD")
        self.assertEqual(len(out["point_record_mismatches"]), 8)
        for row, body in zip(q["rows"], records):
            row["record_bytes_b64"] = b64encode(body).decode()
        out = run(p, r, q, n, manifest=manifest)
        self.assertEqual(out["status"], "PASS")
        self.assertTrue(out["scope"].endswith("_WITH_VERIFIED_SUPPLIED_POINT_RECORD_BYTES_ONLY"))
        # No trusted echo is needed when the supplied bytes match the pin.
        del q["rows"][7]["record_sha256"]
        self.assertEqual(run(p, r, q, n, manifest=manifest)["status"], "PASS")
        row = q["rows"][0]
        for defect in [None, "", "Zg=", "Zh==", "Zg==\n", "É", {}, "eA==",
                       b64encode(b"x"*4097).decode()]:
            with self.subTest(defect=repr(defect)[:18]):
                if defect is None:
                    row.pop("record_bytes_b64")
                else:
                    row["record_bytes_b64"] = defect
                out = run(p, r, q, n, manifest=manifest)
                self.assertEqual(out["status"], "HOLD")
                self.assertEqual(out["point_record_mismatches"], [["first", axis, 0]])
                self.assertEqual(out["uncovered_required_ranges"], {axis:[[0,4]]})
                self.assertEqual(out["verified_clipping"], [["tail",8,4]])
        row["record_bytes_b64"] = "Zg=="
        row["record_sha256"] = manifest["rows"][1]["record_sha256"]
        self.assertEqual(run(p, r, q, n, manifest=manifest)["point_record_mismatches"],
                         [["first", axis, 0]])
        del p["point_manifest_sha256"]
        with self.assertRaisesRegex(ValueError, "record bytes need a frozen point manifest"):
            run(p, r, q, n)

    def test_clipped_bytes_and_status_cannot_attest_native_entry_count(self):
        p, r, q, n = plan(), receipt(), points(), native()
        context, source, axis = "a"*64, "b"*64, "ch1:RAW"
        p.update(require_axis_source_binding=True, require_attempt_identity=True,
                 require_call_evidence=True, require_point_record_bytes=True,
                 acquisition_context_sha256=context)
        p["axes"][0]["axis_source_sha256"] = source
        p["requests"][1]["requested_rows"] = 100
        manifest = {"acquisition_context_sha256": context, "rows": []}
        for i, row in enumerate(q["rows"]):
            body = bytes((i, 250, 0))
            row["record_bytes_b64"] = b64encode(body).decode()
            manifest["rows"].append({"native_index": i, "axis_id": axis,
                                     "axis_source_sha256": source,
                                     "record_sha256": sha256(body).hexdigest()})
        p["point_manifest_sha256"] = sha256(json.dumps(manifest).encode()).hexdigest()

        def bind():
            pin = sha256(json.dumps(p).encode()).hexdigest()
            for obj, field in ((r, "responses"), (q, "rows"), (n, "results")):
                obj.update(acquisition_context_sha256=context, frozen_plan_sha256=pin)
                for row in obj[field]:
                    row.update(axis_source_sha256=source, attempt_id="call:" + row["call_id"])

        bind()
        # If the adapter actually requested 5 rather than 100, the return
        # span, clipping status, and all four returned bytes are unchanged.
        legacy = run(p, r, q, n, manifest=manifest)
        self.assertEqual(legacy["status"], "PASS")
        self.assertEqual(legacy["verified_clipping"], [["tail", 100, 4]])
        p["require_invoked_request"] = True
        bind()
        n["results"][1]["invoked_request"] = {"first_index": 0, "requested_rows": 4}
        for actual in (None, [4, 5], [4, 8], [3, 100], [4, 4], [4, 100]):
            with self.subTest(actual=actual):
                if actual is None:
                    n["results"][0].pop("invoked_request", None)
                else:
                    n["results"][0]["invoked_request"] = dict(zip(("first_index", "requested_rows"),
                                                                   actual))
                out = run(p, r, q, n, manifest=manifest)
                good = actual == [4, 100]
                self.assertEqual(out["status"], "PASS" if good else "HOLD")
                self.assertEqual(out["native_invoked_request_mismatches"],
                                 [] if good else [["tail", [4, 100], actual]])
                self.assertEqual(out["native_status_mismatches"], [])
                self.assertEqual(out["point_record_mismatches"], [])
                self.assertEqual(out["uncovered_required_ranges"], {} if good else {axis: [[4, 8]]})
                self.assertEqual(out["verified_clipping"], [["tail",100,4]] if good else [])

    def test_native_return_count_cannot_be_inferred_from_adapter_postprocessing(self):
        p, r, q, n = plan(), receipt(), points(), native()
        context, source, axis = "a"*64, "b"*64, "ch1:RAW"
        p.update(require_axis_source_binding=True, require_attempt_identity=True,
                 require_call_evidence=True, require_point_record_bytes=True,
                 require_invoked_request=True, acquisition_context_sha256=context)
        p["axes"][0]["axis_source_sha256"] = source
        p["requests"][1]["requested_rows"] = 100
        manifest = {"acquisition_context_sha256": context, "rows": []}
        for i, row in enumerate(q["rows"]):
            body = bytes((i, 250, 0))
            row["record_bytes_b64"] = b64encode(body).decode()
            manifest["rows"].append({"native_index": i, "axis_id": axis,
                                     "axis_source_sha256": source,
                                     "record_sha256": sha256(body).hexdigest()})
        p["point_manifest_sha256"] = sha256(json.dumps(manifest).encode()).hexdigest()
        n["results"][0]["invoked_request"] = {"first_index": 4, "requested_rows": 100}
        n["results"][1]["invoked_request"] = {"first_index": 0, "requested_rows": 4}

        def bind():
            pin = sha256(json.dumps(p).encode()).hexdigest()
            for obj, field in ((r, "responses"), (q, "rows"), (n, "results")):
                obj.update(acquisition_context_sha256=context, frozen_plan_sha256=pin)
                for row in obj[field]:
                    row.update(axis_source_sha256=source, attempt_id="call:" + row["call_id"])

        bind()
        self.assertEqual(run(p, r, q, n, manifest=manifest)["status"], "PASS")
        p["require_native_return_count"] = True
        bind()
        n["results"][1]["native_returned_rows"] = 4
        for count in (None, 0, 3, 5, 4):
            with self.subTest(count=count):
                if count is None:
                    n["results"][0].pop("native_returned_rows", None)
                else:
                    n["results"][0]["native_returned_rows"] = count
                out = run(p, r, q, n, manifest=manifest)
                good = count == 4
                self.assertEqual(out["status"], "PASS" if good else "HOLD")
                self.assertEqual(out["native_return_count_mismatches"],
                                 [] if good else [["tail", 4, count]])
                self.assertEqual(out["native_invoked_request_mismatches"], [])
                self.assertEqual(out["native_status_mismatches"], [])
                self.assertEqual(out["point_record_mismatches"], [])
                self.assertEqual(out["uncovered_required_ranges"], {} if good else {axis: [[4, 8]]})
                self.assertEqual(out["verified_clipping"], [["tail",100,4]] if good else [])
        n["results"][0]["native_returned_rows"] = True
        with self.assertRaises(ValueError):
            run(p, r, q, n, manifest=manifest)

    def test_absent_response_does_not_hide_native_plan_mismatches(self):
        p, r, q, n = plan(), receipt(), points(), native()
        context = "a" * 64
        p.update(require_attempt_identity=True, require_call_evidence=True,
                 require_invoked_request=True, require_native_return_count=True,
                 acquisition_context_sha256=context)
        pin = sha256(json.dumps(p).encode()).hexdigest()
        r["responses"] = [row for row in r["responses"] if row["call_id"] != "first"]
        q["rows"] = [row for row in q["rows"] if row["call_id"] != "first"]
        for obj, field in ((r, "responses"), (q, "rows"), (n, "results")):
            obj.update(acquisition_context_sha256=context, frozen_plan_sha256=pin)
            for row in obj[field]:
                row["attempt_id"] = "call:" + row["call_id"]
        tail, first = n["results"]
        tail.update(invoked_request={"first_index": 4, "requested_rows": 8},
                    native_returned_rows=4)
        first.update(axis_id="ch1:AVERAGED", outcome="OTHER_WARNING", native_returned_rows=99)
        for entry in (None, [1, 4], [0, 4]):
            with self.subTest(entry=entry):
                if entry is not None:
                    first["invoked_request"] = dict(zip(("first_index", "requested_rows"), entry))
                out = run(p, r, q, n)
                self.assertEqual(out["status"], "HOLD")
                self.assertEqual(out["missing_responses"], ["first"])
                self.assertEqual(out["native_status_mismatches"],
                                 [["first", "ch1:RAW", None, "ch1:AVERAGED", "OTHER_WARNING"]])
                self.assertEqual(out["native_invoked_request_mismatches"],
                                 [] if entry == [0, 4] else [["first", [0, 4], entry]])
                self.assertEqual(out["native_return_count_mismatches"], [])
                self.assertEqual(out["uncovered_required_ranges"], {"ch1:RAW": [[0, 4]]})
                self.assertEqual(out["verified_clipping"], [["tail", 8, 4]])
        first["axis_id"] = "ch1:RAW"
        self.assertEqual(run(p, r, q, n)["native_status_mismatches"], [])

    def test_point_plan_check_survives_missing_failed_and_shifted_projection(self):
        p, r, q, n = plan(), receipt(), points(), native()
        p.update(require_call_evidence=True, require_point_ordinals=True)
        for row in q["rows"]:
            row["call_row_ordinal"] = row["native_index"] % 4
        first_rows = [i for i in q["rows"] if i["call_id"] == "first"]
        cases = (
            ("missing", None),
            ("failed", {"first_returned_index": None, "returned_rows": 0, "status": "FAILED"}),
            ("shifted", {"first_returned_index": 1, "returned_rows": 4, "status": "RETRIEVED"}),
            ("correct", {"first_returned_index": 0, "returned_rows": 4, "status": "RETRIEVED"}),
        )
        tail = r["responses"][0]
        for label, projection in cases:
            with self.subTest(projection=label):
                r["responses"] = [tail]
                if projection is not None:
                    r["responses"].append(dict(projection, call_id="first", axis_id="ch1:RAW"))
                for i, row in enumerate(first_rows):
                    row["native_index"] = i + 1
                    row["call_row_ordinal"] = i
                out = run(p, r, q, n)
                self.assertEqual(out["point_plan_mismatches"],
                                 [["first", "ch1:RAW", 4, "OUTSIDE_FROZEN_SPAN"]])
                self.assertEqual(out["point_plan_ordinal_mismatches"],
                                 [["first", "ch1:RAW", i, i + 1] for i in range(3)])
                self.assertEqual(out["status"], "HOLD")
                self.assertEqual(out["verified_clipping"], [["tail", 8, 4]])
                self.assertEqual(out["uncovered_required_ranges"], {"ch1:RAW": [[0, 4]]})
                if label == "shifted":
                    self.assertEqual(out["point_ordinal_mismatches"], [])
                    self.assertEqual(out["points_outside_retrieved_span"], [])
                first_rows[0]["axis_id"] = "ch2:RAW"
                wrong = run(p, r, q, n)
                self.assertIn(["first", "ch2:RAW", 1, "WRONG_FROZEN_AXIS"],
                              wrong["point_plan_mismatches"])
                first_rows[0]["axis_id"] = "ch1:RAW"

    def test_matching_points_do_not_supply_absent_projection(self):
        p, r, q, n = plan(), receipt(), points(), native()
        r["responses"].pop()
        out = run(p, r, q, n)
        self.assertEqual(out["point_plan_mismatches"], [])
        self.assertEqual(out["uncovered_required_ranges"], {"ch1:RAW": [[0, 4]]})
        self.assertEqual(out["missing_responses"], ["first"])
        self.assertEqual(out["status"], "HOLD")

    def test_absent_projection_preserves_clean_point_count_lower_bound_only(self):
        p, r, q, n = plan(), receipt(), points(), native()
        context = "a"*64
        source = "b"*64
        p.update(require_attempt_identity=True, require_call_evidence=True,
                 require_invoked_request=True, require_native_return_count=True,
                 require_point_ordinals=True, require_axis_source_binding=True,
                 acquisition_context_sha256=context)
        p["axes"][0]["axis_source_sha256"] = source
        pin = sha256(json.dumps(p).encode()).hexdigest()
        r["responses"].pop()
        for obj, field in ((r, "responses"), (q, "rows"), (n, "results")):
            obj.update(acquisition_context_sha256=context, frozen_plan_sha256=pin)
            for row in obj[field]:
                row.update(attempt_id="call:" + row["call_id"], axis_source_sha256=source)
        for row in q["rows"]:
            row["call_row_ordinal"] = row["native_index"] % 4
        q["rows"] = [row for row in q["rows"] if row["native_index"] not in (1, 3)]
        tail, first = n["results"]
        tail.update(invoked_request={"first_index": 4, "requested_rows": 8}, native_returned_rows=4)
        first.update(invoked_request={"first_index": 0, "requested_rows": 4})
        for count in (None, 0, 1, 2, 4, 99):
            with self.subTest(count=count):
                if count is not None:
                    first["native_returned_rows"] = count
                out = run(p, r, q, n)
                expected = [["first", 2, count]] if count in (0, 1) else []
                self.assertEqual(out["native_return_count_lower_bound_conflicts"], expected)
                self.assertEqual(out["native_return_count_upper_bound_conflicts"],
                                 [["first", 4, 99]] if count == 99 else [])
                self.assertEqual(out["native_return_count_mismatches"], [])
                self.assertEqual(out["missing_responses"], ["first"])
                self.assertEqual(out["uncovered_required_ranges"], {"ch1:RAW": [[0, 4]]})
                self.assertEqual(out["verified_clipping"], [["tail", 8, 4]])
                self.assertEqual(out["status"], "HOLD")

        first["native_returned_rows"] = 0
        for field, bad in (("attempt_id", "different-attempt"), ("axis_source_sha256", "c"*64),
                           ("call_row_ordinal", 5), ("axis_id", "ch2:RAW")):
            with self.subTest(field=field):
                row = next(row for row in q["rows"] if row["call_id"] == "first")
                saved = row[field]
                row[field] = bad
                out = run(p, r, q, n)
                self.assertEqual(out["native_return_count_lower_bound_conflicts"], [])
                self.assertEqual(out["verified_clipping"], [["tail", 8, 4]])
                row[field] = saved

    def test_absent_projection_clipped_ceiling_needs_qualified_invocation(self):
        p, r, n = plan(), receipt(), native()
        context = "a"*64
        p.update(require_attempt_identity=True, require_call_evidence=True,
                 require_invoked_request=True, require_native_return_count=True,
                 require_axis_availability=True, acquisition_context_sha256=context)
        pin = sha256(json.dumps(p).encode()).hexdigest()
        r["responses"] = []
        q = {"axes": [{"axis_id": "ch1:RAW", "available_length": 8}]}
        for obj in (r, n, q):
            obj.update(acquisition_context_sha256=context, frozen_plan_sha256=pin)
        tail = n["results"][0]
        n["results"] = [tail]
        tail.update(attempt_id="tail-attempt",
                    invoked_request={"first_index": 4, "requested_rows": 8},
                    native_returned_rows=5)
        clean = run(p, r, None, n, q)
        self.assertEqual(clean["native_return_count_upper_bound_conflicts"], [["tail", 4, 5]])
        self.assertEqual(clean["native_return_count_lower_bound_conflicts"], [])
        self.assertEqual(clean["verified_clipping"], [])
        self.assertEqual(clean["uncovered_required_ranges"], {"ch1:RAW": [[0, 8]]})
        self.assertEqual(clean["status"], "HOLD")

        self.assertEqual(run(p, r, None, n)["native_return_count_upper_bound_conflicts"], [])
        q["axes"][0]["available_length"] = 9
        self.assertEqual(run(p, r, None, n, q)["native_return_count_upper_bound_conflicts"], [])
        q["axes"][0]["available_length"] = 8
        for key, wrong in (("axis_id", "wrong-axis"), ("invoked_request", {"first_index": 4, "requested_rows": 7}),
                           ("outcome", "ERROR"), ("native_returned_rows", 4)):
            with self.subTest(key=key):
                saved = tail[key]
                tail[key] = wrong
                self.assertEqual(run(p, r, None, n, q)["native_return_count_upper_bound_conflicts"], [])
                tail[key] = saved

    def test_return_count_needs_frozen_invocation_and_attempt_policy(self):
        p = plan()
        p["require_native_return_count"] = True
        with self.assertRaisesRegex(ValueError, "native return count needs strict invoked request"):
            run(p, receipt(), points(), native())

    def test_invoked_request_opt_in_needs_attempt_binding(self):
        p = plan()
        p["require_invoked_request"] = True
        with self.assertRaisesRegex(ValueError, "invoked request needs strict attempt identity"):
            run(p, receipt(), points(), native())

    def test_axis_availability_cli_pin_and_legacy_boundary(self):
        script = Path(__file__).resolve().parents[1]/"tools/audit_wgfmu_retrieval_delivery.py"
        p, r = plan(), receipt()
        good = {"axes":[{"axis_id":"ch1:RAW", "available_length":8}]}
        with self.assertRaisesRegex(ValueError, "frozen plan"):
            run(p, r, sizes=good)
        for malformed in (False, 1, "true"):
            p["require_axis_availability"] = malformed
            with self.assertRaisesRegex(ValueError, "must be true"):
                run(p, r)
        p["require_axis_availability"] = True
        with self.assertRaisesRegex(ValueError, "duplicate observed"):
            run(p, r, sizes={"axes":good["axes"]*2})
        with TemporaryDirectory() as td:
            paths = [Path(td, name) for name in ("plan", "receipt", "availability")]
            pins = []
            for path, payload in zip(paths, (p, r, good)):
                payload = json.dumps(payload).encode()
                path.write_bytes(payload)
                pins.append(sha256(payload).hexdigest())
            base = [sys.executable,str(script),*map(str, paths[:2]),
                    "--expected-plan-sha256",pins[0],"--expected-receipts-sha256",pins[1]]
            strict = base+["--axis-availability-ledger",str(paths[2]),
                           "--expected-axis-availability-ledger-sha256",pins[2]]
            for cmd, code, status in ((base,1,"HOLD"), (strict,0,"PASS"), (strict[:-2],2,"INVALID")):
                proc = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual((proc.returncode, json.loads(proc.stdout)["status"]), (code,status))
            paths[2].write_bytes(paths[2].read_bytes()+b" ")
            self.assertEqual(subprocess.run(strict, capture_output=True).returncode, 2)

    def test_exact_clipping_and_out_of_order_responses(self):
        out = run(plan(),receipt())
        self.assertEqual(out["status"],"PASS")
        self.assertEqual(out["verified_clipping"],[["tail",8,4]])
        self.assertEqual(out["uncovered_required_ranges"],{})

    def test_requested_size_cannot_hide_missing_actual_tail(self):
        for n in (1,2,3,5,8):
            out = run(plan(),receipt(n))
            self.assertEqual(out["status"],"HOLD")
            self.assertEqual(out["uncovered_required_ranges"],{"ch1:RAW":[[4,8]]})
            self.assertEqual(out["response_mismatches"],[
                ["tail","ch1:RAW",4,4,"ch1:RAW",4,n]])
        shifted = run(plan(),receipt(first_tail=5))
        self.assertEqual(shifted["status"],"HOLD")
        self.assertEqual(len(shifted["response_mismatches"]),1)

    def test_exact_receipts_can_fail_incomplete_plan(self):
        p = plan()
        p["requests"][0]["requested_rows"] = 3
        r = receipt()
        r["responses"][1]["returned_rows"] = 3
        out = run(p,r)
        self.assertEqual(out["response_mismatches"],[])
        self.assertEqual(out["uncovered_required_ranges"],{"ch1:RAW":[[3,4]]})
        self.assertEqual(out["status"],"HOLD")
        p["axes"][0]["required_ranges"] = [[0,3],[4,8]]
        self.assertEqual(run(p,r)["status"],"PASS")

    def test_missing_failed_unexpected_and_wrong_axis_are_distinct(self):
        r=receipt()
        r["responses"].pop()
        r["responses"][0].update(status="FAILED",first_returned_index=None,returned_rows=0)
        r["responses"].append({"call_id":"extra","axis_id":"ch1:RAW",
                               "first_returned_index":0,"returned_rows":4,"status":"RETRIEVED"})
        out = run(plan(),r)
        self.assertEqual(out["failed_responses"],["tail"])
        self.assertEqual(out["missing_responses"],["first"])
        self.assertEqual(out["unexpected_responses"],["extra"])
        self.assertEqual(out["uncovered_required_ranges"],{"ch1:RAW":[[0,8]]})
        wrong_axis = receipt()
        wrong_axis["responses"][0]["axis_id"]="ch1:AVERAGED"
        self.assertEqual(len(run(plan(),wrong_axis)["response_mismatches"]),1)

    def test_independent_pointwise_coverage_oracle(self):
        # Span arithmetic must not allocate individual points in real audits.
        # Cross-check every two seen and two required intervals on a 5-point oracle.
        spans = list(combinations(range(6),2))
        for a,b,c,d in product(spans,repeat=4):
            if a[1]>b[0]:
                continue
            actual = _uncovered((a,b),(c,d))
            expected = (set(range(*a))|set(range(*b))) - (set(range(*c))|set(range(*d)))
            self.assertEqual(set().union(*(set(range(*x)) for x in actual)),expected)

    def test_pinned_point_reconciliation_not_just_equal_span_or_aggregate_axis(self):
        q=points()
        self.assertEqual(run(plan(),receipt(),q)["status"],"PASS")
        q["rows"].reverse()
        self.assertEqual(run(plan(),receipt(),q)["status"],"PASS")
        for row in q["rows"]:
            row["call_id"]="tail" if row["call_id"]=="first" else "first"
        self.assertEqual(run(plan(),receipt())["status"],"PASS")
        out=run(plan(),receipt(),q)
        self.assertEqual(out["status"],"HOLD")
        self.assertEqual(out["missing_point_ranges_by_call"],{"first":[[0,4]],"tail":[[4,8]]})
        self.assertEqual(len(out["points_outside_retrieved_span"]),8)
        self.assertFalse(out["duplicate_points_within_call"])
        self.assertEqual(out["uncovered_required_ranges"],{"ch1:RAW":[[0,8]]})
        self.assertFalse(out["verified_clipping"])

    def test_duplicate_counts_and_wrong_axis_do_not_cover_or_hide_missing_labels(self):
        q=points()
        q["rows"][2]["native_index"]=3
        q["rows"][6]["axis_id"]="ch1:AVERAGED"
        q["rows"][5]["call_id"]="unlisted"
        out=run(plan(),receipt(),q)
        self.assertEqual(out["status"],"HOLD")
        self.assertEqual(out["duplicate_points_within_call"],[["first","ch1:RAW",3,2]])
        self.assertEqual(out["point_axis_mismatches"],[["tail","ch1:AVERAGED",6]])
        self.assertEqual(out["unexpected_point_calls"],["unlisted"])
        self.assertEqual(out["missing_point_ranges_by_call"],{"first":[[2,3]],"tail":[[5,7]]})
        self.assertEqual(out["uncovered_required_ranges"],{"ch1:RAW":[[0,8]]})
        self.assertFalse(out["verified_clipping"])

    def test_declared_point_failures_exclude_only_their_call(self):
        p,r=plan(),receipt()
        p["requests"][0]["requested_rows"]=5
        r["responses"][1]["returned_rows"]=5
        first_indices=set(range(5))
        tail_indices=set(range(4,8))
        mutations=(None, "missing", "duplicate", "axis", "outside")
        for first_fault, tail_fault, orphan in product(mutations,mutations,(False,True)):
            rows=[]
            expected=set()
            for call,indices,fault in (("first",first_indices,first_fault),
                                       ("tail",tail_indices,tail_fault)):
                call_rows=[{"call_id":call,"axis_id":"ch1:RAW","native_index":i}
                           for i in sorted(indices)]
                if fault == "missing":
                    call_rows.pop()
                elif fault == "duplicate":
                    call_rows.append(dict(call_rows[-1]))
                elif fault == "axis":
                    call_rows.append(dict(call_rows[-1],axis_id="ch1:AVERAGED"))
                elif fault == "outside":
                    call_rows.append(dict(call_rows[-1],native_index=8))
                else:
                    expected |= indices
                rows.extend(call_rows)
            if orphan:
                rows.append({"call_id":"unlisted","axis_id":"ch1:RAW","native_index":0})
            with self.subTest(first=first_fault,tail=tail_fault,orphan=orphan):
                out=run(p,r,{"rows":rows},native())
                gaps=out["uncovered_required_ranges"].get("ch1:RAW",[])
                self.assertEqual(set().union(*(set(range(*x)) for x in gaps)),
                                 set(range(8))-expected)
                self.assertEqual(out["verified_clipping"],
                                 [] if tail_fault else [["tail",8,4]])
                self.assertEqual(out["status"],
                                 "HOLD" if first_fault or tail_fault or orphan else "PASS")

    def test_overlapping_requests_are_not_duplicate_rows_within_a_request(self):
        p,r,q=plan(),receipt(),points()
        p["requests"][0]["requested_rows"]=5
        r["responses"][1]["returned_rows"]=5
        q["rows"].append({"call_id":"first","axis_id":"ch1:RAW","native_index":4})
        self.assertEqual(run(p,r,q)["status"],"PASS")
        r["responses"][1].update(status="FAILED",first_returned_index=None,returned_rows=0)
        out=run(p,r,q)
        self.assertEqual(out["status"],"HOLD")
        self.assertEqual(len(out["points_outside_retrieved_span"]),5)

    def test_empty_point_ledger_fails_closed_and_does_not_expand_huge_ranges(self):
        p,r=plan(),receipt()
        n=10_000_000_000
        p["axes"][0].update(available_length=n,required_ranges=[[0,n]])
        p["requests"]=p["requests"][:1]
        p["requests"][0]["requested_rows"]=n
        r["responses"]=r["responses"][1:]
        r["responses"][0]["returned_rows"]=n
        out=run(p,r,{"rows":[]})
        self.assertEqual(out["status"],"HOLD")
        self.assertEqual(out["missing_point_ranges_by_call"],{"first":[[0,n]]})
        self.assertEqual(out["uncovered_required_ranges"],{"ch1:RAW":[[0,n]]})

    def test_live_point_ledger_requires_verified_bytes_and_exact_rows(self):
        script = Path(__file__).resolve().parents[1]/"tools/audit_wgfmu_retrieval_delivery.py"
        with TemporaryDirectory() as d:
            cmd=[sys.executable,str(script)]
            for i,obj in enumerate((plan(),receipt(),points())):
                f=Path(d,str(i))
                payload=json.dumps(obj).encode()
                f.write_bytes(payload)
                if i==2:
                    cmd.append("--point-ledger")
                cmd += [str(f),("--expected-plan-sha256","--expected-receipts-sha256",
                                "--expected-point-ledger-sha256")[i],sha256(payload).hexdigest()]
            result=subprocess.run(cmd,text=True,capture_output=True)
            self.assertEqual((result.returncode,json.loads(result.stdout)["status"]),(0,"PASS"))
            result=subprocess.run(cmd[:-2],text=True,capture_output=True)
            self.assertEqual((result.returncode,json.loads(result.stdout)["status"]),(2,"INVALID"))
            f.write_bytes(payload+b" ")
            result=subprocess.run(cmd,text=True,capture_output=True)
            self.assertEqual((result.returncode,json.loads(result.stdout)["status"]),(2,"INVALID"))

    def test_exact_counts_do_not_establish_recorded_clipping_outcome(self):
        n=native()
        out=run(plan(),receipt(),points(),n)
        self.assertEqual((out["status"],out["verified_clipping"]),("PASS",[["tail",8,4]]))
        self.assertEqual(out["scope"],"PINNED_WGFMU_RETRIEVAL_STATUS_AND_POINT_LABELS_ONLY")
        for warning in ("OK","OTHER_WARNING","ERROR"):
            n["results"][0]["outcome"]=warning
            self.assertEqual(run(plan(),receipt(),points())["status"],"PASS")
            out=run(plan(),receipt(),points(),n)
            self.assertEqual(out["status"],"HOLD")
            self.assertEqual(out["uncovered_required_ranges"],{"ch1:RAW":[[4,8]]})
            self.assertFalse(out["verified_clipping"])
            self.assertEqual(out["native_status_mismatches"],[
                ["tail","ch1:RAW","RANGE_CLIPPED","ch1:RAW",warning]])

    def test_native_status_scope_distinguishes_extra_wrong_axis_and_failed(self):
        n=native()
        n["results"][0]["axis_id"]="ch1:AVERAGED"
        n["results"][1]["call_id"]="extra"
        out=run(plan(),receipt(),statuses=n)
        self.assertEqual(out["status"],"HOLD")
        self.assertEqual(out["missing_native_status_calls"],["first"])
        self.assertEqual(out["unexpected_native_status_calls"],["extra"])
        self.assertEqual(out["native_status_mismatches"],[
            ["tail","ch1:RAW","RANGE_CLIPPED","ch1:AVERAGED","RANGE_CLIPPED"]])
        n=native()
        n["results"][0]["outcome"]="ERROR"
        r=receipt()
        r["responses"][0].update(status="FAILED",first_returned_index=None,returned_rows=0)
        out=run(plan(),r,statuses=n)
        self.assertEqual(out["failed_responses"],["tail"])
        self.assertFalse(out["native_status_mismatches"])

    def test_live_native_status_uses_verified_pin_and_no_ad_hoc_codes(self):
        script=Path(__file__).resolve().parents[1]/"tools/audit_wgfmu_retrieval_delivery.py"
        with TemporaryDirectory() as td:
            cmd=[sys.executable,str(script)]
            for i,(obj,flag) in enumerate(zip((plan(),receipt(),native()),(
                    "--expected-plan-sha256","--expected-receipts-sha256",
                    "--expected-native-status-ledger-sha256"))):
                f=Path(td,str(i))
                raw=json.dumps(obj).encode()
                f.write_bytes(raw)
                if i==2:
                    cmd.append("--native-status-ledger")
                cmd.extend([str(f),flag,sha256(raw).hexdigest()])
            for variant, code in ((cmd,0),(cmd[:-2],2)):
                result=subprocess.run(variant,text=True,capture_output=True)
                self.assertEqual(result.returncode,code)
            f.write_bytes(raw+b" ")
            self.assertEqual(subprocess.run(cmd,text=True,capture_output=True).returncode,2)
        for outcome in (-4,"SUCCESS",[]):
            n=native()
            n["results"][0]["outcome"]=outcome
            with self.assertRaisesRegex(ValueError,"classification"):
                run(plan(),receipt(),statuses=n)

    def test_live_cli_rejects_wrong_pin_and_duplicate_response(self):
        script = Path(__file__).resolve().parents[1]/"tools/audit_wgfmu_retrieval_delivery.py"
        plan_bytes = json.dumps(plan()).encode()
        with TemporaryDirectory() as td:
            a,b = Path(td,"plan"),Path(td,"receipt")
            a.write_bytes(plan_bytes)
            r = receipt()
            raw=json.dumps(r).encode()
            b.write_bytes(raw)
            cmd=[sys.executable,str(script),str(a),str(b),"--expected-plan-sha256",
                 sha256(plan_bytes).hexdigest(),"--expected-receipts-sha256",sha256(raw).hexdigest()]
            result = subprocess.run(cmd,text=True,capture_output=True)
            self.assertEqual((result.returncode,json.loads(result.stdout)["status"]),(0,"PASS"))
            b.write_bytes(raw+b" ")
            result = subprocess.run(cmd,text=True,capture_output=True)
            self.assertEqual((result.returncode,json.loads(result.stdout)["status"]),(2,"INVALID"))
            r["responses"].append(r["responses"][0])
            with self.assertRaisesRegex(ValueError,"duplicate response"):
                run(plan(),r)
