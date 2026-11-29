import random
import unittest

from groupbench.elapsed_lag_support import AsOfClaim, AsOfFinding, SourceEdition, audit_asof_editions


class AsOfEditionTests(unittest.TestCase):
    def test_strict_boundary_substitution_and_omission(self):
        editions = [
            SourceEdition("cell-1", "001", 10),
            SourceEdition("cell-1", "1", 20),
            SourceEdition("cell-2", "third", 20),
        ]
        claims = [
            AsOfClaim("a", "cell-1", 10, None),
            AsOfClaim("b", "cell-1", 20, "1"),
            AsOfClaim("c", "cell-1", 20, "001"),
            AsOfClaim("d", "cell-1", 21, "001"),
            AsOfClaim("e", "cell-1", 21, "third"),
            AsOfClaim("f", "cell-1", 21, None),
            AsOfClaim("g", "cell-3", 21, None),
        ]
        expected = (
            AsOfFinding("a", "consistent", None),
            AsOfFinding("b", "edition_not_yet_available", "001"),
            AsOfFinding("c", "consistent", "001"),
            AsOfFinding("d", "superseded_edition", "1"),
            AsOfFinding("e", "unknown_edition", "1"),
            AsOfFinding("f", "omitted_available_edition", "1"),
            AsOfFinding("g", "consistent", None),
        )
        self.assertEqual(audit_asof_editions(reversed(editions), iter(claims)), expected)

    def test_invalid_ledgers_and_claims_fail_closed(self):
        good = SourceEdition("o", "v1", 1)
        claim = AsOfClaim("r", "o", 2, "v1")
        for rows, requests, error in [
            ([good, good], [claim], "duplicate edition"),
            ([good, SourceEdition("o", "v1", 5)], [claim], "duplicate edition"),
            ([good, SourceEdition("o", "v2", 1)], [claim], "ambiguous release"),
            ([SourceEdition("o", "v", True)], [claim], "invalid edition"),
            ([SourceEdition("o", " v", 1)], [claim], "invalid edition"),
            ([good], [AsOfClaim("r", "o", False, "v1")], "invalid claim"),
            ([good], [AsOfClaim("r", "o", 2, "")], "invalid claim"),
            ([good], [claim, claim], "duplicate request"),
            ([], [], "request roster"),
        ]:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                audit_asof_editions(rows, requests)

    def test_replay_against_exhaustive_filter_and_max(self):
        rng = random.Random(8392)
        for _ in range(40):
            editions = [
                SourceEdition(o, str(j), t)
                for o in ("a", "b", "c")
                for j, t in enumerate(rng.sample(range(-12, 17), rng.randrange(16)))
            ]
            rng.shuffle(editions)
            claims = []
            expected = []
            for idx, cutoff in enumerate(range(-14, 20)):
                observation = rng.choice(("a", "b", "c", "unseen"))
                known = [e for e in editions if e.observation_id == observation]
                eligible = [e for e in known if e.released_tick < cutoff]
                newest = max(eligible, key=lambda e: e.released_tick).edition_id if eligible else None
                used = rng.choice([None, "other"] + [e.edition_id for e in known])
                request_id = str(idx)
                claims.append(AsOfClaim(request_id, observation, cutoff, used))
                if used == newest:
                    status = "consistent"
                elif used is None:
                    status = "omitted_available_edition"
                elif any(e.edition_id == used for e in eligible):
                    status = "superseded_edition"
                elif any(e.edition_id == used for e in known):
                    status = "edition_not_yet_available"
                else:
                    status = "unknown_edition"
                expected.append(AsOfFinding(request_id, status, newest))
            self.assertEqual(audit_asof_editions(editions, claims), tuple(expected))
