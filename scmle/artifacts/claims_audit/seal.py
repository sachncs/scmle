"""Checks of the claims file and the charter against the sealed ledger."""

from fractions import Fraction
import logging
import math
from typing import Any

from scmle.artifacts.claims_audit import files
from scmle.artifacts.claims_audit import verdict
from scmle.assurance.charter import sealing
import scmle.assurance.charter.rules
from scmle.assurance.ledger import budget
from scmle.assurance.ledger import confirm
from scmle.assurance.ledger import multiplicity
from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.contracts import signing

logger = logging.getLogger(__name__)


class Charter(files.Claims):
    """Checks of the charter file against the sealed ledger."""

    def authenticate(self) -> list[verdict.Finding]:
        """Checks that the charter file verifies and is the ledger's charter.

        Returns:
            A single finding for the charter if the file is absent
            (skipped), does not verify or names another hash (failing).
            Otherwise two findings: the passing charter finding, then one
            for the chartered rules (skipped if the charter fixes none,
            failing if the ledger or confirmation used other rules, else
            passing).

        Raises:
            InputError: If the signing key is unusable.
        """
        path = self.folder / files.CHARTER_FILE
        name = "charter verifies and matches the ledger"
        if not path.exists():
            return [
                verdict.Finding(
                    name=name,
                    status=verdict.SKIPPED,
                    detail=f"{files.CHARTER_FILE} is not in the run",
                )
            ]
        try:
            loaded = sealing.File(path=path).read(signing_key=self.key)
        except errors.InputError:
            # ERR-20: an unusable signing key (empty) is the caller's input
            # error and propagates, as its ValueError did before the error
            # types were narrowed; it is not a finding about the run.
            raise
        except errors.ScmleError as error:
            # handled: returned as a failed finding naming the error
            return [
                verdict.Finding(
                    name=name, status=verdict.FAIL, detail=str(error)
                )
            ]
        if loaded.digest != self.ledger.header.get("charter_hash"):
            return [
                verdict.Finding(
                    name=name,
                    status=verdict.FAIL,
                    detail="the ledger names another charter hash",
                )
            ]
        how = "signature verified" if loaded.signed else "hash only, not signed"
        return [
            verdict.Finding(
                name=name,
                status=verdict.PASS,
                detail=f"{loaded.digest[:12]} ({how})",
            ),
            self.ruled(loaded.charter.rules),
        ]

    def ruled(
        self, rules: scmle.assurance.charter.rules.Procedure | None
    ) -> verdict.Finding:
        """Checks that the ledger and the confirmation used the chartered rules.

        Args:
            rules: The rules the charter fixes, or None.

        Returns:
            A finding: skipped if the charter fixes no rules, failing if the
            ledger or confirmation used other rules, else passing.
        """
        step = "chartered rules were used"
        if rules is None:
            return verdict.Finding(
                name=step,
                status=verdict.SKIPPED,
                detail="the charter fixes no rules",
            )
        used = self.ledger.header["rule"]["rule"]
        confirmed = (self.ledger.confirmation or {}).get("rule")
        if used != rules.ledger or confirmed not in (
            None,
            rules.confirmation,
        ):
            return verdict.Finding(
                name=step,
                status=verdict.FAIL,
                detail=f"ledger rule {used!r} / confirmation rule "
                f"{confirmed!r} differ from the charter's "
                f"{rules.ledger!r} / {rules.confirmation!r}",
            )
        return verdict.Finding(
            name=step,
            status=verdict.PASS,
            detail=f"{used} and {rules.confirmation}",
        )


class Seal(files.Claims):
    """Checks of the claims file against the sealed ledger."""

    def anchor(self) -> verdict.Finding:
        """Checks that the claims file names the ledger's confirmation row.

        The claims file is written when the confirmation row is sealed, so
        it names that row's hash (`Ledger.sealed`). A refusal row may follow
        the confirmation (a refused second opening of `C`) and moves the
        head, so the current head is not the hash to compare with.

        Returns:
            A passing finding if the claims file names the confirmation
            row's hash, otherwise a failing one (also when the ledger is not
            sealed).
        """
        name = "claims file names the ledger head"
        sealed = self.ledger.sealed
        if (
            sealed is not None
            and self.document.get("heads", {}).get("ledger") == sealed
        ):
            return verdict.Finding(
                name=name, status=verdict.PASS, detail=f"head {sealed[:12]}"
            )
        return verdict.Finding(
            name=name,
            status=verdict.FAIL,
            detail="confirmed_claims.json names a different ledger head",
        )

    def compare(self, row: dict[str, Any], survivors: Any) -> list[str]:
        """Names the claims document header fields that differ from the seal.

        Args:
            row: The ledger's confirmation row.
            survivors: The ledger's frozen survivor set.

        Returns:
            The names of the differing fields, in a fixed order; empty if
            none.
        """
        document = self.document
        problems = []
        if document.get("digests", {}).get("survivors") != survivors.sha256:
            problems.append("survivor hash")
        if document.get("outcome") != row.get("outcome"):
            problems.append("outcome")
        if document.get("rule") != row.get("rule"):
            problems.append("rule")
        if document.get("alpha") != row.get("alpha_confirm"):
            problems.append("alpha_confirm")
        return problems

    def crosscheck(self) -> verdict.Finding:
        """Checks survivors, outcome and confirmed set against the ledger.

        Returns:
            A passing finding if the claims file agrees with the sealed
            ledger; otherwise a failing one listing what differs (also
            failing if the ledger is not sealed).
        """
        name = "claims agree with the sealed ledger"
        document = self.document
        row = self.ledger.confirmation
        survivors = self.ledger.remaining
        if row is None or survivors is None:
            return verdict.Finding(
                name=name,
                status=verdict.FAIL,
                detail="the ledger is not sealed",
            )
        problems = self.compare(row, survivors)
        ids = [
            self.admit(qualification.Claim, c)["identifier"]
            for c in document["claims"]
        ]
        if document.get("outcome") == confirm.NO_SURVIVORS:
            agreed = ids == []
        else:
            agreed = ids == list(survivors.hypotheses)
        if not agreed:
            problems.append("claim ids differ from the frozen survivors")
        confirmed = [
            self.admit(qualification.Claim, c)["identifier"]
            for c in document["claims"]
            if self.upheld(c)
        ]
        if confirmed != list(row.get("confirmed", [])):
            problems.append("confirmed set")
        if document.get("second") != row.get("stage_two"):
            problems.append("second-stage accounting")
        if problems:
            return verdict.Finding(
                name=name,
                status=verdict.FAIL,
                detail="differs from the ledger: " + ", ".join(problems),
            )
        return verdict.Finding(
            name=name,
            status=verdict.PASS,
            detail=f"{len(confirmed)} confirmed of {len(ids)} claims",
        )

    def rederive(self) -> verdict.Finding:
        """Replays the multiplicity rule on the p-values of `C`.

        Returns:
            A passing finding if the recorded adjusted p-values and tiers
            are reproduced; skipped if the outcome is not `confirmed`;
            failing if they differ or the replay is impossible.
        """
        name = "confirmation replays from the p-values on C"
        document = self.document
        if document.get("outcome") != confirm.CONFIRMED:
            return verdict.Finding(
                name=name,
                status=verdict.SKIPPED,
                detail=f"outcome is {document.get('outcome')!r}",
            )
        try:
            checks = {
                c["identifier"]: c
                for c in (
                    self.admit(qualification.Check, c)
                    for c in document["checks"]
                )
            }
            tested = [
                c
                for c in (
                    self.admit(qualification.Claim, c)
                    for c in document["claims"]
                )
                if f"{c['identifier']}:C" in checks
            ]
            values = [checks[f"{c['identifier']}:C"]["p_value"] for c in tested]
            adjustment = multiplicity.Adjustment.compute(
                values,
                budget.Correction(document["rule"]),
                Fraction(document["alpha"]),
            )
            for index, claim in enumerate(tested):
                recorded = claim["adjusted_p_value"]
                if recorded is None or not math.isclose(
                    recorded,
                    adjustment.adjusted[index],
                    abs_tol=verdict.TOLERANCE,
                ):
                    return verdict.Finding(
                        name=name,
                        status=verdict.FAIL,
                        detail=f"{claim['identifier']}: adjusted p differs",
                    )
                if self.upheld(claim) != adjustment.rejected[index]:
                    return verdict.Finding(
                        name=name,
                        status=verdict.FAIL,
                        detail=f"{claim['identifier']}: tier differs",
                    )
        except (
            ValueError,
            KeyError,
            TypeError,
            ZeroDivisionError,
        ) as error:
            # handled: returned as a failed finding naming the error
            return verdict.Finding(
                name=name,
                status=verdict.FAIL,
                detail=f"cannot replay: {error!r}",
            )
        return verdict.Finding(
            name=name,
            status=verdict.PASS,
            detail=f"{len(tested)} hypotheses, rule {document['rule']}",
        )

    @staticmethod
    def screen(
        record: dict[str, Any],
        survivors: Any,
        withdrawn: set[str],
        family: list[str],
        expected: str,
    ) -> list[str]:
        """Checks a second-stage record against the frozen survivors.

        Args:
            record: The claims document's `second` record.
            survivors: The ledger's frozen survivor set.
            withdrawn: The withdrawn hypothesis ids.
            family: The survivors that remain after the withdrawal.
            expected: The digest the family and survivors must hash to.

        Returns:
            What is inconsistent, in a fixed order; empty if nothing is.
        """
        problems = []
        if not withdrawn <= set(survivors.hypotheses):
            problems.append("a withdrawn id is not a survivor")
        if record["family"] != family:
            problems.append("family is not survivors minus withdrawn")
        if record["family_sha256"] != expected:
            problems.append("family hash")
        if record["survivors_sha256"] != survivors.sha256:
            problems.append("survivor hash")
        return problems

    def tally(self) -> verdict.Finding:
        """Checks the withdrawal accounting; withdrawn ids must not be tested.

        Returns:
            A finding: skipped if no withdrawal rule ran, passing if the
            family, its hash and the checks on `C` are consistent with the
            frozen survivors and no withdrawn survivor is confirmed,
            otherwise failing with the problems (also failing if the ledger
            has no frozen survivors).
        """
        name = "second-stage accounting is consistent"
        document = self.document
        record = document.get("second")
        if record is None:
            return verdict.Finding(
                name=name,
                status=verdict.SKIPPED,
                detail="no withdrawal rule ran",
            )
        survivors = self.ledger.remaining
        if survivors is None:
            return verdict.Finding(
                name=name,
                status=verdict.FAIL,
                detail="the ledger has no frozen survivors",
            )
        withdrawn = set(record["withdrawn"])
        family = [i for i in survivors.hypotheses if i not in withdrawn]
        expected = signing.Signer.digest(
            {"survivors_sha256": survivors.sha256, "family": family}
        )
        problems = self.screen(record, survivors, withdrawn, family, expected)
        tested = {
            self.admit(qualification.Check, c)["identifier"].split(":")[0]
            for c in document["checks"]
        }
        if tested & withdrawn:
            problems.append("a withdrawn survivor was tested on C")
        if tested - set(family):
            problems.append("a check on C is outside the family")
        problems.extend(
            "a withdrawn survivor is confirmed"
            for claim in document["claims"]
            if self.admit(qualification.Claim, claim)["identifier"] in withdrawn
            and self.upheld(claim)
        )
        if problems:
            return verdict.Finding(
                name=name, status=verdict.FAIL, detail="; ".join(problems)
            )
        return verdict.Finding(
            name=name,
            status=verdict.PASS,
            detail=(
                f"{len(family)} tested, {len(withdrawn)} withdrawn before C "
                "opened"
            ),
        )
