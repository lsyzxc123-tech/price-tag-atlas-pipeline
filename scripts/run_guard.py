"""First step of the daily workflow: stops a call that is not clearly what it claims to be, and any call that would spend or
publish, without the owner switch PTA_AUTORUN. No network, no secrets, no cost.

  * An input-less dispatch is never accepted: the automatic call must name itself (production=yes or confirm=yes) and a manual
    test must say test=yes. Arbitrary input is not treated as the owner's approval to spend.
  * Without PTA_AUTORUN=true only a read-only operation (confirm, audit, verdict with exactly "yes"; a valid chapters or metric
    value) or an explicit manual test (test=yes, with topic or format) may start. Publishing (release), deleting (retire, and redo, which deletes the upload it replaces),
    rewriting a live description (redescribe) and restarting after a stop (resume) need the switch: test=yes does not stand in.
  * A value that is not valid for its operation is refused here, because the workflow would otherwise pass it on to the ordinary
    production path.
  * PTA_AUTORUN is read once when the job starts (a repository variable). It is not a live kill switch: stopping a run that is
    already working is the database kill switch (publisher.pause), which the run checks before every paid step."""
import os
import re
import sys

PROD_SCHEDULES = ("17 21 * * *", "50 21 * * *")
YES_OPS = ("CONFIRM", "AUDIT", "VERDICT")  # read-only operations that mean exactly "yes"
ID_OPS = {"CHAPTERS": re.compile(r"[a-z][0-9]{3}"), "METRIC": re.compile(r"[a-z][0-9]{3} [A-Za-z]+ [0-9]+(\.[0-9]+)?")}
TEST_MAY_SPEND = ("TOPIC", "FORMAT")  # a manual test may spend (private test uploads) with test=yes
OWNER_ACTS = ("RELEASE", "RETIRE", "REDO", "REDESCRIBE", "RESUME")  # publish, delete (redo deletes the replaced upload), rewrite a live description, restart after a stop: test=yes never stands in


def decide(env) -> tuple[str, str]:
    """-> (action, reason), action is 'run' or 'stop'. Pure function of the environment."""
    on = env.get("AUTORUN") == "true"
    event, schedule = env.get("EVENT", ""), env.get("SCHEDULE", "")
    val = lambda k: env.get(k, "").strip()  # noqa: E731
    if event == "schedule":
        if schedule in PROD_SCHEDULES and not on:
            return "stop", "production schedule while PTA_AUTORUN is off"
        return "run", "schedule"
    if event != "workflow_dispatch":
        return "stop", "unknown trigger"
    if val("PRODUCTION") == "yes":
        return ("run", "production=yes") if on else ("stop", "production=yes while PTA_AUTORUN is off")
    if val("PRODUCTION"):
        return "stop", "production accepts only yes"
    if val("TEST") and val("TEST") != "yes":
        return "stop", "test accepts only yes"
    # a value that is not valid for its read-only operation would fall through to the ordinary production path: refuse it here
    for k in YES_OPS:
        if val(k) and val(k) != "yes":
            return "stop", f"{k.lower()} accepts only yes"
    for k, pattern in ID_OPS.items():
        if val(k) and not pattern.fullmatch(val(k)):
            return "stop", f"{k.lower()} value is not valid"
    read_only = [k for k in YES_OPS + tuple(ID_OPS) if val(k)]
    owner_acts = [k for k in OWNER_ACTS if val(k)]
    may_spend = [k for k in TEST_MAY_SPEND if val(k)]
    manual_test = val("TEST") == "yes"
    if not (read_only or owner_acts or may_spend or manual_test):
        return "stop", "a dispatch with no input is not accepted; an automatic call names itself, a manual test sets test=yes"
    if on:
        return "run", "dispatch"
    if owner_acts:
        return "stop", "publishing, deleting, rewriting or restarting needs PTA_AUTORUN=true; test=yes does not stand in for it"
    if may_spend and not manual_test:
        return "stop", "this call spends and PTA_AUTORUN is off; an explicit manual test sets test=yes"
    if read_only and (may_spend or manual_test):
        return "stop", "a read-only operation does not carry a spending or test input"
    return "run", "manual test" if manual_test else "read-only operation"


if __name__ == "__main__":
    action, why = decide(os.environ)
    print(f"guard: {action} ({why})")
    sys.exit(0 if action == "run" else 1)
