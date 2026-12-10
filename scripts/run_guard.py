"""First step of the daily workflow: stops a call that is not clearly what it claims to be, and any call that would spend or
publish, without the owner switch PTA_AUTORUN. No network, no secrets, no cost.

  * An input-less dispatch is never accepted: the automatic call must name itself (production=yes or confirm=yes) and a manual
    test must say test=yes. Arbitrary input is not treated as the owner's approval to spend.
  * Without PTA_AUTORUN=true only test=yes (an explicit manual test) or a read-only operation (confirm, audit, verdict, chapters,
    metric) may start. Anything that spends or changes (topic, format, redo, release, redescribe, retire, resume) needs test=yes.
  * PTA_AUTORUN is read once when the job starts (a repository variable). It is not a live kill switch: stopping a run that is
    already working is the database kill switch (publisher.pause), which the run checks before every paid step."""
import os
import sys

PROD_SCHEDULES = ("17 21 * * *", "50 21 * * *")
READ_ONLY = ("CONFIRM", "AUDIT", "VERDICT", "CHAPTERS", "METRIC")
SPENDS_OR_CHANGES = ("TOPIC", "FORMAT", "REDO", "RELEASE", "REDESCRIBE", "RETIRE", "RESUME")


def decide(env) -> tuple[str, str]:
    """-> (action, reason), action is 'run' or 'stop'. Pure function of the environment."""
    on = env.get("AUTORUN") == "true"
    event, schedule = env.get("EVENT", ""), env.get("SCHEDULE", "")
    has = lambda k: bool(env.get(k, "").strip())  # noqa: E731
    if event == "schedule":
        if schedule in PROD_SCHEDULES and not on:
            return "stop", "production schedule while PTA_AUTORUN is off"
        return "run", "schedule"
    if event != "workflow_dispatch":
        return "stop", "unknown trigger"
    if env.get("PRODUCTION") == "yes":
        return ("run", "production=yes") if on else ("stop", "production=yes while PTA_AUTORUN is off")
    manual_test = env.get("TEST", "").strip() == "yes"
    if has("TEST") and not manual_test:
        return "stop", "test accepts only yes"
    named = [k for k in READ_ONLY + SPENDS_OR_CHANGES if has(k)]
    if not named and not manual_test:
        return "stop", "a dispatch with no input is not accepted; an automatic call names itself, a manual test sets test=yes"
    if on or manual_test:
        return "run", "dispatch"
    if any(k in SPENDS_OR_CHANGES for k in named):
        return "stop", "this call spends or changes and PTA_AUTORUN is off; an explicit manual test sets test=yes"
    return "run", "read-only operation"


if __name__ == "__main__":
    action, why = decide(os.environ)
    print(f"guard: {action} ({why})")
    sys.exit(0 if action == "run" else 1)
