"""First step of the daily workflow: stops a run that would reach prod, or look like the automatic call, without the owner
switch PTA_AUTORUN. No network, no secrets, no cost. A manual test must say so with at least one input (e.g. test=yes)."""
import os
import sys

PROD_SCHEDULES = ("17 21 * * *", "50 21 * * *")
INPUTS = ("TOPIC", "REDO", "RELEASE", "REDESCRIBE", "RETIRE", "CHAPTERS", "CONFIRM", "VERDICT", "AUDIT", "METRIC",
          "FORMAT", "PRODUCTION", "RESUME", "TEST")


def decide(env) -> tuple[str, str]:
    """-> (action, reason), action is 'run' or 'stop'. Pure function of the environment."""
    on = env.get("AUTORUN") == "true"
    event, schedule = env.get("EVENT", ""), env.get("SCHEDULE", "")
    if event == "schedule":
        if schedule in PROD_SCHEDULES and not on:
            return "stop", "production schedule while PTA_AUTORUN is off"
        return "run", "schedule"
    if event != "workflow_dispatch":
        return "stop", "unknown trigger"
    if env.get("PRODUCTION") == "yes" and not on:
        return "stop", "production=yes while PTA_AUTORUN is off"
    if not any(env.get(k, "").strip() for k in INPUTS) and not on:
        return "stop", "a dispatch with no input looks like the automatic call; a manual test sets test=yes"
    return "run", "dispatch"


if __name__ == "__main__":
    action, why = decide(os.environ)
    print(f"guard: {action} ({why})")
    sys.exit(0 if action == "run" else 1)
