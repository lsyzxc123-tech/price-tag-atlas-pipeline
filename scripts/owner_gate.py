"""Owner approval gate for the operations that publish, delete or rewrite on YouTube (release, retire, redo, redescribe) and for
restarting after a stop (resume). No AI, no secrets.

The daily workflow runs these only after the `owner_gate` job, which sits in the GitHub environment OWNER_ENV. GitHub holds that
job until a required reviewer approves it on the run page. A token that can start workflows (for example the external scheduler's)
cannot approve: approving needs a person who is a required reviewer.

GitHub creates an environment with no rules when a workflow names one that does not exist. So this script checks, inside the
gated job, that the environment really has the repository owner as a required reviewer. Anything else, including a read error,
stops the operation (fail closed).
"""
import json
import os
import sys
import urllib.request

OWNER_ENV = "owner-acts"


def decide(env_doc, owner):
    """-> (ok, reason). Pure function of the environment document GitHub returns."""
    if not isinstance(env_doc, dict):
        return False, "environment unreadable"
    rules = env_doc.get("protection_rules") or []
    for rule in rules:
        if not isinstance(rule, dict) or rule.get("type") != "required_reviewers":
            continue
        logins = {((r or {}).get("reviewer") or {}).get("login") for r in rule.get("reviewers") or [] if (r or {}).get("type") == "User"}
        if owner in logins:
            return True, "owner is a required reviewer"
        return False, "required reviewers do not include the owner"
    return False, f"environment {OWNER_ENV} has no required reviewer: set it in Settings > Environments before using these inputs"


def fetch(repo, token):
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/environments/{OWNER_ENV}",
                                 headers={"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
                                          **({"Authorization": f"Bearer {token}"} if token else {})})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode())


if __name__ == "__main__":
    try:
        doc = fetch(os.environ["REPO"], os.environ.get("GH_READ", ""))
    except Exception as e:  # noqa: BLE001 - any failure means no
        doc = None
        print(f"owner gate: could not read the environment ({type(e).__name__})")
    ok, why = decide(doc, os.environ.get("OWNER", ""))
    print(f"owner gate: {'pass' if ok else 'stop'} ({why})")
    sys.exit(0 if ok else 1)
