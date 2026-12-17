"""Owner approval gate for the operations that publish, delete or rewrite on YouTube (release, retire, redo, redescribe) and for
restarting after a stop (resume). No AI, no secrets.

The daily workflow runs these only after the `owner_gate` job, which sits in the GitHub environment OWNER_ENV. GitHub holds that
job until a required reviewer approves it on the run page. A token that can start workflows (for example the external scheduler's)
cannot approve: approving needs a person who is a required reviewer.

GitHub creates an environment with no rules when a workflow names one that does not exist. So this script checks, inside the
gated job, that the environment really has the repository owner as the ONLY required reviewer (any listed reviewer can approve),
no administrator bypass, and main as the only deployment branch. Anything else, including a read error,
stops the operation (fail closed).
"""
import json
import os
import sys
import urllib.request

OWNER_ENV = "owner-acts"


def decide(env_doc, owner, policies=None):
    """-> (ok, reason). Pure function of the environment document and its branch policy list GitHub returns.

    Strict on purpose: GitHub lets ANY listed reviewer approve, so the owner must be the only one (no other user, no team),
    admins must not bypass the rule, and the environment must be limited to the branch name main."""
    if not isinstance(env_doc, dict):
        return False, "environment unreadable"
    if not isinstance(owner, str) or not owner:
        return False, "owner login unknown"
    if env_doc.get("can_admins_bypass") is not False:
        return False, "administrators can bypass the environment rules (or the setting is unreadable)"
    reviewers = None
    for rule in env_doc.get("protection_rules") or []:
        if isinstance(rule, dict) and rule.get("type") == "required_reviewers":
            reviewers = rule.get("reviewers") or []
            break
    if reviewers is None:
        return False, f"environment {OWNER_ENV} has no required reviewer: set it in Settings > Environments before using these inputs"
    users = set()
    for r in reviewers:
        if not isinstance(r, dict) or r.get("type") != "User":
            return False, "a required reviewer is not a plain user (team or unknown)"
        users.add(((r.get("reviewer") or {}).get("login")))
    if users != {owner}:
        return False, "the owner must be the only required reviewer"
    dbp = env_doc.get("deployment_branch_policy")
    if not isinstance(dbp, dict) or dbp.get("custom_branch_policies") is not True or dbp.get("protected_branches") is not False:
        return False, "deployment branches are not limited to selected branches"
    if not isinstance(policies, list) or len(policies) != 1:
        return False, "the environment must allow exactly one deployment branch rule"
    only = policies[0]
    if not isinstance(only, dict) or only.get("name") != "main" or only.get("type") != "branch":
        return False, "the only deployment branch rule must be the branch main"
    return True, "owner is the only required reviewer, no admin bypass, main only"


def fetch(repo, token, suffix=""):
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/environments/{OWNER_ENV}{suffix}",
                                 headers={"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
                                          **({"Authorization": f"Bearer {token}"} if token else {})})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode())


if __name__ == "__main__":
    try:
        doc = fetch(os.environ["REPO"], os.environ.get("GH_READ", ""))
        policies = (fetch(os.environ["REPO"], os.environ.get("GH_READ", ""), "/deployment-branch-policies") or {}).get("branch_policies")
    except Exception as e:  # noqa: BLE001 - any failure means no
        doc = policies = None
        print(f"owner gate: could not read the environment ({type(e).__name__})")
    ok, why = decide(doc, os.environ.get("OWNER", ""), policies)
    print(f"owner gate: {'pass' if ok else 'stop'} ({why})")
    sys.exit(0 if ok else 1)
