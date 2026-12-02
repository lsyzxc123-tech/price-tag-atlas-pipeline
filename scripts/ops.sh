#!/usr/bin/env bash
# Clone the private operations repository (prompts, publishing policy, plans, saved state) into $PTA_OPS_DIR.
# Needs PTA_OPS_REPO (owner/name) and one credential that can read and push that one repository (the run pushes
# its state branch):
#   OPS_TOKEN       a fine-grained personal access token limited to that repository, Contents: read and write, or
#   OPS_DEPLOY_KEY  the private half of a deploy key of that repository with write access.
# The credential is stored only in the clone's own git config or the runner's temp directory.
set -euo pipefail
: "${PTA_OPS_DIR:?}" "${PTA_OPS_REPO:?set the repository variable PTA_OPS_REPO}"
[[ "$PTA_OPS_REPO" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] || { echo "PTA_OPS_REPO must look like owner/name"; exit 2; }
rm -rf "$PTA_OPS_DIR"
umask 077
if [ -n "${OPS_TOKEN:-}" ]; then
  b64=$(printf 'x-access-token:%s' "$OPS_TOKEN" | base64 -w0)
  echo "::add-mask::$b64"  # GitHub masks the secret itself, not its encoded form
  header="AUTHORIZATION: basic $b64"
  url="https://github.com/$PTA_OPS_REPO.git"
  git -c "http.https://github.com/.extraheader=$header" clone -q --depth 1 "$url" "$PTA_OPS_DIR"
  git -C "$PTA_OPS_DIR" config "http.https://github.com/.extraheader" "$header"
elif [ -n "${OPS_DEPLOY_KEY:-}" ]; then
  tmp=${RUNNER_TEMP:-$(mktemp -d)}
  printf '%s\n' "$OPS_DEPLOY_KEY" > "$tmp/ops_key"
  # GitHub's published host key (https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/githubs-ssh-key-fingerprints)
  echo "github.com ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl" > "$tmp/ops_known_hosts"
  ssh="ssh -i $tmp/ops_key -o IdentitiesOnly=yes -o UserKnownHostsFile=$tmp/ops_known_hosts -o StrictHostKeyChecking=yes"
  GIT_SSH_COMMAND="$ssh" git clone -q --depth 1 "git@github.com:$PTA_OPS_REPO.git" "$PTA_OPS_DIR"
  git -C "$PTA_OPS_DIR" config core.sshCommand "$ssh"
else
  echo "set the secret OPS_TOKEN or OPS_DEPLOY_KEY"; exit 2
fi
for d in prompts config plans; do [ -d "$PTA_OPS_DIR/$d" ] || { echo "ops repository has no $d/"; exit 2; }; done
echo "ops ready"
