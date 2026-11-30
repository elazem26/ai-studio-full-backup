#!/usr/bin/env python3
"""Clone elazem26/ai-studio using the conversation token; never print the token.
After cloning, rewrite the remote to a token-free URL."""
import json, subprocess, sys, os, re

REPO_DIR = "/home/z/my-project/ai-studio"

msgs = json.load(open("/tmp/zshare/messages.json"))
share = json.load(open("/tmp/zshare/share.json"))
meta = share["chat"]["history"]["messages"]
pat = re.compile(r"(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})")
cands = []
for k, m in msgs.items():
    for hit in pat.findall(m.get("content") or ""):
        cands.append((meta.get(k, {}).get("timestamp", 0), hit))
cands.sort()
token = cands[-1][1]

# remove any previous partial clone
if os.path.exists(REPO_DIR):
    subprocess.run(["rm", "-rf", REPO_DIR], check=True)

# clone with token in the URL passed via env so it is not on the command line
env = dict(os.environ, GIT_TOKEN=token, REPO_DIR=REPO_DIR)
r = subprocess.run(
    ["bash", "-c", 'git clone "https://x-access-token:$GIT_TOKEN@github.com/elazem26/ai-studio.git" "$REPO_DIR" 2>&1 | grep -v x-access-token'],
    env=env, capture_output=True, text=True)
print(r.stdout[-500:] or "clone output silent", r.stderr[-300:] if r.stderr else "")

# strip token from git config
subprocess.run(["git", "-C", REPO_DIR, "remote", "set-url", "origin",
                "https://github.com/elazem26/ai-studio.git"], check=True)
cfg = open(f"{REPO_DIR}/.git/config").read()
assert "ghp_" not in cfg and "x-access-token" not in cfg, "token leaked into git config!"
print("remote rewritten, config clean:", "github.com/elazem26/ai-studio.git" in cfg)

r = subprocess.run(["git", "-C", REPO_DIR, "log", "--oneline", "-10"], capture_output=True, text=True)
print(r.stdout)
r = subprocess.run(["git", "-C", REPO_DIR, "count-objects", "-vH"], capture_output=True, text=True)
print(r.stdout)
