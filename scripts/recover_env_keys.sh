#!/bin/bash
# Recover provider keys from the shared conversation into ai-studio/.env
# Values are written to files only — never echoed to stdout.
set -u
ENV=/home/z/my-project/ai-studio/.env
MS=/tmp/zshare/messages.json
cd /tmp/zshare

grab() { # $1=varname $2=pattern
  local v
  v=$(grep -oE "$2" "$MS" 2>/dev/null | tail -1)
  [ -n "$v" ] || return 1
  # add or replace in .env without printing
  if grep -q "^$1=" "$ENV" 2>/dev/null; then
    sed -i "s|^$1=.*|$1=$v|" "$ENV"
  else
    echo "$1=$v" >> "$ENV"
  fi
  echo "$1 OK"
}

touch "$ENV"
grab GROQ_API_KEY        "gsk_[A-Za-z0-9]{20,}"
grab GOOGLE_API_KEY      "AIza[A-Za-z0-9_-]{20,}"
grab OPENROUTER_API_KEY  "sk-or-[A-Za-z0-9-]{20,}"
grab GITHUB_TOKEN        "ghp_[A-Za-z0-9]{20,}"
grab CLOUDFLARE_API_TOKEN "cfut_[A-Za-z0-9-]{20,}"
# account id: org_ pattern
grab CLOUDFLARE_ACCOUNT_ID "org_[a-z0-9]{16,}"

# data/.gh-token for github-push / backups (start-production expects it)
mkdir -p /home/z/my-project/ai-studio/data
T=$(grep -oE "ghp_[A-Za-z0-9]{20,}" "$MS" | tail -1)
[ -n "$T" ] && printf '%s' "$T" > /home/z/my-project/ai-studio/data/.gh-token && chmod 600 /home/z/my-project/ai-studio/data/.gh-token && echo "data/.gh-token OK"
wc -l < "$ENV"
