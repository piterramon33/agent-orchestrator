#!/usr/bin/env sh
# Creates deploy/secrets/ for compose.prod.yml: the Postgres password, the API and metrics
# tokens, and the Claude API key (asked for, not echoed). Run it once on the server:
#
#   sh deploy/init-secrets.sh
#
# Existing files are never overwritten, so running it again only fills in what is missing.
# The folder is readable by you alone; the files inside are readable by the containers'
# non-root user, which is why they are 644 and the folder is 700.
set -eu

dir="$(cd "$(dirname "$0")" && pwd)/secrets"
mkdir -p "$dir"
chmod 700 "$dir"

random() {
	if command -v openssl >/dev/null 2>&1; then
		openssl rand -hex 24
	else
		head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n'
	fi
}

write() { # name value
	if [ -s "$dir/$1" ]; then
		echo "kept     secrets/$1"
		return
	fi
	(umask 022 && printf '%s' "$2" >"$dir/$1")
	chmod 644 "$dir/$1"
	echo "created  secrets/$1"
}

write postgres_password "$(random)"
write orch_metrics_token "$(random)"
# One person who starts runs and one who approves them: no one approves their own runs.
write orch_api_tokens "admin:$(random):submit,reviewer:$(random):approve"

# Only needed when send_email sends over SMTP with a login: put the password in this file.
if [ ! -e "$dir/orch_smtp_password" ]; then
	(umask 022 && : >"$dir/orch_smtp_password")
	chmod 644 "$dir/orch_smtp_password"
	echo "created  secrets/orch_smtp_password (empty: fill it in to send email over SMTP)"
else
	echo "kept     secrets/orch_smtp_password"
fi

if [ ! -s "$dir/orch_anthropic_api_key" ]; then
	printf 'Claude API key (input hidden, empty to skip): '
	stty -echo 2>/dev/null || true
	read -r key || key=""
	stty echo 2>/dev/null || true
	echo
	if [ -n "$key" ]; then
		write orch_anthropic_api_key "$key"
	else
		echo "skipped  secrets/orch_anthropic_api_key - create it before starting the stack"
	fi
else
	echo "kept     secrets/orch_anthropic_api_key"
fi

echo
echo "API tokens are in deploy/secrets/orch_api_tokens (name:token:role, comma-separated)."
