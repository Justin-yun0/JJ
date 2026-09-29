#!/bin/sh
# Make sure the data volume is writable by the unprivileged "app" user, then drop root.
set -e
mkdir -p /data
if [ "$(id -u)" = "0" ]; then
  if [ "$(stat -c %u /data)" != "$(id -u app)" ] || [ -n "$(find /data -maxdepth 2 ! -user app -print -quit 2>/dev/null)" ]; then
    chown -R app:app /data
  fi
  export HOME=/home/app USER=app
  exec setpriv --reuid=app --regid=app --init-groups "$@"
fi
exec "$@"
