#!/bin/bash
# Upload the English and Chinese drafts as two new projects to the Overleaf instance latex.ustc.edu.cn
# and set the Chinese project's compiler to XeLaTeX.
#
# Login, one of:
#   (a) account with email + password (the email / password form on the login page):
#         bash upload_overleaf.sh            -> asks for email and password (password not echoed)
#   (b) USTC unified identity login (统一身份认证, CAS): log in in the browser, copy the value of the cookie
#       "overleaf_session2" (browser devtools -> Application -> Cookies -> latex.ustc.edu.cn), then
#         OL_COOKIE='<value>' bash upload_overleaf.sh
# Credentials are only sent to latex.ustc.edu.cn and are not stored.
set -euo pipefail
BASE=https://latex.ustc.edu.cn
HERE=$(cd "$(dirname "$0")" && pwd)
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
JAR=$TMP/cookies.txt
csrf() { grep -o 'name="ol-csrfToken" content="[^"]*"' "$1" | head -1 | sed 's/.*content="//; s/"$//'; }

if [ -n "${OL_COOKIE:-}" ]; then
  printf 'latex.ustc.edu.cn\tFALSE\t/\tTRUE\t0\toverleaf_session2\t%s\n' "$OL_COOKIE" > "$JAR"
else
  read -r -p 'Overleaf email: ' EMAIL
  read -r -s -p 'Overleaf password: ' PASS; echo
  curl -s -c "$JAR" -b "$JAR" "$BASE/login" -o "$TMP/login.html"
  T=$(csrf "$TMP/login.html")
  code=$(curl -s -c "$JAR" -b "$JAR" -o "$TMP/login.json" -w '%{http_code}' -H 'Content-Type: application/json' \
         -H "X-CSRF-Token: $T" --data-binary @- "$BASE/login" <<EOF
{"_csrf":"$T","email":"$EMAIL","password":$(printf '%s' "$PASS" | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))')}
EOF
)
  unset PASS
  if [ "$code" != 200 ] || grep -qi '"message"' "$TMP/login.json"; then
    echo "login failed (HTTP $code): $(cat "$TMP/login.json")"; exit 1
  fi
fi

curl -s -c "$JAR" -b "$JAR" "$BASE/project" -o "$TMP/project.html"
T=$(csrf "$TMP/project.html")
[ -n "$T" ] || { echo 'not logged in (no CSRF token on /project): check the cookie or the password'; exit 1; }

upload() {   # folder project-name -> prints project id
  local dir=$1 name=$2
  (cd "$HERE/$dir" && zip -q -r "$TMP/$dir.zip" main.tex refs.bib IEEEtran.cls IEEEtran.bst $( [ -f latexmkrc ] && echo latexmkrc ))
  curl -s -c "$JAR" -b "$JAR" -H "X-CSRF-Token: $T" -F "name=$name" -F "qqfile=@$TMP/$dir.zip;type=application/zip" \
       "$BASE/project/new/upload" -o "$TMP/$dir.json"
  python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["project_id"]) if d.get("success") else sys.exit("upload failed: "+json.dumps(d))' "$TMP/$dir.json"
}

EN=$(upload wpf_powerspace_sde_en 'WPF power-space neural SDE (EN draft)')
echo "English project: $BASE/project/$EN"
ZH=$(upload wpf_powerspace_sde_zh 'WPF power-space neural SDE (中文初稿)')
echo "Chinese project: $BASE/project/$ZH"
code=$(curl -s -c "$JAR" -b "$JAR" -o /dev/null -w '%{http_code}' -H 'Content-Type: application/json' -H "X-CSRF-Token: $T" \
       -d '{"compiler":"xelatex"}' "$BASE/project/$ZH/settings")
[ "$code" = 204 ] || [ "$code" = 200 ] && echo 'Chinese project compiler set to XeLaTeX' \
  || echo "could not set the compiler (HTTP $code): set Menu -> Compiler -> XeLaTeX by hand"
