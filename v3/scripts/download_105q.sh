#!/usr/bin/env bash
# Download + verify + unzip google_105Q_surface_code_d3_d5_d7.zip (5.7 GB) to ~/data/google_qec/.
# Resumable (curl -C -). md5 from the Zenodo API record 13273331. Unzips with Python
# zipfile (no `unzip` on the VM; it strips absolute/.. member paths). Run from ~/drift/v3.
set -euo pipefail
NAME=google_105Q_surface_code_d3_d5_d7.zip
URL="https://zenodo.org/api/records/13273331/files/$NAME/content"
MD5=21fa6ad35b395d838ebcdbc92e364a12
DEST="$HOME/data/google_qec"
mkdir -p "$DEST"
curl -fL --retry 5 -C - -o "$DEST/$NAME" "$URL"
echo "$MD5  $DEST/$NAME" | md5sum -c -
.venv/bin/python -I -m zipfile -e "$DEST/$NAME" "$DEST/"   # zip root is ${NAME%.zip}/
echo "unzipped to $DEST/${NAME%.zip}"
