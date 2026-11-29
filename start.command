#!/bin/bash
set -e
cd "$(dirname "$0")"
if [ ! -f .venv/bin/python ]; then
  echo 'Сначала выполните установку по инструкции README.md.'
  read -r -p 'Нажмите Enter для выхода.'
  exit 1
fi
.venv/bin/python app.py
