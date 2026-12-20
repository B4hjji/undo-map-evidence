#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p results
python -m unittest discover -s experiments -v
for program in binary transfer stopping risk replicate summarize audit dependence sensors acrobot inverse extension_summary challenge review_summary
do
    echo "Running $program"
    python "experiments/$program.py"
done
