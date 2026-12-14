#!/bin/bash
# The real gate on five updates, three tries with the pass rule and one with the betting rule.
cd "$(dirname "$0")/.." || exit 1; O=results/gate.jsonl; : > $O
for x in "passes 1" "passes 2" "passes 3" "betting 1"; do rule=${x% *}; s=${x#* }; for c in same reworded-prompt missing-10 missing-25 top-1; do
  target/release/evalgate gate --rule $rule --candidate configs/$c.json --seed $s --conc 16 > /tmp/gate.$$ ; e=$?; tr -d '\n' < /tmp/gate.$$ | sed "s/}\$/,\"exit\":$e,\"seed\":$s}/" >> $O; echo >> $O; done; done
rm /tmp/gate.$$
