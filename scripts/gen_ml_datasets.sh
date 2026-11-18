#!/bin/sh
# Generate the multi-molecule datasets used by the transfer experiments in ml/
# (RHF/6-31G). About two hours on 8 laptop cores; existing files are skipped.
#
# ROUND 1 trains on molecules with at most two heavy atoms (CO2 excepted) and holds
# out methylamine and six larger molecules (their first 40 geometries).
# ROUND 2 moves those seven into training, so every functional group is covered, and
# holds out four new, larger molecules.
set -e
BASIS=${BASIS:-6-31g}
gen() { # molecule  n
    [ -f "data/ml/$1_$BASIS.jsonl" ] && return
    cargo run --release --quiet --bin gen_dataset -- "data/molecules/$1.xyz" "$BASIS" \
        --n "$2" --n-ood 0 --out "data/ml/$1_$BASIS"
}
# Training set.
for m in h2 hf n2 co nh3 ch4; do gen $m 800; done
gen h2o 4000
for m in hcn c2h2 co2 h2o2 formaldehyde ch2nh ch3f ethylene ch3oh n2h4 c2h6; do gen $m 400; done
# Held out in round 1, training in round 2.
for m in ch3nh2 formic_acid formamide acetonitrile acetaldehyde ethanol; do gen $m 400; done
gen propane 200
# Held out in round 2.
for m in dimethyl_ether acetic_acid acetamide acetone; do gen $m 12; done
