#!/bin/sh
# Generate the multi-molecule dataset used by ml/train_surrogate.py and
# ml/evaluate_transfer.py (RHF/6-31G). About 45 minutes on 8 laptop cores.
#
# Training molecules have at most two heavy atoms (CO2 excepted). The held-out set is
# one molecule of the same size and several larger ones, to test both "new molecule"
# and "bigger molecule than anything in training".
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
# Held out.
gen ch3nh2 80
for m in formic_acid formamide acetonitrile acetaldehyde ethanol propane; do gen $m 40; done
