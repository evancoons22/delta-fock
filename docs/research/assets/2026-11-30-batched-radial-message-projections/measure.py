"""Measure warm prediction and isolated PaiNN duration in separate release builds."""
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ASSETS = Path(__file__).resolve().parent
ROOT = Path.cwd()
RESULTS = ROOT / "ml/results/delta_fock"
MODEL = RESULTS / "delta_fock_b3lyp_motifs_dfjxc0.dfnet"


def build_variants(work):
    for name in ["Cargo.lock", "Cargo.toml"]:
        shutil.copy(ROOT / name, work)
    for name in ["src", "examples"]:
        shutil.copytree(ROOT / name, work / name)
    (work / "data").symlink_to(ROOT / "data")
    example = work / "examples/07_delta_fock.rs"
    example.write_text(example.read_text().replace("in 0..5", "in 0..32")
                       .replace("t1s[2]", "t1s[16]").replace("tmts[2]", "tmts[16]"))

    source = work / "src/delta_fock.rs"
    current = source.read_text()
    source.write_bytes(subprocess.check_output(["git", "show", "428eabfee:src/delta_fock.rs"]))
    subprocess.run(["patch", "-p1", "-i", ASSETS / "packed-baseline.patch"], cwd=work, check=True)
    for variant, code in [("before", source.read_text()), ("batched", current)]:
        start = "        // PaiNN message-passing layers" if variant == "before" else "        self.pass_messages("
        end = "        // Learned quadrupole tensors per atom"
        assert code.count(start) == 1 and code.count(end) == 1
        timed = code.replace(start, "        let t = std::time::Instant::now();\n" + start)
        timed = timed.replace(end, '        eprintln!("{}", t.elapsed().as_nanos());\n' + end)
        for label, body in [(variant, code), (variant + "-phase", timed)]:
            source.write_text(body)
            subprocess.run(["cargo", "build", "--release", "--example", "07_delta_fock"],
                           cwd=work, check=True)
            shutil.copy(work / "target/release/examples/07_delta_fock", work / label)


def measure(work, label, fixture):
    out = work / "timing.json"
    err = work / "phase.log"
    with err.open("w") as log, subprocess.Popen(
        [work / label, MODEL, fixture, out], stdout=subprocess.PIPE, text=True, stderr=log,
        env={**os.environ, "RAYON_NUM_THREADS": "4"},
    ) as proc:
        for line in proc.stdout:
            if "Saved benchmark JSON" in line:
                proc.terminate()  # The remaining example runs a separate SCF demonstration.
                break
        else:
            raise RuntimeError(err.read_text())
    cases = json.loads(out.read_text())["cases"]
    if label.endswith("-phase"):
        samples = list(map(int, err.read_text().splitlines()))
        assert len(samples) == len(cases) * 65
        rows = []
        for i, case in enumerate(cases):
            start = 65 * i + 1  # skip the warm-up, then read each timed group
            rows.append(dict(name=case["name"],
                             phase_1t_ns=statistics.median(samples[start:start + 32]),
                             phase_4t_ns=statistics.median(samples[start + 32:start + 64])))
        return rows
    keys = ("name", "rust_1t_ms", "rust_mt_ms", "max_abs_diff_eh", "rms_diff_eh")
    return [{k: case[k] for k in keys} for case in cases]


def main(fixture):
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        build_variants(work)
        for suffix in ["", "-phase"]:
            data = {"before": [], "batched": []}
            for rep in range(6):
                for label in (data if rep % 2 == 0 else reversed(data)):
                    data[label].append(measure(work, label + suffix, fixture))
            topic = "message_phase" if suffix else "message_batch"
            path = RESULTS / f"{topic}_motifs_dfjxc0.json"
            path.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
