#!/usr/bin/env python3
"""Check the mechanism checksum and execute the independent backend tests."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verification/reference_suite"))
from common import ROOT, environment, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-binary", type=Path, default=ROOT / "build/reactive_3d_tests")
    args = parser.parse_args()
    expected = json.loads((ROOT / "baseline_provenance.json").read_text(encoding="utf-8-sig"))
    mechanism = ROOT / "cases/LiDryer.yaml"
    if sha(mechanism) != expected["mechanism_sha256"]:
        raise ValueError("Pinned Li-Dryer checksum mismatch")
    subprocess.run([str(args.test_binary), str(mechanism), "cantera"], env=environment(), check=True)
    print("Pinned mechanism and direct Cantera backend passed.")


if __name__ == "__main__":
    main()
