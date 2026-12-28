from __future__ import annotations
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from roadseg.submission import validate_submission


def main():
    parser = argparse.ArgumentParser(description="Validate WKT submission structure and IDs.")
    parser.add_argument("--submission", required=True)
    parser.add_argument("--sample")
    parser.add_argument("--expected-rows", type=int, default=4548)
    args = parser.parse_args()
    result = validate_submission(args.submission, args.sample, args.expected_rows)
    print(result)

if __name__ == "__main__":
    main()
