import argparse
import os
from datetime import datetime

from fastf1.livetiming.client import SignalRClient

LIVE_FILE = os.environ.get("LIVE_FILE", "live_timing.txt")


def main():
    parser = argparse.ArgumentParser(
        description="Capture FastF1 live timing during an active F1 session."
    )
    parser.add_argument(
        "--output",
        default=LIVE_FILE,
        help="Path to the live timing file written by SignalRClient.",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to an existing file instead of clearing it first.",
    )
    args = parser.parse_args()

    if not args.append:
        with open(args.output, "w") as file:
            file.write("")

    print(f"[{datetime.now().isoformat(timespec='seconds')}] Live capture starting", flush=True)
    print(f"Output file: {args.output}", flush=True)
    print("Waiting for FastF1 live timing messages...", flush=True)

    client = SignalRClient(args.output)
    client.start()


if __name__ == "__main__":
    main()
