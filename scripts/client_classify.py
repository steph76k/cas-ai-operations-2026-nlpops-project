"""Send one English comment to the classification endpoint."""

import argparse
import json

import httpx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument(
        "--comment",
        default="The article should include the actual costs and compare alternative solutions.",
    )
    args = parser.parse_args()
    response = httpx.post(
        f"{args.url.rstrip('/')}/classify",
        json={"comment": args.comment},
        timeout=600,
    )
    response.raise_for_status()
    print(json.dumps(response.json(), indent=2))


if __name__ == "__main__":
    main()
