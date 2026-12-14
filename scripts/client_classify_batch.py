"""Send concurrent English comments to exercise server-side microbatching."""

import argparse
import asyncio
import json
from pathlib import Path
import time

import httpx


async def run(url: str, count: int) -> None:
    examples = json.loads(
        Path(__file__).with_name("classification_examples.json").read_text()
    )["examples"]
    async with httpx.AsyncClient(timeout=600, limits=httpx.Limits(max_connections=count)) as client:
        async def send(index: int):
            comment = examples[index % len(examples)]["comment"]
            response = await client.post(f"{url.rstrip('/')}/classify", json={"comment": comment})
            response.raise_for_status()
            result = response.json()
            assert result["comment"] == comment, "Response belongs to a different request"
            return result

        start = time.perf_counter()
        results = await asyncio.gather(*(send(index) for index in range(count)))
    print(json.dumps(results, indent=2))
    print(f"Completed {count} concurrent requests in {time.perf_counter() - start:.3f}s")
    print("Check API logs for 'Classification microbatch: size=...'.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--n", type=int, default=8)
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n must be positive")
    asyncio.run(run(args.url, args.n))


if __name__ == "__main__":
    main()
