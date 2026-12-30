"""Integration smoke test against an idle server with default RAM radix settings.

Run with python3 tests/t_replay.py [http://127.0.0.1:4001].
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from bench_api import chat


def main(url):
    prompt = "Read these numbers. " + " ".join(map(str, range(100))) + "\nReply with only the first number."
    messages = [{"role": "user", "content": prompt}]
    original, first = chat(url, messages, 1)
    one = first["last"]
    assert one["gen_tokens"] == 1 and one["gap_max_ms"] == 0, one
    assert one["ttft_ms"] > 0 and one["mtp_kept"] == one["mtp_dropped"] == 0, one

    replay, again = chat(url, messages, 1)
    assert again["last"]["cached_tokens"] == one["prompt_tokens"] - 1
    assert replay["choices"] == original["choices"], (original, replay)

    response, stats = chat(url, messages, 256)
    last = stats["last"]
    assert response["id"] == last["id"]
    assert last["cache_mode"] == "radix-rewind", last
    assert last["cached_tokens"] == one["prompt_tokens"] - 1, last
    assert 0 <= last["gap_p50_ms"] <= last["gap_p95_ms"] <= last["gap_p99_ms"] <= last["gap_max_ms"]
    assert last["ingest_wait_ms"] == last["refill_ms"] == 0, last
    print("Identical prompt replay and request metrics passed.")
    if last["finish_reason"] != "stop":
        raise RuntimeError("Need a completed assistant turn to test edited replies. Model did not stop.")
    edited = messages + [{"role": "assistant", "content": "Edited answer."},
                         {"role": "user", "content": "What is the second number?"}]
    _, stats = chat(url, edited, 1)
    turn = stats["last"]
    assert turn["cache_mode"] == "radix-turn-rewind", turn
    assert turn["cached_tokens"] == last["cached_tokens"], turn
    print("Edited turn replay passed.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:4001")
