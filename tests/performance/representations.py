"""Offline representation costs; run with --json PATH against each source snapshot."""

import argparse
import json
import platform
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from my_llm import MyCodec
from my_llm.middleware.models import messages_from_wire, tools_from_wire
from my_llm.middleware.protocol import wire_values
from my_llm.middleware.stream import MessageEvent
from my_llm.runtime.state import StreamState
from tests.helpers.protocols import PROTOCOLS
from tests.performance.workloads import Size, build


def measure(call, iterations, rounds):
    """Measure warm per-call wall time, with normal GC and no tracing."""
    for _ in range(3):
        call()
    samples = []
    for _ in range(rounds):
        start = perf_counter_ns()
        for _ in range(iterations):
            call()
        samples.append((perf_counter_ns() - start) / iterations / 1e6)
    return {"median_ms": median(samples), "samples_ms": samples}


def run(options):
    size = Size()
    report = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "size": asdict(size),
        "iterations": options.iterations,
        "rounds": options.rounds,
        "definition": (
            "Offline warm conversion, no SDK/network execution. Components measured "
            "separately include validation and required ownership copies; their times "
            "are not additive or a prediction of model-only pipeline performance."
        ),
        "cases": {},
    }
    for protocol in PROTOCOLS:
        workload = build(protocol, protocol, size, native=True)
        codec = MyCodec(semantic_loss_protocol="ignore")
        encoder = codec._codecs[protocol].encoder
        raw_messages = encoder._messages(workload.messages)
        raw_tools = encoder._tools(workload.tools)
        encoded = codec.encode(workload.messages, workload.tools, input_format=protocol)
        events = codec.encode(chunks=workload.events, input_format=protocol).stream
        event_wire = wire_values(events)

        def accumulate():
            state = StreamState("benchmark")
            state.feed(codec._encode_chunks(workload.events, protocol))
            state.finish()

        calls = {
            "encode_chunks": lambda: codec._encode_chunks(workload.events, protocol),
            "encode_accumulate": accumulate,
            "message_tool_convert": lambda: codec.convert(
                workload.messages, workload.tools, input_format=protocol, target_format=protocol
            ),
            "construct_models": lambda: (
                messages_from_wire(raw_messages),
                tools_from_wire(raw_tools),
            ),
            "project_models": lambda: (wire_values(encoded.messages), wire_values(encoded.tools)),
            "construct_events": lambda: [
                MessageEvent.from_validated_wire(event) for event in event_wire
            ],
            "project_events": lambda: wire_values(events),
        }
        report["cases"][protocol] = {
            "native_events": len(workload.events),
            "messages": len(encoded.messages),
            "tools": len(encoded.tools),
            "public_events": len(events),
            **{
                name: measure(call, options.iterations, options.rounds)
                for name, call in calls.items()
            },
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--rounds", type=int, default=7)
    options = parser.parse_args()
    options.json.write_text(json.dumps(run(options), ensure_ascii=False, indent=2) + "\n")
