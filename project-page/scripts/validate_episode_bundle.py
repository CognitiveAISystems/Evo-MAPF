#!/usr/bin/env python3
"""Validate the frozen browser episode catalogue without experiment access."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "public" / "data" / "episodes"
EXPECTED_CHECKPOINTS = {
    "lc-mapf": "a2ef48df907f463426f14d6717a5b2893fa2de29e2141bb85755ad578b0f1aaf",
    "evo-mapf": "6136ab4f541be1f8f2a4d75e590a31a4e365e744e98a0385a8bd65325c45f22d",
}
EXPECTED_EVALUATOR_VERSION = "toolbox_official_unshielded_seeded_trace_v2"
CURRENT_HELD_OUT_SCALES = {
    "empty_room": [32, 64, 96, 128, 160, 192, 224],
    "dense_room": [32, 64, 96, 128],
    "dense_warehouse": [32, 64, 96, 128],
    "sparse_maze": [32, 64, 96, 128, 160, 192, 224],
    "dense_maze": [32, 64, 96, 128, 160],
    "ost003d": [64, 96, 128, 160, 192, 256, 384, 512],
}
EXPECTED_HELD_OUT_SCALES = {
    "empty_room": [32, 64, 96, 128, 160, 192, 224],
    "dense_room": [32, 64, 96, 128],
    "sparse_warehouse": [32, 64, 96, 128],
    "dense_warehouse": [32, 64, 96, 128],
    "sparse_maze": [32, 64, 96, 128, 160, 192, 224],
    "dense_maze": [32, 64, 96, 128, 160],
    "ost003d": [64, 96, 128, 160, 192, 256, 384, 512],
    "lak303d": [64, 96, 128, 160, 192, 384, 512],
    "paris_1_256": [64, 96, 128, 160, 192, 384, 512],
    "berlin_1_256": [64, 96, 128, 160, 192, 384, 512],
}


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def main() -> None:
    index = json.loads((BUNDLE / "index.json").read_text(encoding="utf-8"))
    report = json.loads((BUNDLE / "validation.json").read_text(encoding="utf-8"))
    if index["schemaVersion"] != 1 or report["schemaVersion"] != 1:
        raise ValueError("Unsupported episode schema")
    if index["episodeCount"] != len(index["episodes"]) or report["episodeCount"] != len(index["episodes"]):
        raise ValueError("Episode count mismatch")
    if digest(canonical_bytes(index)) != report["indexSha256"]:
        raise ValueError("Episode index hash mismatch")
    if "provenance" in index:
        releases = {
            73: (70, CURRENT_HELD_OUT_SCALES),
            123: (120, EXPECTED_HELD_OUT_SCALES),
        }
        release = releases.get(index["episodeCount"])
        if release is None:
            raise ValueError("Published catalogue must contain a validated 73- or 123-episode release")
        expected_held_out_count, expected_scales = release
        if report.get("heldOutTestCount") != expected_held_out_count or report.get("evolvedTrainingCount") != 3:
            raise ValueError("Published catalogue role counts do not match the release plan")
        if index["provenance"].get("checkpoints") != EXPECTED_CHECKPOINTS:
            raise ValueError("Published catalogue checkpoint hashes do not match the submitted policies")
        if report.get("checkpointSha256") != EXPECTED_CHECKPOINTS:
            raise ValueError("Validation report checkpoint hashes do not match the submitted policies")
        if index["provenance"].get("evaluatorVersion") != EXPECTED_EVALUATOR_VERSION:
            raise ValueError("Published catalogue does not preserve the proposed-action trace format")
        if report.get("evaluatorVersion") != EXPECTED_EVALUATOR_VERSION:
            raise ValueError("Validation report evaluator version mismatch")
        if index["provenance"].get("manifestSha256") != report.get("manifestSha256"):
            raise ValueError("Manifest provenance mismatch")
        if index["provenance"].get("evidenceScope") != "qualitative-reproducible-rollouts":
            raise ValueError("Published catalogue must identify its qualitative evidence scope")
        if index["provenance"].get("paperEpisodeMetricParityRequired") is not False:
            raise ValueError("Published catalogue must not claim individual paper-trajectory parity")
        if report.get("evidenceScope") != "qualitative-reproducible-rollouts":
            raise ValueError("Validation report evidence scope mismatch")
        if report.get("paperEpisodeMetricParityRequired") is not False:
            raise ValueError("Validation report must preserve the qualitative parity contract")
        held_out = [item for item in index["episodes"] if item["role"] == "held-out-test"]
        observed_scales = {
            family: sorted({int(item["agentCount"]) for item in held_out if item["familyId"] == family})
            for family in expected_scales
        }
        if observed_scales != expected_scales:
            raise ValueError("Published catalogue does not match its declared agent scales")
        combinations = {
            (item["familyId"], int(item["agentCount"])): set()
            for item in held_out
        }
        for item in held_out:
            combinations[(item["familyId"], int(item["agentCount"]))].add(int(item["scenarioIndex"]))
        if any(indices != {0, 16} for indices in combinations.values()):
            raise ValueError("Each held-out map and scale must contain scenarios 0 and 16")

    payload_hashes = report["payloadSha256"]
    observed_ids: list[str] = []
    rejected_total = 0
    for item in index["episodes"]:
        filename = Path(item["tracePath"]).name
        path = BUNDLE / filename
        compressed = path.read_bytes()
        expected_hash = payload_hashes.get(filename)
        if digest(compressed) != item["sha256"] or item["sha256"] != expected_hash:
            raise ValueError(f"Payload hash mismatch: {filename}")
        if len(compressed) != int(item["compressedBytes"]):
            raise ValueError(f"Payload size mismatch: {filename}")
        payload = json.loads(gzip.decompress(compressed))
        if payload["schemaVersion"] != 1 or payload["id"] != item["id"]:
            raise ValueError(f"Payload identity mismatch: {filename}")
        scenario = payload["scenario"]
        for key in ("role", "familyId", "label", "width", "height", "agentCount", "scenarioIndex", "horizon"):
            if scenario[key] != item[key]:
                raise ValueError(f"Scenario/index mismatch for {filename}: {key}")
        for policy in payload["policies"].values():
            if "provenance" in index and policy.get("evaluatorVersion") != EXPECTED_EVALUATOR_VERSION:
                raise ValueError(f"Policy evaluator version mismatch: {filename}")
            positions = policy["positions"]
            actions = policy.get("actions")
            if actions is not None and len(positions) != len(actions) + 1:
                raise ValueError(f"Position/action length mismatch: {filename}")
            timeline = policy["timeline"]
            if any(len(timeline[key]) != len(positions) for key in ("atGoal", "socAccrued", "rejectedConflicts")):
                raise ValueError(f"Timeline length mismatch: {filename}")
            events = {int(frame): agents for frame, agents in timeline["rejectedEvents"]}
            if len(events) != len(timeline["rejectedEvents"]):
                raise ValueError(f"Duplicate rejected-event frame: {filename}")
            previous_rejected = 0
            for frame, cumulative in enumerate(timeline["rejectedConflicts"]):
                delta = int(cumulative) - previous_rejected
                agents = events.get(frame, [])
                if delta != len(agents) or any(not 0 <= int(agent) < scenario["agentCount"] for agent in agents):
                    raise ValueError(f"Rejected-event timeline mismatch: {filename} at frame {frame}")
                previous_rejected = int(cumulative)
            if int(timeline["socAccrued"][-1]) != int(policy["summary"]["soc"]):
                raise ValueError(f"Final SoC mismatch: {filename}")
            if int(timeline["rejectedConflicts"][-1]) != int(policy["summary"]["rejectedConflicts"]):
                raise ValueError(f"Final rejected-proposal mismatch: {filename}")
            if bool(policy["summary"]["success"]) == bool(policy["summary"].get("failureReason")):
                raise ValueError(f"Terminal failure reason mismatch: {filename}")
            rejected_total += int(policy["summary"]["rejectedConflicts"])
        observed_ids.append(payload["id"])

    if len(observed_ids) != len(set(observed_ids)):
        raise ValueError("Duplicate episode IDs")
    if set(payload_hashes) != {Path(item["tracePath"]).name for item in index["episodes"]}:
        raise ValueError("Validation report contains stale payloads")
    bundled_payloads = {path.name for path in BUNDLE.glob("*.json.gz")}
    if bundled_payloads != set(payload_hashes):
        raise ValueError("Episode directory contains stale or missing payloads")
    if "provenance" in index and rejected_total <= 0:
        raise ValueError("Published catalogue contains no preserved rejected proposals")
    print(json.dumps({"episodeCount": len(observed_ids), "status": "valid"}, indent=2))


if __name__ == "__main__":
    main()
