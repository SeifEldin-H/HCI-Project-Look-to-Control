#!/usr/bin/env python3
"""
Analyse anonymised interaction-event logs for the Look to Control prototype.

No third-party packages are required.

Usage:
    python3 evaluate_hci.py --tasks tasks.csv --events events.csv --out results

The website must log the event types described in web_event_logger.js.
This script does NOT inspect webcam frames or infer gaze. It analyses events
reported by the website after its gaze/confirmation logic has run.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


TASK_COLUMNS = {"task_id", "expected_device", "expected_action"}
EVENT_COLUMNS = {
    "session_id",
    "participant_id",
    "condition",
    "trial_id",
    "task_id",
    "event_type",
    "timestamp_ms",
    "device",
    "action",
}
VALID_EVENT_TYPES = {
    "task_started",
    "device_selected",
    "activation_attempted",
    "action_executed",
    "action_cancelled",
    "task_completed",
    "activation_rejected",
}


def norm(value: object) -> str:
    """Normalise identifiers for case-insensitive comparisons."""
    return str(value or "").strip().casefold()


def read_csv_rows(path: Path) -> Tuple[List[dict], List[str]]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"{path} is empty or has no CSV header.")
        rows = list(reader)
        return rows, [str(name).strip() for name in reader.fieldnames]


def load_tasks(path: Path) -> Dict[str, dict]:
    rows, headers = read_csv_rows(path)
    missing = TASK_COLUMNS - set(headers)
    if missing:
        raise ValueError(
            f"{path} is missing required columns: {', '.join(sorted(missing))}"
        )

    tasks: Dict[str, dict] = {}
    for line_number, row in enumerate(rows, start=2):
        task_id = str(row.get("task_id", "")).strip()
        device = str(row.get("expected_device", "")).strip()
        action = str(row.get("expected_action", "")).strip()

        if not task_id or not device or not action:
            raise ValueError(
                f"{path}:{line_number}: task_id, expected_device and "
                "expected_action must all be filled in."
            )
        key = norm(task_id)
        if key in tasks:
            raise ValueError(f"{path}:{line_number}: duplicate task_id {task_id!r}.")
        tasks[key] = {
            "task_id": task_id,
            "expected_device": device,
            "expected_action": action,
            "description": str(row.get("description", "")).strip(),
        }

    if not tasks:
        raise ValueError(f"{path} contains no task definitions.")
    return tasks


def load_events(path: Path, tasks: Dict[str, dict]) -> Tuple[dict, List[str]]:
    rows, headers = read_csv_rows(path)
    missing = EVENT_COLUMNS - set(headers)
    if missing:
        raise ValueError(
            f"{path} is missing required columns: {', '.join(sorted(missing))}"
        )

    trials = defaultdict(list)
    warnings: List[str] = []

    for line_number, row in enumerate(rows, start=2):
        session_id = str(row.get("session_id", "")).strip()
        participant_id = str(row.get("participant_id", "")).strip()
        trial_id = str(row.get("trial_id", "")).strip()
        task_id = str(row.get("task_id", "")).strip()
        event_type = norm(row.get("event_type"))

        if not all([session_id, participant_id, trial_id, task_id, event_type]):
            raise ValueError(
                f"{path}:{line_number}: session_id, participant_id, trial_id, "
                "task_id and event_type are required."
            )

        task_key = norm(task_id)
        if task_key not in tasks:
            raise ValueError(
                f"{path}:{line_number}: task_id {task_id!r} is not defined in tasks.csv."
            )

        if event_type not in VALID_EVENT_TYPES:
            warnings.append(
                f"{path}:{line_number}: unrecognised event_type {event_type!r}; "
                "the event was retained but will not affect the standard metrics."
            )

        try:
            timestamp_ms = float(row.get("timestamp_ms", ""))
        except (TypeError, ValueError):
            raise ValueError(
                f"{path}:{line_number}: timestamp_ms must be a number "
                "(milliseconds from performance.now())."
            )

        if timestamp_ms < 0:
            raise ValueError(f"{path}:{line_number}: timestamp_ms cannot be negative.")

        event = {
            "session_id": session_id,
            "participant_id": participant_id,
            "condition": str(row.get("condition", "")).strip(),
            "trial_id": trial_id,
            "task_id": task_id,
            "event_type": event_type,
            "timestamp_ms": timestamp_ms,
            "device": str(row.get("device", "")).strip(),
            "action": str(row.get("action", "")).strip(),
            "line_number": line_number,
        }
        trials[(session_id, trial_id)].append(event)

    if not trials:
        raise ValueError(
            f"{path} contains no event rows. Run a test and export the website log first."
        )

    for events in trials.values():
        events.sort(key=lambda item: item["timestamp_ms"])

    return trials, warnings


def first_event(events: List[dict], event_type: str) -> Optional[dict]:
    return next((e for e in events if e["event_type"] == event_type), None)


def elapsed_seconds(start: Optional[dict], end: Optional[dict]) -> str:
    if start is None or end is None:
        return ""
    delta = end["timestamp_ms"] - start["timestamp_ms"]
    if delta < 0:
        return ""
    return f"{delta / 1000:.3f}"


def summarise_trial(
    trial_key: Tuple[str, str],
    events: List[dict],
    tasks: Dict[str, dict],
) -> dict:
    session_id, trial_id = trial_key
    task_id = events[0]["task_id"]
    task = tasks[norm(task_id)]
    expected_device = norm(task["expected_device"])
    expected_action = norm(task["expected_action"])

    started = first_event(events, "task_started")
    completed = first_event(events, "task_completed")

    selections = [e for e in events if e["event_type"] == "device_selected"]
    attempts = [e for e in events if e["event_type"] == "activation_attempted"]
    executions = [e for e in events if e["event_type"] == "action_executed"]
    cancellations = [e for e in events if e["event_type"] == "action_cancelled"]
    rejections = [e for e in events if e["event_type"] == "activation_rejected"]

    def is_correct_action(event: dict) -> bool:
        return (
            norm(event["device"]) == expected_device
            and norm(event["action"]) == expected_action
        )

    correct_executions = [e for e in executions if is_correct_action(e)]
    wrong_executions = [e for e in executions if not is_correct_action(e)]
    wrong_attempts = [e for e in attempts if not is_correct_action(e)]
    wrong_selections = [
        e for e in selections if norm(e["device"]) != expected_device
    ]

    first_correct = correct_executions[0] if correct_executions else None

    # Measure from the most recent correct selection before the first correct execution.
    prior_correct_selections = [
        e for e in selections
        if norm(e["device"]) == expected_device
        and first_correct is not None
        and e["timestamp_ms"] <= first_correct["timestamp_ms"]
    ]
    last_correct_selection = prior_correct_selections[-1] if prior_correct_selections else None

    # Measures software response from the most recent matching confirmation attempt.
    prior_correct_attempts = [
        e for e in attempts
        if is_correct_action(e)
        and first_correct is not None
        and e["timestamp_ms"] <= first_correct["timestamp_ms"]
    ]
    last_correct_attempt = prior_correct_attempts[-1] if prior_correct_attempts else None

    task_finish = completed or first_correct
    task_time = elapsed_seconds(started, task_finish)
    time_to_correct = elapsed_seconds(started, first_correct)
    selection_to_activation = elapsed_seconds(last_correct_selection, first_correct)
    confirmation_to_execution = elapsed_seconds(last_correct_attempt, first_correct)

    notes = []
    if started is None:
        notes.append("missing task_started event")
    if first_correct is None:
        notes.append("no correct action_executed event")
    if completed is None:
        notes.append("missing task_completed event; task_time uses first correct activation if available")
    if rejections:
        notes.append(f"{len(rejections)} activation_rejected event(s)")

    conditions = [e["condition"] for e in events if e["condition"]]
    condition = conditions[0] if conditions else "unspecified"
    if len(set(conditions)) > 1:
        notes.append("condition changed within this trial; first non-empty value used")

    participants = {e["participant_id"] for e in events}
    if len(participants) > 1:
        notes.append("participant_id changed within this trial")
    participant_id = events[0]["participant_id"]

    return {
        "session_id": session_id,
        "participant_id": participant_id,
        "condition": condition,
        "trial_id": trial_id,
        "task_id": task["task_id"],
        "description": task.get("description", ""),
        "expected_device": task["expected_device"],
        "expected_action": task["expected_action"],
        "successful": "yes" if first_correct else "no",
        "task_time_s": task_time,
        "time_to_first_correct_activation_s": time_to_correct,
        "selection_to_activation_s": selection_to_activation,
        "confirmation_to_execution_s": confirmation_to_execution,
        "wrong_selections": len(wrong_selections),
        "wrong_activation_attempts": len(wrong_attempts),
        "wrong_activations": len(wrong_executions),
        "correct_activations": len(correct_executions),
        "extra_correct_activations": max(0, len(correct_executions) - 1),
        "cancellations": len(cancellations),
        "rejected_activations": len(rejections),
        "notes": "; ".join(notes),
    }


def numeric_values(rows: Iterable[dict], key: str) -> List[float]:
    values = []
    for row in rows:
        try:
            value = float(row.get(key, ""))
        except (TypeError, ValueError):
            continue
        values.append(value)
    return values


def mean_or_blank(values: List[float]) -> str:
    return f"{statistics.mean(values):.3f}" if values else ""


def median_or_blank(values: List[float]) -> str:
    return f"{statistics.median(values):.3f}" if values else ""


def make_summary(rows: List[dict], group_fields: Tuple[str, ...]) -> List[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in group_fields)].append(row)

    summaries = []
    for keys, items in sorted(groups.items(), key=lambda pair: pair[0]):
        total = len(items)
        successful = sum(item["successful"] == "yes" for item in items)
        action_count = sum(
            int(item["correct_activations"]) + int(item["wrong_activations"])
            for item in items
        )
        wrong_action_count = sum(int(item["wrong_activations"]) for item in items)

        summary = {field: value for field, value in zip(group_fields, keys)}
        summary.update({
            "participants": len({item["participant_id"] for item in items}),
            "trials": total,
            "successful_trials": successful,
            "success_rate_pct": f"{(successful / total) * 100:.1f}" if total else "",
            "mean_task_time_s": mean_or_blank(numeric_values(items, "task_time_s")),
            "median_task_time_s": median_or_blank(numeric_values(items, "task_time_s")),
            "mean_selection_to_activation_s": mean_or_blank(
                numeric_values(items, "selection_to_activation_s")
            ),
            "mean_confirmation_to_execution_s": mean_or_blank(
                numeric_values(items, "confirmation_to_execution_s")
            ),
            "wrong_selections": sum(int(item["wrong_selections"]) for item in items),
            "wrong_activation_attempts": sum(
                int(item["wrong_activation_attempts"]) for item in items
            ),
            "wrong_activations": wrong_action_count,
            "wrong_activation_rate_pct": (
                f"{(wrong_action_count / action_count) * 100:.1f}"
                if action_count else ""
            ),
            "extra_correct_activations": sum(
                int(item["extra_correct_activations"]) for item in items
            ),
            "cancellations": sum(int(item["cancellations"]) for item in items),
        })
        summaries.append(summary)
    return summaries


def write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        path.write_text("No data\n", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyse anonymised Look to Control interaction event logs."
    )
    parser.add_argument("--tasks", default="tasks.csv", help="Task definitions CSV.")
    parser.add_argument("--events", default="events.csv", help="Website event export CSV.")
    parser.add_argument("--out", default="results", help="Output directory.")
    args = parser.parse_args()

    try:
        tasks = load_tasks(Path(args.tasks))
        trials, warnings = load_events(Path(args.events), tasks)
        task_results = [
            summarise_trial(key, events, tasks)
            for key, events in sorted(trials.items())
        ]

        output_dir = Path(args.out)
        output_dir.mkdir(parents=True, exist_ok=True)

        condition_summary = make_summary(task_results, ("condition",))
        participant_summary = make_summary(
            task_results, ("condition", "participant_id")
        )

        write_csv(output_dir / "task_results.csv", task_results)
        write_csv(output_dir / "condition_summary.csv", condition_summary)
        write_csv(output_dir / "participant_summary.csv", participant_summary)

        notes_path = output_dir / "analysis_notes.txt"
        with notes_path.open("w", encoding="utf-8") as handle:
            handle.write("Look to Control interaction-log analysis\n")
            handle.write("========================================\n\n")
            handle.write(
                "Timing is based on website event timestamps (performance.now()).\n"
            )
            handle.write(
                "No webcam frames, images, eye coordinates or participant names are analysed.\n\n"
            )
            if warnings:
                handle.write("Warnings:\n")
                for warning in warnings:
                    handle.write(f"- {warning}\n")
            else:
                handle.write("No CSV-format or event-type warnings were detected.\n")
            handle.write(
                "\nInterpretation:\n"
                "- task_time_s: task_started to task_completed; if task_completed is absent, "
                "task_started to first correct action_executed.\n"
                "- time_to_first_correct_activation_s: task_started to first correct action_executed.\n"
                "- selection_to_activation_s: latest correct device_selected to first correct action_executed.\n"
                "- confirmation_to_execution_s: latest matching activation_attempted to first correct action_executed.\n"
                "- wrong_selections count device_selected events for a device other than the task target.\n"
                "- wrong_activation_attempts count activation_attempted events with the wrong device or action.\n"
                "- wrong_activations count action_executed events with the wrong device or action.\n"
                "- Treat missing event logs as missing data, not evidence that no error occurred.\n"
            )

        print(f"Analysed {len(task_results)} trial(s) across "
              f"{len({r['participant_id'] for r in task_results})} participant code(s).")
        print(f"Results written to: {output_dir.resolve()}")
        print("Files: task_results.csv, condition_summary.csv, "
              "participant_summary.csv, analysis_notes.txt")
        if warnings:
            print(f"Warnings: {len(warnings)} (see analysis_notes.txt)")
        return 0

    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
