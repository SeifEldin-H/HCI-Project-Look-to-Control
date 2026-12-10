// Look to Control — Interaction Event Logger

const hciSessionId =
    typeof crypto !== "undefined" && crypto.randomUUID
        ? crypto.randomUUID()
        : `session-${Date.now()}`;

let hciParticipantCode = "P01";
let hciCondition = "gaze_confirm";

const hciEventRows = [];

function setHciParticipantCode(code) {
    hciParticipantCode = String(code || "").trim();
}

function setHciCondition(condition) {
    hciCondition = String(condition || "").trim();
}

function logHciEvent({
    trialId,
    taskId,
    eventType,
    device = "",
    action = ""
}) {
    if (!trialId || !taskId || !eventType) {
        throw new Error("Missing required event information.");
    }

    hciEventRows.push({
        session_id: hciSessionId,
        participant_id: hciParticipantCode,
        condition: hciCondition,
        trial_id: String(trialId),
        task_id: String(taskId),
        event_type: String(eventType),
        timestamp_ms: performance.now().toFixed(3),
        device: String(device),
        action: String(action)
    });
}

function downloadHciEvents() {
    const columns = [
        "session_id",
        "participant_id",
        "condition",
        "trial_id",
        "task_id",
        "event_type",
        "timestamp_ms",
        "device",
        "action"
    ];

    const escapeCsv = value =>
        `"${String(value ?? "").replace(/"/g, '""')}"`;

    const csv = [
        columns.map(escapeCsv).join(","),
        ...hciEventRows.map(row =>
            columns.map(column => escapeCsv(row[column])).join(",")
        )
    ].join("\r\n");

    const blob = new Blob([csv], {
        type: "text/csv;charset=utf-8"
    });

    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");

    link.href = url;
    link.download =
        `look-to-control-${hciParticipantCode}-${Date.now()}.csv`;

    document.body.appendChild(link);
    link.click();
    link.remove();

    URL.revokeObjectURL(url);
}

function getHciEventCount() {
    return hciEventRows.length;
}