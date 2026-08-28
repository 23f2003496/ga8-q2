from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
from typing import Any, Dict, List, Optional
import hashlib
import json
import datetime
import re

app = FastAPI()

# In-memory store: runId -> full response + input fingerprint (for replay and conflict)
run_store: Dict[str, Dict[str, Any]] = {}

ISO8601_REGEX = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,3})?(Z|[+\-]\d{2}:\d{2})$"
)

def is_valid_iso8601(ts: Any) -> bool:
    if not isinstance(ts, str):
        return False
    m = ISO8601_REGEX.match(ts)
    if not m:
        return False
    # Validate offset range
    offset = m.group(2)
    if offset != "Z":
        try:
            hh = int(offset[1:3])
            mm = int(offset[4:6])
            if hh > 14 or mm > 59 or (hh == 14 and mm != 0):
                return False
        except Exception:
            return False
    return True

def parse_iso8601_to_utc(ts: str) -> Optional[datetime.datetime]:
    try:
        if ts.endswith("Z"):
            fmt = "%Y-%m-%dT%H:%M:%S.%fZ" if "." in ts else "%Y-%m-%dT%H:%M:%SZ"
            dt = datetime.datetime.strptime(ts, fmt)
            return dt.replace(tzinfo=datetime.timezone.utc)
        else:
            dt = datetime.datetime.fromisoformat(ts)
            return dt.astimezone(datetime.timezone.utc)
    except Exception:
        return None

def sha256_hex_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def compact_json(obj: Any) -> bytes:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

def utf8_sort_key(s: str) -> bytes:
    return s.encode("utf-8")

def deduplicate_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    # Key: (entity, eventTime UTC)
    # Keep highest integer version, tie-break by smallest UTF-8 id
    key_map = {}
    for r in rows:
        etime_utc = parse_iso8601_to_utc(r["eventTime"])
        if etime_utc is None:
            continue  # Invalid eventTime ignored in dedupe, handled later in validation
        key = (r["entity"], etime_utc.isoformat())
        if key not in key_map:
            key_map[key] = r
        else:
            current = key_map[key]
            if r["version"] > current["version"]:
                key_map[key] = r
            elif r["version"] == current["version"]:
                if utf8_sort_key(r["id"]) < utf8_sort_key(current["id"]):
                    key_map[key] = r
    result = list(key_map.values())
    result.sort(key=lambda r: (utf8_sort_key(r["id"]), json.dumps(r, separators=(",", ":"), ensure_ascii=False).encode("utf-8")))
    return result

def feature_eligibility(rows: List[Dict[str, Any]], forbidden: List[str]) -> List[str]:
    if not rows:
        return []

    # Features present in every row
    feature_sets = [set(row.get("features", {}).keys()) for row in rows]
    common_features = set.intersection(*feature_sets) if feature_sets else set()

    # Remove forbidden features
    eligible_features = [f for f in common_features if f not in forbidden]

    # Check availableAt <= predictionTime in every row
    filtered_features = []
    for feature in sorted(eligible_features, key=utf8_sort_key):
        eligible = True
        for row in rows:
            feat = row["features"].get(feature)
            if not feat:
                eligible = False
                break
            avail_at = feat.get("availableAt")
            pred_time = row.get("predictionTime")
            if not (is_valid_iso8601(avail_at) and is_valid_iso8601(pred_time)):
                eligible = False
                break
            avail_dt = parse_iso8601_to_utc(avail_at)
            pred_dt = parse_iso8601_to_utc(pred_time)
            if avail_dt is None or pred_dt is None or avail_dt > pred_dt:
                eligible = False
                break
        if eligible:
            filtered_features.append(feature)
    return filtered_features

def validate_float_0_1(value):
    return isinstance(value, (int, float)) and 0 <= value <= 1

def select_trial(trials, numTrialsLimit):
    if len(trials) > numTrialsLimit:
        return None, ["TRIAL_LIMIT_EXCEEDED"]
    eligible = [t for t in trials if
                t.get("status") == "SUCCEEDED" and
                isinstance(t.get("evalMetric"), (int, float)) and
                not (t.get("evalMetric") is None or t.get("evalMetric") != t.get("evalMetric") or t.get("evalMetric") in {float('inf'), float('-inf')})
               ]
    if not eligible:
        return None, ["NO_SUCCESSFUL_TRIAL"]
    # Maximize evalMetric, tie-break smallest trialId
    eligible.sort(key=lambda t: (-t["evalMetric"], t["trialId"]))
    return eligible[0], []

@app.post("/bqml")
async def bqml(request: Request):
    try:
        data = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"error": "INVALID_INPUT"})

    phase = data.get("phase")
    if phase == "select":
        runId = data.get("runId")
        forbiddenFeatures = data.get("forbiddenFeatures")
        numTrialsLimit = data.get("numTrialsLimit")
        rows = data.get("rows")
        trials = data.get("trials")

        # Validate basic inputs
        if (not isinstance(runId, str) or not (0 < len(runId) <=128) or
            not isinstance(forbiddenFeatures, list) or
            not isinstance(numTrialsLimit, int) or numTrialsLimit <= 0 or
            not isinstance(rows, list) or len(rows) == 0 or
            not isinstance(trials, list)):
            resp = {
                "runId": runId if isinstance(runId, str) else None,
                "selectedTrialId": None,
                "trainRowIds": [],
                "evalRowIds": [],
                "featureNames": [],
                "datasetDigest": None,
                "reasonCodes": ["INVALID_INPUT"]
            }
            return resp

        # Check runId replay / conflict
        input_fingerprint = json.dumps(data, sort_keys=True, separators=(',', ':'))
        stored = run_store.get(runId)
        if stored:
            if stored.get("_inputFingerprint") == input_fingerprint:
                res = stored.copy()
                res.pop("_inputFingerprint", None)
                return res
            else:
                return JSONResponse(status_code=409, content={"error": "RUN_ID_CONFLICT"})

        # Validate trials (unique trialId, status, evalMetric)
        trial_ids = set()
        for t in trials:
            if ("trialId" not in t or "status" not in t or "evalMetric" not in t or
                not isinstance(t["trialId"], int) or t["trialId"] < 0 or
                t["status"] not in ("SUCCEEDED", "FAILED") or
                not isinstance(t["evalMetric"], (int, float))):
                resp = {
                    "runId": runId,
                    "selectedTrialId": None,
                    "trainRowIds": [],
                    "evalRowIds": [],
                    "featureNames": [],
                    "datasetDigest": None,
                    "reasonCodes": ["INVALID_INPUT"]
                }
                run_store[runId] = resp.copy()
                run_store[runId]["_inputFingerprint"] = input_fingerprint
                return resp
            if t["trialId"] in trial_ids:
                resp = {
                    "runId": runId,
                    "selectedTrialId": None,
                    "trainRowIds": [],
                    "evalRowIds": [],
                    "featureNames": [],
                    "datasetDigest": None,
                    "reasonCodes": ["INVALID_INPUT"]
                }
                run_store[runId] = resp.copy()
                run_store[runId]["_inputFingerprint"] = input_fingerprint
                return resp
            trial_ids.add(t["trialId"])

        # Deduplicate rows by [entity, UTC eventTime], keep highest version then smallest ID
        filtered_rows = [r for r in rows if r.get("split") in ("TRAIN", "EVAL")]
        for r in filtered_rows:
            # Validate required fields for rows minimally for deduplication and eligibility checks
            if (not isinstance(r.get("id"), str) or not isinstance(r.get("entity"), str) or
                not is_valid_iso8601(r.get("eventTime")) or
                not is_valid_iso8601(r.get("predictionTime")) or
                not (isinstance(r.get("version"), int) and r.get("version") >= 0) or
                not isinstance(r.get("split"), str) or
                not isinstance(r.get("features"), dict)):
                resp = {
                    "runId": runId,
                    "selectedTrialId": None,
                    "trainRowIds": [],
                    "evalRowIds": [],
                    "featureNames": [],
                    "datasetDigest": None,
                    "reasonCodes": ["INVALID_INPUT"]
                }
                run_store[runId] = resp.copy()
                run_store[runId]["_inputFingerprint"] = input_fingerprint
                return resp

        deduped_rows = deduplicate_rows(filtered_rows)

        trainRowIds = sorted([r["id"] for r in deduped_rows if r["split"] == "TRAIN"], key=utf8_sort_key)
        evalRowIds = sorted([r["id"] for r in deduped_rows if r["split"] == "EVAL"], key=utf8_sort_key)

        featureNames = feature_eligibility(deduped_rows, forbiddenFeatures)

        selected_trial, reasons = select_trial(trials, numTrialsLimit)

        datasetDigest = None
        selectedTrialId = None
        reasonCodes = []

        if reasons:
            reasonCodes.extend(reasons)
        else:
            selectedTrialId = selected_trial["trialId"]
            # Compact JSON with exact keys in order for digest
            dataset_obj = {
                "trainRowIds": trainRowIds,
                "evalRowIds": evalRowIds,
                "featureNames": featureNames
            }
            datasetDigest = sha256_hex_bytes(compact_json(dataset_obj))

        if reasonCodes:
            selectedTrialId = None
            datasetDigest = None

        resp = {
            "runId": runId,
            "selectedTrialId": selectedTrialId,
            "trainRowIds": trainRowIds,
            "evalRowIds": evalRowIds,
            "featureNames": featureNames,
            "datasetDigest": datasetDigest,
            "reasonCodes": sorted(set(reasonCodes), key=lambda x: x.encode("utf-8"))
        }
        run_store[runId] = resp.copy()
        run_store[runId]["_inputFingerprint"] = input_fingerprint
        return resp

    elif phase == "evaluate":
        # Validate inputs required for evaluation
        runId = data.get("runId")
        selectedTrialId = data.get("selectedTrialId")
        datasetDigest = data.get("datasetDigest")
        metricFloor = data.get("metricFloor")
        requiredSlices = data.get("requiredSlices")
        rows = data.get("rows")
        bytesProcessed = data.get("bytesProcessed")
        maxBytes = data.get("maxBytes")

        reasonCodes = []

        if (not isinstance(runId, str) or
            not isinstance(selectedTrialId, int) or selectedTrialId < 0 or
            not (isinstance(datasetDigest, str) and len(datasetDigest) == 64 and re.fullmatch(r"[0-9a-f]{64}", datasetDigest)) or
            not validate_float_0_1(metricFloor) or
            not isinstance(requiredSlices, dict) or len(requiredSlices) == 0 or
            not isinstance(rows, list) or 
            not isinstance(bytesProcessed, int) or bytesProcessed < 0 or
            not isinstance(maxBytes, int) or maxBytes < 0):
            reasonCodes.append("INVALID_INPUT")

        # Check floors validity
        if reasonCodes == []:
            for floor in requiredSlices.values():
                if not validate_float_0_1(floor):
                    reasonCodes.append("INVALID_INPUT")
                    break

        # Check stored run for matching lineage
        stored = run_store.get(runId)
        if not stored or \
           stored.get("selectedTrialId") != selectedTrialId or \
           stored.get("datasetDigest") != datasetDigest:
            reasonCodes.append("INVALID_LINEAGE")

        # Validate each test row
        valid_rows = True
        if reasonCodes == []:
            for r in rows:
                if not (isinstance(r.get("label"), int) and r["label"] in (0, 1) and
                        isinstance(r.get("prediction"), int) and r["prediction"] in (0, 1) and
                        isinstance(r.get("slice"), str) and len(r["slice"]) > 0):
                    valid_rows = False
                    break
            if not valid_rows:
                reasonCodes.append("INVALID_TEST_ROW")

        testMetric = None
        criticalSlicePass = False

        if valid_rows and rows and reasonCodes == []:
            # Compute aggregate accuracy
            total = len(rows)
            correct = sum(1 for r in rows if r["label"] == r["prediction"])

            agg_acc = round(correct / total, 12)
            testMetric = agg_acc

            # Compute per required slice accuracy
            slice_totals = {}
            slice_correct = {}
            for r in rows:
                s = r["slice"]
                slice_totals[s] = slice_totals.get(s, 0) + 1
                if r["label"] == r["prediction"]:
                    slice_correct[s] = slice_correct.get(s, 0) + 1

            # Check missing slices
            missing = [s for s in requiredSlices if s not in slice_totals]
            if missing:
                reasonCodes.extend(f"MISSING_SLICE:{s}" for s in missing)

            # Check slice floors
            for s, floor in requiredSlices.items():
                if s in slice_totals:
                    acc = round(slice_correct.get(s, 0) / slice_totals[s], 12)
                    if acc < floor:
                        reasonCodes.append(f"SLICE_FLOOR:{s}")

            if testMetric < metricFloor:
                reasonCodes.append("AGGREGATE_FLOOR")

            if bytesProcessed > maxBytes:
                reasonCodes.append("BYTE_LIMIT")

            criticalSlicePass = (
                all(code not in reasonCodes for code in [
                    "INVALID_INPUT", "INVALID_LINEAGE", "INVALID_TEST_ROW"
                ] + [rc for rc in reasonCodes if rc.startswith("MISSING_SLICE:") or rc.startswith("SLICE_FLOOR:")])
            )

        else:
            # Rows empty or invalid, testMetric null, skip acc checks, but check bytesProcessed limit
            if bytesProcessed > maxBytes:
                reasonCodes.append("BYTE_LIMIT")
            criticalSlicePass = False

        reasonCodes = sorted(set(reasonCodes), key=lambda x: x.encode("utf-8"))
        decision = "admit" if not reasonCodes else "reject"

        return {
            "runId": runId,
            "selectedTrialId": selectedTrialId,
            "datasetDigest": datasetDigest,
            "testMetric": testMetric,
            "criticalSlicePass": criticalSlicePass,
            "decision": decision,
            "bytesProcessed": bytesProcessed,
            "reasonCodes": reasonCodes
        }

    else:
        return JSONResponse(status_code=400, content={"error": "INVALID_INPUT"})

