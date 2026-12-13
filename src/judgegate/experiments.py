"""Stable names for the Week 2 reference runs and later Prompt revisions."""

import hashlib

DEV_ARMS = ("v1_direct", "v3_crop_only", "v4_crop_metric")
V1_RUN = "20261213T075107Z_e38b51f8b14d_v1_direct"
V3_RUN = "20261213T075150Z_8a8b655e47ce_v3_crop_only"
V4_RUN = "20261213T075323Z_3a15fd0d1a88_v4_crop_metric"
STRICT_RUN = "20261213T094431Z_27cfd6b2a4af_v3_crop_only"
BASE_PROMPT_VERSION = "identity_v1"

REFERENCE_RUNS = {
    V1_RUN: (BASE_PROMPT_VERSION, "V1"),
    V3_RUN: (BASE_PROMPT_VERSION, "V3 · 当前主基线"),
    V4_RUN: (BASE_PROMPT_VERSION, "V4"),
    STRICT_RUN: ("identity_v2_specific_subject", "严格身份负结果实验"),
}


def prompt_revision(prompt):
    return "sha256:" + hashlib.sha256(prompt.encode()).hexdigest()


def prompt_version(run_id, snapshot):
    if run_id in REFERENCE_RUNS:
        return REFERENCE_RUNS[run_id][0]
    return snapshot.get("prompt_version") or prompt_revision(snapshot["prompt"])


def run_description(run_id, snapshot):
    name = REFERENCE_RUNS.get(run_id, (None, snapshot["arm"]))[1]
    return f"{name} · {snapshot['model']} · {prompt_version(run_id, snapshot)}"
