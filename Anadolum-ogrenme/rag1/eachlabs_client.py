#!/usr/bin/env python3
"""
EachLabs API client -- wraps both each::api (prediction) and each::sense (chat).

each::sense is OpenAI-compatible: use the standard OpenAI SDK with
  base_url = https://eachsense-agent.core.eachlabs.run/v1
  model   = "eachsense/beta"

each::api is for media models (image/video/audio): async create → poll.
"""

import time
import requests

# ── each::sense (OpenAI-compatible chat) ─────────────────────────────────────
SENSE_BASE_URL = "https://eachsense-agent.core.eachlabs.run/v1"
SENSE_MODEL = "eachsense/beta"

# ── each::api (async prediction for media models) ───────────────────────────
EACHAPI_BASE = "https://api.eachlabs.ai/v1"
POLL_INTERVAL = 2
MAX_POLL_TIME = 120
TERMINAL_STATUSES = {"success", "failed", "cancelled"}


class EachLabsPredictionClient:
    """Async prediction client for each::api media models."""

    def __init__(self, api_key: str, model: str, version: str = "1.0.0"):
        self.api_key = api_key
        self.model = model
        self.version = version
        self.headers = {
            "Content-Type": "application/json",
            "X-API-Key": self.api_key,
        }

    def create_prediction(self, input_payload: dict) -> str:
        body = {
            "model": self.model,
            "version": self.version,
            "input": input_payload,
        }
        resp = requests.post(
            f"{EACHAPI_BASE}/prediction",
            headers=self.headers,
            json=body,
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        prediction_id = data.get("predictionID") or data.get("id", "")
        if not prediction_id:
            raise RuntimeError(f"No predictionID in response: {data}")
        return prediction_id

    def get_prediction(self, prediction_id: str) -> dict:
        resp = requests.get(
            f"{EACHAPI_BASE}/prediction/{prediction_id}",
            headers={"X-API-Key": self.api_key},
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()

    def wait_for_result(self, prediction_id: str) -> dict:
        elapsed = 0.0
        while elapsed < MAX_POLL_TIME:
            data = self.get_prediction(prediction_id)
            if data.get("status") in TERMINAL_STATUSES:
                return data
            time.sleep(POLL_INTERVAL)
            elapsed += POLL_INTERVAL
        raise TimeoutError(
            f"Prediction {prediction_id} did not complete within {MAX_POLL_TIME}s"
        )
