"""LLM provider integration."""

from __future__ import annotations

import os
from urllib.parse import urlencode

import requests
from requests import HTTPError


DEFAULT_MODEL = "openrouter/free"
DEFAULT_PROVIDER = "openrouter"


def chat_with_provider(
    provider: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
) -> str:
    """Send a chat-style prompt to the configured provider."""
    provider_name = provider.strip().lower()

    if provider_name == "openrouter":
        openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
        if not openrouter_api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set.")

        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {openrouter_api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://local.transcript-qa",
                "X-Title": "Transcript QA",
            },
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.1,
            },
            timeout=180,
        )
        try:
            response.raise_for_status()
        except HTTPError as exc:
            body = response.text.strip()
            if len(body) > 300:
                body = body[:300] + "..."
            raise RuntimeError(f"OpenRouter API error ({response.status_code}): {body}") from exc

        payload = response.json()
        choices = payload.get("choices", [])
        if not choices:
            return ""
        message = choices[0].get("message", {})
        return str(message.get("content", "")).strip()

    if provider_name == "watson":
        watson_api_key = os.getenv("IBM_WATSON_API_KEY")
        watson_url = os.getenv("IBM_WATSON_URL")
        watson_project_id = os.getenv("IBM_WATSON_PROJECT_ID")
        if not watson_api_key:
            raise RuntimeError("IBM_WATSON_API_KEY is not set.")
        if not watson_url:
            raise RuntimeError("IBM_WATSON_URL is not set.")
        if not watson_project_id:
            raise RuntimeError("IBM_WATSON_PROJECT_ID is not set.")

        iam_response = requests.post(
            "https://iam.cloud.ibm.com/identity/token",
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
            },
            data=urlencode(
                {
                    "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
                    "apikey": watson_api_key,
                }
            ),
            timeout=60,
        )
        try:
            iam_response.raise_for_status()
        except HTTPError as exc:
            body = iam_response.text.strip()
            if len(body) > 300:
                body = body[:300] + "..."
            raise RuntimeError(f"IBM IAM token error ({iam_response.status_code}): {body}") from exc

        access_token = str(iam_response.json().get("access_token", "")).strip()
        if not access_token:
            raise RuntimeError("IBM IAM token response did not include access_token.")

        generation_response = requests.post(
            f"{watson_url.rstrip('/')}/ml/v1/text/generation?version=2023-05-29",
            headers={
                "Authorization": f"Bearer {access_token}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            json={
                "model_id": model,
                "project_id": watson_project_id,
                "input": f"{system_prompt}\n\n{user_prompt}",
                "parameters": {
                    "decoding_method": "greedy",
                    "max_new_tokens": 700,
                    "min_new_tokens": 1,
                    "repetition_penalty": 1.05,
                },
            },
            timeout=180,
        )
        try:
            generation_response.raise_for_status()
        except HTTPError as exc:
            body = generation_response.text.strip()
            if len(body) > 300:
                body = body[:300] + "..."
            raise RuntimeError(f"IBM Watson generation error ({generation_response.status_code}): {body}") from exc

        payload = generation_response.json()
        results = payload.get("results", [])
        if not results:
            return ""
        return str(results[0].get("generated_text", "")).strip()

    raise ValueError("Supported providers are 'openrouter' and 'watson'.")
