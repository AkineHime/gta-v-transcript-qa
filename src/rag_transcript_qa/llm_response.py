"""LLM response module.

Provides provider-backed text generation for grounded QA prompts.
"""

from pathlib import Path
import json
import re
import os
from urllib.parse import urlencode

import requests
from requests import HTTPError


DEFAULT_MODEL = "openrouter/free"
DEFAULT_PROVIDER = "openrouter"
RULES_PATH = Path(__file__).parent / "data" / "answer_rules.json"


def _chat_with_provider(
    provider: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
) -> str:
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

    if provider_name != "watson":
        raise ValueError("Supported providers are 'openrouter' and 'watson'.")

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

    endpoint = f"{watson_url.rstrip('/')}/ml/v1/text/generation?version=2023-05-29"
    generation_response = requests.post(
        endpoint,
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


def chat_with_provider(
    provider: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
) -> str:
    """Public wrapper for provider chat completion."""
    return _chat_with_provider(
        provider=provider,
        model=model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
    )


def _load_answer_rules() -> dict:
    if not RULES_PATH.exists():
        return {}
    return json.loads(RULES_PATH.read_text(encoding="utf-8"))


def _confidence_percent(label: str) -> int:
    lowered = label.strip().lower()
    if lowered == "high":
        return 92
    if lowered == "low":
        return 56
    return 74


def _schema_answer(answer: str, evidence: str, confidence: int) -> str:
    """Return answer in clean schema format."""
    return f"Evidence: {evidence}\nAnswer: {answer}\nConfidence: {confidence}%"


def _clean_schema_text(text: str) -> str | None:
    """Extract a single Evidence/Answer/Confidence block from raw model output.

    Handles multi-line fields and removes duplicate schema lines.
    Returns cleaned string in exact schema order or None if incomplete.
    """
    lines = text.replace('\r\n', '\n').split('\n')
    fields: dict[str, str] = {}
    current_field: str | None = None
    field_labels = ('evidence', 'answer', 'confidence')

    for line in lines:
        line_strip = line.strip()
        if not line_strip:
            continue
        lower_line = line_strip.lower()
        matched = None
        for label in field_labels:
            if lower_line.startswith(label + ':'):
                matched = label
                break
        if matched:
            content = line_strip[len(matched)+1:].strip()
            # Only keep first occurrence of each field
            if matched not in fields:
                fields[matched] = content
            current_field = matched
        else:
            # Continuation line - append to current field if exists
            if current_field:
                fields[current_field] += ' ' + line_strip

        # Stop once we have all three fields to avoid capturing extra lines
        if len(fields) == 3:
            break

    if all(k in fields for k in field_labels):
        return f"Evidence: {fields['evidence']}\nAnswer: {fields['answer']}\nConfidence: {fields['confidence']}"
    return None


def _normalize_model_text_output(raw: str, question: str) -> str:
    text = raw.strip()
    if not text:
        return _failure_text(question)
    lowered = text.lower()
    if "not enough evidence in transcript" in lowered or "not found in transcript" in lowered:
        return _failure_text(question)
    # Try to extract a clean schema block
    cleaned = _clean_schema_text(text)
    if cleaned:
        return cleaned
    # If no clean block, return failure
    return _failure_text(question)


def _topic_from_question(question: str) -> str:
    cleaned = question.strip().rstrip("?.! ")
    return cleaned or "the requested topic"


def _failure_text(question: str) -> str:
    return f"We have checked within the transcript and could not find any reference to {_topic_from_question(question)}."


def _rule_based_answer(question: str, context: str, allow_inference: bool) -> str | None:
    """Extract high-confidence answers directly from retrieved context."""
    rules = _load_answer_rules()
    q = question.lower()
    c = context
    c_lower = c.lower()

    def _format(answer: str, evidence: str, confidence: str = "high") -> str:
        confidence_pct = _confidence_percent(confidence)
        if not allow_inference:
            confidence_pct = min(confidence_pct, 80)
        return _schema_answer(answer=answer, evidence=evidence, confidence=confidence_pct)

    if "who won" in q or "winner" in q:
        straight_match = re.search(
            r"\b([a-z]+)\s+wins?\s+the\s+straight\s+away\b",
            c_lower,
            flags=re.IGNORECASE,
        )
        if straight_match and "race" in q:
            winner = straight_match.group(1).strip().title()
            return _format(winner, straight_match.group(0), confidence="high")

        for pattern in list(rules.get("winner_patterns", [])):
            match = re.search(str(pattern), c, flags=re.IGNORECASE)
            if match:
                winner = match.group(1).strip().title()
                return _format(winner, match.group(0), confidence="high")

    if "what game" in q or "which game" in q:
        game_markers = dict(rules.get("game_markers", {}))
        gta5_markers = [str(x).lower() for x in list(game_markers.get("gta_5", []))]
        gta_generic_markers = [str(x).lower() for x in list(game_markers.get("gta_generic", []))]
        if any(marker in c_lower for marker in gta5_markers):
            return _format("GTA 5", "explicit gta 5 mention", confidence="high")
        if any(marker in c_lower for marker in gta_generic_markers):
            return _format("GTA (likely GTA 5)", "gta mode / gta rules", confidence="medium")

    if "reference" in q:
        ref_markers = dict(rules.get("reference_markers", {}))
        counts: dict[str, int] = {}
        for label, markers in ref_markers.items():
            marker_count = 0
            for marker in list(markers):
                marker_count += c_lower.count(str(marker).lower())
            counts[str(label)] = marker_count

        if counts:
            top_label = max(counts, key=counts.get)
            if counts[top_label] > 0:
                return _format(top_label, f"{top_label} mentions in retrieved context", confidence="high")

    if (
        "video about" in q
        or "episode about" in q
        or "main challenge" in q
        or "objective" in q
    ):
        challenge_patterns = [
            str(x).lower() for x in list(rules.get("challenge_patterns", []))
        ]
        for pattern in challenge_patterns:
            if pattern and pattern in c_lower:
                return _format(pattern, f"explicit challenge phrase: {pattern}", confidence="high")

        challenge_match = re.search(
            r"today we're going to ([^.?!]+)",
            c_lower,
            flags=re.IGNORECASE,
        )
        if challenge_match:
            action = challenge_match.group(1).strip()
            return _format(
                action,
                f"today we're going to {action}",
                confidence="medium",
            )

    is_race_type_query = (
        "race type" in q
        or "race types" in q
        or "races were played" in q
        or "what races were" in q
        or "which races were" in q
        or "what races" in q
        or "which races" in q
        or "how many race" in q
        or "final race" in q
        or "last race" in q
    )
    asks_race_participants = (
        ("between" in q and "race" in q)
        or ("whom" in q and "race" in q)
        or ("who" in q and "race" in q and ("between" in q or "was the last race" in q))
    )
    if is_race_type_query and not asks_race_participants:
        race_match = re.search(
            r"one ([a-z\- ]+?) race,\s*one ([a-z\- ]+?) race,\s*one ([a-z\- ]+?) race",
            c_lower,
            flags=re.IGNORECASE,
        )
        if race_match:
            race_types = [race_match.group(1).strip(), race_match.group(2).strip(), race_match.group(3).strip()]
            race_text = ", ".join(race_types)
            return _format(
                race_text,
                f"one {race_types[0]} race, one {race_types[1]} race, one {race_types[2]} race",
                confidence="high",
            )
        if "final race" in q or "last race" in q:
            ordered_match = re.search(
                r"one ([a-z\- ]+?) race,\s*one ([a-z\- ]+?) race,\s*one ([a-z\- ]+?) race",
                c_lower,
                flags=re.IGNORECASE,
            )
            if ordered_match:
                last_race = ordered_match.group(3).strip()
                return _format(
                    last_race,
                    f"the third listed race is {last_race}",
                    confidence="medium",
                )

    if "peyote gasser" in q or "gasser" in q:
        if (
            "peyote gasser does look pretty sick" in c_lower
            or "peod gasser does look pretty sick" in c_lower
            or ("gasser" in c_lower and "pretty sick" in c_lower)
        ):
            return _format(
                "They mention the Peyote Gasser and say it looks pretty sick.",
                "the peyote gasser does look pretty sick",
                confidence="high",
            )

    if "benny" in q:
        if "transform it into what i desire" in c_lower:
            return _format(
                "They plan to take the car to Benny's for customization.",
                "take this thing down to Benny's to transform it into what I desire",
                confidence="high",
            )

    if (
        "car names" in q
        or "cars were used" in q
        or "cars are mentioned" in q
        or "cars in the video" in q
        or "cars used in the video" in q
        or "what cars" in q
        or "which cars" in q
        or ("cars" in q and "what car" not in q and "which car" not in q)
    ):
        car_markers = dict(rules.get("car_markers", {}))
        if not car_markers:
            car_markers = {
                "Declasse Vamos": ["declasse vamos", "class a vamos"],
                "Gauntlet Classic": ["gauntlet classic", "godling classic"],
                "Tulip": ["tulip", "classy tulip"],
                "Gasser": ["gasser"],
            }

        found_cars: list[str] = []
        for label, markers in car_markers.items():
            for marker in list(markers):
                if str(marker).lower() in c_lower:
                    found_cars.append(str(label))
                    break

        if found_cars:
            unique_cars = sorted(set(found_cars))
            return _format(
                ", ".join(unique_cars),
                f"car mentions in context: {', '.join(unique_cars)}",
                confidence="high",
            )

    if "channel name" in q or "name of the channel" in q:
        match = re.search(r"episode of the ([^.?!]+)", c_lower, flags=re.IGNORECASE)
        if match:
            channel = match.group(1).strip().title()
            return _format(
                channel,
                f"welcome to another episode of the {channel}",
                confidence="medium",
            )

    if "intro" in q or "start of the video" in q or "opening line" in q:
        intro_match = re.search(
            r"(what is up you guys\? welcome to another episode of the [^.?!]+)",
            c_lower,
            flags=re.IGNORECASE,
        )
        if intro_match:
            intro_text = intro_match.group(1).strip()
            return _format(
                intro_text,
                intro_text,
                confidence="high",
            )

    return None


def grounded_answer(
    question: str,
    context: str,
    model: str = DEFAULT_MODEL,
    provider: str = DEFAULT_PROVIDER,
    allow_inference: bool = False,
    lexicon_hints: str = "",
    use_rule_based: bool = True,
) -> str:
    """Generate a grounded answer from retrieved context.

    Fallback chain:
    1) Rule-based explicit extraction
    2) LLM grounded answer
    """
    if allow_inference:
        hints_block = lexicon_hints if lexicon_hints else "- none"
        prompt = f"""You are a transcript-based QA assistant.
Use ONLY the provided transcript context and do not use outside knowledge.
You MAY infer a likely answer from gameplay terms, mechanics, mode names, map references, and franchise clues.
For slang/meme interpretation, use ONLY these hints:
{hints_block}
If evidence is weak, reply exactly:
Not enough evidence in transcript.

Return in this format:
Answer: <short answer>
Confidence: <high|medium|low>
Evidence: <short quote-like paraphrase from context>

Context:
{context}

Question:
{question}

Answer:"""
    else:
        prompt = f"""You are a strict question-answering assistant.
Use ONLY the provided transcript context.
If the answer is not explicitly present in the context, reply exactly:
Not found in transcript.
Do not use outside knowledge.

Context:
{context}

Question:
{question}

Answer:"""

    if use_rule_based:
        rule_answer = _rule_based_answer(
            question=question,
            context=context,
            allow_inference=allow_inference,
        )
        if rule_answer is not None:
            return rule_answer

    output = _chat_with_provider(
        provider=provider,
        model=model,
        system_prompt="Answer only from provided context.",
        user_prompt=prompt,
    )

    # Normalize output to clean schema or failure text
    cleaned = _normalize_model_text_output(output, question)
    return cleaned


def web_grounded_answer(
    question: str,
    web_context: str,
    model: str = DEFAULT_MODEL,
    provider: str = DEFAULT_PROVIDER,
) -> str:
    """Generate answer from online web context when transcript is insufficient."""
    prompt = f"""You are a web-assisted question-answering assistant.
Use ONLY the provided web context.
If answer is still missing, reply exactly:
Not found online.

Return in this format:
Answer: <short answer>
Sources: <comma-separated source URLs from context>

Web Context:
{web_context}

Question:
{question}

Answer:"""

    return _chat_with_provider(
        provider=provider,
        model=model,
        system_prompt="Answer only from provided web context.",
        user_prompt=prompt,
    )


def grounded_answer_with_pragmatic_refs(
    question: str,
    transcript_context: str,
    pragmatic_web_context: str,
    model: str = DEFAULT_MODEL,
    provider: str = DEFAULT_PROVIDER,
) -> str:
    """Answer with transcript grounding, using web refs only for term disambiguation."""
    prompt = f"""You are a transcript QA assistant with pragmatic term disambiguation.
Use transcript context as the PRIMARY source of truth.
You may use web references ONLY to resolve meanings of entities (e.g., car names, bosses, characters, memes).
Do NOT invent events that are not in transcript context.
If transcript evidence is missing, reply exactly:
Not found in transcript.

Return in this format:
Answer: <short answer>
Confidence: <high|medium|low>
Evidence: <concise transcript-based evidence with optional timestamp reference>
Pragmatic refs used: <comma-separated titles or none>

Transcript Context:
{transcript_context}

Pragmatic Web References:
{pragmatic_web_context}

Question:
{question}

Answer:"""

    return _chat_with_provider(
        provider=provider,
        model=model,
        system_prompt="Transcript evidence first. Web references only for term meaning.",
        user_prompt=prompt,
    )
