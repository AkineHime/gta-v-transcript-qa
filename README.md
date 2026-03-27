# ACTIVE IMPLEMENTATION BRIEF: GTA V QA QUALITY FIX

Use this file as the current task brief for coding work on this repository.
Use `CLAUDE.md` for stable repo architecture and workflow guidance.

## Objective

Fix the QA quality problems in the GTA V transcript QA project.

The current system runs, but answers are often semantically weak, noisy, overlong, or wrong. The biggest failures are:

1. It gives vague summary-style answers instead of the actual direct answer.
2. It sometimes outputs malformed schema blocks with duplicated `Answer:` / `Confidence:` sections.
3. It does not identify repeated references properly.
4. It misses the real topic of the video even when the opening transcript says it clearly.
5. It can over-trust weak model output instead of extracting the answer directly from transcript evidence.

The target behavior is:
- direct, grounded, short answers
- transcript-first extraction
- clean output schema
- strong handling of GTA V gaming content
- strong handling of repeated media/culture references

## Current Failure Examples

Observed bad behavior:

- Question: `what is the video about?`
  - Expected idea: they are building the best muscle car in GTA / doing races with muscle cars.
  - Actual behavior: weak generic answer or irrelevant answer.

- Question: `what references were made in the video?`
  - Expected idea: Fast and Furious / Vin Diesel / similar references.
  - Actual behavior: loose or incomplete answer.

- Question: `what is the most common reference made`
  - Expected idea: identify the dominant recurring reference family, not just quote a random evidence block.
  - Actual behavior: noisy evidence dump, weak reasoning, no frequency-based answer.

## Required Direction

Do not do a superficial prompt tweak only.
Audit the full answer path and improve the system at the level of:

1. transcript evidence selection
2. rule-based extraction
3. answer schema enforcement
4. LLM fallback behavior
5. repeated-reference detection
6. opening-topic / challenge extraction

## Files To Inspect First

- `CLAUDE.md`
- `src/main.py`
- `src/rag_transcript_qa/qa_engine.py`
- `src/rag_transcript_qa/llm_response.py`
- `src/rag_transcript_qa/lexicon.py`
- `src/rag_transcript_qa/data/gaming_lexicon.json`
- `src/rag_transcript_qa/data/gta_protected_terms.json`
- `artifacts/transcript.json`
- `artifacts/chunks.json`

## Mandatory Improvements

### 1. Fix "What Is The Video About?" Questions

The system must strongly prioritize the beginning of the transcript for:
- `what is the video about`
- `what are they doing`
- `what is the main challenge`
- `what is the objective`
- `what happens in this video`

Desired behavior:
- detect explicit opener/challenge lines such as:
  - `today we're going to...`
  - `we're going to see who can...`
  - `welcome to another episode...`
- return the actual challenge in short form

Preferred answer style:
- `They are competing to build the best muscle car in GTA V and test it across multiple races.`

Do not return vague generic summaries if the challenge is explicitly stated in the opening transcript.

### 2. Add Proper Reference Detection

The system must improve handling for:
- `what references were made`
- `what is the most common reference made`
- `what movie references were made`
- `what character references were made`
- `what media references were made`

This should not rely only on one loose keyword.

Implement a reference-analysis layer that:
- scans transcript-wide evidence for known reference families
- groups equivalent references together
- counts repeated mentions
- returns the dominant reference family when the user asks for "most common"

Minimum reference families to support well:
- Fast and Furious
- Vin Diesel
- Paul Walker
- Need for Speed
- Transformers

Important:
- If `Vin Diesel`, `Dom`, `Fast and Furious`, `family`, or closely related lines appear repeatedly, treat them as related evidence for one reference family where appropriate.
- Do not hallucinate references that are not in transcript evidence.

### 3. Enforce Clean Answer Schema

Current behavior sometimes produces broken outputs like:
- one `Answer:` block from model text
- followed by another `Answer:` block
- duplicated confidence lines
- explanatory text outside schema

This must be fixed.

All final answers should end in one of these shapes only:

Supported answer:

`Evidence: ...`
`Answer: ...`
`Confidence: NN%`

Failure answer:

`We have checked within the transcript and could not find any reference to [topic].`

No duplicate schema blocks.
No extra `Explanation:` section.
No raw evidence-window dump in final output.

### 4. Improve LLM Fallback Guardrails

The model should not be trusted blindly if:
- it returns malformed schema
- it echoes timestamp ranges without actually answering
- it produces vague generic summaries
- it gives broad filler text not anchored to transcript content

Improve fallback behavior so that:
- if rule-based extraction can answer cleanly, prefer it
- if the model output is malformed, normalize or reject it
- if the model answer is low-value or non-responsive, return failure instead of weak filler

### 5. Improve Evidence Selection For Topic And Reference Questions

Topic questions and reference questions need different evidence strategies.

Implement specialized handling:

- Topic/objective questions:
  - prioritize opening transcript segments
  - include intro/challenge lines

- Winner/final-result questions:
  - prioritize ending transcript segments

- Reference questions:
  - use transcript-wide counting and aggregation
  - not just top semantic windows

### 6. Strengthen GTA/Gaming Semantics

Preserve the current GTA-aware lexicon work and extend usage where it helps QA.

The system should better understand gaming-video phrasing like:
- build the best muscle car
- drag race
- off-road race
- stun race / stunt race
- winner of them all
- family / Vin Diesel joke chains

Be careful with ASR noise:
- normalize obvious variants cautiously
- do not over-correct into unrelated entities

## Explicit Code Expectations

### In `qa_engine.py`

Audit and improve:
- question intent detection
- evidence-window selection strategy
- transcript-wide aggregation paths
- output-schema normalization
- failure handling

Add specialized paths for at least:
- video topic / objective questions
- reference questions
- most-common reference questions

### In `llm_response.py`

Audit and improve:
- rule-based extraction coverage
- bad-output rejection / normalization
- weak-answer fallback behavior

If there are legacy helpers that conflict with the new answer contract, clean them up.

### In Data / Lexicon Files

If needed, expand reference markers and GTA-aware terms in:
- `src/rag_transcript_qa/data/gaming_lexicon.json`
- `src/rag_transcript_qa/data/gta_protected_terms.json`
- any other answer-rule JSON already used in the repo

## Validation Requirements

After making changes, verify at minimum these questions on the current artifacts:

1. `what is the video about?`
2. `what are they doing in the video?`
3. `what references were made in the video?`
4. `what is the most common reference made`
5. `who won the whole video?`
6. `what cars were used?`

Expected behavior guidelines:

1. `what is the video about?`
- answer should clearly mention building the best muscle car / GTA / racing challenge

2. `what references were made in the video?`
- should identify Fast and Furious / Vin Diesel style references if supported by transcript evidence

3. `what is the most common reference made`
- should return the dominant repeated reference family, not a random quote block

4. `who won the whole video?`
- should remain correct

5. `what cars were used?`
- should remain correct

## Constraints

- Keep the project CLI-only
- Do not reintroduce GUI flow
- Do not reintroduce speaker indexing / speaker labeling
- Do not break Watson integration
- Do not change the overall build -> ask workflow
- Do not add unnecessary complexity
- Prefer direct transcript-grounded extraction over model-only reasoning

## Deliverables

After implementation, provide:

1. files changed
2. summary of the QA fixes
3. what failure modes were addressed
4. which test questions were verified

Do not stop at analysis. Make the code changes directly.
