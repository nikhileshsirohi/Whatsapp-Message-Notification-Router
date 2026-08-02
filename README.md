# HackerRank Orchestrate

Starter repository for the **HackerRank Orchestrate** 24-hour hackathon.

## Message Notification Router

Build an AI-powered system for WhatsApp that decides which messages deserve immediate attention, which should wait, and which should be muted.

The system must reason over multimodal messages, including text messages, image posters/screenshots, and voice notes.

WhatsApp is noisy. A user can receive family chats, society notices, school updates, co-worker messages, business account promotions, image posters, voice notes, and scams in the same message stream. Treating every message the same creates two bad outcomes: important messages get missed, and unwanted or risky messages interrupt the user.

Read [`problem_statement.md`](./problem_statement.md) for the full task spec, input/output schema, allowed values, and submission format.

---

## Repository Layout

```text
.
├── AGENTS.md                         # Rules for AI coding tools + transcript logging
├── problem_statement.md              # Full challenge statement
├── README.md                         # You are here
└── dataset/
    ├── messages.csv                  # Messages to route
    ├── output.csv                    # Blank submission template
    ├── sample_messages.csv           # Solved examples
    ├── users.csv                     # User notification behavior
    ├── groups.csv                    # Group metadata
    ├── group_members.csv             # User-group relationships
    ├── business_accounts.csv         # Business sender metadata
    ├── user_business_history.csv     # User-business history
    ├── message_history.csv           # Historical messages
    ├── message_events.csv            # User reactions to historical messages
    ├── images.csv                    # Image IDs and media file paths
    ├── voice_notes.csv               # Voice note IDs and media file paths
    ├── daily_notification_summary.csv
    └── media/
        ├── images/
        └── audio/
```

---

## What You Need to Build

For every row in `dataset/messages.csv`, produce one row in `output.csv` with:

| Column | Meaning |
|---|---|
| `message_id` | Incoming message ID |
| `action` | One of `notify`, `digest`, or `mute` |
| `message_type` | Best-fit message category |
| `reason` | Short human-readable explanation |
| `confidence` | Number from `0` to `1` |
| `evidence_message_ids` | Historical message IDs used as evidence; write `none` if there is no useful evidence |

Your system should make personalized decisions using the provided message, user, group, business, media, and historical interaction data.
For image and voice-note messages, `images.csv` and `voice_notes.csv` only provide file paths; your system should inspect the media files themselves.

---

## Solution Approach

This submission implements a modular Python router under `code/`. The pipeline is
designed to be deterministic for final routing while using OpenAI only for
optional media extraction.

High-level flow:

```text
dataset/*.csv
  -> data loading and validation
  -> lookup indexes
  -> message enrichment and personalization
  -> deterministic historical retrieval
  -> optional image / voice analysis
  -> safety checks
  -> rule-based classification
  -> deterministic routing policy
  -> confidence and reason generation
  -> dataset/output.csv
```

Main components:

| Module | Responsibility |
|---|---|
| `code/data/` | Load all CSVs, validate required files/columns, build lookup indexes. |
| `code/context/` | Build user, group, business, sender, media, and history context for each message. |
| `code/routing/` | Apply deterministic safety, classification, notify/digest/mute policy, confidence, and reasons. |
| `code/media/` | Resolve media files, call image/voice processors, and cache results. |
| `code/llm/` | OpenAI client, prompts, and structured JSON parsing for media analysis. |
| `code/output/` | Write the final `output.csv` with the exact required schema. |
| `code/evaluation/` | Local validation for schema, labels, confidence values, and evidence IDs. |

Routing philosophy:

- Safety overrides come first: clear OTP/password, phishing, scam, spam, or risky
  payment patterns are muted.
- Personalization uses user tolerance, quiet hours, group mute/engagement,
  business opt-in/opt-out, relationship strength, and historical reactions.
- Historical evidence supports decisions but does not dominate them; weak matches
  are omitted with `evidence_message_ids = none`.
- Promotions are separated from scams when the business context is trusted, but
  opted-out or repeatedly dismissed promotions are muted.
- Media analysis enriches message text when available, but API failures fall back
  gracefully to text/context-only routing.

---

## Setup

Python 3.10+ is recommended.

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Configure optional OpenAI access for image and voice understanding:

```bash
cp .env.example .env
```

Then edit `.env` and set:

```text
OPENAI_API_KEY=your_key_here
```

If no API key is configured, or if the API call fails, the router still runs and
falls back to text/context-only decisions for media messages.

---

## Running This Solution

Generate predictions:

```bash
python code/main.py
```

Validate the generated submission file:

```bash
python code/evaluation/main.py
```

By default, `code/main.py` reads from `dataset/`, writes `dataset/output.csv`,
uses cached media analysis under `code/.cache/media/`, and writes a local run log
to `code/.cache/router.log`.

Useful optional commands:

```bash
# Run with explicit paths
python code/main.py --dataset-dir dataset --output-path dataset/output.csv

# Syntax/import smoke check
python -m py_compile $(find code -type f -name '*.py' | sort)
```

---

## Requirements

Your solution must:

- be runnable from the terminal
- read the provided files from `dataset/`
- produce a valid `output.csv`
- include one prediction for every `message_id` in `dataset/messages.csv`
- not use organizer-only files or hardcoded labels

If you use API keys or secrets, read them from environment variables. Never hardcode secrets in the repo.

---

## Evaluation

Your `output.csv` will be compared against hidden ground-truth labels.

The scoring will consider:

- correctness of `action`
- correctness of `message_type`
- usefulness and consistency of `reason`
- whether `evidence_message_ids` point to relevant historical messages
- reasonable confidence calibration

Strong systems will combine retrieval, structured metadata, behavioral history, safety checks, OCR/ASR handling, and contextual reasoning.

---

## Chat Transcript Logging

This repo includes an [`AGENTS.md`](./AGENTS.md) file for AI coding tools. It asks compatible tools to append conversation summaries to:

| Platform | Path |
|---|---|
| macOS / Linux | `$HOME/hackerrank_orchestrate_august26/log.txt` |
| Windows | `%USERPROFILE%\hackerrank_orchestrate_august26\log.txt` |

Upload this log as your chat transcript at submission time. Do not paste secrets into the chat.

---

## Submission

Submit the following files as instructed by HackerRank:

1. **Code zip**: full runnable solution, prompts/configs, README, and any evaluation files.
2. **Predictions CSV**: final `output.csv` for all rows in `dataset/messages.csv`.
3. **Chat transcript**: the `log.txt` described above.

Before submitting, confirm:

- `output.csv` has one row per row in `dataset/messages.csv`.
- `output.csv` has the exact required columns in the exact required order.
- Your runnable code and setup instructions are included in `code.zip`.
- `.env`, cache folders, `__pycache__`, `.pytest_cache`, `.ruff_cache`, and
  `.DS_Store` are not included in the submitted zip.
