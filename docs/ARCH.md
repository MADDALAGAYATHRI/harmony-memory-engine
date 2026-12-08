# Architecture

How the Harmony Memory Engine is put together. The [README](../README.md) covers running it, the decisions and the results; this page covers the moving parts.

## Overview

One FastAPI process with a SQLite database. The LLM is called only in two places:

- extraction, once per conversation, after it ends;
- the rare forget request where several memories could match.

Retrieval, forgetting by keyword and "what do you remember" use no LLM.

```mermaid
flowchart LR
    client[Chat app] -->|HTTP| api[app/api]
    api --> chat[chat.py<br/>per message]
    api --> mem[memories API<br/>list / delete]
    chat --> forget[forget.py]
    chat --> retrieval[retrieval.py]
    api -->|"/end, background task"| extraction[extraction.py]
    extraction --> checks[privacy.py<br/>attribution.py]
    extraction --> llm[llm.py<br/>Gemini REST]
    forget -.->|only if ambiguous| llm
    chat --> repo[db/repository.py]
    extraction --> repo
    mem --> repo
    repo --> db[(SQLite)]
```

## Layers

| Layer | Folder | Job |
|---|---|---|
| HTTP | [app/api/](../app/api/) | Thin routes: parse, call a service, shape the response. No business rules. |
| Services | [app/services/](../app/services/) | All behaviour: extraction, retrieval, forgetting, privacy and attribution checks, the LLM client. |
| Repository | [app/db/repository.py](../app/db/repository.py) | Reads and writes rows. Flushes but never commits, so a service controls its own transaction. |
| Models and schemas | [app/models/](../app/models/), [app/schemas/](../app/schemas/) | SQLAlchemy tables and Pydantic shapes. `MemoryCreate` refuses never-stored data and health without consent, as a last line of defence. |
| Config | [app/core/config.py](../app/core/config.py) | Settings from `.env` (`HARMONY_*`, `GEMINI_API_KEY`). |

Services by file:

| File | Does |
|---|---|
| `chat.py` | Handles a user message as it arrives: a forget request, a recall request, or just stores it. Commits, so a deletion is visible at once. |
| `retrieval.py` | Picks the memories for a message. No LLM. |
| `forget.py` | Detects forget requests, finds what to delete, hides messages from extraction. |
| `extraction.py` | The post-conversation pipeline. |
| `prompts.py` | The extraction prompt: policy, existing memories, transcript. |
| `privacy.py`, `attribution.py` | The plain-Python checks the model's output must pass, including "wanting is not having". |
| `phrasing.py` | Tells whether a phrase is a request ("please remember this", "forget my job search") or just mentioned ("I never remember…", "I forget…"). |
| `topics.py` | Keywords with crude stemming, and a fixed list of topics. Shared by retrieval and forget. |
| `llm.py` | Gemini client (REST over httpx, no SDK), with fallbacks and JSON retries, and `FakeLLM` for tests. |

## Data model

Three tables. There is no users table: `user_id` is a string supplied by the caller.

| Table | Key columns | Notes |
|---|---|---|
| `conversations` | `id`, `user_id`, `started_at`, `utc_offset_minutes`, `status`, `opt_out`, `extraction_model` | `utc_offset_minutes` keeps the user's timezone, because SQLite stores only UTC and expiry means the end of the user's own day. |
| `messages` | `id`, `conversation_id`, `role`, `content`, `redacted` | Deleted once the conversation is extracted. `redacted` hides a message from extraction. |
| `memories` | `id`, `user_id`, `category`, `slot`, `content`, `topics`, `sensitive`, `consent_quote`, `source_conversation_id`, `expires_at` | `UNIQUE(user_id, slot)`: one city, one unit system and so on per user. Hard deletes only. |

All timestamps go through a `UTCDateTime` column type that rejects naive datetimes. SQLite runs in WAL mode with foreign keys on, set on every connection.

## Request flows

**Start a chat** (`POST /conversations`): creates the conversation with a random id made by the server (a caller can't choose one), and returns the always-used memories (style, units, language, format, explanation level) for the assistant's system prompt.

**Who may use a conversation.** Every `/conversations/{id}` endpoint takes `?user_id=` and answers only to the conversation's own user. Anyone else gets the same 404 as for a missing chat, so a conversation id alone gives no access. There is no login, though: the API trusts the `user_id` it is sent (see the README's warning).

**A user message** (`POST /conversations/{id}/messages`):

```mermaid
flowchart TD
    m[User message stored] --> f{Forget request?}
    f -->|yes| fg[Delete matching memories now<br/>hide matching unextracted messages<br/>reply: OK, I've forgotten that.]
    f -->|no| r{Recall request?}
    r -->|yes| rc[List memories from the database]
    r -->|no| rt[Retrieve relevant memories<br/>returned as memories_used]
    fg --> c[Commit]
    rc --> c
    rt --> c
```

Retrieval runs after any forget in the same request, so a memory deleted by that message is never used for the reply. Assistant messages are just stored.

**End a chat** (`POST /conversations/{id}/end`): marks the conversation ended, returns 202, and runs extraction as a FastAPI background task with its own database session.

**Retry** (`POST /conversations/{id}/retry`): runs extraction again for a conversation that is `ended` and not processed, which means its first run failed or was interrupted. Any other status gets 409. The claim in extraction still makes sure only one run goes ahead.

**See and delete** (`GET`/`DELETE /users/{uid}/memories[/{mid}]`): every query is filtered by the user in the path. Another user's memory id gives the same 404 as a missing one.

**Startup.** The app creates any missing tables, then puts conversations left in `processing` (the server stopped mid-extraction) back to `ended`. A relative SQLite path in the settings is resolved from the project folder, so the same `harmony.db` is used wherever the server is started.

## Extraction pipeline

```mermaid
sequenceDiagram
    participant BG as Background task
    participant DB as SQLite
    participant LLM as Gemini
    BG->>DB: claim (UPDATE status=processing WHERE status in open/ended)
    BG->>DB: read messages (redacted ones left out)
    alt user opted out ("don't save anything")
        BG->>DB: status=skipped, delete messages
    else
        BG->>LLM: policy + existing memories + transcript
        LLM-->>BG: JSON operations (add / update / delete)
        BG->>DB: read messages again (a forget may have come in)
        BG->>BG: check each operation: attribution, privacy, slots, duplicates
        BG->>DB: one transaction: apply, status=processed, delete messages
    end
```

1. **Claim.** An atomic `UPDATE … WHERE status IN (open, ended)`, committed straight away, so two runs can't process the same conversation.
2. **Opt-out.** A regex on the user's messages. If it matches, the conversation is skipped with no LLM call.
3. **One LLM call.** JSON mode, temperature 0. The prompt includes the conversation date, so "12 Dec" or "next week" become real dates.
4. **Read the messages again.** A forget sent from another chat while the model was working hides messages, and evidence quoting them no longer counts.
5. **Check every operation separately.** One bad operation doesn't sink the others.
   - *Attribution:* the subject must be the user. The evidence must be the user's own words from a visible message. Sentences stitched together are accepted only if each is verbatim and at least 3 words. Account sharing blocks everything.
   - *Wanting is not having:* when the quote only says the user wants, seeks or is considering something, a memory worded as a present fact ("Works as", "Lives in", "Owns") is held back. A memory worded as a wish can't take the `location` slot.
   - *Privacy:* the sensitivity is the strictest of the model's label, the category and a keyword check. Money, religion and children are never stored. Health needs a consent quote that is an actual request, judged where the user wrote it.
   - *Updates:* an `update` needs a known id. An `update` without an id is treated as an add. An `add` for a filled slot becomes an update. Exact duplicates are dropped.
   - *Expiry:* `expires_on` becomes the end of that day in the user's timezone. A date already in the past is dropped.
6. **Apply** in one transaction, record which model answered, delete the transcript. On an exception the whole run rolls back and the conversation goes back to `ended`.

Each rule is enforced in three places:
- the prompt asks the model to follow it;
- `privacy.py` and `attribution.py` enforce it, whatever the model says;
- `MemoryCreate` refuses anything that slips past them.

## Conversation states

```mermaid
stateDiagram-v2
    [*] --> open: POST /conversations
    open --> ended: POST /end
    ended --> processing: claimed by extraction
    processing --> processed: applied, transcript deleted
    processing --> skipped: user opted out, transcript deleted
    processing --> ended: LLM failed or error (transcript kept)
    processing --> ended: server restarted mid-run (transcript kept)
```

A conversation that falls back to `ended` keeps its transcript. `POST /conversations/{id}/retry` runs extraction on it again; nothing calls that automatically (see the README's known gaps). While a conversation is `open`, `ended` or `processing`, its user messages count as unextracted, so a forget in any of the user's chats can hide them.

## Retrieval

`retrieve(session, user_id, message, now)` runs one query for the user's memories that haven't expired, then scores them in Python:

- **Always-used categories** come first, every time.
- **Everything else** scores 2 per shared topic plus 1 per shared keyword. A memory scoring 0 isn't used.
- **Health memories** score only when the message is about food, fitness or health.
- At most 8 memories are returned.

This takes under 3 ms at p95 in the replay, against a 300 ms budget.

## Forgetting

`detect_forget` returns `specific`, `bare` or `everything`, or nothing. It counts only phrases said as a request (`phrasing.py`). A specific request must also be about the user.

| Kind | Memories deleted | Messages hidden from extraction |
|---|---|---|
| specific ("forget my job search") | Keyword match, else topic match. If several match, the forget LLM picks the closest (5 s timeout; if it fails or picks none, all candidates) | The forget message, plus matching unextracted messages in all of the user's chats |
| bare ("forget that") | None | The forget message and the user's message just before it |
| everything | All of the user's memories | All of the user's unextracted messages |

Deletes are hard deletes, committed before the reply is sent. There is no cache, so the next request anywhere reads the new state.

## Time

Nothing reads the clock except the app's clock (`app.state.clock`), which tests replace. The API reads it for each request, and the background extraction reads it when it starts.
- Services take `now` as a parameter.
- Extraction keeps two times apart:
  - **The conversation's own date**, its start in the user's timezone. Dates said in the chat ("on 12 Dec") and expiry are read against it.
  - **`now`, when the run writes its changes.** It becomes the memories' `created_at` and `updated_at`. On the live server it is the real time; replay passes each conversation's `started_at`.
- `ended_at` is the time `/end` was called. Extraction keeps it, and only fills it in when there is none (replay).

The same input therefore gives the same memories and expiry dates on any day, while the live server records when things actually happened.

## LLM client

`GeminiClient` makes one REST call per attempt.
- **Overload** (HTTP 503 or 429, or a timeout): retry once after 2 s, then try the next model in the list.
- **Broken JSON:** retry once, pinned to the model that answered, so a bad answer can't be blamed on a fallback.
- **Any other error** stops at once. Error messages never include the request, which carries the API key.
- **Thinking** is off, or at the lowest level a model accepts.

There are two client instances:

| Client | Used for | Models | Attempts | Timeout |
|---|---|---|---|---|
| Extraction | After the chat ends, in the background | Full list (`gemini-3.5-flash-lite` → `gemma-4-31b-it` → `gemini-2.5-flash`) | 2 per model | 90 s |
| Forget | While the user waits | Main model only | 1 | 5 s |

## Testing

- **Unit and API tests** run offline with `FakeLLM`. It returns scripted output, often deliberately wrong (a child labelled "none", health without consent), to show the code checks don't rely on the model. Many tests replay real dataset conversations through the services ([tests/dataset.py](../tests/dataset.py)).
- **`scripts/replay.py`** plays all 30 conversations in order through the real services and the real model, printing every change.
- **`scripts/eval.py`** checks the replay against [data/eval_expectations.json](../data/eval_expectations.json) and reports retrieval timings and token counts.

## What would change for production

Not built; listed so the gaps are clear.

| Area | What it would take |
|---|---|
| Database | Postgres instead of SQLite. The repository layer is the only code that touches SQL. |
| Background work | A job queue with retries in place of `BackgroundTasks`. That also re-runs conversations left in `ended` without anyone calling `/retry`, and makes the startup reset safe with several server processes. |
| Auth | Real accounts in front of `user_id`. |
| Retrieval | Embeddings next to the keyword score, if keyword misses turn out to matter. |
| Schema changes | Migrations; today tables are made with `create_all`. |
| LLM | Gemini's paid tier, so conversations aren't used for training, plus Legal's review. |
