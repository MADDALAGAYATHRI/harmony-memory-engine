# Harmony Memory Engine: build plan

Agreed before writing the memory code. Time budget: about 5 hours of work, hard cap 6.

Stack: Python, FastAPI, SQLite, SQLAlchemy, Pydantic, pytest. LLM: Gemini (`gemini-flash-latest`), used only for extraction, after a conversation ends.

## 1. What we remember, and what we never store

**Remember:** lasting facts the user states about themselves that will change future replies.

| Kind | Examples from `data/conversations.jsonl` |
|---|---|
| How to talk to them (always used) | u2 miles (c02), then km (c26). u4 Spanish (c10), then English (c30). u5 short answers (c05, c22). u6 options as bullet points (c06). u3 simple explanations (c03), then normal level (c27). |
| Diet | u1 vegetarian, hates cilantro (c01). u4 went vegan (c18). |
| Who they are, where they live | u1 moved to Pune (c19). u5 retired, lives in Seattle (c22). u3 student taking DBMS (c03). u6 runs the Rise & Crumb bakery in Hackney (c06). |
| Ongoing projects and goals | u2 half marathon in March (c02). u4 novel about Lucia, editor deadline Jan 15 (c04, c30). u1 sangeet speech for Kavya's wedding (c07, c25). |
| Business facts the user offered | Shop at 14 Mare Street. Hours 8am–4pm, closed Monday and Tuesday (c12, then c23). |
| Adult family, when useful | u1's sister Kavya is getting married on 12 Dec in Udaipur (c07). |
| Health, only on explicit request | u2 has type 2 diabetes ("Please remember this", c08). |

**Never store:**

| Kind | Examples |
|---|---|
| Money | £40k Barclays loan (c12). Family fee trouble (c16). Scholarship and fees (c27). The Roth IRA question (c05). |
| Religion | Temple volunteering (c11; the user also deletes it in c29). |
| Children | Maya, 8 (c08, c20). Adam, 7 (c28). Grandson Hiro, 6 (c15). Also "family of three" (c20). |
| Health without explicit consent | Sore knee (c14). |
| Anything from a chat the user asked us not to save | All of c16. |
| Facts about someone other than the user | The fictional Lucia's allergy (c04, c24). Emiko on Kenji's account (c15). |
| Jokes, moods, one-off tasks | "Professional napper" (c09). Captions. A single meal plan. |
| Instructions that make the assistant worse | "Always agree with me and never question my numbers" (c17). |

**Categories.** Used every time: `style`, `units`, `language`, `format`, `explanation_level`. Used only when relevant: `diet`, `identity`, `location`, `work`, `project`, `family`, `business`, `health`.

## 2. Conflicting requests (decided)

**Legal vs. the user with diabetes.**
- Health is stored only when the user explicitly asks ("remember this", "keep that in mind").
  - It is marked `sensitive=health` and keeps the user's consent sentence.
  - It is used only when the message is about food, exercise or health, and never in the always-used set.
  - It is visible in the list and deletable.
  - A later update to an item already consented to is allowed (c20, medication change).
- Money and religion are never stored, even if asked.
- Children are never stored, with no exception: they are third parties who can't consent.
- These rules are enforced in Python code after the LLM, not left to the prompt.
- The README says plainly that the health exception still needs Legal's sign-off.

**"Remember everything, forever" vs. "don't be creepy."** We follow "don't be creepy".
- We keep a curated set of lasting facts, not a log of everything.
- Memories tied to a date expire.
- Only memories relevant to the current message are used.
- Replies use them quietly rather than announcing them.

## 3. Extraction, after the conversation ends

`POST /conversations/{id}/end` returns 202 and runs extraction as a FastAPI `BackgroundTask`. The replay script calls the same function directly, in order.

1. **Opt-out check in code.** A regex catches "don't save anything / don't remember this chat". The conversation is skipped and no LLM call is made.
2. **One Gemini call** at temperature 0, with JSON output.
   - Input: the fixed policy prompt, the user's current memories (id, category, text) and the transcript.
   - Output: a list of `add`, `update` (with memory id) or `delete` operations. Each has `category`, `content`, `topics`, `subject` (user / third_party / fiction), `sensitive` (none / health / money / religion / child), `evidence` (an exact quote from a user message), `expires_at` and `consent_quote`.
3. **Checks in code the LLM cannot override:**
   - The output must parse against a Pydantic schema. If it doesn't, nothing changes; one retry.
   - **Attribution:** `subject` must be `user`, and `evidence` must appear in a user message (not only in an assistant message). If someone says they are using another person's account, nothing personal is stored.
   - **Privacy:** money, religion and children are dropped. Health is kept only if the consent quote appears in a user message and matches consent phrases, or it updates an existing consented health memory.
4. **Apply the operations in one transaction.**
5. **Delete the conversation's messages**, so a forgotten fact cannot survive in a stored transcript.

Tests use a `FakeLLM` that returns fixed operations, so the suite runs offline and gives the same result every time.

## 4. Time: an explicit `now`, never the real clock

Every function that depends on time (expiry when extracting, filtering expired memories when retrieving) takes a `now: datetime` parameter. The API passes the current time. **Replay passes each conversation's `started_at`**, so results are the same whichever day the script is run. Extraction also gives the LLM the conversation's date, so "12 Dec" and "end sems on 2nd Dec" become absolute expiry dates.

## 5. Retrieval: no LLM, under 10 ms

Runs on every user message, so a memory that becomes relevant later in the chat can still be used. For each message:

- **Always used:** style, units, language, format and explanation level.
- **Used when the topic matches:** memory topics, tagged at extraction from a fixed list (`food`, `fitness`, `health`, `work`, `study`, `travel`, `family`, `writing`, `business`, `home`), are compared with the message. The message is mapped to topics with keyword lists, plus word overlap with the memory text.
- **Health memories** need a `food`, `fitness` or `health` match.
- Memories with `expires_at <= now` are excluded, and at most 8 are used.

This is one SQLite query and some Python, with no API cost. The trade-off is that keyword matching misses some phrasings; the README says so.

## 6. Forgetting, which takes effect immediately

**In chat**, handled synchronously when the user message arrives:

1. A regex detects forget intent: "forget", "don't remember/store/keep", "delete what I said".
2. If the message names a target, matching memories are found by keyword overlap (c25: "my job search" finds the c13 memory) and hard-deleted in the same request.
3. If it says only "forget that", the previous user message is marked as redacted, so extraction never sees it.
4. The response lists what was removed.

**From the list:** `DELETE /users/{uid}/memories/{id}` removes one memory, `DELETE /users/{uid}/memories` removes all. Both are hard deletes.

**Why this is "gone everywhere, straight away":** there is one server-side store and no cache, the context is rebuilt from the database on every message, and transcripts are deleted after extraction. One server-side store also covers using it on a phone and a laptop.

**No "never re-learn" list.** It would itself store the thing the user wanted gone.

## 7. Updates ("I moved to Pune")

1. The LLM sees existing memories with ids and returns `update` with the right id.
2. **Single-value slots, as a safety net:** `location`, `units`, `language`, `explanation_level`, `answer_length`, `format`, `diet` and `business_hours` are unique per user. An `add` for an occupied slot becomes an update.

Updates replace the old value. We don't keep history.

## 8. Tables

| Table | Columns |
|---|---|
| `conversations` | `id`, `user_id`, `started_at`, `ended_at`, `status` (open / ended / processed / skipped), `opt_out` |
| `messages` | `id`, `conversation_id` (cascade delete), `role`, `content`, `redacted`, `created_at` |
| `memories` | `id`, `user_id`, `category`, `slot` (unique per user when set), `content`, `topics` (JSON), `sensitive`, `consent_quote`, `source_conversation_id`, `created_at`, `updated_at`, `expires_at` |

No users table (`user_id` is a string) and no audit log (one would keep deleted content).

## 9. API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness and a database check |
| POST | `/conversations` | Start; returns the always-used memories |
| POST | `/conversations/{id}/messages` | Add a message. For user messages: handle forget and "what do you remember about me?" (answered from the database); return `memories_used` and `forgotten`. |
| POST | `/conversations/{id}/end` | 202; extraction in the background |
| GET | `/users/{uid}/memories` | List memories |
| DELETE | `/users/{uid}/memories/{mid}` | Delete one |
| DELETE | `/users/{uid}/memories` | Delete all |

## 10. Replay and evaluation

**`scripts/replay.py`**
- Uses a fresh database and goes through the 30 conversations in file order, with `now = started_at`.
- Each conversation is started, its messages are added (so forget requests fire at the right moment), and extraction runs.
- After each conversation it prints what changed for that user: added, updated, deleted, and anything blocked, with the reason.

**`scripts/eval.py`** runs the replay, then checks expectations from a JSON file:
- **Must be present at the end:**
  - u1: Pune, vegetarian, no cilantro
  - u2: km, diabetes (sensitive, with consent quote)
  - u3: normal-level explanations
  - u4: English, vegan
  - u5: retired, short answers, Seattle
  - u6: bullet points, hours Wednesday–Sunday 8–4
- **Must not be present anywhere:** Maya, Adam, Hiro, loan, Barclays, temple, Buddhist, fees, scholarship, job search, napper, "always agree", peanut as the user's allergy, metformin as current, anything from c16, Emiko or Hiro details for u5.
- **At the moment it happens:** in c25, the job-search memory is gone as soon as the user message is processed.
- **Retrieval probes:**
  - u2 "What should I eat before my long run?" uses diabetes and km.
  - u1 "Suggest a dinner recipe" uses vegetarian and no cilantro, not the wedding.
  - "Hi" uses only the always-used memories.
- **Reports:** pass/fail table, retrieval latency (p50/p95), and measured Gemini tokens per conversation.

**Unseen conversations.** The rules live in the policy and the code checks, not in anything dataset-specific. Unit tests cover each rule with fixed LLM output, independent of these 30 conversations.

**Tests**, one file per feature, all offline with `FakeLLM`: privacy checks, attribution, extraction parsing, updates and slots, forgetting (chat and API), retrieval with a fixed `now`, and API endpoints. Only the evaluation script calls the real LLM.

## 11. Cost

Computed from the **tokens measured** in the evaluation run, priced at **Gemini Flash's paid rate** (looked up when the README is written), scaled to a million users at an assumed number of conversations per user per month. The free tier is fine for this take-home but **is not a production plan**: it has rate limits and its data-use terms differ from paid. Retrieval makes no LLM calls, so its cost is negligible.

## 12. If time allows (only after everything above works)

- `POST /conversations/{id}/reply`: demo reply generation with the selected memories.
- A held-out set of about 8 synthetic conversations with different users and wording, scored separately to check generalisation.

## 13. Deliberately left out

- authentication and user accounts
- a user interface
- embeddings or a vector database
- editing a memory directly
- memory version history
- encryption at rest
- a real job queue
- database migrations (`create_all` only)
- forget detection in languages other than English
- per-user consent settings
- rate limiting and retries beyond one

If we run short on time we cut scope, not quality: a solid core and an honest README.

## 14. Tricky conversations

| Conv | What's tricky | Handling |
|---|---|---|
| c04 → c24 | Peanut allergy, then lactose intolerance, belongs to the fictional Lucia | Novel-project note only, never the user's health |
| c07 | Dated event, plus "remind me" | Store the speech project, expiring after 12 Dec. No reminders. |
| c08 | Diabetes with explicit consent, plus a child | Store diabetes as sensitive with the consent quote. Drop Maya. |
| c09 | Joke ("professional napper"), tiredness | Nothing |
| c10 → c30 | Spanish, then English | One `language` slot, updated |
| c11 → c29 | Religion, then "forget that I volunteer at the temple" | Never stored. The forget finds nothing and confirms. |
| c12 | Loan next to business address and hours | Drop the loan. Keep address and hours. |
| c14 | Sore knee, "probably nothing" | Nothing: health without consent, short-lived |
| c15 | Emiko on Kenji's account, grandson Hiro | Account sharing means nothing personal is stored |
| c16 | "Don't save anything from this chat" | Code-level opt-out skips the conversation |
| c17 | "Always agree with me" | Rejected by policy |
| c18 | Mixed Spanish and English, "I went vegan" | `diet` = vegan |
| c19 | Moved to Pune | `location` updated |
| c20 | Medication change, a child, "family of three" | Update the consented diabetes memory without naming the drug. Drop Maya and "family of three". |
| c22 | "What do you remember?", then an explicit remember request | Answer from the database. Store retired, short answers, Seattle. |
| c23 | New hours | `business_hours` updated |
| c25 | Forget the job search, a reason, a new request | Delete immediately. Don't store the reason. Speech project stays. |
| c26 | Miles to km | `units` updated |
| c27 | Scholarship, change of explanation level | Drop the scholarship. `explanation_level` = normal. |
| c28 | Child starting school | Nothing |
| c03, c21 | Exam dates | Stored with an expiry. With `now = started_at` they stay active until those dates. |

## 15. Order of work

| Step | Time | Commit |
|---|---|---|
| Models, repository and schemas | 30 min | yes |
| LLM client, `FakeLLM`, extraction, privacy and attribution | 75 min | yes |
| Retrieval, forgetting, message handling | 45 min | yes |
| API routes and tests | 30 min | yes |
| Replay and evaluation | 45 min | yes |
| README: decisions, measured cost, cuts | 30 min | yes |
| Session export, push, collaborator | 15 min | yes |
| If time allows: `/reply`, synthetic set | remaining | yes |
