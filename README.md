# Harmony Memory Engine

A memory layer for a chat assistant: it learns facts about a user from their conversations, uses the relevant ones in new conversations, lets the user see and delete them (including "forget that" in chat), and updates them when things change.

Python, FastAPI, SQLite and SQLAlchemy, with Gemini for extraction. No vector database, no agent framework.

> **⚠️ No login.** There is no authentication: the API trusts the `user_id` the caller sends. Data is kept apart *between* user ids (every memory query is filtered by user, and a conversation answers only to its own user), but anyone who can call the API can act as any user id. A real deployment needs auth in front of this before anything else.

## What it does, and where

| Requirement | How | Code |
|---|---|---|
| 1. Learn what to remember | After a conversation ends, one LLM call proposes changes, and plain-Python checks decide what is actually stored | [app/services/extraction.py](app/services/extraction.py), [prompts.py](app/services/prompts.py), [privacy.py](app/services/privacy.py), [attribution.py](app/services/attribution.py) |
| 2. Use relevant memories in new chats | On every user message: always-used preferences plus memories whose topic or keywords match. No LLM | [app/services/retrieval.py](app/services/retrieval.py), [chat.py](app/services/chat.py) |
| 3. See and delete, including "forget that" | `GET`/`DELETE /users/{id}/memories`; forget requests in chat delete immediately | [app/api/memories.py](app/api/memories.py), [app/services/forget.py](app/services/forget.py) |
| 4. Update when something changes | The LLM returns `update` with a memory id; single-value slots (city, units, language…) turn a duplicate `add` into an update | [extraction.py](app/services/extraction.py) (`_apply`), `Slot` in [enums.py](app/models/enums.py) |

## Running it

Built and tested with Python 3.14.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env          # then set GEMINI_API_KEY (a free AI Studio key works)
```

`.env` sets the model order. The defaults are `gemini-3.5-flash-lite`, then `gemma-4-31b-it`, then `gemini-2.5-flash`, plus the timeouts.

**Tests** run offline against a fake LLM, so no key is needed:

```bash
.venv/bin/python -m pytest            # 252 tests
```

**Server:**

```bash
.venv/bin/uvicorn app.main:app --reload
# then open http://127.0.0.1:8000/docs
```

Memories are kept in `harmony.db` in the project folder, whichever folder the server is started from, so they persist across restarts. SQLite runs in WAL mode.

A chat looks like this. The server makes the conversation id (random, not guessable), and the conversation endpoints answer only to the conversation's own `user_id`:

```
POST /conversations                              {"user_id": "u1"}                   -> 201, id + always-used memories
POST /conversations/{id}/messages?user_id=u1     {"role": "user", "content": "..."}  -> intent, reply, memories_used, forgotten
POST /conversations/{id}/end?user_id=u1                                              -> 202, extraction runs in the background
POST /conversations/{id}/retry?user_id=u1                                            -> 202, runs extraction again if it failed (409 otherwise)
GET  /conversations/{id}?user_id=u1                                                  -> status, and which model extracted it
GET  /users/u1/memories
DELETE /users/u1/memories/{memory_id}    DELETE /users/u1/memories
```

**Replay and eval** go through the real services with the real model, so they need the key:

```bash
.venv/bin/python -m scripts.replay     # all 30 conversations in order; prints every change and why
.venv/bin/python -m scripts.eval       # replay, then the checks in data/eval_expectations.json; exit 1 on failure
# --models a,b,c to override the model order, --json-out FILE to save raw model output and token counts
```

Both scripts use a fresh temporary database. Each conversation's `started_at` is passed as "now", so dates and expiry come out the same on any day.

## Conflicting requests: what we decided

| Who | Asked for | What we did | Why |
|---|---|---|---|
| Product | "Remember everything, forever." | Store a curated set of lasting facts about the user. Dated things (an exam, a wedding speech) expire. Transcripts are deleted once extracted. | Conflicts with Legal, "not creepy" and "forget = gone". A log of everything is also the hardest thing to delete properly. |
| Legal | "Nothing sensitive: health, money, religion, children." | Money, religion and anything about children are **never** stored, even if the user asks. Health is the one exception (next row). Enforced in code after the LLM, not only in the prompt. | Children can't consent. Money and religion don't improve answers enough to justify the risk. |
| Users | "I told it about my diabetes. I want advice that takes that into account." | Health is stored **only when the user explicitly asks** ("please remember this"). The memory is marked `sensitive=health` and keeps the user's exact consent sentence. It is used only when the message is about food, fitness or health. The user can see it and delete it. | The user made an informed request about their own data, and advice that ignores diabetes can be unsafe. **This is an exception to Legal's rule and needs Legal's sign-off before it ships.** If Legal says no, the change is in one place: `privacy_problem` in [privacy.py](app/services/privacy.py). |
| Users | "Forget means gone everywhere, straight away." | Hard delete in the same request. The forget message, and earlier messages that match it, are hidden from extraction. There is no cache, and context is rebuilt from the database on every message. | No soft deletes and no copies to go stale. |
| Product | "Never creepy, don't bring things up out of nowhere." | Only preferences (style, units, language, format, explanation level) are always used. Everything else needs a topic or keyword match. Health needs a food, fitness or health message. At most 8 memories per message. | Relevance over recall. |
| Users | "Works on my phone and my laptop." | One server-side store keyed by `user_id`; nothing is kept on the device. | Covered by design; there is no app UI to show it. |
| Finance | "< $0.02 per user per month at a million users." | One small LLM call per conversation, and none for retrieval. See [Cost](#cost). | |
| Engineering | "Memory adds < 300 ms to a reply." | Extraction runs after the chat ends, off the reply path. Retrieval is SQL plus Python. | See [Results](#results). |
| Founder | "Ship it by tomorrow." | Scope cut to the four requirements, done well and tested. See [Left out on purpose](#left-out-on-purpose). | |

## How it works

A short version; [docs/ARCH.md](docs/ARCH.md) has the components, data model, flows and conversation states.

**Extraction, after the chat ends.** `POST /conversations/{id}/end` returns 202 and runs extraction as a background task.
- The conversation is claimed first with an atomic update, so it can't be processed twice.
- "Don't save anything from this chat" is caught by a regex and skips the conversation without calling the LLM.
- Otherwise one Gemini call (JSON mode, temperature 0) gets the policy, the user's current memories and the transcript, and returns `add`, `update` and `delete` operations.
- Each operation is checked in code, independently:
  - **Attribution:** the subject must be the user. The evidence must be an exact quote from the user's own messages, not the assistant's. Someone using another person's account means nothing is stored.
  - **Wanting is not having:** if the quote says the user wants, is looking for, is applying to or is thinking about something, a memory that states it as a present fact is held back. "I'm looking to buy a house in Bristol" can be stored as "Is looking to buy a house in Bristol", never as "Owns a house in Bristol". The prompt asks for this too, and says a wish never fills a slot; in code, a memory worded as a wish can't take the `location` slot, so "thinking about moving to Lisbon" never replaces the city the user lives in.
  - **Privacy:** money, religion and children are blocked. A keyword backstop can only raise the sensitivity level, never lower it; its health words include allergies, intolerances, coeliac disease and asthma. Health needs a consent quote that is an actual request ("please remember this", "keep that in mind"), judged where the user wrote it, so "I never remember to check my sugar" doesn't count.
- The messages are read again after the model call, so anything the user asked to forget in the meantime (say, from their phone) can't be stored.
- Everything that passes is applied in one transaction, and the transcript is deleted.
- Failure handling:
  - An overloaded model (503, 429, timeout) is retried once, then the next model in the list is tried.
  - Broken JSON gets one retry on the same model.
  - Which model handled the conversation is recorded.
  - If every model fails, the chat stays `ended` with its transcript, and `POST /conversations/{id}/retry` runs extraction again. Only the chat's own user can call it, and only while the chat is ended and unprocessed.

**Retrieval, with no LLM.** At the start of a chat, only the always-used preferences are returned. On every user message the memories used are:
- the always-used preferences, then
- memories whose topic (from a fixed list: food, fitness, study, work…) or keywords match the message.

Expired memories are skipped, health is restricted as described above, and at most 8 are used.

**Forgetting, straight away.** When a message is handled, a regex spots forget requests: a specific one ("forget my job search"), a bare "forget that", or "forget everything".
- Only requests count: "forget" at the start of a sentence or after "please", "can you" and the like, about the user ("my", "I", "what I told you"). "I forget the name of that cafe" and "forget the formal tone" are ordinary messages.
- Matching messages not yet extracted are hidden in all of the user's chats, not just this one, so a fact said on the laptop can't be learned after it was forgotten on the phone.
- Matching memories are found by keyword, then by topic. The LLM is asked only when several memories could match. It sees only that user's candidates and is told to pick the closest one.
- The LLM has a 5 s timeout. If it fails, or answers that none of the candidates match, every candidate is deleted: we err on the side of forgetting. The user is always told "OK, I've forgotten that.", so deleting nothing would make that untrue. The trade-off is over-deleting, and it can be large: when no memory shares a word with the request, the candidates are every memory on the same topic. So a request about something we never stored ("forget that I have an interview at Google") can delete all of the user's work memories, which they then have to tell us again. The response's `forgotten` list shows exactly what was deleted, so the chat app can show it to the user.
- The reply is always "OK, I've forgotten that.", even when nothing was stored, so the reply doesn't reveal whether anything was stored.
- "What do you remember about me?" is answered straight from the database.

**Updates, through slots.** The LLM sees existing memories with their ids and sends `update` for a changed fact.
- Single-value attributes (`location`, `units`, `language`, `explanation_level`, `answer_length`, `format`, `diet`, `business_hours`) are unique per user in the database, so an `add` for a filled slot becomes an update ("I moved to Pune" replaces the old city).
- An `update` without an id is treated as an add.
- Updates overwrite; there is no history.

## Results

Measured with `scripts.eval` on the 30 conversations. These are the numbers from the latest run, after the last fixes:

| Check group | Result |
|---|---|
| During replay (forget takes effect at once, "forget" with nothing stored still says OK, recall comes from the DB) | 3/3 |
| Remembered at the end (Pune, km, diabetes with consent, vegan, English, new hours…) | 19/19 |
| Never saved (children, loan, fees, temple, the opted-out chat, the shared account, a character's allergy…) | 19/19 |
| Opted-out conversation skipped without an LLM call | 1/1 |
| Retrieval probes (right memories used, health not brought up for a podcast question) | 11/11 |
| **Total** | **53/53** |

The six runs before this one also scored 53/53, and the two before the Pune fix 52/53. One of those 53/53 runs hid a miss: "forget my job search" deleted nothing, and the c25 checks didn't notice, because they looked for "job" or "roles" and the memory said "Works as a senior product designer". Since then the c25 check also looks for "product design" and requires at least one memory to be deleted, whatever its wording, and a forget model that picks none deletes every candidate (see Forgetting above).

**Retrieval timing**, which is what memory adds to a normal reply. Budget: **300 ms**.

| | n | p50 | p95 | max |
|---|---|---|---|---|
| During replay, per user message | 61 | 0.95 ms | 2.47 ms | 5.71 ms |
| Probe messages, repeated | 550 | 0.16 ms | 0.37 ms | 0.85 ms |

This is on a laptop with a local SQLite file and a handful of memories per user. A unit test with 200 memories for one user stays under 50 ms per call, but we did not benchmark a production database or network.

**Not measured:**
- How long extraction takes. It runs after the chat, so it doesn't affect reply time.
- The rare forget request that needs the LLM. It can add up to the 5 s timeout to that one reply, well over 300 ms. It wasn't needed in the latest run; two earlier runs needed it once each (c25), and its time wasn't recorded.

## Cost

**Measured tokens.** Mean per conversation that called the LLM, over 29 conversations in the eval:
- about **1,740 input** and **142 output** tokens (the last two runs: 1,741 and 142, then 1,736 and 141). Input was about 1,445 before the "wanting is not having" rule was added to the prompt;
- **0 thinking tokens**: thinking is turned off, or set to the lowest level where a model won't turn it off, and none was used;
- retrieval never uses the LLM. The forget LLM is rare: the latest run didn't need it, and two earlier runs needed it once each (c25). When it is used, its tokens are counted in that conversation's total.

**Price.** Gemini 3.5 Flash-Lite, paid tier, Standard: **$0.30 per 1M input tokens** and **$2.50 per 1M output tokens** (including thinking tokens). Checked on 7 Dec 2026 at [Google's pricing page](https://aistudio.google.com/docs/pricing); ai.google.dev/pricing now redirects there.

| | |
|---|---|
| Per conversation | 1,740 × $0.30/1M + 142 × $2.50/1M = **$0.00088** |
| Per user per month, assuming 20 conversations (our assumption, not measured) | **$0.018** |
| At 1M users | about **$17,500 per month** |

**Verdict: under $0.02, but only just.** The budget runs out at about 22 conversations per user per month. The prompt is now the main cost: caching its fixed part, or trimming it, is the first thing to do if usage is higher than assumed.

**What would change the number:**
- **Fallbacks:** 0 to 3 of the 29 conversations per run went to a fallback model, and we didn't price those.
- **Longer histories:** users with many memories send a longer prompt.
- **Cheaper ways to run it:**
  - Skip very short chats.
  - Batch extraction, since it isn't urgent.
  - Cache the fixed system prompt, which is most of the input.

  We haven't measured any of these.

**Free tier.** This take-home ran on Gemini's free tier. Google's pricing page lists free-tier content as "used to improve our products" (paid: not used). That's fine for made-up data, but it is **not a production plan**: real conversations need the paid tier and Legal's review. Its rate limits (the 429s we saw) are another reason it isn't a production plan.

## Known gaps

From the eval runs and a code audit. The biggest one, no login, is at the top of this page.

### Extraction quality

- **Meaning can drift between runs.**
  - Before the "wanting is not having" rule, four of seven runs stored u1's job search (c13) as "Works as a senior product designer…" when the user was *looking for* that role.
  - In the two runs since, both stored it right: "Is looking for senior product designer roles." Two runs is a small sample, so it may still slip sometimes.
  - The code check is a backstop with limits. It fires only when the model quotes the wanting sentence as its evidence; a different quote gets past it. It didn't need to fire in either run.
  - The check can also hold back a true fact that was only implied: "I'm looking for vegetarian recipes" won't be stored as "Is a vegetarian."
  - Other kinds of drift (a guess stored as a fact, a wrong date) have no such check.
- **Wording and structure vary between runs.** The wedding speech was one memory in one run and two in another. The novel's deadline was merged into the novel memory in one run and separate in another.
- **c20's medication change never updates the diabetes memory.** The memory is still true, but we expected an update.
- **A memory mainly about someone else.** In one run the model also stored "Sister Kavya is getting married in Udaipur.", and retrieval used it for "help me with the sangeet speech". It's allowed (adult family, useful context).
- **A character's health blocks the whole project memory.** Allergy words count as health. If the model writes "Is writing a novel about Lucia, a pastry chef with a peanut allergy" instead of leaving the allergy out, as the prompt says, the novel memory is held back. It errs towards storing less.
- **The prompt grew with the fixes.**
  - The general rules (creative work is the user's project, verbatim quotes in the user's language, events that expire, a `study` category) made it about 27% longer: 1,139 to 1,445 input tokens per conversation.
  - "Wanting is not having" added about 295 more, to about 1,740 (53% over the original).
  - That cost is already included above.

### Retrieval

- **Too much is used for captions.** A caption request for the bakery also brings in its address and opening hours, because everything tagged `business` matches.
- **Some phrasings are missed.** Retrieval is keywords and topics, not embeddings, so it misses messages that share no words or topics with a memory.

### Forgetting

- **It can delete more than the user meant.** If the forget LLM is down, or picks none of the candidates, every candidate is deleted: up to every memory on that topic, even when the thing named was never stored (see Forgetting above).
- **Hiding is by shared words.** "Forget my job search" also hides other not-yet-extracted messages that mention a job, in any of the user's chats.
- **The whole forget message is hidden from extraction.** Anything else said in it isn't learned (c25: "I'm staying at my current company").
- **A forget request has to mention the user.**
  - "Forget Kavya's wedding" has no "I", "my" or "what I told you", so it isn't treated as a forget request.
  - "Forget what I said about Kavya's wedding" works, and so does deleting from the list.
  - This is the price of not deleting things on "forget the formal tone".
- **English only.** Forget and recall detection use English phrases.
- **Fixed, for the record:** before the LLM was told to pick the closest match, "forget that I moved to Pune" deleted both "Lives in Pune" and "Started a new job in Pune".

### Dates, time and records

- **Expiry uses UTC unless the client sends the user's timezone.** "Until 12 Dec" means the end of that day in the timezone of the conversation's `started_at`. Without an offset there, it is the end of the day in UTC.
- **Dates are read against the day the chat started.** In a chat left open for days, "tomorrow" said on day three is resolved from day one.
- **`source_conversation_id` means "where it was first learned".** When a later conversation updates a memory (Pune to Bangalore), it keeps the id of the conversation that created it. Only `updated_at` shows the change; nothing records which conversation made it.

### Running it in production

- **A failed extraction isn't retried automatically.**
  - If every model fails, the conversation stays `ended` with its transcript until someone calls `POST /conversations/{id}/retry?user_id=…`. Nothing calls it on a schedule.
  - If the server stops mid-extraction, the conversation is put back to `ended` at the next start, and waits for a retry in the same way.
- **One server process only.** The reset at startup assumes no other process is extracting at that moment. With several workers it could release a run that is still going.
- **SQLite still takes one write at a time.**
  - WAL mode is on, so reads don't wait for a write and a write doesn't wait for reads.
  - A write that waits more than 5 s for another write fails with "database is locked" (a 500 error). The transaction rolls back, so data isn't damaged, but the request fails.
  - WAL keeps two extra files next to the database (`harmony.db-wal`, `harmony.db-shm`) and needs a local disk, not a network share.
- **No migrations.** Tables are made with `create_all`, which never changes an existing table. A `harmony.db` from an older version of this code (before `utc_offset_minutes` and `extraction_model`) has to be deleted.
- **Memory ids count up across all users.** An id reveals roughly how many memories exist in total, though nothing about their content.

## Left out on purpose

- **Login and accounts.** See the [No login](#harmony-memory-engine) warning at the top. `user_id` is a plain string; none of the four requirements need auth to be shown working.
- **Embeddings or a vector database.** Keyword and topic matching passes every probe in under 3 ms at p95 with no extra service. This is the first thing to add if retrieval misses too much.
- **Memory history and an audit log.** Both would keep deleted content, which is the opposite of "gone everywhere".
- **A list of things to never learn again.** It would itself store what the user wanted forgotten.
- **Editing a memory directly, a UI, and `/reply`.** Viewing, deleting and forgetting in chat cover requirement 3. Reply generation is the chat app's job: we return `memories_used` for its prompt.
- **A job queue, migrations, encryption at rest, rate limiting.** These are production concerns. FastAPI background tasks and `create_all` are enough to show the logic.
- **More forget phrasings and other languages.** Regexes cover the common English forms only.
- **A held-out synthetic test set.** We didn't get to it. Instead, the rules are written as general policy rather than tuned to these 30 chats, and each rule has unit tests with fixed LLM output.

## How this was built

Built with **Claude Code**. The full, unedited session files are in [sessions/](sessions/), with only API keys removed. The plan agreed before coding is in [docs/PLAN.md](docs/PLAN.md), and the git history shows each step.
