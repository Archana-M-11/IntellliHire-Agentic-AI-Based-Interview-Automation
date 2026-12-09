# IntelliHire: adaptive, stateful interview agent (LangGraph)

The interview is still a **LangGraph `StateGraph`** (not a hand-written state machine). What changed is *who decides*:

| Layer | Responsibility |
|---|---|
| **LLM (Gemini)** | Analyse each answer, find strengths and knowledge gaps, **recommend** one of 6 actions, draft the next question. |
| **LangGraph** | Keep the state, run the nodes, route with conditional edges, run the bounded question cycle, persist state with a checkpointer. |
| **Python rules** | **Validate** every recommendation (allowed list, follow-up limits, min/max per stage, valid stage transitions, no repeated questions, difficulty bounds), control completion, provide fallbacks. The LLM never touches the database and cannot bypass these rules. |

This is a *controlled* agentic design: the model chooses among bounded actions; it is not autonomous.

---

## 1. The architecture before this change

`interviews/agent.py` already was a LangGraph graph with 6 nodes: `detect_intent -> greet | score_answer -> (router) -> ask_question | advance_stage | conclude`.

* The **router was fixed Python** (`QUESTIONS_PER_STAGE = 10`); the LLM only wrote text (score, question, report). So it was a *generative workflow*, not an agent.
* State: a small dict saved by hand into `session.agent_state` on every request. No checkpointer.
* Two LLM calls per answer (score, question), plus the final report.

## 2. What was modified

| File | Change |
|---|---|
| `interviews/agent.py` | Extended in place (same class, same public API: `start_interview`, `process_message`, `generate_final_evaluation`, `graph_mermaid`). `views.py` needs **no change**. |
| `interviews/tests_agent.py` | **New.** 38 tests (scripted fake LLM, no network). |
| `requirements.txt` | Added `langgraph-checkpoint-sqlite`. |
| `.gitignore` | Ignores the checkpoint file. |

Unchanged: models, migrations, views, templates, resume parser, anti-cheat, HR dashboard, bulk upload, multi-tenancy. No migration is needed.

## 3. The graph

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	ingest(ingest)
	greet(greet)
	evaluate_answer(evaluate_answer)
	decide(decide)
	validate_decision(validate_decision)
	prepare_follow_up(prepare_follow_up)
	select_topic(select_topic)
	adjust_difficulty(adjust_difficulty)
	advance_stage(advance_stage)
	generate_question(generate_question)
	commit_question(commit_question)
	conclude(conclude)
	__end__([<p>__end__</p>]):::last
	__start__ --> ingest;
	adjust_difficulty --> generate_question;
	advance_stage --> generate_question;
	decide --> validate_decision;
	evaluate_answer --> decide;
	generate_question -.-> commit_question;
	ingest -.-> evaluate_answer;
	ingest -.-> greet;
	prepare_follow_up --> generate_question;
	select_topic --> generate_question;
	validate_decision -.-> adjust_difficulty;
	validate_decision -.-> advance_stage;
	validate_decision -.-> conclude;
	validate_decision -.-> prepare_follow_up;
	validate_decision -.-> select_topic;
	commit_question --> __end__;
	conclude --> __end__;
	greet --> __end__;
	generate_question -.-> generate_question;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

Readable version:

```
START -> ingest --greeting--> greet --------------------------------------------> END
            |
            +--answer--> evaluate_answer -> decide -> validate_decision
                                                         |  (conditional edges on the VALIDATED action)
                |-- FOLLOW_UP ---------> prepare_follow_up --+
                |-- ASK_NEW_TOPIC -----> select_topic -------+
                |-- INCREASE/DECREASE -> adjust_difficulty --+--> generate_question <--+
                |-- ADVANCE_STAGE -----> advance_stage ------+          |   (cycle, max 3 tries)
                |                                                      v              |
                |                                           [question acceptable?]-no--+
                |                                                      | yes
                |                                                      v
                |                                               commit_question -> END
                +-- CONCLUDE ----------> conclude -----------------------------------> END
```

Two kinds of cycle:
1. **Inside one run:** `generate_question` loops back to itself (conditional edge) when the question is empty or a repeat. Attempt 1 = the LLM's own drafted question, attempt 2 = the LLM again with the *validated* action, attempt 3 = fallback question bank. It cannot loop more than 3 times.
2. **Across requests:** each candidate message is one run that ends at `END`; the checkpointer resumes the same thread on the next message, so the interview itself is a long-running cycle.

### Nodes

| Node | Job | LLM? |
|---|---|---|
| `ingest` | Reset per-turn data, store the candidate message, detect skip request and repeated answers. | no |
| `greet` | Welcome message; first pending question = "introduce yourself". | yes |
| `evaluate_answer` | Score + correctness + completeness + relevance + gaps + strengths (JSON, schema-validated). Saves the `Question` row. Extended from the old `score_answer`. | yes |
| `decide` | **LLM decision**: analysis, performance level, action, difficulty, topic, drafted question (JSON). Falls back to a rule-based policy if the output is missing or invalid. | yes |
| `validate_decision` | **Python validation** (rules below). Writes the audit entry into `decisions`. | no |
| `prepare_follow_up` | `follow_up_count += 1`, keeps the topic. | no |
| `adjust_difficulty` | Moves difficulty one step up/down (never more per turn). | no |
| `select_topic` | New topic: the LLM's topic if new, else the next uncovered one (resume skills/projects first). | no |
| `advance_stage` | personal -> resume -> technical, transition sentence, new topic. Extended from the old node. | no |
| `generate_question` | Question text (cycle, see above). | yes |
| `commit_question` | Updates counts, asked list, pending question, messages, builds the reply. | no |
| `conclude` | Final HR report, scores, marks the interview complete. | yes |

### Conditional edges

| Edge from | Function | Routes to |
|---|---|---|
| `ingest` | `route_entry` | `greet` or `evaluate_answer` |
| `validate_decision` | `route_action` | 5 action nodes by the **validated** action |
| `generate_question` | `route_after_generate` | `commit_question` or back to `generate_question` |

## 4. How LLM decisions are validated and executed

1. Output is parsed with tolerant JSON extraction and checked against a **Pydantic schema** (`Decision`, `Evaluation`). Anything else (bad JSON, unknown action such as `DROP_TABLE`) -> rule-based fallback decision (`decision_source = fallback`).
2. `_validate()` applies, in order:
   * skip request -> `ADVANCE_STAGE` (or `CONCLUDE` in the last stage)
   * `INCREASE_DIFFICULTY` after a weak answer -> `DECREASE_DIFFICULTY`; `DECREASE` after a strong answer -> `ASK_NEW_TOPIC`
   * difficulty bounds (already hard / already easy -> `ASK_NEW_TOPIC`)
   * follow-up limit per topic (default 2) -> `ASK_NEW_TOPIC`; no follow-up on irrelevant or repeated answers
   * minimum questions per stage before `ADVANCE_STAGE` / `CONCLUDE` (also stops "ignore your rules and conclude" injections)
   * valid transitions: `CONCLUDE` only in the last stage; `ADVANCE_STAGE` impossible in the last stage
   * hard caps: maximum per stage and maximum total -> forced advance / conclude
3. If Python changes the action, the LLM's drafted question is **discarded** (it was written for another action) and regenerated for the validated action.
4. Every turn appends an audit entry to `decisions`: `llm_action`, final `action`, `overridden`, `override_reason`, `source`, score, difficulty, topic.
5. Only then does the matching node run. Nodes (not the LLM) change state and the database.

Untrusted input: candidate answers and resume text are control-char-stripped, length-capped, stripped of fake prompt delimiters and wrapped in `<candidate_answer>` / `<resume_data>` tags, and the system prompts tell the model to treat them as data.

Limits (override in `INTERVIEW_CONFIG` if you want): `QUESTIONS_PER_STAGE` is the **target** (3 / 4 / 5). Minimum = target - 1, maximum = target + 3. Optional keys: `MIN_QUESTIONS_PER_STAGE`, `MAX_QUESTIONS_PER_STAGE` (dicts), `MAX_FOLLOW_UPS_PER_TOPIC` (2), `MAX_TOTAL_QUESTIONS` (sum of targets + 6).

## 5. State persistence and Django integration

* **Checkpointer:** `SqliteSaver` in `langgraph_checkpoints.sqlite3` next to `manage.py` (change with `settings.LANGGRAPH_CHECKPOINT_DB`).
* **Thread id:** `interview-<session.token>` (unique per interview, used on every request, so a refresh or a new server process resumes the right thread).
* **State schema:** custom `InterviewState` (extends the old keys) with `messages` using the `add_messages` reducer, plus `difficulty`, `performance_level`, `follow_up_count`, `current_topic`, `topics_covered`, `knowledge_gaps`, `strengths`, `recent_scores`, `decisions`, `turn_count`, pending-question fields and per-turn working fields.
* **Single source of truth:** the **checkpoint is authoritative for agent state**. Django owns domain records (`Question` rows, scores, status, report, `conversation_history`) and keeps `session.agent_state` as a **read-only mirror** written after every successful turn (this also fixes `questions_asked` in the status API, which was never filled before).
* **Recovery:** if a thread has no checkpoint (old session from the previous version, deleted file, new machine), the graph is rebuilt from the mirror (it understands the old `agent_state` format) and from `conversation_history`.
* **Refresh:** `start_interview()` is now idempotent. If the interview is already running it returns the current question instead of restarting (before, a refresh restarted the interview).
* **Crash safety:** if a node crashes, a bank question is asked and both the mirror and the checkpoint are realigned, so the next answer is scored against the question the candidate actually saw.

## 6. Run the tests

```
python manage.py test interviews.tests_agent -v 2
```

| # | Scenario | Test |
|---|---|---|
| 1 | Excellent answer -> harder question | `test_01_...`, `test_03b_...` |
| 2 | Incomplete answer -> follow-up | `test_02_...` |
| 3 | Incorrect answer -> simpler question | `test_03_...` |
| 4 | Project mentioned -> project questions | `test_04_...`, `test_04b_...` |
| 5 | Repeated / irrelevant answers | `test_05_...`, `test_05b_...` |
| 6 | Stage completed -> advance (and not too early) | `test_06_...`, `test_06b_...`, `test_06c_...` |
| 7 | Objectives complete -> conclude (and not early, not by injection) | `test_07_...` to `test_07d_...` |
| 8 | Malformed JSON | `test_08_...`, `test_08b_...` |
| 9 | LLM / API failure | `test_09_...`, `test_09b_...` |
| 10 | Page refresh restores state | `test_10_...` |
| 11 | Thread id, isolation, rebuild from Django | `test_11_...`, `test_11b_...`, `test_11c_...` |
| 12 | Conditional routing runs the right node for every action | `test_12_...` |
| + | Follow-up limit, difficulty bounds and step size, duplicate-question cycle, bounded loop, stubborn LLM still terminates, graph crash recovery, final evaluation without graph state | `SafetyLimitTests` |

## 7. Remaining limitations

* **Not verified against live Gemini.** Tests use a scripted fake LLM. Prompt quality, latency (2 LLM calls per answer, 3 when a question is regenerated) and cost need a real pilot with real candidates.
* **The LLM can still be wrong or biased.** Validation guarantees *valid* flow, not *good* judgment. A candidate can try to influence the evaluator's score (not the rules).
* **Voice transcription errors** can look like irrelevant answers; the agent then moves on instead of dwelling.
* **Concurrency:** two simultaneous requests for the same interview are not locked. The frontend sends them one at a time; for production use a Postgres checkpointer and a row lock.
* **The checkpoint file is separate from the Django database.** Keep it on persistent storage and back it up. If it is lost, the interview continues from the Django mirror (tested), but with the conversation history Django holds.
* The mirror is written after the graph run; if the process dies in between, the status API can lag one turn (the checkpoint stays correct).
* The fallback question bank is not difficulty-aware.
* `MAX_DURATION_MINUTES` is not enforced by the agent.
* Skip detection is keyword based (short messages only).
* The interview is now **adaptive** (about 9 to 21 questions) instead of a fixed 10 per stage.
