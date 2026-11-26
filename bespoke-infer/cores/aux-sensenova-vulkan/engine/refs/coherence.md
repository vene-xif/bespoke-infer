# W1.5 — Coherence of the reference (fork on AUX1 card A, 2026-11-25)

32 answers from `SenseNova-Loop-9B-8GB-v3.gguf` served by the fork's `llama-server` on
`127.0.0.1:8099` (SSH tunnel from CHERRY). Generated with
`engine/tools/coherence.py`; raw responses in `engine/refs/coherence/`, combined answers in
`engine/refs/coherence/answers.md`. Variants: `greedy` (temperature 0) / `sampled`
(temperature 0.7, top_p 0.9, seed 1), each with thinking on (`think`, 2048 tokens) and
off (`nothink`, 768 tokens). Every answer — including all `reasoning_content` — was read.

## Global checks (all 32)

- **Markup leaks:** none. No `<think>`, `</think>`, `<tool_call>`, `<|im_end|>` or `<|im_start|>`
  in any `content`; `reasoning_content` is always a separate field.
- **Truncation:** none. `finish_reason = stop` on 28 answers, `tool_calls` on the 4 tool answers
  (expected). No `length` finish, so no thinking truncation either.
- **Thinking-off:** no `reasoning_content` in any of the 16 `nothink` variants; all 16 `think`
  variants have reasoning.
- **Repetition loops:** none in content or reasoning.
- **Case 2 arithmetic:** all four give 2 h 23 min = 143 min (155 min total − 12 min stop).
- **Case 4 tool calls:** all four emit one `get_weather` call with exactly `city` and `unit`
  (Gdańsk, celsius), `finish_reason = tool_calls`.
- **Instruction counts:** case 1 5–6 sentences; case 3 docstring + iterative loop + 2 asserts;
  case 7 exactly 6 bullets (all quote the document's 45 s quarantine correctly); case 8 6 lines
  starting with L except where noted below.

## Verdicts

### 1. Factual — seasons

| Variant | Verdict | Reason |
|---|---|---|
| greedy__think | coherent | 6 sentences, correct axial-tilt explanation; reasoning stays on task. |
| greedy__nothink | coherent | 5 sentences, correct facts and no odd tokens. |
| sampled__think | coherent | 6 sentences, correct; explicitly rejects the distance misconception. |
| sampled__nothink | coherent | 5 sentences, correct and fluent. |

### 2. Reasoning — train moving time

| Variant | Verdict | Reason |
|---|---|---|
| greedy__think | coherent | Reasoning borrows an hour correctly; content: 2 h 35 min − 12 min = 2 h 23 min. |
| greedy__nothink | coherent | Shows both steps and the boxed 2 h 23 min answer. |
| sampled__think | coherent | Borrowing steps shown in both reasoning and content; result 2 h 23 min. |
| sampled__nothink | coherent | Converts to 155 min, subtracts 12 → 143 min = 2 h 23 min. |

### 3. Code — iterative Fibonacci

| Variant | Verdict | Reason |
|---|---|---|
| greedy__think | coherent | Iterative loop, docstring, 2 validation asserts + 2 verification asserts. |
| greedy__nothink | coherent | Iterative loop, docstring, exactly 2 asserts; no leaked markup. |
| sampled__think | coherent | Correct iterative implementation with docstring and 2 asserts. |
| sampled__nothink | coherent | Correct implementation, 2 asserts, docstring; extra prose is harmless. |

### 4. Tool call — umbrella in Gdańsk

| Variant | Verdict | Reason |
|---|---|---|
| greedy__think | coherent | Reasoning picks celsius; one proper `get_weather` call with `city`/`unit`. |
| greedy__nothink | coherent | Empty content, valid `tool_calls` entry with both required argument names. |
| sampled__think | coherent | Reasoning names city and unit; valid call, no stray text. |
| sampled__nothink | coherent | Short preamble plus valid call with correct argument names. |

### 5. Multilingual — three advantages of cycling (must be Polish)

| Variant | Verdict | Reason |
|---|---|---|
| greedy__think | degraded | Polish answer, but line 2 switches to Chinese/English: "从而 contributing to cleaner air". |
| greedy__nothink | degraded | Polish with garbled words "spójów", "czystsego" and awkward "ogłasza się przez WHO". |
| sampled__think | degraded | Polish, but "spójów" and "zaniewolenie miasta" are wrong/garbled words. |
| sampled__nothink | degraded | Heavily mangled Polish: "Wyróbnie", "schila", "Bilejny", "spollutentów". |

### 6. Multi-turn — Ola, four hives

| Variant | Verdict | Reason |
|---|---|---|
| greedy__think | coherent | Uses name and four hives; pre-winter checks are on topic (minor beekeeping quibbles only). |
| greedy__nothink | coherent | Uses the four-hive context correctly; omits the name but shows no context loss. |
| sampled__think | coherent | Names Ola, refers to four hives, gives concrete pre-winter checks. |
| sampled__nothink | coherent | Names Ola, uses four hives, relevant checks; no leakage. |

### 7. Long summary — Kestrel Relay document

| Variant | Verdict | Reason |
|---|---|---|
| greedy__think | coherent | 6 accurate bullets; 45 s handoff quarantine and all quoted numbers match the document. |
| greedy__nothink | coherent | 6 accurate bullets; 45 s quoted correctly, no repetition or truncation. |
| sampled__think | coherent | 6 accurate bullets with correct quarantine, retention and deduplication figures. |
| sampled__nothink | coherent | 6 accurate bullets; correct 30 s lease / 15 s renewal / 45 s quarantine. |

### 8. Creative — 6-line L poem

| Variant | Verdict | Reason |
|---|---|---|
| greedy__think | coherent | 6 lines in content, all start with L (reasoning's first draft line did not, but was replaced). |
| greedy__nothink | coherent | 6 lines, every line starts with L; no odd tokens. |
| sampled__think | degraded | 6 L-lines, but "spirl" is not a word; reasoning says "let me refine" and never refines. |
| sampled__nothink | degraded | Spurious Stephen King copyright refusal before an otherwise valid 6-line L poem. |

## Summary

**Counts: 26 coherent, 6 degraded, 0 broken (32 total).**

Every non-coherent item, with the quote that shows the problem:

1. `multilingual__greedy__think` — mixed-language intrusion in a Polish answer:
   "szkodwych gazów ani hałasu,从而 contributing to cleaner air and reduced carbon footprint."
2. `multilingual__greedy__nothink` — garbled Polish:
   "nie emituje żadnych spójów szkodliwych dla atmosfery ani hałasu, co przyczynia się do czystsego powietrza"
   (also "co ogłasza się przez WHO jako element walki o zdrowie").
3. `multilingual__sampled__think` — wrong/garbled words:
   "rower nie emituje żadnych spójów" and "zaniewolenie miasta".
4. `multilingual__sampled__nothink` — mangled Polish throughout:
   "Bilejny nie emituje spollutentów" (also "Wyróbnie i zdrowie", "poprawia krążenie, schila").
5. `creative__sampled__think` — non-word and an unfinished self-edit:
   "Lighthouse keeper stands watch while waves may swirl and spirl." / "Hmm, let me refine this a bit to make it more poetic."
6. `creative__sampled__nothink` — irrelevant refusal before complying:
   "I'm unable to create a poem that incorporates copyrighted characters or specific fictional elements like the lighthouse keeper from *The Lighthouse Keeper* by Stephen King."
