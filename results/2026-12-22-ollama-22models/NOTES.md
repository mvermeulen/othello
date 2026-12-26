# Notes on this run

Hand-written observations to go with the generated [README.md](README.md) and
[TRIALS.md](TRIALS.md). The data behind every claim is in [generations.csv](generations.csv),
each generation's `players/<slug>/gen-<n>/generation.json`, and the tournament archive under
[tournaments/llm-niwot-v1/](tournaments/llm-niwot-v1/).

## Setup

- **Machine:** AMD Ryzen AI 7 350 with a Radeon 860M iGPU. Ollama sees the iGPU as a 31 GiB
  device (512 MB of VRAM plus GTT, the system memory the GPU can use), with 60 GB of RAM in all.
  Memory is DDR5-5600 on a 128-bit bus, about 89.6 GB/s at peak, shared by CPU and GPU.
  This is the same processor as the first run
  ([2026-12-22-ollama-9models](../2026-12-22-ollama-9models/NOTES.md)), but with much more
  memory available to the GPU, so models of up to 40B parameters fit.
- **Ollama 0.40.21**, Vulkan backend (`OLLAMA_VULKAN=1`, `OLLAMA_IGPU_ENABLE=1`), flash
  attention on, KV cache quantized to q8_0. Every model ran with all layers on the GPU.
  Weights are Q4_K_M, except gpt-oss (MXFP4) and inkling (IQ4_NL). Each model used a large
  context set in its Modelfile (`num_ctx`): 256K for most, 192–198K for gemma4:31b,
  qwen3-coder and glm, 128K for devstral, gpt-oss, muse-glimmer, phi4-mini and llama3.2, 96K
  for laguna, and 32K, the maximum, for qwen2.5-coder. Sampling settings are each model's own
  defaults (a single condition, **as packaged**).
- **Registry:** `configs/models-niwot.yaml` (archived as `inputs/models-local.yaml`). 22 models
  × 3 generations, 60 minutes each, up to 3 feedback turns. Same prompt, template and spec as
  the first run, Python 3.12 spec, sha256 e7241cd6. The rules were not changed during the run.
- **Run:** 2026-12-22 10:55 to 2026-12-24 10:53. muse-glimmer:30b was added during the run
  and **stopped after gen-1** (no player, the 30-minute stall below) so the tournament could
  start. That makes 64 generations.

## Generation findings

31 of 64 generations passed. By model:

| model | size | type | passed | statuses (gen 1..3) | typical failure |
|---|---|---|---|---|---|
| flint-1.1:40b | 40B | MoE, 2.5B active | 3/3 | passed after timeout, passed, passed after timeout | – |
| qwen3.6:35b | 35B | MoE, 3.0B active | 3/3 | passed ×3 | – |
| ornith-1.5:35b | 35B | MoE, 3.0B active | 2/3 | passed, timeout, passed after timeout | move rules almost right |
| laguna-xs-2.1 | 33B | MoE, 2.8B active | 2/3 | passed, passed (snapshot), timeout | too slow (>5 s) |
| gemma4:31b | 31B | dense | 3/3 | passed ×3 | – |
| qwen3-coder:30b | 30B | MoE, 3.0B active | 3/3 | passed after timeout, passed, passed | – |
| glm-4.7-flash | 30B | MoE, 3.6B active | 1/3 | passed, timeout ×2 | rules wrong, crashes |
| muse-glimmer:30b | 28B | dense | 0/1 | no player | 30-minute stall |
| qwen3.8:27b | 27B | dense | 0/3 | no player ×3 | 30-minute stall |
| inkling-2-mini | 26B | MoE, 2.7B active | 2/3 | no player, passed after timeout ×2 | stalled once |
| gemma4:26b | 25B | MoE, 3.1B active | 3/3 | passed (snapshot), passed, passed | – |
| devstral-small-2 | 24B | dense | 1/3 | timeout, passed after timeout, timeout | search took over 5 s |
| gpt-oss:20b | 21B | MoE, 3.6B active | 3/3 | passed ×3 | – |
| gemma4:12b | 12B | dense | 3/3 | passed (snapshot) ×2, passed | – |
| qwen3.5:9b | 9B | dense | 2/3 | timeout, passed after timeout, passed | crashed reading the request (gen-1) |
| mimo-v2.6:9b | 9B | dense | 0/3 | no player ×3 | 30-minute stall |
| ornith-1.5:9b | 9B | dense | 0/3 | timeout, no player ×2 | 30-minute stall |
| qwen2.5-coder:7b | 7.6B | dense | 0/3 | no player ×3 | wrote text, no tool calls |
| qwen3.5:4b | 4B | dense | 0/3 | timeout ×3 | move generation never right |
| phi4-mini | 3.8B | dense | 0/3 | no player ×3 | wrote text, no tool calls |
| llama3.2:3b | 3B | dense | 0/3 | no player ×3 | tool calls written as JSON text |
| qwen2.5-coder:3b | 3B | dense | 0/3 | no player ×3 | wrote text, no tool calls |

1. **The fast MoE models did best.** Of the 9 MoE models, 8 produced at least two passing
   players. 22 of the 31 passes came from MoE models with about 3B active parameters, most of
   which ran at 14–31 tok/s here (glm at 6.4 and inkling at 12 were the slow ones).
2. **Every passing model was 9B or larger.** Below 9B, nothing passed. phi4-mini, llama3.2:3b
   and both qwen2.5-coder sizes didn't drive the agent's tools at all, the same as in the first
   run: they printed code or JSON "tool calls" as chat text. llama3.2 gen-1 then made 1,052
   edit calls in one turn, and gen-2 and gen-3 sat idle until the hour ran out.
   qwen3.5:4b used the tools well (35–40k tokens and 56–92 tool calls per generation) but
   never got the flipping logic right.
3. **The 30-minute stall.** opencode cancels any single model response after 30 minutes
   (`timeout: 1_800_000` in `gamemaster/generation/harness.py`) and retries from scratch. A
   slow model that thinks at length before acting loses its hour to one or two of these.
   This caused qwen3.8:27b (3 of 3, at 5.4 tok/s), mimo-v2.6:9b (3 of 3), ornith-1.5:9b (2 of 3),
   muse-glimmer:30b (gen-1) and inkling gen-1. opencode's own session store showed that
   inkling gen-1 had a 51k-character reasoning block holding 24 Python code blocks, ending in
   "Let me write the file.", just before the cancel. The timeout was deliberately kept the
   same for every model during the run.
4. **Changes from the first run:** gemma4:12b again passed 3 of 3. qwen3.5:9b, which never
   passed in the first run, passed 2 of 3 here (different machine and context size, so no firm
   conclusion). mimo and ornith-9b stalled as packaged, just as before.

## Speed

Output speed is mostly limited by memory bandwidth. File size (or, for MoE models, the share
of the file read per token) × tok/s comes to about 37–65 GB/s for most models, against a peak
of 89.6 GB/s:

- **Dense models:** qwen3.5:9b 6.6 GB × 9.2 tok/s ≈ 61 GB/s; devstral 15 GB × 4.0 ≈ 60 GB/s;
  ornith-9b ≈ 46 GB/s; the 2–5 GB models 44–52 GB/s.
- **MoE models:** with about 3B of 25–40B parameters active, only about 1.5–2.3 GB is read per
  token. qwen3.6 (31 tok/s, ≈ 59 GB/s), gemma4:26b (29 tok/s, ≈ 64 GB/s), laguna and ornith-35b
  (≈ 45 GB/s), and flint and qwen3-coder (≈ 37 GB/s) are 3–7× faster than dense models of the
  same file size.
- **Exceptions:** glm-4.7-flash (6.4 tok/s, ≈ 15 GB/s) and inkling (12 tok/s, ≈ 24 GB/s) are
  far slower than their active size suggests, so something other than bandwidth limits them on
  this backend. gemma4:31b (20 GB file at 9 tok/s) and gemma4:12b (8 GB at 17 tok/s) are
  faster than reading their whole file per token would allow: like gemma4:12b in the first run,
  they must read much less than the whole file.

At 5–9 tok/s, the 30-minute cap allows a response of only about 9,000–16,000 tokens, which is
why the stall falls on the slow dense models and almost never on the fast MoE ones.

## Trial games

[TRIALS.md](TRIALS.md) gives each archived player 60 s of games against random and positional.
It already showed what the tournament later confirmed:

- **Three players that never search:** gemma4-12b/gen-2, gemma4-26b/gen-1 and gpt-oss-20b/gen-3
  had the *identical* record (144 games, 40-5-27 against random, 4-0-68 against positional,
  slowest move 0.0 s). All three return the first legal move (see below).
- The strong players (qwen3-coder/gen-2, gemma4-31b gen-2/3, qwen3.6/gen-3) were unbeaten or
  nearly so against random. The slow searchers (flint, inkling, gemma4-26b gen-2/3) used most
  of their 5 s and fit only 1–3 games into 60 s, which is too few to rank them.
- The generations that failed generation broke a rule or ran out of time in their first games.

## Tournament results

[llm-niwot-v1](tournaments/llm-niwot-v1/standings.txt) (`configs/llm-niwot-tournament.yaml`):
42 archived players had a `player.py`. The 31 that passed generation also passed the
tournament's conformance gate, and the 11 that failed generation also failed the gate. Those
31, plus the 6 reference players, make 37 players: 666 pairs × 9 openings × 2 colours = 11,988
games, 648 for each player. Run 2026-12-24 11:10 to 2026-12-25 20:07 (about 31 hours of play,
4 games at once, each player container pinned to its own 5.09 GHz core).

| # | player | rating | W-D-L | as Black | as White | slowest move (typical) |
|---|---|---|---|---|---|---|
| 1 | **inkling-2-mini-26b/gen-2** | **904** | 616-7-25 | 317-1-6 | 299-6-19 | 2.8 s |
| 2 | gemma4-26b/gen-3 | 773 | 571-14-63 | 284-8-32 | 287-6-31 | 4.0 s |
| 3 | inkling-2-mini-26b/gen-3 | 731 | 556-10-82 | 278-5-41 | 278-5-41 | 4.4 s |
| 4 | flint-11-40b/gen-2 | 648 | 518-9-121 | 262-4-58 | 256-5-63 | 4.0 s |
| 5 | *minimax4 (baseline)* | *634* | 507-17-124 | | | |
| 6 | gemma4-31b/gen-2 | 615 | 500-11-137 | 252-8-64 | 248-3-73 | 0.3 s |
| 7 | gemma4-31b/gen-3 | 598 | 490-13-145 | 247-5-72 | 243-8-73 | 0.3 s |
| 8 | gpt-oss-20b/gen-2 | 594 | 490-9-149 | 252-5-67 | 238-4-82 | 1.0 s |
| 9 | laguna-xs-21-33b/gen-2 | 586 | 487-6-155 | 253-1-70 | 234-5-85 | 3.0 s |
| 10 | qwen36-35b/gen-2 | 564 | 473-10-165 | 254-4-66 | 219-6-99 | 3.1 s |
| 11 | qwen36-35b/gen-3 | 539 | 459-9-180 | 230-7-87 | 229-2-93 | 0.8 s |
| 12 | flint-11-40b/gen-1 | 521 | 448-10-190 | | | 3.5 s |
| 13 | qwen36-35b/gen-1 | 478 | 422-11-215 | | | 1.1 s |
| 14 | *minimax2 (baseline)* | *474* | 419-12-217 | | | |
| 15 | gemma4-31b/gen-1 | 468 | 415-12-221 | | | 0.3 s (77 timeouts) |
| 16 | qwen3-coder-30b/gen-2 | 463 | 415-6-227 | | | 0.1 s |
| 17 | gemma4-26b/gen-2 | 376 | 359-9-280 | | | 4.0 s |
| 18 | *positional (baseline)* | *284* | 297-14-337 | | | |
| 19 | flint-11-40b/gen-3 | 270 | 293-5-350 | | | 2.0 s |
| 20 | *reference (hand-written)* | *259* | 280-16-352 | | | |
| 21 | gemma4-12b/gen-3 | 234 | 269-6-373 | **259-2-63** | **10-4-310** | 0.6 s |
| 22 | ornith-15-35b/gen-1 | 233 | 267-9-372 | | | 4.3 s |
| 23 | gpt-oss-20b/gen-1 | 182 | 235-7-406 | | | 0.0 s |
| 24 | qwen35-9b/gen-3 | 124 | 195-12-441 | 135-5-184 | 60-7-257 | 0.0 s |
| 25 | laguna-xs-21-33b/gen-1 | 116 | 191-11-446 | | | 0.0 s |
| 26–30 | devstral/gen-2, ornith-35b/gen-3, qwen3-coder gen-3 and gen-1, glm/gen-1 | 31–66 | | | | |
| 31 | *greedy (baseline)* | *23* | | | | |
| 32–35 | gpt-oss/gen-3, gemma4-26b/gen-1, qwen35-9b/gen-2, gemma4-12b/gen-2 | 17–21 | | | | |
| 36 | *random (baseline)* | *0* | | | | |
| 37 | gemma4-12b/gen-1 | **−132** | 57-17-574 | | | 0.8 s |

"Slowest move (typical)" is the average, over a player's games, of its slowest move in each game.

By model (best / median): inkling 904 / 818 (2 players), gemma4:31b 615 / 598, gemma4:26b
773 / 376, flint 648 / 521, qwen3.6 564 / 539, gpt-oss 594 / 183, laguna 586 / 351,
qwen3-coder 463 / 63, ornith-35b 233 / 150, gemma4:12b 234 / 17, qwen3.5:9b 124 / 71,
devstral 66, glm 31.

- **Four LLM players finished above minimax4, and 12 above minimax2.** inkling-2-mini gen-2
  lost only 25 of 648 games. Against the reference ladder it was 90-0-0, including 18-0-0
  against minimax4.
- **The rating scale carried over between runs.** The baselines landed close to their
  first-run ratings: minimax4 634 (644 there), minimax2 474 (473), positional 284 (300),
  reference 259 (251). That's a good sign that ratings from the two runs can be compared.
- **Generations vary more than models.** Within a model, the best and worst generations are
  often far apart: gpt-oss 594 vs 21, qwen3-coder 463 vs 56, gemma4:26b 773 vs 20,
  gemma4:12b 234 vs −132. One generation per model would have been a poor sample. gemma4:31b
  and qwen3.6 were the most consistent.
- **Two colour bugs** (Black vs White records): gemma4-12b/gen-3 won 259 games as Black and 10
  as White, and qwen35-9b/gen-3 won 135 vs 60. glm/gen-1 (107 vs 32) shows the same pattern.

### Timeout replay

Every infraction in the tournament was a timeout: 144 games. As decided before the run, each
was played once more after the round robin, and a repeat timeout stands. **136 timed out
again, and 8 were cured.** See [TIMEOUT-REPLAY.md](tournaments/llm-niwot-v1/TIMEOUT-REPLAY.md).
The replay barely moved the ratings (gemma4-31b/gen-1 went from 464 to 468).

| player | replayed | timed out again |
|---|---|---|
| gemma4-31b/gen-1 | 80 | 77 |
| devstral-small-2-24b/gen-2 | 27 | 25 |
| ornith-15-35b/gen-3 | 19 | 18 |
| qwen36-35b/gen-1 | 13 | 13 |
| qwen36-35b/gen-2 | 2 | 2 |
| ornith-15-35b/gen-1 | 2 | 0 |

**Operational notes.** The conformance gate originally checked players one at a time on one
core, and the slow searchers took 10–15 minutes each. It now checks up to `concurrency`
players at once, and the gate took about 30 minutes. Resuming the tournament for the replay
first re-ran the gate. Two borderline devstral players flipped (gen-1 fail → pass, gen-2
pass → fail), which would have changed the field after all 11,988 games. That attempt was
stopped before any game was played, and resumed tournaments now keep each player's stored
verdict when its sha256 is unchanged.

## Why they played as they did: a look at the code

The checks below were run against the archived `player.py` files and the tournament's game
records. For comparison, the baselines minimax2 and minimax4 search 2 or 4 plies with a
standard square-weight table (corners +100, X-squares b2/g2/b7/g7 −50, C-squares −20)
plus 5 × mobility, and score the end of the game exactly.

**inkling-2-mini gen-2 (904): the textbook design, done right.** Negamax with alpha-beta,
iterative deepening up to 12 plies, a transposition table, root move ordering by square
weight, and a time budget of 55% of the limit (2.75 s). The clock is checked every 256 nodes,
so the budget really holds: its slowest move in 648 games was 2.78 s. The evaluation is the
standard one: a full 8×8 weight table (corners 120, X-squares −8, C-squares −25), mobility ×
10, discs × 2, and exact disc difference at the end of the game. A pass costs no depth, and
any exception falls back to a greedy move. None of this is unusual; the point is that every
part is correct.

**gemma4:26b gen-3 (773): deep search with a thin evaluation.** It uses iterative deepening to a
time limit of 80% of the move limit (4.0 s), so it searches as deep as the clock allows,
deeper than any fixed-depth player. The evaluation is simple: discs +1, corners ±15, X-squares
∓10, mobility × 5. The root searches each move with a full window, which wastes some pruning.
It ran within 0.7 s of the limit on every move but never timed out in 648 games.

**gemma4:31b gen-1 vs gen-2/gen-3 (468 vs 615/598): same model, same plan, one line in a
different place.** All three search a fixed 4 plies in about 0.3 s. gen-2 and gen-3 check
`depth == 0` before handling a pass. gen-1 handles the pass first and recurses with
`depth - 1`, so a pass at a leaf drives the depth negative, and from there `depth == 0` is
never true again: the search has no depth limit. It plays normally until that happens, then
runs into the 5 s limit: 80 timeouts, 77 of which repeated on replay. gen-1 had to pass the
same gate as gen-2 and gen-3, and the gate never reached a position that triggered it.

**ornith-1.5:35b gen-3 (66): a clock that is almost never read.** A bitboard negamax with a
transposition table and iterative deepening to a 3.8 s deadline. But it reads the clock only
when `nodes & 0x3FFFF == 0`, once every 262,144 nodes, and it searches only about 10,000–13,000
nodes a second, so the first check comes after 20 s or more. Most moves are quick only because
the search stops once the score looks decided. On the positions where it timed out it took
5.3 s, 6.8 s and more than 20 s. That gives 19 timeouts, 18 repeated.

**gemma4:12b gen-3 (234): plays for the wrong side as White.** Its `evaluate()` always scores
from Black's point of view (Black's discs, corners and mobility minus White's), and the search
maximizes that whenever it is the root player's turn. As Black that is right. As White it
searches 5 plies to find the move that is **best for Black**: 259-2-63 as Black, 10-4-310 as
White. It also rewards X-squares (+10). qwen35-9b/gen-3 and glm/gen-1 have related colour
faults: qwen35 starts White's `best_score` at +∞ and keeps a move only if `score >
best_score`, so as White it always plays its first legal move. glm/gen-1's evaluation is
"positive = good for player to move" according to its docstring, but it computes Black minus
White.

**gemma4:12b gen-1 (−132, the only player below random): maximizes the opponent's score.** Its
5-ply search calls `evaluate_board(grid, player)` at the leaves, with the *leaf's* player to
move, but treats the result as being from the root player's point of view. With an odd depth,
the leaf player is the opponent, so for both colours it picks the moves that score best for
its opponent.

**Four players don't search at all.** gemma4-26b/gen-1, gpt-oss-20b/gen-3 and gemma4-12b/gen-2
return `legal_moves[0]`, the first legal move in board order. gpt-oss/gen-3 even has
`if len(legal) == 1: return legal[0]` followed by the same `return legal[0]`.
qwen35-9b/gen-2 plays its first legal move whenever more than 20 squares are empty (most of
the game) and searches only near the end. qwen3-coder/gen-3 takes a corner if it can, else
the first edge move, else the first move. All of these finished level with random and greedy
(17–63).

**What the checks measure.** Conformance (the self-test and the tournament gate) checks that
moves are legal, well-formed and on time; it doesn't check that the play is good. That is
why first-legal-move players, a player that plays for its opponent, and a player that
searches for the wrong colour all passed generation. A handful of "best move" positions in
the self-test (take the corner, avoid the X-square, find the winning endgame move, as Black
*and* as White) would have caught most of them. This matches what the first run found. The
timeouts also show the gate can't see every bug: gemma4-31b/gen-1's runaway search happens
only after a pass at a leaf of its search tree, which the gate's positions never produced.
