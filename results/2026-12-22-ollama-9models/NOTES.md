# Notes on this run

Hand-written observations to go with the generated [README.md](README.md). The data behind
every claim is in [generations.csv](generations.csv) and in each generation's
`players/<slug>/gen-<n>/generation.json`.

## Two conditions

- **As packaged** (`configs/models.yaml`): 9 models x 3 generations, using each model's Ollama
  defaults. Run 2026-12-22 10:47 to 2026-12-23 00:25.
- **Recommended settings** (`configs/models-rerun.yaml`, slugs ending `-pp15`): mimo-v2.6:9b and
  ornith-1.5:9b again, with `presence_penalty: 1.5` (the value Ollama ships for qwen3.5, the
  same architecture) and at most 16,384 output tokens per response, thinking included. Prompt,
  spec, template, time budget and feedback turns are unchanged. Run 2026-12-23 05:25 to 11:28.

## Findings

1. **Only gemma4:12b passed reliably: 3 of 3**, in 16 to 22 minutes, using well under half
   its hour. It ran the self-test early and kept improving after the first pass.
2. **Small models couldn't drive the agent at all.** phi4-mini, llama3.2:3b and both
   qwen2.5-coder sizes printed tool calls as text (`{"name": "write", ...}`) or pasted code
   into the chat instead of calling tools, so nothing (or only fragments) reached `player.py`.
   Each used up its three feedback turns in 1 to 6 minutes. phi4-mini's first generation
   answered "I'm sorry, but I can't assist with that."
3. **qwen3.5 (4b and 9b) used the tools well but never got the move rules right.** All 6
   generations worked the full hour (up to 125 steps and 11 self-tests in one run) and ended
   with illegal moves, TypeErrors or timeouts.
4. **mimo and ornith stalled as packaged.** 5 of their 6 generations ended in a single
   response that ran 30 minutes until opencode gave up waiting (likely runaway thinking). mimo
   ships `presence_penalty 0`, and ornith sets no sampling parameters.
5. **With the recommended settings, the stalls changed:**
   - **mimo** no longer stalled: all 3 generations worked the full hour (23 to 53 steps,
     31k to 39k tokens) but left broken code (a startup crash, an `IndexError` on every move,
     unpacking errors). It mostly tested with its own throwaway scripts and barely ran the
     conformance self-test, so it never saw the report that would have shown the bugs.
   - **ornith** still produced runaway responses, now ended by the cap (one response hit
     exactly 16,384 tokens), but it got far enough to write code in all 3 generations, and
     **gen-3 passed** (`passed_after_timeout`: its last self-tests passed, and the file left
     at the deadline passed the full check). Gens 1 and 2 returned `{"move": None}` for every
     position.

   So sampling settings decided whether these two models could work at all, which matters
   for any comparison that uses Ollama defaults.

## Speed

Output speed is set by memory bandwidth: model size x tokens/s comes out at about 55 to 70
GB/s for nearly every model on this machine (memory shared by CPU and GPU on a 128-bit bus). gemma4:12b is
the exception, at about 19 tok/s from an 8 GB file, so it must read far less than its whole
file per token. At about 9 to 12 tok/s for the 9B models, one 16,384-token response takes
roughly 25 minutes of the 60-minute budget.

## Tournament results

The 4 players that passed generation (gemma4 gens 1 to 3, ornith-pp15 gen-3) played the
reference ladder in two tournaments, both archived under [tournaments/](tournaments/)
(standings, every game, players and environment):

- [llm-v1-passed](tournaments/llm-v1-passed/standings.txt): the full tournament
  (`configs/llm-tournament-passed.yaml`), 10 players, 9 openings x 2 colours, 810 games.
- [llm-preview-passed](tournaments/llm-preview-passed/standings.txt): the preview
  (`configs/llm-preview-passed.yaml`), standard start only, 90 games. Its ratings bunch into
  equal values because deterministic players repeat the same game; use the full tournament.

Full tournament (Bradley-Terry on the Elo scale, random = 0; 162 games each):

| # | player | rating | W-D-L | avg disc margin |
|---|---|---|---|---|
| 1 | minimax4 (baseline) | 644 | 148-2-12 | +25.5 |
| 2 | minimax2 (baseline) | 473 | 125-1-36 | +13.3 |
| 3 | **gemma4-12b/gen-3** | **394** | 112-0-50 | +18.5 |
| 4 | **gemma4-12b/gen-2** | **353** | 104-1-57 | +11.8 |
| 5 | positional (baseline) | 300 | 93-3-66 | +3.6 |
| 6 | reference (hand-written) | 251 | 84-2-76 | −0.4 |
| 7 | random (baseline) | 0 | 37-3-122 | −15.8 |
| 8 | **gemma4-12b/gen-1** | **−12** | 35-3-124 | −18.4 |
| 9 | **ornith-15-9b-pp15/gen-3** | **−24** | 33-3-126 | −18.7 |
| 10 | greedy (baseline) | −52 | 30-0-132 | −19.4 |

By model (best / median of its generations): gemma4-12b 394 / 353; ornith-15-9b-pp15 −24 / −24
(its only passing generation). Every other model has no player.

- gemma4 gen-2 and gen-3 play between positional and minimax2. gen-3 searches to a fixed depth
  with no clock (slowest move 2.5 s here, within the 5 s limit). gen-2 has a colour bug: 75-6
  as Black but 29-51 as White (its search window is inverted for White), and its slowest move
  took 4.5 s, close to the limit.
- gemma4 gen-1 and ornith-pp15 gen-3 are legal but weak: level with random and greedy. gen-1's
  square weights are backwards (X- and C-squares scored as good).
- No player broke a rule or ran out of time in either tournament.

**Replayed games.** In the first pass of the full tournament, 8 games (gemma4 gen-2 vs
positional x 7, gemma4 gen-3 vs positional x 1) ended as "crash" within the same 4 seconds.
They were caused by the operator, not the players: a test suite run at the same time started
its own Docker tournament, whose container cleanup removed every player container on the
machine, including the live ones. The 8 games were removed and replayed (all 810 games now
ended normally), and cleanup now only removes a run's own containers and those of dead
processes. Before the replay gen-2 was rated 321 and gen-3 388.

Both tournaments' `tournament.json` also corrects `core_max_khz`: as recorded it listed the
game master's own (3.5 GHz) cores instead of the game cores (5.09 GHz), a reporting bug since
fixed; the games themselves ran on the fast cores.
