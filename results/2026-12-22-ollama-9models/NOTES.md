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

## Trial games

Added after the tournament (DESIGN.md D23), [TRIALS.md](TRIALS.md) gives every archived player
60 s of games against random and positional, alternating openings and colours, in the
tournament's container pinned to a full-speed core. It reproduces the tournament's picture in
a minute per player:

- ornith-pp15 gen-3 went 40-5-27 against random (a near coin-flip) and 4-68 against
  positional: its search doesn't work.
- gemma4 gen-1 lost 9 of 10 to positional: a weak search.
- gemma4 gen-2 won every game as Black and none as White against positional: the colour bug.
- gemma4 gen-3 was unbeaten against random and 4-0-2 against positional.
- The 14 players that failed generation broke a rule within their first few games (malformed
  responses, illegal moves, timeouts), and mimo-pp15 gen-1 did not start.

60 s gives the searching players only 9 to 21 games, which is enough to separate working from
broken searches but not to rank players that are close; the tournament does that.

## Why they played as they did: a look at the code

All four players use the same plan: a legal-move generator, a minimax search with alpha-beta
pruning, and a hand-written evaluation. The differences in strength come from bugs in the
search and from how much Othello knowledge the evaluation holds. The checks below were run
against the archived `player.py` files and the full tournament's game records; for comparison,
the minimax2/minimax4 baselines search 2 or 4 plies with a standard square-weight table
(corners +100, X-squares b2/g2/b7/g7 −50, C-squares −20) plus 5 × mobility, and score the
end of the game exactly.

**gemma4 gen-3 (394): correct search, naive evaluation.** The rules engine and the search
are correct and symmetric, so it plays equally well with either colour (57-24 as Black, 55-26
as White). It searches a fixed 5 plies, deeper than minimax2, but its evaluation is mostly the
disc count: corners are worth only +10, mobility only 0.5 per move, and the squares next to
the corners are *rewarded* (+3) where they should be penalised. So it chases discs and gives
away corners: 10% of its moves are X-squares, against 2 to 4% for minimax2. Depth makes up
for some of that, which is why it finished above positional but below minimax2. There is no
clock: depth 5 is fixed (slowest move 2.5 s here), and a side that must pass is scored ±∞
instead of passing.

**gemma4 gen-2 (353): the best evaluation, but only for Black.** Its evaluation is the most
knowledgeable of the four: corners +100, X-squares −20, mobility × 20, a penalty for discs
next to an opponent disc (a rough frontier measure) and the disc count, searched 5 plies deep
with a time check. As Black that is the strongest player in the field: it beat minimax4 in 6
of 9 games and minimax2 and gen-3 in 9 of 9. As White it won none of those games, because of
one comparison: `best_score` starts at −∞ and White keeps a move only when `score <
best_score`, which never happens. So White never uses its search at all and plays the first
move of a list sorted corners first, then **X-squares**, then the rest: 12.0% of its White
moves are X-squares, against 4.3% as Black. Fixing that comparison would very likely make it
the strongest generated player. The file also holds three abandoned search functions with the
model's reasoning in comments ("Wait, the move_scores were calculated with depth 1..."), and a
depth-1 pre-scoring pass whose result is computed and then thrown away.

**gemma4 gen-1 (−12): a search that corrupts its own board.** `apply_move` changes the board
it is called on and returns it, and the copy (`OthelloBoard(...)`) is taken only afterwards.
So during the search each candidate move is tried on a board that still holds the stones of
the candidates tried before it, at the root and at every level below. Its choice differs from
the same code with that one bug fixed in 39 of 60 midgame positions. The evaluation would not
have helped much: its square table scores X- and C-squares as *good* (+10, +20) and ignores
mobility, which it computes but never uses. It also returns `legal_moves[0]` whenever the
assisted track supplies the list.

**ornith-1.5:9b gen-3 with recommended settings (−24): an ambitious search that never runs.**
On paper it is the most advanced design: negamax with alpha-beta, iterative deepening to 12
plies, a deadline, and a transposition table keyed on all 8 board symmetries. In practice
every search raises a `TypeError` within microseconds: `apply()` assigns into a string
(`bd[row][col] = player`), and the evaluation indexes a flat 64-entry tuple as `EDGE[r][c]`
(the deadline is also wrong: milliseconds added to a time in seconds). A catch-all `except`
around the whole move choice then returns the first legal move in board order. In 100 of 100
positions from the tournament it played exactly that move, which is why it plays at the level
of random and its slowest move took 172 ms.

**What the conformance check does and doesn't measure.** The self-test and the tournament
gate check that every move is legal, well-formed and on time; they don't check that the search
works. Bugs that keep moves legal survive them, and so do all four above. ornith's catch-all
fallback turned a player whose search always crashes into one that passes every check. A
self-test that asked for the obviously best move in a few positions (take a corner, avoid an
X-square, find the winning endgame move) would have caught gen-1, gen-2's White side and
ornith.
