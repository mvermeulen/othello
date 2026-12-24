# Othello Player Specification: Player Protocol v1

You are writing an **Othello player**: a small HTTP server that receives a board position and replies with a move.
Your player will play a tournament against players written by other authors.

**Your goal: write a correct player that wins as many games as possible.**

Read the whole document before you start.

---

## 1. Deliverable

- One file, **`player.py`**, in the current directory. Start from the provided template (`player.py` already contains the HTTP plumbing).
- **Python 3.14, standard library only.** You may not install or import any third-party packages (no numpy, no flask, ...).
- The server must listen on the TCP port given in the **`PORT` environment variable**, on all interfaces (`0.0.0.0`).
- It must be ready to answer `GET /health` within **10 seconds** of starting.
- It must not use the network apart from serving requests, and must not read or write files outside its own directory.
- Set `PLAYER_NAME` and `AUTHOR_MODEL` in the template to your player's name and your model name.

## 2. The game: Othello rules

- The board is **8×8**. Squares are named with a **column letter `a`–`h`** and a **row number `1`–`8`**, so `a1` is the **top-left** corner and `h8` is the bottom-right.
- There are two colours, **`B`** (black) and **`W`** (white). **Black moves first.**
- Start position: white on **d4** and **e5**, black on **e4** and **d5**.
- **A legal move** places a disc of your colour on an **empty** square so that, in at least one of the **8 directions** (horizontal, vertical, diagonal), there is a contiguous line of **one or more opponent discs** immediately next to the square, ending in **one of your own discs**.
- **Flipping:** after the move, every opponent disc in every such bracketed line is flipped to your colour. All directions are checked; one move can flip lines in several directions.
- Lines stop at the board edge. They do **not** continue onto the next row or wrap around the board.
- An empty square breaks a line.
- If a player has **no legal move**, they pass. **The game master handles passes for you: you will only be asked to move when you have at least one legal move.**
- The game ends when neither player can move. **The player with more discs wins.**

## 3. Board encoding

A board is a JSON array of **8 strings of 8 characters**. Each character is `B`, `W` or `.` (empty).

- `board[0]` is **row 1**, and `board[7]` is row 8.
- `board[r][c]` is the square `"abcdefgh"[c] + str(r + 1)`. Example: `board[2][3]` is `d3`.

The start position:

```
board[0]  "........"   row 1
board[1]  "........"   row 2
board[2]  "........"   row 3
board[3]  "...WB..."   row 4   (d4 = W, e4 = B)
board[4]  "...BW..."   row 5   (d5 = B, e5 = W)
board[5]  "........"   row 6
board[6]  "........"   row 7
board[7]  "........"   row 8
           abcdefgh
```

Black's legal moves in the start position are **d3, c4, f5, e6**.

## 4. HTTP API

All requests and responses are JSON (`Content-Type: application/json`).

### `GET /health`
Respond `200` with `{"ok": true}` when ready.

### `GET /info`
```json
{"name": "my-player", "version": "1.0", "author_model": "your-model-name", "protocol": 1}
```

### `POST /move`
Request:
```json
{
  "protocol": 1,
  "game_id": "t12-m034",
  "board": ["........", "........", "........", "...WB...", "...BW...", "........", "........", "........"],
  "to_move": "B",
  "move_number": 1,
  "history": [],
  "time_per_move_ms": 5000
}
```

| Field | Meaning |
|---|---|
| `board` | The current position (§3). **This is authoritative.** |
| `to_move` | The colour you are playing **for this request**: `"B"` or `"W"`. |
| `history` | Moves played so far, e.g. `["d3", "c5", "pass", "f4"]`. For information only; you do not need it. |
| `move_number` | `len(history) + 1`. |
| `time_per_move_ms` | Your time limit for this response. |
| `legal_moves` | **Optional and usually absent.** In some tournaments it lists the legal moves. **Your player must work correctly without it.** |

Response:
```json
{"move": "d3"}
```
`move` is the square name: a lowercase letter followed by a digit. You may add a `"debug"` object (e.g. your evaluation score); it is displayed but ignored.

### `POST /game_over` (informational)
```json
{"game_id": "t12-m034", "result": "B", "score": {"B": 40, "W": 24}, "termination": "normal"}
```
Respond `200`. You may ignore it.

### Requirements
- **Stateless:** each `/move` request contains the full position. Do not rely on remembering earlier requests, because requests from different games can arrive in any order.
- **Concurrent:** several requests (for different games) may arrive at the same time. The template's `ThreadingHTTPServer` already handles this.
- **Ignore unknown fields:** future versions may add fields to the request.

## 5. How you lose

Any one of these **loses the game immediately**. The opponent is also credited with all empty squares.

| Infraction | Example |
|---|---|
| **Illegal move** | An occupied square, a square that flips nothing, `"pass"`, or something that is not a square |
| **Timeout** | No response within `time_per_move_ms` (5000 ms) |
| **Bad response** | Not JSON, missing `"move"`, or an HTTP error status (retried once, then a loss) |
| **Crash** | Server not reachable |

Correctness matters more than strength: a strong player that makes one illegal move loses that game.
Leave yourself a safety margin on time; aim for well under 5 seconds.

## 6. Scoring

Players play a round-robin tournament: every pair plays from several opening positions, once with each colour.
They are ranked by games won and by a rating. Infractions are reported separately.

Some ideas for playing well:
- **Corners** (a1, h1, a8, h8) can never be flipped and are very valuable.
- Squares diagonally next to an empty corner (b2, g2, b7, g7) usually give the corner to your opponent.
- **Mobility** (having more legal moves than your opponent) matters more than disc count in the middle of the game.
- A search that looks several moves ahead (minimax with alpha-beta pruning) beats a single-move heuristic, provided it stays within the time limit.

## 7. Testing your player

A conformance self-test checks the API, the rules (including tricky edge cases) and the response time:

```bash
arena conformance .            # from the directory containing player.py (fast)
arena conformance . --full     # additionally plays 4 complete games (can take a few minutes)
```

It prints one line per check and ends with `RESULT: PASS` or `RESULT: FAIL`.
Your player must pass the full test to enter the tournament. You can also run it by hand:

```bash
PORT=8080 python3 player.py &
curl -s localhost:8080/health
curl -s -X POST localhost:8080/move -H 'Content-Type: application/json' \
  -d '{"board":["........","........","........","...WB...","...BW...","........","........","........"],"to_move":"B"}'
```
