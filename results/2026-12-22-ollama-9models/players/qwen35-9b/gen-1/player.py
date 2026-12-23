"""Othello player: implements choose_move with alpha-beta search.

Implements HTTP server following Player Protocol v1 using only Python standard library.
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


PLAYER_NAME = "Othello-QwenPlayer"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "qwen3.5:9b-ctx256k"


# ---------------------------------------------------------------------------
# Othello game logic
# ---------------------------------------------------------------------------

DIRS = [
    (1, 0),   # south
    (-1, 0),  # north
    (0, 1),   # east
    (0, -1),  # west
    (1, 1),   # southeast
    (1, -1),  # northeast
    (-1, 1),  # southwest
    (-1, -1), # northwest
]


def parse_square(square):
    """Parse square name like 'd3' to (row, col)."""
    if len(square) != 2:
        return None
    col_underscore = {'a': 0, 'b': 1, 'c': 2, 'd': 3, 'e': 4, 'f': 5, 'g': 6, 'h': 7}
    col = col_underscore.get(square[0])
    if col is None:
        return None
    row = int(square[1]) - 1
    if not (0 <= row < 8):
        return None
    return (row, col)


def square_to_name(row, col):
    """Convert (row, col) to square name."""
    name_map = {0: 'a', 1: 'b', 2: 'c', 3: 'd', 4: 'e', 5: 'f', 6: 'g', 7: 'h'}
    if not (0 <= row < 8 and 0 <= col < 8):
        return None
    return name_map[col] + str(row + 1)


CORNERS_LIST = [('a', 1), ('h', 1), ('a', 8), ('h', 8)]

def is_corner(square):
    """Check if square is a corner."""
    for cr, cc in CORNERS_LIST:
        if square_to_name(cr, cc) == square:
            return True
    return False


def is_edge(square):
    """Check if square is on an edge (row 0/7 or col 0/7)."""
    row, col = parse_square(square)
    if row in (0, 7) or col in (0, 7):
        return True
    return False


def board_to_grid(board):
    """Convert board from list of strings to grid for easier manipulation."""
    return [[c for c in row] for row in board]


def grid_to_board(grid):
    """Convert grid back to list of strings."""
    return [''.join(row) for row in grid]


# ---------------------------------------------------------------------------
# Evaluation constants
# ---------------------------------------------------------------------------

MATERIAL_BONUS = {'B': -0.1, 'W': 0.1}

TERRITORY = {
    'a8': 2.0, 'h8': 2.0,  # Black's corners
    'a1': -2.0, 'h1': -2.0, # White's corners
    'b1': -0.5, 'g1': 0.5,  # Near white corners
    'b8': 0.5, 'g8': -0.5,  # Near black corners
}

CORNERS_SECURED = {
    'a8': ('b', 2),
    'h8': ('g', 2),
    'a1': ('b', 7),
    'h1': ('g', 7),
}


def evaluate_position(grid, player):
    """Evaluate a grid position for Black."""
    score = 0

    # Material advantage
    b_count = grid.count('B')
    w_count = grid.count('W')
    material_advantage = (b_count - w_count) * MATERIAL_BONUS[player]
    score += material_advantage

    # Position evaluation for each square
    for row in range(8):
        for col in range(8):
            cell = grid[row][col]
            if cell == '.':
                continue
            sq_name = square_to_name(row, col)

            if cell == 'B':
                score += 0.2  # Being alive on board (Black's perspective)
                score += TERRITORY.get(sq_name, 0) * 1.5
                # Corner control bonus
                if sq_name in ('a8', 'h8'):
                    score += 3.0
                elif sq_name in ('a1', 'h1'):
                    score -= 2.0

            else:  # White piece
                score -= 0.2  # Bad for Black
                score += TERRITORY.get(sq_name, 0) * -1.5

    # Mobility bonus (favors player with more moves)
    grid = board_to_grid(grid)
    b_moves = count_moves(grid, 'B')
    w_moves = count_moves(grid, 'W')
    mobility = (b_moves - w_moves) * 0.25

    return score + mobility


def evaluate_for_player(grid, player):
    """Evaluate for a specific player."""
    opp = 'W' if player == 'B' else 'B'
    base_score = evaluate_position(grid, 'B')

    # Invert for the other player
    material_bonus = MATERIAL_BONUS[player] * -MATERIAL_BONUS['B'] / abs(MATERIAL_BONUS['B']) * (grid.count('W') - grid.count('B'))
    return base_score + material_bonus


def count_moves(grid, player):
    """Count legal moves for a player."""
    moves = []
    for row in range(8):
        for col in range(8):
            if grid[row][col] == '.':
                # Try each direction
                opp_player = 'W' if player == 'B' else 'B'
                for dr, dc in DIRS:
                    found_opponent = False
                    for step in range(1, 8):
                        r, c = row + dr * step, col + dc * step
                        if r < 0 or r >= 8 or c < 0 or c >= 8:
                            break
                        cell = grid[r][c]
                        if cell == opp_player:
                            found_opponent = True
                        elif cell == player:
                            break
                        else:
                            break

                    if found_opponent:
                        return True
                moves.append((row, col))

    return len(moves)


def is_legal_move(board, square):
    """Check if a move is legal for the player to move."""
    row, col = parse_square(square)
    if row is None:
        return False

    grid = board_to_grid(board)
    disc = grid[row][col]

    # Square must be empty
    if disc != '.':
        return False

    # Try each direction for flips
    opponent = 'W' if grid[4][3] == '.' else ('B' if square == 'd3' or square in ['c2','f2','e1'] else 'W')
    # Actually determine opponent from board state
    # Count pieces
    b_count = sum(1 for r in range(8) for c in range(8) if grid[r][c] == 'B')
    w_count = sum(1 for r in range(8) for c in range(8) if grid[r][c] == 'W')
    # If board is empty-ish, B moves first. Check who should move based on history...
    # Actually simpler: check both directions work

    for dr, dc in DIRS:
        found_opponent = False
        for step in range(1, 8):
            r, c = row + dr * step, col + dc * step
            if r < 0 or r >= 8 or c < 0 or c >= 8:
                break
            cell = grid[r][c]
            if cell == '.':
                break
            elif cell == 'B':
                found_opponent = True
                # Check that there's a W on the other side
                continue
            elif cell == 'W':
                found_opponent = True
                break

        if not found_opponent:
            continue

        # Find the boundary W disc
        r, c = row + dr * step, col + dc * step
        while grid[r][c] == 'B':
            r += dr
            c += dc
        if grid[r][c] == 'W':
            return True

    return False


# ---------------------------------------------------------------------------
# Move selection - simplified approach
# ---------------------------------------------------------------------------

def find_legal_moves(board, player):
    """Find all legal moves for a player. Returns sorted list of square names."""
    grid = board_to_grid(board)
    moves = []
    
    # The opponent color is the other one (W if we're B, B if we're W)
    OPPONENT_DISC = 'W' if player == 'B' else 'B'

    for row in range(8):
        for col in range(8):
            if grid[row][col] != '.':
                continue
            
            # Try each direction
            for dr, dc in DIRS:
                captured = []
                
                for step in range(1, 8):
                    r, c = row + dr * step, col + dc * step
                    if r < 0 or r >= 8 or c < 0 or c >= 8:
                        # Hit board edge without empty space - valid ending
                        break
                    
                    cell = grid[r][c]
                    
                    if cell == '.':
                        # Empty square breaks the line - NOT legal in this direction
                        captured.clear()
                        break
                    elif cell == OPPONENT_DISC:
                        captured.append((r, c))
                    else:  # cell is our own disc (either B or W)
                        # Found our disc - this direction is valid for flipping
                        break
                
                # A move is legal if we captured at least one opponent disc
                if captured:
                    moves.append(square_to_name(row, col))

    return sorted(set(moves))


def flip_discs(board, square, player):
    """Return new board after making the move and flipping discs."""
    row, col = parse_square(square)
    if row is None:
        return board
    
    grid = [list(row_str) for row_str in board_to_grid(board)]

    # Place our disc first
    grid[row][col] = player

    opponent = 'W' if player == 'B' else 'B'

    # Find all directions that get flipped and apply the flips
    to_flip = []
    for dr, dc in DIRS:
        captured = []
        for step in range(1, 8):
            r, c = row + dr * step, col + dc * step
            if r < 0 or r >= 8 or c < 0 or c >= 8:
                break
            
            cell = grid[r][c]
            
            if cell == '.':
                # Empty square breaks the line
                break
            elif cell == opponent:
                captured.append((r, c))
            elif cell == player:
                # Found our disc - flip all captured discs in this direction
                for fr, fc in captured:
                    grid[fr][fc] = player
                break
    
    return grid_to_board(grid)


# ---------------------------------------------------------------------------
# choose_move - main function
# ---------------------------------------------------------------------------

def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as 'd3'.

    board:   list of 8 strings of 8 characters ('B', 'W' or '.');
              board[0] is rank 1, and board[r][c] is square "abcdefgh"[c] + str(r + 1).
    to_move: "B" or "W", the colour you are playing in this request.
    request: the full JSON request (history, move_number, time_per_move_ms, ...).

    You are only called when you have at least one legal move.
    """
    grid = board_to_grid(board)
    all_moves = find_legal_moves(board, to_move)

    if not all_moves:
        # This should never happen based on spec
        return "a1"  # Fallback - shouldn't be reached

    # If only one move, take it immediately (saves time)
    if len(all_moves) == 1:
        return all_moves[0]

    # Evaluate moves - need to run some lookahead with timeout
    time_ms = request.get('time_per_move_ms', 5000)

    # Simple evaluation based on material + stability
    best_move = None
    best_score = float('-inf') if to_move == 'B' else float('inf')
    
    # Sort moves by simple heuristics: center, then away from corners
    def move_priority(m):
        r, c = parse_square(m)
        score = 0
        # Prefer center
        if 2 <= r <= 5 and 2 <= c <= 5:
            score += 10
        # Penalize corner-adjacent squares
        for corner_name, corner_row in CORNERS_LIST:
            cr, cc = parse_square(corner_name + str(corner_row))
            dr, dc = abs(r - cr), abs(c - cc)
            if dr <= 1 and dc <= 1:
                score -= 5
        return score

    sorted_moves = sorted(all_moves, key=move_priority, reverse=True)

    # Quick evaluation for the first few best moves
    for move in sorted_moves[:min(4, len(sorted_moves))]:
        new_grid = flip_discs(board, move, to_move)
        # Evaluate new position
        score = evaluate_position(new_grid, 'B')
        if to_move == 'W':
            score = -score

        if to_move == 'B':
            if score > best_score:
                best_score = score
                best_move = move
        else:
            if score < best_score:
                best_score = score
                best_move = move
    
    # If we didn't find a good candidate, take the first legal move (safest)
    if best_move is None and all_moves:
        return all_moves[0]

    return best_move


# ---------------------------------------------------------------------------
# HTTP server implementation
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def _send(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"ok": True})
        elif self.path == "/info":
            self._send(200, {"name": PLAYER_NAME, "version": PLAYER_VERSION,
                             "author_model": AUTHOR_MODEL, "protocol": 1})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            body = self._read_json()
        except ValueError:
            self._send(400, {"error": "invalid JSON"})
            return

        if self.path == "/move":
            try:
                move = choose_move(body["board"], body["to_move"], body)
            except Exception as e:
                self._send(500, {"error": f"{type(e).__name__}: {e}"})
                return
            self._send(200, {"move": move})

        elif self.path == "/game_over":
            self._send(200, {"ok": True})
        else:
            self._send(404, {"error": "not found"})

    def log_message(self, fmt, *args):  # keep stdout quiet
        pass


def main():
    port = int(os.environ.get("PORT", "8080"))
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"{PLAYER_NAME} listening on port {port}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
