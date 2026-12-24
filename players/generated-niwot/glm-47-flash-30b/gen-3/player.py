"""Othello player: starter template.

Implements the HTTP side of Player Protocol v1 (see PLAYER_SPEC.md) using
only the Python standard library. Your job is to implement ``choose_move``.

Run locally:   PORT=8080 python player.py
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "OpenCode_Othello_Bot"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "glm-4.7-flash:latest-ctx198k"

# Board mapping
COLS = "abcdefgh"
ROWS = "12345678"

# Direction vectors (8 directions)
DIRECTIONS = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1)
]

# Corner squares
CORNERS = {"a1", "a8", "h1", "h8"}


def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3".

    board:   list of 8 strings of 8 characters ('B', 'W' or '.');
             board[0] is rank 1, and board[r][c] is square "abcdefgh"[c] + str(r + 1).
    to_move: "B" or "W", the colour you are playing in this request.
    request: the full JSON request (history, move_number, time_per_move_ms, ...).
              "legal_moves" MAY be present but is NOT guaranteed; do not rely on it.

    You are only called when you have at least one legal move.
    """
    # Early game: use opening strategy
    move_count = sum(row.count(to_move) for row in board) + sum(row.count("W" if to_move == "B" else "B") for row in board)

    # Check for start position (black's first move)
    if move_count <= 4 and board[0] == board[1] == board[2] == "........":
        if board[3] == "...WB..." and board[4] == "...BW...":
            # Return preferred opening move
            openings = {"d3", "c4", "e6", "f5"}
            for move in openings:
                if len(move) == 2 and move[0] in COLS and move[1] in ROWS:
                    col = COLS.index(move[0])
                    row = ROWS.index(move[1]) - 1
                    if 0 <= row < 8 and 0 <= col < 8 and board[row][col] == '.':
                        return move

    # Get all legal moves
    legal_moves = get_legal_moves(board, to_move)
    if not legal_moves:
        # This shouldn't happen per spec, but handle gracefully
        # Find any empty square that could be valid
        for row in range(8):
            for col in range(8):
                if board[row][col] == '.':
                    sq = COLS[col] + ROWS[row]
                    if len(sq) == 2 and sq[0] in COLS and sq[1] in ROWS:
                        # Check if this would be a legal move
                        if len(sq) == 2 and sq[0] in COLS and sq[1] in ROWS:
                            cr, cc = COLS.index(sq[0]), ROWS.index(sq[1]) - 1
                            if has_valid_neighbor(cr, cc, board, to_move):
                                return sq
        # Last resort: return first empty square found
        for row in range(8):
            for col in range(8):
                if board[row][col] == '.':
                    sq = COLS[col] + ROWS[row]
                    return sq
        # Absolutely no moves: return d3 as placeholder
        return "d3"

    # Evaluate all legal moves
    best_move = None
    best_score = -float('inf')
    opp_color = "W" if to_move == "B" else "B"

    for move in legal_moves:
        new_black, new_white = make_move(black_bits(board), white_bits(board), to_move, move)
        score = evaluate(board, new_black, new_white, to_move, opp_color, request)

        # Opening strategy
        if move_count <= 6 and score == best_score:
            opening_prefer = {"d3", "c4", "e6", "f5"}
            if move in opening_prefer:
                score += 10
            if best_move in opening_prefer:
                score -= 5

        if score > best_score or best_move is None:
            best_score = score
            best_move = move

    return best_move


def black_bits(board):
    """Helper to convert board to bitboard for black."""
    bits = 0
    for row in range(8):
        for col in range(8):
            if board[row][col] == "B":
                bits |= 1 << (row * 8 + col)
    return bits


def white_bits(board):
    """Helper to convert board to bitboard for white."""
    bits = 0
    for row in range(8):
        for col in range(8):
            if board[row][col] == "W":
                bits |= 1 << (row * 8 + col)
    return bits


def board_to_bits(board, black="B", white="W"):
    """Convert board to bitboard representation."""
    black_bits = 0
    white_bits = 0
    for row in range(8):
        for col in range(8):
            if board[row][col] == black:
                black_bits |= 1 << (row * 8 + col)
            elif board[row][col] == white:
                white_bits |= 1 << (row * 8 + col)
    return black_bits, white_bits


def bits_to_board(black, white, black_color="B", white_color="W"):
    """Convert bitboard to board array."""
    board = [["." for _ in range(8)] for _ in range(8)]
    for row in range(8):
        for col in range(8):
            idx = row * 8 + col
            if black & (1 << idx):
                board[row][col] = black_color
            elif white & (1 << idx):
                board[row][col] = white_color
    return board


def make_move(black, white, to_move, move):
    """Make a move and return new bitboards."""
    # Validate and parse move
    if len(move) != 2 or move[0] not in COLS or move[1] not in ROWS:
        raise ValueError(f"Invalid move format: {move}")

    col = COLS.index(move[0])
    row = ROWS.index(move[1]) - 1
    if not (0 <= row < 8 and 0 <= col < 8):
        raise ValueError(f"Move out of bounds: {move}")

    new_black = black
    new_white = white

    if to_move == "B":
        new_black |= 1 << (row * 8 + col)
        for dc, dr in DIRECTIONS:
            r, c = row + dr, col + dc
            flipped = 0
            while 0 <= c < 8 and 0 <= r < 8:
                if c == col and r == row:
                    break
                bit_pos = r * 8 + c
                if (new_black >> bit_pos) & 1:
                    new_black |= flipped
                    new_white &= ~flipped
                    break
                elif (new_white >> bit_pos) & 1:
                    flipped |= 1 << bit_pos
                else:
                    break
                r += dr
                c += dc
    else:
        new_white |= 1 << (row * 8 + col)
        for dc, dr in DIRECTIONS:
            r, c = row + dr, col + dc
            flipped = 0
            while 0 <= c < 8 and 0 <= r < 8:
                if c == col and r == row:
                    break
                bit_pos = r * 8 + c
                if (new_white >> bit_pos) & 1:
                    new_white |= flipped
                    new_black &= ~flipped
                    break
                elif (new_black >> bit_pos) & 1:
                    flipped |= 1 << bit_pos
                else:
                    break
                r += dr
                c += dc

    return new_black, new_white


def get_legal_moves(board, to_move):
    """Get list of all legal moves."""
    legal = []
    if to_move == "B":
        for row in range(8):
            for col in range(8):
                if board[row][col] == '.' and has_valid_neighbor(row, col, board, "B"):
                    legal.append(COLS[col] + ROWS[row])
    else:
        for row in range(8):
            for col in range(8):
                if board[row][col] == '.' and has_valid_neighbor(row, col, board, "W"):
                    legal.append(COLS[col] + ROWS[row])
    return legal


def has_valid_neighbor(row, col, board, to_move):
    """Check if placing at (row, col) brackets opponent discs."""
    opp = "W" if to_move == "B" else "B"
    for dc, dr in DIRECTIONS:
        r, c = row + dr, col + dc
        found_opp = False
        while 0 <= c < 8 and 0 <= r < 8:
            if board[r][c] == opp:
                found_opp = True
            elif board[r][c] == to_move:
                return found_opp
            else:
                break
            r += dr
            c += dc
    return False


def evaluate(board, black, white, to_move, opp_color, request):
    """Evaluate board position with pattern weights."""
    b_count = bin(black).count("1")
    w_count = bin(white).count("1")

    # Material difference
    material = 0
    if to_move == "B":
        material = b_count - w_count
    else:
        material = w_count - b_count

    # Corner control
    corner_score = 0
    for corner in CORNERS:
        col = COLS.index(corner[0])
        row = ROWS.index(corner[1]) - 1
        piece = board[row][col]
        if piece == to_move:
            corner_score += 100
        elif piece == opp_color:
            corner_score -= 100

    # Mobility
    my_moves = len(get_legal_moves(board, to_move))
    opp_moves = len(get_legal_moves(board, opp_color))
    mobility_score = 0
    if my_moves > 0:
        mobility_score = my_moves * 3 - opp_moves

    # X-squares (dangerous next to corners)
    x_squares = {"b2", "g2", "b7", "g7", "a3", "h3", "a6", "h6"}
    x_score = 0
    for sq in x_squares:
        col = COLS.index(sq[0])
        row = ROWS.index(sq[1]) - 1
        piece = board[row][col]
        if piece == to_move:
            x_score -= 20  # Don't take x-squares
        elif piece == opp_color:
            x_score += 20  # Avoid giving x-squares to opponent

    # Discs around corners (control squares next to corners)
    edge_score = 0
    for col in range(8):
        for row in range(8):
            if board[row][col] == to_move:
                # Check neighbors
                for dc, dr in [(-1,0), (1,0), (0,-1), (0,1), (-1,-1), (-1,1), (1,-1), (1,1)]:
                    nr, nc = row + dr, col + dc
                    if 0 <= nr < 8 and 0 <= nc < 8:
                        if (COLS[nc] + ROWS[nr + 1]) in CORNERS:
                            edge_score += 5

    total = material * 1
    total += corner_score * 4
    total += mobility_score * 2
    total += x_score
    total += edge_score * 0.5

    return total


def search_with_depth(black, white, to_move, opp_color, depth, alpha, beta, request, elapsed_time):
    """Minimax with alpha-beta pruning."""
    opp = "W" if to_move == "B" else "B"
    opp_black, opp_white = opp if to_move == "B" else black, opp if to_move == "B" else white

    if depth == 0:
        return evaluate(bits_to_board(black, white), black, white, to_move, opp_color, request)

    moves = get_legal_moves(bits_to_board(black, white), to_move)
    if not moves:
        # Check if opponent can move
        opp_moves = get_legal_moves(bits_to_board(black, white), opp)
        if not opp_moves:
            # Game over
            b_count = bin(black).count("1")
            w_count = bin(white).count("1")
            if to_move == "B":
                return b_count - w_count
            else:
                return w_count - b_count

    best_score = -float('inf')
    for move in moves:
        new_black, new_white = make_move(black, white, to_move, move)

        if to_move == "B":
            score = search_with_depth(new_black, new_white, opp, to_move, depth - 1, alpha, beta, request, elapsed_time)
        else:
            score = search_with_depth(new_white, new_black, opp, to_move, depth - 1, alpha, beta, request, elapsed_time)

        best_score = max(best_score, score)
        alpha = max(alpha, score)
        if beta <= alpha:
            break

    return best_score


def opening_move(board, to_move):
    """Return known opening move."""
    # Check if starting position (black's first move)
    if board[0] == board[1] == board[2] == "........":
        if board[3] == "...WB..." and board[4] == "...BW...":
            # Return preferred opening move
            preferred_openings = {"d3", "c4", "e6", "f5"}
            for move in preferred_openings:
                if len(move) == 2 and move[0] in COLS and move[1] in ROWS:
                    col = COLS.index(move[0])
                    row = ROWS.index(move[1]) - 1
                    if 0 <= row < 8 and 0 <= col < 8 and board[row][col] == '.':
                        return move

    # Look for early opening patterns
    move_count = sum(row.count(to_move) for row in board) + sum(row.count("W" if to_move == "B" else "B") for row in board)

    # After a few moves, prefer corner moves
    if move_count == 4:
        for row in range(8):
            for col in range(8):
                if board[row][col] == '.' and has_valid_neighbor(row, col, board, to_move):
                    sq = COLS[col] + ROWS[row]
                    if sq in CORNERS:
                        return sq

    # Fallback: return first legal move
    legal_moves = get_legal_moves(board, to_move)
    if legal_moves:
        return legal_moves[0]

    # Last resort
    return "d3"


# ---------------------------------------------------------------------------
# HTTP plumbing (you normally do not need to change anything below)
# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True  # avoids ~40 ms delayed-ACK stalls on keep-alive connections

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
            except Exception as e:  # report the error instead of hanging up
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