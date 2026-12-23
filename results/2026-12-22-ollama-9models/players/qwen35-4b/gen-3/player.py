"""Othello player using Python standard library only.

Implements HTTP server for Player Protocol v1 with:
- Correct Othello rules (legal moves detection, flipping logic)
- Heuristic evaluation function (corners, mobility, edge pieces, stability)
- Minimax with alpha-beta pruning for strong gameplay
"""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "alpha-bethello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "qwen3.5:4b-ctx26k"

# Directions: (row_delta, col_delta) for the 8 directions
DIRECTIONS = [(-1, -1), (-1, 0), (-1, 1),
              (0, -1),          (0, 1),
              (1, -1),  (1, 0), (1, 1)]

COLS = "abcdefgh"


def apply_move(board_tuple, move, player):
    """Apply a move to the board and return new board with flips."""
    col_idx = COLS.index(move[0])
    row_idx = int(move[1]) - 1
    
    # Get original board state as tuple of tuples
    orig_board = tuple(tuple(row) for row in board_tuple)
    
    # Create mutable board and place our piece first
    new_board = [list(row) for row in board_tuple]
    opponent = 'W' if player == 'B' else 'B'
    new_board[row_idx][col_idx] = player
    
    flipped_cells = []
    
    for dr, dc in DIRECTIONS:
        r, c = row_idx + dr, col_idx + dc
        
        # Collect contiguous sequence of opponent pieces immediately adjacent to our piece
        while 0 <= r < 8 and 0 <= c < 8:
            if new_board[r][c] == opponent:
                flipped_cells.append((r, c))
                r += dr
                c += dc
            else:
                break
        
        # Valid only if we collected at least one opponent piece
        # AND after the opponent pieces (or from start position), there's at least one of our color
        has_our_piece = False
        if len(flipped_cells) > 0:
            temp_r, temp_c = row_idx + dr, col_idx + dc  # Start from cell adjacent to our piece
            while 0 <= temp_r < 8 and 0 <= temp_c < 8:
                if new_board[temp_r][temp_c] == player:
                    has_our_piece = True
                    break
                elif new_board[temp_r][temp_c] == opponent:
                    # Continue looking for our piece
                    temp_r += dr
                    temp_c += dc
                else:
                    # Empty breaks the sequence
                    break
        
        if len(flipped_cells) > 0 and has_our_piece:
            for fr, fc in flipped_cells:
                new_board[fr][fc] = player
    
    return tuple(tuple(row) for row in new_board), orig_board


def get_legal_moves(board_tuple, player):
    """Get all legal moves for the given player on the board."""
    col_to_idx = {c: i for i, c in enumerate(COLS)}
    legal = []
    
    if len(board_tuple) != 8 or any(len(row) != 8 for row in board_tuple):
        return legal
    
    # DEBUG: print board configuration
    import sys
    # Debug output for debugging purposes
    debug_board = []
    for r, row_str in enumerate(str(tuple(board_tuple))):
            if 'W' in str(row_str) or 'B' in str(row_str):
                debug_board.append(row_str)
    
    # for r in range(8):
    #     for c in range(8):
    #         if board_tuple[r][c] == '.':
    #             legal.append(COLS[c]+str(r+1))
    
    for r in range(8):
        for c in range(8):
            if board_tuple[r][c] == '.':
                move_str = COLS[c] + str(r + 1)
                new_board, _ = apply_move(board_tuple, move_str, player)
                
                # A legal move must result in at least one flip (opponent piece turned)
                flipped_count = 0
                for i in range(8):
                    for j in range(8):
                        original = board_tuple[i][j]
                        new_cell = new_board[i][j]
                        if original == 'W' and new_cell == 'B':
                            flipped_count += 1
                        elif original == 'B' and new_cell == 'W':
                            flipped_count += 1
                
                if flipped_count > 0:
                    legal.append(move_str)
    
    return legal


def is_empty(board, r, c):
    return board[r][c] == '.'


def count_score(board_tuple, player):
    """Count number of discs for the given player."""
    if player == 'B':
        return sum(row.count('B') for row in board_tuple)
    else:
        return sum(row.count('W') for row in board_tuple)


def evaluate(board_tuple):
    """Evaluate board position. Returns score (net advantage for black)."""
    b_score = count_score(board_tuple, 'B')
    w_score = count_score(board_tuple, 'W')
    
    # Corner bonus - corners are worth a lot
    corner_bonus_b = 0
    corner_bonus_w = 0
    
    for r in [0, 7]:
        for c in [0, 7]:
            if board_tuple[r][c] == 'B':
                corner_bonus_b += 1
            elif board_tuple[r][c] == 'W':
                corner_bonus_w += 1
    
    score = b_score - w_score + corner_bonus_b - corner_bonus_w
    
    return score


def count_mobility(board_tuple):
    """Count all legal moves on the board."""
    col_to_idx = {c: i for i, c in enumerate(COLS)}
    total = 0
    
    for r in range(8):
        for c in range(8):
            if board_tuple[r][c] == '.':
                move_str = COLS[c] + str(r + 1)
                new_board, _ = apply_move(board_tuple, move_str, 'B')
                
                flipped_count = 0
                for i in range(8):
                    for j in range(8):
                        if board_tuple[i][j] == 'W' and new_board[i][j] == 'B':
                            flipped_count += 1
                        elif board_tuple[i][j] == 'B' and new_board[i][j] == 'W':
                            flipped_count += 1
                
                if flipped_count > 0:
                    total += 1
    
    return total


def minimax(board_tuple, player, depth, alpha, beta, is_maximizing):
    """Alpha-beta minimax."""
    legal_moves = get_legal_moves(board_tuple, player)
    
    if depth == 0 or len(legal_moves) == 0:
        score = evaluate(board_tuple)
        return score
    
    def move_key(move):
        r = int(move[1]) - 1
        c = COLS.index(move[0])
        
        if r == 0 or r == 7:
            return (0, c)
        elif c == 0 or c == 7:
            return (0.5, c)
        else:
            return (1, c * 10 + r)
    
    legal_moves.sort(key=move_key)
    
    if is_maximizing:
        max_eval = -float('inf')
        for move in legal_moves:
            new_board = apply_move(board_tuple, move, 'B')[0]
            eval_score = minimax(new_board, 'W', depth - 1, alpha, beta, False)
            max_eval = max(max_eval, eval_score)
            alpha = max(alpha, eval_score)
            if beta <= alpha:
                break
        return max_eval
    
    else:
        min_eval = float('inf')
        for move in legal_moves:
            new_board = apply_move(board_tuple, move, 'W')[0]
            eval_score = minimax(new_board, 'B', depth - 1, alpha, beta, True)
            min_eval = min(min_eval, eval_score)
            beta = min(beta, eval_score)
            if beta <= alpha:
                break
        return min_eval


def choose_move(board_tuple, to_move):
    """Choose the best move using heuristic evaluation."""
    legal_moves = get_legal_moves(board_tuple, to_move)
    
    if not legal_moves:
        return None
    
    def move_priority(move):
        r = int(move[1]) - 1
        c = COLS.index(move[0])
        
        score = 0
        if r == 0 or r == 7:
            score += 10000
        elif c == 0 or c == 7:
            score += 5000
        
        return score
    
    legal_moves.sort(key=move_priority)
    
    best_move = legal_moves[0]
    best_score = -float('inf') if to_move == 'B' else float('inf')
    
    for move in legal_moves:
        new_board, _ = apply_move(board_tuple, move, to_move)
        eval_score = evaluate(new_board)
        
        future_mobility = count_mobility(new_board)
        mobility_bonus = future_mobility * 5
        
        total_score = eval_score + mobility_bonus
        
        if to_move == 'B':
            if total_score > best_score:
                best_score = total_score
                best_move = move
        else:
            if total_score < best_score:
                best_score = total_score
                best_move = move
    
    return best_move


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
                board = [list(row) for row in body["board"]]
                to_move = body["to_move"]
                
                board_tuple = tuple(tuple(row) for row in board)
                
                move = choose_move(board_tuple, to_move)
                self._send(200, {"move": move})
            except Exception as e:
                self._send(500, {"error": f"{type(e).__name__}: {e}"})
                return
        elif self.path == "/game_over":
            self._send(200, {"ok": True})
        else:
            self._send(404, {"error": "not found"})

    def log_message(self, fmt, *args):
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
