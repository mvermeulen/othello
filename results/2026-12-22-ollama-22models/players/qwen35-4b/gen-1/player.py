"""Othello player using alpha-beta minimax."""

import json
import os
import math
import sys
import random
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "qwen3.5-othello-player"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "qwen3.5:4b-ctx256k"

DIRECTIONS = [
    (0, 1), (0, -1), (1, 0), (-1, 0),
    (1, 1), (-1, -1), (-1, 1), (1, -1),
]

COLS = "abcdefgh"


def make_move(board, move, player):
    new_board = [list(row) for row in board]
    r, c = int(move[1]) - 1, ord(move[0]) - ord('a')
    new_board[r][c] = player
    opponent = 'W' if player == 'B' else 'B'
    
    for dr, dc in DIRECTIONS:
        nr, nc = r + dr, c + dc
        while 0 <= nr < 8 and 0 <= nc < 8 and new_board[nr][nc] == opponent:
            if not (0 <= nr + dr < 8 and 0 <= nc + dc < 8 and new_board[nr + dr][nc + dc] == player):
                break
            new_board[nr][nc] = player
            nr, nc = nr + dr, nc + dc
    
    return [''.join(row) for row in new_board]


def get_flipped_cells(board, move, player):
    r, c = int(move[1]) - 1, ord(move[0]) - ord('a')
    opponent = 'W' if player == 'B' else 'B'
    
    all_flipped = []
    for dr, dc in DIRECTIONS:
        nr, nc = r + dr, c + dc
        while 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == opponent:
            if not (0 <= nr + dr < 8 and 0 <= nc + dc < 8 and board[nr + dr][nc + dc] == player):
                break
            all_flipped.append((nr, nc))
            nr, nc = nr + dr, nc + dc
    
    return all_flipped


def is_legal(board, move, player):
    r, c = int(move[1]) - 1, ord(move[0]) - ord('a')
    if not (0 <= r < 8 and 0 <= c < 8):
        return False
    if board[r][c] != '.':
        return False
    if not get_flipped_cells(board, move, player):
        return False
    return True


def get_legal_moves(board, player):
    moves = []
    for r in range(8):
        for c in range(8):
            if is_legal(board, COLS[c] + str(r + 1), player):
                moves.append(COLS[c] + str(r + 1))
    return moves


def count_discs(board, player):
    count = 0
    for row in board:
        count += row.count(player)
    return count


def evaluate(board, player):
    black_pieces = count_discs(board, 'B')
    white_pieces = count_discs(board, 'W')
    
    if player == 'B':
        score = white_pieces - black_pieces
    else:
        score = black_pieces - white_pieces
    
    corners = [(0, 0), (0, 7), (7, 0), (7, 7)]
    for r, c in corners:
        if board[r][c] == player:
            score += 5
    
    legal = get_legal_moves(board, player)
    score += len(legal) * 2
    
    return score


def minimax(board, to_move, depth, alpha, beta):
    """Alpha-beta search returns (best_move_idx, value)."""
    if depth <= 0 or not get_legal_moves(board, to_move):
        return (0, evaluate(board, to_move))
    
    legal = get_legal_moves(board, to_move)
    
    # Check for terminal position - use heuristic when many pieces on board
    black_pieces = count_discs(board, 'B')
    white_pieces = count_discs(board, 'W')
    
    if len(legal) > 20 or max(black_pieces, white_pieces) > 25:
        return _heuristic_move(board, to_move), evaluate(board, to_move)
    
    is_max = (to_move == 'B')
    best_val = float('-inf') if is_max else float('inf')
    best_idx = 0
    
    for i, move in enumerate(legal):
        new_board = make_move(board, move, to_move)
        val = _minimax_recursive(new_board, 'W' if to_move == 'B' else 'B', depth - 1, alpha, beta)
        
        if is_max and val > best_val:
            best_val = val
            best_idx = i
        
        if not is_max and val < beta:
            break
    
    return (best_idx, best_val)


def _minimax_recursive(board, player, depth, alpha, beta):
    """Recursive minimax - returns just value."""
    legal = get_legal_moves(board, player)
    
    # No legal moves at any depth means terminal position
    if len(legal) == 0:
        return evaluate(board, player)
    
    if depth <= 0:
        return _heuristic_value(board, player)
    
    if len(legal) > 20:
        return _heuristic_value(board, player)
    
    is_max = (player == 'B')
    best_val = float('-inf') if is_max else float('inf')
    
    for move in legal:
        new_board = make_move(board, move, player)
        val = _minimax_recursive(new_board, 'W' if player == 'B' else 'B', depth - 1, alpha, beta)
        
        if is_max and val > best_val:
            best_val = val
        
        if not is_max and val < beta:
            break
    
    return best_val


def _heuristic_move(board, player):
    """Choose move by simple heuristic."""
    legal_moves = get_legal_moves(board, player)
    
    if not legal_moves:
        return None
    
    best_score = float('-inf')
    best_idx = 0
    
    for i, move in enumerate(legal_moves):
        r, c = int(move[1]) - 1, ord(move[0]) - ord('a')
        
        flips = len(get_flipped_cells(board, move, player))
        new_legal = get_legal_moves(make_move(board, move, player), 'W' if player == 'B' else 'B')
        
        score = flips * 3 + len(new_legal) - count_discs(board, 'W' if player == 'B' else 'B')
        
        if score > best_score:
            best_score = score
            best_idx = i
    
    return legal_moves[best_idx]


def _heuristic_value(board, player):
    """Heuristic evaluation value."""
    moves = get_legal_moves(board, player)
    
    if not moves:
        return evaluate(board, player)
    
    # Pick first move as fallback - heuristic doesn't need to be perfect
    r, c = int(moves[0][1]) - 1, ord(moves[0][0]) - ord('a')
    flips = len(get_flipped_cells(board, moves[0], player))
    
    # Evaluate from opponent's perspective after my move is made
    new_board = make_move(board, moves[0], player)
    opponent = 'W' if player == 'B' else 'B'
    
    return evaluate(new_board, opponent)


def choose_move(board, to_move, request):
    """Return the move to play using alpha-beta search."""
    time_limit_ms = int(request.get("time_per_move_ms", 5000))
    
    legal_moves = get_legal_moves(board, to_move)
    
    if not legal_moves:
        return None
    
    max_depth = min(3, max(2, int(time_limit_ms / 5000) + 1))
    
    print(f"DEBUG: board={board}, to_move={to_move}", file=sys.stderr)
    result_idx, _ = minimax(board, to_move, max_depth - 1, float('-inf'), float('inf'))
    
    print(f"DEBUG: result_idx={result_idx}, legal_moves={legal_moves}", file=sys.stderr)
    
    if result_idx is None or not isinstance(result_idx, int):
        # Fallback heuristic
        return _heuristic_move(board, to_move)
    
    return legal_moves[result_idx]


def main():
    """Main entry point."""
    port = int(os.environ.get("PORT", "8080"))
    
    def choose_move_with_timeout(board, to_move, request):
        """Choose a move with timeout, using the same logic as choose_move but without HTTP handling."""
        time_limit_ms = int(request.get("time_per_move_ms", 5000))
        
        legal_moves = get_legal_moves(board, to_move)
        
        if not legal_moves:
            return None
        
        max_depth = min(3, max(2, int(time_limit_ms / 5000) + 1))
        
        print(f"DEBUG timeout: board={board}, to_move={to_move}", file=sys.stderr)
        result_idx, _ = minimax(board, to_move, max_depth - 1, float('-inf'), float('inf'))
        
        print(f"DEBUG timeout: result_idx={result_idx}, legal_moves={legal_moves}", file=sys.stderr)
        
        if result_idx is None or not isinstance(result_idx, int):
            return _heuristic_move(board, to_move)
        
        return legal_moves[result_idx]
    
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        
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
            
            print(f"DEBUG HTTP: path={self.path}", file=sys.stderr)
            
            if self.path == "/move":
                try:
                    move = choose_move_with_timeout(body["board"], body["to_move"], body)
                    print(f"DEBUG: move={move}", file=sys.stderr)
                    
                    # When there are no legal moves, send null to indicate this
                    # Otherwise return the move as a string
                    self._send(200, {"move": move})
                except Exception as e:
                    import traceback
                    print(f"Exception: {e}", file=sys.stderr)
                    self._send(500, {"error": str(e)})
                    return
            elif self.path == "/game_over":
                self._send(200, {"ok": True})
            else:
                self._send(404, {"error": "not found"})

        def log_message(self, fmt, *args):
            pass

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"{PLAYER_NAME} listening on port {port}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
