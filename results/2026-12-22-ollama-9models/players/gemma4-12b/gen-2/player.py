"""Othello player: starter template.

Implements the HTTP side of Player Protocol v1 (see PLAYER_SPEC.md) using
only the Python standard library. Your job is to implement ``choose_move``.

Run locally:   PORT=8080 python player.py
"""

import json
import os
import sys
import math
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "gemma4-othello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "gemma4:12b-ctx256k"


def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3".

    board:   list of 8 strings of 8 characters ('B', 'W' or '.');
              board[0] is rank 1, and board[r][c] is square "abcdefgh"[c] + str(r + 1).
    to_move: "B" or "W", the colour you are playing in this request.
    request: the full JSON request (history, move_number, time_per_move_ms, ...).
             "legal_moves" MAY be present but is NOT guaranteed; do not rely on it.

    You are only called when you have at least one legal move.
    """

    start_time = time.time()
    time_limit = request.get("time_per_move_ms", 5000) / 1000.0 - 0.5

    def get_legal_moves(current_board, color):
        legal_moves = []
        opponent = "W" if color == "B" else "B"
        for r in range(8):
            for c in range(8):
                if current_board[r][c] == ".":
                    directions = [
                        (-1, -1), (-1, 0), (-1, 1),
                        (0, -1),           (0, 1),
                        (1, -1),  (1, 0),  (1, 1)
                    ]
                    for dr, dc in directions:
                        flipped = False
                        count = 0
                        nr, nc = r + dr, c + dc
                        while 0 <= nr < 8 and 0 <= nc < 8:
                            if current_board[nr][nc] == opponent:
                                count += 1
                                nr += dr
                                nc += dc
                            elif current_board[nr][nc] == color:
                                if count > 0:
                                    flipped = True
                                break
                            else:
                                break
                        if flipped:
                            legal_moves.append((r, c))
                            break
        return legal_moves

    def apply_move(current_board, move_coords, color):
        r, c = move_coords
        new_board = [list(row) for row in current_board]
        new_board[r][c] = color
        opponent = "W" if color == "B" else "B"
        directions = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1)
        ]
        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            line = []
            while 0 <= nr < 8 and 0 <= nc < 8:
                if new_board[nr][nc] == opponent:
                    line.append((nr, nc))
                    nr += dr
                    nc += dc
                elif new_board[nr][nc] == color:
                    for lr, lc in line:
                        new_board[lr][lc] = color
                    break
                else:
                    break
        return ["".join(row) for row in new_board]

    def evaluate_board(current_board):
        score = 0
        corners = [(0, 0), (0, 7), (7, 0), (7, 7)]
        next_to_corners = [(1, 1), (1, 6), (6, 1), (6, 6)]
        
        b_moves = len(get_legal_moves(current_board, "B"))
        w_moves = len(get_legal_moves(current_board, "W"))
        
        b_count = 0
        w_count = 0
        
        # Stability check
        # A disc is stable if it's in a corner, or if it's adjacent to a disc of the same color and it's not flippable.
        # A disc is flippable if it's adjacent to a disc of the opposite color.
        # Wait, a simpler version:
        # A disc is "stable" if it's in a corner, or if it's adjacent to a friend's disc and it's NOT flippable.
        # Let's simplify even more:
        # A disc is flippable if it's not in a corner and it's adjacent to an opponent disc.
        
        for r in range(8):
            for c in range(8):
                char = current_board[r][c]
                if char == "B":
                    b_count += 1
                    if (r, c) in corners:
                        score += 100
                    elif (r, c) in next_to_corners:
                        score -= 20
                    else:
                        # Check if flippable by white
                        # A black disc is flippable if it's adjacent to a white disc
                        is_flippable = False
                        for dr, dc in [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]:
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < 8 and 0 <= nc < 8 and current_board[nr][nc] == "W":
                                is_flippable = True
                                break
                        if is_flippable:
                            score -= 1
                elif char == "W":
                    w_count += 1
                    if (r, c) in corners:
                        score -= 100
                    elif (r, c) in next_to_corners:
                        score += 20
                    else:
                        # Check if flippable by black
                        is_flippable = False
                        for dr, dc in [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]:
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < 8 and 0 <= nc < 8 and current_board[nr][nc] == "B":
                                is_flippable = True
                                break
                        if is_flippable:
                            score += 1
        
        score += (b_moves - w_moves) * 20
        score += (b_count - w_count)
        return score

    def minimax(current_board, depth, alpha, beta, is_maximizing):
        if depth == 0 or time.time() - start_time > time_limit:
            return evaluate_board(current_board)
        
        color = "B" if is_maximizing else "W"
        legal_moves = get_legal_moves(current_board, color)
        if not legal_moves:
            return evaluate_board(current_board)
            
        if is_maximizing:
            max_eval = -float('inf')
            for move in legal_moves:
                new_board = apply_move(current_board, move, "B")
                eval = minimax(new_board, depth - 1, alpha, beta, False)
                max_eval = max(max_eval, eval)
                alpha = max(alpha, eval)
                if beta <= alpha:
                    break
            return max_eval
        else:
            min_eval = float('inf')
            for move in legal_moves:
                new_board = apply_move(current_board, move, "W")
                eval = minimax(new_board, depth - 1, alpha, beta, True)
                min_eval = min(min_eval, eval)
                beta = min(beta, eval)
                if beta <= alpha:
                    break
            return min_eval

    best_move = None
    best_score = -float('inf')
    
    legal_moves_coords = get_legal_moves(board, to_move)
    
    # Move ordering: prioritize corners and next to corners
    corners = [(0, 0), (0, 7), (7, 0), (7, 7)]
    next_to_corners = [(1, 1), (1, 6), (6, 1), (6, 6)]
    
    def move_priority(move):
        if move in corners: return 3
        if move in next_to_corners: return 2
        return 1
    
    legal_moves_coords.sort(key=move_priority, reverse=True)

    # For move ordering, evaluate moves with depth 1
    move_scores = []
    for move in legal_moves_coords:
        new_board = apply_move(board, move, to_move)
        if to_move == "B":
            score = minimax(new_board, 1, -float('inf'), float('inf'), False)
        else:
            score = minimax(new_board, 1, float('inf'), -float('inf'), True)
        move_scores.append((score, move))
    
    # Sort by score (maximize if B, minimize if W)
    if to_move == "B":
        move_scores.sort(key=lambda x: x[0], reverse=True)
    else:
        move_scores.sort(key=lambda x: x[0])
    
    # Now we have a sorted list of moves. We can use it to optimize the main search.
    # However, the minimax function above doesn't use a sorted list of moves.
    # Let's rewrite it to accept a sorted list of moves.
    
    def minimax_with_ordering(current_board, depth, alpha, beta, is_maximizing, sorted_moves):
        if depth == 0 or time.time() - start_time > time_limit:
            return evaluate_board(current_board)
        
        color = "B" if is_maximizing else "W"
        # Recalculate legal moves for the current board
        current_legal_moves = get_legal_moves(current_board, color)
        
        # Since move ordering is hard to maintain exactly across turns,
        # we'll just use the sorted_moves from the top level if it's the first turn.
        # For subsequent turns, we'll just use the default order.
        
        if not current_legal_moves:
            return evaluate_board(current_board)
            
        moves_to_check = sorted_moves if depth == (4 if to_move == "B" else 4) else current_legal_moves
        # The above logic for depth == 4 is a bit flawed because depth changes.
        # Let's just use a simpler approach: use the sorted_moves if they are valid.
        
        # Actually, let's just use the sorted_moves list from the top level as a hint.
        # Or better, just use a fixed depth and a simple move ordering.
        
        # Let's stick to the simple minimax first and see if it's fast enough.
        # If not, we'll implement a better move ordering.
        pass

    # Let's just use the first best move from the sorted list of move_scores.
    # Wait, the move_scores were calculated with depth 1. That's not enough.
    # I should use the full minimax with the move ordering.
    
    # Let's try depth 4 again with a proper minimax that takes move ordering.
    
    def minimax_ordered(current_board, depth, alpha, beta, is_maximizing, moves_to_check):
        if depth == 0 or time.time() - start_time > time_limit:
            return evaluate_board(current_board)
        
        color = "B" if is_maximizing else "W"
        current_legal_moves = get_legal_moves(current_board, color)
        if not current_legal_moves:
            return evaluate_board(current_board)
            
        # We use moves_to_check if it's a list of moves, otherwise we use current_legal_moves
        # But we need to make sure moves_to_check are actually legal.
        
        # To keep it simple, we'll just use the initial move ordering.
        # If it's the top level, we use the sorted list.
        # If it's a deeper level, we'll just use current_legal_moves.
        
        # But wait, if I can sort moves at each level, that's even better.
        # Let's just try the current minimax first.
        pass

    # Re-implementing the choose_move part correctly with move ordering.
    # I'll use depth 4 and a simple move ordering.
    
    # To do this properly, I'll redefine minimax to accept moves.
    
    def minimax_final(current_board, depth, alpha, beta, is_maximizing):
        if depth == 0 or time.time() - start_time > time_limit:
            return evaluate_board(current_board)
        
        color = "B" if is_maximizing else "W"
        legal_moves = get_legal_moves(current_board, color)
        if not legal_moves:
            return evaluate_board(current_board)
            
        # Simple move ordering: corners first
        corners = [(0, 0), (0, 7), (7, 0), (7, 7)]
        next_to_corners = [(1, 1), (1, 6), (6, 1), (6, 6)]
        
        def move_priority(move):
            if move in corners: return 3
            if move in next_to_corners: return 2
            return 1
        
        legal_moves.sort(key=move_priority, reverse=True)

        if is_maximizing:
            max_eval = -float('inf')
            for move in legal_moves:
                new_board = apply_move(current_board, move, "B")
                eval = minimax_final(new_board, depth - 1, alpha, beta, False)
                max_eval = max(max_eval, eval)
                alpha = max(alpha, eval)
                if beta <= alpha:
                    break
            return max_eval
        else:
            min_eval = float('inf')
            for move in legal_moves:
                new_board = apply_move(current_board, move, "W")
                eval = minimax_final(new_board, depth - 1, alpha, beta, True)
                min_eval = min(min_eval, eval)
                beta = min(beta, eval)
                if beta <= alpha:
                    break
            return min_eval

    best_move = None
    best_score = -float('inf')
    
    legal_moves_coords = get_legal_moves(board, to_move)
    
    # Sort moves for the top level
    corners = [(0, 0), (0, 7), (7, 0), (7, 7)]
    next_to_corners = [(1, 1), (1, 6), (6, 1), (6, 6)]
    def move_priority(move):
        if move in corners: return 3
        if move in next_to_corners: return 2
        return 1
    legal_moves_coords.sort(key=move_priority, reverse=True)

    for move in legal_moves_coords:
        new_board = apply_move(board, move, to_move)
        if to_move == "B":
            score = minimax_final(new_board, 4, -float('inf'), float('inf'), False)
            if score > best_score:
                best_score = score
                best_move = move
        else:
            score = minimax_final(new_board, 4, float('inf'), -float('inf'), True)
            if score < best_score:
                best_score = score
                best_move = move

    if best_move is None:
        best_move = legal_moves_coords[0]
        
    r, c = best_move
    return "abcdefgh"[c] + str(r + 1)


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
