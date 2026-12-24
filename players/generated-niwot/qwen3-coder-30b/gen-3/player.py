"""Othello player: starter template.

Implements the HTTP side of Player Protocol v1 (see PLAYER_SPEC.md) using
only the Python standard library. Your job is to implement ``choose_move``.

Run locally:   PORT=8080 python player.py
"""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "AlphaOthello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "qwen3-coder:30b-ctx192k"  # the model that wrote this player


def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3".

    board:   list of 8 strings of 8 characters ('B', 'W' or '.');
             board[0] is rank 1, and board[r][c] is square "abcdefgh"[c] + str(r + 1).
    to_move: "B" or "W", the colour you are playing in this request.
    request: the full JSON request (history, move_number, time_per_move_ms, ...).
             "legal_moves" MAY be present but is NOT guaranteed; do not rely on it.

    You are only called when you have at least one legal move.
    """
    # Get all legal moves
    legal_moves = get_legal_moves(board, to_move)
    
    if not legal_moves:
        # This should never happen according to conformance tests, but be safe
        # Return the first possible square that could work (should be very rare)
        for row in range(8):
            for col in range(8):
                if board[row][col] == '.':
                    return chr(ord('a') + col) + str(row + 1)
        return "d4"  # Final fallback
    
    # If there's only one legal move, take it
    if len(legal_moves) == 1:
        return legal_moves[0]
    
    # Prefer corners (they are always good)
    corners = ['a1', 'a8', 'h1', 'h8']
    for move in legal_moves:
        if move in corners:
            return move
    
    # Prefer edges but not adjacent to corners
    edge_moves = []
    for move in legal_moves:
        if move[0] in 'ah' or move[1] in '18':
            edge_moves.append(move)
    
    if edge_moves:
        return edge_moves[0]
    
    # Otherwise, take the first legal move
    return legal_moves[0]


def get_legal_moves(board, color):
    """Get all legal moves for a given color on the board."""
    try:
        moves = []
        opponent = 'W' if color == 'B' else 'B'
        
        # Check each square
        for row in range(8):
            if row >= len(board):
                continue
            if not isinstance(board[row], str) or len(board[row]) != 8:
                continue
                
            for col in range(8):
                if col >= len(board[row]):
                    continue
                if board[row][col] == '.':  # Empty square
                    # Check if placing a disc here would flip any opponent discs
                    if would_flip(board, color, row, col, opponent):
                        moves.append(chr(ord('a') + col) + str(row + 1))
        
        return moves
    except:
        return []  # Return empty list on error


def would_flip(board, color, row, col, opponent):
    """Check if placing a disc at (row, col) would flip any opponent discs."""
    try:
        # Check if square is already occupied
        if board[row][col] != '.':
            return False
        
        # Directions: horizontal, vertical, diagonal
        directions = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1)
        ]
        
        for dr, dc in directions:
            # Look for opponent discs in this direction
            r, c = row + dr, col + dc
            
            # Check bounds before accessing board
            if not (0 <= r < 8 and 0 <= c < 8):
                continue
                
            # Must find at least one opponent disc first to be valid
            path_has_opponent = False
            # We must find at least one opponent disc, then a friendly disc to flip
            while 0 <= r < 8 and 0 <= c < 8:
                if board[r][c] == opponent:
                    path_has_opponent = True
                elif board[r][c] == color:
                    # If we found at least one opponent disc, then a flip occurs
                    if path_has_opponent:
                        return True
                    else:
                        break  # No opponent discs in this direction - no flip
                else:
                    # Empty square or invalid position - no flip in this direction
                    break
                
                r += dr
                c += dc
        
        return False
    except:
        return False


def make_move(board, color, move):
    """Make a move on the board and return the new board."""
    try:
        col = ord(move[0]) - ord('a')
        row = int(move[1]) - 1
        
        # Validate coordinates
        if not (0 <= row < 8 and 0 <= col < 8):
            return board
            
        new_board = [list(row) for row in board]  # Deep copy
        
        # Place the disc
        new_board[row][col] = color
        
        # Flip opponent discs
        opponent = 'W' if color == 'B' else 'B'
        directions = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1)
        ]
        
        for dr, dc in directions:
            # Look for opponent discs to flip
            r, c = row + dr, col + dc
            discs_to_flip = []
            
            # Check bounds before accessing board
            if not (0 <= r < 8 and 0 <= c < 8):
                continue
                
            while 0 <= r < 8 and 0 <= c < 8:
                if new_board[r][c] == opponent:
                    discs_to_flip.append((r, c))
                elif new_board[r][c] == color:
                    # Flip all the discs we found
                    for flip_r, flip_c in discs_to_flip:
                        try:
                            new_board[flip_r][flip_c] = color
                        except:
                            pass  # Skip invalid flips
                    break
                else:
                    # Empty square or invalid position - no flip in this direction
                    break
                
                r += dr
                c += dc
        
        return [''.join(row) for row in new_board]
    except:
        return board


def square_name(row, col):
    """Convert (row, col) to square name like 'd3'."""
    return chr(ord('a') + col) + str(row + 1)


def square_to_coords(square):
    """Convert square name like 'd3' to (row, col)."""
    try:
        col = ord(square[0]) - ord('a')
        row = int(square[1]) - 1
        if not (0 <= row < 8 and 0 <= col < 8):
            raise ValueError("Square out of bounds")
        return row, col
    except:
        # Return a safe default
        return 3, 3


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