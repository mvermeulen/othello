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
AUTHOR_MODEL = "qwen3-coder:30b-ctx192k"


def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3".

    board:   list of 8 strings of 8 characters ('B', 'W' or '.');
             board[0] is rank 1, and board[r][c] is square "abcdefgh"[c] + str(r + 1).
    to_move: "B" or "W", the colour you are playing in this request.
    request: the full JSON request (history, move_number, time_per_move_ms, ...).
             "legal_moves" MAY be present but is NOT guaranteed; do not rely on it.

    You are only called when you have at least one legal move.
    """
    # Use a simple minimax with depth 3 for now to balance strength and speed
    return minimax_search(board, to_move, request, depth=3)


def get_square_name(row, col):
    """Convert row/col coordinates to square name like 'd3'."""
    return chr(ord('a') + col) + str(row + 1)


def get_coordinates(square_name):
    """Convert square name like 'd3' to row/col coordinates."""
    return int(square_name[1]) - 1, ord(square_name[0]) - ord('a')


def is_valid_square(row, col):
    """Check if coordinates are within the board."""
    return 0 <= row < 8 and 0 <= col < 8


def get_legal_moves(board, player_color):
    """Get all legal moves for a player."""
    moves = []
    
    # For each square on the board
    for row in range(8):
        for col in range(8):
            if board[row][col] == '.':  # Empty square
                # Check if this move is legal
                if is_legal_move(board, player_color, row, col):
                    moves.append(get_square_name(row, col))
    
    return moves


def is_legal_move(board, player_color, row, col):
    """Check if placing a disc at (row, col) is a legal move for player_color."""
    if board[row][col] != '.':
        return False
    
    # Opponent color
    opponent_color = 'B' if player_color == 'W' else 'W'
    
    # Check all 8 directions
    directions = [(-1, -1), (-1, 0), (-1, 1),
                  (0, -1),           (0, 1),
                  (1, -1),  (1, 0),  (1, 1)]
    
    for dr, dc in directions:
        # Look for opponent discs in this direction
        r, c = row + dr, col + dc
        found_opponent = False
        
        while is_valid_square(r, c) and board[r][c] == opponent_color:
            found_opponent = True
            r += dr
            c += dc
            
        # If we found opponent discs and then our own disc, it's a legal move
        if found_opponent and is_valid_square(r, c) and board[r][c] == player_color:
            return True
    
    return False


def make_move(board, player_color, row, col):
    """Make a move and return the new board with flipped discs."""
    # Create a deep copy of the board
    new_board = [list(row) for row in board]
    
    # Place the disc
    new_board[row][col] = player_color
    
    # Opponent color
    opponent_color = 'B' if player_color == 'W' else 'W'
    
    # Check all 8 directions for discs to flip
    directions = [(-1, -1), (-1, 0), (-1, 1),
                  (0, -1),           (0, 1),
                  (1, -1),  (1, 0),  (1, 1)]
    
    for dr, dc in directions:
        # Look for opponent discs to flip
        r, c = row + dr, col + dc
        discs_to_flip = []
        
        while is_valid_square(r, c) and new_board[r][c] == opponent_color:
            discs_to_flip.append((r, c))
            r += dr
            c += dc
            
        # If we found opponent discs and then our own disc, flip them
        if discs_to_flip and is_valid_square(r, c) and new_board[r][c] == player_color:
            for flip_row, flip_col in discs_to_flip:
                new_board[flip_row][flip_col] = player_color
    
    return [''.join(row) for row in new_board]


def evaluate_board(board, player_color):
    """Evaluate the board position for player_color."""
    # Opponent color
    opponent_color = 'B' if player_color == 'W' else 'W'
    
    # Count discs
    player_discs = 0
    opponent_discs = 0
    
    # Corner evaluation
    corners = [(0, 0), (0, 7), (7, 0), (7, 7)]
    player_corners = 0
    opponent_corners = 0
    
    # Mobility evaluation  
    player_mobility = len(get_legal_moves(board, player_color))
    opponent_mobility = len(get_legal_moves(board, opponent_color))
    
    # Stability evaluation
    stability_bonus = 0
    
    for row in range(8):
        for col in range(8):
            if board[row][col] == player_color:
                player_discs += 1
                # Check if this disc is stable (can't be flipped)
                if is_corner(row, col):
                    player_corners += 1
                elif is_edge(row, col):
                    stability_bonus += 0.5  # Slightly reward edge discs
            elif board[row][col] == opponent_color:
                opponent_discs += 1
                if is_corner(row, col):
                    opponent_corners += 1
                elif is_edge(row, col):
                    stability_bonus -= 0.5  # Slightly penalize opponent edge discs
    
    # Calculate score
    score = 0
    
    # Disc count (main factor)
    score += player_discs - opponent_discs
    
    # Corner evaluation (very important)
    score += (player_corners - opponent_corners) * 100
    
    # Mobility evaluation (also important)
    if player_mobility + opponent_mobility > 0:
        score += (player_mobility - opponent_mobility) * 10
    
    # Stability bonus (small but helpful)
    score += stability_bonus
    
    return score


def is_corner(row, col):
    """Check if a square is a corner."""
    return (row == 0 and col == 0) or (row == 0 and col == 7) or \
           (row == 7 and col == 0) or (row == 7 and col == 7)


def is_edge(row, col):
    """Check if a square is on an edge but not a corner."""
    return row == 0 or row == 7 or col == 0 or col == 7


def minimax_search(board, player_color, request, depth=3):
    """Perform minimax search to find the best move."""
    # Get legal moves
    legal_moves = get_legal_moves(board, player_color)
    
    if not legal_moves:
        return None
    
    # Sort moves to try better ones first (heuristic for pruning)
    move_scores = []
    for move in legal_moves:
        row, col = get_coordinates(move)
        score = evaluate_move(board, player_color, row, col)
        move_scores.append((move, score))
    
    # Sort by score descending
    move_scores.sort(key=lambda x: x[1], reverse=True)
    sorted_moves = [move for move, score in move_scores]
    
    best_move = None
    best_score = float('-inf')
    
    for move in sorted_moves:
        row, col = get_coordinates(move)
        new_board = make_move(board, player_color, row, col)
        
        # Switch to opponent's turn
        next_player = 'B' if player_color == 'W' else 'W'
        
        # Evaluate the position after making this move
        score = minimax_value(new_board, next_player, request, depth - 1, player_color)
        
        if score > best_score:
            best_score = score
            best_move = move
    
    return best_move


def minimax_value(board, player_color, request, depth, original_player):
    """Calculate the minimax value for a board position."""
    # If we've reached max depth or no more moves, evaluate the board
    if depth == 0:
        return evaluate_board(board, original_player)
    
    legal_moves = get_legal_moves(board, player_color)
    
    if not legal_moves:
        # No moves - return evaluation for opponent's turn (pass)
        return evaluate_board(board, original_player)
    
    # For maximizing player (original player)
    if player_color == original_player:
        max_eval = float('-inf')
        for move in legal_moves:
            row, col = get_coordinates(move)
            new_board = make_move(board, player_color, row, col)
            
            # Switch to opponent's turn
            next_player = 'B' if player_color == 'W' else 'W'
            
            eval_score = minimax_value(new_board, next_player, request, depth - 1, original_player)
            max_eval = max(max_eval, eval_score)
        
        return max_eval
    else:
        # For minimizing player (opponent)
        min_eval = float('inf')
        for move in legal_moves:
            row, col = get_coordinates(move)
            new_board = make_move(board, player_color, row, col)
            
            # Switch to opponent's turn
            next_player = 'B' if player_color == 'W' else 'W'
            
            eval_score = minimax_value(new_board, next_player, request, depth - 1, original_player)
            min_eval = min(min_eval, eval_score)
        
        return min_eval


def evaluate_move(board, player_color, row, col):
    """Evaluate a specific move based on immediate benefits."""
    # This evaluates how good the move is at first glance
    score = 0
    
    # Corner is very valuable
    if is_corner(row, col):
        score += 100
    
    # Edge squares are valuable but not as much as corners
    elif is_edge(row, col):
        score += 20
        
    # Center squares are valuable too
    if 2 <= row <= 5 and 2 <= col <= 5:
        score += 10
    
    # Squares adjacent to corners should be avoided (they give the corner away)
    adjacent_corners = [(0,1), (1,0), (0,6), (1,7), (6,0), (7,1), (6,7), (7,6)]
    if (row, col) in adjacent_corners:
        score -= 50
    
    return score


def get_square_name(row, col):
    """Convert row/col coordinates to square name like 'd3'."""
    return chr(ord('a') + col) + str(row + 1)


def get_coordinates(square_name):
    """Convert square name like 'd3' to row/col coordinates."""
    return int(square_name[1]) - 1, ord(square_name[0]) - ord('a')


def is_valid_square(row, col):
    """Check if coordinates are within the board."""
    return 0 <= row < 8 and 0 <= col < 8


def get_legal_moves(board, player_color):
    """Get all legal moves for a player."""
    moves = []
    
    # For each square on the board
    for row in range(8):
        for col in range(8):
            if board[row][col] == '.':  # Empty square
                # Check if this move is legal
                if is_legal_move(board, player_color, row, col):
                    moves.append(get_square_name(row, col))
    
    return moves


def is_legal_move(board, player_color, row, col):
    """Check if placing a disc at (row, col) is a legal move for player_color."""
    if board[row][col] != '.':
        return False
    
    # Opponent color
    opponent_color = 'B' if player_color == 'W' else 'W'
    
    # Check all 8 directions
    directions = [(-1, -1), (-1, 0), (-1, 1),
                  (0, -1),           (0, 1),
                  (1, -1),  (1, 0),  (1, 1)]
    
    for dr, dc in directions:
        # Look for opponent discs in this direction
        r, c = row + dr, col + dc
        found_opponent = False
        
        while is_valid_square(r, c) and board[r][c] == opponent_color:
            found_opponent = True
            r += dr
            c += dc
            
        # If we found opponent discs and then our own disc, it's a legal move
        if found_opponent and is_valid_square(r, c) and board[r][c] == player_color:
            return True
    
    return False


def make_move(board, player_color, row, col):
    """Make a move and return the new board with flipped discs."""
    # Create a deep copy of the board
    new_board = [list(row) for row in board]
    
    # Place the disc
    new_board[row][col] = player_color
    
    # Opponent color
    opponent_color = 'B' if player_color == 'W' else 'W'
    
    # Check all 8 directions for discs to flip
    directions = [(-1, -1), (-1, 0), (-1, 1),
                  (0, -1),           (0, 1),
                  (1, -1),  (1, 0),  (1, 1)]
    
    for dr, dc in directions:
        # Look for opponent discs to flip
        r, c = row + dr, col + dc
        discs_to_flip = []
        
        while is_valid_square(r, c) and new_board[r][c] == opponent_color:
            discs_to_flip.append((r, c))
            r += dr
            c += dc
            
        # If we found opponent discs and then our own disc, flip them
        if discs_to_flip and is_valid_square(r, c) and new_board[r][c] == player_color:
            for flip_row, flip_col in discs_to_flip:
                new_board[flip_row][flip_col] = player_color
    
    return [''.join(row) for row in new_board]


def evaluate_board(board, player_color):
    """Evaluate the board position for player_color."""
    # Opponent color
    opponent_color = 'B' if player_color == 'W' else 'W'
    
    # Count discs
    player_discs = 0
    opponent_discs = 0
    
    # Corner evaluation
    corners = [(0, 0), (0, 7), (7, 0), (7, 7)]
    player_corners = 0
    opponent_corners = 0
    
    # Mobility evaluation  
    player_mobility = len(get_legal_moves(board, player_color))
    opponent_mobility = len(get_legal_moves(board, opponent_color))
    
    # Stability evaluation
    stability_bonus = 0
    
    for row in range(8):
        for col in range(8):
            if board[row][col] == player_color:
                player_discs += 1
                # Check if this disc is stable (can't be flipped)
                if is_corner(row, col):
                    player_corners += 1
                elif is_edge(row, col):
                    stability_bonus += 0.5  # Slightly reward edge discs
            elif board[row][col] == opponent_color:
                opponent_discs += 1
                if is_corner(row, col):
                    opponent_corners += 1
                elif is_edge(row, col):
                    stability_bonus -= 0.5  # Slightly penalize opponent edge discs
    
    # Calculate score
    score = 0
    
    # Disc count (main factor)
    score += player_discs - opponent_discs
    
    # Corner evaluation (very important)
    score += (player_corners - opponent_corners) * 100
    
    # Mobility evaluation (also important)
    if player_mobility + opponent_mobility > 0:
        score += (player_mobility - opponent_mobility) * 10
    
    # Stability bonus (small but helpful)
    score += stability_bonus
    
    return score


def is_corner(row, col):
    """Check if a square is a corner."""
    return (row == 0 and col == 0) or (row == 0 and col == 7) or \
           (row == 7 and col == 0) or (row == 7 and col == 7)


def is_edge(row, col):
    """Check if a square is on an edge but not a corner."""
    return row == 0 or row == 7 or col == 0 or col == 7


def alphabeta_search(board, player_color, request, depth=5):
    """Perform alpha-beta search to find the best move."""
    # Get legal moves
    legal_moves = get_legal_moves(board, player_color)
    
    # If no moves, return a pass (this shouldn't happen as we're only called when there are moves)
    if not legal_moves:
        return None
    
    # Sort moves to try better ones first (heuristic for alpha-beta pruning)
    move_scores = []
    for move in legal_moves:
        row, col = get_coordinates(move)
        score = evaluate_move(board, player_color, row, col)
        move_scores.append((move, score))
    
    # Sort by score descending
    move_scores.sort(key=lambda x: x[1], reverse=True)
    sorted_moves = [move for move, score in move_scores]
    
    best_move = None
    best_score = float('-inf')
    
    for move in sorted_moves:
        row, col = get_coordinates(move)
        new_board = make_move(board, player_color, row, col)
        
        # Switch to opponent's turn
        next_player = 'B' if player_color == 'W' else 'W'
        
        # Recursively search - we need to be careful with depth checking
        if depth <= 1:
            # At leaf node, evaluate board position
            score = evaluate_board(new_board, player_color)
        else:
            # Continue searching
            score = alphabeta_search(new_board, next_player, request, depth - 1)
        
        if score > best_score:
            best_score = score
            best_move = move
    
    return best_move


def evaluate_move(board, player_color, row, col):
    """Evaluate a specific move based on immediate benefits."""
    # This evaluates how good the move is at first glance
    score = 0
    
    # Corner is very valuable
    if is_corner(row, col):
        score += 100
    
    # Edge squares are valuable but not as much as corners
    elif is_edge(row, col):
        score += 20
        
    # Center squares are valuable too
    if 2 <= row <= 5 and 2 <= col <= 5:
        score += 10
    
    # Squares adjacent to corners should be avoided (they give the corner away)
    adjacent_corners = [(0,1), (1,0), (0,6), (1,7), (6,0), (7,1), (6,7), (7,6)]
    if (row, col) in adjacent_corners:
        score -= 50
    
    return score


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
