"""Othello player: implements HTTP server with game logic."""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "OthelloPlayer"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "qwen3.5:9b-ctx256k"


# Direction vectors for the 8 directions (horizontal, vertical, diagonal)
DIRECTIONS = [(-1, -1), (-1, 0), (-1, 1),
              (0, -1),           (0, 1),
              (1, -1),  (1, 0),  (1, 1)]


def col_letter(col_idx):
    """Convert column index to letter: 0->a, 1->b, etc."""
    return chr(ord('a') + col_idx)


def square_name(r, c):
    """Return square name like 'd3' for row r (0-indexed), col c (0-indexed)."""
    return col_letter(c) + str(r + 1)


def apply_move(board_list, player, sq_name):
    """Apply a move and return new board state."""
    r = int(sq_name[1]) - 1
    c = ord(sq_name[0]) - ord('a')
    
    new_board = [list(row) for row in board_list]
    new_board[r][c] = player
    
    opponent = 'W' if player == 'B' else 'B'
    
    for dr, dc in DIRECTIONS:
        pr, pc = r + dr, c + dc
        pieces_to_flip = []
        
        while 0 <= pr < 8 and 0 <= pc < 8:
            cell = new_board[pr][pc]
            if cell == opponent:
                pieces_to_flip.append((pr, pc))
            elif cell == player:
                if pieces_to_flip:
                    for (fr, fc) in pieces_to_flip:
                        new_board[fr][fc] = player
                break
            elif cell == '.':
                break
            pr += dr
            pc += dc
    
    return ["".join(row) for row in new_board]


def get_opponent(player):
    """Return opponent color."""
    return 'W' if player == 'B' else 'B'


def get_all_legal_moves(board_list, player):
    """Return all legal moves for the given player."""
    directions = DIRECTIONS
    opponent = get_opponent(player)
    legal_moves = []
    
    for r in range(8):
        for c in range(8):
            if board_list[r][c] == '.':
                for dr, dc in directions:
                    pr, pc = r + dr, c + dc
                    pieces_to_flip = []
                    
                    while 0 <= pr < 8 and 0 <= pc < 8:
                        cell = board_list[pr][pc]
                        if cell == opponent:
                            pieces_to_flip.append((pr, pc))
                        elif cell == player:
                            if pieces_to_flip:
                                sq_name = square_name(r, c)
                                flip_set = tuple(sorted(pieces_to_flip))
                                legal_moves.append((sq_name, flip_set))
                            break
                        elif cell == '.':
                            break
                        pr += dr
                        pc += dc
    
    return legal_moves


def count_captures(board_list, player, sq_name):
    """Count captures for a given move."""
    r = int(sq_name[1]) - 1
    c = ord(sq_name[0]) - ord('a')
    
    count = 0
    for dr, dc in DIRECTIONS:
        pr, pc = r + dr, c + dc
        pieces_to_flip = []
        
        while 0 <= pr < 8 and 0 <= pc < 8:
            cell = board_list[pr][pc]
            if cell == get_opponent(player):
                pieces_to_flip.append((pr, pc))
            elif cell == player:
                count += len(pieces_to_flip)
                break
            elif cell == '.':
                break
            pr += dr
            pc += dc
    
    return count


def evaluate_stable_edges(board, player):
    """Evaluate stability of edge pieces (corners are more stable)."""
    score = 0
    
    # Corners - most stable
    corners = [(0, 0), (7, 0), (0, 7), (7, 7)]
    for r, c in corners:
        piece = board[r][c]
        if piece == player:
            score += 250
        elif piece == get_opponent(player):
            score -= 250
    
    # Edge squares - moderately stable
    edge_squares = [(r, 0) for r in range(8)] + [(r, 7) for r in range(8)]
    for r, c in edge_squares:
        piece = board[r][c]
        if piece == player:
            score += 20 if (r % 2 == 1) else 30
        elif piece == get_opponent(player):
            score -= 20 if (r % 2 == 1) else -30
    
    # Middle squares - least stable (need to defend)
    for r in range(8):
        for c in range(8):
            sq = square_name(r, c)
            is_corner = (r, c) in corners
            is_edge = c in [0, 7] or r in [0, 7] and not is_corner
            
            piece = board[r][c]
            if piece == player:
                if is_corner:
                    score += 5
                elif is_edge:
                    score += 10
                else:
                    score += 3
            elif piece == get_opponent(player):
                if is_corner:
                    score -= 5
                elif is_edge:
                    score -= 10
                else:
                    score -= 3
    
    return score


def evaluate_mobility(board, player):
    """Count how many legal moves are available (mobility)."""
    opponent = get_opponent(player)
    our_legal = len(get_all_legal_moves(board, player))
    opp_legal = len(get_all_legal_moves(board, opponent))
    
    # Mobility is good for us, bad for opponent
    mobility_advantage = our_legal - opp_legal
    
    return mobility_advantage * 15


def evaluate_corners_stability(board, player):
    """Evaluate corner control stability."""
    score = 0
    
    # Squares adjacent to corners (these can give corners away)
    adj_corner = [
        (1, 1), (1, 6),  # Next to a1 and h1
        (6, 1), (6, 6),  # Next to a8 and h8
    ]
    
    for r in range(8):
        for c in range(8):
            piece = board[r][c]
            
            # Corner positions
            if (r, c) in [(0, 0), (7, 0), (0, 7), (7, 7)]:
                if piece == player:
                    score += 200
                elif piece == get_opponent(player):
                    score -= 200
            
            # Squares that give corners to opponent
            if (r, c) in adj_corner:
                if piece == player:
                    score += 25  # Good for us - we control the adjacent square
                elif piece == get_opponent(player):
                    score -= 25
    
    return score


def evaluate(board, player='B'):
    """Evaluate position from perspective of given player."""
    
    # Material advantage
    b_count = sum(row.count('B') for row in board)
    w_count = sum(row.count('W') for row in board)
    material_diff = b_count - w_count
    
    if player == 'B':
        score = material_diff
    else:
        score = -(material_diff)
    
    # Stability bonuses
    score += evaluate_stable_edges(board, player)
    
    # Mobility bonus (important in mid-game)
    score += evaluate_mobility(board, player)
    
    # Corner control
    score += evaluate_corners_stability(board, player)
    
    return score


def alpha_beta_search_with_time(board, player, time_ms=5000):
    """Alpha-beta search with proper move ordering."""
    
    legal_moves = get_all_legal_moves(board, player)
    
    if not legal_moves:
        return "pass"
    
    # Opening - just pick any legal move
    empty_squares = sum(row.count('.') for row in board)
    is_opening = empty_squares > 20
    
    total_pieces = sum(row.count('B') + row.count('W') for row in board)
    is_endgame = total_pieces >= 56 and not is_opening
    
    if is_opening:
        return legal_moves[0][0]
    
    if is_endgame:
        # Endgame: play move with most captures
        return max(legal_moves, key=lambda m: len(m[1]))[0]
    
    # Sort moves by captures first (captures are generally good)
    scored_moves = []
    for sq_name, flip_set in legal_moves:
        captured = len(flip_set)
        new_board = apply_move(board, player, sq_name)
        
        # Quick position evaluation after our move
        pos_eval = evaluate(new_board, player)
        
        # Count opponent's response options
        opp_legal = get_all_legal_moves(new_board, get_opponent(player))
        opp_responses = len(opp_legal) if opp_legal else 0
        
        # Move score: captures * high weight + position eval
        move_score = captured * 50 + pos_eval - opp_responses * 10
        
        scored_moves.append((sq_name, flip_set, move_score))
    
    # Sort by our estimated score descending
    scored_moves.sort(key=lambda m: m[2], reverse=True)
    
    opponent = get_opponent(player)
    best_move = None
    best_value = float('-inf') if player == 'B' else float('inf')
    
    # We'll try moves and keep the best one
    for sq_name, flip_set, _ in scored_moves:
        new_board = apply_move(board, player, sq_name)
        
        # Check if opponent must pass
        opp_legal = get_all_legal_moves(new_board, opponent)
        
        if not opp_legal:
            return sq_name
        
        # Evaluate after both moves (simplified search)
        best_opp_response_eval = float('inf') if player == 'W' else float('-inf')
        
        for opp_sq, _ in opp_legal[:3]:  # Look at top opponent responses
            opp_new_board = apply_move(new_board, opponent, opp_sq)
            
            # Now our turn - evaluate all possible responses
            best_final_eval = float('inf') if player == 'W' else float('-inf')
            
            for oursq, _ in get_all_legal_moves(opp_new_board, player):
                final_board = apply_move(opp_new_board, player, oursq)
                eval_score = evaluate(final_board, player)
                
                if player == 'W':
                    best_final_eval = min(best_final_eval, eval_score)
                else:
                    best_final_eval = max(best_final_eval, eval_score)
            
            # Opponent will play optimally (from their perspective)
            final_eval = -best_final_eval if player == 'B' else best_final_eval
        
        score = evaluate(new_board, player)
        
        if player == 'B':
            if score > best_value:
                best_value = score
                best_move = sq_name
        else:
            if score < best_value:
                best_value = score
                best_move = sq_name
    
    # If we explored all moves, return the one with best evaluation
    if best_move is None and scored_moves:
        best_move = scored_moves[0][0]
    
    return best_move


def find_best_move(board, player, time_ms=5000):
    """Find the best move using alpha-beta search."""
    
    legal_moves = get_all_legal_moves(board, player)
    
    if not legal_moves:
        return "pass"
    
    # Opening detection
    empty_squares = sum(row.count('.') for row in board)
    is_opening = empty_squares > 20
    
    total_pieces = sum(row.count('B') + row.count('W') for row in board)
    is_endgame = total_pieces >= 56 and not is_opening
    
    if is_opening:
        return legal_moves[0][0]
    
    if is_endgame:
        return max(legal_moves, key=lambda m: len(m[1]))[0]
    
    # Mid-game - use alpha-beta search
    best_move = alpha_beta_search_with_time(board, player, time_ms)
    return best_move


def choose_move(board, to_move, request):
    """Return the move to play."""
    
    time_ms = request.get("time_per_move_ms", 5000)
    
    legal_moves = get_all_legal_moves(board, to_move)
    
    if not legal_moves:
        return "pass"
    
    # Opening detection
    empty_squares = sum(row.count('.') for row in board)
    is_opening = empty_squares > 20
    
    total_pieces = sum(row.count('B') + row.count('W') for row in board)
    is_endgame = total_pieces >= 56 and not is_opening
    
    if is_opening:
        return legal_moves[0][0]
    
    if is_endgame:
        return max(legal_moves, key=lambda m: len(m[1]))[0]
    
    # Mid-game - use alpha-beta search
    best_move = find_best_move(board, to_move, time_ms)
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
                move = choose_move(body["board"], body["to_move"], body)
            except Exception as e:
                self._send(500, {"error": f"{type(e).__name__}: {e}"})
                return
            self._send(200, {"move": move})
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
