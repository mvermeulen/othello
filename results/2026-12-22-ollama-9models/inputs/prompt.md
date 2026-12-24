You are writing an Othello-playing program. Work autonomously: do not ask questions, nobody will answer.

Your current directory contains:
- `PLAYER_SPEC.md`: the complete specification. Read all of it before you write any code.
- `player.py`: a starter template that already implements the HTTP server. You must implement `choose_move`.

Requirements:
1. All your code goes in `player.py`. Use only the Python standard library.
2. Set `AUTHOR_MODEL = "{model_id}"` and give `PLAYER_NAME` a name of your choice.
3. Your player must implement the Othello rules itself. The `legal_moves` field is usually NOT present in requests.

Test your player with this command:

    arena conformance .

It starts your player and checks the API, the rules (including tricky edge cases) and the response time. Add `--full` to also play four complete games. Fix every failure the test reports and run it again until it prints `RESULT: PASS`.

Once it passes, make the player as strong as you can within the time limit (for example alpha-beta search with a good evaluation function: corners, mobility, stability). Keep every move well under the 5 second limit. Run `arena conformance . --full` again after every change.

You are finished when `arena conformance . --full` prints `RESULT: PASS` and you are satisfied with the player's strength.
