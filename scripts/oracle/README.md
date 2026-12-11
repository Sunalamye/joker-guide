# Game oracle

These scripts run the game's **own** Lua code headless, to produce reference results ("golden" positions) for the engine.

Nothing from the game is in this repository. `harness.lua` only stubs out drawing, sound, animation and saving. At run time it loads the game's Lua files from `BALATRO_SRC`, which must point at the sources of a purchased copy of Balatro 1.0.1o. The committed results are only numbers, in `rust-engine/golden/*.json`.

```bash
pip install lupa                      # bundles LuaJIT 2.1, the Lua the game runs on
export BALATRO_SRC=/path/to/balatro   # folder with card.lua, game.lua, functions/, ...
python scripts/oracle/gen_poker.py 3000          # rust-engine/golden/poker.json
python scripts/oracle/gen_scoring.py --golden    # rust-engine/golden/scoring.json
python scripts/oracle/gen_discard.py --golden    # rust-engine/golden/discard.json

# differential testing on many random positions (local only, not committed)
python scripts/oracle/gen_scoring.py --fuzz 30000 /tmp/s.json 1
cd rust-engine && FUZZ_FILE=/tmp/s.json cargo test --release --lib fuzz_scoring -- --ignored --nocapture
```

The golden tests in `cargo test` (`d_poker_hands_match_the_game`, `e_scoring_matches_the_game`, `f_discard_jokers_match_the_game`) compare the engine with these results.
