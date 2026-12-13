//! Rust 獎勵與 Python 獎勵（預設設定）的 golden 對拍：`scripts/gen_reward_golden.py` 用 Python RewardCalculator
//! 產生 golden/reward.json。pytest 也有逐位元對拍，這份讓 `cargo test` 自己就能抓到 reward.rs 的改動。

use serde_json::Value;

use crate::reward::{RewardCalculator, RewardConfig, StepInfo};

fn info(v: &Value) -> StepInfo {
    let i = |k: &str| v[k].as_i64().unwrap_or_else(|| panic!("{k}"));
    let f = |k: &str| v[k].as_f64().unwrap_or_else(|| panic!("{k}"));
    StepInfo {
        episode_step: i("episode_step"),
        chips: i("chips"),
        blind_target: i("blind_target"),
        ante: i("ante"),
        stage: i("stage"),
        blind_type: i("blind_type"),
        plays_left: i("plays_left"),
        discards_left: i("discards_left"),
        money: i("money"),
        score_delta: i("score_delta"),
        money_delta: i("money_delta"),
        last_action_type: i("last_action_type"),
        last_action_cost: i("last_action_cost"),
        joker_count: i("joker_count"),
        joker_slot_limit: i("joker_slot_limit"),
        game_end: i("game_end"),
        blind_cleared: v["blind_cleared"].as_bool().unwrap(),
        cards_played: i("cards_played"),
        cards_discarded: i("cards_discarded"),
        hand_type: i("hand_type"),
        tag_id: i("tag_id"),
        consumable_id: i("consumable_id"),
        joker_sold_id: i("joker_sold_id"),
        best_shop_joker_cost: i("best_shop_joker_cost"),
        flush_potential: f("flush_potential"),
        straight_potential: f("straight_potential"),
        pairs_potential: f("pairs_potential"),
        joker_chip_contrib: f("joker_chip_contrib"),
        joker_mult_contrib: f("joker_mult_contrib"),
        joker_xmult_contrib: f("joker_xmult_contrib"),
        score_efficiency: f("score_efficiency"),
        boss_blind_id: i("boss_blind_id"),
        shop_quality_score: f("shop_quality_score"),
        reroll_count_this_shop: i("reroll_count_this_shop"),
        shop_item_bought: i("shop_item_bought"),
        joker_bought_id: v.get("joker_bought_id").and_then(|x| x.as_i64()).unwrap_or(-1),
    }
}

#[test]
fn reward_matches_python_golden() {
    check_golden("reward.json", RewardConfig::default());
}

/// 0.6：shop_fix 設定（xMult 購買、滿槽換卡、錢多 Reroll）
#[test]
fn reward_shop_fix_matches_python_golden() {
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../configs/reward/shop_fix.json")).unwrap();
    let cfg = RewardConfig::from_json(&text).unwrap();
    assert_eq!(cfg, RewardConfig { shop_fix: true, ..RewardConfig::default() });
    check_golden("reward_shop_fix.json", cfg);
}

/// 0.6 的設定鍵：shop_fix 收 bool 或數字（非 0 = 開）；potential / potential_gamma 是數字
#[test]
fn reward_config_parses_the_06_keys() {
    let p = |t: &str| RewardConfig::from_json(t);
    assert!(p(r#"{"shop_fix": true}"#).unwrap().shop_fix);
    assert!(p(r#"{"shop_fix": 1}"#).unwrap().shop_fix);
    assert!(!p(r#"{"shop_fix": 0}"#).unwrap().shop_fix);
    assert!(!p(r#"{"shop_fix": false}"#).unwrap().shop_fix);
    assert!(p(r#"{"shop_fix": "yes"}"#).is_err());
    let c = p(r#"{"potential": 0.5, "potential_gamma": 0.9}"#).unwrap();
    assert_eq!((c.potential, c.potential_gamma), (0.5, 0.9));
    assert!(p(r#"{"potential": "x"}"#).is_err());
    let d = RewardConfig::default();
    assert_eq!((d.shop_fix, d.potential, d.potential_gamma), (false, 0.0, 0.99));
}

/// 0.6：位勢塑形（configs/reward/pbrs.json）
#[test]
fn reward_pbrs_matches_python_golden() {
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../configs/reward/pbrs.json")).unwrap();
    check_golden("reward_pbrs.json", RewardConfig::from_json(&text).unwrap());
}

fn check_golden(name: &str, cfg: RewardConfig) {
    let path = format!("{}/golden/{name}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(path).unwrap();
    let cases: Vec<Vec<Value>> = serde_json::from_str(&text).unwrap();
    let mut n = 0;
    for (c, steps) in cases.iter().enumerate() {
        let mut calc = RewardCalculator::with_config(cfg);
        for (k, s) in steps.iter().enumerate() {
            let got = calc.calculate(&info(&s["info"]));
            let want = s["reward"].as_f64().unwrap();
            assert!((got - want).abs() <= 1e-9 * want.abs().max(1.0), "case {c} step {k}: rust {got} python {want}");
            n += 1;
        }
    }
    assert!(n > 1000);
}

/// 0.6 位勢：Blind 中才算分數進度，目標不是正數時（引擎不會給，但 EnvInfo 是 int64）進度算 0，終局是 0
#[test]
fn progress_potential_edges() {
    use crate::reward::progress_potential;
    let mut s: StepInfo = info(&serde_json::json!({
        "episode_step": 0, "chips": 150, "blind_target": 300, "ante": 1, "stage": 1, "blind_type": 0,
        "plays_left": 3, "discards_left": 3, "money": 4, "score_delta": 0, "money_delta": 0, "last_action_type": 1,
        "last_action_cost": 0, "joker_count": 0, "joker_slot_limit": 5, "game_end": 0, "blind_cleared": false,
        "cards_played": 0, "cards_discarded": 0, "hand_type": -1, "tag_id": -1, "consumable_id": -1,
        "joker_sold_id": -1, "best_shop_joker_cost": 0, "flush_potential": 0.0, "straight_potential": 0.0,
        "pairs_potential": 0.0, "joker_chip_contrib": 0.0, "joker_mult_contrib": 0.0, "joker_xmult_contrib": 0.0,
        "score_efficiency": 0.0, "boss_blind_id": -1, "shop_quality_score": 0.5, "reroll_count_this_shop": 0,
        "shop_item_bought": -1
    }));
    assert_eq!(progress_potential(2.0, &s), 2.5);
    s.chips = 900;
    assert_eq!(progress_potential(2.0, &s), 3.0); // 最多 1
    s.blind_target = 0;
    assert_eq!(progress_potential(2.0, &s), 2.0);
    s.blind_target = -5;
    assert_eq!(progress_potential(2.0, &s), 2.0);
    s.blind_target = 300;
    s.stage = 3;
    assert_eq!(progress_potential(2.0, &s), 2.0); // 商店：沒有分數進度
    s.game_end = 2;
    assert_eq!(progress_potential(2.0, &s), 0.0);
}
