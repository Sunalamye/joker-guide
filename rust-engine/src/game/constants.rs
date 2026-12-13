//! 遊戲常量定義

// ============================================================================
// 遊戲規則常量
// ============================================================================

pub const BASE_HAND_SIZE: usize = 8; // 遊戲的起始手牌數
/// 0.3：手牌最多幾格（觀測、選牌動作頭、硬上限）。遊戲靠 Juggler、Troubadour、Paint Brush、Juggle Tag… 可以超過 8
pub const HAND_SIZE: usize = 12;
pub const MAX_SELECTED: usize = 5; // 最多選擇 5 張打出
pub const BASE_JOKER_SLOTS: usize = 5; // 遊戲的起始 Joker 格數
/// 0.3：Joker 最多幾格（觀測、賣出動作頭、硬上限）。Antimatter、Black Deck、Negative 可以超過 5
pub const JOKER_SLOTS: usize = 8;
pub const PLAYS_PER_BLIND: i32 = 4; // 每 Blind 出牌次數
pub const DISCARDS_PER_BLIND: i32 = 3; // 每 Blind 棄牌次數
pub const STARTING_MONEY: i64 = 4; // 起始金幣
pub const INTEREST_RATE: f32 = 0.1; // 利息率
pub const MAX_INTEREST: i64 = 5; // 最大利息
/// 0.3：商店卡片格最多幾格（2，Overstock / Overstock Plus 各 +1）
pub const SHOP_JOKER_COUNT: usize = 4;
pub const MAX_STEPS: i32 = 1500; // HSM-13: 600 步會在 8 Ante 完整流程（含商店/棄牌探索）前就強制判輸；Python 端視為 truncation

// ============================================================================
// Observation 常量
// ============================================================================

pub const SCALAR_COUNT: usize = 34; // 標量特徵數（0.3：+ 卡包可選張數、能否重抽 Boss）
/// 引擎內部的牌型格數（第 9 格 Royal Flush 只是顯示名稱，觀測不含）
pub const HAND_TYPE_COUNT: usize = 13;
/// 觀測的牌型數（遊戲的 12 種）
pub const OBS_HAND_TYPES: usize = 12;
pub const DECK_FEATURES: usize = 52;

/// 觀測的 Joker 編號數：遊戲的 150 張（JokerId::obs_index）
pub const JOKER_ID_SIZE: usize = 150;
pub const BOSS_BLIND_COUNT: usize = 28;
pub const DECK_TYPE_FEATURES: usize = 15;
pub const STAKE_FEATURES: usize = 8;
pub const VOUCHER_FEATURES: usize = 32;
pub const CONSUMABLE_FEATURES: usize = 52; // Tarot 22 + Planet 12 + Spectral 18
pub const TAG_FEATURES: usize = 24;

/// 完整觀測長度（版面見 game::obs_schema）
pub const OBS_SIZE: i32 = super::obs_schema::FULL_SIZE as i32;

// ============================================================================
// Action 常量
// ============================================================================

pub const ACTION_TYPE_SELECT: i32 = 0;
pub const ACTION_TYPE_PLAY: i32 = 1;
pub const ACTION_TYPE_DISCARD: i32 = 2;
pub const ACTION_TYPE_SELECT_BLIND: i32 = 3;
pub const ACTION_TYPE_CASH_OUT: i32 = 4;
pub const ACTION_TYPE_BUY_JOKER: i32 = 5;
pub const ACTION_TYPE_NEXT_ROUND: i32 = 6;
pub const ACTION_TYPE_REROLL: i32 = 7;
pub const ACTION_TYPE_SELL_JOKER: i32 = 8;
pub const ACTION_TYPE_SKIP_BLIND: i32 = 9;
pub const ACTION_TYPE_USE_CONSUMABLE: i32 = 10;
pub const ACTION_TYPE_BUY_VOUCHER: i32 = 11;
pub const ACTION_TYPE_BUY_PACK: i32 = 12;
/// 0.3：從打開的卡包拿一張（參數：卡包裡第幾張）
pub const ACTION_TYPE_PICK_PACK_CARD: i32 = 13;
/// 0.3：跳過打開的卡包（Red Card +3 Mult）
pub const ACTION_TYPE_SKIP_PACK: i32 = 14;
/// 0.3：重抽 Boss（Director's Cut 每個 Ante 一次、Retcon 不限；每次 $10）
pub const ACTION_TYPE_REROLL_BOSS: i32 = 15;
/// 0.3：賣消耗品（參數：消耗品格）
pub const ACTION_TYPE_SELL_CONSUMABLE: i32 = 16;
/// 0.6：巨集動作「打出最佳牌型」——選好看得到的牌中最佳牌型的計分牌（scoring::best_hand_scoring_mask）並出牌，
/// 一步完成 SELECT + PLAY。EnvInfo 回報成 PLAY，獎勵與一般出牌相同
pub const ACTION_TYPE_PLAY_BEST: i32 = 17;
/// 0.8：巨集動作「智慧棄牌」——保留 Steel/Gold/Blue-Seal/對子/聽花聽順核心牌，優先棄掉 Purple-Seal 與最低雜牌（最多 5 張），
/// 一步完成 SELECT + DISCARD。EnvInfo 回報成 DISCARD，獎勵與一般棄牌相同
pub const ACTION_TYPE_DISCARD_BEST: i32 = 18;

pub const ACTION_TYPE_COUNT: i32 = 19;

/// 0.3：卡包最多幾張（Jumbo / Mega 5 張）
pub const PACK_SLOTS: usize = 5;

// 消耗品和 Voucher 常量
/// 0.3：消耗品最多幾格（觀測、使用動作頭）：起始 2 格，Crystal Ball +1，Perkeo 的 Negative 複製品不佔位
pub const CONSUMABLE_SLOT_COUNT: usize = 4;
/// 0.3：商店 Voucher 格（這個 Ante 的一張 + Voucher Tag 加的）
pub const SHOP_VOUCHER_COUNT: usize = 3;
pub const SHOP_PACK_COUNT: usize = 2; // 商店卡包槽位

// Action mask layout（0.3）:
// [0..18]: action types（0.6 起多了 PLAY_BEST）
// 選牌 HAND_SIZE × 2、選 Blind 3、買商店卡片 SHOP_JOKER_COUNT、賣 Joker JOKER_SLOTS、Reroll 1、跳過 Blind 1、
// 用消耗品 CONSUMABLE_SLOT_COUNT、買 Voucher SHOP_VOUCHER_COUNT、買卡包 SHOP_PACK_COUNT、拿卡包的牌 PACK_SLOTS、
// 賣消耗品 CONSUMABLE_SLOT_COUNT
pub const ACTION_MASK_SIZE: i32 = ACTION_TYPE_COUNT
    + (HAND_SIZE as i32 * 2)
    + 3
    + SHOP_JOKER_COUNT as i32
    + JOKER_SLOTS as i32
    + 1
    + 1
    + CONSUMABLE_SLOT_COUNT as i32
    + SHOP_VOUCHER_COUNT as i32
    + SHOP_PACK_COUNT as i32
    + PACK_SLOTS as i32
    + CONSUMABLE_SLOT_COUNT as i32;
